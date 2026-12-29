/**
 * GGUF LoRA adapter parser (`*.lora_a` / `*.lora_b`) for `NioWebGpuRunner`.
 * Converts F16/F32 LoRA tensors to F32 for fast WebGPU `y += scale * B * (A * x)` application.
 */

import { GGML_TYPE_F16, GGML_TYPE_F32, parseGguf } from "./gguf_parser.js";

export interface LoraPair {
  targetTensor: string; // e.g. "blk.0.attn_q.weight"
  inDim: number;
  outDim: number;
  rank: number;
  scale: number;
  aF32: Float32Array; // [rank, inDim]
  bF32: Float32Array; // [outDim, rank]
}

export interface ParsedLoraAdapter {
  alpha: number;
  pairs: Map<string, LoraPair>;
}

function f16BitsToF32(bits: number): number {
  const sign = (bits >>> 15) & 1;
  const exp = (bits >>> 10) & 0x1f;
  const frac = bits & 0x3ff;
  if (exp === 0) {
    if (frac === 0) return sign ? -0 : 0;
    let f = frac;
    let e = -14;
    while ((f & 0x400) === 0) {
      f <<= 1;
      e -= 1;
    }
    f &= 0x3ff;
    return (sign ? -1 : 1) * Math.pow(2, e) * (1 + f / 1024);
  }
  if (exp === 31) return frac ? NaN : sign ? -Infinity : Infinity;
  return (sign ? -1 : 1) * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

function toF32Array(slice: Uint8Array, ggmlType: number, numel: number): Float32Array {
  const out = new Float32Array(numel);
  const view = new DataView(slice.buffer, slice.byteOffset, slice.byteLength);
  if (ggmlType === GGML_TYPE_F32) {
    for (let i = 0; i < numel; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
  }
  if (ggmlType === GGML_TYPE_F16) {
    for (let i = 0; i < numel; i++) out[i] = f16BitsToF32(view.getUint16(i * 2, true));
    return out;
  }
  throw new Error(`Unsupported LoRA tensor GGML type ${ggmlType} (expected F32 or F16)`);
}

export function parseGgufLora(bytes: Uint8Array, defaultAlpha = 16.0): ParsedLoraAdapter {
  const parsed = parseGguf(bytes);
  const pairs = new Map<string, LoraPair>();

  for (const [name, aMeta] of parsed.tensors.entries()) {
    if (!name.endsWith(".lora_a")) continue;
    const targetTensor = name.slice(0, -".lora_a".length);
    const bMeta = parsed.tensors.get(`${targetTensor}.lora_b`);
    if (!bMeta) continue;

    const inDim = aMeta.dims[0] ?? 0;
    const rank = aMeta.dims[1] ?? 0;
    const bDim0 = bMeta.dims[0] ?? 0;
    const outDim = bMeta.dims[1] ?? 0;
    if (inDim === 0 || rank === 0 || outDim === 0 || bDim0 !== rank) continue;

    const aStart = parsed.tensorDataOffset + aMeta.offset;
    const bStart = parsed.tensorDataOffset + bMeta.offset;
    const aF32 = toF32Array(
      bytes.subarray(aStart, aStart + aMeta.byteLength),
      aMeta.ggmlType,
      inDim * rank
    );
    const bF32 = toF32Array(
      bytes.subarray(bStart, bStart + bMeta.byteLength),
      bMeta.ggmlType,
      rank * outDim
    );

    const scale = defaultAlpha / rank;
    pairs.set(targetTensor, {
      targetTensor,
      inDim,
      outDim,
      rank,
      scale,
      aF32,
      bF32,
    });
  }

  return { alpha: defaultAlpha, pairs };
}

function bf16BitsToF32(bits: number): number {
  const buf = new ArrayBuffer(4);
  const view = new DataView(buf);
  view.setUint32(0, bits << 16, true);
  return view.getFloat32(0, true);
}

function safetensorsToF32(slice: Uint8Array, dtype: string, numel: number): Float32Array {
  const out = new Float32Array(numel);
  const view = new DataView(slice.buffer, slice.byteOffset, slice.byteLength);
  if (dtype === "F32") {
    for (let i = 0; i < numel; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
  }
  if (dtype === "F16") {
    for (let i = 0; i < numel; i++) out[i] = f16BitsToF32(view.getUint16(i * 2, true));
    return out;
  }
  if (dtype === "BF16") {
    for (let i = 0; i < numel; i++) out[i] = bf16BitsToF32(view.getUint16(i * 2, true));
    return out;
  }
  throw new Error(`Unsupported Safetensors LoRA dtype '${dtype}'`);
}

function mapPeftTargetToGguf(peftPrefix: string): string | null {
  const m = peftPrefix.match(
    /layers\.(\d+)\.(?:self_attn|attn)\.(q_proj|k_proj|v_proj|o_proj)|layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)/
  );
  if (!m) return null;
  if (m[1] && m[2]) {
    const layer = m[1];
    const map: Record<string, string> = {
      q_proj: "attn_q.weight",
      k_proj: "attn_k.weight",
      v_proj: "attn_v.weight",
      o_proj: "attn_output.weight",
    };
    return `blk.${layer}.${map[m[2]]}`;
  }
  if (m[3] && m[4]) {
    const layer = m[3];
    const map: Record<string, string> = {
      gate_proj: "ffn_gate.weight",
      up_proj: "ffn_up.weight",
      down_proj: "ffn_down.weight",
    };
    return `blk.${layer}.${map[m[4]]}`;
  }
  return null;
}

export function parsePeftSafetensorsLora(
  safetensorsBytes: Uint8Array,
  adapterConfigBytes?: Uint8Array,
  defaultAlpha = 16.0
): ParsedLoraAdapter {
  let alpha = defaultAlpha;
  let cfgRank: number | undefined;
  if (adapterConfigBytes && adapterConfigBytes.byteLength > 0) {
    try {
      const cfg = JSON.parse(new TextDecoder().decode(adapterConfigBytes)) as {
        lora_alpha?: number;
        r?: number;
      };
      if (typeof cfg.lora_alpha === "number") alpha = cfg.lora_alpha;
      if (typeof cfg.r === "number" && cfg.r > 0) cfgRank = cfg.r;
    } catch {
      // Ignore malformed adapter_config.json
    }
  }

  const view = new DataView(
    safetensorsBytes.buffer,
    safetensorsBytes.byteOffset,
    safetensorsBytes.byteLength
  );
  const headerLen = Number(view.getBigUint64(0, true));
  const headerStart = 8;
  const dataStart = headerStart + headerLen;
  const headerJson = new TextDecoder().decode(
    safetensorsBytes.subarray(headerStart, dataStart)
  );
  const header = JSON.parse(headerJson) as Record<
    string,
    { dtype?: string; shape?: number[]; data_offsets?: [number, number] }
  >;

  const rawEntries = new Map<
    string,
    { a?: { dtype: string; shape: number[]; offsets: [number, number] }; b?: { dtype: string; shape: number[]; offsets: [number, number] } }
  >();

  for (const [name, meta] of Object.entries(header)) {
    if (name === "__metadata__" || !meta.dtype || !meta.shape || !meta.data_offsets) continue;
    if (name.endsWith(".lora_A.weight") || name.endsWith(".lora_A.default.weight")) {
      const prefix = name.replace(/\.lora_A(?:\.default)?\.weight$/, "");
      const cur = rawEntries.get(prefix) ?? {};
      cur.a = { dtype: meta.dtype, shape: meta.shape, offsets: meta.data_offsets };
      rawEntries.set(prefix, cur);
    } else if (name.endsWith(".lora_B.weight") || name.endsWith(".lora_B.default.weight")) {
      const prefix = name.replace(/\.lora_B(?:\.default)?\.weight$/, "");
      const cur = rawEntries.get(prefix) ?? {};
      cur.b = { dtype: meta.dtype, shape: meta.shape, offsets: meta.data_offsets };
      rawEntries.set(prefix, cur);
    }
  }

  const pairs = new Map<string, LoraPair>();
  for (const [prefix, ab] of rawEntries.entries()) {
    if (!ab.a || !ab.b) continue;
    const targetTensor = mapPeftTargetToGguf(prefix);
    if (!targetTensor) continue;

    // PEFT: lora_A is [rank, inDim], lora_B is [outDim, rank]
    const rank = ab.a.shape[0] ?? cfgRank ?? 0;
    const inDim = ab.a.shape[1] ?? 0;
    const outDim = ab.b.shape[0] ?? 0;
    const bRank = ab.b.shape[1] ?? 0;
    if (rank === 0 || inDim === 0 || outDim === 0 || bRank !== rank) continue;

    const aSlice = safetensorsBytes.subarray(
      dataStart + ab.a.offsets[0],
      dataStart + ab.a.offsets[1]
    );
    const bSlice = safetensorsBytes.subarray(
      dataStart + ab.b.offsets[0],
      dataStart + ab.b.offsets[1]
    );
    const aF32 = safetensorsToF32(aSlice, ab.a.dtype, rank * inDim);
    const bF32 = safetensorsToF32(bSlice, ab.b.dtype, outDim * rank);
    pairs.set(targetTensor, {
      targetTensor,
      inDim,
      outDim,
      rank,
      scale: alpha / rank,
      aF32,
      bF32,
    });
  }

  return { alpha, pairs };
}

async function gunzipBytes(gz: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("DecompressionStream('gzip') is not supported in this runtime");
  }
  const ds = new DecompressionStream("gzip");
  // Consume ds.readable concurrently with writing so large archives (>highWaterMark) cannot deadlock on backpressure.
  const abPromise = new Response(ds.readable).arrayBuffer();
  const writer = ds.writable.getWriter();
  const writePromise = writer.write(gz as unknown as BufferSource).then(() => writer.close());
  const [ab] = await Promise.all([abPromise, writePromise]);
  return new Uint8Array(ab);
}

export function extractTarEntries(tar: Uint8Array): Map<string, Uint8Array> {
  const files = new Map<string, Uint8Array>();
  const dec = new TextDecoder();
  let offset = 0;
  while (offset + 512 <= tar.byteLength) {
    const hdr = tar.subarray(offset, offset + 512);
    let allZero = true;
    for (let i = 0; i < 512; i++) {
      if (hdr[i] !== 0) {
        allZero = false;
        break;
      }
    }
    if (allZero) break;

    const rawName = dec.decode(hdr.subarray(0, 100)).replace(/\0.*$/, "");
    const sizeStr = dec.decode(hdr.subarray(124, 136)).replace(/\0.*$/, "").trim();
    const size = parseInt(sizeStr || "0", 8) || 0;
    const typeFlag = hdr[156];
    offset += 512;
    if (size > 0 && (typeFlag === 0 || typeFlag === 48)) {
      files.set(rawName, tar.subarray(offset, offset + size));
    }
    offset += Math.ceil(size / 512) * 512;
  }
  return files;
}

/**
 * Parses GGUF LoRA, `.tar.gz` PEFT Safetensors LoRA (e.g. Owl Folios), or raw Safetensors LoRA.
 */
export async function parseAnyLora(bytes: Uint8Array, defaultAlpha = 16.0): Promise<ParsedLoraAdapter> {
  if (bytes.byteLength >= 4 && bytes[0] === 0x47 && bytes[1] === 0x47 && bytes[2] === 0x55 && bytes[3] === 0x46) {
    return parseGgufLora(bytes, defaultAlpha);
  }
  const isGzip = bytes.byteLength >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  const isTar =
    bytes.byteLength >= 262 &&
    bytes[257] === 0x75 && // 'u'
    bytes[258] === 0x73 && // 's'
    bytes[259] === 0x74 && // 't'
    bytes[260] === 0x61 && // 'a'
    bytes[261] === 0x72;   // 'r'
  if (isGzip || isTar) {
    const tar = isGzip ? await gunzipBytes(bytes) : bytes;
    const files = extractTarEntries(tar);
    let stBytes: Uint8Array | undefined;
    let cfgBytes: Uint8Array | undefined;
    for (const [name, content] of files.entries()) {
      if (name.endsWith("adapter_model.safetensors")) stBytes = content;
      else if (name.endsWith("adapter_config.json")) cfgBytes = content;
    }
    if (!stBytes) {
      throw new Error("No adapter_model.safetensors found inside LoRA tar archive");
    }
    return parsePeftSafetensorsLora(stBytes, cfgBytes, defaultAlpha);
  }
  return parsePeftSafetensorsLora(bytes, undefined, defaultAlpha);
}

/**
 * Serializes a `ParsedLoraAdapter` into a standard `llama.cpp` / `wllama` GGUF LoRA binary.
 */
export function serializeParsedLoraToGguf(
  parsed: ParsedLoraAdapter,
  arch = "qwen2"
): Uint8Array {
  const enc = new TextEncoder();
  const GGUF_TYPE_FLOAT32 = 6;
  const GGUF_TYPE_STRING = 8;
  const ALIGNMENT = 32;

  const chunks: Uint8Array[] = [];
  let byteLen = 0;
  const push = (u8: Uint8Array) => {
    chunks.push(u8);
    byteLen += u8.byteLength;
  };
  const pushU32 = (v: number) => {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v >>> 0, true);
    push(b);
  };
  const pushU64 = (v: number) => {
    const b = new Uint8Array(8);
    new DataView(b.buffer).setBigUint64(0, BigInt(v), true);
    push(b);
  };
  const pushF32 = (v: number) => {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setFloat32(0, v, true);
    push(b);
  };
  const pushStr = (s: string) => {
    const b = enc.encode(s);
    pushU64(b.byteLength);
    push(b);
  };
  const padAlign = () => {
    const rem = byteLen % ALIGNMENT;
    if (rem !== 0) push(new Uint8Array(ALIGNMENT - rem));
  };

  // Header
  push(new Uint8Array([0x47, 0x47, 0x55, 0x46])); // "GGUF"
  pushU32(3); // version
  pushU64(parsed.pairs.size * 2);
  pushU64(4); // metadata kv count

  // Metadata
  pushStr("general.architecture");
  pushU32(GGUF_TYPE_STRING);
  pushStr(arch);

  pushStr("general.type");
  pushU32(GGUF_TYPE_STRING);
  pushStr("adapter");

  pushStr("adapter.type");
  pushU32(GGUF_TYPE_STRING);
  pushStr("lora");

  pushStr("adapter.lora.alpha");
  pushU32(GGUF_TYPE_FLOAT32);
  pushF32(parsed.alpha);

  // Tensor descriptors
  let dataOffset = 0;
  const tensorPayloads: Uint8Array[] = [];
  for (const [targetTensor, pair] of parsed.pairs.entries()) {
    const aBytes = new Uint8Array(pair.aF32.buffer, pair.aF32.byteOffset, pair.aF32.byteLength);
    const bBytes = new Uint8Array(pair.bF32.buffer, pair.bF32.byteOffset, pair.bF32.byteLength);

    pushStr(`${targetTensor}.lora_a`);
    pushU32(2);
    pushU64(pair.inDim);
    pushU64(pair.rank);
    pushU32(GGML_TYPE_F32);
    pushU64(dataOffset);
    tensorPayloads.push(aBytes);
    dataOffset += Math.ceil(aBytes.byteLength / ALIGNMENT) * ALIGNMENT;

    pushStr(`${targetTensor}.lora_b`);
    pushU32(2);
    pushU64(pair.rank);
    pushU64(pair.outDim);
    pushU32(GGML_TYPE_F32);
    pushU64(dataOffset);
    tensorPayloads.push(bBytes);
    dataOffset += Math.ceil(bBytes.byteLength / ALIGNMENT) * ALIGNMENT;
  }

  padAlign();
  for (const payload of tensorPayloads) {
    push(payload);
    padAlign();
  }

  const out = new Uint8Array(byteLen);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.byteLength;
  }
  return out;
}

/**
 * Ensures any supported LoRA format (GGUF, `.tar.gz` PEFT Safetensors, or raw Safetensors)
 * is returned as a `llama.cpp` / `wllama`-compatible GGUF LoRA binary.
 */
export async function ensureGgufLoraBytes(
  bytes: Uint8Array,
  defaultAlpha = 16.0,
  arch = "qwen2"
): Promise<Uint8Array> {
  if (bytes.byteLength >= 4 && bytes[0] === 0x47 && bytes[1] === 0x47 && bytes[2] === 0x55 && bytes[3] === 0x46) {
    return bytes;
  }
  const parsed = await parseAnyLora(bytes, defaultAlpha);
  return serializeParsedLoraToGguf(parsed, arch);
}

/**
 * Zero-dependency GGUF v2/v3 parser & GPT-2 byte-level BPE tokenizer for WebGPU.
 * Supports F32 (0), F16 (1), Q5_0 (6), Q8_0 (8), Q4_K (12), Q6_K (14).
 */

export const GGML_TYPE_F32 = 0;
export const GGML_TYPE_F16 = 1;
export const GGML_TYPE_Q5_0 = 6;
export const GGML_TYPE_Q8_0 = 8;
export const GGML_TYPE_Q4_K = 12;
export const GGML_TYPE_Q6_K = 14;
export const GGML_TYPE_IQ3_XXS = 18;
export const GGML_TYPE_IQ4_NL = 20;

export interface GgufTensorMeta {
  name: string;
  dims: number[];
  ggmlType: number;
  offset: number;
  byteLength: number;
}

export interface GgufModelConfig {
  arch: string;
  nLayers: number;
  dim: number;
  hiddenDim: number;
  nHeads: number;
  nKvHeads: number;
  headDim: number;
  rmsEps: number;
  ropeFreqBase: number;
  vocabSize: number;
  bosId: number;
  eosId: number;
}

export interface ParsedGguf {
  version: number;
  config: GgufModelConfig;
  tensors: Map<string, GgufTensorMeta>;
  tensorDataOffset: number;
  tokens: string[];
  merges: string[];
  tokenTypes: number[];
}

export function tensorByteLength(dims: number[], ggmlType: number): number {
  const numel = dims.reduce((a, b) => a * b, 1);
  switch (ggmlType) {
    case GGML_TYPE_F32:
      return numel * 4;
    case GGML_TYPE_F16:
      return numel * 2;
    case GGML_TYPE_Q5_0:
      return (numel / 32) * 22;
    case GGML_TYPE_Q8_0:
      return (numel / 32) * 34;
    case GGML_TYPE_Q4_K:
      return (numel / 256) * 144;
    case GGML_TYPE_Q6_K:
      return (numel / 256) * 210;
    case GGML_TYPE_IQ3_XXS:
      return (numel / 256) * 98;
    case GGML_TYPE_IQ4_NL:
      return (numel / 32) * 18;
    default:
      throw new Error(`Unsupported GGML tensor type ${ggmlType}`);
  }
}

class ByteCursor {
  pos = 0;
  private readonly view: DataView;
  private readonly decoder = new TextDecoder();

  constructor(private readonly bytes: Uint8Array) {
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  u8(): number {
    return this.bytes[this.pos++] ?? 0;
  }
  i8(): number {
    const v = this.view.getInt8(this.pos);
    this.pos += 1;
    return v;
  }
  u16(): number {
    const v = this.view.getUint16(this.pos, true);
    this.pos += 2;
    return v;
  }
  i16(): number {
    const v = this.view.getInt16(this.pos, true);
    this.pos += 2;
    return v;
  }
  u32(): number {
    const v = this.view.getUint32(this.pos, true);
    this.pos += 4;
    return v;
  }
  i32(): number {
    const v = this.view.getInt32(this.pos, true);
    this.pos += 4;
    return v;
  }
  f32(): number {
    const v = this.view.getFloat32(this.pos, true);
    this.pos += 4;
    return v;
  }
  u64(): number {
    const v = Number(this.view.getBigUint64(this.pos, true));
    this.pos += 8;
    return v;
  }
  i64(): number {
    const v = Number(this.view.getBigInt64(this.pos, true));
    this.pos += 8;
    return v;
  }
  f64(): number {
    const v = this.view.getFloat64(this.pos, true);
    this.pos += 8;
    return v;
  }
  str(): string {
    const len = this.u64();
    const slice = this.bytes.subarray(this.pos, this.pos + len);
    this.pos += len;
    return this.decoder.decode(slice);
  }

  val(vtype: number, keepArray = false): unknown {
    switch (vtype) {
      case 0:
        return this.u8();
      case 1:
        return this.i8();
      case 2:
        return this.u16();
      case 3:
        return this.i16();
      case 4:
        return this.u32();
      case 5:
        return this.i32();
      case 6:
        return this.f32();
      case 7:
        return this.u8() !== 0;
      case 8:
        return this.str();
      case 9: {
        const sub = this.u32();
        const count = this.u64();
        if (keepArray) {
          const out = new Array<unknown>(count);
          for (let i = 0; i < count; i++) out[i] = this.val(sub, true);
          return out;
        }
        for (let i = 0; i < count; i++) this.val(sub, false);
        return undefined;
      }
      case 10:
        return this.u64();
      case 11:
        return this.i64();
      case 12:
        return this.f64();
      default:
        throw new Error(`Unsupported GGUF value type ${vtype}`);
    }
  }
}

export function parseGguf(bytes: Uint8Array): ParsedGguf {
  const cur = new ByteCursor(bytes);
  const magic = String.fromCharCode(cur.u8(), cur.u8(), cur.u8(), cur.u8());
  if (magic !== "GGUF") {
    throw new Error(`Invalid GGUF magic '${magic}'`);
  }
  const version = cur.u32();
  if (version !== 2 && version !== 3) {
    throw new Error(`Unsupported GGUF version ${version}`);
  }
  const tensorCount = cur.u64();
  const kvCount = cur.u64();

  const meta = new Map<string, unknown>();
  const keepArrays = new Set([
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type",
  ]);

  for (let i = 0; i < kvCount; i++) {
    const key = cur.str();
    const vtype = cur.u32();
    const v = cur.val(vtype, keepArrays.has(key));
    if (v !== undefined) meta.set(key, v);
  }

  const tensors = new Map<string, GgufTensorMeta>();
  for (let i = 0; i < tensorCount; i++) {
    const name = cur.str();
    const nDims = cur.u32();
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) dims.push(cur.u64());
    const ggmlType = cur.u32();
    const offset = cur.u64();
    tensors.set(name, {
      name,
      dims,
      ggmlType,
      offset,
      byteLength: tensorByteLength(dims, ggmlType),
    });
  }

  const alignment = Number(meta.get("general.alignment") ?? 32) || 32;
  const tensorDataOffset = (cur.pos + alignment - 1) & ~(alignment - 1);

  const arch = String(meta.get("general.architecture") ?? "llama");
  const getNum = (k: string, def: number): number => {
    const v = meta.get(k);
    return typeof v === "number" ? v : def;
  };

  const tokens = (meta.get("tokenizer.ggml.tokens") as string[] | undefined) ?? [];
  const merges = (meta.get("tokenizer.ggml.merges") as string[] | undefined) ?? [];
  const tokenTypes = (meta.get("tokenizer.ggml.token_type") as number[] | undefined) ?? [];

  const dim = getNum(`${arch}.embedding_length`, 576);
  const nHeads = getNum(`${arch}.attention.head_count`, 9);
  const nKvHeads = getNum(`${arch}.attention.head_count_kv`, nHeads);
  const headDim = getNum(`${arch}.attention.key_length`, Math.floor(dim / nHeads));

  const config: GgufModelConfig = {
    arch,
    nLayers: getNum(`${arch}.block_count`, 24),
    dim,
    hiddenDim: getNum(`${arch}.feed_forward_length`, 1536),
    nHeads,
    nKvHeads,
    headDim,
    rmsEps: getNum(`${arch}.attention.layer_norm_rms_epsilon`, 1e-5),
    ropeFreqBase: getNum(`${arch}.rope.freq_base`, 100000),
    vocabSize: getNum(`${arch}.vocab_size`, tokens.length),
    bosId: getNum("tokenizer.ggml.bos_token_id", 1),
    eosId: getNum("tokenizer.ggml.eos_token_id", 2),
  };

  return {
    version,
    config,
    tensors,
    tensorDataOffset,
    tokens,
    merges,
    tokenTypes,
  };
}

/**
 * GPT-2 byte-level BPE tokenizer built directly from GGUF `tokens` and `merges`.
 */
export class GgufBpeTokenizer {
  private readonly vocabToId = new Map<string, number>();
  private readonly mergeRank = new Map<string, number>();
  private readonly specialTokens: Array<{ text: string; id: number }> = [];
  private readonly byteToUnicode = new Map<number, string>();
  private readonly unicodeToByte = new Map<string, number>();
  private readonly utf8Enc = new TextEncoder();
  private readonly utf8Dec = new TextDecoder();

  constructor(
    private readonly tokens: string[],
    merges: string[],
    tokenTypes: number[]
  ) {
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i]!;
      this.vocabToId.set(tok, i);
      const ttype = tokenTypes[i] ?? 1;
      if (
        ttype === 3 ||
        ttype === 4 ||
        (tok.startsWith("<|") && tok.endsWith("|>"))
      ) {
        this.specialTokens.push({ text: tok, id: i });
      }
    }
    this.specialTokens.sort((a, b) => b.text.length - a.text.length);

    for (let i = 0; i < merges.length; i++) {
      this.mergeRank.set(merges[i]!, i);
    }

    // Build standard GPT-2 byte <-> unicode bijection
    const bs: number[] = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = [...bs];
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n);
        n++;
      }
    }
    for (let i = 0; i < bs.length; i++) {
      const ch = String.fromCharCode(cs[i]!);
      this.byteToUnicode.set(bs[i]!, ch);
      this.unicodeToByte.set(ch, bs[i]!);
    }
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    let pos = 0;
    while (pos < text.length) {
      let matchedSpecial = false;
      for (const sp of this.specialTokens) {
        if (text.startsWith(sp.text, pos)) {
          ids.push(sp.id);
          pos += sp.text.length;
          matchedSpecial = true;
          break;
        }
      }
      if (matchedSpecial) continue;

      let nextSpecial = text.length;
      for (const sp of this.specialTokens) {
        const idx = text.indexOf(sp.text, pos);
        if (idx !== -1 && idx < nextSpecial) nextSpecial = idx;
      }
      const chunk = text.slice(pos, nextSpecial);
      pos = nextSpecial;

      // Split on GPT-2-like word boundaries (space attached to following word)
      const pieces = chunk.match(/ ?[^\s]+|\s+/g) ?? [chunk];
      for (const piece of pieces) {
        const bytes = this.utf8Enc.encode(piece);
        let syms = Array.from(bytes, (b) => this.byteToUnicode.get(b) ?? "");
        while (syms.length > 1) {
          let bestRank = Infinity;
          let bestIdx = -1;
          for (let i = 0; i < syms.length - 1; i++) {
            const rank = this.mergeRank.get(`${syms[i]} ${syms[i + 1]}`);
            if (rank !== undefined && rank < bestRank) {
              bestRank = rank;
              bestIdx = i;
            }
          }
          if (bestIdx === -1) break;
          const merged = `${syms[bestIdx]}${syms[bestIdx + 1]}`;
          syms.splice(bestIdx, 2, merged);
        }
        for (const s of syms) {
          const id = this.vocabToId.get(s);
          if (id !== undefined) ids.push(id);
        }
      }
    }
    return ids;
  }

  decodeToken(id: number): string {
    const raw = this.tokens[id];
    if (!raw) return "";
    if (raw.startsWith("<|") && raw.endsWith("|>")) return "";
    const bytes: number[] = [];
    for (const ch of raw) {
      const b = this.unicodeToByte.get(ch);
      if (b !== undefined) {
        bytes.push(b);
      } else {
        const encoded = this.utf8Enc.encode(ch);
        for (const eb of encoded) bytes.push(eb);
      }
    }
    return this.utf8Dec.decode(new Uint8Array(bytes));
  }
}

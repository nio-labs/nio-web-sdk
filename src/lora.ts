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

import type { WebGpuRunner } from "./backends.js";
import {
  GGML_TYPE_F16,
  GGML_TYPE_F32,
  GGML_TYPE_IQ3_XXS,
  GGML_TYPE_IQ4_NL,
  GGML_TYPE_Q4_K,
  GGML_TYPE_Q5_0,
  GGML_TYPE_Q6_K,
  GGML_TYPE_Q8_0,
  GgufBpeTokenizer,
  parseGguf,
  type GgufModelConfig,
  type GgufTensorMeta,
  type ParsedGguf,
} from "./gguf_parser.js";
import { parseAnyLora, type ParsedLoraAdapter } from "./lora.js";
import type { GenerateOpts } from "./types.js";
import {
  SHADER_ADD_VEC,
  SHADER_ADD_VEC_BATCH,
  SHADER_ARGMAX_STAGE1,
  SHADER_ARGMAX_STAGE2,
  SHADER_BIAS_ADD_BATCH,
  SHADER_GQA_ATTENTION,
  SHADER_GQA_ATTENTION_BATCH,
  SHADER_LORA_PROJ_A,
  SHADER_LORA_PROJ_A_BATCH,
  SHADER_LORA_PROJ_B,
  SHADER_LORA_PROJ_B_BATCH,
  SHADER_MATMUL_IQ4_NL_BATCH,
  SHADER_MATMUL_Q4_K_BATCH,
  SHADER_MATMUL_Q5_0_BATCH,
  SHADER_MATMUL_Q6_K_BATCH,
  SHADER_MATMUL_Q8_0_BATCH,
  SHADER_MATVEC_IQ3_XXS,
  SHADER_MATVEC_IQ4_NL,
  SHADER_MATVEC_Q4_K,
  SHADER_MATVEC_Q5_0,
  SHADER_MATVEC_Q6_K,
  SHADER_MATVEC_Q8_0,
  SHADER_REPEAT_PENALTY,
  SHADER_RMSNORM,
  SHADER_RMSNORM_BATCH,
  SHADER_RMSNORM_HEADS_INPLACE,
  SHADER_ROPE_AND_CACHE,
  SHADER_ROPE_AND_CACHE_BATCH,
  SHADER_SWIGLU,
  SHADER_SWIGLU_BATCH,
} from "./webgpu_shaders.js";

// Minimal WebGPU structural types (avoids requiring `@webgpu/types` in downstream TS configs)
interface GpuBufferLike {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}
interface GpuBindGroupLike {}
interface GpuComputePipelineLike {
  getBindGroupLayout(index: number): unknown;
}
interface GpuComputePassLike {
  setPipeline(p: GpuComputePipelineLike): void;
  setBindGroup(index: number, bg: GpuBindGroupLike): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}
interface GpuCommandEncoderLike {
  beginComputePass(): GpuComputePassLike;
  copyBufferToBuffer(
    src: GpuBufferLike,
    srcOffset: number,
    dst: GpuBufferLike,
    dstOffset: number,
    size: number
  ): void;
  finish(): unknown;
}
interface GpuDeviceLike {
  limits?: { maxStorageBufferBindingSize?: number; maxBufferSize?: number };
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: {
    layout: "auto";
    compute: { module: unknown; entryPoint: string };
  }): GpuComputePipelineLike;
  createBuffer(desc: { size: number; usage: number; mappedAtCreation?: boolean }): GpuBufferLike;
  createBindGroup(desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: GpuBufferLike } }>;
  }): GpuBindGroupLike;
  createCommandEncoder(): GpuCommandEncoderLike;
  queue: {
    writeBuffer(buf: GpuBufferLike, offset: number, data: ArrayBufferView): void;
    submit(cmds: unknown[]): void;
  };
  destroy(): void;
}

const GPU_USAGE_MAP_READ = 0x0001;
const GPU_USAGE_COPY_SRC = 0x0004;
const GPU_USAGE_COPY_DST = 0x0008;
const GPU_USAGE_UNIFORM = 0x0040;
const GPU_USAGE_STORAGE = 0x0080;

const MAX_CTX = 1024;
const PREFILL_CHUNK = 64;

interface UploadedTensor {
  meta: GgufTensorMeta;
  buffer: GpuBufferLike;
}

interface MatvecBinding {
  pipeline: GpuComputePipelineLike;
  bg: GpuBindGroupLike;
  wgCount: number;
}

interface BatchMatmulBinding {
  pipeline: GpuComputePipelineLike;
  bg: GpuBindGroupLike;
  wgX: number;
  wgY: number;
}

interface BatchLoraBinding {
  aBg: GpuBindGroupLike;
  bBg: GpuBindGroupLike;
  uBuf: GpuBufferLike;
  inDim: number;
  outDim: number;
  rank: number;
  scale: number;
  wgCount: number;
}

interface LoraBinding {
  aBg: GpuBindGroupLike;
  bBg: GpuBindGroupLike;
  rank: number;
  wgCount: number;
}

interface LayerBindings {
  attnNormBg: GpuBindGroupLike;
  qMatvec: MatvecBinding;
  kMatvec: MatvecBinding;
  vMatvec: MatvecBinding;
  qLora?: LoraBinding;
  kLora?: LoraBinding;
  vLora?: LoraBinding;
  qBiasBg?: GpuBindGroupLike;
  kBiasBg?: GpuBindGroupLike;
  vBiasBg?: GpuBindGroupLike;
  qNormBg?: GpuBindGroupLike;
  kNormBg?: GpuBindGroupLike;
  ropeBg: GpuBindGroupLike;
  attBg: GpuBindGroupLike;
  oMatvec: MatvecBinding;
  oLora?: LoraBinding;
  ffnNormBg: GpuBindGroupLike;
  gateMatvec: MatvecBinding;
  upMatvec: MatvecBinding;
  downMatvec: MatvecBinding;
  gateLora?: LoraBinding;
  upLora?: LoraBinding;
  downLora?: LoraBinding;
  // Batched prefill bindings (null if model uses unsupported batch quant e.g. IQ3_XXS)
  batchAttnNormBg?: GpuBindGroupLike;
  qBatch?: BatchMatmulBinding;
  kBatch?: BatchMatmulBinding;
  vBatch?: BatchMatmulBinding;
  qBatchLora?: BatchLoraBinding;
  kBatchLora?: BatchLoraBinding;
  vBatchLora?: BatchLoraBinding;
  qBatchBiasBg?: GpuBindGroupLike;
  kBatchBiasBg?: GpuBindGroupLike;
  vBatchBiasBg?: GpuBindGroupLike;
  qBatchNormBg?: GpuBindGroupLike;
  kBatchNormBg?: GpuBindGroupLike;
  batchRopeBg?: GpuBindGroupLike;
  batchAttBg?: GpuBindGroupLike;
  oBatch?: BatchMatmulBinding;
  oBatchLora?: BatchLoraBinding;
  batchFfnNormBg?: GpuBindGroupLike;
  gateBatch?: BatchMatmulBinding;
  upBatch?: BatchMatmulBinding;
  downBatch?: BatchMatmulBinding;
  gateBatchLora?: BatchLoraBinding;
  upBatchLora?: BatchLoraBinding;
  downBatchLora?: BatchLoraBinding;
}

function f16ToF32(bits: number): number {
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

function dequantizeRow(
  bytes: Uint8Array,
  row: number,
  cols: number,
  ggmlType: number,
  out: Float32Array
): void {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (ggmlType === GGML_TYPE_F32) {
    const base = row * cols * 4;
    for (let i = 0; i < cols; i++) out[i] = view.getFloat32(base + i * 4, true);
    return;
  }
  if (ggmlType === GGML_TYPE_F16) {
    const base = row * cols * 2;
    for (let i = 0; i < cols; i++) out[i] = f16ToF32(view.getUint16(base + i * 2, true));
    return;
  }
  if (ggmlType === GGML_TYPE_Q8_0) {
    const blocksPerRow = cols / 32;
    const rowBase = row * blocksPerRow * 34;
    for (let b = 0; b < blocksPerRow; b++) {
      const bb = rowBase + b * 34;
      const d = f16ToF32(view.getUint16(bb, true));
      for (let j = 0; j < 32; j++) {
        out[b * 32 + j] = d * view.getInt8(bb + 2 + j);
      }
    }
    return;
  }
  if (ggmlType === GGML_TYPE_Q4_K) {
    const blocksPerRow = cols / 256;
    const rowBase = row * blocksPerRow * 144;
    for (let b = 0; b < blocksPerRow; b++) {
      const bb = rowBase + b * 144;
      const d = f16ToF32(view.getUint16(bb, true));
      const dmin = f16ToF32(view.getUint16(bb + 2, true));
      for (let j = 0; j < 4; j++) {
        const is0 = j * 2;
        const is1 = is0 + 1;
        let sc0: number, mn0: number, sc1: number, mn1: number;
        if (is0 < 4) {
          sc0 = bytes[bb + 4 + is0]! & 63;
          mn0 = bytes[bb + 4 + is0 + 4]! & 63;
          sc1 = bytes[bb + 4 + is1]! & 63;
          mn1 = bytes[bb + 4 + is1 + 4]! & 63;
        } else {
          const b0 = bytes[bb + 4 + is0 + 4]!;
          sc0 = (b0 & 0x0f) | ((bytes[bb + 4 + is0 - 4]! >> 6) << 4);
          mn0 = (b0 >> 4) | ((bytes[bb + 4 + is0]! >> 6) << 4);
          const b1 = bytes[bb + 4 + is1 + 4]!;
          sc1 = (b1 & 0x0f) | ((bytes[bb + 4 + is1 - 4]! >> 6) << 4);
          mn1 = (b1 >> 4) | ((bytes[bb + 4 + is1]! >> 6) << 4);
        }
        const d0 = d * sc0;
        const m0 = dmin * mn0;
        const d1 = d * sc1;
        const m1 = dmin * mn1;
        const qbBase = bb + 16 + j * 32;
        const outBase = b * 256 + j * 64;
        for (let l = 0; l < 32; l++) {
          const qb = bytes[qbBase + l]!;
          out[outBase + l] = d0 * (qb & 0x0f) - m0;
          out[outBase + 32 + l] = d1 * (qb >> 4) - m1;
        }
      }
    }
    return;
  }
  if (ggmlType === GGML_TYPE_Q6_K) {
    const blocksPerRow = cols / 256;
    const rowBase = row * blocksPerRow * 210;
    for (let b = 0; b < blocksPerRow; b++) {
      const bb = rowBase + b * 210;
      const d = f16ToF32(view.getUint16(bb + 208, true));
      for (let n = 0; n < 2; n++) {
        const qlOff = bb + n * 64;
        const qhOff = bb + 128 + n * 32;
        const scOff = bb + 192 + n * 8;
        const yOff = b * 256 + n * 128;
        for (let l = 0; l < 32; l++) {
          const isIdx = l >> 4;
          const ql0 = bytes[qlOff + l]!;
          const ql32 = bytes[qlOff + 32 + l]!;
          const qh = bytes[qhOff + l]!;
          out[yOff + l] =
            d * view.getInt8(scOff + isIdx) * (((ql0 & 0x0f) | ((qh & 3) << 4)) - 32);
          out[yOff + 32 + l] =
            d * view.getInt8(scOff + isIdx + 2) * (((ql32 & 0x0f) | (((qh >> 2) & 3) << 4)) - 32);
          out[yOff + 64 + l] =
            d * view.getInt8(scOff + isIdx + 4) * (((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32);
          out[yOff + 96 + l] =
            d * view.getInt8(scOff + isIdx + 6) * (((ql32 >> 4) | (((qh >> 6) & 3) << 4)) - 32);
        }
      }
    }
    return;
  }
  throw new Error(`Unsupported embedding GGML type ${ggmlType}`);
}

export interface WebGpuPipelineInfo {
  adapterName: string;
  arch: string;
  nLayers: number;
  vocabSize: number;
}

/**
 * Full WebGPU `.gguf` inference runner for Llama & Qwen2 (`Mink XS`, `Mink S`, `Mink 1.5B`, `Orca XS`, `Owl`).
 */
export class NioWebGpuRunner implements WebGpuRunner {
  private device: GpuDeviceLike | null = null;
  private config: GgufModelConfig | null = null;
  private tokenizer: GgufBpeTokenizer | null = null;
  private info: WebGpuPipelineInfo | null = null;

  private embBytes: Uint8Array | null = null;
  private embMeta: GgufTensorMeta | null = null;

  private allBuffers: GpuBufferLike[] = [];
  private loraBuffers: GpuBufferLike[] = [];
  private loadedBaseKey: string | null = null;
  private loadedBaseBytesLen = 0;
  private xBuf!: GpuBufferLike;
  private xbBuf!: GpuBufferLike;
  private xb2Buf!: GpuBufferLike;
  private qBuf!: GpuBufferLike;
  private kBuf!: GpuBufferLike;
  private vBuf!: GpuBufferLike;
  private hbBuf!: GpuBufferLike;
  private hb2Buf!: GpuBufferLike;
  private logitsBuf!: GpuBufferLike;
  private logitsReadBuf!: GpuBufferLike;
  private argmaxValsBuf!: GpuBufferLike;
  private argmaxIdsBuf!: GpuBufferLike;
  private argmaxOutBuf!: GpuBufferLike;
  private argmaxReadBuf!: GpuBufferLike;
  private repUniformBuf!: GpuBufferLike;
  private repIdsBuf!: GpuBufferLike;
  private recentTokens: number[] = [];
  private repeatPenalty = 1.15;
  private cachedTokens: number[] = [];

  private ropeUniformBuf!: GpuBufferLike;
  private attUniformBuf!: GpuBufferLike;

  // Batched prefill buffers
  private canBatchPrefill = false;
  private xBatchBuf!: GpuBufferLike;
  private xbBatchBuf!: GpuBufferLike;
  private xb2BatchBuf!: GpuBufferLike;
  private qBatchBuf!: GpuBufferLike;
  private kBatchBuf!: GpuBufferLike;
  private vBatchBuf!: GpuBufferLike;
  private hbBatchBuf!: GpuBufferLike;
  private hb2BatchBuf!: GpuBufferLike;
  private addBatchUniformBuf!: GpuBufferLike;
  private swigluBatchUniformBuf!: GpuBufferLike;
  private qBiasBatchUniformBuf!: GpuBufferLike;
  private kvBiasBatchUniformBuf!: GpuBufferLike;
  private ropeBatchUniformBuf!: GpuBufferLike;
  private attBatchUniformBuf!: GpuBufferLike;
  private loraScratchBuf!: GpuBufferLike;
  private loraBatchScratchBuf!: GpuBufferLike;
  private addXbToXBatchBg!: GpuBindGroupLike;
  private swigluBatchBg!: GpuBindGroupLike;
  private batchShapeUniforms = new Map<
    string,
    { buf: GpuBufferLike; rows: number; blocksPerRow: number; cols: number }
  >();

  private pipelinesReady = false;
  private pRmsNorm!: GpuComputePipelineLike;
  private pAddVec!: GpuComputePipelineLike;
  private pSwiglu!: GpuComputePipelineLike;
  private pRope!: GpuComputePipelineLike;
  private pAtt!: GpuComputePipelineLike;
  private pLoraA!: GpuComputePipelineLike;
  private pLoraB!: GpuComputePipelineLike;
  private pRepeat!: GpuComputePipelineLike;
  private pArgmax1!: GpuComputePipelineLike;
  private pArgmax2!: GpuComputePipelineLike;

  private pRmsNormBatch!: GpuComputePipelineLike;
  private pRmsNormHeads!: GpuComputePipelineLike;
  private pAddVecBatch!: GpuComputePipelineLike;
  private pBiasAddBatch!: GpuComputePipelineLike;
  private pSwigluBatch!: GpuComputePipelineLike;
  private pRopeBatch!: GpuComputePipelineLike;
  private pAttBatch!: GpuComputePipelineLike;
  private pLoraABatch!: GpuComputePipelineLike;
  private pLoraBBatch!: GpuComputePipelineLike;

  private matvecPipelines = new Map<number, GpuComputePipelineLike>();
  private batchMatmulPipelines = new Map<number, GpuComputePipelineLike>();
  private layers: LayerBindings[] = [];

  private addXbToXBg!: GpuBindGroupLike;
  private finalNormBg!: GpuBindGroupLike;
  private swigluBg!: GpuBindGroupLike;
  private argmax1Bg!: GpuBindGroupLike;
  private argmax2Bg!: GpuBindGroupLike;
  private repBg!: GpuBindGroupLike;
  private lmHead!: MatvecBinding;

  private embRowTmp: Float32Array | null = null;
  private readonly ropeTmpBytes = new Uint8Array(24);
  private readonly ropeTmpView = new DataView(this.ropeTmpBytes.buffer);
  private readonly attTmpData = new Uint32Array(4);

  get pipelineInfo(): WebGpuPipelineInfo | null {
    return this.info;
  }

  private createBufInternal(
    size: number,
    usage: number,
    pool: GpuBufferLike[],
    initial?: Uint8Array
  ): GpuBufferLike {
    const dev = this.device!;
    const aligned = Math.max(4, (size + 3) & ~3);
    if (initial) {
      const buf = dev.createBuffer({ size: aligned, usage, mappedAtCreation: true });
      if (typeof buf.getMappedRange === "function" && typeof buf.unmap === "function") {
        new Uint8Array(buf.getMappedRange()).set(
          initial.byteLength > aligned ? initial.subarray(0, aligned) : initial
        );
        buf.unmap();
      } else if (initial.byteLength === aligned) {
        dev.queue.writeBuffer(buf, 0, initial);
      } else {
        const padded = new Uint8Array(aligned);
        padded.set(initial);
        dev.queue.writeBuffer(buf, 0, padded);
      }
      pool.push(buf);
      return buf;
    }
    const buf = dev.createBuffer({ size: aligned, usage });
    pool.push(buf);
    return buf;
  }

  private createBuf(size: number, usage: number, initial?: Uint8Array): GpuBufferLike {
    return this.createBufInternal(size, usage, this.allBuffers, initial);
  }

  private createLoraBuf(size: number, usage: number, initial?: Uint8Array): GpuBufferLike {
    return this.createBufInternal(size, usage, this.loraBuffers, initial);
  }

  private makeUniformU32(values: number[]): GpuBufferLike {
    const data = new Uint32Array(values);
    return this.createBuf(data.byteLength, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST, new Uint8Array(data.buffer));
  }

  private makePipeline(code: string): GpuComputePipelineLike {
    const mod = this.device!.createShaderModule({ code });
    return this.device!.createComputePipeline({
      layout: "auto",
      compute: { module: mod, entryPoint: "main" },
    });
  }

  private bindMatvec(
    tensor: UploadedTensor,
    inputBuf: GpuBufferLike,
    outputBuf: GpuBufferLike
  ): MatvecBinding {
    const ggmlType = tensor.meta.ggmlType;
    const pipeline = this.matvecPipelines.get(ggmlType);
    if (!pipeline) {
      throw new Error(`No WebGPU matvec shader for GGML type ${ggmlType} (${tensor.meta.name})`);
    }
    const cols = tensor.meta.dims[0]!;
    const rows = tensor.meta.dims[1]!;
    const blockElems =
      ggmlType === GGML_TYPE_Q4_K ||
      ggmlType === GGML_TYPE_Q6_K ||
      ggmlType === GGML_TYPE_IQ3_XXS
        ? 256
        : 32;
    const blocksPerRow = Math.floor(cols / blockElems);
    const uBuf = this.makeUniformU32([rows, blocksPerRow]);
    const bg = this.device!.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: tensor.buffer } },
        { binding: 2, resource: { buffer: inputBuf } },
        { binding: 3, resource: { buffer: outputBuf } },
      ],
    });
    const wgCount =
      ggmlType === GGML_TYPE_Q8_0
        ? Math.ceil(rows / 8)
        : ggmlType === GGML_TYPE_Q5_0 || ggmlType === GGML_TYPE_IQ4_NL
          ? Math.ceil(rows / 4)
          : rows;
    return { pipeline, bg, wgCount };
  }

  private releaseLoraBuffers(): void {
    for (const b of this.loraBuffers) {
      b.destroy();
    }
    this.loraBuffers = [];
  }

  private releaseModelBuffers(): void {
    this.releaseLoraBuffers();
    for (const b of this.allBuffers) {
      b.destroy();
    }
    this.allBuffers = [];
    this.layers = [];
    this.batchShapeUniforms.clear();
    this.canBatchPrefill = false;
    this.config = null;
    this.tokenizer = null;
    this.info = null;
    this.embBytes = null;
    this.embMeta = null;
    this.loadedBaseKey = null;
    this.loadedBaseBytesLen = 0;
    this.cachedTokens = [];
  }

  private bindBatchMatmul(
    tensor: UploadedTensor,
    inputBuf: GpuBufferLike,
    outputBuf: GpuBufferLike
  ): BatchMatmulBinding | undefined {
    const ggmlType = tensor.meta.ggmlType;
    const pipeline = this.batchMatmulPipelines.get(ggmlType);
    if (!pipeline) return undefined;
    const cols = tensor.meta.dims[0]!;
    const rows = tensor.meta.dims[1]!;
    const blockElems =
      ggmlType === GGML_TYPE_Q4_K || ggmlType === GGML_TYPE_Q6_K ? 256 : 32;
    const blocksPerRow = Math.floor(cols / blockElems);
    const key = `${rows}:${blocksPerRow}:${cols}`;
    let shape = this.batchShapeUniforms.get(key);
    if (!shape) {
      const buf = this.makeUniformU32([rows, blocksPerRow, cols, 1]);
      shape = { buf, rows, blocksPerRow, cols };
      this.batchShapeUniforms.set(key, shape);
    }
    const bg = this.device!.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: shape.buf } },
        { binding: 1, resource: { buffer: tensor.buffer } },
        { binding: 2, resource: { buffer: inputBuf } },
        { binding: 3, resource: { buffer: outputBuf } },
      ],
    });
    const wgTotal =
      ggmlType === GGML_TYPE_Q8_0
        ? Math.ceil(rows / 8)
        : ggmlType === GGML_TYPE_Q5_0 || ggmlType === GGML_TYPE_IQ4_NL
          ? Math.ceil(rows / 4)
          : rows;
    return {
      pipeline,
      bg,
      wgX: Math.min(wgTotal, 65535),
      wgY: Math.ceil(wgTotal / 65535),
    };
  }

  private bindLayerLoras(layerIdx: number, loraAdapter: ParsedLoraAdapter | null): void {
    const layer = this.layers[layerIdx]!;
    const p = `blk.${layerIdx}`;

    const makeLoraBg = (
      tensorName: string,
      inBuf: GpuBufferLike,
      outBuf: GpuBufferLike
    ): LoraBinding | undefined => {
      const pair = loraAdapter?.pairs.get(tensorName);
      if (!pair) return undefined;
      const uData = new ArrayBuffer(16);
      const uv = new DataView(uData);
      uv.setUint32(0, pair.inDim, true);
      uv.setUint32(4, pair.outDim, true);
      uv.setUint32(8, pair.rank, true);
      uv.setFloat32(12, pair.scale, true);
      const uBuf = this.createLoraBuf(16, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST, new Uint8Array(uData));
      const aBuf = this.createLoraBuf(
        pair.aF32.byteLength,
        GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
        new Uint8Array(pair.aF32.buffer, pair.aF32.byteOffset, pair.aF32.byteLength)
      );
      const bBuf = this.createLoraBuf(
        pair.bF32.byteLength,
        GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
        new Uint8Array(pair.bF32.buffer, pair.bF32.byteOffset, pair.bF32.byteLength)
      );
      const aBg = this.device!.createBindGroup({
        layout: this.pLoraA.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: aBuf } },
          { binding: 2, resource: { buffer: inBuf } },
          { binding: 3, resource: { buffer: this.loraScratchBuf } },
        ],
      });
      const bBg = this.device!.createBindGroup({
        layout: this.pLoraB.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: bBuf } },
          { binding: 2, resource: { buffer: this.loraScratchBuf } },
          { binding: 3, resource: { buffer: outBuf } },
        ],
      });
      return { aBg, bBg, rank: pair.rank, wgCount: Math.ceil(pair.outDim / 64) };
    };

    const makeBatchLoraBg = (
      tensorName: string,
      inBuf: GpuBufferLike,
      outBuf: GpuBufferLike
    ): BatchLoraBinding | undefined => {
      const pair = loraAdapter?.pairs.get(tensorName);
      if (!pair) return undefined;
      const uData = new ArrayBuffer(32);
      const uv = new DataView(uData);
      uv.setUint32(0, pair.inDim, true);
      uv.setUint32(4, pair.outDim, true);
      uv.setUint32(8, pair.rank, true);
      uv.setFloat32(12, pair.scale, true);
      uv.setUint32(16, 1, true);
      const uBuf = this.createLoraBuf(32, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST, new Uint8Array(uData));
      const aBuf = this.createLoraBuf(
        pair.aF32.byteLength,
        GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
        new Uint8Array(pair.aF32.buffer, pair.aF32.byteOffset, pair.aF32.byteLength)
      );
      const bBuf = this.createLoraBuf(
        pair.bF32.byteLength,
        GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
        new Uint8Array(pair.bF32.buffer, pair.bF32.byteOffset, pair.bF32.byteLength)
      );
      const aBg = this.device!.createBindGroup({
        layout: this.pLoraABatch.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: aBuf } },
          { binding: 2, resource: { buffer: inBuf } },
          { binding: 3, resource: { buffer: this.loraBatchScratchBuf } },
        ],
      });
      const bBg = this.device!.createBindGroup({
        layout: this.pLoraBBatch.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: bBuf } },
          { binding: 2, resource: { buffer: this.loraBatchScratchBuf } },
          { binding: 3, resource: { buffer: outBuf } },
        ],
      });
      return {
        aBg,
        bBg,
        uBuf,
        inDim: pair.inDim,
        outDim: pair.outDim,
        rank: pair.rank,
        scale: pair.scale,
        wgCount: Math.ceil(pair.outDim / 64),
      };
    };

    layer.qLora = makeLoraBg(`${p}.attn_q.weight`, this.xbBuf, this.qBuf);
    layer.kLora = makeLoraBg(`${p}.attn_k.weight`, this.xbBuf, this.kBuf);
    layer.vLora = makeLoraBg(`${p}.attn_v.weight`, this.xbBuf, this.vBuf);
    layer.oLora = makeLoraBg(`${p}.attn_output.weight`, this.xb2Buf, this.xbBuf);
    layer.gateLora = makeLoraBg(`${p}.ffn_gate.weight`, this.xbBuf, this.hbBuf);
    layer.upLora = makeLoraBg(`${p}.ffn_up.weight`, this.xbBuf, this.hb2Buf);
    layer.downLora = makeLoraBg(`${p}.ffn_down.weight`, this.hbBuf, this.xbBuf);

    layer.qBatchLora = makeBatchLoraBg(`${p}.attn_q.weight`, this.xbBatchBuf, this.qBatchBuf);
    layer.kBatchLora = makeBatchLoraBg(`${p}.attn_k.weight`, this.xbBatchBuf, this.kBatchBuf);
    layer.vBatchLora = makeBatchLoraBg(`${p}.attn_v.weight`, this.xbBatchBuf, this.vBatchBuf);
    layer.oBatchLora = makeBatchLoraBg(`${p}.attn_output.weight`, this.xb2BatchBuf, this.xbBatchBuf);
    layer.gateBatchLora = makeBatchLoraBg(`${p}.ffn_gate.weight`, this.xbBatchBuf, this.hbBatchBuf);
    layer.upBatchLora = makeBatchLoraBg(`${p}.ffn_up.weight`, this.xbBatchBuf, this.hb2BatchBuf);
    layer.downBatchLora = makeBatchLoraBg(`${p}.ffn_down.weight`, this.hbBatchBuf, this.xbBatchBuf);
  }

  private async parseGgufFromBlob(blob: Blob): Promise<ParsedGguf> {
    const probeSizes = [16 * 1024 * 1024, 64 * 1024 * 1024, blob.size];
    let lastErr: unknown;
    for (const rawLimit of probeSizes) {
      const limit = Math.min(rawLimit, blob.size);
      const headerBytes = new Uint8Array(await blob.slice(0, limit).arrayBuffer());
      try {
        return parseGguf(headerBytes);
      } catch (err) {
        lastErr = err;
        if (limit >= blob.size) break;
      }
    }
    throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
  }

  async load(modelId: string, modelBytes: Uint8Array, loraBytes?: Uint8Array): Promise<void> {
    await this.loadInternal(
      modelId,
      modelBytes.byteLength,
      async () => parseGguf(modelBytes),
      async (start, len) => modelBytes.subarray(start, start + len),
      true,
      loraBytes
    );
  }

  async loadFromFile(modelId: string, modelFile: Blob, loraBytes?: Uint8Array): Promise<void> {
    await this.loadInternal(
      modelId,
      modelFile.size,
      () => this.parseGgufFromBlob(modelFile),
      async (start, len) => new Uint8Array(await modelFile.slice(start, start + len).arrayBuffer()),
      false,
      loraBytes
    );
  }

  private async loadInternal(
    modelId: string,
    totalBytesLen: number,
    parseHeader: () => Promise<ParsedGguf>,
    readTensor: (start: number, byteLength: number) => Promise<Uint8Array>,
    copyEmbSlice: boolean,
    loraBytes?: Uint8Array
  ): Promise<void> {
    let loraAdapter: ParsedLoraAdapter | null = null;
    if (loraBytes && loraBytes.byteLength > 0) {
      try {
        loraAdapter = await parseAnyLora(loraBytes);
      } catch {
        loraAdapter = null;
      }
    }

    const baseKey = modelId.split(":")[0]!;
    if (
      this.device &&
      this.layers.length > 0 &&
      this.loadedBaseKey === baseKey &&
      this.loadedBaseBytesLen === totalBytesLen
    ) {
      this.releaseLoraBuffers();
      for (let l = 0; l < this.layers.length; l++) {
        this.bindLayerLoras(l, loraAdapter);
      }
      this.recentTokens = [];
      this.cachedTokens = [];
      return;
    }

    this.releaseModelBuffers();
    if (typeof navigator === "undefined" || !("gpu" in navigator)) {
      throw new Error("WebGPU is not supported in this browser");
    }
    const gpu = (
      navigator as Navigator & {
        gpu?: {
          requestAdapter(): Promise<{
            info?: { description?: string };
            limits?: { maxStorageBufferBindingSize?: number; maxBufferSize?: number };
            requestDevice(desc?: unknown): Promise<GpuDeviceLike>;
          } | null>;
        };
      }
    ).gpu;

    const adapter = await gpu?.requestAdapter();
    if (!adapter) {
      throw new Error("No WebGPU adapter available");
    }

    if (!this.device) {
      const maxBinding = adapter.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
      const maxBuf = adapter.limits?.maxBufferSize ?? 256 * 1024 * 1024;
      this.device = await adapter.requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: maxBinding,
          maxBufferSize: maxBuf,
        },
      });
      this.pipelinesReady = false;
    }

    const parsed = await parseHeader();
    this.config = parsed.config;
    this.tokenizer = new GgufBpeTokenizer(
      parsed.tokens,
      parsed.merges,
      parsed.tokenTypes,
      parsed.tokenizerMeta
    );

    if (!this.pipelinesReady) {
      // Compile single-token & batched prefill shaders once per persistent GPUDevice
      this.matvecPipelines.set(GGML_TYPE_Q4_K, this.makePipeline(SHADER_MATVEC_Q4_K));
      this.matvecPipelines.set(GGML_TYPE_Q6_K, this.makePipeline(SHADER_MATVEC_Q6_K));
      this.matvecPipelines.set(GGML_TYPE_Q5_0, this.makePipeline(SHADER_MATVEC_Q5_0));
      this.matvecPipelines.set(GGML_TYPE_Q8_0, this.makePipeline(SHADER_MATVEC_Q8_0));
      this.matvecPipelines.set(GGML_TYPE_IQ4_NL, this.makePipeline(SHADER_MATVEC_IQ4_NL));
      this.matvecPipelines.set(GGML_TYPE_IQ3_XXS, this.makePipeline(SHADER_MATVEC_IQ3_XXS));

      this.batchMatmulPipelines.set(GGML_TYPE_Q4_K, this.makePipeline(SHADER_MATMUL_Q4_K_BATCH));
      this.batchMatmulPipelines.set(GGML_TYPE_Q6_K, this.makePipeline(SHADER_MATMUL_Q6_K_BATCH));
      this.batchMatmulPipelines.set(GGML_TYPE_Q5_0, this.makePipeline(SHADER_MATMUL_Q5_0_BATCH));
      this.batchMatmulPipelines.set(GGML_TYPE_Q8_0, this.makePipeline(SHADER_MATMUL_Q8_0_BATCH));
      this.batchMatmulPipelines.set(GGML_TYPE_IQ4_NL, this.makePipeline(SHADER_MATMUL_IQ4_NL_BATCH));

      this.pRmsNorm = this.makePipeline(SHADER_RMSNORM);
      this.pAddVec = this.makePipeline(SHADER_ADD_VEC);
      this.pSwiglu = this.makePipeline(SHADER_SWIGLU);
      this.pRope = this.makePipeline(SHADER_ROPE_AND_CACHE);
      this.pAtt = this.makePipeline(SHADER_GQA_ATTENTION);
      this.pLoraA = this.makePipeline(SHADER_LORA_PROJ_A);
      this.pLoraB = this.makePipeline(SHADER_LORA_PROJ_B);
      this.pRepeat = this.makePipeline(SHADER_REPEAT_PENALTY);
      this.pArgmax1 = this.makePipeline(SHADER_ARGMAX_STAGE1);
      this.pArgmax2 = this.makePipeline(SHADER_ARGMAX_STAGE2);

      this.pRmsNormBatch = this.makePipeline(SHADER_RMSNORM_BATCH);
      this.pRmsNormHeads = this.makePipeline(SHADER_RMSNORM_HEADS_INPLACE);
      this.pAddVecBatch = this.makePipeline(SHADER_ADD_VEC_BATCH);
      this.pBiasAddBatch = this.makePipeline(SHADER_BIAS_ADD_BATCH);
      this.pSwigluBatch = this.makePipeline(SHADER_SWIGLU_BATCH);
      this.pRopeBatch = this.makePipeline(SHADER_ROPE_AND_CACHE_BATCH);
      this.pAttBatch = this.makePipeline(SHADER_GQA_ATTENTION_BATCH);
      this.pLoraABatch = this.makePipeline(SHADER_LORA_PROJ_A_BATCH);
      this.pLoraBBatch = this.makePipeline(SHADER_LORA_PROJ_B_BATCH);
      this.pipelinesReady = true;
    }

    // Upload tensors one-by-one (skip uploading token_embd unless tied as output.weight)
    const hasExplicitOutput = parsed.tensors.has("output.weight");
    const uploaded = new Map<string, UploadedTensor>();

    for (const [name, meta] of parsed.tensors.entries()) {
      const start = parsed.tensorDataOffset + meta.offset;
      const slice = await readTensor(start, meta.byteLength);
      if (name === "token_embd.weight") {
        this.embMeta = meta;
        this.embBytes = copyEmbSlice ? slice.slice() : slice;
        if (hasExplicitOutput) continue;
      }
      const buffer = this.createBuf(meta.byteLength, GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST, slice);
      uploaded.set(name, { meta, buffer });
    }

    const req = (name: string): UploadedTensor => {
      const t = uploaded.get(name);
      if (!t) throw new Error(`Missing GGUF tensor '${name}'`);
      return t;
    };

    const cfg = this.config;
    const kvDim = cfg.nKvHeads * cfg.headDim;
    const qDim = cfg.nHeads * cfg.headDim;

    // Allocate activation buffers
    this.xBuf = this.createBuf(cfg.dim * 4, GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST);
    this.xbBuf = this.createBuf(cfg.dim * 4, GPU_USAGE_STORAGE);
    this.xb2Buf = this.createBuf(qDim * 4, GPU_USAGE_STORAGE);
    this.qBuf = this.createBuf(qDim * 4, GPU_USAGE_STORAGE);
    this.kBuf = this.createBuf(kvDim * 4, GPU_USAGE_STORAGE);
    this.vBuf = this.createBuf(kvDim * 4, GPU_USAGE_STORAGE);
    this.hbBuf = this.createBuf(cfg.hiddenDim * 4, GPU_USAGE_STORAGE);
    this.hb2Buf = this.createBuf(cfg.hiddenDim * 4, GPU_USAGE_STORAGE);
    this.logitsBuf = this.createBuf(cfg.vocabSize * 4, GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC);
    this.logitsReadBuf = this.createBuf(cfg.vocabSize * 4, GPU_USAGE_MAP_READ | GPU_USAGE_COPY_DST);
    this.argmaxValsBuf = this.createBuf(256 * 4, GPU_USAGE_STORAGE);
    this.argmaxIdsBuf = this.createBuf(256 * 4, GPU_USAGE_STORAGE);
    this.argmaxOutBuf = this.createBuf(4, GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC);
    this.argmaxReadBuf = this.createBuf(4, GPU_USAGE_MAP_READ | GPU_USAGE_COPY_DST);
    this.repUniformBuf = this.createBuf(8, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST);
    this.repIdsBuf = this.createBuf(64 * 4, GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST);
    this.recentTokens = [];

    const rmsUniformData = new ArrayBuffer(8);
    new DataView(rmsUniformData).setUint32(0, cfg.dim, true);
    new DataView(rmsUniformData).setFloat32(4, cfg.rmsEps, true);
    const rmsUniformBuf = this.createBuf(8, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST, new Uint8Array(rmsUniformData));

    const headNormUniformData = new ArrayBuffer(8);
    new DataView(headNormUniformData).setUint32(0, cfg.headDim, true);
    new DataView(headNormUniformData).setFloat32(4, cfg.rmsEps, true);
    const headNormUniformBuf = this.createBuf(8, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST, new Uint8Array(headNormUniformData));

    const dimUniformBuf = this.makeUniformU32([cfg.dim]);
    const hiddenUniformBuf = this.makeUniformU32([cfg.hiddenDim]);
    const qBiasUniformBuf = this.makeUniformU32([qDim]);
    const kvBiasUniformBuf = this.makeUniformU32([kvDim]);

    this.ropeUniformBuf = this.createBuf(24, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST);
    this.attUniformBuf = this.createBuf(16, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST);

    // Batched prefill activation & uniform buffers
    this.xBatchBuf = this.createBuf(PREFILL_CHUNK * cfg.dim * 4, GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST);
    this.xbBatchBuf = this.createBuf(PREFILL_CHUNK * cfg.dim * 4, GPU_USAGE_STORAGE);
    this.xb2BatchBuf = this.createBuf(PREFILL_CHUNK * qDim * 4, GPU_USAGE_STORAGE);
    this.qBatchBuf = this.createBuf(PREFILL_CHUNK * qDim * 4, GPU_USAGE_STORAGE);
    this.kBatchBuf = this.createBuf(PREFILL_CHUNK * kvDim * 4, GPU_USAGE_STORAGE);
    this.vBatchBuf = this.createBuf(PREFILL_CHUNK * kvDim * 4, GPU_USAGE_STORAGE);
    this.hbBatchBuf = this.createBuf(PREFILL_CHUNK * cfg.hiddenDim * 4, GPU_USAGE_STORAGE);
    this.hb2BatchBuf = this.createBuf(PREFILL_CHUNK * cfg.hiddenDim * 4, GPU_USAGE_STORAGE);
    this.addBatchUniformBuf = this.makeUniformU32([cfg.dim]);
    this.swigluBatchUniformBuf = this.makeUniformU32([cfg.hiddenDim]);
    this.qBiasBatchUniformBuf = this.makeUniformU32([qDim, 1]);
    this.kvBiasBatchUniformBuf = this.makeUniformU32([kvDim, 1]);
    this.ropeBatchUniformBuf = this.createBuf(32, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST);
    this.attBatchUniformBuf = this.createBuf(32, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST);
    this.loraScratchBuf = this.createBuf(256 * 4, GPU_USAGE_STORAGE);
    this.loraBatchScratchBuf = this.createBuf(PREFILL_CHUNK * 256 * 4, GPU_USAGE_STORAGE);

    this.addXbToXBatchBg = this.device.createBindGroup({
      layout: this.pAddVecBatch.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.addBatchUniformBuf } },
        { binding: 1, resource: { buffer: this.xBatchBuf } },
        { binding: 2, resource: { buffer: this.xbBatchBuf } },
      ],
    });
    this.swigluBatchBg = this.device.createBindGroup({
      layout: this.pSwigluBatch.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.swigluBatchUniformBuf } },
        { binding: 1, resource: { buffer: this.hbBatchBuf } },
        { binding: 2, resource: { buffer: this.hb2BatchBuf } },
      ],
    });

    this.addXbToXBg = this.device.createBindGroup({
      layout: this.pAddVec.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dimUniformBuf } },
        { binding: 1, resource: { buffer: this.xBuf } },
        { binding: 2, resource: { buffer: this.xbBuf } },
      ],
    });
    this.swigluBg = this.device.createBindGroup({
      layout: this.pSwiglu.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: hiddenUniformBuf } },
        { binding: 1, resource: { buffer: this.hbBuf } },
        { binding: 2, resource: { buffer: this.hb2Buf } },
      ],
    });

    const kvCacheSize = MAX_CTX * kvDim * 4;
    this.layers = [];

    for (let l = 0; l < cfg.nLayers; l++) {
      const p = `blk.${l}`;
      const kCache = this.createBuf(kvCacheSize, GPU_USAGE_STORAGE);
      const vCache = this.createBuf(kvCacheSize, GPU_USAGE_STORAGE);

      const attnNormBg = this.device.createBindGroup({
        layout: this.pRmsNorm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rmsUniformBuf } },
          { binding: 1, resource: { buffer: this.xBuf } },
          { binding: 2, resource: { buffer: req(`${p}.attn_norm.weight`).buffer } },
          { binding: 3, resource: { buffer: this.xbBuf } },
        ],
      });
      const ffnNormBg = this.device.createBindGroup({
        layout: this.pRmsNorm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rmsUniformBuf } },
          { binding: 1, resource: { buffer: this.xBuf } },
          { binding: 2, resource: { buffer: req(`${p}.ffn_norm.weight`).buffer } },
          { binding: 3, resource: { buffer: this.xbBuf } },
        ],
      });

      const makeBiasBg = (name: string, target: GpuBufferLike, uBuf: GpuBufferLike) => {
        const t = uploaded.get(name);
        if (!t) return undefined;
        return this.device!.createBindGroup({
          layout: this.pAddVec.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: target } },
            { binding: 2, resource: { buffer: t.buffer } },
          ],
        });
      };

      const ropeBg = this.device.createBindGroup({
        layout: this.pRope.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.ropeUniformBuf } },
          { binding: 1, resource: { buffer: this.qBuf } },
          { binding: 2, resource: { buffer: this.kBuf } },
          { binding: 3, resource: { buffer: this.vBuf } },
          { binding: 4, resource: { buffer: kCache } },
          { binding: 5, resource: { buffer: vCache } },
        ],
      });
      const attBg = this.device.createBindGroup({
        layout: this.pAtt.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.attUniformBuf } },
          { binding: 1, resource: { buffer: this.qBuf } },
          { binding: 2, resource: { buffer: kCache } },
          { binding: 3, resource: { buffer: vCache } },
          { binding: 4, resource: { buffer: this.xb2Buf } },
        ],
      });

      const makeBatchBiasBg = (name: string, target: GpuBufferLike, uBuf: GpuBufferLike) => {
        const t = uploaded.get(name);
        if (!t) return undefined;
        return this.device!.createBindGroup({
          layout: this.pBiasAddBatch.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: target } },
            { binding: 2, resource: { buffer: t.buffer } },
          ],
        });
      };

      const makeHeadNormBg = (name: string, target: GpuBufferLike) => {
        const t = uploaded.get(name);
        if (!t) return undefined;
        return this.device!.createBindGroup({
          layout: this.pRmsNormHeads.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: headNormUniformBuf } },
            { binding: 1, resource: { buffer: target } },
            { binding: 2, resource: { buffer: t.buffer } },
          ],
        });
      };

      const batchAttnNormBg = this.device.createBindGroup({
        layout: this.pRmsNormBatch.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rmsUniformBuf } },
          { binding: 1, resource: { buffer: this.xBatchBuf } },
          { binding: 2, resource: { buffer: req(`${p}.attn_norm.weight`).buffer } },
          { binding: 3, resource: { buffer: this.xbBatchBuf } },
        ],
      });
      const batchFfnNormBg = this.device.createBindGroup({
        layout: this.pRmsNormBatch.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rmsUniformBuf } },
          { binding: 1, resource: { buffer: this.xBatchBuf } },
          { binding: 2, resource: { buffer: req(`${p}.ffn_norm.weight`).buffer } },
          { binding: 3, resource: { buffer: this.xbBatchBuf } },
        ],
      });
      const batchRopeBg = this.device.createBindGroup({
        layout: this.pRopeBatch.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.ropeBatchUniformBuf } },
          { binding: 1, resource: { buffer: this.qBatchBuf } },
          { binding: 2, resource: { buffer: this.kBatchBuf } },
          { binding: 3, resource: { buffer: this.vBatchBuf } },
          { binding: 4, resource: { buffer: kCache } },
          { binding: 5, resource: { buffer: vCache } },
        ],
      });
      const batchAttBg = this.device.createBindGroup({
        layout: this.pAttBatch.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.attBatchUniformBuf } },
          { binding: 1, resource: { buffer: this.qBatchBuf } },
          { binding: 2, resource: { buffer: kCache } },
          { binding: 3, resource: { buffer: vCache } },
          { binding: 4, resource: { buffer: this.xb2BatchBuf } },
        ],
      });

      const qBatch = this.bindBatchMatmul(req(`${p}.attn_q.weight`), this.xbBatchBuf, this.qBatchBuf);
      const kBatch = this.bindBatchMatmul(req(`${p}.attn_k.weight`), this.xbBatchBuf, this.kBatchBuf);
      const vBatch = this.bindBatchMatmul(req(`${p}.attn_v.weight`), this.xbBatchBuf, this.vBatchBuf);
      const oBatch = this.bindBatchMatmul(req(`${p}.attn_output.weight`), this.xb2BatchBuf, this.xbBatchBuf);
      const gateBatch = this.bindBatchMatmul(req(`${p}.ffn_gate.weight`), this.xbBatchBuf, this.hbBatchBuf);
      const upBatch = this.bindBatchMatmul(req(`${p}.ffn_up.weight`), this.xbBatchBuf, this.hb2BatchBuf);
      const downBatch = this.bindBatchMatmul(req(`${p}.ffn_down.weight`), this.hbBatchBuf, this.xbBatchBuf);

      this.layers.push({
        attnNormBg,
        qMatvec: this.bindMatvec(req(`${p}.attn_q.weight`), this.xbBuf, this.qBuf),
        kMatvec: this.bindMatvec(req(`${p}.attn_k.weight`), this.xbBuf, this.kBuf),
        vMatvec: this.bindMatvec(req(`${p}.attn_v.weight`), this.xbBuf, this.vBuf),
        qBiasBg: makeBiasBg(`${p}.attn_q.bias`, this.qBuf, qBiasUniformBuf),
        kBiasBg: makeBiasBg(`${p}.attn_k.bias`, this.kBuf, kvBiasUniformBuf),
        vBiasBg: makeBiasBg(`${p}.attn_v.bias`, this.vBuf, kvBiasUniformBuf),
        qNormBg: makeHeadNormBg(`${p}.attn_q_norm.weight`, this.qBuf),
        kNormBg: makeHeadNormBg(`${p}.attn_k_norm.weight`, this.kBuf),
        ropeBg,
        attBg,
        oMatvec: this.bindMatvec(req(`${p}.attn_output.weight`), this.xb2Buf, this.xbBuf),
        ffnNormBg,
        gateMatvec: this.bindMatvec(req(`${p}.ffn_gate.weight`), this.xbBuf, this.hbBuf),
        upMatvec: this.bindMatvec(req(`${p}.ffn_up.weight`), this.xbBuf, this.hb2Buf),
        downMatvec: this.bindMatvec(req(`${p}.ffn_down.weight`), this.hbBuf, this.xbBuf),
        batchAttnNormBg,
        qBatch,
        kBatch,
        vBatch,
        qBatchBiasBg: makeBatchBiasBg(`${p}.attn_q.bias`, this.qBatchBuf, this.qBiasBatchUniformBuf),
        kBatchBiasBg: makeBatchBiasBg(`${p}.attn_k.bias`, this.kBatchBuf, this.kvBiasBatchUniformBuf),
        vBatchBiasBg: makeBatchBiasBg(`${p}.attn_v.bias`, this.vBatchBuf, this.kvBiasBatchUniformBuf),
        qBatchNormBg: makeHeadNormBg(`${p}.attn_q_norm.weight`, this.qBatchBuf),
        kBatchNormBg: makeHeadNormBg(`${p}.attn_k_norm.weight`, this.kBatchBuf),
        batchRopeBg,
        batchAttBg,
        oBatch,
        batchFfnNormBg,
        gateBatch,
        upBatch,
        downBatch,
      });
      this.bindLayerLoras(l, loraAdapter);
    }

    this.loadedBaseKey = baseKey;
    this.loadedBaseBytesLen = totalBytesLen;

    this.canBatchPrefill = this.layers.every(
      (lb) =>
        lb.qBatch &&
        lb.kBatch &&
        lb.vBatch &&
        lb.oBatch &&
        lb.gateBatch &&
        lb.upBatch &&
        lb.downBatch
    );

    this.finalNormBg = this.device.createBindGroup({
      layout: this.pRmsNorm.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: rmsUniformBuf } },
        { binding: 1, resource: { buffer: this.xBuf } },
        { binding: 2, resource: { buffer: req("output_norm.weight").buffer } },
        { binding: 3, resource: { buffer: this.xbBuf } },
      ],
    });

    const outTensor = uploaded.get("output.weight") ?? req("token_embd.weight");
    this.lmHead = this.bindMatvec(outTensor, this.xbBuf, this.logitsBuf);

    const vocabUniformBuf = this.makeUniformU32([cfg.vocabSize]);
    this.argmax1Bg = this.device.createBindGroup({
      layout: this.pArgmax1.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: vocabUniformBuf } },
        { binding: 1, resource: { buffer: this.logitsBuf } },
        { binding: 2, resource: { buffer: this.argmaxValsBuf } },
        { binding: 3, resource: { buffer: this.argmaxIdsBuf } },
      ],
    });
    this.argmax2Bg = this.device.createBindGroup({
      layout: this.pArgmax2.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.argmaxValsBuf } },
        { binding: 1, resource: { buffer: this.argmaxIdsBuf } },
        { binding: 2, resource: { buffer: this.argmaxOutBuf } },
      ],
    });
    this.repBg = this.device.createBindGroup({
      layout: this.pRepeat.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.repUniformBuf } },
        { binding: 1, resource: { buffer: this.repIdsBuf } },
        { binding: 2, resource: { buffer: this.logitsBuf } },
      ],
    });

    this.info = {
      adapterName: adapter.info?.description || "WebGPU Adapter",
      arch: cfg.arch,
      nLayers: cfg.nLayers,
      vocabSize: cfg.vocabSize,
    };
  }

  private async forwardToken(
    tokenId: number,
    pos: number,
    mode: "none" | "argmax" | "logits"
  ): Promise<{ tokenId?: number; logits?: Float32Array }> {
    const dev = this.device!;
    const cfg = this.config!;
    if (!this.embRowTmp || this.embRowTmp.length !== cfg.dim) {
      this.embRowTmp = new Float32Array(cfg.dim);
    }
    dequantizeRow(this.embBytes!, tokenId, cfg.dim, this.embMeta!.ggmlType, this.embRowTmp);
    dev.queue.writeBuffer(this.xBuf, 0, this.embRowTmp);

    const isNeox =
      cfg.arch === "qwen2" ||
      cfg.arch === "qwen2moe" ||
      cfg.arch === "qwen3" ||
      cfg.arch === "qwen3moe" ||
      cfg.arch === "gemma" ||
      cfg.arch === "phi3"
        ? 1
        : 0;
    this.ropeTmpView.setUint32(0, cfg.nHeads, true);
    this.ropeTmpView.setUint32(4, cfg.nKvHeads, true);
    this.ropeTmpView.setUint32(8, cfg.headDim, true);
    this.ropeTmpView.setUint32(12, pos, true);
    this.ropeTmpView.setFloat32(16, cfg.ropeFreqBase, true);
    this.ropeTmpView.setUint32(20, isNeox, true);
    dev.queue.writeBuffer(this.ropeUniformBuf, 0, this.ropeTmpBytes);

    this.attTmpData[0] = cfg.nHeads;
    this.attTmpData[1] = cfg.nKvHeads;
    this.attTmpData[2] = cfg.headDim;
    this.attTmpData[3] = pos;
    dev.queue.writeBuffer(this.attUniformBuf, 0, this.attTmpData);

    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();

    const qPairsWg = Math.ceil((cfg.nHeads * (cfg.headDim >> 1)) / 64);
    const dimWg = Math.ceil(cfg.dim / 64);
    const hidWg = Math.ceil(cfg.hiddenDim / 64);
    const qWg = Math.ceil((cfg.nHeads * cfg.headDim) / 64);
    const kvWg = Math.ceil((cfg.nKvHeads * cfg.headDim) / 64);

    const runLora = (lb?: LoraBinding) => {
      if (!lb) return;
      pass.setPipeline(this.pLoraA);
      pass.setBindGroup(0, lb.aBg);
      pass.dispatchWorkgroups(Math.min(lb.rank, 256));
      pass.setPipeline(this.pLoraB);
      pass.setBindGroup(0, lb.bBg);
      pass.dispatchWorkgroups(lb.wgCount);
    };

    for (let l = 0; l < this.layers.length; l++) {
      const lb = this.layers[l]!;
      pass.setPipeline(this.pRmsNorm);
      pass.setBindGroup(0, lb.attnNormBg);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(lb.qMatvec.pipeline);
      pass.setBindGroup(0, lb.qMatvec.bg);
      pass.dispatchWorkgroups(lb.qMatvec.wgCount);
      runLora(lb.qLora);

      pass.setPipeline(lb.kMatvec.pipeline);
      pass.setBindGroup(0, lb.kMatvec.bg);
      pass.dispatchWorkgroups(lb.kMatvec.wgCount);
      runLora(lb.kLora);

      pass.setPipeline(lb.vMatvec.pipeline);
      pass.setBindGroup(0, lb.vMatvec.bg);
      pass.dispatchWorkgroups(lb.vMatvec.wgCount);
      runLora(lb.vLora);

      if (lb.qBiasBg) {
        pass.setPipeline(this.pAddVec);
        pass.setBindGroup(0, lb.qBiasBg);
        pass.dispatchWorkgroups(qWg);
      }
      if (lb.kBiasBg) {
        pass.setPipeline(this.pAddVec);
        pass.setBindGroup(0, lb.kBiasBg);
        pass.dispatchWorkgroups(kvWg);
      }
      if (lb.vBiasBg) {
        pass.setPipeline(this.pAddVec);
        pass.setBindGroup(0, lb.vBiasBg);
        pass.dispatchWorkgroups(kvWg);
      }
      if (lb.qNormBg) {
        pass.setPipeline(this.pRmsNormHeads);
        pass.setBindGroup(0, lb.qNormBg);
        pass.dispatchWorkgroups(cfg.nHeads);
      }
      if (lb.kNormBg) {
        pass.setPipeline(this.pRmsNormHeads);
        pass.setBindGroup(0, lb.kNormBg);
        pass.dispatchWorkgroups(cfg.nKvHeads);
      }

      pass.setPipeline(this.pRope);
      pass.setBindGroup(0, lb.ropeBg);
      pass.dispatchWorkgroups(qPairsWg);

      pass.setPipeline(this.pAtt);
      pass.setBindGroup(0, lb.attBg);
      pass.dispatchWorkgroups(cfg.nHeads);

      pass.setPipeline(lb.oMatvec.pipeline);
      pass.setBindGroup(0, lb.oMatvec.bg);
      pass.dispatchWorkgroups(lb.oMatvec.wgCount);
      runLora(lb.oLora);

      pass.setPipeline(this.pAddVec);
      pass.setBindGroup(0, this.addXbToXBg);
      pass.dispatchWorkgroups(dimWg);

      pass.setPipeline(this.pRmsNorm);
      pass.setBindGroup(0, lb.ffnNormBg);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(lb.gateMatvec.pipeline);
      pass.setBindGroup(0, lb.gateMatvec.bg);
      pass.dispatchWorkgroups(lb.gateMatvec.wgCount);
      runLora(lb.gateLora);

      pass.setPipeline(lb.upMatvec.pipeline);
      pass.setBindGroup(0, lb.upMatvec.bg);
      pass.dispatchWorkgroups(lb.upMatvec.wgCount);
      runLora(lb.upLora);

      pass.setPipeline(this.pSwiglu);
      pass.setBindGroup(0, this.swigluBg);
      pass.dispatchWorkgroups(hidWg);

      pass.setPipeline(lb.downMatvec.pipeline);
      pass.setBindGroup(0, lb.downMatvec.bg);
      pass.dispatchWorkgroups(lb.downMatvec.wgCount);
      runLora(lb.downLora);

      pass.setPipeline(this.pAddVec);
      pass.setBindGroup(0, this.addXbToXBg);
      pass.dispatchWorkgroups(dimWg);
    }

    if (mode !== "none") {
      pass.setPipeline(this.pRmsNorm);
      pass.setBindGroup(0, this.finalNormBg);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.lmHead.pipeline);
      pass.setBindGroup(0, this.lmHead.bg);
      pass.dispatchWorkgroups(Math.min(this.lmHead.wgCount, 65535), Math.ceil(this.lmHead.wgCount / 65535));

      if (this.recentTokens.length > 0 && this.repeatPenalty > 1.0) {
        // Deduplicate so concurrent GPU threads in pRepeat never race on the same logit index
        const uniqueRecent = Array.from(new Set(this.recentTokens));
        const repU = new ArrayBuffer(8);
        new DataView(repU).setUint32(0, uniqueRecent.length, true);
        new DataView(repU).setFloat32(4, this.repeatPenalty, true);
        dev.queue.writeBuffer(this.repUniformBuf, 0, new Uint8Array(repU));
        dev.queue.writeBuffer(this.repIdsBuf, 0, new Uint32Array(uniqueRecent));
        pass.setPipeline(this.pRepeat);
        pass.setBindGroup(0, this.repBg);
        pass.dispatchWorkgroups(1);
      }

      if (mode === "argmax") {
        pass.setPipeline(this.pArgmax1);
        pass.setBindGroup(0, this.argmax1Bg);
        pass.dispatchWorkgroups(256);

        pass.setPipeline(this.pArgmax2);
        pass.setBindGroup(0, this.argmax2Bg);
        pass.dispatchWorkgroups(1);
      }
    }
    pass.end();

    if (mode === "argmax") {
      enc.copyBufferToBuffer(this.argmaxOutBuf, 0, this.argmaxReadBuf, 0, 4);
      dev.queue.submit([enc.finish()]);
      await this.argmaxReadBuf.mapAsync(1);
      const bestId = new Uint32Array(this.argmaxReadBuf.getMappedRange())[0]!;
      this.argmaxReadBuf.unmap();
      return { tokenId: bestId };
    }
    if (mode === "logits") {
      enc.copyBufferToBuffer(this.logitsBuf, 0, this.logitsReadBuf, 0, cfg.vocabSize * 4);
      dev.queue.submit([enc.finish()]);
      await this.logitsReadBuf.mapAsync(1);
      const out = new Float32Array(this.logitsReadBuf.getMappedRange().slice(0));
      this.logitsReadBuf.unmap();
      return { logits: out };
    }
    dev.queue.submit([enc.finish()]);
    return {};
  }

  private sampleToken(logits: Float32Array, temperature: number, topP: number): number {
    if (temperature <= 0.05) {
      let bestId = -1;
      let bestVal = -Infinity;
      for (let i = 0; i < logits.length; i++) {
        const v = logits[i]!;
        if (Number.isFinite(v) && v > bestVal) {
          bestVal = v;
          bestId = i;
        }
      }
      if (bestId < 0) {
        throw new Error(
          `NioWebGpuRunner: forward pass produced non-finite logits (len=${logits.length}); fall back to wasm-simd`
        );
      }
      return bestId;
    }

    // Top-k=40 + Top-p nucleus sampling (skip non-finite logits so NaN never collapses to token 0)
    const k = Math.min(40, logits.length);
    const top: Array<{ id: number; val: number }> = [];
    for (let i = 0; i < logits.length; i++) {
      const v = logits[i]! / temperature;
      if (!Number.isFinite(v)) continue;
      if (top.length < k) {
        top.push({ id: i, val: v });
        if (top.length === k) top.sort((a, b) => b.val - a.val);
      } else if (v > top[k - 1]!.val) {
        top[k - 1] = { id: i, val: v };
        top.sort((a, b) => b.val - a.val);
      }
    }
    if (top.length === 0) {
      throw new Error(
        `NioWebGpuRunner: forward pass produced non-finite logits (len=${logits.length}); fall back to wasm-simd`
      );
    }
    const maxV = top[0]!.val;
    let sum = 0;
    const probs = top.map((t) => {
      const p = Math.exp(t.val - maxV);
      sum += p;
      return { id: t.id, p };
    });
    if (!Number.isFinite(sum) || sum <= 0) {
      return top[0]!.id;
    }
    let cum = 0;
    const r = Math.random() * Math.min(topP, 1.0);
    for (const item of probs) {
      cum += item.p / sum;
      if (cum >= r) return item.id;
    }
    return probs[0]!.id;
  }

  private prefillChunk(tokenIds: number[], startPos: number): void {
    const dev = this.device!;
    const cfg = this.config!;
    const batchLen = tokenIds.length;
    if (batchLen === 0) return;

    const xHost = new Float32Array(batchLen * cfg.dim);
    const rowTmp = new Float32Array(cfg.dim);
    for (let t = 0; t < batchLen; t++) {
      dequantizeRow(this.embBytes!, tokenIds[t]!, cfg.dim, this.embMeta!.ggmlType, rowTmp);
      xHost.set(rowTmp, t * cfg.dim);
    }
    dev.queue.writeBuffer(this.xBatchBuf, 0, xHost);

    for (const shape of this.batchShapeUniforms.values()) {
      dev.queue.writeBuffer(
        shape.buf,
        0,
        new Uint32Array([shape.rows, shape.blocksPerRow, shape.cols, batchLen])
      );
    }

    const qDim = cfg.nHeads * cfg.headDim;
    const kvDim = cfg.nKvHeads * cfg.headDim;
    dev.queue.writeBuffer(this.addBatchUniformBuf, 0, new Uint32Array([batchLen * cfg.dim]));
    dev.queue.writeBuffer(this.swigluBatchUniformBuf, 0, new Uint32Array([batchLen * cfg.hiddenDim]));
    dev.queue.writeBuffer(this.qBiasBatchUniformBuf, 0, new Uint32Array([qDim, batchLen]));
    dev.queue.writeBuffer(this.kvBiasBatchUniformBuf, 0, new Uint32Array([kvDim, batchLen]));

    const isNeox =
      cfg.arch === "qwen2" ||
      cfg.arch === "qwen2moe" ||
      cfg.arch === "qwen3" ||
      cfg.arch === "qwen3moe" ||
      cfg.arch === "gemma" ||
      cfg.arch === "phi3"
        ? 1
        : 0;
    const ropeBuf = new ArrayBuffer(32);
    const rv = new DataView(ropeBuf);
    rv.setUint32(0, cfg.nHeads, true);
    rv.setUint32(4, cfg.nKvHeads, true);
    rv.setUint32(8, cfg.headDim, true);
    rv.setUint32(12, startPos, true);
    rv.setFloat32(16, cfg.ropeFreqBase, true);
    rv.setUint32(20, isNeox, true);
    rv.setUint32(24, batchLen, true);
    dev.queue.writeBuffer(this.ropeBatchUniformBuf, 0, new Uint8Array(ropeBuf));

    dev.queue.writeBuffer(
      this.attBatchUniformBuf,
      0,
      new Uint32Array([cfg.nHeads, cfg.nKvHeads, cfg.headDim, startPos, batchLen, 0, 0, 0])
    );

    const tTiles = Math.ceil(batchLen / 8);
    const qPairsWg = Math.ceil((cfg.nHeads * (cfg.headDim >> 1)) / 64);
    const addWg = Math.ceil((batchLen * cfg.dim) / 64);
    const hidWg = Math.ceil((batchLen * cfg.hiddenDim) / 64);
    const qWg = Math.ceil(qDim / 64);
    const kvWg = Math.ceil(kvDim / 64);

    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();

    const runBatchLora = (lb?: BatchLoraBinding) => {
      if (!lb) return;
      const u = new ArrayBuffer(32);
      const uv = new DataView(u);
      uv.setUint32(0, lb.inDim, true);
      uv.setUint32(4, lb.outDim, true);
      uv.setUint32(8, lb.rank, true);
      uv.setFloat32(12, lb.scale, true);
      uv.setUint32(16, batchLen, true);
      dev.queue.writeBuffer(lb.uBuf, 0, new Uint8Array(u));
      pass.setPipeline(this.pLoraABatch);
      pass.setBindGroup(0, lb.aBg);
      pass.dispatchWorkgroups(Math.min(lb.rank, 256), 1, batchLen);
      pass.setPipeline(this.pLoraBBatch);
      pass.setBindGroup(0, lb.bBg);
      pass.dispatchWorkgroups(lb.wgCount, 1, batchLen);
    };

    for (let l = 0; l < this.layers.length; l++) {
      const lb = this.layers[l]!;
      pass.setPipeline(this.pRmsNormBatch);
      pass.setBindGroup(0, lb.batchAttnNormBg!);
      pass.dispatchWorkgroups(batchLen);

      pass.setPipeline(lb.qBatch!.pipeline);
      pass.setBindGroup(0, lb.qBatch!.bg);
      pass.dispatchWorkgroups(lb.qBatch!.wgX, lb.qBatch!.wgY, tTiles);
      runBatchLora(lb.qBatchLora);

      pass.setPipeline(lb.kBatch!.pipeline);
      pass.setBindGroup(0, lb.kBatch!.bg);
      pass.dispatchWorkgroups(lb.kBatch!.wgX, lb.kBatch!.wgY, tTiles);
      runBatchLora(lb.kBatchLora);

      pass.setPipeline(lb.vBatch!.pipeline);
      pass.setBindGroup(0, lb.vBatch!.bg);
      pass.dispatchWorkgroups(lb.vBatch!.wgX, lb.vBatch!.wgY, tTiles);
      runBatchLora(lb.vBatchLora);

      if (lb.qBatchBiasBg) {
        pass.setPipeline(this.pBiasAddBatch);
        pass.setBindGroup(0, lb.qBatchBiasBg);
        pass.dispatchWorkgroups(qWg, batchLen);
      }
      if (lb.kBatchBiasBg) {
        pass.setPipeline(this.pBiasAddBatch);
        pass.setBindGroup(0, lb.kBatchBiasBg);
        pass.dispatchWorkgroups(kvWg, batchLen);
      }
      if (lb.vBatchBiasBg) {
        pass.setPipeline(this.pBiasAddBatch);
        pass.setBindGroup(0, lb.vBatchBiasBg);
        pass.dispatchWorkgroups(kvWg, batchLen);
      }
      if (lb.qBatchNormBg) {
        pass.setPipeline(this.pRmsNormHeads);
        pass.setBindGroup(0, lb.qBatchNormBg);
        pass.dispatchWorkgroups(batchLen * cfg.nHeads);
      }
      if (lb.kBatchNormBg) {
        pass.setPipeline(this.pRmsNormHeads);
        pass.setBindGroup(0, lb.kBatchNormBg);
        pass.dispatchWorkgroups(batchLen * cfg.nKvHeads);
      }

      pass.setPipeline(this.pRopeBatch);
      pass.setBindGroup(0, lb.batchRopeBg!);
      pass.dispatchWorkgroups(qPairsWg, batchLen);

      pass.setPipeline(this.pAttBatch);
      pass.setBindGroup(0, lb.batchAttBg!);
      pass.dispatchWorkgroups(cfg.nHeads, batchLen);

      pass.setPipeline(lb.oBatch!.pipeline);
      pass.setBindGroup(0, lb.oBatch!.bg);
      pass.dispatchWorkgroups(lb.oBatch!.wgX, lb.oBatch!.wgY, tTiles);
      runBatchLora(lb.oBatchLora);

      pass.setPipeline(this.pAddVecBatch);
      pass.setBindGroup(0, this.addXbToXBatchBg);
      pass.dispatchWorkgroups(addWg);

      pass.setPipeline(this.pRmsNormBatch);
      pass.setBindGroup(0, lb.batchFfnNormBg!);
      pass.dispatchWorkgroups(batchLen);

      pass.setPipeline(lb.gateBatch!.pipeline);
      pass.setBindGroup(0, lb.gateBatch!.bg);
      pass.dispatchWorkgroups(lb.gateBatch!.wgX, lb.gateBatch!.wgY, tTiles);
      runBatchLora(lb.gateBatchLora);

      pass.setPipeline(lb.upBatch!.pipeline);
      pass.setBindGroup(0, lb.upBatch!.bg);
      pass.dispatchWorkgroups(lb.upBatch!.wgX, lb.upBatch!.wgY, tTiles);
      runBatchLora(lb.upBatchLora);

      pass.setPipeline(this.pSwigluBatch);
      pass.setBindGroup(0, this.swigluBatchBg);
      pass.dispatchWorkgroups(hidWg);

      pass.setPipeline(lb.downBatch!.pipeline);
      pass.setBindGroup(0, lb.downBatch!.bg);
      pass.dispatchWorkgroups(lb.downBatch!.wgX, lb.downBatch!.wgY, tTiles);
      runBatchLora(lb.downBatchLora);

      pass.setPipeline(this.pAddVecBatch);
      pass.setBindGroup(0, this.addXbToXBatchBg);
      pass.dispatchWorkgroups(addWg);
    }

    pass.end();
    dev.queue.submit([enc.finish()]);
  }

  async generateStream(
    prompt: string,
    opts: Required<Pick<GenerateOpts, "maxTokens" | "temperature" | "topP">> & {
      repeatPenalty?: number;
      signal?: AbortSignal;
      onStage?: (stage: string) => void;
    },
    onToken: (token: string) => void
  ): Promise<string> {
    if (!this.device || !this.config || !this.tokenizer) {
      throw new Error("NioWebGpuRunner: model not loaded");
    }

    opts.onStage?.("Evaluating prompt on WebGPU...");
    this.recentTokens = [];
    this.repeatPenalty = opts.repeatPenalty ?? 1.15;
    const promptIds = this.tokenizer.encode(prompt);
    const maxPrompt = Math.min(promptIds.length, MAX_CTX - 16);
    const effectiveIds = promptIds.slice(0, maxPrompt);
    if (effectiveIds.length === 0) {
      this.cachedTokens = [];
      return "";
    }

    // Reuse KV cache for matching prompt prefix across multi-turn chats,
    // leaving at least the final token to evaluate so we obtain `stepOut`.
    let prefixLen = 0;
    const maxReuse = Math.min(this.cachedTokens.length, effectiveIds.length - 1);
    while (prefixLen < maxReuse && this.cachedTokens[prefixLen] === effectiveIds[prefixLen]) {
      prefixLen += 1;
    }
    this.cachedTokens = [];

    const useGpuArgmax = opts.temperature <= 0.05;
    const mode = useGpuArgmax ? "argmax" : "logits";

    let stepOut: { tokenId?: number; logits?: Float32Array } = {};
    const remainingPrompt = effectiveIds.length - prefixLen;
    if (this.canBatchPrefill && remainingPrompt > 1) {
      const prefillEnd = effectiveIds.length - 1;
      for (let start = prefixLen; start < prefillEnd; start += PREFILL_CHUNK) {
        if (opts.signal?.aborted) return "";
        const end = Math.min(start + PREFILL_CHUNK, prefillEnd);
        this.prefillChunk(effectiveIds.slice(start, end), start);
      }
      if (opts.signal?.aborted) return "";
      stepOut = await this.forwardToken(effectiveIds[prefillEnd]!, prefillEnd, mode);
    } else {
      for (let pos = prefixLen; pos < effectiveIds.length; pos++) {
        if (opts.signal?.aborted) return "";
        const isLast = pos === effectiveIds.length - 1;
        stepOut = await this.forwardToken(effectiveIds[pos]!, pos, isLast ? mode : "none");
      }
    }

    opts.onStage?.("Streaming on WebGPU...");
    this.tokenizer.resetDecodeState();
    let fullText = "";
    const evaluatedIds = [...effectiveIds];
    let pos = effectiveIds.length;

    for (let step = 0; step < opts.maxTokens && pos < MAX_CTX; step++) {
      if (opts.signal?.aborted) break;
      const nextId =
        stepOut.tokenId !== undefined
          ? stepOut.tokenId
          : stepOut.logits
            ? this.sampleToken(stepOut.logits, opts.temperature, opts.topP)
            : -1;
      if (nextId < 0 || nextId === this.config.eosId || this.tokenizer.isStopToken(nextId)) break;
      this.recentTokens.push(nextId);
      if (this.recentTokens.length > 64) {
        this.recentTokens.shift();
      }

      const piece = this.tokenizer.decodeToken(nextId);
      if (piece) {
        fullText += piece;
        if (fullText.slice(-16).includes("<|im_end|>")) break;
        onToken(piece);
      }
      stepOut = await this.forwardToken(nextId, pos, mode);
      evaluatedIds.push(nextId);
      pos += 1;
    }

    if (!opts.signal?.aborted) {
      this.cachedTokens = evaluatedIds;
    }
    return fullText;
  }

  async unload(): Promise<void> {
    this.releaseModelBuffers();
  }
}

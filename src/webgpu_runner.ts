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
} from "./gguf_parser.js";
import { parseGgufLora, type ParsedLoraAdapter } from "./lora.js";
import type { GenerateOpts } from "./types.js";
import {
  SHADER_ADD_VEC,
  SHADER_ARGMAX_STAGE1,
  SHADER_ARGMAX_STAGE2,
  SHADER_GQA_ATTENTION,
  SHADER_LORA_DELTA,
  SHADER_MATVEC_IQ3_XXS,
  SHADER_MATVEC_IQ4_NL,
  SHADER_MATVEC_Q4_K,
  SHADER_MATVEC_Q5_0,
  SHADER_MATVEC_Q6_K,
  SHADER_MATVEC_Q8_0,
  SHADER_REPEAT_PENALTY,
  SHADER_RMSNORM,
  SHADER_ROPE_AND_CACHE,
  SHADER_SWIGLU,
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
  createBuffer(desc: { size: number; usage: number }): GpuBufferLike;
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

interface UploadedTensor {
  meta: GgufTensorMeta;
  buffer: GpuBufferLike;
}

interface MatvecBinding {
  pipeline: GpuComputePipelineLike;
  bg: GpuBindGroupLike;
  wgCount: number;
}

interface LoraBinding {
  bg: GpuBindGroupLike;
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

  private ropeUniformBuf!: GpuBufferLike;
  private attUniformBuf!: GpuBufferLike;

  private pRmsNorm!: GpuComputePipelineLike;
  private pAddVec!: GpuComputePipelineLike;
  private pSwiglu!: GpuComputePipelineLike;
  private pRope!: GpuComputePipelineLike;
  private pAtt!: GpuComputePipelineLike;
  private pLora!: GpuComputePipelineLike;
  private pRepeat!: GpuComputePipelineLike;
  private pArgmax1!: GpuComputePipelineLike;
  private pArgmax2!: GpuComputePipelineLike;

  private matvecPipelines = new Map<number, GpuComputePipelineLike>();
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

  private createBuf(size: number, usage: number, initial?: Uint8Array): GpuBufferLike {
    const dev = this.device!;
    const aligned = Math.max(4, (size + 3) & ~3);
    const buf = dev.createBuffer({ size: aligned, usage });
    if (initial) {
      if (initial.byteLength === aligned) {
        dev.queue.writeBuffer(buf, 0, initial);
      } else {
        const padded = new Uint8Array(aligned);
        padded.set(initial);
        dev.queue.writeBuffer(buf, 0, padded);
      }
    }
    this.allBuffers.push(buf);
    return buf;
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

  async load(_modelId: string, modelBytes: Uint8Array, loraBytes?: Uint8Array): Promise<void> {
    await this.unload();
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

    const maxBinding = adapter.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
    const maxBuf = adapter.limits?.maxBufferSize ?? 256 * 1024 * 1024;
    this.device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: maxBinding,
        maxBufferSize: maxBuf,
      },
    });

    const parsed = parseGguf(modelBytes);
    this.config = parsed.config;
    this.tokenizer = new GgufBpeTokenizer(parsed.tokens, parsed.merges, parsed.tokenTypes);

    // Compile shaders
    this.matvecPipelines.set(GGML_TYPE_Q4_K, this.makePipeline(SHADER_MATVEC_Q4_K));
    this.matvecPipelines.set(GGML_TYPE_Q6_K, this.makePipeline(SHADER_MATVEC_Q6_K));
    this.matvecPipelines.set(GGML_TYPE_Q5_0, this.makePipeline(SHADER_MATVEC_Q5_0));
    this.matvecPipelines.set(GGML_TYPE_Q8_0, this.makePipeline(SHADER_MATVEC_Q8_0));
    this.matvecPipelines.set(GGML_TYPE_IQ4_NL, this.makePipeline(SHADER_MATVEC_IQ4_NL));
    this.matvecPipelines.set(GGML_TYPE_IQ3_XXS, this.makePipeline(SHADER_MATVEC_IQ3_XXS));
    this.pRmsNorm = this.makePipeline(SHADER_RMSNORM);
    this.pAddVec = this.makePipeline(SHADER_ADD_VEC);
    this.pSwiglu = this.makePipeline(SHADER_SWIGLU);
    this.pRope = this.makePipeline(SHADER_ROPE_AND_CACHE);
    this.pAtt = this.makePipeline(SHADER_GQA_ATTENTION);
    this.pLora = this.makePipeline(SHADER_LORA_DELTA);
    this.pRepeat = this.makePipeline(SHADER_REPEAT_PENALTY);
    this.pArgmax1 = this.makePipeline(SHADER_ARGMAX_STAGE1);
    this.pArgmax2 = this.makePipeline(SHADER_ARGMAX_STAGE2);

    let loraAdapter: ParsedLoraAdapter | null = null;
    if (loraBytes && loraBytes.byteLength > 0) {
      try {
        loraAdapter = parseGgufLora(loraBytes);
      } catch {
        loraAdapter = null;
      }
    }

    // Upload tensors (skip uploading token_embd unless tied as output.weight)
    const hasExplicitOutput = parsed.tensors.has("output.weight");
    const uploaded = new Map<string, UploadedTensor>();

    for (const [name, meta] of parsed.tensors.entries()) {
      const start = parsed.tensorDataOffset + meta.offset;
      const slice = modelBytes.subarray(start, start + meta.byteLength);
      if (name === "token_embd.weight") {
        this.embMeta = meta;
        this.embBytes = slice;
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

    const dimUniformBuf = this.makeUniformU32([cfg.dim]);
    const hiddenUniformBuf = this.makeUniformU32([cfg.hiddenDim]);
    const qBiasUniformBuf = this.makeUniformU32([qDim]);
    const kvBiasUniformBuf = this.makeUniformU32([kvDim]);

    this.ropeUniformBuf = this.createBuf(24, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST);
    this.attUniformBuf = this.createBuf(16, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST);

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
        const uBuf = this.createBuf(16, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST, new Uint8Array(uData));
        const aBuf = this.createBuf(
          pair.aF32.byteLength,
          GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
          new Uint8Array(pair.aF32.buffer, pair.aF32.byteOffset, pair.aF32.byteLength)
        );
        const bBuf = this.createBuf(
          pair.bF32.byteLength,
          GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
          new Uint8Array(pair.bF32.buffer, pair.bF32.byteOffset, pair.bF32.byteLength)
        );
        const bg = this.device!.createBindGroup({
          layout: this.pLora.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: aBuf } },
            { binding: 2, resource: { buffer: bBuf } },
            { binding: 3, resource: { buffer: inBuf } },
            { binding: 4, resource: { buffer: outBuf } },
          ],
        });
        return { bg, wgCount: Math.ceil(pair.outDim / 64) };
      };

      this.layers.push({
        attnNormBg,
        qMatvec: this.bindMatvec(req(`${p}.attn_q.weight`), this.xbBuf, this.qBuf),
        kMatvec: this.bindMatvec(req(`${p}.attn_k.weight`), this.xbBuf, this.kBuf),
        vMatvec: this.bindMatvec(req(`${p}.attn_v.weight`), this.xbBuf, this.vBuf),
        qLora: makeLoraBg(`${p}.attn_q.weight`, this.xbBuf, this.qBuf),
        kLora: makeLoraBg(`${p}.attn_k.weight`, this.xbBuf, this.kBuf),
        vLora: makeLoraBg(`${p}.attn_v.weight`, this.xbBuf, this.vBuf),
        qBiasBg: makeBiasBg(`${p}.attn_q.bias`, this.qBuf, qBiasUniformBuf),
        kBiasBg: makeBiasBg(`${p}.attn_k.bias`, this.kBuf, kvBiasUniformBuf),
        vBiasBg: makeBiasBg(`${p}.attn_v.bias`, this.vBuf, kvBiasUniformBuf),
        ropeBg,
        attBg,
        oMatvec: this.bindMatvec(req(`${p}.attn_output.weight`), this.xb2Buf, this.xbBuf),
        oLora: makeLoraBg(`${p}.attn_output.weight`, this.xb2Buf, this.xbBuf),
        ffnNormBg,
        gateMatvec: this.bindMatvec(req(`${p}.ffn_gate.weight`), this.xbBuf, this.hbBuf),
        upMatvec: this.bindMatvec(req(`${p}.ffn_up.weight`), this.xbBuf, this.hb2Buf),
        downMatvec: this.bindMatvec(req(`${p}.ffn_down.weight`), this.hbBuf, this.xbBuf),
        gateLora: makeLoraBg(`${p}.ffn_gate.weight`, this.xbBuf, this.hbBuf),
        upLora: makeLoraBg(`${p}.ffn_up.weight`, this.xbBuf, this.hb2Buf),
        downLora: makeLoraBg(`${p}.ffn_down.weight`, this.hbBuf, this.xbBuf),
      });
    }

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
      cfg.arch === "qwen2" || cfg.arch === "qwen2moe" || cfg.arch === "gemma" || cfg.arch === "phi3"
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

    for (let l = 0; l < this.layers.length; l++) {
      const lb = this.layers[l]!;
      pass.setPipeline(this.pRmsNorm);
      pass.setBindGroup(0, lb.attnNormBg);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(lb.qMatvec.pipeline);
      pass.setBindGroup(0, lb.qMatvec.bg);
      pass.dispatchWorkgroups(lb.qMatvec.wgCount);
      if (lb.qLora) {
        pass.setPipeline(this.pLora);
        pass.setBindGroup(0, lb.qLora.bg);
        pass.dispatchWorkgroups(lb.qLora.wgCount);
      }

      pass.setPipeline(lb.kMatvec.pipeline);
      pass.setBindGroup(0, lb.kMatvec.bg);
      pass.dispatchWorkgroups(lb.kMatvec.wgCount);
      if (lb.kLora) {
        pass.setPipeline(this.pLora);
        pass.setBindGroup(0, lb.kLora.bg);
        pass.dispatchWorkgroups(lb.kLora.wgCount);
      }

      pass.setPipeline(lb.vMatvec.pipeline);
      pass.setBindGroup(0, lb.vMatvec.bg);
      pass.dispatchWorkgroups(lb.vMatvec.wgCount);
      if (lb.vLora) {
        pass.setPipeline(this.pLora);
        pass.setBindGroup(0, lb.vLora.bg);
        pass.dispatchWorkgroups(lb.vLora.wgCount);
      }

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

      pass.setPipeline(this.pRope);
      pass.setBindGroup(0, lb.ropeBg);
      pass.dispatchWorkgroups(qPairsWg);

      pass.setPipeline(this.pAtt);
      pass.setBindGroup(0, lb.attBg);
      pass.dispatchWorkgroups(cfg.nHeads);

      pass.setPipeline(lb.oMatvec.pipeline);
      pass.setBindGroup(0, lb.oMatvec.bg);
      pass.dispatchWorkgroups(lb.oMatvec.wgCount);
      if (lb.oLora) {
        pass.setPipeline(this.pLora);
        pass.setBindGroup(0, lb.oLora.bg);
        pass.dispatchWorkgroups(lb.oLora.wgCount);
      }

      pass.setPipeline(this.pAddVec);
      pass.setBindGroup(0, this.addXbToXBg);
      pass.dispatchWorkgroups(dimWg);

      pass.setPipeline(this.pRmsNorm);
      pass.setBindGroup(0, lb.ffnNormBg);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(lb.gateMatvec.pipeline);
      pass.setBindGroup(0, lb.gateMatvec.bg);
      pass.dispatchWorkgroups(lb.gateMatvec.wgCount);
      if (lb.gateLora) {
        pass.setPipeline(this.pLora);
        pass.setBindGroup(0, lb.gateLora.bg);
        pass.dispatchWorkgroups(lb.gateLora.wgCount);
      }

      pass.setPipeline(lb.upMatvec.pipeline);
      pass.setBindGroup(0, lb.upMatvec.bg);
      pass.dispatchWorkgroups(lb.upMatvec.wgCount);
      if (lb.upLora) {
        pass.setPipeline(this.pLora);
        pass.setBindGroup(0, lb.upLora.bg);
        pass.dispatchWorkgroups(lb.upLora.wgCount);
      }

      pass.setPipeline(this.pSwiglu);
      pass.setBindGroup(0, this.swigluBg);
      pass.dispatchWorkgroups(hidWg);

      pass.setPipeline(lb.downMatvec.pipeline);
      pass.setBindGroup(0, lb.downMatvec.bg);
      pass.dispatchWorkgroups(lb.downMatvec.wgCount);
      if (lb.downLora) {
        pass.setPipeline(this.pLora);
        pass.setBindGroup(0, lb.downLora.bg);
        pass.dispatchWorkgroups(lb.downLora.wgCount);
      }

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

      if (mode === "argmax") {
        if (this.recentTokens.length > 0) {
          const repU = new ArrayBuffer(8);
          new DataView(repU).setUint32(0, this.recentTokens.length, true);
          new DataView(repU).setFloat32(4, 1.12, true);
          dev.queue.writeBuffer(this.repUniformBuf, 0, new Uint8Array(repU));
          dev.queue.writeBuffer(this.repIdsBuf, 0, new Uint32Array(this.recentTokens));
          pass.setPipeline(this.pRepeat);
          pass.setBindGroup(0, this.repBg);
          pass.dispatchWorkgroups(1);
        }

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
      let bestId = 0;
      let bestVal = logits[0] ?? -Infinity;
      for (let i = 1; i < logits.length; i++) {
        if (logits[i]! > bestVal) {
          bestVal = logits[i]!;
          bestId = i;
        }
      }
      return bestId;
    }

    // Top-k=40 + Top-p nucleus sampling
    const k = Math.min(40, logits.length);
    const top: Array<{ id: number; val: number }> = [];
    for (let i = 0; i < logits.length; i++) {
      const v = logits[i]! / temperature;
      if (top.length < k) {
        top.push({ id: i, val: v });
        if (top.length === k) top.sort((a, b) => b.val - a.val);
      } else if (v > top[k - 1]!.val) {
        top[k - 1] = { id: i, val: v };
        top.sort((a, b) => b.val - a.val);
      }
    }
    const maxV = top[0]!.val;
    let sum = 0;
    const probs = top.map((t) => {
      const p = Math.exp(t.val - maxV);
      sum += p;
      return { id: t.id, p };
    });
    let cum = 0;
    const r = Math.random() * Math.min(topP, 1.0);
    for (const item of probs) {
      cum += item.p / sum;
      if (cum >= r) return item.id;
    }
    return probs[0]!.id;
  }

  async generateStream(
    prompt: string,
    opts: Required<Pick<GenerateOpts, "maxTokens" | "temperature" | "topP">> & {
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
    const promptIds = this.tokenizer.encode(prompt);
    const maxPrompt = Math.min(promptIds.length, MAX_CTX - 16);

    const useGpuArgmax = opts.temperature <= 0.25;
    const mode = useGpuArgmax ? "argmax" : "logits";

    let stepOut: { tokenId?: number; logits?: Float32Array } = {};
    for (let pos = 0; pos < maxPrompt; pos++) {
      if (opts.signal?.aborted) return "";
      const isLast = pos === maxPrompt - 1;
      stepOut = await this.forwardToken(promptIds[pos]!, pos, isLast ? mode : "none");
    }

    opts.onStage?.("Streaming on WebGPU...");
    let fullText = "";
    let pos = maxPrompt;

    for (let step = 0; step < opts.maxTokens && pos < MAX_CTX; step++) {
      if (opts.signal?.aborted) break;
      const nextId =
        stepOut.tokenId !== undefined
          ? stepOut.tokenId
          : stepOut.logits
            ? this.sampleToken(stepOut.logits, opts.temperature, opts.topP)
            : -1;
      if (nextId < 0 || nextId === this.config.eosId) break;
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
      pos += 1;
    }
    return fullText;
  }

  async unload(): Promise<void> {
    for (const b of this.allBuffers) {
      b.destroy();
    }
    this.allBuffers = [];
    this.layers = [];
    this.device?.destroy();
    this.device = null;
    this.config = null;
    this.tokenizer = null;
    this.info = null;
  }
}

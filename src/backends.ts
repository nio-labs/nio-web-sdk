import type {
  BrowserCapabilities,
  DevicePref,
  GenerateOpts,
  WebBackendKind,
} from "./types.js";
import { ensureGgufLoraBytes } from "./lora.js";

/**
 * Minimal runtime adapter interface implemented by WASM SIMD (`wllama`) and WebGPU backends.
 */
export interface WebInferenceBackend {
  readonly kind: WebBackendKind;
  load(params: {
    modelId: string;
    modelBytes?: Uint8Array;
    modelFile?: Blob;
    loraBytes?: Uint8Array;
    threads: number;
  }): Promise<void>;
  generateStream(
    prompt: string,
    opts: Required<Pick<GenerateOpts, "maxTokens" | "temperature" | "topP">> & {
      repeatPenalty?: number;
      signal?: AbortSignal;
      onStage?: (stage: string) => void;
    },
    onToken: (token: string) => void
  ): Promise<string>;
  unload(): Promise<void>;
}

/**
 * Minimal structural type for `@wllama/wllama` so `@nio-labs/web-sdk` does not hard-bundle
 * a specific `wllama` version unless installed by the host app.
 */
export interface WllamaLike {
  loadModel(blobs: Blob[], config?: Record<string, unknown>): Promise<void>;
  // Supports both @wllama/wllama v4.x (`createCompletion(options)`) and v2.x (`createCompletion(prompt, opts)`)
  createCompletion(promptOrOptions: any, opts?: any): Promise<any>;
  exit(): Promise<void>;
}

export type WllamaFactory = (paths: Record<string, string>) => Promise<WllamaLike> | WllamaLike;

export interface WasmSimdOptions {
  wasmPaths?: Record<string, string>;
  wllamaFactory?: WllamaFactory;
  nCtx?: number;
  nBatch?: number;
  threads?: number;
}

/**
 * Universal `.gguf` + LoRA baseline using `wllama` / `llama.cpp` WASM SIMD.
 * Uses multi-threaded `SharedArrayBuffer` when `crossOriginIsolated` (COOP/COEP) is active.
 */
export class WasmSimdBackend implements WebInferenceBackend {
  readonly kind = "wasm-simd" as const;
  private instance: WllamaLike | null = null;

  constructor(private readonly options: WasmSimdOptions = {}) {}

  async load(params: {
    modelId: string;
    modelBytes?: Uint8Array;
    modelFile?: Blob;
    loraBytes?: Uint8Array;
    threads: number;
  }): Promise<void> {
    await this.unload();
    const factory = this.options.wllamaFactory ?? (await defaultWllamaFactory());
    const wasmPaths = this.options.wasmPaths ?? {
      default: "/wasm/wllama.wasm",
      "single-thread/wllama.wasm": "/wasm/single-thread/wllama.wasm",
      "multi-thread/wllama.wasm": "/wasm/multi-thread/wllama.wasm",
    };
    const wllama = await factory(wasmPaths);
    const blob =
      params.modelFile ??
      new Blob([(params.modelBytes ?? new Uint8Array()) as unknown as BlobPart], {
        type: "application/octet-stream",
      });
    const threads =
      this.options.threads !== undefined
        ? Math.max(1, Math.floor(this.options.threads))
        : params.threads;
    const loadParams: Record<string, unknown> = {
      n_threads: threads,
      n_ctx: this.options.nCtx ?? 2048,
      n_batch: this.options.nBatch ?? 512,
      n_gpu_layers: 0,
    };
    if (params.loraBytes && params.loraBytes.byteLength > 0) {
      const ggufLora = await ensureGgufLoraBytes(params.loraBytes);
      const loraBlob = new Blob([ggufLora as unknown as BlobPart], {
        type: "application/octet-stream",
      });
      loadParams.lora_adapters = [{ blob: loraBlob, scale: 1.0 }];
    }
    try {
      await wllama.loadModel([blob], loadParams);
    } catch (err) {
      if (loadParams.lora_adapters) {
        console.warn("[WasmSimdBackend] LoRA load failed, retrying base model:", err);
        delete loadParams.lora_adapters;
        await wllama.loadModel([blob], loadParams);
      } else {
        throw err;
      }
    }
    this.instance = wllama;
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
    if (!this.instance) {
      throw new Error("WasmSimdBackend: model not loaded");
    }
    opts.onStage?.("Evaluating prompt (prefill)...");
    const decoder = new TextDecoder();
    const internalAbort = new AbortController();
    const onExternalAbort = () => internalAbort.abort();
    opts.signal?.addEventListener("abort", onExternalAbort, { once: true });

    let fullText = "";
    let firstToken = true;
    try {
      if (this.instance.createCompletion.length <= 1) {
        // @wllama/wllama v4.x OAI-compatible single-argument API
        await this.instance.createCompletion({
          prompt,
          stream: true,
          max_tokens: opts.maxTokens,
          temperature: opts.temperature,
          top_p: opts.topP,
          stop: ["<|im_end|>"],
          abortSignal: internalAbort.signal,
          onData: (chunk: { choices?: Array<{ text?: string }> }) => {
            const piece = chunk?.choices?.[0]?.text ?? "";
            if (firstToken && piece) {
              firstToken = false;
              opts.onStage?.("Streaming tokens...");
            }
            if (piece) {
              fullText += piece;
              onToken(piece);
            }
          },
        });
      } else {
        // @wllama/wllama v2.x legacy two-argument API
        await this.instance.createCompletion(prompt, {
          nPredict: opts.maxTokens,
          useCache: true,
          abortSignal: internalAbort.signal,
          sampling: {
            temp: opts.temperature,
            top_p: opts.topP,
            penalty_repeat: opts.repeatPenalty ?? 1.12,
            penalty_last_n: 64,
          },
          onNewToken: (_token: number, piece: Uint8Array, currentText: string) => {
            if (firstToken) {
              firstToken = false;
              opts.onStage?.("Streaming tokens...");
            }
            if (currentText.slice(-16).includes("<|im_end|>")) {
              internalAbort.abort();
              return;
            }
            const chunk = decoder.decode(piece, { stream: true });
            if (chunk) {
              fullText += chunk;
              onToken(chunk);
            }
          },
        });
      }
    } catch (err) {
      if (!internalAbort.signal.aborted) {
        throw err;
      }
    } finally {
      opts.signal?.removeEventListener("abort", onExternalAbort);
    }
    const tail = decoder.decode();
    if (tail) {
      fullText += tail;
      onToken(tail);
    }
    return fullText;
  }

  async unload(): Promise<void> {
    if (this.instance) {
      await this.instance.exit();
      this.instance = null;
    }
  }
}

async function defaultWllamaFactory(): Promise<WllamaFactory> {
  // Dynamic import keeps `@wllama/wllama` optional at bundle time.
  const modName = "@wllama/wllama";
  const mod = (await import(/* @vite-ignore */ modName)) as {
    Wllama: new (paths: Record<string, string>) => WllamaLike;
  };
  return (paths) => new mod.Wllama(paths);
}

export interface WebGpuRunner {
  load(modelId: string, modelBytes: Uint8Array, loraBytes?: Uint8Array): Promise<void>;
  loadFromFile?(modelId: string, modelFile: Blob, loraBytes?: Uint8Array): Promise<void>;
  generateStream(
    prompt: string,
    opts: Required<Pick<GenerateOpts, "maxTokens" | "temperature" | "topP">> & {
      repeatPenalty?: number;
      signal?: AbortSignal;
      onStage?: (stage: string) => void;
    },
    onToken: (token: string) => void
  ): Promise<string>;
  unload(): Promise<void>;
}

/**
 * WebGPU (`navigator.gpu`) backend for desktop `1.5B+` tiers (`Mink 1.5B`, `Mink Pro 3B`).
 */
export class WebGpuBackend implements WebInferenceBackend {
  readonly kind = "webgpu" as const;

  constructor(private readonly runner?: WebGpuRunner) {}

  static async probeSupport(): Promise<{
    supported: boolean;
    reason: NonNullable<BrowserCapabilities["webGpuReason"]>;
  }> {
    if (typeof globalThis !== "undefined" && "isSecureContext" in globalThis && !globalThis.isSecureContext) {
      return { supported: false, reason: "insecure-context" };
    }
    if (typeof navigator === "undefined" || !("gpu" in navigator)) {
      return { supported: false, reason: "no-navigator-gpu" };
    }
    try {
      const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
      const adapter = await gpu?.requestAdapter();
      return adapter
        ? { supported: true, reason: "ready" }
        : { supported: false, reason: "no-adapter" };
    } catch {
      return { supported: false, reason: "error" };
    }
  }

  static async isSupported(): Promise<boolean> {
    return (await WebGpuBackend.probeSupport()).supported;
  }

  async load(params: {
    modelId: string;
    modelBytes?: Uint8Array;
    modelFile?: Blob;
    loraBytes?: Uint8Array;
    threads: number;
  }): Promise<void> {
    if (!this.runner) {
      throw new Error(
        "WebGpuBackend requires a configured WebGpuRunner; falling back to wasm-simd is recommended"
      );
    }
    if (params.modelFile && this.runner.loadFromFile) {
      await this.runner.loadFromFile(params.modelId, params.modelFile, params.loraBytes);
      return;
    }
    const bytes =
      params.modelBytes ??
      (params.modelFile ? new Uint8Array(await params.modelFile.arrayBuffer()) : undefined);
    if (!bytes) {
      throw new Error("WebGpuBackend: missing model bytes or file");
    }
    await this.runner.load(params.modelId, bytes, params.loraBytes);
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
    if (!this.runner) {
      throw new Error("WebGpuBackend: runner not configured");
    }
    return this.runner.generateStream(prompt, opts, onToken);
  }

  async unload(): Promise<void> {
    await this.runner?.unload();
  }
}

/**
 * Probes browser runtime capabilities including COOP/COEP (`crossOriginIsolated`),
 * `SharedArrayBuffer`, WASM SIMD, WebGPU, OPFS, and mobile RAM constraints.
 */
export async function detectBrowserCapabilities(): Promise<BrowserCapabilities> {
  const crossOriginIsolated =
    typeof globalThis !== "undefined" && Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated);
  const sharedArrayBuffer = typeof SharedArrayBuffer !== "undefined";
  const webGpuProbe = await WebGpuBackend.probeSupport();
  const webGpu = webGpuProbe.supported;
  const opfs =
    typeof navigator !== "undefined" &&
    Boolean(navigator.storage && "getDirectory" in navigator.storage);
  const indexedDb = typeof indexedDB !== "undefined";
  const ua = typeof navigator !== "undefined" ? navigator.userAgent : "";
  const isLikelyMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(ua);

  // Minimal 16-byte WASM module containing a v128.const SIMD instruction.
  const simdProbe = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
    0x03, 0x02, 0x01, 0x00, 0x0a, 0x16, 0x01, 0x14, 0x00, 0xfd, 0x0c, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b,
  ]);
  const wasmSimd =
    typeof WebAssembly !== "undefined" &&
    typeof WebAssembly.validate === "function" &&
    WebAssembly.validate(simdProbe);

  return {
    crossOriginIsolated,
    sharedArrayBuffer,
    wasmSimd,
    webGpu,
    webGpuReason: webGpuProbe.reason,
    opfs,
    indexedDb,
    isLikelyMobile,
    recommendedMaxRamMb: isLikelyMobile ? 1024 : 4096,
  };
}

export function selectBackendKind(
  devicePref: DevicePref,
  _preferred: WebBackendKind,
  caps: BrowserCapabilities,
  hasWebGpuRunner: boolean
): WebBackendKind {
  if (devicePref === "cpu") return "wasm-simd";
  if (caps.webGpu && hasWebGpuRunner) return "webgpu";
  return "wasm-simd";
}

/**
 * Picks a physical-core-aware WASM pthread count to avoid Hyper-Threading
 * contention on memory-bandwidth-bound quantized matvec kernels.
 */
export function recommendedWasmThreads(
  hardwareConcurrency: number | undefined,
  crossOriginIsolated: boolean,
  sharedArrayBuffer: boolean
): number {
  if (!crossOriginIsolated || !sharedArrayBuffer) return 1;
  const cores =
    typeof hardwareConcurrency === "number" && Number.isFinite(hardwareConcurrency) && hardwareConcurrency > 0
      ? Math.floor(hardwareConcurrency)
      : 4;
  return cores >= 8 ? Math.min(6, Math.floor(cores / 2)) : Math.min(cores, 4);
}

export const RECOMMENDED_COOP_COEP_HEADERS = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
} as const;

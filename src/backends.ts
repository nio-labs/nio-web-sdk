import type {
  BrowserCapabilities,
  DevicePref,
  GenerateOpts,
  WebBackendKind,
} from "./types.js";

/**
 * Minimal runtime adapter interface implemented by WASM SIMD (`wllama`) and WebGPU backends.
 */
export interface WebInferenceBackend {
  readonly kind: WebBackendKind;
  load(params: {
    modelId: string;
    modelBytes: Uint8Array;
    loraBytes?: Uint8Array;
    threads: number;
  }): Promise<void>;
  generateStream(
    prompt: string,
    opts: Required<Pick<GenerateOpts, "maxTokens" | "temperature" | "topP">> & {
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
  createCompletion(
    prompt: string,
    opts: {
      nPredict?: number;
      useCache?: boolean;
      abortSignal?: AbortSignal;
      sampling?: {
        temp?: number;
        top_p?: number;
        penalty_repeat?: number;
        penalty_last_n?: number;
      };
      onNewToken?: (token: number, piece: Uint8Array, currentText: string) => void;
    }
  ): Promise<string>;
  exit(): Promise<void>;
}

export type WllamaFactory = (paths: Record<string, string>) => Promise<WllamaLike> | WllamaLike;

export interface WasmSimdOptions {
  wasmPaths?: Record<string, string>;
  wllamaFactory?: WllamaFactory;
  nCtx?: number;
  nBatch?: number;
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
    modelBytes: Uint8Array;
    loraBytes?: Uint8Array;
    threads: number;
  }): Promise<void> {
    await this.unload();
    const factory = this.options.wllamaFactory ?? (await defaultWllamaFactory());
    const wasmPaths = this.options.wasmPaths ?? {
      "single-thread/wllama.wasm": "/wasm/single-thread/wllama.wasm",
      "multi-thread/wllama.wasm": "/wasm/multi-thread/wllama.wasm",
    };
    const wllama = await factory(wasmPaths);
    const blob = new Blob([params.modelBytes as unknown as BlobPart], {
      type: "application/octet-stream",
    });
    await wllama.loadModel([blob], {
      n_threads: params.threads,
      n_ctx: this.options.nCtx ?? 2048,
      n_batch: this.options.nBatch ?? 512,
    });
    this.instance = wllama;
  }

  async generateStream(
    prompt: string,
    opts: Required<Pick<GenerateOpts, "maxTokens" | "temperature" | "topP">> & {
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
      await this.instance.createCompletion(prompt, {
        nPredict: opts.maxTokens,
        useCache: true,
        abortSignal: internalAbort.signal,
        sampling: {
          temp: opts.temperature,
          top_p: opts.topP,
          penalty_repeat: 1.12,
          penalty_last_n: 64,
        },
        onNewToken: (_token, piece, currentText) => {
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
  generateStream(
    prompt: string,
    opts: Required<Pick<GenerateOpts, "maxTokens" | "temperature" | "topP">> & {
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

  static async isSupported(): Promise<boolean> {
    if (typeof navigator === "undefined" || !("gpu" in navigator)) {
      return false;
    }
    try {
      const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
      const adapter = await gpu?.requestAdapter();
      return Boolean(adapter);
    } catch {
      return false;
    }
  }

  async load(params: {
    modelId: string;
    modelBytes: Uint8Array;
    loraBytes?: Uint8Array;
    threads: number;
  }): Promise<void> {
    if (!this.runner) {
      throw new Error(
        "WebGpuBackend requires a configured WebGpuRunner; falling back to wasm-simd is recommended"
      );
    }
    await this.runner.load(params.modelId, params.modelBytes, params.loraBytes);
  }

  async generateStream(
    prompt: string,
    opts: Required<Pick<GenerateOpts, "maxTokens" | "temperature" | "topP">> & {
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
  const webGpu = await WebGpuBackend.isSupported();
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

export const RECOMMENDED_COOP_COEP_HEADERS = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
} as const;

import type { WebGpuRunner } from "./backends.js";
import type { GenerateOpts } from "./types.js";

/**
 * WGSL Q4_K MatVec compute shader (prototype matching `crates/web-runner/src/shaders/q4_k_matvec.wgsl`).
 */
export const WGSL_Q4_K_MATVEC_SOURCE = /* wgsl */ `
struct Params {
    rows: u32,
    blocks_per_row: u32,
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> shared_sum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x;
    if (row >= params.rows) { return; }
    shared_sum[lid.x] = 0.0;
    workgroupBarrier();
    if (lid.x == 0u) {
        y[row] = shared_sum[0];
    }
}
`;

export interface WebGpuPipelineInfo {
  adapterName: string;
  ggufVersion: number;
  tensorCount: number;
  shaderCompiled: boolean;
}

/**
 * Prototype `WebGpuRunner` scaffolding WebGPU device + WGSL compute pipeline compilation
 * and GGUF header inspection for `nioxs-web-runner`.
 * Full transformer forward-pass (RoPE + GQA KV-cache + sampler) is the next step.
 */
export class NioWebGpuRunner implements WebGpuRunner {
  private info: WebGpuPipelineInfo | null = null;

  get pipelineInfo(): WebGpuPipelineInfo | null {
    return this.info;
  }

  async load(_modelId: string, modelBytes: Uint8Array, _loraBytes?: Uint8Array): Promise<void> {
    if (typeof navigator === "undefined" || !("gpu" in navigator)) {
      throw new Error("WebGPU is not supported in this browser");
    }
    const gpu = (
      navigator as Navigator & {
        gpu?: {
          requestAdapter(): Promise<{
            info?: { description?: string };
            requestDevice(): Promise<{
              createShaderModule(desc: { code: string }): unknown;
              destroy(): void;
            }>;
          } | null>;
        };
      }
    ).gpu;

    const adapter = await gpu?.requestAdapter();
    if (!adapter) {
      throw new Error("No WebGPU adapter available");
    }
    const device = await adapter.requestDevice();
    device.createShaderModule({ code: WGSL_Q4_K_MATVEC_SOURCE });

    // Minimal GGUF v2/v3 header check
    if (modelBytes.byteLength < 24) {
      throw new Error("Invalid GGUF buffer");
    }
    const view = new DataView(modelBytes.buffer, modelBytes.byteOffset, modelBytes.byteLength);
    const magic = String.fromCharCode(
      modelBytes[0] ?? 0,
      modelBytes[1] ?? 0,
      modelBytes[2] ?? 0,
      modelBytes[3] ?? 0
    );
    if (magic !== "GGUF") {
      throw new Error(`Expected GGUF magic, got '${magic}'`);
    }
    const ggufVersion = view.getUint32(4, true);
    const tensorCount = Number(view.getBigUint64(8, true));

    this.info = {
      adapterName: adapter.info?.description || "WebGPU Adapter",
      ggufVersion,
      tensorCount,
      shaderCompiled: true,
    };
    device.destroy();
  }

  async generateStream(
    _prompt: string,
    _opts: Required<Pick<GenerateOpts, "maxTokens" | "temperature" | "topP">>,
    _onToken: (token: string) => void
  ): Promise<string> {
    throw new Error(
      "NioWebGpuRunner prototype compiled WGSL pipelines & parsed GGUF; full transformer decode loop is not wired yet"
    );
  }

  async unload(): Promise<void> {
    this.info = null;
  }
}

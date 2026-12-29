/**
 * Shared TypeScript types & `NioEngine` contract for `@nio-labs/web-sdk`.
 * Mirrors the 6 primitives in `nioxs-sdk` and `nioxs-ffi`.
 */

export type DevicePref = "auto" | "gpu" | "cpu";
export type WebBackendKind = "webgpu" | "wasm-simd";
export type ModelFamily = "orca" | "mink" | "owl" | "rhino" | "companion" | "lora_bundle";

export interface ArtifactSpec {
  id: string;
  filename: string;
  url: string;
  sha256: string;
  sizeBytes: number;
}

export interface CatalogEntry {
  id: string;
  name: string;
  family: ModelFamily;
  approxSizeMb: number;
  recommendedRamMb: number;
  webCompatible: boolean;
  mobileCompatible: boolean;
  preferredWebBackend: WebBackendKind;
  description: string;
  artifacts: ArtifactSpec[];
  installed: boolean;
}

export interface PullProgress {
  artifactId: string;
  downloadedBytes: number;
  totalBytes: number;
}

export interface PullResult {
  id: string;
  downloadedArtifacts: string[];
  storageKind: "opfs" | "indexeddb" | "memory";
}

export interface LoadedModel {
  tierId: string;
  backend: WebBackendKind;
  primaryArtifact: string;
  secondaryArtifact?: string;
  loraName?: string;
  loraFallbackReason?: string;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface GenerateOpts {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  /** Repetition penalty over the last 64 tokens. Default 1.15 (chat). Use 1.0 to disable for structured output such as JSON. */
  repeatPenalty?: number;
  think?: boolean;
  verify?: boolean;
  retries?: number;
  relay?: boolean;
  pod?: string;
  folio?: string;
  noScout?: boolean;
  useWeb?: boolean;
  useMemory?: boolean;
  systemPrompt?: string;
  verbose?: boolean;
  lora?: string;
  history?: ChatTurn[];
  signal?: AbortSignal;
  onStage?: (stage: string) => void;
}

export interface GenerateSummary {
  tierId: string;
  backend: WebBackendKind;
  routedPod?: string;
  usedLora?: string;
  loraFellBackToBase: boolean;
  healed: boolean;
  text: string;
}

export interface MemoryEntry {
  id: number;
  scope: string;
  trigger: string;
  content: string;
  source: string;
  verified: boolean;
  createdAt: number;
}

export interface BrowserCapabilities {
  crossOriginIsolated: boolean;
  sharedArrayBuffer: boolean;
  wasmSimd: boolean;
  webGpu: boolean;
  webGpuReason?: "ready" | "insecure-context" | "no-navigator-gpu" | "no-adapter" | "error";
  opfs: boolean;
  indexedDb: boolean;
  isLikelyMobile: boolean;
  recommendedMaxRamMb: number;
}

export type VerifyHook = (response: string) => Promise<void> | void;

export interface NioEngine {
  init(modelsDir: string, devicePref?: DevicePref): Promise<void>;
  catalog(): Promise<CatalogEntry[]>;
  pull(id: string, onProgress?: (progress: PullProgress) => void): Promise<PullResult>;
  load(tier: string, lora?: string): Promise<LoadedModel>;
  unload(): Promise<void>;
  generateStream(
    prompt: string,
    opts: GenerateOpts | undefined,
    onToken: (token: string) => void
  ): Promise<GenerateSummary>;
  teach(trigger: string, fact: string): Promise<MemoryEntry>;
  memories(): Promise<MemoryEntry[]>;
}

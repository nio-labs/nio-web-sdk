import {
  WasmSimdBackend,
  WebGpuBackend,
  detectBrowserCapabilities,
  selectBackendKind,
  type WasmSimdOptions,
  type WebGpuRunner,
  type WebInferenceBackend,
} from "./backends.js";
import { DEFAULT_WEB_CATALOG } from "./catalog.js";
import { appendMemory, extractNaturalTeaching, loadMemories, retrieveMemories } from "./memory.js";
import {
  createWebStorage,
  fetchWithProgressAndVerify,
  type WebStorageBackend,
} from "./storage.js";
import type {
  BrowserCapabilities,
  CatalogEntry,
  DevicePref,
  GenerateOpts,
  GenerateSummary,
  LoadedModel,
  MemoryEntry,
  NioEngine,
  PullProgress,
  PullResult,
  VerifyHook,
} from "./types.js";

export interface NioWebEngineOptions {
  storage?: WebStorageBackend;
  wasmOptions?: WasmSimdOptions;
  webGpuRunner?: WebGpuRunner;
  catalog?: Omit<CatalogEntry, "installed">[];
}

/**
 * Browser implementation of `NioEngine` combining WASM SIMD (`wllama`) and WebGPU (`navigator.gpu`).
 */
export class NioWebEngine implements NioEngine {
  private modelsDir = "nio-models";
  private devicePref: DevicePref = "auto";
  private storage: WebStorageBackend;
  private readonly catalogDefs: Omit<CatalogEntry, "installed">[];
  private readonly wasmBackend: WasmSimdBackend;
  private readonly webGpuBackend: WebGpuBackend;
  private readonly hasWebGpuRunner: boolean;
  private activeBackend: WebInferenceBackend | null = null;
  private loadedModel: LoadedModel | null = null;
  private verifyHook: VerifyHook | null = null;

  constructor(private readonly options: NioWebEngineOptions = {}) {
    this.storage = options.storage ?? createWebStorage(this.modelsDir);
    this.catalogDefs = options.catalog ?? DEFAULT_WEB_CATALOG;
    this.wasmBackend = new WasmSimdBackend(options.wasmOptions);
    this.webGpuBackend = new WebGpuBackend(options.webGpuRunner);
    this.hasWebGpuRunner = Boolean(options.webGpuRunner);
  }

  setVerifyHook(hook: VerifyHook | null): void {
    this.verifyHook = hook;
  }

  async capabilities(): Promise<BrowserCapabilities> {
    return detectBrowserCapabilities();
  }

  async init(modelsDir: string, devicePref: DevicePref = "auto"): Promise<void> {
    this.modelsDir = modelsDir || "nio-models";
    this.devicePref = devicePref;
    if (!this.options.storage) {
      this.storage = createWebStorage(this.modelsDir);
    }
  }

  async catalog(): Promise<CatalogEntry[]> {
    const out: CatalogEntry[] = [];
    for (const def of this.catalogDefs) {
      let installed = def.artifacts.length > 0;
      for (const art of def.artifacts) {
        if (!(await this.storage.has(art.filename))) {
          installed = false;
          break;
        }
      }
      out.push({ ...def, installed });
    }
    return out;
  }

  async pull(id: string, onProgress?: (progress: PullProgress) => void): Promise<PullResult> {
    const norm = id.trim().toLowerCase();
    const entry = this.catalogDefs.find((c) => c.id === norm);
    if (!entry) {
      throw new Error(`Unknown catalog id '${id}'`);
    }
    if (entry.artifacts.length === 0) {
      throw new Error(`No downloadable web artifacts registered yet for '${id}'`);
    }

    const downloadedArtifacts: string[] = [];
    for (const art of entry.artifacts) {
      if (await this.storage.has(art.filename)) {
        downloadedArtifacts.push(art.id);
        continue;
      }
      const bytes = await fetchWithProgressAndVerify(art.id, art.url, art.sha256, onProgress);
      await this.storage.put(art.filename, bytes);
      downloadedArtifacts.push(art.id);
    }

    return {
      id: entry.id,
      downloadedArtifacts,
      storageKind: this.storage.kind,
    };
  }

  async load(tier: string, lora?: string): Promise<LoadedModel> {
    const norm = tier.trim().toLowerCase();
    const entry = this.catalogDefs.find((c) => c.id === norm);
    if (!entry) {
      throw new Error(`Unknown model tier '${tier}'`);
    }
    const primary = entry.artifacts[0];
    if (!primary) {
      throw new Error(`Tier '${tier}' has no primary model artifact`);
    }
    const modelBytes = await this.storage.get(primary.filename);
    if (!modelBytes) {
      throw new Error(
        `Model artifact '${primary.filename}' is not downloaded yet; call pull('${entry.id}') first`
      );
    }

    let loraBytes: Uint8Array | undefined;
    let loraName: string | undefined;
    let loraFallbackReason: string | undefined;
    if (lora && lora.trim()) {
      const storedLora = await this.storage.get(lora.trim());
      if (storedLora) {
        loraBytes = storedLora;
        loraName = lora.trim();
      } else {
        loraFallbackReason = `LoRA '${lora.trim()}' not found in browser storage; falling back to base model`;
      }
    }

    const caps = await detectBrowserCapabilities();
    const backendKind = selectBackendKind(
      this.devicePref,
      entry.preferredWebBackend,
      caps,
      this.hasWebGpuRunner
    );
    const backend: WebInferenceBackend =
      backendKind === "webgpu" ? this.webGpuBackend : this.wasmBackend;

    const cores = typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4;
    const threads =
      caps.crossOriginIsolated && caps.sharedArrayBuffer ? Math.min(cores, 8) : 1;

    await this.unload();
    await backend.load({
      modelId: entry.id,
      modelBytes,
      loraBytes,
      threads,
    });

    this.activeBackend = backend;
    this.loadedModel = {
      tierId: entry.id,
      backend: backend.kind,
      primaryArtifact: primary.filename,
      secondaryArtifact: entry.artifacts[1]?.filename,
      loraName,
      loraFallbackReason,
    };
    return this.loadedModel;
  }

  async unload(): Promise<void> {
    if (this.activeBackend) {
      await this.activeBackend.unload();
      this.activeBackend = null;
    }
    this.loadedModel = null;
  }

  async generateStream(
    prompt: string,
    opts: GenerateOpts | undefined,
    onToken: (token: string) => void
  ): Promise<GenerateSummary> {
    if (!this.activeBackend || !this.loadedModel) {
      throw new Error("No model loaded; call load(tier, lora) first");
    }

    opts?.onStage?.("Preparing prompt & memory...");
    const effectiveOpts = {
      maxTokens: opts?.maxTokens ?? 512,
      temperature: opts?.temperature ?? 0.2,
      topP: opts?.topP ?? 0.9,
      verify: opts?.verify ?? false,
      useMemory: opts?.useMemory ?? true,
    };

    let memBlock = "";
    if (effectiveOpts.useMemory) {
      const taught = extractNaturalTeaching(prompt);
      if (taught) {
        await appendMemory(
          this.storage,
          "global",
          taught.trigger,
          taught.fact,
          "natural_teach",
          true
        );
      }
      const memories = (await retrieveMemories(this.storage, prompt, 3)).filter(
        (m) => m.source !== "healed"
      );
      if (memories.length > 0) {
        const lines = memories.map((m) => `- ${m.trigger}: ${m.content}`);
        memBlock = `[Known User Facts / Taught Memories]\n${lines.join("\n")}\n\n`;
      }
    }

    const systemPrompt = this.loadedModel.tierId.startsWith("mink")
      ? "You are Nio Mink (vMicroLM-Growth), created by Nio Labs. Be natural, concise, and accurate."
      : "You are a helpful, concise, accurate Nio AI assistant.";

    const recentHistory = (opts?.history ?? []).slice(-3);
    const historyChatml = recentHistory
      .filter((t) => t.content.trim().length > 0)
      .map((t) => {
        const trimmed = t.content.trim();
        const capped = trimmed.length > 400 ? `${trimmed.slice(0, 400)}...` : trimmed;
        return `<|im_start|>${t.role}\n${capped}<|im_end|>\n`;
      })
      .join("");

    const formatted = `<|im_start|>system\n${systemPrompt}<|im_end|>\n${historyChatml}<|im_start|>user\n${memBlock}${prompt}<|im_end|>\n<|im_start|>assistant\n`;

    let text = await this.activeBackend.generateStream(
      formatted,
      {
        maxTokens: effectiveOpts.maxTokens,
        temperature: effectiveOpts.temperature,
        topP: effectiveOpts.topP,
        signal: opts?.signal,
        onStage: opts?.onStage,
      },
      onToken
    );

    let healed = false;
    if (effectiveOpts.verify && this.verifyHook) {
      try {
        await this.verifyHook(text);
      } catch (err) {
        const issue = err instanceof Error ? err.message : String(err);
        const healPrompt = `<|im_start|>system\n${systemPrompt}<|im_end|>\n<|im_start|>user\nFix the following issue in your previous answer:\nIssue: ${issue}\n\nOriginal request: ${prompt}\n\nPrevious draft:\n${text}<|im_end|>\n<|im_start|>assistant\n`;
        onToken("\n\n[Mink Heal]\n");
        const healedText = await this.activeBackend.generateStream(
          healPrompt,
          {
            maxTokens: effectiveOpts.maxTokens,
            temperature: 0.0,
            topP: effectiveOpts.topP,
          },
          onToken
        );
        if (healedText.trim()) {
          text = healedText;
          healed = true;
        }
      }
    }

    return {
      tierId: this.loadedModel.tierId,
      backend: this.loadedModel.backend,
      usedLora: this.loadedModel.loraName,
      loraFellBackToBase: Boolean(this.loadedModel.loraFallbackReason),
      healed,
      text,
    };
  }

  async teach(trigger: string, fact: string): Promise<MemoryEntry> {
    return appendMemory(this.storage, "global", trigger, fact, "teach", true);
  }

  async memories(): Promise<MemoryEntry[]> {
    return loadMemories(this.storage);
  }
}

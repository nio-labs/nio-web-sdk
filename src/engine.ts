import {
  WasmSimdBackend,
  WebGpuBackend,
  detectBrowserCapabilities,
  recommendedWasmThreads,
  selectBackendKind,
  type WasmSimdOptions,
  type WebGpuRunner,
  type WebInferenceBackend,
} from "./backends.js";
import { DEFAULT_WEB_CATALOG } from "./catalog.js";
import { appendMemory, extractNaturalTeaching, loadMemories, retrieveMemories } from "./memory.js";
import {
  leadSystemPrompt,
  looksLikeCodeTask,
  parseLeadRoute,
  podArtifactFilename,
  systemPromptForPod,
} from "./orca_pods.js";
import { owlFolioSystemPrompt, parseOwlFolio, routeOwlFolio } from "./owl_folios.js";
import {
  parseRhinoRoute,
  rhinoLeadSystemPrompt,
  rhinoRoleArtifactFilename,
  systemPromptForRhino,
} from "./rhino.js";
import {
  createWebStorage,
  fetchWithProgressAndVerify,
  pullArtifactToStorage,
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

async function fetchBrowserWebGrounding(
  query: string,
  externalSignal?: AbortSignal
): Promise<string | null> {
  if (typeof fetch !== "function" || externalSignal?.aborted) return null;
  try {
    const clean = query
      .trim()
      .replace(/^(what is|what are|why is|why does|why|how does|how do|explain|define|describe|tell me about)\s+/i, "")
      .replace(/[?!.]+$/, "")
      .trim();
    if (!clean) return null;
    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timer = ctrl ? setTimeout(() => ctrl.abort(), 3500) : null;
    const onExternalAbort = () => ctrl?.abort();
    externalSignal?.addEventListener("abort", onExternalAbort, { once: true });
    try {
      const searchUrl = `https://en.wikipedia.org/w/api.php?action=opensearch&search=${encodeURIComponent(clean)}&limit=1&namespace=0&format=json&origin=*`;
      const sr = await fetch(searchUrl, { signal: ctrl?.signal });
      if (!sr.ok) return null;
      const sdata = (await sr.json()) as [string, string[]];
      const title = sdata[1]?.[0] ?? clean;
      const sumUrl = `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title)}`;
      const rr = await fetch(sumUrl, { signal: ctrl?.signal });
      if (!rr.ok) return null;
      const rdata = (await rr.json()) as { extract?: string };
      const extract = rdata.extract?.trim();
      return extract ? (extract.length > 420 ? `${extract.slice(0, 420)}...` : extract) : null;
    } finally {
      if (timer !== null) clearTimeout(timer);
      externalSignal?.removeEventListener("abort", onExternalAbort);
    }
  } catch {
    return null;
  }
}

const COMPANION_SYSTEM_PROMPTS: Record<string, string> = {
  cheetah:
    "You are Cheetah, Nio's Sovereign Sub-20ms Code Sprinter. Emit concise, high-speed code, terminal commands, and immediate syntax refactors with zero conversational filler.",
  tiger:
    "You are Tiger, Nio's Sovereign Vibe Coder and Daily Systems Workhorse. Deliver zero conversational filler, pleasantries, or apologies. Emit complete, production-grade, compilable implementations.",
  fox:
    "You are Fox, Nio's Sovereign Articulate Mentor, Rubber Duck, and Interactive Pair Programmer. Be conversational, insightful, engaging, and clear.",
  rabbit:
    "You are Rabbit, Nio's Sovereign Deep Thinker, Architectural Reasoner, and Root-Cause Detective. For non-trivial questions, include one brief <think>...</think> block before the answer, then provide your precise diagnosis and implementation.",
  beluga:
    "You are Beluga, Nio's technical companion. Answer the user's actual question directly and accurately. Follow the requested format and length. For complex answers, include one brief <think>...</think> block before the answer.",
  blue:
    "You are Blue, Nio's technical companion. Answer the user's actual question directly and accurately in the requested format. Be concise and relevant.",
};

function defaultSystemPromptForTier(tierId: string): string {
  if (tierId.startsWith("mink")) {
    return "You are Nio Mink (vMicroLM-Growth), created by Nio Labs. Be natural, concise, and accurate.";
  }
  if (tierId.startsWith("owl")) {
    return "You are Nio Owl, an encyclopedic edge companion created by Nio Labs. Give accurate, grounded answers.";
  }
  return (
    COMPANION_SYSTEM_PROMPTS[tierId] ??
    "You are a helpful, concise, accurate Nio AI assistant."
  );
}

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
  private activeLoadedArtifact: string | null = null;
  private pinnedLora?: string;
  private cachedCapabilities: BrowserCapabilities | null = null;
  private loadedThreads = 1;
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
    if (!this.cachedCapabilities) {
      this.cachedCapabilities = await detectBrowserCapabilities();
    }
    return this.cachedCapabilities;
  }

  async init(modelsDir: string, devicePref: DevicePref = "auto"): Promise<void> {
    this.modelsDir = modelsDir || "nio-models";
    this.devicePref = devicePref;
    this.cachedCapabilities = null;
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
      await pullArtifactToStorage(
        this.storage,
        art.id,
        art.filename,
        art.url,
        art.sha256,
        onProgress
      );
      downloadedArtifacts.push(art.id);
    }

    return {
      id: entry.id,
      downloadedArtifacts,
      storageKind: this.storage.kind,
    };
  }

  private async readStoredModel(filename: string): Promise<{ modelFile?: File; modelBytes?: Uint8Array }> {
    const file = await this.storage.getFile?.(filename);
    if (file) return { modelFile: file };
    const bytes = await this.storage.get(filename);
    if (bytes) return { modelBytes: bytes };
    return {};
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
    const { modelFile, modelBytes } = await this.readStoredModel(primary.filename);
    if (!modelFile && !modelBytes) {
      throw new Error(
        `Model artifact '${primary.filename}' is not downloaded yet; call pull('${entry.id}') first`
      );
    }

    let loraBytes: Uint8Array | undefined;
    let loraName: string | undefined;
    let loraFallbackReason: string | undefined;
    let pinnedLora: string | undefined;
    const lNorm = lora?.trim().toLowerCase() ?? "";
    if (lNorm && lNorm !== "no-loras" && lNorm !== "none" && lNorm !== "auto") {
      const lTrim = lora!.trim();
      const parsedFolio = entry.id.startsWith("owl") ? parseOwlFolio(lTrim) : null;
      const folioPrefix = entry.id === "owl-xs" ? "owl-xs-135m" : "owl-0.5b";
      const candidates = parsedFolio
        ? [`${folioPrefix}.${parsedFolio}.tar.gz`, lTrim, `${lTrim}.gguf`]
        : [lTrim, `${lTrim}.gguf`, `mink-lora-${lTrim}.gguf`];
      for (const cand of candidates) {
        const storedLora = await this.storage.get(cand);
        if (storedLora) {
          loraBytes = storedLora;
          loraName = parsedFolio ?? cand;
          break;
        }
      }
      pinnedLora = parsedFolio ?? loraName ?? lTrim;
      if (!loraBytes) {
        loraFallbackReason = `LoRA '${lTrim}' not found in browser storage; falling back to base model`;
      }
    }

    const caps = await this.capabilities();
    const backendKind = selectBackendKind(
      this.devicePref,
      entry.preferredWebBackend,
      caps,
      this.hasWebGpuRunner
    );
    const backend: WebInferenceBackend =
      backendKind === "webgpu" ? this.webGpuBackend : this.wasmBackend;

    const cores = typeof navigator !== "undefined" ? navigator.hardwareConcurrency : undefined;
    const threads = recommendedWasmThreads(
      cores,
      caps.crossOriginIsolated,
      caps.sharedArrayBuffer
    );

    if (backend.kind === "wasm-simd" && loraBytes) {
      loraFallbackReason =
        "WASM SIMD backend does not support dynamic LoRA adapters yet; falling back to base model";
      loraBytes = undefined;
      loraName = undefined;
    }

    await this.unload();
    await backend.load({
      modelId: entry.id,
      modelFile,
      modelBytes,
      loraBytes,
      threads,
    });

    this.activeBackend = backend;
    this.activeLoadedArtifact = primary.filename;
    this.pinnedLora = pinnedLora;
    this.loadedThreads = threads;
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
    this.activeLoadedArtifact = null;
    this.pinnedLora = undefined;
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
      repeatPenalty: opts?.repeatPenalty,
      verify: opts?.verify ?? false,
      useMemory: opts?.useMemory ?? true,
    };

    let memBlock = "";
    if (effectiveOpts.useMemory && this.loadedModel.tierId.startsWith("mink")) {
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

    let systemPrompt = defaultSystemPromptForTier(this.loadedModel.tierId);

    const useWeb = opts?.useWeb ?? true;
    const maxRetries = Math.max(1, Math.min(opts?.retries ?? 3, 10));

    let webCtx = "";
    let routedPod: string | undefined;
    if (this.loadedModel.tierId.startsWith("owl")) {
      if (opts?.folio === "no-folios") {
        if (useWeb) {
          opts?.onStage?.("Scouting web...");
          const snippet = await fetchBrowserWebGrounding(prompt, opts?.signal);
          if (snippet) {
            webCtx = `[Live Web Search Results]\n- ${snippet}\n\n`;
          }
        }
      } else {
        const explicitFolio =
          (opts?.folio && opts.folio !== "auto" ? parseOwlFolio(opts.folio) : null) ??
          parseOwlFolio(opts?.lora ?? "") ??
          parseOwlFolio(this.pinnedLora ?? "");
        const folio = explicitFolio ?? routeOwlFolio(prompt);
        routedPod = folio;
        systemPrompt = owlFolioSystemPrompt(folio);
        if (opts?.temperature === undefined) {
          effectiveOpts.temperature =
            folio === "folio-encyclopedia" || folio === "folio-finance" ? 0.0 : 0.6;
        }
        if (this.activeBackend.kind === "webgpu" && this.loadedModel.loraName !== folio) {
          const folioPrefix = this.loadedModel.tierId === "owl-xs" ? "owl-xs-135m" : "owl-0.5b";
          const folioFile = `${folioPrefix}.${folio}.tar.gz`;
          const folioBytes = await this.storage.get(folioFile);
          const base = await this.readStoredModel(this.loadedModel.primaryArtifact);
          if (folioBytes && (base.modelFile || base.modelBytes)) {
            opts?.onStage?.(`Applying Owl ${folio} LoRA...`);
            await this.activeBackend.load({
              modelId: `${this.loadedModel.tierId}:${folio}`,
              modelFile: base.modelFile,
              modelBytes: base.modelBytes,
              loraBytes: folioBytes,
              threads: this.loadedThreads,
            });
            this.loadedModel.loraName = folio;
          }
        }
        if (useWeb && folio === "folio-encyclopedia") {
          opts?.onStage?.("Scouting web...");
          const snippet = await fetchBrowserWebGrounding(prompt, opts?.signal);
          if (snippet) {
            webCtx = `[Live Web Search Results]\n- ${snippet}\n\n`;
          }
        }
      }
    }
    if (this.loadedModel.tierId.startsWith("rhino")) {
      const caps = await detectBrowserCapabilities();
      const cores = typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4;
      const threads =
        caps.crossOriginIsolated && caps.sharedArrayBuffer ? Math.min(cores, 8) : 1;

      if (useWeb && (/^(what|why|how|when|where|who)\b/i.test(prompt.trim()) || prompt.trim().endsWith("?"))) {
        opts?.onStage?.("Scouting web...");
        const snippet = await fetchBrowserWebGrounding(prompt);
        if (snippet) {
          webCtx = `[Live Web Search Results]\n- ${snippet}\n\n`;
        }
      }

      let role =
        opts?.pod && opts.pod !== "auto" ? parseRhinoRoute(opts.pod) : undefined;
      if (!role) {
        if (this.activeLoadedArtifact !== this.loadedModel.primaryArtifact) {
          const leadBytes = await this.storage.get(this.loadedModel.primaryArtifact);
          if (leadBytes) {
            opts?.onStage?.("Loading Rhino Lead...");
            await this.activeBackend.load({
              modelId: this.loadedModel.tierId,
              modelBytes: leadBytes,
              threads,
            });
            this.activeLoadedArtifact = this.loadedModel.primaryArtifact;
          }
        }
        opts?.onStage?.("Routing Herd of Rhino...");
        const routePrompt = `<|im_start|>system\n${rhinoLeadSystemPrompt()}<|im_end|>\n<|im_start|>user\n${prompt}<|im_end|>\n<|im_start|>assistant\n`;
        let rawRoute = "";
        try {
          await this.activeBackend.generateStream(
            routePrompt,
            { maxTokens: 16, temperature: 0.0, topP: 0.9, signal: opts?.signal },
            (t) => {
              rawRoute += t;
            }
          );
        } catch {
          // Fallback to rhino-think
        }
        role = parseRhinoRoute(rawRoute);
      }

      routedPod = role;
      systemPrompt = systemPromptForRhino(role);
      const roleFile = rhinoRoleArtifactFilename(role, this.loadedModel.tierId);
      let roleBytes = await this.storage.get(roleFile);
      if (!roleBytes) {
        const tierDef = this.catalogDefs.find((c) => c.id === this.loadedModel?.tierId);
        const roleArt = tierDef?.artifacts.find((a) => a.filename === roleFile);
        if (roleArt?.url) {
          try {
            opts?.onStage?.(`Pulling ${role}...`);
            const fetched = await fetchWithProgressAndVerify(roleArt.id, roleArt.url, roleArt.sha256);
            await this.storage.put(roleFile, fetched);
            roleBytes = fetched;
          } catch {
            // Fallback to secondary rhino-think if available
          }
        }
      }
      if (!roleBytes && this.loadedModel.secondaryArtifact) {
        roleBytes = await this.storage.get(this.loadedModel.secondaryArtifact);
      }
      if (roleBytes && roleFile !== this.activeLoadedArtifact) {
        opts?.onStage?.(`Switching to ${role}...`);
        await this.activeBackend.load({
          modelId: `${this.loadedModel.tierId}:${role}`,
          modelBytes: roleBytes,
          threads,
        });
        this.activeLoadedArtifact = roleFile;
      }
    }
    if (this.loadedModel.tierId.startsWith("orca-")) {
      const threads = this.loadedThreads;

      const trimmedLower = prompt.trim().toLowerCase();
      const isWhQuestion = /^(what|why|how|when|where|who)\b/.test(trimmedLower);
      if (useWeb && !looksLikeCodeTask(prompt) && (isWhQuestion || prompt.trim().endsWith("?"))) {
        opts?.onStage?.("Scouting web...");
        const snippet = await fetchBrowserWebGrounding(prompt, opts?.signal);
        if (snippet) {
          webCtx = `[Live Web Search Results]\n- ${snippet}\n\n`;
        }
      }

      if (opts?.pod === "no-pods") {
        routedPod = "lead";
        systemPrompt = "You are Orca Lead, created by Nio Labs. Answer directly and concisely.";
      } else {
        let pod =
          opts?.pod && opts.pod !== "auto" ? parseLeadRoute(opts.pod) : undefined;

      if (!pod) {
        if (this.activeLoadedArtifact !== this.loadedModel.primaryArtifact) {
          const lead = await this.readStoredModel(this.loadedModel.primaryArtifact);
          if (lead.modelFile || lead.modelBytes) {
            opts?.onStage?.("Loading Orca Lead router...");
            await this.activeBackend.load({
              modelId: this.loadedModel.tierId,
              modelFile: lead.modelFile,
              modelBytes: lead.modelBytes,
              threads,
            });
            this.activeLoadedArtifact = this.loadedModel.primaryArtifact;
          }
        }

        opts?.onStage?.("Routing Orca Pod...");
        const routePrompt = `<|im_start|>system\n${leadSystemPrompt()}<|im_end|>\n<|im_start|>user\n${prompt}<|im_end|>\n<|im_start|>assistant\n`;
        let rawRoute = "";
        try {
          await this.activeBackend.generateStream(
            routePrompt,
            { maxTokens: 16, temperature: 0.0, topP: 0.9, signal: opts?.signal },
            (t) => {
              rawRoute += t;
            }
          );
        } catch {
          // Fallback to pod-0 if routing fails
        }
        pod = parseLeadRoute(rawRoute);
        if (pod === "pod-0" && !looksLikeCodeTask(prompt)) {
          pod = "pod-5";
        }
        if (opts?.think === true && pod !== "pod-5") {
          pod = "reasoner";
        }
      }
      routedPod = pod;
      const isCasualChat =
        pod === "pod-5" &&
        !looksLikeCodeTask(prompt) &&
        !isWhQuestion &&
        !prompt.trim().endsWith("?") &&
        prompt.trim().split(/\s+/).length <= 3;
      systemPrompt = isCasualChat
        ? "You are a friendly, helpful AI assistant. Reply in one short, natural sentence."
        : systemPromptForPod(pod);

      let podFile = podArtifactFilename(this.loadedModel.tierId, pod);
      let podStored = await this.readStoredModel(podFile);
      if (!podStored.modelFile && !podStored.modelBytes) {
        const tierDef = this.catalogDefs.find((c) => c.id === this.loadedModel?.tierId);
        const podArt = tierDef?.artifacts.find((a) => a.filename === podFile);
        const podUrl = podArt?.url ?? tierDef?.artifacts[0]?.url?.replace(/[^/]+$/, podFile);
        if (podUrl) {
          try {
            opts?.onStage?.(`Pulling Orca ${pod}...`);
            await pullArtifactToStorage(
              this.storage,
              `${this.loadedModel.tierId}-${pod}`,
              podFile,
              podUrl,
              podArt?.sha256 ?? ""
            );
            podStored = await this.readStoredModel(podFile);
          } catch {
            // Fall back to secondary pod-0 if available
          }
        }
      }
      if (!podStored.modelFile && !podStored.modelBytes && this.loadedModel.secondaryArtifact) {
        podFile = this.loadedModel.secondaryArtifact;
        podStored = await this.readStoredModel(podFile);
      }
        if ((podStored.modelFile || podStored.modelBytes) && podFile !== this.activeLoadedArtifact) {
          opts?.onStage?.(`Switching to Orca ${pod}...`);
          await this.activeBackend.load({
            // Use `/` rather than `:` so each pod has a distinct WebGPU baseKey (colon is reserved for `:lora`).
            modelId: `${this.loadedModel.tierId}/${pod}`,
            modelFile: podStored.modelFile,
            modelBytes: podStored.modelBytes,
            threads,
          });
          this.activeLoadedArtifact = podFile;
        }
      }
    }

    if (opts?.think === true && !systemPrompt.includes("<think>")) {
      systemPrompt = `${systemPrompt} Think briefly in <think>...</think> before the final answer.`;
    } else if (opts?.think === false) {
      systemPrompt = `${systemPrompt} Answer directly without <think> tags.`;
    }

    const recentHistory = (opts?.history ?? []).slice(-3);
    const historyChatml = recentHistory
      .filter((t) => t.content.trim().length > 0)
      .map((t) => {
        const trimmed = t.content.trim();
        const capped = trimmed.length > 400 ? `${trimmed.slice(0, 400)}...` : trimmed;
        return `<|im_start|>${t.role}\n${capped}<|im_end|>\n`;
      })
      .join("");

    if (opts?.signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }

    const formatted = `<|im_start|>system\n${systemPrompt}<|im_end|>\n${historyChatml}<|im_start|>user\n${memBlock}${webCtx}${prompt}<|im_end|>\n<|im_start|>assistant\n`;

    let text = await this.activeBackend.generateStream(
      formatted,
      {
        maxTokens: effectiveOpts.maxTokens,
        temperature: effectiveOpts.temperature,
        topP: effectiveOpts.topP,
        repeatPenalty: effectiveOpts.repeatPenalty,
        signal: opts?.signal,
        onStage: opts?.onStage,
      },
      onToken
    );

    let healed = false;
    if (effectiveOpts.verify) {
      const checkDraft = async (draft: string) => {
        if (this.verifyHook) {
          await this.verifyHook(draft);
          return;
        }
        const trimmedDraft = draft.trim();
        if (!trimmedDraft) throw new Error("Empty response");
        const fenceCount = (trimmedDraft.match(/```/g) ?? []).length;
        if (fenceCount % 2 !== 0) throw new Error("Unclosed markdown code fence");
        const jsonMatch = trimmedDraft.match(/```json\s*([\s\S]*?)```/i);
        if (jsonMatch?.[1]) {
          JSON.parse(jsonMatch[1]);
        }
      };

      for (let attempt = 1; attempt <= maxRetries; attempt++) {
        if (opts?.signal?.aborted) {
          break;
        }
        try {
          await checkDraft(text);
          break;
        } catch (err) {
          const issue = err instanceof Error ? err.message : String(err);
          opts?.onStage?.(`Verify failed (${attempt}/${maxRetries}): ${issue}`);
          const healPrompt = `<|im_start|>system\n${systemPrompt}<|im_end|>\n<|im_start|>user\nFix the following issue in your previous answer:\nIssue: ${issue}\n\nOriginal request: ${prompt}\n\nPrevious draft:\n${text}<|im_end|>\n<|im_start|>assistant\n`;
          onToken(`\n\n[Heal ${attempt}/${maxRetries}]\n`);
          const healedText = await this.activeBackend.generateStream(
            healPrompt,
            {
              maxTokens: effectiveOpts.maxTokens,
              temperature: 0.0,
              topP: effectiveOpts.topP,
        repeatPenalty: effectiveOpts.repeatPenalty,
              signal: opts?.signal,
            },
            onToken
          );
          if (healedText.trim()) {
            text = healedText;
            healed = true;
          } else {
            break;
          }
        }
      }
    }

    return {
      tierId: this.loadedModel.tierId,
      backend: this.loadedModel.backend,
      routedPod,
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

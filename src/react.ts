import { useCallback, useEffect, useRef, useState } from "react";
import { NioWebEngine, type NioWebEngineOptions } from "./engine.js";
import { NioWebGpuRunner } from "./webgpu_runner.js";
import type {
  BrowserCapabilities,
  CatalogEntry,
  DevicePref,
  GenerateOpts,
  GenerateSummary,
  LoadedModel,
  MemoryEntry,
  PullProgress,
} from "./types.js";

export interface UseNioEngineOptions {
  storageNamespace?: string;
  defaultDevicePref?: DevicePref;
  autoInit?: boolean;
  engineOptions?: NioWebEngineOptions;
}

/**
 * React hook wrapping `NioWebEngine` for browser WebGPU + WASM SIMD inference.
 */
export function useNioEngine(options: UseNioEngineOptions = {}) {
  const {
    storageNamespace = "nio-web-models",
    defaultDevicePref = "gpu",
    autoInit = true,
    engineOptions,
  } = options;

  const engineRef = useRef<NioWebEngine | null>(null);
  if (!engineRef.current) {
    engineRef.current = new NioWebEngine({
      ...engineOptions,
      webGpuRunner: engineOptions?.webGpuRunner ?? new NioWebGpuRunner(),
    });
  }
  const abortRef = useRef<AbortController | null>(null);

  const [capabilities, setCapabilities] = useState<BrowserCapabilities | null>(null);
  const [catalog, setCatalog] = useState<CatalogEntry[]>([]);
  const [memories, setMemories] = useState<MemoryEntry[]>([]);
  const [devicePref, setDevicePref] = useState<DevicePref>(defaultDevicePref);
  const [loadedModel, setLoadedModel] = useState<LoadedModel | null>(null);
  const [pullProgress, setPullProgress] = useState<PullProgress | null>(null);
  const [isBusy, setIsBusy] = useState(false);
  const [statusText, setStatusText] = useState("Idle");
  const [errorText, setErrorText] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    const engine = engineRef.current!;
    const [cat, mem] = await Promise.all([engine.catalog(), engine.memories()]);
    setCatalog(cat);
    setMemories(mem);
  }, []);

  const init = useCallback(
    async (pref: DevicePref = defaultDevicePref) => {
      setErrorText(null);
      const engine = engineRef.current!;
      await engine.init(storageNamespace, pref);
      const caps = await engine.capabilities();
      const resolvedPref: DevicePref =
        pref === "gpu" && !caps.webGpu ? "auto" : pref;
      if (resolvedPref !== pref) {
        await engine.init(storageNamespace, resolvedPref);
      }
      setDevicePref(resolvedPref);
      setCapabilities(caps);
      await refresh();
      setStatusText("Ready");
    },
    [defaultDevicePref, refresh, storageNamespace]
  );

  const pullAndLoad = useCallback(
    async (tierId: string, loraName?: string) => {
      setIsBusy(true);
      setErrorText(null);
      setPullProgress(null);
      try {
        const engine = engineRef.current!;
        setStatusText(`Pulling ${tierId}...`);
        await engine.pull(tierId, (p) => setPullProgress(p));
        setPullProgress(null);
        setStatusText(`Loading ${tierId}...`);
        const loaded = await engine.load(tierId, loraName);
        setLoadedModel(loaded);
        await refresh();
        setStatusText(`Loaded ${loaded.tierId} on ${loaded.backend}`);
        return loaded;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setErrorText(msg);
        setStatusText("Error");
        throw err;
      } finally {
        setIsBusy(false);
        setPullProgress(null);
      }
    },
    [refresh]
  );

  const unload = useCallback(async () => {
    await engineRef.current!.unload();
    setLoadedModel(null);
    setStatusText("Unloaded");
  }, []);

  const switchDevicePref = useCallback(
    async (pref: DevicePref) => {
      const activeId = loadedModel?.tierId;
      await init(pref);
      if (activeId) {
        await pullAndLoad(activeId);
      }
    },
    [init, loadedModel?.tierId, pullAndLoad]
  );

  const clearCache = useCallback(async () => {
    setIsBusy(true);
    setErrorText(null);
    try {
      await unload();
      if (typeof navigator !== "undefined" && navigator.storage?.getDirectory) {
        const root = await navigator.storage.getDirectory();
        await root.removeEntry(storageNamespace, { recursive: true }).catch(() => {});
      }
      if (typeof indexedDB !== "undefined") {
        await new Promise<void>((resolve) => {
          const req = indexedDB.deleteDatabase(storageNamespace);
          req.onsuccess = () => resolve();
          req.onerror = () => resolve();
          req.onblocked = () => resolve();
        });
      }
      await refresh();
      setStatusText("Cleared cached models");
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrorText(msg);
    } finally {
      setIsBusy(false);
    }
  }, [refresh, storageNamespace, unload]);

  const stopGeneration = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
  }, []);

  const generate = useCallback(
    async (
      prompt: string,
      opts: GenerateOpts = {},
      onToken?: (tok: string) => void
    ): Promise<GenerateSummary> => {
      setIsBusy(true);
      setErrorText(null);
      const controller = new AbortController();
      abortRef.current = controller;
      const onExternalAbort = () => controller.abort();
      opts.signal?.addEventListener("abort", onExternalAbort, { once: true });
      try {
        return await engineRef.current!.generateStream(
          prompt,
          {
            ...opts,
            signal: controller.signal,
            onStage: (stage) => {
              setStatusText(stage);
              opts.onStage?.(stage);
            },
          },
          onToken ?? (() => {})
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setErrorText(msg);
        throw err;
      } finally {
        opts.signal?.removeEventListener("abort", onExternalAbort);
        abortRef.current = null;
        setIsBusy(false);
      }
    },
    []
  );

  const teach = useCallback(
    async (trigger: string, content: string) => {
      await engineRef.current!.teach(trigger, content);
      await refresh();
    },
    [refresh]
  );

  useEffect(() => {
    if (autoInit) {
      void init(defaultDevicePref);
    }
  }, [autoInit, defaultDevicePref, init]);

  return {
    engine: engineRef.current,
    capabilities,
    catalog,
    memories,
    devicePref,
    loadedModel,
    pullProgress,
    isBusy,
    statusText,
    errorText,
    init,
    refresh,
    pullAndLoad,
    unload,
    switchDevicePref,
    clearCache,
    generate,
    stopGeneration,
    teach,
  };
}

import assert from "node:assert/strict";
import test from "node:test";
import { NioWebEngine } from "./engine.js";
import { GgufBpeTokenizer, parseGguf } from "./gguf_parser.js";
import { parseAnyLora } from "./lora.js";
import { ORCA_PODS, parseLeadRoute, podArtifactFilename } from "./orca_pods.js";
import { parseRhinoRoute, rhinoRoleArtifactFilename } from "./rhino.js";
import { MemoryStorage, fetchWithProgressAndVerify, sha256Hex } from "./storage.js";
import { recommendedWasmThreads, WebGpuBackend, type WllamaLike } from "./backends.js";

test("NioWebEngine catalog, memory, load fallback, and generateStream", async () => {
  const storage = new MemoryStorage();
  await storage.put("orca-xs-lead-135m-q4_k_m.gguf", new Uint8Array([1, 2, 3, 4]));
  for (const pod of ORCA_PODS) {
    await storage.put(`orca-xs-${pod}-135m-q4_k_m.gguf`, new Uint8Array([1, 2, 3, 4]));
  }

  let capturedPrompt = "";
  const mockWllama: WllamaLike = {
    async loadModel() {},
    async createCompletion(prompt, opts) {
      capturedPrompt = prompt;
      opts.onNewToken?.(1, new TextEncoder().encode("Hello "), "Hello ");
      opts.onNewToken?.(2, new TextEncoder().encode("Nio!"), "Hello Nio!");
      return "Hello Nio!";
    },
    async exit() {},
  };

  const engine = new NioWebEngine({
    storage,
    wasmOptions: { wllamaFactory: () => mockWllama },
  });

  await engine.init("browser-models", "auto");
  const cat = await engine.catalog();
  const orca = cat.find((c) => c.id === "orca-xs");
  assert.ok(orca);
  assert.equal(orca?.installed, true);

  await engine.teach("language", "Rust");
  const mems = await engine.memories();
  assert.equal(mems.length, 1);
  assert.equal(mems[0]?.content, "Rust");

  const loaded = await engine.load("orca-xs", "missing-lora");
  assert.equal(loaded.tierId, "orca-xs");
  assert.equal(loaded.backend, "wasm-simd");
  assert.ok(loaded.loraFallbackReason);

  let streamed = "";
  const summary = await engine.generateStream(
    "What did I just say?",
    { history: [{ role: "user", content: "My project is nio-xs" }] },
    (tok) => {
      streamed += tok;
    }
  );
  assert.equal(streamed, "Hello Nio!");
  assert.equal(summary.loraFellBackToBase, true);
  assert.ok(capturedPrompt.includes("My project is nio-xs"));

  await engine.unload();
});

test("GgufBpeTokenizer encodes special tokens and BPE merges", () => {
  const tok = new GgufBpeTokenizer(
    ["<|im_start|>", "<|im_end|>", "h", "i", "hi"],
    ["h i"],
    [3, 3, 1, 1, 1]
  );
  const ids = tok.encode("<|im_start|>hi<|im_end|>");
  assert.deepEqual(ids, [0, 4, 1]);
  assert.equal(tok.decodeToken(4), "hi");
});

test("parseGguf rejects invalid magic", () => {
  assert.throws(() => parseGguf(new Uint8Array([0, 1, 2, 3, 0, 0, 0, 0])), /Invalid GGUF magic/);
});

test("Orca catalog tiers and pod routing helpers", async () => {
  const engine = new NioWebEngine({ storage: new MemoryStorage() });
  const cat = await engine.catalog();
  for (const id of ["orca-xs", "orca-s", "orca-nano", "orca-mini", "orca-omni", "orca-pack"]) {
    assert.ok(cat.some((c) => c.id === id), `missing catalog tier ${id}`);
  }
  assert.equal(parseLeadRoute("Route: repair-reasoner\n"), "repair-reasoner");
  assert.equal(parseLeadRoute("unknown"), "pod-0");
  assert.equal(podArtifactFilename("orca-omni", "pod-2"), "orca-pod-2-1-5b-q4_k_m.gguf");
});

test("parseAnyLora extracts PEFT Safetensors LoRA from .tar.gz archive", async () => {
  const cfgBytes = new TextEncoder().encode(JSON.stringify({ r: 2, lora_alpha: 4 }));
  const weights = new Float32Array([1, 2, 3, 4, 5, 6, 0.5, -0.5, 1, -1, 0, 2]);
  const headerJson = new TextEncoder().encode(
    JSON.stringify({
      "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": {
        dtype: "F32",
        shape: [2, 3],
        data_offsets: [0, 24],
      },
      "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": {
        dtype: "F32",
        shape: [3, 2],
        data_offsets: [24, 48],
      },
    })
  );
  const stBytes = new Uint8Array(8 + headerJson.byteLength + weights.byteLength);
  new DataView(stBytes.buffer).setBigUint64(0, BigInt(headerJson.byteLength), true);
  stBytes.set(headerJson, 8);
  stBytes.set(new Uint8Array(weights.buffer), 8 + headerJson.byteLength);

  function tarEntry(name: string, content: Uint8Array): Uint8Array {
    const pad = (512 - (content.byteLength % 512)) % 512;
    const out = new Uint8Array(512 + content.byteLength + pad);
    out.set(new TextEncoder().encode(name), 0);
    out.set(new TextEncoder().encode(content.byteLength.toString(8).padStart(11, "0")), 124);
    out[156] = 48;
    out.set(content, 512);
    return out;
  }

  const e1 = tarEntry("folio-kids/adapter_config.json", cfgBytes);
  const e2 = tarEntry("folio-kids/adapter_model.safetensors", stBytes);
  const tar = new Uint8Array(e1.byteLength + e2.byteLength + 1024);
  tar.set(e1, 0);
  tar.set(e2, e1.byteLength);

  const cs = new CompressionStream("gzip");
  const writer = cs.writable.getWriter();
  await writer.write(tar);
  await writer.close();
  const gz = new Uint8Array(await new Response(cs.readable).arrayBuffer());

  const parsed = await parseAnyLora(gz);
  assert.equal(parsed.alpha, 4);
  const pair = parsed.pairs.get("blk.0.attn_q.weight");
  assert.ok(pair);
  assert.equal(pair.rank, 2);
  assert.equal(pair.inDim, 3);
  assert.equal(pair.outDim, 3);
  assert.equal(pair.scale, 2);
});

test("parseAnyLora handles multi-MB .tar.gz without DecompressionStream deadlock", async () => {
  const cfgBytes = new TextEncoder().encode(JSON.stringify({ r: 8, lora_alpha: 16 }));
  const n = 512 * 1024; // 2 MB float32 tensor
  const weights = new Float32Array(n);
  weights[0] = 1.5;
  const byteLen = weights.byteLength;
  const headerJson = new TextEncoder().encode(
    JSON.stringify({
      "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": {
        dtype: "F32",
        shape: [8, n / 16],
        data_offsets: [0, byteLen / 2],
      },
      "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": {
        dtype: "F32",
        shape: [n / 16, 8],
        data_offsets: [byteLen / 2, byteLen],
      },
    })
  );
  const stBytes = new Uint8Array(8 + headerJson.byteLength + byteLen);
  new DataView(stBytes.buffer).setBigUint64(0, BigInt(headerJson.byteLength), true);
  stBytes.set(headerJson, 8);
  stBytes.set(new Uint8Array(weights.buffer), 8 + headerJson.byteLength);

  function tarEntry(name: string, content: Uint8Array): Uint8Array {
    const pad = (512 - (content.byteLength % 512)) % 512;
    const out = new Uint8Array(512 + content.byteLength + pad);
    out.set(new TextEncoder().encode(name), 0);
    out.set(new TextEncoder().encode(content.byteLength.toString(8).padStart(11, "0")), 124);
    out[156] = 48;
    out.set(content, 512);
    return out;
  }

  const e1 = tarEntry("folio-encyclopedia/adapter_config.json", cfgBytes);
  const e2 = tarEntry("folio-encyclopedia/adapter_model.safetensors", stBytes);
  const tar = new Uint8Array(e1.byteLength + e2.byteLength + 1024);
  tar.set(e1, 0);
  tar.set(e2, e1.byteLength);

  const cs = new CompressionStream("gzip");
  const abPromise = new Response(cs.readable).arrayBuffer();
  const writer = cs.writable.getWriter();
  await Promise.all([abPromise, writer.write(tar).then(() => writer.close())]);
  const gz = new Uint8Array(await abPromise);

  const parsed = await parseAnyLora(gz);
  assert.equal(parsed.alpha, 16);
  assert.ok(parsed.pairs.get("blk.0.attn_q.weight"));
});

test("WasmSimdOptions forwards nCtx/nBatch, passes LoRA to wllama, and honors AbortSignal", async () => {
  const storage = new MemoryStorage();
  await storage.put("mink-xs-scout-135m-q4_k_m.gguf", new Uint8Array([1, 2, 3, 4]));
  await storage.put("mink-lora-rust.gguf", new Uint8Array([0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0]));

  let capturedConfig: Record<string, unknown> | undefined;
  let completionCalls = 0;
  const mockWllama: WllamaLike = {
    async loadModel(_blobs, config) {
      capturedConfig = config;
    },
    async createCompletion() {
      completionCalls += 1;
      return "should not run";
    },
    async exit() {},
  };

  const engine = new NioWebEngine({
    storage,
    wasmOptions: {
      nCtx: 4096,
      nBatch: 256,
      wllamaFactory: () => mockWllama,
    },
  });

  await engine.init("browser-models", "cpu");
  const loaded = await engine.load("mink-xs", "rust");
  assert.equal(capturedConfig?.n_ctx, 4096);
  assert.equal(capturedConfig?.n_batch, 256);
  assert.ok(Array.isArray(capturedConfig?.lora_adapters));
  assert.equal((capturedConfig?.lora_adapters as unknown[]).length, 1);
  assert.equal(loaded.loraName, "mink-lora-rust.gguf");
  assert.equal(loaded.loraFallbackReason, undefined);

  const ac = new AbortController();
  ac.abort();
  await assert.rejects(
    () => engine.generateStream("hello", { signal: ac.signal, useWeb: false }, () => {}),
    (err: unknown) => err instanceof Error && err.name === "AbortError"
  );
  assert.equal(completionCalls, 0);
});

test("Orca pod switching uses slash-separated modelId to prevent WebGPU baseKey cache collision", async () => {
  const storage = new MemoryStorage();
  await storage.put("orca-xs-lead-135m-q4_k_m.gguf", new Uint8Array([1, 2, 3, 4]));
  for (const pod of ORCA_PODS) {
    await storage.put(`orca-xs-${pod}-135m-q4_k_m.gguf`, new Uint8Array([1, 2, 3, 4]));
  }

  const loadedModelIds: string[] = [];
  const mockWllama: WllamaLike = {
    async loadModel() {},
    async createCompletion(prompt, opts) {
      const out = prompt.includes("route") ? "pod-5" : "answer";
      opts.onNewToken?.(1, new TextEncoder().encode(out), out);
      return out;
    },
    async exit() {},
  };

  const engine = new NioWebEngine({
    storage,
    wasmOptions: {
      wllamaFactory: () => mockWllama,
    },
  });

  // Spy on active backend load via WasmSimdBackend wrapper
  const origWasmLoad = (engine as unknown as { wasmBackend: { load: (p: { modelId: string }) => Promise<void> } }).wasmBackend.load.bind(
    (engine as unknown as { wasmBackend: { load: (p: { modelId: string }) => Promise<void> } }).wasmBackend
  );
  (engine as unknown as { wasmBackend: { load: (p: { modelId: string }) => Promise<void> } }).wasmBackend.load = async (
    params: { modelId: string }
  ) => {
    loadedModelIds.push(params.modelId);
    await origWasmLoad(params);
  };

  await engine.init("browser-models", "cpu");
  await engine.load("orca-xs");
  await engine.generateStream("Hello there", { pod: "pod-5", useWeb: false }, () => {});
  await engine.generateStream("Write rust code", { pod: "pod-0", useWeb: false }, () => {});

  assert.ok(loadedModelIds.includes("orca-xs"));
  assert.ok(loadedModelIds.includes("orca-xs/pod-5"));
  assert.ok(loadedModelIds.includes("orca-xs/pod-0"));
  assert.ok(!loadedModelIds.some((id) => id.startsWith("orca-xs:")));
});

test("fetchWithProgressAndVerify handles known Content-Length, chunked streams, and SHA-256 check", async () => {
  const payload = new Uint8Array([10, 20, 30, 40, 50, 60]);
  const expected = await sha256Hex(payload);
  const origFetch = globalThis.fetch;

  try {
    // 1. Known Content-Length path
    globalThis.fetch = (async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(payload.subarray(0, 2));
            controller.enqueue(payload.subarray(2));
            controller.close();
          },
        }),
        { status: 200, headers: { "content-length": String(payload.byteLength) } }
      )) as typeof fetch;

    const got1 = await fetchWithProgressAndVerify("art-1", "https://example.test/a", expected);
    assert.deepEqual(got1, payload);

    // 2. Unknown Content-Length path
    globalThis.fetch = (async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(payload.subarray(0, 3));
            controller.enqueue(payload.subarray(3));
            controller.close();
          },
        }),
        { status: 200 }
      )) as typeof fetch;

    const got2 = await fetchWithProgressAndVerify("art-2", "https://example.test/b", expected);
    assert.deepEqual(got2, payload);

    // 3. Mismatch rejects
    await assert.rejects(
      () => fetchWithProgressAndVerify("art-3", "https://example.test/c", "0".repeat(64)),
      /SHA-256 mismatch/
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("recommendedWasmThreads avoids Hyper-Threading contention and WasmSimdOptions.threads overrides", async () => {
  assert.equal(recommendedWasmThreads(8, false, true), 1);
  assert.equal(recommendedWasmThreads(8, true, false), 1);
  assert.equal(recommendedWasmThreads(8, true, true), 4);
  assert.equal(recommendedWasmThreads(16, true, true), 6);
  assert.equal(recommendedWasmThreads(4, true, true), 4);

  const storage = new MemoryStorage();
  await storage.put("mink-xs-scout-135m-q4_k_m.gguf", new Uint8Array([1, 2, 3, 4]));
  let capturedConfig: Record<string, unknown> | undefined;
  const mockWllama: WllamaLike = {
    async loadModel(_blobs, config) {
      capturedConfig = config;
    },
    async createCompletion() {
      return "ok";
    },
    async exit() {},
  };

  const engine = new NioWebEngine({
    storage,
    wasmOptions: {
      threads: 3,
      wllamaFactory: () => mockWllama,
    },
  });
  await engine.init("browser-models", "cpu");
  await engine.load("mink-xs");
  assert.equal(capturedConfig?.n_threads, 3);
});

test("WebGpuBackend.probeSupport reports diagnostic reason when navigator.gpu is unavailable", async () => {
  const probe = await WebGpuBackend.probeSupport();
  assert.equal(probe.supported, false);
  assert.equal(probe.reason, "no-navigator-gpu");
});

test("NioWebEngine.load streams via storage.getFile without buffering full modelBytes in JS RAM", async () => {
  const fileBlob = new File([new Uint8Array([1, 2, 3, 4, 5])], "mink-xs-scout-135m-q4_k_m.gguf");
  let getCalled = false;
  const fileStorage = {
    kind: "opfs" as const,
    async has(key: string) {
      return key === "mink-xs-scout-135m-q4_k_m.gguf";
    },
    async get() {
      getCalled = true;
      return null;
    },
    async getFile(key: string) {
      return key === "mink-xs-scout-135m-q4_k_m.gguf" ? fileBlob : null;
    },
    async put() {},
    async delete() {},
  };

  let receivedBlob: Blob | undefined;
  const mockWllama: WllamaLike = {
    async loadModel(blobs) {
      receivedBlob = blobs[0];
    },
    async createCompletion() {
      return "ok";
    },
    async exit() {},
  };

  const engine = new NioWebEngine({
    storage: fileStorage,
    wasmOptions: { wllamaFactory: () => mockWllama },
  });
  await engine.init("browser-models", "cpu");
  await engine.load("mink-xs");
  assert.equal(getCalled, false);
  assert.equal(receivedBlob, fileBlob);
});

test("NioWebEngine Owl auto-routing switches folios between turns and defaults creative temperature", async () => {
  const storage = new MemoryStorage();
  await storage.put("owl-0.5b-q4_k_m.gguf", new Uint8Array([1, 2, 3, 4]));
  await storage.put("owl-0.5b.folio-romance.tar.gz", new Uint8Array([1, 2, 3, 4]));
  await storage.put("owl-0.5b.folio-kids.tar.gz", new Uint8Array([5, 6, 7, 8]));
  await storage.put("owl-0.5b.folio-finance.tar.gz", new Uint8Array([9, 10, 11, 12]));

  const origNav = globalThis.navigator;
  const hadOwnGpu = Object.prototype.hasOwnProperty.call(origNav, "gpu");
  const origGpuDesc = Object.getOwnPropertyDescriptor(origNav, "gpu");
  Object.defineProperty(origNav, "gpu", {
    configurable: true,
    value: {
      async requestAdapter() {
        return {
          info: { description: "Mock WebGPU Adapter" },
          async requestDevice() {
            return {};
          },
        };
      },
    },
  });

  const loadCalls: Array<{ modelId: string; loraBytes?: Uint8Array }> = [];
  const genTemps: number[] = [];
  const mockRunner = {
    pipelineInfo: { adapterName: "Mock", arch: "qwen2", nLayers: 1, vocabSize: 10 },
    async load(modelId: string, _bytes: Uint8Array, loraBytes?: Uint8Array) {
      loadCalls.push({ modelId, loraBytes });
    },
    async generateStream(
      _prompt: string,
      opts: { temperature: number },
      onToken: (t: string) => void
    ) {
      genTemps.push(opts.temperature);
      onToken("ok");
      return "ok";
    },
    async unload() {},
  };

  try {
    const engine = new NioWebEngine({
      storage,
      webGpuRunner: mockRunner,
    });
    await engine.init("browser-models", "gpu");
    await engine.load("owl");

    // Turn 1: romance prompt -> loads folio-romance and defaults creative temp 0.6
    const r1 = await engine.generateStream("Write a romance couple story", { useWeb: false }, () => {});
    assert.equal(r1.routedPod, "folio-romance");
    assert.equal(r1.usedLora, "folio-romance");

    // Turn 2: kids prompt -> must re-route to folio-kids rather than staying stuck on folio-romance
    const r2 = await engine.generateStream(
      "Write me a kid stories about little bird",
      { useWeb: false },
      () => {}
    );
    assert.equal(r2.routedPod, "folio-kids");
    assert.equal(r2.usedLora, "folio-kids");

    // Turn 3: finance prompt -> routes to folio-finance and defaults grounded temp 0.0
    const r3 = await engine.generateStream(
      "Analyze quarterly revenue and profit margin",
      { useWeb: false },
      () => {}
    );
    assert.equal(r3.routedPod, "folio-finance");
    assert.equal(r3.usedLora, "folio-finance");

    assert.deepEqual(genTemps, [0.6, 0.6, 0.0]);
    assert.deepEqual(
      loadCalls.map((c) => c.modelId),
      ["owl", "owl:folio-romance", "owl:folio-kids", "owl:folio-finance"]
    );

    // Explicit load-time LoRA remains pinned until unloaded/reloaded
    await engine.load("owl", "folio-romance");
    const r4 = await engine.generateStream(
      "Write me a kid stories about little bird",
      { useWeb: false },
      () => {}
    );
    assert.equal(r4.routedPod, "folio-romance");
    assert.equal(r4.usedLora, "folio-romance");
  } finally {
    if (hadOwnGpu && origGpuDesc) {
      Object.defineProperty(origNav, "gpu", origGpuDesc);
    } else {
      delete (origNav as unknown as { gpu?: unknown }).gpu;
    }
  }
});

test("GgufBpeTokenizer splits smollm/qwen2 contractions, digits, and punctuation using GGUF metadata", () => {
  // Even if multi-digit merges exist in vocab, `smollm` / `qwen2` pre-tokenizers must split digits 1-by-1
  // and split contractions + trailing punctuation cleanly.
  const tokens = [
    "<|im_start|>",
    "<|im_end|>",
    "I",
    "'m",
    "Ġhi",
    "!",
    "2",
    "0",
    "20",
    "Ġ",
    "h",
    "i",
    "'",
    "m",
  ];
  const merges = ["2 0", "Ġh i", "' m"];
  const smollmTok = new GgufBpeTokenizer(
    tokens,
    merges,
    [3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    { model: "gpt2", pre: "smollm", arch: "llama" }
  );
  // Expect: "I" (2), "'m" (3), " " (9), "2" (6), "0" (7) — NOT merged "20" (8) — and "!" (5)
  assert.deepEqual(smollmTok.encode("I'm 20!"), [2, 3, 9, 6, 7, 5]);
});

test("GgufBpeTokenizer supports SentencePiece (model='llama', Phi-3.5 scores & byte fallback) and GGUF header parsing", () => {
  const spTokens = [
    "<unk>",
    "<s>",
    "</s>",
    "<0x0A>",
    "<0xE2>",
    "<0x80>",
    "<0x99>",
    "▁",
    "h",
    "i",
    "▁h",
    "▁hi",
    "!",
    "<|im_start|>",
    "<|im_end|>",
  ];
  const spTypes = [3, 3, 3, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 4, 4];
  const spScores = new Array(spTokens.length).fill(-1000);
  const spTok = new GgufBpeTokenizer(spTokens, [], spTypes, {
    model: "llama",
    pre: "default",
    scores: spScores,
    addSpacePrefix: true,
    arch: "llama",
  });

  // Normal text gets SentencePiece ▁ prefix + lowest-id merge ("▁hi") + byte fallback newline (<0x0A>)
  assert.deepEqual(spTok.encode("hi\n"), [11, 3]);
  // Special token + trailing text does not wrongly inject ▁ before "hi" immediately after <|im_start|>
  assert.deepEqual(spTok.encode("<|im_start|>hi<|im_end|>"), [13, 8, 9, 14]);
  assert.equal(spTok.isStopToken(14), true);
  assert.equal(spTok.decodeToken(11), " hi");
  assert.equal(spTok.decodeToken(3), "\n");
  assert.equal(spTok.decodeToken(14), "");
  // Multi-byte UTF-8 <0xE2><0x80><0x99> -> ’
  assert.equal(spTok.decodeToken(4), "");
  assert.equal(spTok.decodeToken(5), "");
  assert.equal(spTok.decodeToken(6), "’");

  // Verify parseGguf captures tokenizerMeta from a binary GGUF v3 header
  const enc = new TextEncoder();
  const chunks: Uint8Array[] = [];
  const pushU32 = (v: number) => {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v, true);
    chunks.push(b);
  };
  const pushU64 = (v: number) => {
    const b = new Uint8Array(8);
    new DataView(b.buffer).setBigUint64(0, BigInt(v), true);
    chunks.push(b);
  };
  const pushStr = (s: string) => {
    const u = enc.encode(s);
    pushU64(u.byteLength);
    chunks.push(u);
  };
  chunks.push(enc.encode("GGUF"));
  pushU32(3); // version
  pushU64(0); // tensor_count
  pushU64(4); // kv_count
  pushStr("general.architecture");
  pushU32(8);
  pushStr("llama");
  pushStr("tokenizer.ggml.model");
  pushU32(8);
  pushStr("gpt2");
  pushStr("tokenizer.ggml.pre");
  pushU32(8);
  pushStr("smollm");
  pushStr("tokenizer.ggml.tokens");
  pushU32(9);
  pushU32(8);
  pushU64(1);
  pushStr("hi");

  const total = chunks.reduce((s, c) => s + c.byteLength, 0);
  const ggufBytes = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    ggufBytes.set(c, off);
    off += c.byteLength;
  }
  const parsed = parseGguf(ggufBytes);
  assert.equal(parsed.tokenizerMeta?.model, "gpt2");
  assert.equal(parsed.tokenizerMeta?.pre, "smollm");
  assert.equal(parsed.tokenizerMeta?.arch, "llama");
});

test("Herd of Rhino catalog tiers, Pro override filenames, and routing", async () => {
  const engine = new NioWebEngine({ storage: new MemoryStorage() });
  const cat = await engine.catalog();
  for (const id of ["rhino", "rhino-pro", "rhino-max", "rhino-pro-max"]) {
    assert.ok(cat.some((c) => c.id === id), `missing Rhino catalog tier ${id}`);
  }
  assert.equal(parseRhinoRoute("rhino-code"), "rhino-code");
  assert.equal(parseRhinoRoute("Route: sys\n"), "rhino-sys");
  assert.equal(parseRhinoRoute("unknown"), "rhino-think");
  assert.equal(rhinoRoleArtifactFilename("rhino-sec", "rhino-pro"), "rhino-sec-pro-1.7b-q4_k_m.gguf");
  assert.equal(rhinoRoleArtifactFilename("rhino-think", "rhino-pro-max"), "rhino-think-pro-4b-q4_k_m.gguf");
  assert.equal(rhinoRoleArtifactFilename("rhino-code", "rhino-pro-max"), "rhino-code-1.7b-q4_k_m.gguf");
});

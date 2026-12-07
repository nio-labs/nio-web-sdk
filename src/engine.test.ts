import assert from "node:assert/strict";
import test from "node:test";
import { NioWebEngine } from "./engine.js";
import { GgufBpeTokenizer, parseGguf } from "./gguf_parser.js";
import { parseAnyLora } from "./lora.js";
import { ORCA_PODS, parseLeadRoute, podArtifactFilename } from "./orca_pods.js";
import { MemoryStorage } from "./storage.js";
import type { WllamaLike } from "./backends.js";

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

test("WasmSimdOptions forwards nCtx/nBatch, reports LoRA fallback on WASM, and honors AbortSignal", async () => {
  const storage = new MemoryStorage();
  await storage.put("mink-xs-180m-q4_k_m.gguf", new Uint8Array([1, 2, 3, 4]));
  await storage.put("mink-lora-rust.gguf", new Uint8Array([5, 6, 7, 8]));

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
  assert.equal(loaded.loraName, undefined);
  assert.ok(loaded.loraFallbackReason?.includes("WASM SIMD"));

  const ac = new AbortController();
  ac.abort();
  await assert.rejects(
    () => engine.generateStream("hello", { signal: ac.signal, useWeb: false }, () => {}),
    (err: unknown) => err instanceof Error && err.name === "AbortError"
  );
  assert.equal(completionCalls, 0);
});

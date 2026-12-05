import assert from "node:assert/strict";
import test from "node:test";
import { NioWebEngine } from "./engine.js";
import { GgufBpeTokenizer, parseGguf } from "./gguf_parser.js";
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
  assert.equal(podArtifactFilename("orca-omni", "pod-2"), "orca-mini-pod-2-1.5b-q4_k_m.gguf");
});

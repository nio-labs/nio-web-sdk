import assert from "node:assert/strict";
import test from "node:test";
import { NioWebEngine } from "./engine.js";
import { MemoryStorage } from "./storage.js";
import type { WllamaLike } from "./backends.js";

test("NioWebEngine catalog, memory, load fallback, and generateStream", async () => {
  const storage = new MemoryStorage();
  await storage.put("orca-xs-lead-135m-q4_k_m.gguf", new Uint8Array([1, 2, 3, 4]));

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

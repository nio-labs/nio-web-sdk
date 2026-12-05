# `@nio-labs/web-sdk`

**Run local LLMs directly in the browser — blazing WebGPU speed, tiny RAM footprint, from 135M edge models up to 3B–7B.**

Zero backend. Zero API keys. Zero data leaving the user's device. `@nio-labs/web-sdk` streams quantized `.gguf` models (`Q4_K`, `Q6_K`, `Q5_0`, `Q8_0`, `IQ4_NL`, `IQ3_XXS`) and GGUF LoRA adapters right inside Chrome, Edge, Safari, or Firefox using a custom **WebGPU WGSL compute runner** with automatic **WASM SIMD (`@wllama/wllama`)** CPU fallback.

---

## Why `@nio-labs/web-sdk`?

- **Fast WebGPU Compute**: Custom WGSL kernels with shared-memory `x_tile` caching, 2D workgroup dispatch, GQA attention, and GPU 2-stage `argmax` + repeat penalty.
- **Tiny RAM Footprint (135M -> 3B–7B)**: Sequential **Orca Pod Routing** keeps only **one pod resident in memory at a time** (~300 MB active RAM for `Orca XS`, ~624 MB for `Mink S`), while desktop WebGPU scales cleanly to **3B–7B** quantized `.gguf` models.
- **Persistent Browser Cache**: Downloads `.gguf` weights once into **OPFS** (Origin Private File System) or **IndexedDB** with streaming progress and SHA-256 verification.
- **Hot-Swappable LoRA & Owl Folios**: Apply domain LoRA adapters (`rust`, `python-async`) or Owl personas (`folio-kids`, `folio-finance`, `folio-analyst`, `folio-novel`, `folio-romance`, `folio-encyclopedia`) on the fly.
- **On-Device Episodic Memory**: Built-in `/teach` and `"Remember that..."` recall stored locally in browser storage.
- **Universal CPU Fallback**: Seamlessly falls back to multi-threaded WASM SIMD (`@wllama/wllama`) on browsers without WebGPU.

---

## Installation

```bash
npm install @nio-labs/web-sdk
# Optional CPU WASM SIMD fallback:
npm install @wllama/wllama
```

---

## Quick Start

```ts
import { NioWebEngine, NioWebGpuRunner } from "@nio-labs/web-sdk";

const engine = new NioWebEngine({
  webGpuRunner: new NioWebGpuRunner(),
  // Optional WASM SIMD fallback:
  // wasmOptions: {
  //   wllamaFactory: async (paths) => new Wllama(paths),
  // },
});

// 1. Initialize storage & backend ("gpu" | "auto" | "cpu")
await engine.init("nio-web-models", "gpu");

// 2. Pull model into OPFS / IndexedDB with progress
await engine.pull("orca-xs", (p) => {
  const pct = p.totalBytes ? Math.round((p.downloadedBytes / p.totalBytes) * 100) : 0;
  console.log(`Downloading ${p.artifactId}: ${pct}%`);
});

// 3. Load into WebGPU (or WASM SIMD)
const loaded = await engine.load("orca-xs");
console.log(`Loaded ${loaded.tierId} on ${loaded.backend}`);

// 4. Stream tokens in real time
const summary = await engine.generateStream(
  "Explain how WebGPU speeds up local LLMs in 3 bullets.",
  { maxTokens: 256, temperature: 0.2 },
  (token) => process.stdout?.write?.(token) ?? console.log(token)
);

console.log("\nRouted pod:", summary.routedPod);

// 5. Teach persistent user facts
await engine.teach("editor", "Neovim");

// 6. Free GPU/WASM memory when done
await engine.unload();
```

---

## Built-In Model Catalog (135M -> 3B+)

| Family | Tiers | Typical Active RAM | Best For |
| --- | --- | --- | --- |
| **Orca** | `orca-xs`, `orca-s`, `orca-nano`, `orca-mini`, `orca-omni`, `orca-pack` | ~300 MB – 2.4 GB | Multi-pod coding, reasoning & Q&A (1 pod resident at a time) |
| **Mink** | `mink-xs`, `mink-s`, `mink-1.5b`, `mink-pro-3b` | ~334 MB – 2.8 GB | Fast chat, memory recall, self-healing code |
| **Owl + Folios** | `owl-xs`, `owl`, `owl-folios` | ~250 MB – 600 MB | World knowledge, storytelling, finance/analyst personas |
| **Companions** | `viper`, `skate`, `manta`, `beluga`, `blue`, `cheetah`, `tiger`, `fox`, `rabbit` | ~200 MB – 2.9 GB | Dedicated 100M–3B specialists (shell, systems, 3B coding) |

You can also pass your own `catalog` array to `new NioWebEngine({ catalog })` to load **any custom quantized `.gguf` model up to 3B–7B** (within your browser's `maxStorageBufferBindingSize` / WebGPU VRAM budget).

---

## 6-Primitive `NioEngine` API

1. `engine.init(modelsDir, devicePref)` — Detect WebGPU / WASM SIMD / OPFS / COOP-COEP and initialize local storage.
2. `engine.catalog()` — List available models with `installed` status, size, and RAM recommendations.
3. `engine.pull(id, onProgress)` — Download and cache `.gguf` weights in OPFS / IndexedDB.
4. `engine.load(tierId, lora?)` / `engine.unload()` — Load weights onto WebGPU or WASM SIMD and release buffers cleanly.
5. `engine.generateStream(prompt, opts, onToken)` — Stream tokens with conversation history, memory recall, and Orca/Owl routing.
6. `engine.teach(trigger, fact)` / `engine.memories()` — Persist and inspect local episodic facts.

---

## Multi-Threaded WASM (`COOP` / `COEP`) & CORS

To enable `SharedArrayBuffer` multi-threading in the WASM SIMD fallback, serve your app with:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

> **Hosting note:** GitHub Release URLs (`github.com/.../releases/download/...`) redirect without CORS headers in browsers. For production web apps, host your `.gguf` files on a CORS-enabled origin (HuggingFace, Cloudflare R2, S3) or proxy them via your server/worker (see [`nio-web-demo`](https://github.com/nio-labs/nio-web-demo) for a Vite proxy example).

---

## Building & Publishing to npm

```bash
# Install dev dependencies
npm install

# Type-check, compile to dist/, and run tests
npm run build
npm test

# Dry-run the npm tarball contents
npm pack --dry-run

# Publish to npm (public scoped package)
npm publish --access public
```

---

## License

`BSL-1.1` — see [LICENSE](./LICENSE).

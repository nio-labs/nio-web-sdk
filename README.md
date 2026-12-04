# `@nio-labs/web-sdk`

Browser TypeScript SDK for **Nio Orca, Mink, and Owl** models, matching the 6-primitive `NioEngine` interface from `nioxs-sdk`:

- `init(modelsDir, devicePref)`
- `catalog()`
- `pull(id, onProgress)` (OPFS / IndexedDB with SHA-256 verification)
- `load(tier, lora?)` / `unload()`
- `generateStream(prompt, opts, onToken)`
- `teach(trigger, fact)` / `memories()`

## Hybrid WASM SIMD + WebGPU

- **WASM SIMD (`@wllama/wllama`)**: Universal baseline running `.gguf` + LoRAs across mobile and desktop browsers.
- **WebGPU (`navigator.gpu`)**: Accelerates `1.5B+` tiers (`Mink 1.5B`, `Mink Pro 3B`) on supported desktop browsers.

## Multi-Threaded WASM (`COOP` / `COEP`)

To enable `SharedArrayBuffer` multi-threading in `WasmSimdBackend`, serve your web app with:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

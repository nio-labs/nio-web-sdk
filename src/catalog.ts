import type { CatalogEntry } from "./types.js";

/**
 * Default browser catalog matching `crates/sdk/src/catalog.ts`.
 * Mobile browsers (~1–1.5 GB tab cap) target `orca-xs`, `mink-xs`, `mink-s`, and `owl-xs`;
 * desktop WebGPU browsers can also run `mink-1.5b` and `mink-pro-3b`.
 */
export const DEFAULT_WEB_CATALOG: Omit<CatalogEntry, "installed">[] = [
  {
    id: "orca-xs",
    name: "Orca XS (135M Micro-Pod Fleet)",
    family: "orca",
    approxSizeMb: 95,
    recommendedRamMb: 300,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "wasm-simd",
    description:
      "Ultra-light 135M sequential micro-pod fleet (Lead + specialist pods); smooth on mobile browsers.",
    artifacts: [
      {
        id: "orca-xs-lead-135m",
        filename: "orca-xs-lead-135m-q4_k_m.gguf",
        url: "https://github.com/nio-labs/nio-xs-models/releases/latest/download/orca-xs-lead-135m-q4_k_m.gguf",
        sha256: "",
        sizeBytes: 95 * 1024 * 1024,
      },
    ],
  },
  {
    id: "mink-xs",
    name: "Mink XS (2x135M Edge Companion)",
    family: "mink",
    approxSizeMb: 150,
    recommendedRamMb: 334,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "wasm-simd",
    description: "Edge companion for fast chat, memory recall, and light helpers.",
    artifacts: [
      {
        id: "mink-xs-scout-135m",
        filename: "mink-xs-scout-135m-q4_k_m.gguf",
        url: "https://github.com/nio-labs/nio-xs-models/releases/latest/download/mink-xs-scout-135m-q4_k_m.gguf",
        sha256: "",
        sizeBytes: 85 * 1024 * 1024,
      },
    ],
  },
  {
    id: "mink-s",
    name: "Mink S (0.5B IQ3_XXS Reflex)",
    family: "mink",
    approxSizeMb: 280,
    recommendedRamMb: 624,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "wasm-simd",
    description: "0.5B IQ3_XXS reflex model with Wave 1 LoRA support.",
    artifacts: [
      {
        id: "mink-s-reflex-0.5b",
        filename: "mink-s-reflex-0.5b-iq3_xxs.gguf",
        url: "https://github.com/nio-labs/nio-xs-models/releases/latest/download/mink-s-reflex-0.5b-iq3_xxs.gguf",
        sha256: "",
        sizeBytes: 280 * 1024 * 1024,
      },
    ],
  },
  {
    id: "mink-1.5b",
    name: "Mink 1.5B (0.5B Scout + 1.5B Builder)",
    family: "mink",
    approxSizeMb: 1200,
    recommendedRamMb: 1900,
    webCompatible: true,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description:
      "Self-healing hybrid Scout + Builder; recommended on Desktop WebGPU browsers.",
    artifacts: [
      {
        id: "mink-scout-0.5b",
        filename: "mink-scout-0.5b-q4_k_m.gguf",
        url: "https://github.com/nio-labs/nio-xs-models/releases/latest/download/mink-scout-0.5b-q4_k_m.gguf",
        sha256: "",
        sizeBytes: 380 * 1024 * 1024,
      },
      {
        id: "mink-builder-1.5b",
        filename: "mink-builder-1.5b-q4_k_m.gguf",
        url: "https://github.com/nio-labs/nio-xs-models/releases/latest/download/mink-builder-1.5b-q4_k_m.gguf",
        sha256: "",
        sizeBytes: 940 * 1024 * 1024,
      },
    ],
  },
  {
    id: "mink-pro-3b",
    name: "Mink Pro 3B",
    family: "mink",
    approxSizeMb: 1950,
    recommendedRamMb: 2800,
    webCompatible: false,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "High-capacity 3B Mink builder for desktop WebGPU workstations.",
    artifacts: [
      {
        id: "mink-pro-3b",
        filename: "mink-pro-3b-q4_k_m.gguf",
        url: "https://github.com/nio-labs/nio-xs-models/releases/latest/download/mink-pro-3b-q4_k_m.gguf",
        sha256: "",
        sizeBytes: 1950 * 1024 * 1024,
      },
    ],
  },
  {
    id: "owl-xs",
    name: "Owl XS (135M Atlas)",
    family: "owl",
    approxSizeMb: 85,
    recommendedRamMb: 250,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "wasm-simd",
    description: "135M edge encyclopedic & storytelling companion.",
    artifacts: [
      {
        id: "owl-xs-135m",
        filename: "owl-xs-135m-q4_k_m.gguf",
        url: "https://github.com/nio-labs/nio-xs-models/releases/latest/download/owl-xs-135m-q4_k_m.gguf",
        sha256: "",
        sizeBytes: 85 * 1024 * 1024,
      },
    ],
  },
  {
    id: "owl",
    name: "Owl (0.5B Atlas)",
    family: "owl",
    approxSizeMb: 350,
    recommendedRamMb: 600,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "wasm-simd",
    description: "0.5B encyclopedic world-knowledge & CSV/Math guard companion.",
    artifacts: [
      {
        id: "owl-0.5b",
        filename: "owl-0.5b-q4_k_m.gguf",
        url: "https://github.com/nio-labs/nio-xs-models/releases/latest/download/owl-0.5b-q4_k_m.gguf",
        sha256: "",
        sizeBytes: 350 * 1024 * 1024,
      },
    ],
  },
  {
    id: "mink_loras",
    name: "Mink LoRA Adapter Pack",
    family: "lora_bundle",
    approxSizeMb: 120,
    recommendedRamMb: 128,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "wasm-simd",
    description: "Domain-specialized GGUF LoRA adapters for Mink tiers.",
    artifacts: [],
  },
];

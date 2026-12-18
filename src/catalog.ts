import { ORCA_PODS } from "./orca_pods.js";
import { OWL_FOLIOS } from "./owl_folios.js";
import { RHINO_HERD_ROLES, rhinoRoleArtifactFilename } from "./rhino.js";
import type { ArtifactSpec, CatalogEntry } from "./types.js";

const HF_BASE = "https://huggingface.co/monynith/nio-xs-models/resolve/main";

function makeOrcaFleet(
  _leadTag: string,
  leadId: string,
  leadFilename: string,
  leadMb: number,
  _podTag: string,
  podPrefix: string,
  podSizeLabel: string,
  podMb: number
): ArtifactSpec[] {
  const list: ArtifactSpec[] = [
    {
      id: leadId,
      filename: leadFilename,
      url: `${HF_BASE}/${leadFilename}`,
      sha256: "",
      sizeBytes: leadMb * 1024 * 1024,
    },
  ];
  for (const pod of ORCA_PODS) {
    const filename = `${podPrefix}-${pod}-${podSizeLabel}-q4_k_m.gguf`;
    list.push({
      id: `${podPrefix}-${pod}-${podSizeLabel}`,
      filename,
      url: `${HF_BASE}/${filename}`,
      sha256: "",
      sizeBytes: podMb * 1024 * 1024,
    });
  }
  return list;
}

/**
 * Default browser catalog covering Orca (`XS`, `S`, `Nano`, `Mini`, `Omni`, `Pack`),
 * Mink (`XS`, `S`, `1.5B`, `Pro 3B`), Owl (`XS`, `0.5B`), and `mink_loras`.
 */
function makeRhinoHerd(tierId: string, mbPerRhino: number): ArtifactSpec[] {
  const roles = ["rhino-lead", ...RHINO_HERD_ROLES];
  const isFlash = tierId.endsWith("-flash");
  const isMax = tierId.includes("max");
  return roles.map((roleId) => {
    const filename = rhinoRoleArtifactFilename(roleId, tierId);
    const sizeMb =
      isFlash && roleId === "rhino-lead"
        ? 397
        : isMax && (roleId === "rhino-lead" || roleId === "rhino-think")
          ? mbPerRhino
          : 1100;
    return {
      id: filename.replace(/\.gguf$/, ""),
      filename,
      url: `${HF_BASE}/${filename}`,
      sha256: "",
      sizeBytes: sizeMb * 1024 * 1024,
    };
  });
}

export const DEFAULT_WEB_CATALOG: Omit<CatalogEntry, "installed">[] = [
  {
    id: "orca-xs",
    name: "Orca XS (135M×13 Pod Fleet)",
    family: "orca",
    approxSizeMb: 1235,
    recommendedRamMb: 300,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "wasm-simd",
    description:
      "Ultra-light 135M sequential micro-pod fleet (1 Lead + 12 specialist pods); ~300 MB active RAM.",
    artifacts: makeOrcaFleet(
      "v0.9.2",
      "orca-xs-lead-135m",
      "orca-xs-lead-135m-q4_k_m.gguf",
      95,
      "v0.9.2",
      "orca-xs",
      "135m",
      95
    ),
  },
  {
    id: "orca-s",
    name: "Orca S (135M Lead + 12×0.5B Pods)",
    family: "orca",
    approxSizeMb: 4655,
    recommendedRamMb: 750,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "wasm-simd",
    description: "135M fast router Lead paired with 12×0.5B Nano specialist pods.",
    artifacts: makeOrcaFleet(
      "v0.9.2",
      "orca-xs-lead-135m",
      "orca-xs-lead-135m-q4_k_m.gguf",
      95,
      "v0.6.0",
      "orca-nano",
      "0.5b",
      380
    ),
  },
  {
    id: "orca-nano",
    name: "Orca Nano (0.5B×13 Pod Fleet)",
    family: "orca",
    approxSizeMb: 4940,
    recommendedRamMb: 900,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "webgpu",
    description: "0.5B Q4_K_M Lead + 12 specialist compiler & reasoning pods.",
    artifacts: makeOrcaFleet(
      "v0.6.0",
      "orca-nano-lead-0.5b",
      "orca-nano-lead-0.5b-q4_k_m.gguf",
      380,
      "v0.6.0",
      "orca-nano",
      "0.5b",
      380
    ),
  },
  {
    id: "orca-mini",
    name: "Orca Mini (1.5B×13 Pod Fleet)",
    family: "orca",
    approxSizeMb: 12220,
    recommendedRamMb: 2400,
    webCompatible: true,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "1.5B Q4_K_M Lead + 12 specialist coding & reasoning pods (Desktop WebGPU).",
    artifacts: makeOrcaFleet(
      "v0.6.0",
      "orca-lead-1.5b",
      "orca-lead-1.5b-q4_k_m.gguf",
      940,
      "v0.6.0",
      "orca",
      "1-5b",
      940
    ),
  },
  {
    id: "orca-omni",
    name: "Orca Omni (0.5B Lead + 12×1.5B Pods)",
    family: "orca",
    approxSizeMb: 11660,
    recommendedRamMb: 2000,
    webCompatible: true,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "Hybrid 0.5B fast Lead router + 12×1.5B heavy escalation pods.",
    artifacts: makeOrcaFleet(
      "v0.6.0",
      "orca-nano-lead-0.5b",
      "orca-nano-lead-0.5b-q4_k_m.gguf",
      380,
      "v0.6.0",
      "orca",
      "1-5b",
      940
    ),
  },
  {
    id: "orca-pack",
    name: "Orca Pack (1.5B Lead + 12×0.5B Pods)",
    family: "orca",
    approxSizeMb: 5500,
    recommendedRamMb: 2000,
    webCompatible: true,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "Mixture-of-Agents fleet: 1.5B Lead orchestrating 12×0.5B specialist pods.",
    artifacts: makeOrcaFleet(
      "v0.6.0",
      "orca-lead-1.5b",
      "orca-lead-1.5b-q4_k_m.gguf",
      940,
      "v0.6.0",
      "orca-nano",
      "0.5b",
      380
    ),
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
        url: `${HF_BASE}/mink-xs-scout-135m-q4_k_m.gguf`,
        sha256: "",
        sizeBytes: 85 * 1024 * 1024,
      },
    ],
  },
  {
    id: "mink-s",
    name: "Mink S (0.5B Q4_K_M)",
    family: "mink",
    approxSizeMb: 380,
    recommendedRamMb: 720,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "wasm-simd",
    description: "0.5B Q4_K_M fast conversational & coding model with Wave 1 LoRA support.",
    artifacts: [
      {
        id: "mink-scout-0.5b",
        filename: "mink-scout-0.5b-q4_k_m.gguf",
        url: `${HF_BASE}/mink-scout-0.5b-q4_k_m.gguf`,
        sha256: "",
        sizeBytes: 380 * 1024 * 1024,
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
        url: `${HF_BASE}/mink-scout-0.5b-q4_k_m.gguf`,
        sha256: "",
        sizeBytes: 380 * 1024 * 1024,
      },
      {
        id: "mink-builder-1.5b",
        filename: "mink-builder-1.5b-q4_k_m.gguf",
        url: `${HF_BASE}/mink-builder-1.5b-q4_k_m.gguf`,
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
        url: `${HF_BASE}/mink-pro-3b-q4_k_m.gguf`,
        sha256: "",
        sizeBytes: 1950 * 1024 * 1024,
      },
    ],
  },
  {
    id: "owl-xs",
    name: "Owl XS (135M Atlas + 6 Folios)",
    family: "owl",
    approxSizeMb: 120,
    recommendedRamMb: 250,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "wasm-simd",
    description: "135M edge encyclopedic & storytelling companion with all 6 Owl Folios.",
    artifacts: [
      {
        id: "owl-xs-135m",
        filename: "owl-xs-135m-q4_k_m.gguf",
        url: `${HF_BASE}/owl-xs-135m-q4_k_m.gguf`,
        sha256: "",
        sizeBytes: 85 * 1024 * 1024,
      },
      ...OWL_FOLIOS.map((folio) => ({
        id: `owl-xs-135m.${folio}`,
        filename: `owl-xs-135m.${folio}.tar.gz`,
        url: `${HF_BASE}/owl-xs-135m.${folio}.tar.gz`,
        sha256: "",
        sizeBytes: 6 * 1024 * 1024,
      })),
    ],
  },
  {
    id: "owl",
    name: "Owl (0.5B Atlas + 6 Folios)",
    family: "owl",
    approxSizeMb: 398,
    recommendedRamMb: 600,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "wasm-simd",
    description: "0.5B encyclopedic world-knowledge & storytelling companion with all 6 Owl Folios.",
    artifacts: [
      {
        id: "owl-0.5b",
        filename: "owl-0.5b-q4_k_m.gguf",
        url: `${HF_BASE}/owl-0.5b-q4_k_m.gguf`,
        sha256: "",
        sizeBytes: 350 * 1024 * 1024,
      },
      ...OWL_FOLIOS.map((folio) => ({
        id: `owl-0.5b.${folio}`,
        filename: `owl-0.5b.${folio}.tar.gz`,
        url: `${HF_BASE}/owl-0.5b.${folio}.tar.gz`,
        sha256: "",
        sizeBytes: 8 * 1024 * 1024,
      })),
    ],
  },
  {
    id: "cheetah",
    name: "Cheetah (1.5B Code Sprinter)",
    family: "companion",
    approxSizeMb: 1066,
    recommendedRamMb: 1700,
    webCompatible: true,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "Qwen2.5-Coder-1.5B sovereign sub-20ms code sprinter.",
    artifacts: [
      {
        id: "cheetah",
        filename: "cheetah.1.5b-q4km.gguf",
        url: `${HF_BASE}/cheetah.1.5b-q4km.gguf`,
        sha256: "cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046",
        sizeBytes: 1_117_320_768,
      },
    ],
  },
  {
    id: "tiger",
    name: "Tiger (3B Vibe Coder)",
    family: "companion",
    approxSizeMb: 2007,
    recommendedRamMb: 2900,
    webCompatible: true,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "Qwen2.5-Coder-3B sovereign vibe coder & daily workhorse.",
    artifacts: [
      {
        id: "tiger",
        filename: "tiger.3b-q4km.gguf",
        url: `${HF_BASE}/tiger.3b-q4km.gguf`,
        sha256: "724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7",
        sizeBytes: 2_104_932_800,
      },
    ],
  },
  {
    id: "fox",
    name: "Fox (3B Articulate Mentor)",
    family: "companion",
    approxSizeMb: 2007,
    recommendedRamMb: 2900,
    webCompatible: true,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "Qwen2.5-Coder-3B articulate mentor & pair programmer.",
    artifacts: [
      {
        id: "fox",
        filename: "fox.3b-q4km.gguf",
        url: `${HF_BASE}/tiger.3b-q4km.gguf`,
        sha256: "724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7",
        sizeBytes: 2_104_932_800,
      },
    ],
  },
  {
    id: "rabbit",
    name: "Rabbit (3B Deep Thinker)",
    family: "companion",
    approxSizeMb: 2007,
    recommendedRamMb: 2900,
    webCompatible: true,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "Qwen2.5-Coder-3B deep thinker & root-cause detective.",
    artifacts: [
      {
        id: "rabbit",
        filename: "rabbit.3b-q4km.gguf",
        url: `${HF_BASE}/tiger.3b-q4km.gguf`,
        sha256: "724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7",
        sizeBytes: 2_104_932_800,
      },
    ],
  },
  {
    id: "beluga",
    name: "Beluga (1.5B Lead Architect)",
    family: "companion",
    approxSizeMb: 610,
    recommendedRamMb: 1100,
    webCompatible: true,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "Qwen2.5-1.5B sovereign lead architect (v-µLM Companion).",
    artifacts: [
      {
        id: "beluga",
        filename: "beluga.vmicrolm-vector.gguf",
        url: `${HF_BASE}/beluga.vmicrolm-vector.gguf`,
        sha256: "d2d4642d36b907c8658301208e8cd4ab3c6d72051a37a780ebc35a56ff83d5ba",
        sizeBytes: 639_362_560,
      },
    ],
  },
  {
    id: "blue",
    name: "Blue (Phi-3.5 Reflex Lead)",
    family: "companion",
    approxSizeMb: 1430,
    recommendedRamMb: 2100,
    webCompatible: true,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "Phi-3.5-mini-instruct sovereign reflex lead (Desktop WebGPU).",
    artifacts: [
      {
        id: "blue",
        filename: "blue.vmicrolm-reflex.gguf",
        url: `${HF_BASE}/blue.vmicrolm-reflex.gguf`,
        sha256: "6b673f5a2ed71eced7b6cc947beccf3cf3f669eb25d6e6233c48e47e11e9bb32",
        sizeBytes: 1_499_437_216,
      },
    ],
  },
  {
    id: "owl-folios",
    name: "Owl Folio Pack (6 Personas)",
    family: "lora_bundle",
    approxSizeMb: 48,
    recommendedRamMb: 64,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "webgpu",
    description:
      "6 Owl Folio adapters (folio-kids, folio-encyclopedia, folio-finance, folio-analyst, folio-novel, folio-romance).",
    artifacts: OWL_FOLIOS.map((folio) => ({
      id: `owl-0.5b.${folio}`,
      filename: `owl-0.5b.${folio}.tar.gz`,
      url: `${HF_BASE}/owl-0.5b.${folio}.tar.gz`,
      sha256: "",
      sizeBytes: 8 * 1024 * 1024,
    })),
  },
  {
    id: "rhino-flash",
    name: "Herd of Rhino Flash (0.6B Lead + 1.7B)",
    family: "rhino",
    approxSizeMb: 1500,
    recommendedRamMb: 2400,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "webgpu",
    description:
      "Fast 0.6B Rhino Lead router + 1.7B specialist/thinking Rhino Herd for low-TTFT WebGPU, Desktop, and Mobile.",
    artifacts: makeRhinoHerd("rhino-flash", 1100),
  },
  {
    id: "rhino-pro-flash",
    name: "Herd of Rhino Pro Flash (0.6B Lead + 1.7B Uncensored)",
    family: "rhino",
    approxSizeMb: 1500,
    recommendedRamMb: 2400,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "webgpu",
    description:
      "Fast 0.6B Rhino Lead router + uncensored 1.7B qa-pro / think-pro / sec-pro overrides (~0% false refusals).",
    artifacts: makeRhinoHerd("rhino-pro-flash", 1100),
  },
  {
    id: "rhino",
    name: "Herd of Rhino (2×1.7B Parallel)",
    family: "rhino",
    approxSizeMb: 2200,
    recommendedRamMb: 3100,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "webgpu",
    description:
      "13-member shared Qwen3-1.7B Herd (rhino-lead + specialist/thinking Rhino) for WebGPU, Desktop, and Mobile.",
    artifacts: makeRhinoHerd("rhino", 1100),
  },
  {
    id: "rhino-pro",
    name: "Herd of Rhino Pro (2×1.7B Uncensored)",
    family: "rhino",
    approxSizeMb: 2200,
    recommendedRamMb: 3100,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "webgpu",
    description:
      "Shared 1.7B Herd + uncensored qa-pro / think-pro / sec-pro overrides (~0% false refusals).",
    artifacts: makeRhinoHerd("rhino-pro", 1100),
  },
  {
    id: "rhino-max",
    name: "Herd of Rhino Max (2×4B Parallel)",
    family: "rhino",
    approxSizeMb: 5000,
    recommendedRamMb: 6200,
    webCompatible: false,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "High-capacity 2×4B Qwen3-4B-2507 Herd (--max) for workstations.",
    artifacts: makeRhinoHerd("rhino-max", 2500),
  },
  {
    id: "rhino-pro-max",
    name: "Herd of Rhino Pro Max (2×4B Uncensored)",
    family: "rhino",
    approxSizeMb: 5000,
    recommendedRamMb: 6200,
    webCompatible: false,
    mobileCompatible: false,
    preferredWebBackend: "webgpu",
    description: "High-capacity 2×4B uncensored Rhino Pro Herd (--max).",
    artifacts: makeRhinoHerd("rhino-pro-max", 2500),
  },
  {
    id: "mink_loras",
    name: "Mink LoRA Adapter Pack",
    family: "lora_bundle",
    approxSizeMb: 24,
    recommendedRamMb: 64,
    webCompatible: true,
    mobileCompatible: true,
    preferredWebBackend: "webgpu",
    description: "Domain-specialized GGUF LoRA adapters (python-async, rust, sql, web-api) for Mink & Orca.",
    artifacts: [
      {
        id: "mink-lora-python-async",
        filename: "mink-lora-python-async.gguf",
        url: `${HF_BASE}/mink-lora-python-async.gguf`,
        sha256: "",
        sizeBytes: 6 * 1024 * 1024,
      },
      {
        id: "mink-lora-rust",
        filename: "mink-lora-rust.gguf",
        url: `${HF_BASE}/mink-lora-rust.gguf`,
        sha256: "",
        sizeBytes: 6 * 1024 * 1024,
      },
    ],
  },
];

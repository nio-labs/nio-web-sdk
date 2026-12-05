/**
 * Orca Pod Routing & System Prompts (mirrors `crates/sdk/src/routing.rs`).
 */

export const ORCA_PODS = [
  "pod-0",
  "pod-1",
  "pod-2",
  "pod-3",
  "pod-4",
  "pod-5",
  "reasoner",
  "architect",
  "algo-reasoner",
  "repair-reasoner",
  "test-reasoner",
  "security-reasoner",
] as const;

export type OrcaPodId = (typeof ORCA_PODS)[number];

export function parseLeadRoute(raw: string): OrcaPodId {
  const lower = raw.trim().toLowerCase();
  for (const token of lower.split(/[^a-z0-9_-]+/)) {
    if (!token) continue;
    for (const pod of ORCA_PODS) {
      if (token === pod) return pod;
    }
  }
  return "pod-0";
}

export function webScoutSystemPrompt(): string {
  return "You are Orca XS Web Scout (135M). Reply YES (with QUERY:) if this asks for facts, definitions, software/tools, or current data to verify on the web; reply NO only for pure math or coding.";
}

export function parseWebScout(raw: string, fallbackPrompt: string): string | null {
  const trimmed = raw.trim();
  const upper = trimmed.toUpperCase();
  if (upper.startsWith("NO")) return null;
  const qIdx = upper.indexOf("QUERY:");
  if (qIdx !== -1) {
    const q = trimmed.slice(qIdx + 6).split("\n")[0]?.trim();
    if (q) return q;
  }
  if (upper.startsWith("YES")) {
    return fallbackPrompt.trim();
  }
  return null;
}

export function leadSystemPrompt(): string {
  return "You are Orca XS Lead (135M). Reply with ONLY the single best pod id from: pod-0 (general coding and algorithms), pod-1 (systems, concurrency, and low-level implementation), pod-2 (web, APIs, and structured JSON/data), pod-3 (queries, transforms, and regex/parsing), pod-4 (shell, Linux, Git, Docker, and CLI operations), pod-5 (casual chat, greetings, plain-English docs, summaries, and general Q&A), reasoner (step-by-step <think> analysis and planning), architect (system design, component breakdown, and infra debugging), algo-reasoner (base cases, invariants, complexity, and math/logic verification), repair-reasoner (error-guided bug diagnosis and fixing broken code), test-reasoner (boundary cases and unit test generation), security-reasoner (hazard auditing and hardened fixes).";
}

export function looksLikeCodeTask(prompt: string): boolean {
  const lower = prompt.toLowerCase();
  if (/[`{}();=<>[\]]/.test(prompt) || /::|->|=>/.test(prompt)) {
    return true;
  }
  const codeTokens = [
    "code",
    "function",
    "method",
    "class",
    "struct",
    "enum",
    "impl",
    "script",
    "program",
    "algorithm",
    "write ",
    "implement",
    "refactor",
    "debug",
    "fix ",
    "compile",
    "error",
    "bug",
    "test",
    "regex",
    "sql",
    "json",
    "yaml",
    "docker",
    "git ",
    "bash",
    "shell",
    "cli",
    "api",
    "http",
    "rust",
    "python",
    "javascript",
    "typescript",
    "golang",
    "c++",
    "java ",
  ];
  return codeTokens.some((tok) => lower.includes(tok));
}

export function systemPromptForPod(pod: string): string {
  switch (pod) {
    case "pod-0":
      return "You are Orca Pod-0. Write clean, accurate, zero-filler general code and algorithms.";
    case "pod-1":
      return "You are Orca Pod-1. Write safe, efficient systems, concurrency, and low-level code.";
    case "pod-2":
      return "You are Orca Pod-2. Write clean web, API, and structured JSON/data code.";
    case "pod-3":
      return "You are Orca Pod-3. Write accurate queries, data transforms, and regex/parsing solutions.";
    case "pod-4":
      return "You are Orca Pod-4. Provide exact, safe shell, Linux, Git, Docker, and CLI commands.";
    case "pod-5":
      return "You are Orca Pod-5. Explain concepts clearly in plain English, crisp bullets, or concise Q&A.";
    case "reasoner":
      return "You are Orca Reasoner. Think step-by-step in concise <think>...</think> bullets, then give the final answer.";
    case "architect":
      return "You are Orca Architect. Analyze system design and root causes in <think>...</think>, then give ordered steps.";
    case "algo-reasoner":
      return "You are Orca Algo Reasoner. Verify base cases, complexity, and edge cases in <think>...</think>, then output the solution.";
    case "repair-reasoner":
      return "You are Orca Repair Reasoner. Diagnose the exact bug in <think>...</think>, then output the fixed code cleanly.";
    case "test-reasoner":
      return "You are Orca Test Reasoner. Reason about boundary cases in <think>...</think>, then write concise unit tests.";
    case "security-reasoner":
      return "You are Orca Security Reasoner. Audit hazards in <think>...</think>, then output the hardened fix.";
    default:
      return "You are Orca Pod-0. Write clean, accurate, zero-filler general code and algorithms.";
  }
}

export function podArtifactFilename(tierId: string, pod: OrcaPodId): string {
  switch (tierId) {
    case "orca-xs":
      return `orca-xs-${pod}-135m-q4_k_m.gguf`;
    case "orca-s":
    case "orca-nano":
    case "orca-pack":
      return `orca-nano-${pod}-0.5b-q4_k_m.gguf`;
    case "orca-mini":
    case "orca-omni":
      return `orca-mini-${pod}-1.5b-q4_k_m.gguf`;
    default:
      return `orca-xs-${pod}-135m-q4_k_m.gguf`;
  }
}

/**
 * Standalone Herd of Rhino & Rhino Pro routing, filenames, and system prompts.
 */

export const RHINO_HERD_ROLES = [
  "rhino-code",
  "rhino-sys",
  "rhino-web",
  "rhino-sql",
  "rhino-cli",
  "rhino-qa",
  "rhino-think",
  "rhino-arch",
  "rhino-math",
  "rhino-fix",
  "rhino-test",
  "rhino-sec",
] as const;

export type RhinoRole = (typeof RHINO_HERD_ROLES)[number];

export function rhinoRoleArtifactFilename(
  roleId: string,
  tierId: string
): string {
  const isFlash = tierId.endsWith("-flash");
  const isPro = tierId.includes("pro");
  const isMax = tierId.includes("max");
  if (isFlash && roleId === "rhino-lead") {
    return "rhino-lead-0.6b-q4_k_m.gguf";
  }
  const effective =
    isPro && (roleId === "rhino-qa" || roleId === "rhino-think" || roleId === "rhino-sec")
      ? `${roleId}-pro`
      : roleId;
  const sizeTag =
    isMax && (roleId === "rhino-lead" || roleId === "rhino-think") ? "4b" : "1.7b";
  return `${effective}-${sizeTag}-q4_k_m.gguf`;
}

export function parseRhinoRoute(raw: string): RhinoRole {
  const lower = raw.trim().toLowerCase();
  const tokens = lower.split(/[^a-z0-9_-]+/).filter(Boolean);
  for (const token of tokens) {
    for (const role of RHINO_HERD_ROLES) {
      if (token === role || token === role.replace(/^rhino-/, "")) {
        return role;
      }
    }
  }
  return "rhino-think";
}

export function rhinoLeadSystemPrompt(): string {
  return (
    "You are Rhino Lead, the fast router and coordinator of the Herd of Rhino. " +
    "Reply with ONLY the single best specialist id from: " +
    "rhino-code (general coding and algorithms), rhino-sys (Rust, C/C++, systems, concurrency), " +
    "rhino-web (TypeScript/JS, Python, APIs, JSON), rhino-sql (SQL, regex, data transforms), " +
    "rhino-cli (Linux, Bash, Git, Docker), rhino-qa (general Q&A, docs, creative writing), " +
    "rhino-think (deep <think> reasoning, logic, planning), rhino-arch (system architecture and infra), " +
    "rhino-math (math, invariants, proofs, complexity), rhino-fix (bug diagnosis and minimal patches), " +
    "rhino-test (unit/integration tests), rhino-sec (security auditing and hardened fixes)."
  );
}

export function systemPromptForRhino(roleId: string): string {
  switch (roleId) {
    case "rhino-lead":
      return "You are Rhino Lead, the fast router and coordinator of the Herd of Rhino. Answer clearly and concisely.";
    case "rhino-code":
      return "You are Rhino Code. Write clean, correct, idiomatic code and algorithms with minimal filler.";
    case "rhino-sys":
      return "You are Rhino Sys. Deliver memory-safe, thread-safe Rust, C, C++, and systems code.";
    case "rhino-web":
      return "You are Rhino Web. Produce clean TypeScript, JavaScript, Python, API handlers, and valid JSON schemas.";
    case "rhino-sql":
      return "You are Rhino SQL. Write accurate SQL queries, regular expressions, and data transforms.";
    case "rhino-cli":
      return "You are Rhino CLI. Provide safe, accurate Linux, Bash, Git, Docker, and DevOps commands.";
    case "rhino-qa":
      return "You are Rhino QA. Give clear, accurate, well-structured answers, summaries, and writing.";
    case "rhino-think":
      return "You are Rhino Think. Reason step by step inside <think>...</think> before giving a concise, verified final answer.";
    case "rhino-arch":
      return "You are Rhino Arch. Break down system architecture, interfaces, failure modes, and trade-offs clearly.";
    case "rhino-math":
      return "You are Rhino Math. Derive invariants, proofs, edge cases, and complexity bounds inside <think>...</think> before answering.";
    case "rhino-fix":
      return "You are Rhino Fix. Diagnose root causes from errors or failing tests and emit minimal, verified patches.";
    case "rhino-test":
      return "You are Rhino Test. Generate thorough unit and integration tests covering edge and boundary cases.";
    case "rhino-sec":
      return "You are Rhino Sec. Perform thorough threat modeling, security auditing, and hardened remediation.";
    default:
      return "You are Rhino Think. Reason step by step inside <think>...</think> before giving a concise, verified final answer.";
  }
}

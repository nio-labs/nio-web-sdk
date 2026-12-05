/**
 * Owl Folio Personas & Routing (mirrors `crates/provider/src/owl_xs.rs`).
 */

export const OWL_FOLIOS = [
  "folio-kids",
  "folio-encyclopedia",
  "folio-finance",
  "folio-analyst",
  "folio-novel",
  "folio-romance",
] as const;

export type OwlFolioId = (typeof OWL_FOLIOS)[number];

export function parseOwlFolio(input: string): OwlFolioId | null {
  switch (input.trim().toLowerCase()) {
    case "kids":
    case "folio-kids":
    case "story":
      return "folio-kids";
    case "encyclopedia":
    case "folio-encyclopedia":
    case "wiki":
    case "knowledge":
      return "folio-encyclopedia";
    case "finance":
    case "folio-finance":
    case "csv":
      return "folio-finance";
    case "analyst":
    case "folio-analyst":
      return "folio-analyst";
    case "novel":
    case "folio-novel":
    case "fiction":
      return "folio-novel";
    case "romance":
    case "folio-romance":
      return "folio-romance";
    default:
      return null;
  }
}

export function routeOwlFolio(prompt: string): OwlFolioId {
  const lower = prompt.toLowerCase();
  if (/\b(kid|kids|child|children|bedtime|fairy\s*tale)\b/.test(lower)) return "folio-kids";
  if (/\b(romance|love\s*story|heartbreak|date|couple)\b/.test(lower)) return "folio-romance";
  if (/\b(novel|chapter|story\s*bible|protagonist|fiction|write\s+a\s+story)\b/.test(lower)) {
    return "folio-novel";
  }
  if (/\b(revenue|profit|ebitda|margin|balance\s*sheet|cash\s*flow|csv|quarterly|q[1-4]\b)\b/.test(lower)) {
    return "folio-finance";
  }
  if (/\b(analy[sz]e|comparison|trade-?off|swot|report|benchmark)\b/.test(lower)) {
    return "folio-analyst";
  }
  return "folio-encyclopedia";
}

export function owlFolioSystemPrompt(folio: OwlFolioId): string {
  switch (folio) {
    case "folio-kids":
      return "You are Owl (Kids Folio), a warm children's storyteller created by Nio Labs. Write strictly in English.";
    case "folio-encyclopedia":
      return "You are Owl (Encyclopedia Folio), created by Nio Labs. Answer strictly in English concisely and accurately from verified facts.";
    case "folio-finance":
      return "You are Owl (Finance Folio), created by Nio Labs. Analyze the financial data accurately in English using verified numbers from the provided context.";
    case "folio-analyst":
      return "You are Owl (Analyst Folio), created by Nio Labs. Write structured, objective analysis strictly in English.";
    case "folio-novel":
      return "You are Owl (Novel Folio), created by Nio Labs. Write vivid, emotionally grounded fiction strictly in English.";
    case "folio-romance":
      return "You are Owl (Romance Folio), created by Nio Labs. Write emotionally grounded dialogue and narrative prose strictly in English.";
  }
}

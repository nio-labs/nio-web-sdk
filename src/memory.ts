import type { WebStorageBackend } from "./storage.js";
import type { MemoryEntry } from "./types.js";

const MEMORY_KEY = "mink_memory.jsonl";
const WEB_MEMORY_TTL_SECS = 24 * 60 * 60;

function tokenize(text: string): Set<string> {
  return new Set(
    text
      .toLowerCase()
      .split(/[^a-z0-9_]+/)
      .filter((t) => t.length >= 2)
  );
}

export async function loadMemories(storage: WebStorageBackend): Promise<MemoryEntry[]> {
  const bytes = await storage.get(MEMORY_KEY);
  if (!bytes) return [];
  const raw = new TextDecoder().decode(bytes);
  const out: MemoryEntry[] = [];
  for (const line of raw.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      out.push(JSON.parse(trimmed) as MemoryEntry);
    } catch {
      // Skip malformed lines
    }
  }
  return out;
}

export async function appendMemory(
  storage: WebStorageBackend,
  scope: string,
  trigger: string,
  content: string,
  source: string,
  verified: boolean
): Promise<MemoryEntry> {
  const existing = await loadMemories(storage);
  const nextId = existing.reduce((max, m) => Math.max(max, m.id), 0) + 1;
  const entry: MemoryEntry = {
    id: nextId,
    scope,
    trigger: trigger.trim(),
    content: content.trim(),
    source,
    verified,
    createdAt: Math.floor(Date.now() / 1000),
  };
  const updated = [...existing, entry].map((m) => JSON.stringify(m)).join("\n") + "\n";
  await storage.put(MEMORY_KEY, new TextEncoder().encode(updated));
  return entry;
}

export async function retrieveMemories(
  storage: WebStorageBackend,
  query: string,
  limit = 3
): Promise<MemoryEntry[]> {
  const qTokens = tokenize(query);
  if (qTokens.size === 0) return [];
  const now = Math.floor(Date.now() / 1000);
  const all = await loadMemories(storage);
  const scored: Array<{ score: number; entry: MemoryEntry }> = [];

  for (const m of all) {
    if (m.source === "web_healed" && now - m.createdAt > WEB_MEMORY_TTL_SECS) {
      continue;
    }
    const mTokens = new Set([...tokenize(m.trigger), ...tokenize(m.content)]);
    let overlap = 0;
    for (const t of qTokens) {
      if (mTokens.has(t)) overlap += 1;
    }
    if (overlap > 0) {
      scored.push({ score: overlap * 2 + (m.verified ? 1 : 0), entry: m });
    }
  }

  scored.sort((a, b) => b.score - a.score || b.entry.id - a.entry.id);
  return scored.slice(0, limit).map((s) => s.entry);
}

export function extractNaturalTeaching(prompt: string): { trigger: string; fact: string } | null {
  const trimmed = prompt.trim();
  const lower = trimmed.toLowerCase();
  const prefixes = [
    "remember that ",
    "remember: ",
    "remember ",
    "from now on, ",
    "from now on ",
    "note that ",
    "note: ",
    "keep in mind that ",
    "keep in mind ",
    "learn that ",
    "learn: ",
    "correction: ",
    "actually, ",
    "no, ",
  ];
  for (const p of prefixes) {
    if (lower.startsWith(p)) {
      const fact = trimmed.slice(p.length).trim();
      if (fact.length >= 6) {
        const trigger = (fact.split(" is ")[0] ?? fact.split(" are ")[0] ?? fact).trim();
        return { trigger, fact };
      }
    }
  }
  return null;
}

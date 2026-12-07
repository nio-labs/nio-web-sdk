import type { PullProgress } from "./types.js";

export interface WebStorageBackend {
  readonly kind: "opfs" | "indexeddb" | "memory";
  has(key: string): Promise<boolean>;
  get(key: string): Promise<Uint8Array | null>;
  getFile?(key: string): Promise<File | null>;
  put(key: string, data: Uint8Array): Promise<void>;
  delete(key: string): Promise<void>;
}

/**
 * In-memory fallback storage (used in SSR / Node tests when OPFS and IndexedDB are unavailable).
 */
export class MemoryStorage implements WebStorageBackend {
  readonly kind = "memory" as const;
  private readonly store = new Map<string, Uint8Array>();

  async has(key: string): Promise<boolean> {
    return this.store.has(key);
  }

  async get(key: string): Promise<Uint8Array | null> {
    return this.store.get(key) ?? null;
  }

  async put(key: string, data: Uint8Array): Promise<void> {
    this.store.set(key, data);
  }

  async delete(key: string): Promise<void> {
    this.store.delete(key);
  }
}

/**
 * Origin Private File System (OPFS) storage for fast streaming & large `.gguf` weights.
 */
export class OpfsStorage implements WebStorageBackend {
  readonly kind = "opfs" as const;

  constructor(private readonly namespace: string) {}

  private async dir(): Promise<FileSystemDirectoryHandle> {
    const root = await navigator.storage.getDirectory();
    const safe = this.namespace.replace(/[^a-zA-Z0-9._-]/g, "_");
    return root.getDirectoryHandle(safe, { create: true });
  }

  async has(key: string): Promise<boolean> {
    try {
      const d = await this.dir();
      await d.getFileHandle(key);
      return true;
    } catch {
      return false;
    }
  }

  async getFile(key: string): Promise<File | null> {
    try {
      const d = await this.dir();
      const fh = await d.getFileHandle(key);
      return await fh.getFile();
    } catch {
      return null;
    }
  }

  async get(key: string): Promise<Uint8Array | null> {
    const file = await this.getFile(key);
    if (!file) return null;
    return new Uint8Array(await file.arrayBuffer());
  }

  async put(key: string, data: Uint8Array): Promise<void> {
    const d = await this.dir();
    const fh = await d.getFileHandle(key, { create: true });
    const writable = await fh.createWritable();
    try {
      await writable.write(data as unknown as BufferSource);
      await writable.close();
    } catch (err) {
      await writable.abort().catch(() => {});
      await d.removeEntry(key).catch(() => {});
      throw err;
    }
  }

  /**
   * Streams a response body directly to OPFS without buffering the whole artifact in JS heap.
   */
  async putStream(
    key: string,
    stream: ReadableStream<Uint8Array>,
    onChunk?: (downloadedBytes: number) => void
  ): Promise<number> {
    const d = await this.dir();
    const fh = await d.getFileHandle(key, { create: true });
    const writable = await fh.createWritable();
    const reader = stream.getReader();
    let downloaded = 0;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          await writable.write(value as unknown as BufferSource);
          downloaded += value.byteLength;
          onChunk?.(downloaded);
        }
      }
      await writable.close();
      return downloaded;
    } catch (err) {
      await reader.cancel().catch(() => {});
      await writable.abort().catch(() => {});
      await d.removeEntry(key).catch(() => {});
      throw err;
    }
  }

  async delete(key: string): Promise<void> {
    try {
      const d = await this.dir();
      await d.removeEntry(key);
    } catch {
      // Ignore missing entries
    }
  }
}

/**
 * IndexedDB fallback storage for browsers without OPFS.
 */
export class IndexedDbStorage implements WebStorageBackend {
  readonly kind = "indexeddb" as const;
  private readonly dbName: string;
  private readonly storeName = "nio_artifacts";

  constructor(namespace: string) {
    this.dbName = `nio_web_sdk_${namespace.replace(/[^a-zA-Z0-9._-]/g, "_")}`;
  }

  private openDb(): Promise<IDBDatabase> {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(this.dbName, 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains(this.storeName)) {
          req.result.createObjectStore(this.storeName);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async has(key: string): Promise<boolean> {
    const val = await this.get(key);
    return val !== null;
  }

  async get(key: string): Promise<Uint8Array | null> {
    const db = await this.openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(this.storeName, "readonly");
      const req = tx.objectStore(this.storeName).get(key);
      req.onsuccess = () => {
        const res = req.result;
        resolve(res instanceof Uint8Array ? res : res ? new Uint8Array(res) : null);
      };
      req.onerror = () => reject(req.error);
    });
  }

  async put(key: string, data: Uint8Array): Promise<void> {
    const db = await this.openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(this.storeName, "readwrite");
      const req = tx.objectStore(this.storeName).put(data, key);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  }

  async delete(key: string): Promise<void> {
    const db = await this.openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(this.storeName, "readwrite");
      const req = tx.objectStore(this.storeName).delete(key);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  }
}

export function createWebStorage(namespace: string): WebStorageBackend {
  if (typeof navigator !== "undefined" && navigator.storage && "getDirectory" in navigator.storage) {
    return new OpfsStorage(namespace);
  }
  if (typeof indexedDB !== "undefined") {
    return new IndexedDbStorage(namespace);
  }
  return new MemoryStorage();
}

/**
 * Computes lowercase hex SHA-256 digest via Web Crypto API.
 */
export async function sha256Hex(bytes: Uint8Array): Promise<string> {
  if (typeof crypto === "undefined" || !crypto.subtle) {
    throw new Error("Web Crypto subtle.digest is required for SHA-256 verification");
  }
  const digest = await crypto.subtle.digest("SHA-256", bytes as unknown as BufferSource);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function hasExpectedSha256(expectedSha256: string): boolean {
  return Boolean(expectedSha256 && expectedSha256.trim().length === 64);
}

/**
 * Streams an artifact over HTTP with progress callbacks and optional SHA-256 verification.
 * Pre-allocates a single buffer when Content-Length is known to avoid 2x heap spikes.
 */
export async function fetchWithProgressAndVerify(
  artifactId: string,
  url: string,
  expectedSha256: string,
  onProgress?: (progress: PullProgress) => void
): Promise<Uint8Array> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} while downloading ${artifactId}`);
  }
  const rawLen = Number(resp.headers.get("content-length") ?? "0");
  const totalBytes = Number.isFinite(rawLen) && rawLen > 0 ? rawLen : 0;
  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    onProgress?.({ artifactId, downloadedBytes: buf.byteLength, totalBytes: buf.byteLength });
    return verifyOrThrow(artifactId, buf, expectedSha256);
  }

  const reader = resp.body.getReader();
  let prealloc: Uint8Array | null = totalBytes > 0 ? new Uint8Array(totalBytes) : null;
  const chunks: Uint8Array[] = [];
  let downloaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      if (prealloc && downloaded + value.byteLength <= prealloc.byteLength) {
        prealloc.set(value, downloaded);
      } else {
        if (prealloc) {
          if (downloaded > 0) {
            chunks.push(prealloc.subarray(0, downloaded).slice());
          }
          prealloc = null;
        }
        chunks.push(value);
      }
      downloaded += value.byteLength;
      onProgress?.({ artifactId, downloadedBytes: downloaded, totalBytes });
    }
  }

  if (prealloc) {
    const exact = downloaded === prealloc.byteLength ? prealloc : prealloc.subarray(0, downloaded);
    return verifyOrThrow(artifactId, exact, expectedSha256);
  }

  const merged = new Uint8Array(downloaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  return verifyOrThrow(artifactId, merged, expectedSha256);
}

/**
 * Downloads an artifact directly into `storage`, streaming straight to OPFS when no SHA-256
 * digest needs to be verified in memory.
 */
export async function pullArtifactToStorage(
  storage: WebStorageBackend,
  artifactId: string,
  filename: string,
  url: string,
  expectedSha256: string,
  onProgress?: (progress: PullProgress) => void
): Promise<void> {
  if (storage instanceof OpfsStorage && !hasExpectedSha256(expectedSha256)) {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} while downloading ${artifactId}`);
    }
    const rawLen = Number(resp.headers.get("content-length") ?? "0");
    const totalBytes = Number.isFinite(rawLen) && rawLen > 0 ? rawLen : 0;
    if (resp.body) {
      await storage.putStream(filename, resp.body, (downloadedBytes) => {
        onProgress?.({ artifactId, downloadedBytes, totalBytes });
      });
      return;
    }
    const buf = new Uint8Array(await resp.arrayBuffer());
    onProgress?.({ artifactId, downloadedBytes: buf.byteLength, totalBytes: buf.byteLength });
    await storage.put(filename, buf);
    return;
  }

  const bytes = await fetchWithProgressAndVerify(artifactId, url, expectedSha256, onProgress);
  await storage.put(filename, bytes);
}

async function verifyOrThrow(
  artifactId: string,
  bytes: Uint8Array,
  expectedSha256: string
): Promise<Uint8Array> {
  if (hasExpectedSha256(expectedSha256)) {
    const actual = await sha256Hex(bytes);
    if (actual.toLowerCase() !== expectedSha256.trim().toLowerCase()) {
      throw new Error(
        `SHA-256 mismatch for ${artifactId}: expected ${expectedSha256}, got ${actual}`
      );
    }
  }
  return bytes;
}

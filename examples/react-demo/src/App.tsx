import { useState } from "react";
import { useNioEngine } from "@nio-labs/web-sdk/react";

interface Msg {
  id: number;
  role: "user" | "assistant";
  content: string;
}

export default function App() {
  const {
    capabilities,
    catalog,
    loadedModel,
    pullProgress,
    isBusy,
    statusText,
    errorText,
    pullAndLoad,
    unload,
    clearCache,
    generate,
  } = useNioEngine();

  const [selectedTier, setSelectedTier] = useState("orca-mini");
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<Msg[]>([]);

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    const prompt = input.trim();
    if (!prompt || isBusy || !loadedModel) return;
    setInput("");

    const userMsg: Msg = { id: Date.now(), role: "user", content: prompt };
    const assistantId = Date.now() + 1;
    setMessages((prev) => [...prev, userMsg, { id: assistantId, role: "assistant", content: "" }]);

    let acc = "";
    await generate(prompt, { maxTokens: 512 }, (tok) => {
      acc += tok;
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? { ...m, content: acc } : m))
      );
    });
  };

  return (
    <main style={{ maxWidth: 760, margin: "2rem auto", fontFamily: "system-ui, sans-serif", padding: "0 1rem" }}>
      <h1>Nio Web SDK — React Example</h1>
      <p style={{ color: "#555" }}>
        Status: <strong>{statusText}</strong>
        {capabilities && (
          <> · WebGPU: {capabilities.webGpu ? "On" : "Off"} · {capabilities.opfs ? "OPFS" : "IndexedDB"}</>
        )}
        {loadedModel && <> · Active: {loadedModel.backend.toUpperCase()}</>}
      </p>

      {errorText && (
        <div style={{ padding: "0.75rem", background: "#fee", color: "#900", borderRadius: 6, marginBottom: "1rem" }}>
          {errorText}
        </div>
      )}

      <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "1rem" }}>
        <select
          value={selectedTier}
          disabled={isBusy}
          onChange={(e) => setSelectedTier(e.target.value)}
        >
          {catalog.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name} ({m.approxSizeMb} MB){m.installed ? " ✓" : ""}
            </option>
          ))}
        </select>
        <button disabled={isBusy} onClick={() => void pullAndLoad(selectedTier)}>
          Load
        </button>
        {loadedModel && (
          <button disabled={isBusy} onClick={() => void unload()}>
            Unload
          </button>
        )}
        <button disabled={isBusy} onClick={() => void clearCache()}>
          Clear Cache
        </button>
      </div>

      {pullProgress && (
        <div style={{ marginBottom: "1rem" }}>
          Downloading {pullProgress.artifactId}:{" "}
          {pullProgress.totalBytes > 0
            ? `${Math.round((pullProgress.downloadedBytes / pullProgress.totalBytes) * 100)}%`
            : `${Math.round(pullProgress.downloadedBytes / 1e6)} MB`}
        </div>
      )}

      <div style={{ border: "1px solid #ddd", borderRadius: 8, padding: "1rem", minHeight: 260, marginBottom: "1rem" }}>
        {messages.length === 0 ? (
          <p style={{ color: "#888" }}>Load a model above, then send a message.</p>
        ) : (
          messages.map((m) => (
            <div key={m.id} style={{ marginBottom: "0.75rem" }}>
              <strong>{m.role === "user" ? "You" : "Nio"}:</strong>{" "}
              <span style={{ whiteSpace: "pre-wrap" }}>{m.content || "..."}</span>
            </div>
          ))
        )}
      </div>

      <form onSubmit={handleSend} style={{ display: "flex", gap: "0.5rem" }}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder={loadedModel ? "Ask anything..." : "Load a model first"}
          disabled={!loadedModel || isBusy}
          style={{ flex: 1, padding: "0.5rem" }}
        />
        <button type="submit" disabled={!loadedModel || isBusy || !input.trim()}>
          Send
        </button>
      </form>
    </main>
  );
}

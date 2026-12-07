/**
 * Zero-dependency GGUF v2/v3 parser & GPT-2 byte-level BPE tokenizer for WebGPU.
 * Supports F32 (0), F16 (1), Q5_0 (6), Q8_0 (8), Q4_K (12), Q6_K (14).
 */

export const GGML_TYPE_F32 = 0;
export const GGML_TYPE_F16 = 1;
export const GGML_TYPE_Q5_0 = 6;
export const GGML_TYPE_Q8_0 = 8;
export const GGML_TYPE_Q4_K = 12;
export const GGML_TYPE_Q6_K = 14;
export const GGML_TYPE_IQ3_XXS = 18;
export const GGML_TYPE_IQ4_NL = 20;

export interface GgufTensorMeta {
  name: string;
  dims: number[];
  ggmlType: number;
  offset: number;
  byteLength: number;
}

export interface GgufModelConfig {
  arch: string;
  nLayers: number;
  dim: number;
  hiddenDim: number;
  nHeads: number;
  nKvHeads: number;
  headDim: number;
  rmsEps: number;
  ropeFreqBase: number;
  vocabSize: number;
  bosId: number;
  eosId: number;
}

export interface GgufTokenizerMeta {
  model: string;
  pre?: string;
  scores?: number[];
  addBosToken?: boolean;
  addSpacePrefix?: boolean;
  bosId?: number;
  eosId?: number;
  arch?: string;
}

export interface ParsedGguf {
  version: number;
  config: GgufModelConfig;
  tensors: Map<string, GgufTensorMeta>;
  tensorDataOffset: number;
  tokens: string[];
  merges: string[];
  tokenTypes: number[];
  tokenizerMeta?: GgufTokenizerMeta;
}

export function tensorByteLength(dims: number[], ggmlType: number): number {
  const numel = dims.reduce((a, b) => a * b, 1);
  switch (ggmlType) {
    case GGML_TYPE_F32:
      return numel * 4;
    case GGML_TYPE_F16:
      return numel * 2;
    case GGML_TYPE_Q5_0:
      return (numel / 32) * 22;
    case GGML_TYPE_Q8_0:
      return (numel / 32) * 34;
    case GGML_TYPE_Q4_K:
      return (numel / 256) * 144;
    case GGML_TYPE_Q6_K:
      return (numel / 256) * 210;
    case GGML_TYPE_IQ3_XXS:
      return (numel / 256) * 98;
    case GGML_TYPE_IQ4_NL:
      return (numel / 32) * 18;
    default:
      throw new Error(`Unsupported GGML tensor type ${ggmlType}`);
  }
}

class ByteCursor {
  pos = 0;
  private readonly view: DataView;
  private readonly decoder = new TextDecoder();

  constructor(private readonly bytes: Uint8Array) {
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  u8(): number {
    return this.bytes[this.pos++] ?? 0;
  }
  i8(): number {
    const v = this.view.getInt8(this.pos);
    this.pos += 1;
    return v;
  }
  u16(): number {
    const v = this.view.getUint16(this.pos, true);
    this.pos += 2;
    return v;
  }
  i16(): number {
    const v = this.view.getInt16(this.pos, true);
    this.pos += 2;
    return v;
  }
  u32(): number {
    const v = this.view.getUint32(this.pos, true);
    this.pos += 4;
    return v;
  }
  i32(): number {
    const v = this.view.getInt32(this.pos, true);
    this.pos += 4;
    return v;
  }
  f32(): number {
    const v = this.view.getFloat32(this.pos, true);
    this.pos += 4;
    return v;
  }
  u64(): number {
    const v = Number(this.view.getBigUint64(this.pos, true));
    this.pos += 8;
    return v;
  }
  i64(): number {
    const v = Number(this.view.getBigInt64(this.pos, true));
    this.pos += 8;
    return v;
  }
  f64(): number {
    const v = this.view.getFloat64(this.pos, true);
    this.pos += 8;
    return v;
  }
  str(): string {
    const len = this.u64();
    const slice = this.bytes.subarray(this.pos, this.pos + len);
    this.pos += len;
    return this.decoder.decode(slice);
  }

  val(vtype: number, keepArray = false): unknown {
    switch (vtype) {
      case 0:
        return this.u8();
      case 1:
        return this.i8();
      case 2:
        return this.u16();
      case 3:
        return this.i16();
      case 4:
        return this.u32();
      case 5:
        return this.i32();
      case 6:
        return this.f32();
      case 7:
        return this.u8() !== 0;
      case 8:
        return this.str();
      case 9: {
        const sub = this.u32();
        const count = this.u64();
        if (keepArray) {
          const out = new Array<unknown>(count);
          for (let i = 0; i < count; i++) out[i] = this.val(sub, true);
          return out;
        }
        for (let i = 0; i < count; i++) this.val(sub, false);
        return undefined;
      }
      case 10:
        return this.u64();
      case 11:
        return this.i64();
      case 12:
        return this.f64();
      default:
        throw new Error(`Unsupported GGUF value type ${vtype}`);
    }
  }
}

export function parseGguf(bytes: Uint8Array): ParsedGguf {
  const cur = new ByteCursor(bytes);
  const magic = String.fromCharCode(cur.u8(), cur.u8(), cur.u8(), cur.u8());
  if (magic !== "GGUF") {
    throw new Error(`Invalid GGUF magic '${magic}'`);
  }
  const version = cur.u32();
  if (version !== 2 && version !== 3) {
    throw new Error(`Unsupported GGUF version ${version}`);
  }
  const tensorCount = cur.u64();
  const kvCount = cur.u64();

  const meta = new Map<string, unknown>();
  const keepArrays = new Set([
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.scores",
  ]);

  for (let i = 0; i < kvCount; i++) {
    const key = cur.str();
    const vtype = cur.u32();
    const v = cur.val(vtype, keepArrays.has(key));
    if (v !== undefined) meta.set(key, v);
  }

  const tensors = new Map<string, GgufTensorMeta>();
  for (let i = 0; i < tensorCount; i++) {
    const name = cur.str();
    const nDims = cur.u32();
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) dims.push(cur.u64());
    const ggmlType = cur.u32();
    const offset = cur.u64();
    tensors.set(name, {
      name,
      dims,
      ggmlType,
      offset,
      byteLength: tensorByteLength(dims, ggmlType),
    });
  }

  const alignment = Number(meta.get("general.alignment") ?? 32) || 32;
  const tensorDataOffset = (cur.pos + alignment - 1) & ~(alignment - 1);

  const arch = String(meta.get("general.architecture") ?? "llama");
  const getNum = (k: string, def: number): number => {
    const v = meta.get(k);
    return typeof v === "number" ? v : def;
  };

  const tokens = (meta.get("tokenizer.ggml.tokens") as string[] | undefined) ?? [];
  const merges = (meta.get("tokenizer.ggml.merges") as string[] | undefined) ?? [];
  const tokenTypes = (meta.get("tokenizer.ggml.token_type") as number[] | undefined) ?? [];
  const scores = (meta.get("tokenizer.ggml.scores") as number[] | undefined) ?? undefined;
  const tokenizerModel = String(meta.get("tokenizer.ggml.model") ?? "gpt2");
  const tokenizerPre =
    typeof meta.get("tokenizer.ggml.pre") === "string"
      ? String(meta.get("tokenizer.ggml.pre"))
      : undefined;
  const addBosRaw = meta.get("tokenizer.ggml.add_bos_token");
  const addBosToken = addBosRaw === true || addBosRaw === 1;
  const addSpaceRaw = meta.get("tokenizer.ggml.add_space_prefix");
  const addSpacePrefix =
    addSpaceRaw === undefined
      ? tokenizerModel === "llama"
      : addSpaceRaw === true || addSpaceRaw === 1;

  const dim = getNum(`${arch}.embedding_length`, 576);
  const nHeads = getNum(`${arch}.attention.head_count`, 9);
  const nKvHeads = getNum(`${arch}.attention.head_count_kv`, nHeads);
  const headDim = getNum(`${arch}.attention.key_length`, Math.floor(dim / nHeads));

  const config: GgufModelConfig = {
    arch,
    nLayers: getNum(`${arch}.block_count`, 24),
    dim,
    hiddenDim: getNum(`${arch}.feed_forward_length`, 1536),
    nHeads,
    nKvHeads,
    headDim,
    rmsEps: getNum(`${arch}.attention.layer_norm_rms_epsilon`, 1e-5),
    ropeFreqBase: getNum(`${arch}.rope.freq_base`, 100000),
    vocabSize: getNum(`${arch}.vocab_size`, tokens.length),
    bosId: getNum("tokenizer.ggml.bos_token_id", 1),
    eosId: getNum("tokenizer.ggml.eos_token_id", 2),
  };

  return {
    version,
    config,
    tensors,
    tensorDataOffset,
    tokens,
    merges,
    tokenTypes,
    tokenizerMeta: {
      model: tokenizerModel,
      pre: tokenizerPre,
      scores,
      addBosToken,
      addSpacePrefix,
      bosId: config.bosId,
      eosId: config.eosId,
      arch,
    },
  };
}

function selectBpePreRegex(meta?: GgufTokenizerMeta): RegExp {
  const pre = meta?.pre?.toLowerCase() ?? "";
  const arch = meta?.arch?.toLowerCase() ?? "";
  if (
    pre === "qwen2" ||
    pre === "smollm" ||
    pre === "smollm2" ||
    (!pre && (arch === "qwen2" || arch === "qwen2moe"))
  ) {
    // Qwen2 / SmolLM2: contractions, optional leading non-alnum + letters, single digits, punctuation+newlines
    return /(?:'[sStTmMdD]|'[rR][eE]|'[vV][eE]|'[lL][lL])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
  }
  if (pre === "llama3" || pre === "llama-bpe" || pre === "llama-v3") {
    return /(?:'[sStTmMdD]|'[rR][eE]|'[vV][eE]|'[lL][lL])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
  }
  if (pre) {
    return /(?:'[sStTmMdD]|'[rR][eE]|'[vV][eE]|'[lL][lL])| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
  }
  return / ?[^\s]+|\s+/g;
}

/**
 * Byte-level BPE (`Qwen2`, `SmolLM2`, `GPT-2`) and SentencePiece (`Llama`/`Phi-3.5`) tokenizer
 * driven directly by GGUF metadata (`tokenizer.ggml.model`, `tokenizer.ggml.pre`, `scores`, `merges`).
 */
export class GgufBpeTokenizer {
  private readonly vocabToId = new Map<string, number>();
  private readonly mergeRank = new Map<string, number>();
  private readonly specialTokens: Array<{ text: string; id: number }> = [];
  private readonly stopTokenIds = new Set<number>();
  private readonly byteToUnicode = new Map<number, string>();
  private readonly unicodeToByte = new Map<string, number>();
  private readonly byteTokenIds = new Map<number, string>();
  private readonly byteTokenToByte = new Map<number, number>();
  private readonly utf8Enc = new TextEncoder();
  private readonly utf8Dec = new TextDecoder();
  private pendingUtf8Bytes: number[] = [];
  private readonly isSentencePiece: boolean;
  private readonly hasDistinctScores: boolean;
  private readonly addBosToken: boolean;
  private readonly addSpacePrefix: boolean;
  private readonly bosId: number;
  private readonly preRegex: RegExp;

  constructor(
    private readonly tokens: string[],
    merges: string[],
    private readonly tokenTypes: number[],
    private readonly meta?: GgufTokenizerMeta
  ) {
    this.isSentencePiece = meta?.model === "llama" && merges.length === 0;
    this.addBosToken = Boolean(meta?.addBosToken);
    this.addSpacePrefix = meta?.addSpacePrefix ?? this.isSentencePiece;
    this.bosId = meta?.bosId ?? 1;
    this.preRegex = selectBpePreRegex(meta);

    let firstNormalScore: number | undefined;
    let distinct = false;
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i]!;
      this.vocabToId.set(tok, i);
      const ttype = tokenTypes[i] ?? 1;
      if (
        ttype === 3 ||
        ttype === 4 ||
        (tok.startsWith("<|") && tok.endsWith("|>"))
      ) {
        this.specialTokens.push({ text: tok, id: i });
        if (tok === "<|im_end|>" || tok === "<|eot_id|>" || tok === "<|end|>" || tok === "<|endoftext|>") {
          this.stopTokenIds.add(i);
        }
      }
      const byteMatch = tok.match(/^<0x([0-9A-Fa-f]{2})>$/);
      if (byteMatch && (ttype === 6 || this.isSentencePiece)) {
        const bVal = parseInt(byteMatch[1]!, 16);
        this.byteTokenIds.set(bVal, tok);
        this.byteTokenToByte.set(i, bVal);
      }
      if (meta?.scores && ttype === 1) {
        const sc = meta.scores[i];
        if (typeof sc === "number") {
          if (firstNormalScore === undefined) firstNormalScore = sc;
          else if (sc !== firstNormalScore) distinct = true;
        }
      }
    }
    this.hasDistinctScores = distinct;
    this.specialTokens.sort((a, b) => b.text.length - a.text.length);

    for (let i = 0; i < merges.length; i++) {
      this.mergeRank.set(merges[i]!, i);
    }

    // Build standard GPT-2 byte <-> unicode bijection
    const bs: number[] = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = [...bs];
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n);
        n++;
      }
    }
    for (let i = 0; i < bs.length; i++) {
      const ch = String.fromCharCode(cs[i]!);
      this.byteToUnicode.set(bs[i]!, ch);
      this.unicodeToByte.set(ch, bs[i]!);
    }
  }

  isStopToken(id: number): boolean {
    return this.stopTokenIds.has(id);
  }

  resetDecodeState(): void {
    this.pendingUtf8Bytes = [];
  }

  private encodeSentencePieceChunk(chunk: string, isFirstChunk: boolean): number[] {
    if (!chunk) return [];
    let normalized = chunk.replace(/ /g, "\u2581");
    if (
      this.addSpacePrefix &&
      isFirstChunk &&
      !normalized.startsWith("\n") &&
      !normalized.startsWith("\u2581")
    ) {
      normalized = `\u2581${normalized}`;
    }

    const syms: string[] = [];
    for (const ch of Array.from(normalized)) {
      const mapped = ch === "\n" && !this.vocabToId.has("\n") ? "<0x0A>" : ch;
      if (this.vocabToId.has(mapped)) {
        syms.push(mapped);
      } else {
        for (const b of this.utf8Enc.encode(ch)) {
          const bt = this.byteTokenIds.get(b);
          if (bt) syms.push(bt);
        }
      }
    }

    const scores = this.meta?.scores;
    while (syms.length > 1) {
      let bestScore = -Infinity;
      let bestIdx = -1;
      for (let i = 0; i < syms.length - 1; i++) {
        const merged = `${syms[i]}${syms[i + 1]}`;
        const id = this.vocabToId.get(merged);
        if (id === undefined) continue;
        const score =
          this.hasDistinctScores && scores && scores[id] !== undefined
            ? scores[id]!
            : -id;
        if (score > bestScore) {
          bestScore = score;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      syms.splice(bestIdx, 2, `${syms[bestIdx]}${syms[bestIdx + 1]}`);
    }

    const ids: number[] = [];
    for (const s of syms) {
      const id = this.vocabToId.get(s);
      if (id !== undefined) ids.push(id);
    }
    return ids;
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    if (this.addBosToken) {
      ids.push(this.bosId);
    }
    let pos = 0;
    let firstChunk = true;
    while (pos < text.length) {
      let matchedSpecial = false;
      for (const sp of this.specialTokens) {
        if (text.startsWith(sp.text, pos)) {
          ids.push(sp.id);
          pos += sp.text.length;
          matchedSpecial = true;
          firstChunk = false;
          break;
        }
      }
      if (matchedSpecial) continue;

      let nextSpecial = text.length;
      for (const sp of this.specialTokens) {
        const idx = text.indexOf(sp.text, pos);
        if (idx !== -1 && idx < nextSpecial) nextSpecial = idx;
      }
      const chunk = text.slice(pos, nextSpecial);
      pos = nextSpecial;

      if (this.isSentencePiece) {
        ids.push(...this.encodeSentencePieceChunk(chunk, firstChunk));
        firstChunk = false;
        continue;
      }
      firstChunk = false;

      const pieces = chunk.match(this.preRegex) ?? [chunk];
      for (const piece of pieces) {
        const bytes = this.utf8Enc.encode(piece);
        const syms = Array.from(bytes, (b) => this.byteToUnicode.get(b) ?? "");
        while (syms.length > 1) {
          let bestRank = Infinity;
          let bestIdx = -1;
          for (let i = 0; i < syms.length - 1; i++) {
            const rank = this.mergeRank.get(`${syms[i]} ${syms[i + 1]}`);
            if (rank !== undefined && rank < bestRank) {
              bestRank = rank;
              bestIdx = i;
            }
          }
          if (bestIdx === -1) break;
          const merged = `${syms[bestIdx]}${syms[bestIdx + 1]}`;
          syms.splice(bestIdx, 2, merged);
        }
        for (const s of syms) {
          const id = this.vocabToId.get(s);
          if (id !== undefined) ids.push(id);
        }
      }
    }
    return ids;
  }

  decodeToken(id: number): string {
    const raw = this.tokens[id];
    if (!raw) return "";
    const ttype = this.tokenTypes[id] ?? 1;
    if (ttype === 3 || ttype === 4 || (raw.startsWith("<|") && raw.endsWith("|>"))) {
      return "";
    }
    if (this.isSentencePiece) {
      const b = this.byteTokenToByte.get(id);
      if (b !== undefined) {
        this.pendingUtf8Bytes.push(b);
        const lead = this.pendingUtf8Bytes[0]!;
        const expectedLen =
          lead < 0x80 ? 1 : (lead & 0xe0) === 0xc0 ? 2 : (lead & 0xf0) === 0xe0 ? 3 : (lead & 0xf8) === 0xf0 ? 4 : 1;
        if (this.pendingUtf8Bytes.length >= expectedLen) {
          const out = this.utf8Dec.decode(new Uint8Array(this.pendingUtf8Bytes));
          this.pendingUtf8Bytes = [];
          return out;
        }
        return "";
      }
      const prefix =
        this.pendingUtf8Bytes.length > 0
          ? this.utf8Dec.decode(new Uint8Array(this.pendingUtf8Bytes))
          : "";
      this.pendingUtf8Bytes = [];
      return `${prefix}${raw.replace(/\u2581/g, " ")}`;
    }
    const bytes: number[] = [];
    for (const ch of raw) {
      const b = this.unicodeToByte.get(ch);
      if (b !== undefined) {
        bytes.push(b);
      } else {
        const encoded = this.utf8Enc.encode(ch);
        for (const eb of encoded) bytes.push(eb);
      }
    }
    return this.utf8Dec.decode(new Uint8Array(bytes));
  }
}

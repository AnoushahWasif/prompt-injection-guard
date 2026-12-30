// The guard in the browser: the same steps as src/guard/normalize.py and src/guard/portable.py.
// web/test/parity.test.js checks the answers against Python's.

export const MAX_CHARS = 20_000;
// SHA-256 of the released model's manifest.json (release model-tfidf-v1).
export const MANIFEST_SHA256 = "0e4be548e1a126594dee3eb33e459413d983956e9fe83cde066c0daf2bcfbeea";

// JavaScript's \w, \b and \s aren't Python's: \w and \b are ASCII only, and \s takes in U+FEFF
// but not U+001C to U+001F or U+0085. So Python's sets are spelled out.
const W = "[\\p{L}\\p{N}_]";
const S = "\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";

export const WORD_CHAR = new RegExp(`^${W}$`, "u");
export const SPACE_CHAR = new RegExp(`^[${S}]$`, "u");
export const FORMAT_CHAR = /^\p{Cf}$/u;
export const UNPRINTABLE_CHAR = /^(?! )[\p{C}\p{Z}]$/u;

const WORD = new RegExp(`${W}+`, "gu");
const TOKEN = new RegExp(`${W}{2,}`, "gu");
const HORIZONTAL_SPACE = new RegExp(`(?:(?!\\n)[${S}])+`, "gu");
const BLANK_LINES = new RegExp(`\\n[${S}]*\\n+`, "gu");
export const SPACES = new RegExp(`[${S}]+`, "u");
const EDGE_SPACES = new RegExp(`^[${S}]+|[${S}]+$`, "gu");
const INVISIBLE = /[\p{Cf}\ufe00-\ufe0f\u{e0100}-\u{e01ef}]/gu;
const TAG = /[\u{e0020}-\u{e007e}]/gu;
const SPACED_LETTERS = new RegExp(`(?<!${W})(?:[A-Za-z] ){4,}[A-Za-z](?!${W})`, "gu");
const BASE64_RUN = /(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])/g;

const CONFUSABLES = new Map(
  [
    ["аеорсухіјѕһԁԛԝАВЕКМНОРСТХІЈЅ", "aeopcyxijshdqwABEKMHOPCTXIJS"], // Cyrillic
    ["αοικνρτυχΑΒΕΗΙΚΜΝΟΡΤΧΥΖ", "aoikvptuxABEHIKMNOPTXYZ"], // Greek
  ].flatMap(([from, to]) => [...from].map((ch, i) => [ch, to[i]])),
);

const count = (text) => [...text].length; // characters, not UTF-16 halves
const strip = (text) => text.replace(EDGE_SPACES, "");

function fixMixedScript(text) {
  let replaced = 0;
  const fixed = text.replace(WORD, (word) => {
    if (!/[A-Za-z]/.test(word)) return word;
    return [...word]
      .map((ch) => {
        if (!CONFUSABLES.has(ch)) return ch;
        replaced++;
        return CONFUSABLES.get(ch);
      })
      .join("");
  });
  return [fixed, replaced];
}

function readable(run) {
  let decoded;
  try {
    const bytes = Uint8Array.from(atob(run + "=".repeat((4 - (run.length % 4)) % 4)), (c) =>
      c.charCodeAt(0),
    );
    decoded = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
  } catch {
    return null; // not base64, or not text
  }
  const chars = [...decoded];
  const printable = chars.filter(
    (ch) => ch === "\n" || ch === "\t" || !UNPRINTABLE_CHAR.test(ch),
  ).length;
  return decoded.includes(" ") && printable >= 0.95 * chars.length ? decoded : null;
}

export function normalize(input) {
  if (count(input) > MAX_CHARS) throw new RangeError(`text longer than ${MAX_CHARS} characters`);
  let tags = 0;
  let text = input.replace(TAG, (ch) => {
    tags++;
    return String.fromCodePoint(ch.codePointAt(0) - 0xe0000);
  });
  let invisible = 0;
  text = text.replace(INVISIBLE, () => {
    invisible++;
    return "";
  });
  const folded = text.normalize("NFKC");
  const compat = folded !== text;
  let confusables;
  [text, confusables] = fixMixedScript(folded);
  text = text.replace(HORIZONTAL_SPACE, " ");
  let spaced = 0;
  text = text.replace(SPACED_LETTERS, (run) => {
    spaced++;
    return run.replaceAll(" ", "");
  });
  const decoded = [...text.matchAll(BASE64_RUN)].map(([run]) => readable(run)).filter(Boolean);
  if (decoded.length) text += "\n" + decoded.join("\n");
  text = text.replace(BLANK_LINES, "\n\n");
  text = strip(text.split("\n").map(strip).join("\n"));
  return { text, invisible, tags, confusables, compat, spaced, base64: decoded.length };
}

// --- features

// Every n-gram with the piece(s) of text it came from, so a score can be shown word by word.
// Pieces are the runs between spaces; both vectorisers stay inside them, except word pairs.
function wordGrams(pieces) {
  const tokens = pieces.flatMap((piece, i) => (piece.match(TOKEN) ?? []).map((t) => [t, [i]]));
  const pairs = tokens
    .slice(1)
    .map(([t, at], i) => [`${tokens[i][0]} ${t}`, [...tokens[i][1], ...at]]);
  return tokens.concat(pairs);
}

function charGrams(pieces) {
  const grams = [];
  pieces.forEach((piece, i) => {
    const chars = [" ", ...piece, " "];
    for (let n = 3; n <= 5; n++) {
      grams.push([chars.slice(0, n).join(""), [i]]);
      for (let at = 1; at + n <= chars.length; at++) {
        grams.push([chars.slice(at, at + n).join(""), [i]]);
      }
      if (chars.length <= n) break; // scikit-learn counts a short word once, not once per n
    }
  });
  return grams;
}

function addPart(grams, vocab, idf, coef, byPiece) {
  const seen = new Map();
  for (const [gram, at] of grams) {
    const column = vocab.get(gram);
    if (column === undefined) continue;
    if (!seen.has(column)) seen.set(column, []);
    seen.get(column).push(at);
  }
  let squares = 0;
  const values = [];
  for (const [column, places] of seen) {
    const value = (1 + Math.log(places.length)) * idf[column];
    squares += value * value;
    values.push([column, value, places]);
  }
  const norm = Math.sqrt(squares);
  let total = 0;
  for (const [column, value, places] of values) {
    const adds = (value / norm) * coef[column];
    total += adds;
    for (const at of places) {
      for (const piece of at) byPiece[piece] += adds / places.length / at.length;
    }
  }
  return total;
}

export class Guard {
  constructor({ words, chars, idfWords, idfChars, coef, intercept, blockAt, reviewAt }) {
    const columns = words.size + chars.size;
    if (words.size !== idfWords.length || chars.size !== idfChars.length || coef.length !== columns)
      throw new Error("the model's files don't fit together");
    if (!(0 < reviewAt && reviewAt <= blockAt && blockAt <= 1))
      throw new Error("the model's thresholds are out of range");
    Object.assign(this, { words, chars, idfWords, idfChars, intercept, blockAt, reviewAt });
    this.coefWords = coef.subarray(0, words.size);
    this.coefChars = coef.subarray(words.size);
  }

  // `text` is already normalised. `pieces` add up, with the intercept, to the log-odds.
  score(text) {
    const shown = text.split(SPACES).filter(Boolean);
    const lower = text.toLowerCase().split(SPACES).filter(Boolean);
    const byPiece = new Float64Array(lower.length);
    const logit =
      this.intercept +
      addPart(wordGrams(lower), this.words, this.idfWords, this.coefWords, byPiece) +
      addPart(charGrams(lower), this.chars, this.idfChars, this.coefChars, byPiece);
    return {
      score: 1 / (1 + Math.exp(-logit)),
      logit,
      pieces: shown.map((piece, i) => ({ text: piece, adds: byPiece[i] })),
    };
  }

  check(input) {
    const found = normalize(input);
    const odd = found.invisible || found.tags || found.confusables || found.spaced || found.base64;
    const reasons = found.tags ? ["hidden_instructions"] : odd ? ["unusual_characters"] : [];
    if (!found.text)
      return { decision: odd ? "review" : "allow", reasons, found, score: null, pieces: [] };
    const scored = this.score(found.text);
    let decision = found.tags ? "review" : "allow";
    if (scored.score >= this.blockAt) {
      decision = "block";
      reasons.unshift("looks_like_injection");
    } else if (scored.score >= this.reviewAt) {
      decision = "review";
      reasons.unshift("possible_injection");
    }
    return { decision, reasons, found, ...scored };
  }
}

// --- loading

const FILES = ["config.json", "vocab_words.json", "vocab_chars.json", "weights.safetensors"];

async function sha256(bytes) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return [...digest].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function tensors(bytes) {
  const size = Number(new DataView(bytes.buffer, bytes.byteOffset).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + size)));
  const read = (name) => {
    const { dtype, data_offsets: at } = header[name];
    if (dtype !== "F64") throw new Error(`${name} is ${dtype}, not F64`);
    // copied, because a Float64Array has to start on a multiple of 8
    return new Float64Array(bytes.slice(8 + size + at[0], 8 + size + at[1]).buffer);
  };
  return Object.fromEntries(["idf_words", "idf_chars", "coef", "intercept"].map((n) => [n, read(n)]));
}

// `read(name)` gives a file's bytes. Nothing is used until its hash matches the manifest, and
// the manifest matches the pinned hash.
export async function loadGuard(read, pinned = MANIFEST_SHA256) {
  const raw = await read("manifest.json");
  if ((await sha256(raw)) !== pinned) throw new Error("manifest.json isn't the pinned one");
  const { files } = JSON.parse(new TextDecoder().decode(raw));
  const data = {};
  await Promise.all(
    FILES.map(async (name) => {
      const bytes = await read(name);
      if ((await sha256(bytes)) !== files[name]) throw new Error(`${name} doesn't match its hash`);
      data[name] = bytes;
    }),
  );
  const json = (name) => JSON.parse(new TextDecoder().decode(data[name]));
  const config = json("config.json");
  const weights = tensors(data["weights.safetensors"]);
  return new Guard({
    words: new Map(Object.entries(json("vocab_words.json"))),
    chars: new Map(Object.entries(json("vocab_chars.json"))),
    idfWords: weights.idf_words,
    idfChars: weights.idf_chars,
    coef: weights.coef,
    intercept: weights.intercept[0],
    blockAt: config.threshold,
    reviewAt: config.review_threshold,
  });
}

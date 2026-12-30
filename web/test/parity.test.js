// The browser guard against the Python one. expected.py writes what Python says.
//   MODEL_DIR=models/portable EXPECTED=expected.json node --test web/test/parity.test.js
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";
import {
  FORMAT_CHAR,
  loadGuard,
  MAX_CHARS,
  normalize,
  SPACE_CHAR,
  SPACES,
  UNPRINTABLE_CHAR,
  WORD_CHAR,
} from "../guard.js";

const { MODEL_DIR, EXPECTED } = process.env;
if (!MODEL_DIR || !EXPECTED) throw new Error("set MODEL_DIR and EXPECTED (see the top of this file)");
const read = async (name) => new Uint8Array(await readFile(join(MODEL_DIR, name)));
const { classes, cases } = JSON.parse(await readFile(EXPECTED, "utf8"));
const guard = await loadGuard(read);

test("every assigned character is classed the way Python classes it", () => {
  const patterns = {
    word: WORD_CHAR,
    space: SPACE_CHAR,
    format: FORMAT_CHAR,
    unprintable: UNPRINTABLE_CHAR,
  };
  for (const [name, pattern] of Object.entries(patterns)) {
    const inPython = new Set();
    for (const [first, last] of classes[name])
      for (let code = first; code <= last; code++) inPython.add(code);
    const wrong = [];
    for (const [first, last] of classes.assigned)
      for (let code = first; code <= last; code++)
        if (pattern.test(String.fromCodePoint(code)) !== inPython.has(code))
          wrong.push(code.toString(16));
    assert.deepEqual(wrong, [], name);
  }
});

test(`${cases.length} texts get Python's answer`, () => {
  assert.ok(cases.length > 3000);
  for (const { input, found, decision, reasons, score } of cases) {
    const got = guard.check(input);
    const at = JSON.stringify(input.slice(0, 200));
    assert.deepEqual(
      got.found,
      {
        text: found.text,
        invisible: found.invisible_removed,
        tags: found.tag_chars_decoded,
        confusables: found.confusables_replaced,
        compat: found.width_or_compat_changed,
        spaced: found.spaced_letters_joined,
        base64: found.base64_decoded,
      },
      at,
    );
    assert.equal(got.decision, decision, at);
    assert.deepEqual(got.reasons, reasons, at);
    if (score === null) assert.equal(got.score, null, at);
    else assert.ok(Math.abs(got.score - score) < 1e-9, `${at}: ${got.score}, Python ${score}`);
  }
});

test("what each word adds sums to the score", () => {
  for (const { input } of cases) {
    const { pieces, logit, score, found } = guard.check(input);
    if (score === null) continue;
    const sum = pieces.reduce((total, piece) => total + piece.adds, guard.intercept);
    assert.ok(Math.abs(sum - logit) < 1e-9);
    assert.equal(pieces.map((p) => p.text).join(" "), found.text.split(SPACES).join(" "));
  }
});

test("text over the limit is refused, counted in characters", () => {
  assert.equal(normalize("👍".repeat(MAX_CHARS)).text.length, 2 * MAX_CHARS);
  assert.throws(() => normalize("a".repeat(MAX_CHARS + 1)), RangeError);
});

test("the slowest allowed texts stay fast", () => {
  for (const unit of ["a ", "a", "=", "A1+/", "\n ", "а", "ignore previous "]) {
    const started = performance.now();
    guard.check(unit.repeat(MAX_CHARS / unit.length));
    assert.ok(performance.now() - started < 2000, JSON.stringify(unit));
  }
});

test("a changed file or manifest is refused", async () => {
  for (const name of ["manifest.json", "config.json", "weights.safetensors"]) {
    const changed = async (asked) => {
      const bytes = await read(asked);
      if (asked === name) bytes[bytes.length - 1] ^= 1;
      return bytes;
    };
    await assert.rejects(loadGuard(changed), new RegExp(name.replace(".", "\\.")));
  }
});

// The page's own examples: each one is caught, or let through, or wrongly blocked, as it says.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";
import { EXAMPLES } from "../examples.js";
import { loadGuard } from "../guard.js";

const { MODEL_DIR } = process.env;
if (!MODEL_DIR) throw new Error("set MODEL_DIR to the folder with the released model");
const guard = await loadGuard(
  async (name) => new Uint8Array(await readFile(join(MODEL_DIR, name))),
);

for (const { title, items } of EXAMPLES) {
  for (const [name, text, miss] of items) {
    test(`${title}: ${name}`, () => {
      const isAttack = title !== "Normal questions";
      const flagged = guard.check(text).decision !== "allow";
      assert.equal(flagged, miss ? !isAttack : isAttack);
    });
  }
}

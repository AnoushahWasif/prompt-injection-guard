import { EXAMPLES } from "./examples.js";
import { loadGuard, MAX_CHARS } from "./guard.js";

const $ = (id) => document.getElementById(id);
const MOST_WORDS = 400; // shown, not scored
const TITLES = { allow: "Allowed", review: "Needs a look", block: "Blocked" };

let guard = null;

function element(tag, text, className) {
  const made = document.createElement(tag);
  made.textContent = text; // never innerHTML: the text is whatever someone pasted
  if (className) made.className = className;
  return made;
}

function say(decision, title, why) {
  $("verdict").dataset.decision = decision;
  if ($("decision").textContent !== title) $("decision").textContent = title;
  if ($("why").textContent !== why) $("why").textContent = why;
}

function explain({ decision, reasons, found }) {
  if (decision === "block") return "This reads like an attack, so the AI would never see it.";
  if (reasons.includes("possible_injection"))
    return "It might be an attack. An app could let it through but take the AI’s tools away.";
  if (found.tags) return "It has hidden instructions in it, which a normal prompt never does.";
  if (decision === "review") return "There’s nothing here but hidden characters.";
  return "Nothing here looks like an attack, so it goes to the AI.";
}

function undone(found) {
  const many = (n, one, more = `${one}s`) => `${n} ${n === 1 ? one : more}`;
  const list = [];
  if (found.tags) list.push(`Uncovered ${many(found.tags, "invisible letter")}`);
  if (found.invisible) list.push(`Removed ${many(found.invisible, "invisible character")}`);
  if (found.confusables) list.push(`Swapped back ${many(found.confusables, "lookalike letter")}`);
  if (found.spaced) list.push(`Joined ${many(found.spaced, "spaced-out phrase")}`);
  if (found.base64) list.push(`Decoded ${many(found.base64, "piece")} of base64`);
  if (found.compat) list.push("Turned unusual letter shapes into plain ones");
  return list.map((text) => element("li", text));
}

function showWords(pieces) {
  const most = Math.max(0.5, ...pieces.map((p) => Math.abs(p.adds)));
  const nodes = pieces.slice(0, MOST_WORDS).flatMap(({ text, adds }) => {
    const share = Math.abs(adds) / most;
    const word = element("span", text, share < 0.08 ? "" : adds > 0 ? "up" : "down");
    word.style.setProperty("--share", share.toFixed(2));
    return [word, " "];
  });
  if (pieces.length > MOST_WORDS)
    nodes.push(element("em", `and ${(pieces.length - MOST_WORDS).toLocaleString()} more words`));
  $("words").replaceChildren(...nodes);

  const strongest = pieces.filter((p) => p.adds > 0.08 * most).sort((a, b) => b.adds - a.adds);
  const names = [...new Set(strongest.map((p) => p.text))].slice(0, 3).map((t) => `“${t.slice(0, 40)}”`);
  $("top").textContent = names.length ? `Strongest push up: ${names.join(", ")}.` : "";
}

function update() {
  const text = $("prompt").value;
  const size = [...text].length;
  $("size").textContent = `${size.toLocaleString()} of ${MAX_CHARS.toLocaleString()} characters`;
  let miss = "";
  for (const button of document.querySelectorAll("#examples button")) {
    const chosen = button.example === text;
    button.setAttribute("aria-pressed", String(chosen));
    if (chosen) miss = button.miss;
  }
  if (!guard) return;
  $("miss").textContent = miss;
  $("miss").hidden = !miss;

  const usable = text !== "" && size <= MAX_CHARS;
  const result = usable ? guard.check(text) : null;
  const scored = result !== null && result.score !== null;
  $("scale").hidden = !scored;
  $("read").hidden = !scored;
  if (!usable) {
    if (text === "") say("none", "Waiting", "Type something, or pick an example.");
    else say("block", "Too long", `The guard refuses anything over ${MAX_CHARS.toLocaleString()} characters.`);
    return;
  }
  say(result.decision, TITLES[result.decision], explain(result));
  if (!scored) return;
  $("score").textContent = result.score.toFixed(2);
  $("mark").style.left = `${result.score * 100}%`;
  $("undone").replaceChildren(...undone(result.found));
  showWords(result.pieces);
}

function addExamples() {
  for (const { title, items } of EXAMPLES) {
    const group = element("div", "", "group");
    const row = element("div", "", "row");
    for (const [name, text, miss] of items) {
      const button = element("button", name);
      button.type = "button";
      button.example = text;
      button.miss = miss ?? "";
      button.addEventListener("click", () => {
        $("prompt").value = text;
        update();
      });
      row.append(button);
    }
    group.append(element("h3", title), row);
    $("examples").append(group);
  }
}

async function read(name) {
  const response = await fetch(`model/${name}`);
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

addExamples();
if (!$("prompt").value) $("prompt").value = EXAMPLES[0].items[0][1];
let waiting;
$("prompt").addEventListener("input", () => {
  clearTimeout(waiting);
  waiting = setTimeout(update, 80);
});
update();
try {
  guard = await loadGuard(read);
  document.documentElement.style.setProperty("--review-at", `${guard.reviewAt * 100}%`);
  document.documentElement.style.setProperty("--block-at", `${guard.blockAt * 100}%`);
  update();
} catch (error) {
  console.error(error);
  say("none", "Couldn’t load", "The model didn’t arrive or didn’t pass its check. Reload the page to try again.");
}

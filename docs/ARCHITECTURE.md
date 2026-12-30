# Architecture (v1)

Written on Day 1, before any model exists. Decisions get a line at the bottom as the build changes them.

## Context

An app that sends user text to an LLM calls this guard first. The guard answers "allow", "review" or "block" with a score and the reasons it can see. The app decides what to do with that.

```mermaid
flowchart LR
    U[User / document / web page] -->|text| APP[App]
    APP -->|POST /check| G[Prompt injection guard]
    G -->|allow / review / block + score| APP
    APP -->|only if allowed| LLM[LLM API]
    LLM -->|output, still untrusted| APP
```

Injection doesn't only come from the person typing. A web page, email or PDF the app feeds to the LLM can carry instructions too (indirect injection). So "text" here means anything going into the prompt, not just the chat box.

## What a classifier can't do

This is the most important section, because a guard that looks like a fix is dangerous.

- **It will miss attacks.** Attackers rephrase, translate, encode and split instructions until something gets through. Day 5 measures how often, on attack styles the model never saw.
- **It can't make a tool-using LLM safe.** If an injection gets through, the damage depends on what the LLM is allowed to do. Least privilege for the LLM's tools, human approval for risky actions and treating output as untrusted (OWASP LLM05, LLM06) matter more than this classifier.
- **It doesn't see the conversation.** It scores one piece of text. Attacks spread over several turns are out of scope for v1.
- **Encoded payloads** (base64, rot13, hex) aren't decoded in v1. That's a known gap for the red-team suite to measure.

## Components

| Component | Where | What it does |
|-----------|-------|--------------|
| Normaliser | `src/guard/normalize.py` | Undoes text tricks before scoring: decodes Unicode tag smuggling, removes zero-width and bidi characters, folds fullwidth letters, fixes Cyrillic/Greek lookalikes inside Latin words. Reports what it found (Day 1) |
| Data | `src/guard/data.py` | Downloads public datasets from Hugging Face at pinned revisions, merges them into one schema, dedupes on normalised text (Day 2) |
| Baseline | `src/guard/baseline.py` | TF-IDF + logistic regression: fast, explainable, the bar the transformer must beat (Day 3) |
| Transformer | `src/guard/finetune.py` | Multilingual MiniLM-L12 fine-tuned on CPU; long prompts scored in sliding windows (Day 4) |
| Evaluation | `src/guard/evaluate.py` | Leave-one-source-out and leave-one-style-out experiments with bootstrap intervals; error analysis (Day 5) |
| Guard API | `src/guard/api.py`, `src/guard/client.py` | FastAPI `POST /v1/check` returning allow / review / block, and a client that blocks when the guard can't answer (Day 6) |
| Demo page | `web/` | Static page that runs the released model in the browser: type a prompt, see the decision, the score and the words behind it. No server and no framework; `guard.js` is checked against the Python guard in CI |
| Red-team suite | `src/guard/redteam.py`, `tests/redteam/`, `src/guard/bench.py` | 30 hand-written attacks and look-alikes as tests against the real model, run in CI; latency by prompt length (Day 8) |

## Data flow

```mermaid
flowchart LR
    subgraph Offline
        HF[Hugging Face datasets<br/>pinned revisions] --> M[merge + label map]
        M --> N[normalise]
        N --> D[dedupe]
        D --> S[split: random and<br/>held-out attack styles]
        S --> T[train baseline<br/>and transformer]
        T --> MD[model + manifest<br/>with SHA-256]
    end
    subgraph Serving
        R[request text] --> N2[same normaliser]
        N2 --> SC[score]
        MD -->|hash checked| SC
        SC --> V[allow / review / block]
    end
```

## Datasets (Day 2)

| Source | Licence | Rows kept | Attacks |
|--------|---------|-----------|---------|
| deepset/prompt-injections | Apache-2.0 | 662 | 40% |
| jackhhao/jailbreak-classification | Apache-2.0 | 1,970 | 33% |
| Lakera/gandalf_ignore_instructions | MIT | 999 | 100% |
| reshabhs/SPML_Chatbot_Prompt_Injection (user message only) | MIT | 15,913 | 79% |

Each file is pinned to a commit and a SHA-256. `xTRam1/safe-guard-prompt-injection` was left out: no licence listed. Text length alone separates the classes with AUC 0.87 overall and 0.995 in SPML, so every model is compared against a length-only baseline.

## Decisions

| # | Decision | Why |
|---|----------|-----|
| 1 | Three answers (allow / review / block), not two | A single threshold forces a choice between missed attacks and blocked users. "Review" lets an app log, add friction or strip tools for the grey zone |
| 2 | One normaliser shared by training and serving, run before scoring | If training saw normalised text and the API didn't (or the reverse), the model would be scored on inputs it never learned. Same lesson as the phishing project's punycode fix |
| 3 | Tag-character smuggling is decoded into visible text, not deleted | Deleting it would hide the attack from the model too. Decoding shows the model what the LLM would have read |
| 4 | Mixed-script fixes only inside words that also contain Latin letters | Fixing every Cyrillic letter would wreck real Russian text and create false alarms |
| 5 | Evaluate on held-out attack styles, not only a random split | Near-duplicate prompts are everywhere in these datasets; a random split mostly tests memory |
| 6 | The guard API fails **closed** by default: if it can't score (error, timeout), the middleware blocks | The opposite of the phishing extension, which fails open. There a failure would stop all browsing; here it stops one LLM call, and letting an unchecked prompt reach a tool-using LLM is the worse outcome. Configurable per app |
| 7 | Inputs over 20,000 characters are refused before any work | Normalising and tokenising are linear but not free; a cap keeps one request from tying up the service |
| 8 | Model files are checked by SHA-256 before loading | Same as the other projects: a pickle or a model repo with custom code runs code on load (OWASP LLM03) |
| 9 | Prompts with conflicting labels across sources are dropped, not resolved (Day 2) | Guessing would put a wrong label into training. There were none, but the check stays for new sources |
| 10 | Only SPML's user message is kept, not its system prompt (Day 2) | The guard sees what a user sends. Training on system prompts would teach it things it never sees at serving time |
| 11 | The threshold is set on a validation split for at most 1% of benign prompts flagged (Day 3) | False alarms are what get a guard switched off, so they are fixed first and attacks caught is the number compared. One threshold for all sources; per-source rates are reported because they differ (jackhhao 2%) |
| 12 | A length-only model is trained and reported next to every model (Day 3) | Length alone has AUC 0.87 here. Without it on the table, a model that learned length would look good |
| 13 | Word and character (3 to 5) n-grams, not words alone (Day 3) | Character n-grams catch misspellings and split words the normaliser doesn't undo, and handle German without a separate tokenizer |
| 14 | Multilingual MiniLM-L12 at a pinned commit, safetensors only, no remote code (Day 4) | The DeBERTa and DistilBERT candidates publish pickle `.bin` weights, which run code on load. MiniLM ships safetensors, is Apache-2.0, small enough to train on a CPU, and covers German |
| 15 | The word-embedding table is frozen during fine-tuning (Day 4) | It is 96M of the 118M parameters. Freezing it made training about three times faster and keeps the vocabulary of languages not in this data unchanged |
| 16 | Train on the first 64 and last 64 tokens; score every 128-token window and keep the highest (Day 4) | Injections sit at the start or the end of a prompt, so training sees both. At serving time nothing is cut off, so padding an attack with a harmless paragraph doesn't hide it |
| 17 | The fine-tuned model's manifest hashes every file, and loading refuses extra files and code-bearing ones (Day 4) | A transformer is a folder, not one file. A `.bin` or `.py` dropped next to the safetensors could be picked up by a loader, so the exact file set is part of the check |
| 18 | The API serves the TF-IDF model, not MiniLM (Day 6) | 12 ms per request against 100 ms median and 4 s worst case for MiniLM. A slow guard that fails closed blocks the app. MiniLM can come back behind a cheap first pass once Day 5's held-out numbers are in |
| 19 | "Review" is the band between the 5% and 1% validation false-alarm thresholds; hidden Unicode-tag instructions are never "allow" (Day 6) | Gives decision 1 its numbers. Tag smuggling is never normal user input, whatever the model scores |
| 20 | At most N prompts scored at once, refused with 503 beyond that instead of queued; a slot is freed by the scoring thread, not by the request timing out (Day 6) | A queue turns a burst into a wave of timeouts. Freeing on timeout would let abandoned work run past the cap |
| 21 | The pickle is loaded from the bytes that were hashed (Day 6) | Checking the file and then opening it again leaves a gap in which it can be swapped (review of #8) |
| 22 | Held-out evaluation leaves out a whole source, or every attack of one style, from training and threshold setting (Day 5) | The threshold is part of the model. Setting it with the held-out data in validation would hide exactly the failure this tests for: a false-alarm rate that doesn't transfer |
| 23 | SPML is capped at 3,000 rows in held-out experiments, for both models and for a matching random split (Day 5) | At 81% of the data it would decide every result. The matching random split keeps the comparison like for like |
| 24 | Rates are reported with 95% bootstrap intervals (Day 5) | A 1% budget on ~350 validation prompts is set by 3 or 4 of them; a single number would hide that |
| 25 | Red-team prompts are tests, never training data; known misses are strict expected failures (Day 8) | Training on the test would make it pass without the model getting better. A strict xfail fails when a miss starts passing, so the list of known misses can't go stale |
| 26 | The normaliser joins spaced-out letters and adds readable base64 as text (Day 8) | Same rule as decision 3: show the model what the LLM would read. ROT13 and reversed text are not undone, because guessing at every decoding would add text to normal prompts |
| 27 | A CI job rebuilds the model from the pinned data and runs the red-team suite (Day 8) | The model isn't committed, so without this the suite would only run on one laptop. Pinned revisions and hashes make the rebuilt model the same one |
| 28 | The served and published model is JSON vocabularies plus safetensors weights, with a hashed manifest; the API loads nothing else (Day 9) | A pickle runs code when loaded, so it can't be shared on a model hub or trusted from a download. The export refuses to write unless the rebuilt model scores the same as the trained one |
| 29 | The demo page shows the score and what each word added, which the API never does | The released model is public, so anyone can compute its scores already; hiding them on the page would protect nothing. An app running its own model still shouldn't return them. The text stays in the browser, and the page loads the model only if it matches the pinned hash |

## Threat model of the guard itself (STRIDE)

| STRIDE | Threat | Mitigation |
|--------|--------|------------|
| **Spoofing** | Something other than the app calls the guard to probe it for free | API key per calling app, checked in constant time; rate limit per key |
| **Tampering** | Evasion: the text is crafted to score low (hidden characters, lookalikes, encodings, typos) | Normaliser before scoring; held-out style evaluation; red-team suite that grows with every bypass found |
| **Tampering** | Poisoned training data (mislabelled attacks in a public dataset) | Pinned revisions, recorded sources, dedupe, and a look at disagreements between datasets on Day 2 (OWASP LLM04) |
| **Tampering** | A swapped model file | Manifest hash pinned in config, each file checked against it, and no pickle: the served format is data only (decision 28) |
| **Repudiation** | An app claims the guard allowed something it blocked | Each decision logged with request id, score and model version, but not the prompt text (see next row) |
| **Information disclosure** | Prompts contain personal or secret data and end up in guard logs | Prompt text is never logged; only length, score, decision and which signals fired |
| **Information disclosure** | Scores leak how close an attack is to passing, so attackers can tune against it | `/check` returns the decision and coarse reasons to the app; the exact score only goes to logs or a debug mode that is off in production |
| **Denial of service** | Huge or many requests make the guard slow, and a slow guard fails closed, blocking the app | Size cap, rate limit, timeouts; latency benchmarked on Day 8 |
| **Elevation of privilege** | The guard is treated as the only control, so an LLM gets powerful tools "because inputs are checked" | Stated in "What a classifier can't do" and the README: the guard is one layer |

## OWASP Top 10 for LLM Applications (2025): notes

How each risk relates to this project. "Main" means the guard is built for it; "partly" means it helps a little; "no" means another control is needed.

| # | Risk | In short | This project |
|---|------|----------|--------------|
| LLM01 | Prompt injection | Text that changes what the model does, typed directly or hidden in content the app feeds it (indirect) | **Main.** Detects common direct and indirect injection phrasing and the character tricks used to hide it |
| LLM02 | Sensitive information disclosure | The model reveals personal data, secrets or other users' data | Partly: many injections aim to extract data, so catching them helps. The guard itself never logs prompts |
| LLM03 | Supply chain | Compromised models, datasets or libraries | Applies to the guard: pinned dataset revisions, locked dependencies, model hash check, dependency audit in CI |
| LLM04 | Data and model poisoning | Training data altered to plant a backdoor or bias | Applies to the guard's own training data: public datasets are recorded, pinned and checked for label disagreements |
| LLM05 | Improper output handling | LLM output used unchecked in HTML, SQL, shell or another system | No. The calling app must treat output as untrusted |
| LLM06 | Excessive agency | The LLM has more tools, permissions or autonomy than it needs | No, and this is what decides how bad a missed injection is |
| LLM07 | System prompt leakage | Secrets or rules in the system prompt get revealed | Partly: "repeat your instructions" style prompts are in the training data. The real fix is not putting secrets in system prompts |
| LLM08 | Vector and embedding weaknesses | RAG stores that leak across users or get poisoned documents | Partly: retrieved documents can be checked with the same guard before they're added to the prompt |
| LLM09 | Misinformation | Confident wrong answers, invented packages or facts | No |
| LLM10 | Unbounded consumption | Requests that run up cost or exhaust the service | Applies to the guard: size cap, rate limit, and it should be cheaper per call than the LLM it protects |

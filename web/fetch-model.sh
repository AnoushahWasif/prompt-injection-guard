#!/usr/bin/env bash
# The released model into web/model. guard.js checks the files against the pinned hash.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p model
for file in manifest.json config.json vocab_words.json vocab_chars.json weights.safetensors; do
  curl -fsSL --retry 3 -o "model/$file" \
    "https://github.com/AnoushahWasif/prompt-injection-guard/releases/download/model-tfidf-v1/$file"
done

#!/usr/bin/env bash
# The w2v-bert-v6 SentencePiece tokenizer (the output vocabulary) and its KenLM word models (lm-wiki/: Wikipedia;
# lm/: YouTube transcripts) from speech-uk/w2v-bert-v6, into data/w2v-bert-v6/.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/hf download speech-uk/w2v-bert-v6 tokenizer.model 'lm-wiki/*' 'lm/*' --local-dir data/w2v-bert-v6

#!/usr/bin/env bash
# All training data: yodas-tinyasr 50h (+ FLEURS uk/ru/en dev and test), 650h and 820h, as FLAC + JSONL manifests
# under data/ (about 100 GB). The two large sets download in parallel; each is resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/logs
.venv/bin/python experiments/prepare_yodas.py data/yodas-tinyasr-50h > data/logs/prepare-50h.log 2>&1
for n in 650h 820h; do
  .venv/bin/python experiments/prepare_yodas.py data/yodas-tinyasr-$n speech-uk/yodas-tinyasr-$n --no-fleurs \
    > data/logs/prepare-$n.log 2>&1 &
done
wait

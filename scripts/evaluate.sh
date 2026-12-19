#!/usr/bin/env bash
# scripts/evaluate.sh RUN_DIR [--splits test-clean ...]   Writes RUN_DIR/eval.json and hyp_*.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
run=$1; shift
CUDA_VISIBLE_DEVICES=${GPU:-0} exec .venv/bin/python -m attentive_mamba.evaluate --run "$run" "$@"

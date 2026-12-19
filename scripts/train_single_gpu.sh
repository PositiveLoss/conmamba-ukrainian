#!/usr/bin/env bash
# scripts/train_single_gpu.sh CONFIG OUT [section.key=value ...]   (GPU=1 selects the second card)
set -euo pipefail
cd "$(dirname "$0")/.."
cfg=$1 out=$2; shift 2
CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=1 exec .venv/bin/python -m attentive_mamba.train --config "$cfg" --out "$out" "$@"

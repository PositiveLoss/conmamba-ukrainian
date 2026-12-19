#!/usr/bin/env bash
# scripts/train_ddp.sh CONFIG OUT [section.key=value ...]   One process per GPU, NCCL.
set -euo pipefail
cd "$(dirname "$0")/.."
cfg=$1 out=$2; shift 2
OMP_NUM_THREADS=1 exec .venv/bin/torchrun --standalone --nproc_per_node="${NGPU:-2}" \
  -m attentive_mamba.train --config "$cfg" --out "$out" "$@"

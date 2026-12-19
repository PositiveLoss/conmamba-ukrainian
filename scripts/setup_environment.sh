#!/usr/bin/env bash
# Reproducible environment. Wheels are ABI-specific: torch MUST stay at 2.7.x for these
# mamba-ssm / causal-conv1d builds, hence --no-deps (their metadata leaves torch unpinned
# and a resolver will otherwise silently upgrade it).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ -x "$PY" ] || uv venv --python 3.12 .venv
uv pip install --python $PY torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
GH=https://github.com
uv pip install --python $PY --no-deps \
  "mamba-ssm @ $GH/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1%2Bcu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" \
  "causal-conv1d @ $GH/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
uv pip install --python $PY triton==3.3.1 setuptools wheel einops numpy pyyaml soundfile \
  sentencepiece tensorboard pytest huggingface_hub ninja packaging pyarrow \
  flashctc==0.7.1 camel-kenlm onnx onnxruntime onnxscript \
  ruff==0.17.7 pyright==1.1.414
uv pip install --python $PY --no-deps --no-build-isolation -e .
$PY scripts/check_gpu.py

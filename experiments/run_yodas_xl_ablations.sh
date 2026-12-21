#!/usr/bin/env bash
# Controls for the 107M Attentive ConMamba on 1313 h (experiments/run_yodas_xl.sh), both GPUs (DDP), one after another:
#   conformer: the same 6 x 768 blocks with relative self-attention (configs/yodas_xl_conformer_tags.yaml)
#   mamba2:    ConMamba with a plain Mamba2 mixer (configs/yodas_xl_conmamba_mamba2_tags.yaml)
#   notags:    the Attentive ConMamba without language tags or synthetic switches (configs/yodas_xl_conmamba_notags.yaml)
#   small:     the 37M Attentive ConMamba (6 x 448) on the same data: a third scaling point (configs/yodas_xl_conmamba_small_tags.yaml)
# Each uses the same two-stage recipe (2000 steps on Ukrainian with a throwaway 256-piece BPE, then the full run from
# that encoder). Safe to re-run: finished stages are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/yodas_xl_conmamba}; mkdir -p "$R"
train() { # name config overrides...
  local name=$1 cfg=$2; shift 2
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    scripts/train_ddp.sh "$cfg" "$R/$name" "$@" >> "$R/$name.out" 2>&1 || { echo "FAILED train $name"; return 1; }
}
run() { # name config
  local name=$1 cfg=$2
  train "${name}_uk" "$cfg" data.train=[train-uk] data.tokenizer=bpe data.vocab_size=256 data.codeswitch_prob=0.0 \
    data.valid=[fleurs-dev] data.valid_codeswitch=null train.max_steps=2000 train.warmup_steps=500 \
    train.valid_every_epochs=1000 || return
  train "$name" "$cfg" train.init_from="$R/${name}_uk/last.pt" || return
  [ -f "$R/$name/eval.json" ] || scripts/evaluate.sh "$R/$name" \
    --splits fleurs-test fleurs-dev test test-cs >> "$R/$name.out" 2>&1 || { echo "FAILED eval $name"; return; }
  echo "finished $name $(date +%T)"
}
run conformer configs/yodas_xl_conformer_tags.yaml
run mamba2 configs/yodas_xl_conmamba_mamba2_tags.yaml
run notags configs/yodas_xl_conmamba_notags.yaml
run small configs/yodas_xl_conmamba_small_tags.yaml
echo "all finished $(date +%T)"

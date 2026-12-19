#!/usr/bin/env bash
# ConMamba (Attentive Mamba mixer, 6 x 448, 37M) on yodas-tinyasr-50h uk/ru/en, both GPUs (DDP): with language tags and
# synthetic code-switching, then the control without either. Safe to re-run: finished stages are skipped.
#
# Two stages each, because from scratch the model stays on the CTC plateau (blank-only output; runs/yodas_debug):
# - the uk/ru/en mixture never leaves it (9k steps), while each language alone does in ~400 steps;
# - neither does a 12-layer stack, nor any model with the 1801-piece tokenizer within 1000 steps, while a 5-6 layer
#   model with a 256-piece BPE leaves it in ~400 steps, and with its encoder a fresh 1801-piece head learns at once.
# So stage 1 trains 2000 steps on Ukrainian only with a throwaway 256-piece BPE, and stage 2 starts the full run from
# that encoder with a new output layer for the w2v-bert-v6 tokenizer (and language tags).
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/yodas_conmamba}; mkdir -p "$R"
D=data/yodas-tinyasr-50h
[ "$(wc -l < $D/done.txt)" -ge 62 ] || { echo "data incomplete"; exit 1; }
[ -s $D/train-uk.jsonl ] || grep '"language": "uk"' $D/train.jsonl > $D/train-uk.jsonl
train() { # name config overrides...
  local name=$1 cfg=$2; shift 2
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    scripts/train_ddp.sh "$cfg" "$R/$name" "$@" >> "$R/$name.out" 2>&1 || { echo "FAILED train $name"; return 1; }
}
run() { # variant
  local cfg=configs/yodas_conmamba_$1.yaml
  train "$1_uk" "$cfg" data.train=[train-uk] data.tokenizer=bpe data.vocab_size=256 data.codeswitch_prob=0.0 \
    data.valid=[fleurs-dev] \
    data.valid_codeswitch=null train.max_steps=2000 train.warmup_steps=500 train.valid_every_epochs=1000 || return
  train "$1" "$cfg" train.init_from="$R/$1_uk/last.pt" || return
  [ -f "$R/$1/eval.json" ] || scripts/evaluate.sh "$R/$1" \
    --splits fleurs-test fleurs-dev test test-cs >> "$R/$1.out" 2>&1 || { echo "FAILED eval $1"; return; }
  echo "finished $1 $(date +%T)"
}
run tags
run notags

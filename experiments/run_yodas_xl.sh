#!/usr/bin/env bash
# ConMamba (Attentive Mamba mixer, 6 x 768, 107.5M) with language tags on yodas-tinyasr 50h + 650h + 820h (1313 h after dedup and length filter,
# uk/ru/en), both GPUs (DDP). Waits for experiments/prepare_yodas.py to finish both downloads, merges the manifests,
# then runs the two-stage recipe of experiments/run_yodas.sh: 2000 steps on Ukrainian with a throwaway 256-piece BPE,
# then the full mixture from that encoder. Safe to re-run: finished stages are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
R=${R:-runs/yodas_xl_conmamba}; mkdir -p "$R"
D=data
until [ "$(wc -l < $D/yodas-tinyasr-650h/done.txt 2>/dev/null)" = 119 ] && \
      [ "$(wc -l < $D/yodas-tinyasr-820h/done.txt 2>/dev/null)" = 100 ]; do sleep 300; done
[ -s $D/yodas-xl/train-uk.jsonl ] || .venv/bin/python experiments/combine_yodas.py $D/yodas-xl \
  50h=$D/yodas-tinyasr-50h 650h=$D/yodas-tinyasr-650h 820h=$D/yodas-tinyasr-820h || { echo "FAILED combine"; exit 1; }
train() { # name config overrides...
  local name=$1 cfg=$2; shift 2
  grep -q '"kind": "done"' "$R/$name/log.jsonl" 2>/dev/null || \
    scripts/train_ddp.sh "$cfg" "$R/$name" "$@" >> "$R/$name.out" 2>&1 || { echo "FAILED train $name"; return 1; }
}
cfg=configs/yodas_xl_conmamba_tags.yaml
train tags_uk $cfg data.train=[train-uk] data.tokenizer=bpe data.vocab_size=256 data.codeswitch_prob=0.0 \
  data.valid=[fleurs-dev] data.valid_codeswitch=null train.max_steps=2000 train.warmup_steps=500 \
  train.valid_every_epochs=1000 || exit 1
train tags $cfg train.init_from="$R/tags_uk/last.pt" || exit 1
[ -f "$R/tags/eval.json" ] || scripts/evaluate.sh "$R/tags" \
  --splits fleurs-test fleurs-dev test test-cs >> "$R/tags.out" 2>&1 || { echo "FAILED eval"; exit 1; }
echo "finished $(date +%T)"

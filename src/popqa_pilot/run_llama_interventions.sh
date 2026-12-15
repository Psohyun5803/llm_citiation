#!/usr/bin/env bash
# Llama-3.1-8B-Instruct citation-position interventions (fixed spans), PopQA TEST.
# Needs results/llama31_8b_fixed/{attn_train,attn_test}.npz and dominance_eval.json
# (src/popqa_pilot/run_llama_reference.sh).
#
#   DEVICES="0 1" nohup bash src/popqa_pilot/run_llama_interventions.sh > logs_llama_interventions.txt 2>&1 &
#
# 1 prep (first GPU): head sets from TRAIN + steering vectors (one TRAIN forward pass)
# 2 run: the conditions are split across DEVICES (one process per GPU), one .npz per condition
# 3 analyze: results/llama31_8b_fixed/interventions/summary.log
# Resumable: rerun the same command; finished conditions are skipped.
set -euo pipefail
cd "$(dirname "$0")/../.."
DEVICES=${DEVICES:-0}
BS=${BS:-8}
PY=${PY:-venv/bin/python}
OUT=results/llama31_8b_fixed/interventions
mkdir -p "$OUT"
export CITE_MODEL_ID=meta-llama/Llama-3.1-8B-Instruct   # fp16, as in the Llama results
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in train test; do
  [ -f data/llama_reference/llama_outcomes_v3_analysis_$s.jsonl ] || gunzip -k data/llama_reference/llama_outcomes_v3_analysis_$s.jsonl.gz
done
read -r -a DEV <<< "$DEVICES"
K=${#DEV[@]}

echo "[$(date)] 1. prep on cuda:${DEV[0]}"
$PY src/popqa_pilot/37_interventions.py prep --device "cuda:${DEV[0]}" --batch-size "$BS"

echo "[$(date)] 2. run conditions on ${K} GPU(s): ${DEVICES}"
pids=()
for i in "${!DEV[@]}"; do
  $PY src/popqa_pilot/37_interventions.py run --device "cuda:${DEV[$i]}" --batch-size "$BS" \
    --num-shards "$K" --shard-index "$i" > "$OUT/run_shard$i.log" 2>&1 &
  pids+=($!)
done
fail=0
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || { echo "shard $i failed -- see $OUT/run_shard$i.log"; fail=1; }
done
[ "$fail" = 0 ] || exit 1

echo "[$(date)] 3. analyze"
$PY src/popqa_pilot/38_analyze_interventions.py
echo "[$(date)] done -> $OUT/summary.log"

#!/bin/bash
# Script 19 (mover necessity) for Mistral and Gemma, one GPU, after the LitM run frees it.
# Resumable: 19 skips rows already in its jsonl; rerun this script to continue.
#   G=3 nohup bash src/popqa_v4/run_necessity_queue.sh > logs/necessity_queue.log 2>&1 &
cd "$(dirname "$0")/../.."
G=${G:-3}; PY=venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G

wait_for() {  # file, success pattern, failure pattern
  echo "waiting for '$2' in $1 $(date)"
  until grep -qE "$2" "$1" 2>/dev/null; do
    grep -qE "$3" "$1" 2>/dev/null && { echo "upstream failed in $1, stopping $(date)"; exit 1; }
    sleep 300
  done
}

run19() {  # tag model_id
  local tag=$1 R=results/v4_$1
  echo "===== necessity $tag $(date)"
  CITE_MODEL_ID=$2 CITE_DTYPE=bfloat16 V4_RES=$R V4_GEN=data/popqa_v4/$tag \
    $PY src/popqa_v4/19_mover_necessity.py --out $R/necessity.jsonl > logs/${tag}_necessity.log 2>&1 \
    || { echo "FAILED: necessity $tag (see logs/${tag}_necessity.log) $(date)"; exit 1; }
  V4_RES=$R $PY src/popqa_v4/19_mover_necessity.py --summary > logs/${tag}_necessity_summary.log 2>&1 \
    || { echo "FAILED: necessity summary $tag $(date)"; exit 1; }
  echo "  ok necessity $tag $(date +%T)"
}

wait_for logs/litm_pipeline.log "^all done" "FAILED"
run19 mistral mistralai/Mistral-7B-Instruct-v0.3
wait_for logs/gemma_pipeline_1gpu.log "^all done" "FAILED"
run19 gemma google/gemma-2-9b-it
echo "all done $(date)"

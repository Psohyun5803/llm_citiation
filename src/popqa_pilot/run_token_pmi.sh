#!/usr/bin/env bash
# Per-token PMI (45) for Qwen (GPU 0) and Llama (GPU 1), each started when that model's steering run is done.
#   nohup bash src/popqa_pilot/run_token_pmi.sh > logs_token_pmi.txt 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() {  # model_id tag data_prefix device wait_marker
  until grep -q "$5" logs_steer_causal.txt; do sleep 60; done
  for s in train test; do
    echo "[$(date)] $2 $s"
    CITE_MODEL_ID=$1 $PY src/popqa_pilot/45_token_pmi.py --generations "$3_$s.jsonl" \
      --out "results/$2/token_pmi/tok_$s.jsonl" --device "$4" --batch-size 4 --mem-frac 0.8
  done
  echo "[$(date)] $2 token pmi done"
}
run Qwen/Qwen2.5-7B-Instruct qwen25_7b data/popqa_qwen25_7b/outcomes_v3_analysis cuda:0 "qwen steer done" &
run meta-llama/Llama-3.1-8B-Instruct llama31_8b_fixed data/llama_reference/llama_outcomes_v3_analysis cuda:1 "llama steer done" &
wait
echo "[$(date)] all done"

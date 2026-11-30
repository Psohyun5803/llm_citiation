#!/usr/bin/env bash
# Answer-token inference-time features (42) for Llama, TRAIN then TEST. Small batch + memory cap (shared GPU).
#   DEVICE=cuda:1 nohup bash src/popqa_pilot/run_answer_features.sh > logs_answer_features.txt 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
DEVICE=${DEVICE:-cuda:1}
PY=${PY:-venv/bin/python}
OUT=results/llama31_8b_fixed/answer_features
mkdir -p "$OUT"
export CITE_MODEL_ID=meta-llama/Llama-3.1-8B-Instruct PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in train test; do
  [ -f "$OUT/af_$s.npz" ] && { echo "$s done"; continue; }
  echo "[$(date)] $s"
  $PY src/popqa_pilot/42_answer_features.py --generations data/llama_reference/llama_outcomes_v3_analysis_$s.jsonl \
    --out "$OUT/af_$s.npz" --device "$DEVICE" --batch-size 2 --mem-frac 0.8
done
echo "[$(date)] done"

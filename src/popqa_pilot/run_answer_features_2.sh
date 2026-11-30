#!/usr/bin/env bash
# (a) Llama citation-first responses: answer = first sentence after the citation  -> af_{s}_cf.npz
# (b) Qwen: answer-token features for all analysis rows                          -> results/qwen25_7b/answer_features/af_{s}.npz
#   LLAMA_DEV=cuda:1 QWEN_DEV=cuda:0 nohup bash src/popqa_pilot/run_answer_features_2.sh > logs_answer_features_2.txt 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LO=results/llama31_8b_fixed/answer_features; QO=results/qwen25_7b/answer_features
mkdir -p "$LO" "$QO"
(
  for s in train test; do
    [ -f "$LO/af_${s}_cf.npz" ] && continue
    echo "[$(date)] llama cite-first $s"
    CITE_MODEL_ID=meta-llama/Llama-3.1-8B-Instruct $PY src/popqa_pilot/42_answer_features.py --after-citation \
      --generations data/llama_reference/llama_outcomes_v3_analysis_$s.jsonl --out "$LO/af_${s}_cf.npz" \
      --device "${LLAMA_DEV:-cuda:1}" --batch-size 2 --mem-frac 0.8
  done
  echo "[$(date)] llama cite-first done"
) &
(
  for s in train test; do
    [ -f "$QO/af_$s.npz" ] && continue
    echo "[$(date)] qwen $s"
    CITE_MODEL_ID=Qwen/Qwen2.5-7B-Instruct $PY src/popqa_pilot/42_answer_features.py \
      --generations data/popqa_qwen25_7b/outcomes_v3_analysis_$s.jsonl --out "$QO/af_$s.npz" \
      --device "${QWEN_DEV:-cuda:0}" --batch-size 4 --mem-frac 0.9
  done
  echo "[$(date)] qwen done"
) &
wait
echo "[$(date)] all done"

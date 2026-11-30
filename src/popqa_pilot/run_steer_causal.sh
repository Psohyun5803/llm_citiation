#!/usr/bin/env bash
# RQ1 attention-steering causal test (fixed spans): Llama on LLAMA_DEV, Qwen on QWEN_DEV (after QWAIT pid exits).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
(
  echo "[$(date)] llama steer"
  CITE_MODEL_ID=meta-llama/Llama-3.1-8B-Instruct $PY src/popqa_pilot/44_attention_steer_causal.py \
    --generations data/llama_reference/llama_outcomes_v3_analysis_test.jsonl --res results/llama31_8b_fixed \
    --phase1 data/llama_reference/phase1_critical_heads.json --device "${LLAMA_DEV:-cuda:1}" --batch-size 4 --mem-frac 0.8
  echo "[$(date)] llama steer done"
) &
(
  [ -n "${QWAIT:-}" ] && while kill -0 "$QWAIT" 2>/dev/null; do sleep 30; done
  echo "[$(date)] qwen steer"
  CITE_MODEL_ID=Qwen/Qwen2.5-7B-Instruct $PY src/popqa_pilot/44_attention_steer_causal.py \
    --generations data/popqa_qwen25_7b/outcomes_v3_analysis_test.jsonl --res results/qwen25_7b \
    --device "${QWEN_DEV:-cuda:0}" --batch-size 8
  echo "[$(date)] qwen steer done"
) &
wait
echo "[$(date)] all done"

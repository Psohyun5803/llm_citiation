#!/usr/bin/env bash
# Recompute the Llama-3.1-8B-Instruct dominance results with the fixed source spans
# (boundary token no longer counted in two sources).
# Reuses the original Llama generations / judge labels / Phase-1 TV (unaffected by the bug):
#   data/llama_reference/llama_outcomes_v3_analysis_{train,test}.jsonl.gz
#   data/llama_reference/phase1_critical_heads.json
# Only the attention extraction (step 5) and the dominance evaluation (step 6) are rerun.
#
#   DEVICE=cuda:0 nohup bash src/popqa_pilot/run_llama_reference.sh > logs_llama_reference.txt 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
DEVICE=${DEVICE:-cuda:0}
PY=${PY:-venv/bin/python}
IN=data/llama_reference
R=results/llama31_8b_fixed
mkdir -p "$R"
export CITE_MODEL_ID=meta-llama/Llama-3.1-8B-Instruct   # fp16, as in the original Llama results
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for s in test train; do
  [ -f "$IN/llama_outcomes_v3_analysis_$s.jsonl" ] || gunzip -k "$IN/llama_outcomes_v3_analysis_$s.jsonl.gz"
  if [ ! -f "$R/attn_$s.npz" ]; then
    echo "[$(date)] extract source attention ($s)"
    $PY src/popqa_pilot/14_extract_source_attention.py --generations "$IN/llama_outcomes_v3_analysis_$s.jsonl" \
      --out "$R/attn_$s.npz" --n-correct -1 --device "$DEVICE"
  fi
done

echo "[$(date)] dominance evaluation"
$PY src/popqa_pilot/dominance_eval.py --phase1 "$IN/phase1_critical_heads.json" \
  --train "$R/attn_train.npz" --test "$R/attn_test.npz" --out "$R/dominance_eval.json" | tee "$R/dominance_eval.log"
echo "[$(date)] done -> $R/dominance_eval.log"

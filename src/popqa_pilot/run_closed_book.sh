#!/usr/bin/env bash
# Closed-book test of "FAB comes from parametric knowledge" (Llama + Qwen), all analysis-split questions.
#   DEVICE=cuda:1 nohup bash src/popqa_pilot/run_closed_book.sh > logs_closed_book.txt 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
DEVICE=${DEVICE:-cuda:0}
PY=${PY:-venv/bin/python}
OUT=results/closed_book
mkdir -p "$OUT"
L="data/llama_reference/llama_outcomes_v3_analysis_train.jsonl data/llama_reference/llama_outcomes_v3_analysis_test.jsonl"
Q="data/popqa_qwen25_7b/outcomes_v3_analysis_train.jsonl data/popqa_qwen25_7b/outcomes_v3_analysis_test.jsonl"
echo "[$(date)] gen llama"
$PY src/popqa_pilot/41_closed_book.py gen --rows $L --out $OUT/cb_llama.jsonl --model-id meta-llama/Llama-3.1-8B-Instruct --device "$DEVICE"
echo "[$(date)] gen qwen"
$PY src/popqa_pilot/41_closed_book.py gen --rows $Q --out $OUT/cb_qwen.jsonl --model-id Qwen/Qwen2.5-7B-Instruct --device "$DEVICE"
for pass in 1 2; do
  echo "[$(date)] judge pass $pass"
  $PY src/popqa_pilot/41_closed_book.py judge --rows $L --closed-book $OUT/cb_llama.jsonl --out $OUT/judged_llama.jsonl
  $PY src/popqa_pilot/41_closed_book.py judge --rows $Q --closed-book $OUT/cb_qwen.jsonl --out $OUT/judged_qwen.jsonl
done
echo "[$(date)] analyze"
$PY src/popqa_pilot/41_closed_book.py analyze --tags llama qwen --judged $OUT/judged_llama.jsonl $OUT/judged_qwen.jsonl --out $OUT/summary.log
echo "[$(date)] done -> $OUT/summary.log"

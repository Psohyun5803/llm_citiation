#!/bin/bash
# After run_multimodel9.sh finishes for all four models: TRUE agreement check (GPU 0), LLM judge on the new rows,
# then the correction-rule tables. Stops on the first failure; every step is resumable or cheap to rerun.
cd "$(dirname "$0")/../.."
PY=venv/bin/python
for t in llama qwen mistral gemma; do
  until grep -qE "^all done|FAILED" logs/mm9_$t.log; do sleep 120; done
  grep -q "^all done" logs/mm9_$t.log || { echo "FAILED: upstream $t"; exit 1; }
done
echo "runs done $(date)"
grep -q "downloaded" logs/true_download.log || { echo "FAILED: TRUE model not downloaded"; exit 1; }
CUDA_VISIBLE_DEVICES=0 $PY src/alce/52_true_check.py > logs/true_check.log 2>&1 &
TP=$!
$PY src/alce/51_nli_judge.py --sets mm9 > logs/nli_judge_mm9.log 2>&1 || { echo "FAILED: judge mm9"; exit 1; }
echo "  ok judge $(date +%T)"
$PY src/alce/50_universal_gate.py --labels gold --mm9 > logs/ugate_gold_mm9.log 2>&1 || { echo "FAILED: gate gold"; exit 1; }
$PY src/alce/50_universal_gate.py --labels nli --mm9 > logs/ugate_nli_mm9.log 2>&1 || { echo "FAILED: gate nli"; exit 1; }
wait $TP || { echo "FAILED: TRUE check (logs/true_check.log)"; exit 1; }
echo "all done $(date)"

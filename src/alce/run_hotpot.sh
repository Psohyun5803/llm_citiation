#!/bin/bash
# HotpotQA distractor: generation + reader -> mover steering (Llama, PopQA v4 heads). Resumable.
#   G=3 nohup bash src/alce/run_hotpot.sh > logs/hotpot_pipeline.log 2>&1 &
cd "$(dirname "$0")/../.."
G=${G:-3}; PY=venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G
unset CITE_MODEL_ID CITE_DTYPE V4_RES V4_GEN
echo "===== hotpot gpu=$G $(date)"
$PY src/alce/44_litm_steer.py --files hotpot ${LIMIT:+--limit $LIMIT} > logs/hotpot_run.log 2>&1 || { echo "FAILED: hotpot run (see logs/hotpot_run.log) $(date)"; exit 1; }
$PY src/alce/44_litm_steer.py --summary > logs/hotpot_summary.log 2>&1 || { echo "FAILED: summary $(date)"; exit 1; }
echo "all done $(date)"

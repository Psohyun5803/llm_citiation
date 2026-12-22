#!/bin/bash
# Lost-in-the-Middle NQ (10 / 20 documents, gold first / middle / last) with Llama reader -> mover steering
# and the random-target dissociation check. Resumable: stop any time, rerun the same command.
#   G=3 LIMIT=1000 nohup bash src/alce/run_litm.sh > logs/litm_pipeline.log 2>&1 &
# WAIT_FOR=<log> AFTER=<text>: wait until that log contains the text (e.g. another pipeline's "all done")
set -u
cd "$(dirname "$0")/../.."
G=${G:-3}; LIMIT=${LIMIT:-1000}; PY=venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G
unset CITE_MODEL_ID CITE_DTYPE V4_RES V4_GEN   # Llama, results/v4 heads
if [ -n "${WAIT_FOR:-}" ]; then
  echo "waiting for '${AFTER:-all done}' in $WAIT_FOR $(date)"
  until grep -q "${AFTER:-all done}" "$WAIT_FOR"; do
    grep -q "FAILED" "$WAIT_FOR" && { echo "upstream FAILED, not starting $(date)"; exit 1; }
    sleep 120
  done
fi
echo "===== litm limit=$LIMIT gpu=$G $(date)"
$PY src/alce/44_litm_steer.py --limit $LIMIT > logs/litm_run.log 2>&1 || { echo "FAILED: litm run (see logs/litm_run.log) $(date)"; exit 1; }
$PY src/alce/44_litm_steer.py --summary > logs/litm_summary.log 2>&1 || { echo "FAILED: litm summary $(date)"; exit 1; }
echo "all done $(date)"

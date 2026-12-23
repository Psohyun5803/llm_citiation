#!/bin/bash
# HotpotQA multi-citation steering (Llama). Resumable; 3 shards so more GPUs can join later.
#   SHARD=0 G=3 nohup bash src/alce/run_hotpot_multi.sh > logs/hotpot_multi_0.log 2>&1 &
cd "$(dirname "$0")/../.."
G=${G:-3}; SHARD=${SHARD:-0}; NSHARDS=${NSHARDS:-3}; LIMIT=${LIMIT:-1500}; PY=venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G
unset CITE_MODEL_ID CITE_DTYPE V4_RES V4_GEN
echo "===== hotpot multi shard $SHARD/$NSHARDS limit $LIMIT gpu=$G $(date)"
$PY src/alce/46_hotpot_multicite.py --limit $LIMIT --shard $SHARD --nshards $NSHARDS > logs/hotpot_multi_run_$SHARD.log 2>&1 \
  || { echo "FAILED: shard $SHARD (see logs/hotpot_multi_run_$SHARD.log) $(date)"; exit 1; }
echo "all done $(date)"

#!/bin/bash
# TRUE re-citation baseline (54_nli_rerank.py): 4 shards on GPUs 0-3, then the comparison. Resumable; stops on failure.
cd "$(dirname "$0")/../.."
PY=venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pids=()
for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$s $PY src/alce/54_nli_rerank.py --run --shard $s --nshards 4 > logs/nli_rerank_$s.log 2>&1 &
  pids+=($!)
done
for i in 0 1 2 3; do wait ${pids[$i]} || { echo "FAILED: shard $i (logs/nli_rerank_$i.log) $(date)"; exit 1; }; done
echo "  ok scoring $(date +%T)"
$PY src/alce/54_nli_rerank.py --eval > logs/nli_rerank_eval.log 2>&1 || { echo "FAILED: eval"; exit 1; }
echo "all done $(date)"

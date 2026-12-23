#!/bin/bash
# Wait for all 3 shards to finish (whatever GPU each runs on), then write the summary.
cd "$(dirname "$0")/../.."
for S in 0 1 2; do
  until grep -qE "^all done|FAILED" logs/hotpot_multi_$S.log 2>/dev/null; do sleep 60; done
  grep -q "^all done" logs/hotpot_multi_$S.log || { echo "FAILED: shard $S"; exit 1; }
done
venv/bin/python src/alce/46_hotpot_multicite.py --summary > logs/hotpot_multi_summary.log 2>&1 || { echo "FAILED: summary"; exit 1; }
echo "all done $(date)"

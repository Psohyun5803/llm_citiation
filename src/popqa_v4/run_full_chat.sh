#!/bin/bash
# Full v4 chat run on two GPUs (nvidia-smi 1 and 3), then merge -> judge -> attention -> KL analysis.
# Generation is resumable: re-running this script continues where it stopped.
set -u
cd "$(dirname "$0")/../.."
G1=GPU-6068f209-96d6-139d-80fb-7db74591f8b4
G3=GPU-760bf631-f8cc-ccc4-3350-5f6d4379dbe5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=data/popqa_v4
gen() {  # gpu shard
  for s in full full_unans; do
    echo "===== $s shard $2 $(date)"
    CUDA_VISIBLE_DEVICES=$1 venv/bin/python src/popqa_v4/02_generate.py --instances $D/shards/${s}_instances.$2.jsonl \
      --variant chat --out $D/shards/${s}_gen_chat.$2.jsonl
    echo "[$s shard $2 rc=$?] $(date)"
  done
}
gen $G1 0 >> logs/v4_full_gen_gpu1.log 2>&1 &
gen $G3 1 >> logs/v4_full_gen_gpu3.log 2>&1 &
wait
{
  for s in full full_unans; do cat $D/shards/${s}_gen_chat.0.jsonl $D/shards/${s}_gen_chat.1.jsonl > $D/${s}_gen_chat.jsonl; wc -l $D/${s}_gen_chat.jsonl; done
  echo "===== judge $(date)"
  venv/bin/python src/popqa_v4/04_judge_nongold.py $D/full_gen_chat.jsonl $D/full_instances.jsonl
  venv/bin/python src/popqa_v4/04_judge_nongold.py $D/full_unans_gen_chat.jsonl $D/full_unans_instances.jsonl
  echo "===== extract $(date)"
  CUDA_VISIBLE_DEVICES=$G1 venv/bin/python src/popqa_v4/05_extract_attention.py \
    --gen $D/full_gen_chat.judged.jsonl $D/full_unans_gen_chat.judged.jsonl --out results/v4/attn_chat.npz
  echo "[extract rc=$?] $(date)"
  echo "===== kl analysis $(date)"
  venv/bin/python src/popqa_v4/06_kl_analysis.py results/v4/attn_chat.npz
  echo "[kl rc=$?] $(date)"
} >> logs/v4_full_post.log 2>&1
echo "all done $(date)"

#!/bin/bash
# Replicate the v4 pipeline on Mistral-7B-Instruct-v0.3 (same instances, same rules, heads re-selected on Mistral TRAIN).
#   generate (chat) -> judge -> attention at ' [' and before the answer -> KL / track heads -> two-axis heads
#   -> offline detector + targets (A) -> writer search (steermap, DLA, patch) -> stage-2 sets -> test steering.
# Outputs: data/popqa_v4/mistral/, results/v4_mistral/, logs/mistral_*.log. Resumable (each step skips finished work).
set -u
cd "$(dirname "$0")/../.."
G1=${G1:-GPU-6068f209-96d6-139d-80fb-7db74591f8b4}   # override on another server: G1=<uuid or index> G3=... bash ...
G3=${G3:-GPU-760bf631-f8cc-ccc4-3350-5f6d4379dbe5}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CITE_MODEL_ID=mistralai/Mistral-7B-Instruct-v0.3 CITE_DTYPE=bfloat16 V4_RES=results/v4_mistral V4_GEN=data/popqa_v4/mistral
D=$V4_GEN; R=$V4_RES; S=data/popqa_v4/shards; PY=venv/bin/python
mkdir -p $D/shards $R
gen() {  # gpu shard
  for s in full full_unans; do
    CUDA_VISIBLE_DEVICES=$1 $PY src/popqa_v4/02_generate.py --instances $S/${s}_instances.$2.jsonl \
      --variant chat --out $D/shards/${s}_gen_chat.$2.jsonl
    echo "[gen $s shard $2 rc=$?] $(date)"
  done
}
if [ -s $D/full_gen_chat.jsonl ] && [ -s $D/full_unans_gen_chat.jsonl ]; then
  echo "===== gen: merged outputs exist, skipping $(date)"
else
  echo "===== gen $(date)"
  gen $G1 0 >> logs/mistral_gen_0.log 2>&1 &
  gen $G3 1 >> logs/mistral_gen_1.log 2>&1 &
  wait
  for s in full full_unans; do cat $D/shards/${s}_gen_chat.0.jsonl $D/shards/${s}_gen_chat.1.jsonl > $D/${s}_gen_chat.jsonl; done
fi
echo "===== judge $(date)"
$PY src/popqa_v4/04_judge_nongold.py $D/full_gen_chat.jsonl data/popqa_v4/full_instances.jsonl || { echo "judge failed"; exit 1; }
$PY src/popqa_v4/04_judge_nongold.py $D/full_unans_gen_chat.jsonl data/popqa_v4/full_unans_instances.jsonl || { echo "judge failed"; exit 1; }
$PY src/popqa_v4/03_summarize.py $D/full_gen_chat.judged.jsonl > $R/summary_full.txt 2>&1
$PY src/popqa_v4/03_summarize.py $D/full_unans_gen_chat.judged.jsonl > $R/summary_unans.txt 2>&1
echo "===== attention $(date)"
GENS="$D/full_gen_chat.judged.jsonl $D/full_unans_gen_chat.judged.jsonl"
CUDA_VISIBLE_DEVICES=$G1 $PY src/popqa_v4/05_extract_attention.py --gen $GENS --out $R/attn_chat.npz > logs/mistral_attn_cite.log 2>&1 &
CUDA_VISIBLE_DEVICES=$G3 $PY src/popqa_v4/05_extract_attention.py --pos pre --gen $GENS --out $R/attn_chat_pre.npz > logs/mistral_attn_pre.log 2>&1 &
wait
echo "===== heads $(date)"
$PY src/popqa_v4/06_kl_analysis.py $R/attn_chat.npz > logs/mistral_kl_cite.log 2>&1
$PY src/popqa_v4/06_kl_analysis.py $R/attn_chat_pre.npz > logs/mistral_kl_pre.log 2>&1
$PY src/popqa_v4/07_two_axis_heads.py > logs/mistral_two_axis.log 2>&1
$PY src/popqa_v4/08_intervene_offline.py > logs/mistral_intervene_A.log 2>&1
echo "===== writer search $(date)"
CUDA_VISIBLE_DEVICES=$G1 $PY src/popqa_v4/11_writer_search.py --mode steermap --n 300 > logs/mistral_steermap.log 2>&1 &
( CUDA_VISIBLE_DEVICES=$G3 $PY src/popqa_v4/11_writer_search.py --mode dla --n 300 > logs/mistral_dla.log 2>&1
  CUDA_VISIBLE_DEVICES=$G3 $PY src/popqa_v4/11_writer_search.py --mode patch --n 300 > logs/mistral_patch.log 2>&1 ) &
wait
$PY src/popqa_v4/12_writer_summary.py > logs/mistral_writer_summary.log 2>&1
$PY src/popqa_v4/15_select_steer_sets.py > logs/mistral_select_sets.log 2>&1
echo "===== stage 2 $(date)"
CUDA_VISIBLE_DEVICES=$G1 $PY src/popqa_v4/09_head_intervene.py --sets-json $R/stage2_sets.json --out $R/intervene_S2.0.jsonl --shard 0 --nshards 2 > logs/mistral_S2_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=$G3 $PY src/popqa_v4/09_head_intervene.py --sets-json $R/stage2_sets.json --out $R/intervene_S2.1.jsonl --shard 1 --nshards 2 > logs/mistral_S2_1.log 2>&1 &
wait
$PY src/popqa_v4/10_intervene_summary.py intervene_S2 > logs/mistral_S2_summary.log 2>&1
echo "all done $(date)"

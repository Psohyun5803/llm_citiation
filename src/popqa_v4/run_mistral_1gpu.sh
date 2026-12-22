#!/bin/bash
# run_mistral.sh on ONE GPU: same steps, same outputs, but every GPU step runs sequentially
# (run_mistral.sh runs two processes at a time on two GPUs). Resumable: rerun the same command.
#   G=3 nohup bash src/popqa_v4/run_mistral_1gpu.sh > logs/mistral_pipeline_1gpu.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
G=${G:-3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CITE_MODEL_ID=mistralai/Mistral-7B-Instruct-v0.3 CITE_DTYPE=bfloat16 V4_RES=results/v4_mistral V4_GEN=data/popqa_v4/mistral
export CUDA_VISIBLE_DEVICES=$G
D=$V4_GEN; R=$V4_RES; S=data/popqa_v4/shards; PY=venv/bin/python
mkdir -p $D/shards $R logs

if [ -s $D/full_gen_chat.jsonl ] && [ -s $D/full_unans_gen_chat.jsonl ]; then
  echo "===== gen: merged outputs exist, skipping $(date)"
else
  echo "===== gen $(date)"
  for s in full full_unans; do
    for sh in 0 1; do
      $PY src/popqa_v4/02_generate.py --instances $S/${s}_instances.$sh.jsonl --variant chat \
        --out $D/shards/${s}_gen_chat.$sh.jsonl >> logs/mistral_gen_$sh.log 2>&1
      rc=$?; echo "[gen $s shard $sh rc=$rc] $(date)"
      [ $rc -eq 0 ] || { echo "generation failed"; exit 1; }
    done
  done
  for s in full full_unans; do cat $D/shards/${s}_gen_chat.0.jsonl $D/shards/${s}_gen_chat.1.jsonl > $D/${s}_gen_chat.jsonl; done
fi
echo "===== judge $(date)"
$PY src/popqa_v4/04_judge_nongold.py $D/full_gen_chat.jsonl data/popqa_v4/full_instances.jsonl || { echo "judge failed"; exit 1; }
$PY src/popqa_v4/04_judge_nongold.py $D/full_unans_gen_chat.jsonl data/popqa_v4/full_unans_instances.jsonl || { echo "judge failed"; exit 1; }
# every step after generation stops the pipeline on a nonzero exit (an OOM used to fall through to "all done")
step() { local log=$1; shift; "$@" > "$log" 2>&1 || { echo "FAILED: $* (see $log) $(date)"; exit 1; }; echo "  ok $(basename "$log") $(date +%T)"; }
step $R/summary_full.txt $PY src/popqa_v4/03_summarize.py $D/full_gen_chat.judged.jsonl
step $R/summary_unans.txt $PY src/popqa_v4/03_summarize.py $D/full_unans_gen_chat.judged.jsonl
echo "===== attention $(date)"
GENS="$D/full_gen_chat.judged.jsonl $D/full_unans_gen_chat.judged.jsonl"
[ -s $R/attn_chat.npz ] || step logs/mistral_attn_cite.log $PY src/popqa_v4/05_extract_attention.py --gen $GENS --out $R/attn_chat.npz
[ -s $R/attn_chat_pre.npz ] || step logs/mistral_attn_pre.log $PY src/popqa_v4/05_extract_attention.py --pos pre --gen $GENS --out $R/attn_chat_pre.npz
echo "===== heads $(date)"
step logs/mistral_kl_cite.log $PY src/popqa_v4/06_kl_analysis.py $R/attn_chat.npz
step logs/mistral_kl_pre.log $PY src/popqa_v4/06_kl_analysis.py $R/attn_chat_pre.npz
step logs/mistral_two_axis.log $PY src/popqa_v4/07_two_axis_heads.py
step logs/mistral_intervene_A.log $PY src/popqa_v4/08_intervene_offline.py
echo "===== writer search $(date)"
[ -s $R/steermap.npz ] || step logs/mistral_steermap.log $PY src/popqa_v4/11_writer_search.py --mode steermap --n 300
[ -s $R/writer_dla.npz ] || step logs/mistral_dla.log $PY src/popqa_v4/11_writer_search.py --mode dla --n 300
[ -s $R/writer_patch.npz ] || step logs/mistral_patch.log $PY src/popqa_v4/11_writer_search.py --mode patch --n 300
step logs/mistral_writer_summary.log $PY src/popqa_v4/12_writer_summary.py
step logs/mistral_select_sets.log $PY src/popqa_v4/15_select_steer_sets.py
echo "===== stage 2 $(date)"
step logs/mistral_S2_0.log $PY src/popqa_v4/09_head_intervene.py --sets-json $R/stage2_sets.json --out $R/intervene_S2.0.jsonl --shard 0 --nshards 1
step logs/mistral_S2_summary.log $PY src/popqa_v4/10_intervene_summary.py intervene_S2
echo "all done $(date)"

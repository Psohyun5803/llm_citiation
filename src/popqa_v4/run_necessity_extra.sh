#!/bin/bash
# Script 19 additions, resumable (rerun the same command to continue; a failed step stops the run).
#   JOB=qwen   G=0 nohup bash src/popqa_v4/run_necessity_extra.sh > logs/necessity_qwen_pipeline.log 2>&1 &
#       full run for Qwen (ablation + mover/random/reader steering)
#   JOB=reader G=3 nohup bash src/popqa_v4/run_necessity_extra.sh > logs/necessity_reader_pipeline.log 2>&1 &
#       reader steering only, added to the earlier Llama/Mistral/Gemma runs (necessity_read.jsonl)
cd "$(dirname "$0")/../.."
G=${G:-0}; PY=venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G

run() {  # tag model_id dtype out extra-args...
  local tag=$1 mid=$2 dt=$3 out=$4; shift 4
  local R=results/v4${tag:+_$tag} D=data/popqa_v4${tag:+/$tag} lg=logs/${tag:-llama}_${out%.jsonl}.log
  echo "===== $tag $out $(date)"
  CITE_MODEL_ID=$mid CITE_DTYPE=$dt V4_RES=$R V4_GEN=$D \
    $PY src/popqa_v4/19_mover_necessity.py --out $R/$out "$@" > $lg 2>&1 \
    || { echo "FAILED: $tag $out (see $lg) $(date)"; exit 1; }
  V4_RES=$R $PY src/popqa_v4/19_mover_necessity.py --summary > ${lg%.log}_summary.log 2>&1 \
    || { echo "FAILED: summary $tag $(date)"; exit 1; }
  echo "  ok $tag $out $(date +%T)"
}

case $JOB in
  qwen)
    run qwen Qwen/Qwen2.5-7B-Instruct bfloat16 necessity.jsonl ;;
  reader)
    run "" meta-llama/Llama-3.1-8B-Instruct float16 necessity_read.jsonl --only-steer READ5
    run mistral mistralai/Mistral-7B-Instruct-v0.3 bfloat16 necessity_read.jsonl --only-steer READ5
    run gemma google/gemma-2-9b-it bfloat16 necessity_read.jsonl --only-steer READ5 ;;
  *) echo "set JOB=qwen or JOB=reader"; exit 1 ;;
esac
echo "all done $(date)"

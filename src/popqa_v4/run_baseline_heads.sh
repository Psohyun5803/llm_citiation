#!/bin/bash
# Literature head sets (retrieval heads, QRHead) as steering baselines, 4 models on one GPU. Resumable.
#   G=0 nohup bash src/popqa_v4/run_baseline_heads.sh > logs/baseline_heads_pipeline.log 2>&1 &
cd "$(dirname "$0")/../.."
G=${G:-0}; PY=venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G
run() {  # tag model_id dtype
  local tag=$1 R=results/v4${1:+_$1} D=data/popqa_v4${1:+/$1} lg=logs/${1:-llama}
  echo "===== ${tag:-llama} $(date)"
  export CITE_MODEL_ID=$2 CITE_DTYPE=$3 V4_RES=$R V4_GEN=$D
  $PY src/popqa_v4/20_baseline_head_sets.py > ${lg}_baseline_sets.log 2>&1 || { echo "FAILED: head sets ${tag:-llama} $(date)"; exit 1; }
  $PY src/popqa_v4/19_mover_necessity.py --out $R/necessity_bl.jsonl --only-steer RETR10,QRH10 > ${lg}_necessity_bl.log 2>&1 \
    || { echo "FAILED: steering ${tag:-llama} (see ${lg}_necessity_bl.log) $(date)"; exit 1; }
  $PY src/popqa_v4/19_mover_necessity.py --summary > ${lg}_necessity_bl_summary.log 2>&1 || { echo "FAILED: summary ${tag:-llama}"; exit 1; }
  echo "  ok ${tag:-llama} $(date +%T)"
}
run "" meta-llama/Llama-3.1-8B-Instruct float16
run qwen Qwen/Qwen2.5-7B-Instruct bfloat16
run mistral mistralai/Mistral-7B-Instruct-v0.3 bfloat16
run gemma google/gemma-2-9b-it bfloat16
echo "all done $(date)"

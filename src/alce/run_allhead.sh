#!/bin/bash
# All-head source attention at the first ' [' (59_allhead.py) for the models in TAGS, one after another on GPU G.
# Resumable; stops on the first failure.
#   G=0 TAGS="gemma llama" nohup bash src/alce/run_allhead.sh > logs/allhead_g0.log 2>&1 &
cd "$(dirname "$0")/../.."
PY=venv/bin/python; G=${G:?}; TAGS=${TAGS:?}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G
cfg() { case $1 in
  llama)   MID=meta-llama/Llama-3.1-8B-Instruct;   DT=float16;  RES=results/v4 ;;
  qwen)    MID=Qwen/Qwen2.5-7B-Instruct;           DT=bfloat16; RES=results/v4_qwen ;;
  mistral) MID=mistralai/Mistral-7B-Instruct-v0.3; DT=bfloat16; RES=results/v4_mistral ;;
  gemma)   MID=google/gemma-2-9b-it;               DT=bfloat16; RES=results/v4_gemma ;;
esac; }
for T in $TAGS; do
  cfg $T
  echo "== $T $(date)"
  CITE_MODEL_ID=$MID CITE_DTYPE=$DT V4_RES=$RES $PY src/alce/59_allhead.py --tag $T > logs/allhead_$T.log 2>&1 \
    || { echo "FAILED: $T (logs/allhead_$T.log)"; exit 1; }
done
echo "all done $(date)"

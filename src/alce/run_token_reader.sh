#!/bin/bash
# Per-token source attention (56_token_reader.py) for a list of models on one GPU, in order. Resumable; stops on failure.
#   G=0 MODELS="llama mistral" nohup bash src/alce/run_token_reader.sh > logs/token_reader_g0.log 2>&1 &
cd "$(dirname "$0")/../.."
PY=venv/bin/python; G=${G:?}; MODELS=${MODELS:?}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G
for TAG in $MODELS; do
  case $TAG in
    llama)   MID=meta-llama/Llama-3.1-8B-Instruct;   DT=float16;  RES=results/v4; SETS=hotpot9,hotpot10,nq9 ;;
    qwen)    MID=Qwen/Qwen2.5-7B-Instruct;           DT=bfloat16; RES=results/v4_qwen; SETS=hotpot9,nq9 ;;
    mistral) MID=mistralai/Mistral-7B-Instruct-v0.3; DT=bfloat16; RES=results/v4_mistral; SETS=hotpot9,nq9 ;;
    gemma)   MID=google/gemma-2-9b-it;               DT=bfloat16; RES=results/v4_gemma; SETS=hotpot9,nq9 ;;
  esac
  echo "===== $TAG on GPU $G $(date)"
  CITE_MODEL_ID=$MID CITE_DTYPE=$DT V4_RES=$RES $PY src/alce/56_token_reader.py --tag $TAG --sets $SETS \
    > logs/token_reader_$TAG.log 2>&1 || { echo "FAILED: $TAG (logs/token_reader_$TAG.log) $(date)"; exit 1; }
  echo "  ok $TAG $(date +%T)"
done
echo "all done $(date)"

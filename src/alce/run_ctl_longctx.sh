#!/bin/bash
# On one GPU, after WAITLOG prints "all done": control head groups for the per-token attention (56 --ctl, HotpotQA)
# for CTL models, then 20-document NQ generation (58) for LC models. Resumable; stops on the first failure.
#   G=0 WAITLOG=logs/token_reader_g0.log CTL="llama mistral" LC="mistral" nohup bash src/alce/run_ctl_longctx.sh > logs/ctl_lc_g0.log 2>&1 &
cd "$(dirname "$0")/../.."
PY=venv/bin/python; G=${G:?}; WAITLOG=${WAITLOG:?}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G
cfg() { case $1 in
  llama)   MID=meta-llama/Llama-3.1-8B-Instruct;   DT=float16;  RES=results/v4 ;;
  qwen)    MID=Qwen/Qwen2.5-7B-Instruct;           DT=bfloat16; RES=results/v4_qwen ;;
  mistral) MID=mistralai/Mistral-7B-Instruct-v0.3; DT=bfloat16; RES=results/v4_mistral ;;
  gemma)   MID=google/gemma-2-9b-it;               DT=bfloat16; RES=results/v4_gemma ;;
esac; }
until grep -qE "^all done|FAILED" $WAITLOG; do sleep 60; done
grep -q "^all done" $WAITLOG || { echo "FAILED: $WAITLOG"; exit 1; }
for T in $CTL; do
  cfg $T; SETS=hotpot9; [ $T = llama ] && SETS=hotpot10,hotpot9
  echo "== ctl $T $(date +%T)"
  CITE_MODEL_ID=$MID CITE_DTYPE=$DT V4_RES=$RES $PY src/alce/56_token_reader.py --tag $T --sets $SETS --ctl \
    > logs/token_ctl_$T.log 2>&1 || { echo "FAILED: ctl $T"; exit 1; }
done
for T in $LC; do
  cfg $T
  echo "== longctx $T $(date +%T)"
  CITE_MODEL_ID=$MID CITE_DTYPE=$DT V4_RES=$RES $PY src/alce/58_longctx.py --tag $T --files 20:0,20:9,20:19 --limit 1000 \
    > logs/longctx_$T.log 2>&1 || { echo "FAILED: longctx $T"; exit 1; }
done
echo "all done $(date)"

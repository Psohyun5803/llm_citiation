#!/bin/bash
# Reader -> mover route patching (53_route_patch.py) for one model on one GPU, started once that GPU's
# 9-source generation run (logs/mm9_<WAIT>.log) has finished. Resumable; stops on the first failure.
#   TAG=llama G=1 WAIT=qwen nohup bash src/alce/run_route.sh > logs/route_llama.log 2>&1 &
cd "$(dirname "$0")/../.."
PY=venv/bin/python; TAG=${TAG:?}; G=${G:?}; WAIT=${WAIT:?}
case $TAG in
  llama)   MID=meta-llama/Llama-3.1-8B-Instruct;   DT=float16;  RES=results/v4 ;;
  qwen)    MID=Qwen/Qwen2.5-7B-Instruct;           DT=bfloat16; RES=results/v4_qwen ;;
  mistral) MID=mistralai/Mistral-7B-Instruct-v0.3; DT=bfloat16; RES=results/v4_mistral ;;
  *) echo "unknown TAG $TAG"; exit 1 ;;
esac
until grep -qE "^all done|FAILED" logs/mm9_$WAIT.log; do sleep 120; done
grep -q "^all done" logs/mm9_$WAIT.log || { echo "FAILED: GPU $G run $WAIT did not finish"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G
export CITE_MODEL_ID=$MID CITE_DTYPE=$DT V4_RES=$RES LITM_OUT=results/litm9/$TAG
echo "===== route $TAG on GPU $G $(date)"
$PY src/alce/53_route_patch.py --tag $TAG > logs/route_${TAG}_run.log 2>&1 \
  || { echo "FAILED: route $TAG (logs/route_${TAG}_run.log) $(date)"; exit 1; }
$PY src/alce/53_route_patch.py --tag $TAG --summary > logs/route_${TAG}_summary.log 2>&1 \
  || { echo "FAILED: route summary $TAG $(date)"; exit 1; }
echo "all done $(date)"

#!/bin/bash
# Stage 2 of the route analysis: choose upstream head sets from rows.jsonl (selection half of the C rows), then
# patch them into the movers' queries (53_route_patch.py --stage up). Waits for WAITLOG to print "all done".
# Resumable; stops on the first failure.
#   TAG=llama G=1 WAITLOG=logs/route_qwen.log nohup bash src/alce/run_route_up.sh > logs/route_up_llama.log 2>&1 &
cd "$(dirname "$0")/../.."
PY=venv/bin/python; TAG=${TAG:?}; G=${G:?}; WAITLOG=${WAITLOG:?}
case $TAG in
  llama)   MID=meta-llama/Llama-3.1-8B-Instruct;   DT=float16;  RES=results/v4 ;;
  qwen)    MID=Qwen/Qwen2.5-7B-Instruct;           DT=bfloat16; RES=results/v4_qwen ;;
  mistral) MID=mistralai/Mistral-7B-Instruct-v0.3; DT=bfloat16; RES=results/v4_mistral ;;
  *) echo "unknown TAG $TAG"; exit 1 ;;
esac
until grep -qE "^all done|FAILED" $WAITLOG; do sleep 120; done
grep -q "^all done" $WAITLOG || { echo "FAILED: $WAITLOG did not finish"; exit 1; }
grep -q "^all done" logs/route_$TAG.log || { echo "FAILED: stage 1 route $TAG not done"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G
export CITE_MODEL_ID=$MID CITE_DTYPE=$DT V4_RES=$RES LITM_OUT=results/litm9/$TAG
echo "===== route up $TAG on GPU $G $(date)"
$PY src/alce/53_route_patch.py --tag $TAG --select > logs/route_up_${TAG}_select.log 2>&1 || { echo "FAILED: select $TAG"; exit 1; }
$PY src/alce/53_route_patch.py --tag $TAG --stage up > logs/route_up_${TAG}_run.log 2>&1 \
  || { echo "FAILED: route up $TAG (logs/route_up_${TAG}_run.log) $(date)"; exit 1; }
$PY src/alce/53_route_patch.py --tag $TAG --stage up --summary > logs/route_up_${TAG}_summary.log 2>&1 \
  || { echo "FAILED: route up summary $TAG $(date)"; exit 1; }
echo "all done $(date)"

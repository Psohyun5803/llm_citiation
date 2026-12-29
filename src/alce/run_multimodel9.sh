#!/bin/bash
# NQ (9 sources, gold first/5th/last) + HotpotQA multi-citation (9 paragraphs) for one model on one GPU.
# Resumable (both scripts skip rows already written); stops on the first failure.
#   TAG=qwen G=1 nohup bash src/alce/run_multimodel9.sh > logs/mm9_qwen.log 2>&1 &
cd "$(dirname "$0")/../.."
PY=venv/bin/python; TAG=${TAG:?}; G=${G:?}; NQ_LIMIT=${NQ_LIMIT:-1000}; HP_LIMIT=${HP_LIMIT:-1500}
case $TAG in
  llama)   MID=meta-llama/Llama-3.1-8B-Instruct;   DT=float16;  RES=results/v4 ;;
  qwen)    MID=Qwen/Qwen2.5-7B-Instruct;           DT=bfloat16; RES=results/v4_qwen ;;
  mistral) MID=mistralai/Mistral-7B-Instruct-v0.3; DT=bfloat16; RES=results/v4_mistral ;;
  gemma)   MID=google/gemma-2-9b-it;               DT=bfloat16; RES=results/v4_gemma ;;
  *) echo "unknown TAG $TAG"; exit 1 ;;
esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G
export CITE_MODEL_ID=$MID CITE_DTYPE=$DT V4_RES=$RES LITM_OUT=results/litm9/$TAG HOTPOT_OUT=results/hotpot9/$TAG HOTPOT_NDOC=9
echo "===== $TAG on GPU $G $(date)"
$PY src/alce/44_litm_steer.py --files 9:0,9:4,9:8 --limit $NQ_LIMIT > logs/mm9_${TAG}_nq.log 2>&1 \
  || { echo "FAILED: nq $TAG (logs/mm9_${TAG}_nq.log) $(date)"; exit 1; }
echo "  ok nq $(date +%T)"
$PY src/alce/46_hotpot_multicite.py --limit $HP_LIMIT > logs/mm9_${TAG}_hotpot.log 2>&1 \
  || { echo "FAILED: hotpot $TAG (logs/mm9_${TAG}_hotpot.log) $(date)"; exit 1; }
$PY src/alce/46_hotpot_multicite.py --summary > logs/mm9_${TAG}_hotpot_summary.log 2>&1 \
  || { echo "FAILED: hotpot summary $TAG $(date)"; exit 1; }
echo "all done $(date)"

#!/usr/bin/env bash
# Run the full PopQA citation pipeline for another model and check whether
# CORRECT / MIS / FAB are explained by the dominance of its critical heads.
# Same instances, prompt, decoding, judge and analysis as the Llama-3.1-8B-Instruct run.
#
#   MODEL_ID=Qwen/Qwen2.5-7B-Instruct TAG=qwen25_7b DEVICE=cuda:0 \
#     nohup bash src/popqa_pilot/run_model_pipeline.sh > logs_qwen25_7b.txt 2>&1 &
#
# Every step is resumable: rerunning skips finished work (generation, judge caches,
# existing result files). OPENAI_API_KEY is read from ./.env (never printed).
# Optional: STEP=<n> starts at step n (1 generate, 2 judge, 3 split, 4 phase1, 5 extract, 6 evaluate).
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL_ID=${MODEL_ID:?set MODEL_ID, e.g. Qwen/Qwen2.5-7B-Instruct}
TAG=${TAG:?set TAG, e.g. qwen25_7b}
DEVICE=${DEVICE:-cuda:0}
GEN_BATCH=${GEN_BATCH:-16}
STEP=${STEP:-1}
PY=${PY:-venv/bin/python}
D=data/popqa_${TAG}
R=results/${TAG}
mkdir -p "$D" "$R"
export CITE_MODEL_ID="$MODEL_ID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

INST=data/popqa_full/instances.jsonl
if [ ! -f "$INST" ]; then
  echo "[$(date)] unpacking $INST.gz"
  gunzip -k "$INST.gz"
fi
EXPECTED=$(wc -l < "$INST")

if [ "$STEP" -le 1 ]; then
  echo "[$(date)] 1. generate ($MODEL_ID, greedy, max 100 new tokens, raw prompt)"
  $PY src/popqa_pilot/04_generate_llama.py --instances "$INST" --out "$D/generations.jsonl" \
    --model-id "$MODEL_ID" --device "$DEVICE" --batch-size "$GEN_BATCH"
  N=$(wc -l < "$D/generations.jsonl")
  if [ "$N" -lt "$EXPECTED" ]; then echo "generation incomplete: $N / $EXPECTED rows -- rerun to resume"; exit 1; fi
fi

if [ "$STEP" -le 2 ]; then
  echo "[$(date)] 2. judge citations (gpt-4o-mini): 05b -> 05c, each twice (2nd pass retries API failures)"
  OPENAI_API_KEY=$($PY - <<'EOF'
for line in open(".env"):
    if "=" in line:
        n, v = line.split("=", 1)
        if n.strip().removeprefix("export ").strip() == "OPENAI_API_KEY":
            print(v.strip().strip('"').strip("'"))
            break
EOF
)
  export OPENAI_API_KEY
  [ -n "$OPENAI_API_KEY" ] || { echo "OPENAI_API_KEY not found in .env"; exit 1; }
  for pass in 1 2; do
    $PY src/popqa_pilot/05b_rejudge_citation.py --in "$D/generations.jsonl" --out "$D/outcomes_v2.jsonl" \
      --candidates data/popqa_full/aliases.jsonl --workers 16
  done
  for pass in 1 2; do
    $PY src/popqa_pilot/05c_split_misattribution.py --in "$D/outcomes_v2.jsonl" --out "$D/outcomes_v3.jsonl" --workers 16
  done
fi

if [ "$STEP" -le 3 ]; then
  echo "[$(date)] 3. analysis split (CORRECT/MIS/FAB with an answer citation in 1..3)"
  $PY src/popqa_pilot/make_analysis_split.py --outcomes "$D/outcomes_v3.jsonl" --out-prefix "$D/outcomes_v3_analysis"
fi

if [ "$STEP" -le 4 ] && [ ! -f "$R/phase1_critical_heads.json" ]; then
  echo "[$(date)] 4. Phase 1: zero-ablation TV of every head (120 train instances)"
  $PY src/popqa_pilot/06_phase1_critical_heads.py --generations "$D/outcomes_v3_analysis_train.jsonl" \
    --out "$R/phase1_critical_heads.json" --heatmap "$R/phase1_critical_heads_heatmap.png" \
    --model-id "$MODEL_ID" --n 120 --device "$DEVICE"
fi

if [ "$STEP" -le 5 ]; then
  for s in test train; do
    if [ ! -f "$R/attn_$s.npz" ]; then
      echo "[$(date)] 5. extract source attention of every head at the citation position ($s)"
      $PY src/popqa_pilot/14_extract_source_attention.py --generations "$D/outcomes_v3_analysis_$s.jsonl" \
        --out "$R/attn_$s.npz" --n-correct -1 --device "$DEVICE"
    fi
  done
fi

echo "[$(date)] 6. dominance evaluation"
$PY src/popqa_pilot/dominance_eval.py --phase1 "$R/phase1_critical_heads.json" \
  --train "$R/attn_train.npz" --test "$R/attn_test.npz" --out "$R/dominance_eval.json" | tee "$R/dominance_eval.log"
echo "[$(date)] all done -> $R/dominance_eval.log"

#!/usr/bin/env bash
# Wait for the full-data generation (04) to finish, then run the citation judges
# (05b -> 05c) on it. OPENAI_API_KEY is read from ./.env (never printed).
#
#   nohup bash src/popqa_pilot/run_judge_after_generation.sh > data/popqa_full/judge_citation.log 2>&1 &
#
# Safe to rerun: 05b/05c cache every judged row, so a rerun only calls the API
# for rows not judged yet.
set -u
cd "$(dirname "$0")/../.."
D=data/popqa_full
EXPECTED=$(wc -l < $D/instances.jsonl)

OPENAI_API_KEY=$(venv/bin/python - <<'EOF'
for line in open(".env"):
    if "=" in line:
        n, v = line.split("=", 1)
        if n.strip().removeprefix("export ").strip() == "OPENAI_API_KEY":
            print(v.strip().strip('"').strip("'"))
            break
EOF
)
export OPENAI_API_KEY
if [ -z "$OPENAI_API_KEY" ]; then
  echo "OPENAI_API_KEY not found in .env"; exit 1
fi

echo "[$(date)] waiting for generation to finish..."
while pgrep -f "^[^ ]*python[^ ]* src/popqa_pilot/04_generate_llama.py --instances $D/instances.jsonl" > /dev/null; do
  sleep 60
done

N=$(wc -l < $D/llama_generations.jsonl)
echo "[$(date)] generation process gone: $N / $EXPECTED rows"
if [ "$N" -lt "$EXPECTED" ]; then
  echo "Generation is incomplete (crashed or stopped) -- NOT running the judge on partial data."
  exit 1
fi

# each judge twice: the 2nd pass only retries rows whose API calls failed in the 1st
for pass in 1 2; do
  echo "[$(date)] 05b pass $pass"
  venv/bin/python src/popqa_pilot/05b_rejudge_citation.py \
    --in $D/llama_generations.jsonl --out $D/llama_outcomes_v2.jsonl \
    --candidates $D/candidates.jsonl --workers 16 || exit 1
done
for pass in 1 2; do
  echo "[$(date)] 05c pass $pass"
  venv/bin/python src/popqa_pilot/05c_split_misattribution.py \
    --in $D/llama_outcomes_v2.jsonl --out $D/llama_outcomes_v3.jsonl --workers 16 || exit 1
done
echo "[$(date)] all done -> $D/llama_outcomes_v3.jsonl"

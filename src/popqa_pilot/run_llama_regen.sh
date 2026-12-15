#!/usr/bin/env bash
# Regenerate Llama answers with interventions active during generation, judge them with the
# unchanged gpt-4o-mini judge (05b -> 05c), and summarise. Needs 37 prep outputs
# (results/llama31_8b_fixed/interventions/{head_sets.json,steer_vectors.npz}).
#
#   DEVICE=cuda:1 nohup bash src/popqa_pilot/run_llama_regen.sh > logs_llama_regen.txt 2>&1 &
#   CONDS="base amp_crit_a1 ..." overrides the conditions (37 naming). Resumable.
set -euo pipefail
cd "$(dirname "$0")/../.."
DEVICE=${DEVICE:-cuda:0}
PY=${PY:-venv/bin/python}
OUT=results/llama31_8b_fixed/regen
CONDS=${CONDS:-"base amp_crit_a1 amp_crit_a2 amp_random0_a2 sup_fab_heads_b1 steer_fab_mid_a1 steer_err_mid_a1"}
mkdir -p "$OUT"
[ -f data/llama_reference/llama_outcomes_v3_analysis_test.jsonl ] || gunzip -k data/llama_reference/llama_outcomes_v3_analysis_test.jsonl.gz

echo "[$(date)] 1. regenerate on $DEVICE: $CONDS"
$PY src/popqa_pilot/39_regen_intervention.py --device "$DEVICE" --out-dir "$OUT" --conds $CONDS

echo "[$(date)] 2. judge (gpt-4o-mini): 05b -> 05c per condition, each twice (2nd pass retries API failures)"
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
for c in $CONDS; do
  for pass in 1 2; do
    $PY src/popqa_pilot/05b_rejudge_citation.py --in "$OUT/gen_$c.jsonl" --out "$OUT/outcomes_v2_$c.jsonl" \
      --candidates data/popqa_full/aliases.jsonl --workers 16
  done
  for pass in 1 2; do
    $PY src/popqa_pilot/05c_split_misattribution.py --in "$OUT/outcomes_v2_$c.jsonl" --out "$OUT/outcomes_v3_$c.jsonl" --workers 16
  done
done

echo "[$(date)] 3. analyze"
$PY src/popqa_pilot/40_analyze_regen.py --out-dir "$OUT"
echo "[$(date)] done -> $OUT/summary.log"

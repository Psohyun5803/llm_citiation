# Running the citation pipeline on another model (e.g. Qwen)

Goal: generate PopQA citation outputs with another model and check whether
CORRECT / MISATTRIBUTION / FABRICATION are explained by the **dominance** of that
model's critical heads, exactly as was done for Llama-3.1-8B-Instruct.

Everything is identical to the Llama run except the model:
same 59,766 instances (3 sources, evidence at [1]/[2]/[3], easy/hard distractors),
same raw prompt (no chat template), greedy decoding, max 100 new tokens,
same gpt-4o-mini judge (05b -> 05c), same question-level train/test split.

## Setup
```bash
# from the transfer archive (or: git clone ... && git checkout qwen-pipeline)
mkdir -p llm_citation && tar -xzf llm_citation_qwen.tar.gz -C llm_citation && cd llm_citation
python3 -m venv venv && venv/bin/pip install -r requirements.txt
# HF access to the model, and an OpenAI key for the judge:
echo 'OPENAI_API_KEY=sk-...' > .env          # read by the pipeline, never printed
```
`data/popqa_full/instances.jsonl.gz` is unpacked automatically.
`data/popqa_full/aliases.jsonl` (answer aliases) and `instance_meta.jsonl` (distractor type)
are small helper files derived from the 143 MB candidates file, which is not in git.

## Run
```bash
MODEL_ID=Qwen/Qwen2.5-7B-Instruct TAG=qwen25_7b DEVICE=cuda:0 \
  nohup bash src/popqa_pilot/run_model_pipeline.sh > logs_qwen25_7b.txt 2>&1 &
```
Steps (all resumable; rerun the same command after an interruption,
or `STEP=n` to start from step n):

| step | script | output | rough cost |
|---|---|---|---|
| 1 generate | `04_generate_llama.py` | `data/popqa_<TAG>/generations.jsonl` | GPU, ~10-15 h for 59,766 (batch 16) |
| 2 judge | `05b_rejudge_citation.py`, `05c_split_misattribution.py` | `outcomes_v2.jsonl`, `outcomes_v3.jsonl` | gpt-4o-mini, a few USD |
| 3 split | `make_analysis_split.py` | `outcomes_v3_analysis_{train,test}.jsonl` | seconds |
| 4 Phase 1 | `06_phase1_critical_heads.py` (zero-ablation TV, 120 train instances) | `results/<TAG>/phase1_critical_heads.json` | GPU, ~3-5 h |
| 5 extract | `14_extract_source_attention.py` (all heads, citation position) | `results/<TAG>/attn_{train,test}.npz` | GPU, ~1 h |
| 6 evaluate | `dominance_eval.py` | `results/<TAG>/dominance_eval.{json,log}` | seconds |

Generation can be split across GPUs: run step 1 manually with
`--num-shards K --shard-index i` (one process per GPU, same `--out`), then `STEP=2`.

## Model notes
- The model is selected by `MODEL_ID` (exported as `CITE_MODEL_ID` for the
  TransformerLens scripts). TransformerLens 3.9.0 supports `Qwen/Qwen2.5-7B-Instruct`
  and `Qwen/Qwen3-8B`.
- dtype: Qwen runs in bf16 (fp16 overflows); Llama results were fp16. Override with `CITE_DTYPE`.
- Layer/head counts are read from the model (Qwen2.5-7B: 28 x 28), so head names like
  L13H18 are model-specific.

## What to report back
`results/<TAG>/dominance_eval.log` contains:
- critical heads = TV top-15 heads with source-tracking accuracy >= 0.7 on train CORRECT
- dominance medians per class (train / test)
- TEST AUCs with 95% CIs: error vs CORRECT, MIS vs CORRECT, FAB vs CORRECT, FAB vs MIS,
  and the same for the output-margin baseline, plus their paired difference
- 3-class confusion (cuts = midpoints of train class medians)
- binary error detection at train quantiles and the citation precision after abstaining

Llama-3.1-8B-Instruct reference (test): critical heads L13H18, L17H24, L13H1;
dominance medians CORRECT +0.57 / MIS -0.24 / FAB +0.19;
AUC error vs C 0.889, MIS vs C 0.912, FAB vs C 0.789, FAB vs MIS 0.719;
output margin error vs C 0.835 (difference +0.053 [+0.020, +0.089]).

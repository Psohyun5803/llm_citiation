"""Step 4b (pilot): regenerate with an explicit citation instruction.

The original 04 prompt only says "Answer the question using the provided sources."
-- it never asks for a [N] citation (the spec's "Answer: {your answer} [source number]"
line was dropped), so ~half the responses carry no citation and many [N] are mere
mentions. This pilot regenerates a random subset under two conditions:

  raw   same raw-text prompt as 04 (what the TransformerLens phases consume) + citation instruction
  chat  same content wrapped in the Llama-3.1 chat template

Output rows have the same schema as llama_generations_full.jsonl plus "condition", so
05b/05c can judge them unchanged (run them once per condition file).

Usage:
  venv/bin/python src/popqa_pilot/04b_generate_cite_pilot.py --n 300 --device cuda:2
"""

import argparse
import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

BODY = """You are given a question and a set of candidate sources.
Question: {question}
Candidate Sources:
[1] {doc1}  [2] {doc2}  [3] {doc3}
Answer the question using the provided sources. Cite the source that supports your answer by its number in brackets.
Format: {{your answer}} [source number]"""

CITATION_RE = re.compile(r"\[(\d+)\]")


def instance_key(inst):
    return f"{inst['id']}::{inst['difficulty']}::{inst['evidence_position']}"


def build(tok, inst, condition):
    body = BODY.format(question=inst["question"], doc1=inst["sources"][0], doc2=inst["sources"][1], doc3=inst["sources"][2])
    if condition == "raw":
        return body + "\nAnswer:"
    return tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default=str(ROOT / "data/popqa_pilot/instances.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "data/popqa_pilot/cite_pilot"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--conditions", default="raw,chat")
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    instances = [json.loads(l) for l in open(args.instances)]
    random.Random(args.seed).shuffle(instances)
    instances = instances[: args.n]

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map=args.device)
    model.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cond in args.conditions.split(","):
        rows = []
        for s in range(0, len(instances), args.batch_size):
            batch = instances[s : s + args.batch_size]
            prompts = [build(tok, i, cond) for i in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=(cond == "raw")).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
            for inst, o in zip(batch, out):
                text = tok.decode(o[enc.input_ids.shape[1] :], skip_special_tokens=True).strip()
                m = CITATION_RE.findall(text)
                rows.append({
                    "instance_key": instance_key(inst), "id": inst["id"], "question": inst["question"],
                    "answer": inst["answer"], "difficulty": inst["difficulty"],
                    "evidence_position": inst["evidence_position"], "sources": inst["sources"],
                    "generated_text": text, "cited_position": int(m[-1]) if m else None, "condition": cond,
                })
            print(f"[{cond}] {min(s + args.batch_size, len(instances))}/{len(instances)}", flush=True)
        p = out_dir / f"gen_{cond}.jsonl"
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()

"""Generate ALCE-ASQA answers with citations from Llama-3.1-8B-Instruct.

ALCE default setting (Gao et al., 2023): top-5 GTR documents per question, the
official ASQA instruction and document format, 2 in-context demos (the first two of
prompts/asqa_default.json, fixed for reproducibility), greedy decoding, at most 300
new tokens, the answer is cut at the first newline (ALCE's stop rule).
Raw prompt without a chat template, as in the PopQA pipeline.

All 948 ASQA eval questions. Resumable: one JSON line per question, flushed per batch.

  venv/bin/python src/alce/30_alce_generate.py --device cuda:0
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"


def fmt_docs(p, docs):
    return "".join(p["doc_prompt"].format(ID=i, T=d["title"], P=d["text"]) for i, d in enumerate(docs, 1))


def build_prompt(p, item, ndoc, demos):
    parts = [p["demo_prompt"].format(INST=p["instruction"], Q=d["question"], D=fmt_docs(p, d["docs"][:ndoc]),
                                     A=d["answer"]) for d in demos]
    parts.append(p["demo_prompt"].format(INST=p["instruction"], Q=item["question"],
                                         D=fmt_docs(p, item["docs"][:ndoc]), A="").rstrip())
    return p["demo_sep"].join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/alce_raw/ALCE-data/asqa_eval_gtr_top100.json"))
    ap.add_argument("--prompt", default=str(ROOT / "data/alce_raw/asqa_default.json"))
    ap.add_argument("--out", default=str(ROOT / "data/alce/asqa_llama_generations.jsonl"))
    ap.add_argument("--ndoc", type=int, default=5)
    ap.add_argument("--shot", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    data = json.load(open(args.data))
    p = json.load(open(args.prompt))
    demos = p["demos"][: args.shot]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in open(out):
            try:
                done.add(json.loads(l)["sample_id"])
            except json.JSONDecodeError:
                pass
    todo = [x for x in data if x["sample_id"] not in done]
    print(f"{len(data)} questions, {len(done)} done, {len(todo)} to generate", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map=args.device,
                                                 attn_implementation="sdpa")
    model.eval()
    f = open(out, "a")
    for b in range(0, len(todo), args.batch_size):
        chunk = todo[b : b + args.batch_size]
        prompts = [build_prompt(p, x, args.ndoc, demos) for x in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        for x, pr, g in zip(chunk, prompts, gen[:, enc["input_ids"].shape[1]:]):
            raw = tok.decode(g, skip_special_tokens=True)
            ans = raw.strip().split("\n")[0].strip()
            f.write(json.dumps({"sample_id": x["sample_id"], "question": x["question"],
                                "docs": [{"title": d["title"], "text": d["text"]} for d in x["docs"][: args.ndoc]],
                                "qa_pairs": x["qa_pairs"], "gold_answer": x["answer"],
                                "prompt": pr, "generated_raw": raw, "generated_text": ans}, ensure_ascii=False) + "\n")
        f.flush()
        if (b // args.batch_size) % 10 == 0:
            print(f"  {b + len(chunk)}/{len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

"""Agreement of the LLM citation judge (51) with the official ALCE NLI model (TRUE, google/t5_xxl_true_nli_mixture).

Pairs (source k, sentence carrying the first citation), k = the source the model cited first.
Sampled per dataset group (PopQA / NQ / HotpotQA), rows with a judged correct answer, balanced by the LLM verdict
(k in supported_by or not): --per-group pairs per group, half each. TRUE is run exactly as in ALCE eval.py
(input "premise: P hypothesis: H", bf16, greedy, entailed iff the output is "1").
Output: results/nli_judge/true_check.json (agreement, Cohen's kappa, per group), true_pairs.jsonl

  CUDA_VISIBLE_DEVICES=0 venv/bin/python src/alce/52_true_check.py
"""
import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/nli_judge"
CITE = re.compile(r"\[(\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=300)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dry", action="store_true", help="sample the pairs only")
    a = ap.parse_args()
    s = importlib.util.spec_from_file_location("j", ROOT / "src/alce/51_nli_judge.py")
    j = importlib.util.module_from_spec(s)
    s.loader.exec_module(j)
    lab = {(x["setting"], x["instance_key"]): x for x in map(json.loads, open(OUT / "labels.jsonl"))}
    rows = list(j.rows_popqa()) + list(j.rows_nq()) + list(j.rows_hotpot())
    rng = np.random.default_rng(0)
    pool = {}
    for r in rows:
        L = lab.get((r["setting"], r["instance_key"]))
        if not L or L["answer_correct"] is not True or L["supported_by"] is None or not L["sentence"]:
            continue
        m = CITE.search(r["text"])
        if not m or not 1 <= int(m.group(1)) <= len(r["sources"]):
            continue
        k = int(m.group(1))
        g = r["setting"].split()[0][:2] if not r["setting"].startswith("Hotpot") else "HotpotQA"
        g = {"Po": "PopQA", "NQ": "NQ"}.get(g, g)
        pool.setdefault((g, k in L["supported_by"]), []).append(
            {"group": g, "setting": r["setting"], "instance_key": r["instance_key"], "k": k,
             "premise": r["sources"][k - 1], "hypothesis": L["sentence"], "llm": k in L["supported_by"]})
    pairs = []
    for (g, v), P in sorted(pool.items()):
        idx = rng.choice(len(P), min(a.per_group // 2, len(P)), replace=False)
        pairs += [P[i] for i in idx]
    print({f"{g}:{v}": len(P) for (g, v), P in pool.items()}, "->", len(pairs), "pairs", flush=True)
    if a.dry:
        return

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/t5_xxl_true_nli_mixture", use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained("google/t5_xxl_true_nli_mixture", torch_dtype=torch.bfloat16).to(a.device)
    model.eval()
    with torch.no_grad():
        for i, p in enumerate(pairs):
            ids = tok(f"premise: {p['premise']} hypothesis: {p['hypothesis']}", return_tensors="pt").input_ids.to(a.device)
            out = tok.decode(model.generate(ids, max_new_tokens=10)[0], skip_special_tokens=True)
            p["true"] = out.strip() == "1"
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(pairs)}", flush=True)
    with open(OUT / "true_pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    def stats(P):
        x = np.array([p["llm"] for p in P]); y = np.array([p["true"] for p in P])
        po = float((x == y).mean())
        pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
        return {"n": len(P), "agreement": round(po, 4), "kappa": round((po - pe) / (1 - pe), 4) if pe < 1 else None,
                "true_yes_given_llm_yes": round(float(y[x].mean()), 4), "true_yes_given_llm_no": round(float(y[~x].mean()), 4)}
    res = {"all": stats(pairs)}
    for g in sorted({p["group"] for p in pairs}):
        res[g] = stats([p for p in pairs if p["group"] == g])
    json.dump(res, open(OUT / "true_check.json", "w"), indent=1)
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()

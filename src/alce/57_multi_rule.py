"""A citation-SET rule from per-token source attention (56_token_reader.py), offline.

Score of source k for a response = an aggregate, over response tokens, of a head group's share on k:
  ans_mean / ans_max   mean / max over the answer tokens (before the first citation bracket)
  cite                 the share when the first citation number is predicted (the bracket rule's signal)
Set rules (relative threshold delta, scale-free):
  union   the model's own citations + every k with score[k] >= e^-delta * max_k score
  pure    only { k : score[k] >= e^-delta * max_k score }   (ignores the model's citations)
Everything (group, aggregate, mode, delta) is chosen ONCE on HotpotQA10 Llama by mean support F1 and applied
unchanged to HotpotQA9 of all four models (Llama 9 shares the questions with the fit set; Qwen / Mistral / Gemma
do not share the model) and to NQ9 (support = the LLM judge's supported_by list).
Reference points: the model's citations (base), the first-bracket add rule (55_add_rule.py),
TRUE union (base + every source TRUE entails alone; 54_nli_rerank.py scores, 9-source sets only).

  venv/bin/python src/alce/57_multi_rule.py      -> results/figures/multi_rule.json
"""
import glob
import json
import re
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
TR = ROOT / "results/token_reader"
MODELS = {"llama": "Llama", "qwen": "Qwen", "mistral": "Mistral", "gemma": "Gemma"}
GROUPS = ("CITE3", "PRE3", "STEER10")
AGGS = ("ans_mean", "ans_max", "cite")
MODES = ("union", "pure")
GRID = np.round(np.arange(0.0, 3.01, 0.1), 2)
DIG = re.compile(r"^\s*\d+\s*$")


def load_hotpot(tag, nd):
    d = ROOT / ("results/hotpot_multicite" if nd == 10 else f"results/hotpot9/{tag}")
    base = {}
    for f in glob.glob(str(d / "hotpot_multi.*.jsonl")):
        for l in open(f):
            x = json.loads(l)
            b = x["resp"]["base"]
            if b["answer_correct"] and b["cited"]:
                base[x["instance_key"]] = {"sup": set(x["support_positions"]), "cited": set(b["cited"]),
                                           "setting": f"HotpotQA{nd} {MODELS[tag]}",
                                           "tsetting": f"HotpotQA{nd} {MODELS[tag]}"}
    return join(TR / tag / f"hotpot{nd}.jsonl", base)


def load_nq(tag):
    lab = {(j["setting"], j["instance_key"]): j for j in map(json.loads, open(ROOT / "results/nli_judge/labels_mm9.jsonl"))}
    base = {}
    for g, pos in ((0, "first"), (4, "middle"), (8, "last")):
        for f in glob.glob(str(ROOT / f"results/litm9/{tag}/nq9g{g}.*.jsonl")):
            for l in open(f):
                x = json.loads(l)
                j = lab.get((f"NQ9 {pos} {MODELS[tag]}", x["instance_key"]))
                c = x["label"]["base"]["cited"]
                if not j or j["answer_correct"] is not True or not j["supported_by"] or c is None or not 1 <= c <= 9:
                    continue
                base[x["instance_key"]] = {"sup": set(j["supported_by"]), "cited": {c}, "setting": f"NQ9 {MODELS[tag]}",
                                         "tsetting": f"NQ9 {pos} {MODELS[tag]}"}
    out = []
    for g in (0, 4, 8):
        out += join(TR / tag / f"nq9g{g}.jsonl", base)
    return out


def join(path, base):
    rows = []
    if not path.exists():
        return rows
    for l in open(path):
        t = json.loads(l)
        b = base.get(t["instance_key"])
        if b is None or "skip" in t:
            continue
        toks = t["tokens"]
        fb = next((i for i, s in enumerate(toks) if "[" in s), None)
        if fb is None or fb == 0:
            continue
        # the row predicting the first citation number: the token after '[' if '[' is alone, else '[' itself
        ci = fb + 1 if toks[fb].strip().endswith("[") and fb + 1 < len(toks) else fb
        feats = {}
        for g in GROUPS:
            M = np.array(t[g])
            A = M[:fb]
            feats[g] = {"ans_mean": A.mean(0), "ans_max": A.max(0), "cite": M[ci]}
        rows.append({**b, "key": t["instance_key"], "f": feats})
    return rows


def choose(r, g, agg, mode, delta):
    s = r["f"][g][agg]
    thr = s.max() * np.exp(-delta)
    S = {k + 1 for k in range(len(s)) if s[k] >= thr}
    return (r["cited"] | S) if mode == "union" else S


def prf(S, sup):
    tp = len(S & sup)
    p = tp / len(S) if S else 0.0
    rc = tp / len(sup)
    return p, rc, (2 * p * rc / (p + rc) if tp else 0.0), float(sup <= S), len(S)


def evaluate(rows, fn):
    return np.array([prf(fn(r), r["sup"]) for r in rows])


def main():
    rng = np.random.default_rng(0)
    fit = load_hotpot("llama", 10)
    print(f"fit set HotpotQA10 Llama: {len(fit)} rows")
    best, scores = None, []
    for g, agg, mode, d in product(GROUPS, AGGS, MODES, GRID):
        f1 = evaluate(fit, lambda r: choose(r, g, agg, mode, d))[:, 2].mean()
        scores.append(((g, agg, mode, float(d)), float(f1)))
        if best is None or f1 > best[1]:
            best = ((g, agg, mode, float(d)), float(f1))
    base_fit = evaluate(fit, lambda r: r["cited"])[:, 2].mean()
    print(f"base F1 {base_fit:.4f}; best {best}")
    for g, agg, mode in product(GROUPS, AGGS, MODES):
        v = max((s for c, s in scores if c[:3] == (g, agg, mode)))
        print(f"   {g:8s} {agg:9s} {mode:6s} best F1 {v:.4f}")
    g, agg, mode, d = best[0]

    sc = {}
    for p in glob.glob(str(ROOT / "results/nli_rerank/true_scores.*.jsonl")):
        for l in open(p):
            j = json.loads(l)
            sc[(j["setting"], j["key"])] = j

    def ci(v):
        idx = rng.integers(0, len(v), (2000, len(v)))
        mm = v[idx].mean(1)
        return [round(float(v.mean()), 4), round(float(np.quantile(mm, .025)), 4), round(float(np.quantile(mm, .975)), 4)]

    def perm(x):
        s = rng.choice([-1, 1], (10000, len(x)))
        return float((np.abs((s * x).mean(1)) >= abs(x.mean()) - 1e-12).mean())

    res = {"chosen": {"group": g, "agg": agg, "mode": mode, "delta": d}, "fit_f1": best[1], "settings": {}}
    tests = [("HotpotQA10 Llama (fit)", fit)] + [(f"HotpotQA9 {MODELS[t]}", load_hotpot(t, 9)) for t in MODELS] \
        + [(f"NQ9 {MODELS[t]}", load_nq(t)) for t in MODELS]
    for name, rows in tests:
        if not rows:
            print(f"\n== {name}: no rows yet")
            continue
        meths = {"base": lambda r: r["cited"],
                 "rule": lambda r: choose(r, g, agg, mode, d),
                 "add@cite (55)": lambda r: r["cited"] | {k + 1 for k, v in enumerate(r["f"]["CITE3"]["cite"])
                                                           if v >= 1.22 * max(r["f"]["CITE3"]["cite"][c - 1] for c in r["cited"] if 1 <= c <= len(v))}}
        cov = np.mean([(r["tsetting"], r["key"]) in sc for r in rows])
        if cov > 0.5:   # TRUE scores exist for the 9-source sets (rows without a score keep the model's citations)
            meths["TRUE union"] = lambda r: r["cited"] | {k + 1 for k, e in enumerate(sc.get((r["tsetting"], r["key"]), {"ent": []})["ent"]) if e}
        E = {m: evaluate(rows, fn) for m, fn in meths.items()}
        o = {"n": len(rows)}
        print(f"\n== {name}  n {len(rows)}")
        print(f"   {'method':14s} {'prec':>6s} {'recall':>6s} {'F1':>6s} {'all_sup':>7s} {'n_cit':>6s}   F1 - base [CI] p")
        for m, M in E.items():
            dd = M[:, 2] - E["base"][:, 2]
            o[m] = {"precision": round(float(M[:, 0].mean()), 4), "recall": round(float(M[:, 1].mean()), 4),
                    "f1": round(float(M[:, 2].mean()), 4), "all_support_cited": round(float(M[:, 3].mean()), 4),
                    "n_cited": round(float(M[:, 4].mean()), 3)}
            ext = ""
            if m != "base":
                o[m]["f1_minus_base"], o[m]["p"] = ci(dd), perm(dd)
                ext = f"   {dd.mean():+.4f} [{o[m]['f1_minus_base'][1]:+.4f},{o[m]['f1_minus_base'][2]:+.4f}] p={o[m]['p']:.4f}"
            print(f"   {m:14s} {M[:, 0].mean():6.3f} {M[:, 1].mean():6.3f} {M[:, 2].mean():6.3f} {M[:, 3].mean():7.3f} {M[:, 4].mean():6.2f}{ext}")
        res["settings"][name] = o
    json.dump(res, open(ROOT / "results/figures/multi_rule.json", "w"), indent=1)


if __name__ == "__main__":
    main()

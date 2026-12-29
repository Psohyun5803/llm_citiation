"""Extending the reader rule from 'replace' to 'add' on HotpotQA (two supporting paragraphs), offline (no GPU).

The base response's citation set C is completed with every source k not in C whose reader share at the first
citation bracket is close to that of the first cited source m:   log(share[k] / share[m]) >= -delta.
delta is fit once, on the Llama 10-paragraph run (results/hotpot_multicite, maximising mean support F1), and applied
unchanged to the 9-paragraph runs of all four models (results/hotpot9/<model>). Variants:
  add          base set + added sources
  replace      first citation replaced by the reader rule (tau = 0.7, as 50_universal_gate.py), set otherwise kept
  replace+add  both
  top2         the reader's two highest sources, whatever the model cited (no model citation used; a reference point)
Metrics per row against the two supporting paragraphs: precision, recall, F1, both cited, number cited.
Rows: base answer correct (string rule, as 46/47) and at least one citation event.

  venv/bin/python src/alce/55_add_rule.py      -> results/figures/add_rule.json
"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
EPS = 1e-4
TAU = 0.7
SETS = {"HotpotQA10 Llama (fit)": "results/hotpot_multicite"} | {
    f"HotpotQA9 {m.capitalize()}": f"results/hotpot9/{m}" for m in ("llama", "qwen", "mistral", "gemma")}


def load(d):
    out = []
    for f in sorted(glob.glob(str(ROOT / d / "hotpot_multi.*.jsonl"))):
        for l in open(f):
            x = json.loads(l)
            b = x["resp"]["base"]
            if not b["answer_correct"] or not b.get("events") or not b["cited"]:
                continue
            e = b["events"][0]
            m = e["next"]
            if m is None or not 1 <= m <= len(e["share"]):
                continue
            out.append({"key": x["instance_key"], "type": x["type"], "sup": set(x["support_positions"]),
                        "ev": x["evidence_position"], "cited": [c for c in b["cited"] if 1 <= c <= len(e["share"])],
                        "m": m, "t": e["reader_target"], "share": np.array(e["share"])})
    return out


def metrics(S, sup):
    S = set(S)
    tp = len(S & sup)
    p = tp / len(S) if S else 0.0
    r = tp / len(sup)
    return p, r, (2 * p * r / (p + r) if tp else 0.0), float(sup <= S), len(S)


def apply(x, meth, delta):
    s, m, C = x["share"], x["m"], list(x["cited"])
    if meth == "base":
        return C
    if meth in ("replace", "replace+add"):
        if np.log((s[x["t"] - 1] + EPS) / (s[m - 1] + EPS)) >= TAU:
            C = [x["t"] if c == m else c for c in C]
            m = x["t"]
    if meth in ("add", "replace+add"):
        ref = s[m - 1]
        C = C + [k for k in range(1, len(s) + 1) if k not in C and np.log((s[k - 1] + EPS) / (ref + EPS)) >= -delta]
    if meth == "top2":
        C = [int(k) + 1 for k in np.argsort(-s)[:2]]
    return C


def table(R, delta, meths):
    return {meth: np.array([metrics(apply(x, meth, delta), x["sup"]) for x in R]) for meth in meths}


def main():
    rng = np.random.default_rng(0)
    data = {k: load(v) for k, v in SETS.items()}
    fit = data["HotpotQA10 Llama (fit)"]
    grid = np.round(np.arange(-2.0, 3.01, 0.1), 2)
    f1 = [table(fit, d, ["add"])["add"][:, 2].mean() for d in grid]
    delta = float(grid[int(np.argmax(f1))])
    print(f"delta fit on HotpotQA10 Llama = {delta}  (add a source whose reader share >= {np.exp(-delta):.2f} x the first cited one)")
    print("  F1 by delta on the fit set: " + " ".join(f"{d:.1f}:{v:.3f}" for d, v in zip(grid[::5], f1[::5])))

    def ci(v):
        idx = rng.integers(0, len(v), (2000, len(v)))
        mm = v[idx].mean(1)
        return [round(float(v.mean()), 4), round(float(np.quantile(mm, .025)), 4), round(float(np.quantile(mm, .975)), 4)]

    def perm(d):
        s = rng.choice([-1, 1], (10000, len(d)))
        return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())

    meths = ["base", "add", "replace", "replace+add", "top2"]
    res = {"delta": delta, "tau": TAU, "settings": {}}
    for name, R in data.items():
        T = table(R, delta, meths)
        o = {"n": len(R)}
        print(f"\n== {name}  n {len(R)}")
        print(f"   {'method':12s} {'prec':>6s} {'recall':>6s} {'F1':>6s} {'both':>6s} {'n_cit':>6s}   F1 - base [CI] p")
        for meth in meths:
            M = T[meth]
            d = M[:, 2] - T["base"][:, 2]
            o[meth] = {"precision": round(float(M[:, 0].mean()), 4), "recall": round(float(M[:, 1].mean()), 4),
                       "f1": round(float(M[:, 2].mean()), 4), "both_cited": round(float(M[:, 3].mean()), 4),
                       "n_cited": round(float(M[:, 4].mean()), 3)}
            if meth != "base":
                o[meth].update({"f1_minus_base": ci(d), "p": perm(d),
                                "both_minus_base": ci(M[:, 3] - T["base"][:, 3]),
                                "rows_changed": round(float(np.mean([set(apply(x, meth, delta)) != set(x["cited"]) for x in R])), 4)})
            extra = f"   {d.mean():+.4f} [{o[meth]['f1_minus_base'][1]:+.4f},{o[meth]['f1_minus_base'][2]:+.4f}] p={o[meth]['p']:.4f}  changed {o[meth]['rows_changed']:.3f}" if meth != "base" else ""
            print(f"   {meth:12s} {M[:, 0].mean():6.3f} {M[:, 1].mean():6.3f} {M[:, 2].mean():6.3f} {M[:, 3].mean():6.3f} {M[:, 4].mean():6.2f}{extra}")
        # by question type (bridge / comparison), add only
        for ty in ("bridge", "comparison"):
            idx = np.array([x["type"] == ty for x in R])
            if idx.any():
                d = T["add"][idx, 2] - T["base"][idx, 2]
                o[f"add_{ty}"] = {"n": int(idx.sum()), "f1_minus_base": ci(d)}
                print(f"   add on {ty:10s} n {idx.sum():4d}  F1 {T['base'][idx, 2].mean():.3f} -> {T['add'][idx, 2].mean():.3f}  ({d.mean():+.4f})")
        res["settings"][name] = o
    json.dump(res, open(ROOT / "results/figures/add_rule.json", "w"), indent=1)


if __name__ == "__main__":
    main()

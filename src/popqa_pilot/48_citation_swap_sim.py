"""Offline simulation: fix a flagged citation by switching it to the source the
critical heads attend to (no regeneration, no new forward pass).

For each TEST row (model reproduces the cited digit, as in dominance_eval.py):
  D      = critical-head dominance of the cited source (dominance_eval.py)
  target = argmax over non-cited sources of the critical heads' mean source share
Policies, all thresholds from TRAIN only:
  abstain(tau)        D < tau -> drop the citation
  swap(tau)           D < tau -> cite `target` instead
  hybrid(lo, hi)      D < lo -> swap, lo <= D < hi -> abstain   (3-class cuts)
Whether the new citation is correct: a source supports the answer if it is in the
judge's supported_by (05c / judge_v3, available for all MIS/FAB and some CORRECT rows);
otherwise {cited, evidence passage} is assumed to be the support set (CORRECT rows:
cited supports by definition; the gold evidence passage contains the answer).
FAB rows have no supporting source, so a swap never fixes them.
Citation precision = correct citations / rows that keep a citation.

  venv/bin/python src/popqa_pilot/48_citation_swap_sim.py --model-dir results/llama31_8b_fixed \
      --outcomes data/llama_reference/llama_outcomes_v3_analysis_test.jsonl
"""

import argparse
import json
from pathlib import Path

import numpy as np

CLS = ["CORRECT", "MISATTRIBUTION", "FABRICATION"]


def load(p):
    d = dict(np.load(p, allow_pickle=True))
    m = d["model_agrees"]
    return {k: v[m] for k, v in d.items()}


def mean_shares(d, heads):
    s = d["raw"] / np.maximum(d["raw"].sum(-1, keepdims=True), 1e-8)
    return np.mean([s[:, l, h] for l, h in heads], 0)                     # [n, 3]


def dominance(d, heads):
    s = d["raw"] / np.maximum(d["raw"].sum(-1, keepdims=True), 1e-8)
    c, ar = d["cited"] - 1, np.arange(len(d["cited"]))
    v = []
    for l, h in heads:
        x = s[:, l, h]
        o = x.copy()
        o[ar, c] = -1
        v.append(x[ar, c] - o.max(1))
    return np.mean(v, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--outcomes", required=True, help="analysis-split outcomes jsonl (test)")
    args = ap.parse_args()
    md = Path(args.model_dir)
    ev = json.load(open(md / "dominance_eval.json"))
    heads = [tuple(int(x) for x in h[1:].split("H")) for h in ev["critical_heads"]]
    lo, hi = ev["three_class"]["cuts"]

    tr, te = load(md / "attn_train.npz"), load(md / "attn_test.npz")
    Dtr, D = dominance(tr, heads), dominance(te, heads)
    sh = mean_shares(te, heads)
    n, ar = len(D), np.arange(len(D))
    sh_nc = sh.copy()
    sh_nc[ar, te["cited"] - 1] = -1
    target = sh_nc.argmax(1) + 1

    recs = {}
    for l in open(args.outcomes):
        r = json.loads(l)
        recs[r["instance_key"]] = r
    out = te["outcome"]
    support = []
    n_judged = 0
    for i, k in enumerate(te["instance_key"]):
        r = recs[k]
        j = r.get("judge_v3")
        if j and j.get("supported_by") is not None:
            support.append(set(j["supported_by"]))
            n_judged += 1
        elif out[i] == "CORRECT":
            support.append({int(te["cited"][i]), int(te["evidence"][i])})
        else:
            support.append(set())
    new_ok = np.array([int(target[i]) in support[i] for i in range(n)])
    C, M, F = (out == x for x in CLS)
    base_prec = C.mean()

    print(f"{md.name}: TEST n {n} (C {C.sum()} / MIS {M.sum()} / FAB {F.sum()}), critical heads {ev['critical_heads']}")
    print(f"support set from judge supported_by on {n_judged} rows, else {{cited, evidence}}")
    print(f"swap target correct if applied to every row:  C {new_ok[C].mean():.1%}  MIS {new_ok[M].mean():.1%}  FAB {new_ok[F].mean():.1%}")
    print(f"base citation precision {base_prec:.4f}  (errors {int((~C).sum())})\n")

    def evaluate(swap, abst):
        keep = ~abst
        ok = np.where(swap, new_ok, C)
        prec = ok[keep].mean()
        return {"swap": int(swap.sum()), "abstain": int(abst.sum()), "coverage": float(keep.mean()),
                "MIS_fixed": int((swap & M & new_ok).sum()), "MIS_abst": int((abst & M).sum()),
                "FAB_abst": int((abst & F).sum()), "C_broken": int((swap & C & ~new_ok).sum()),
                "C_abst": int((abst & C).sum()), "errors_left": int((keep & ~ok).sum()), "precision": float(prec)}

    hdr = f"  {'policy':26s} {'swap':>5s} {'abst':>5s} {'cover':>6s} | {'MIS fix':>7s} {'MIS abs':>7s} {'FAB abs':>7s} | {'C brk':>6s} {'C abs':>6s} | {'err left':>8s} {'precision':>9s}"
    res = {"critical_heads": ev["critical_heads"], "cuts": [lo, hi], "base_precision": float(base_prec), "policies": {}}

    def show(name, r):
        res["policies"][name] = r
        print(f"  {name:26s} {r['swap']:5d} {r['abstain']:5d} {r['coverage']:6.1%} | {r['MIS_fixed']:4d}/{M.sum():<2d} {r['MIS_abst']:4d}/{M.sum():<2d} "
              f"{r['FAB_abst']:4d}/{F.sum():<2d} | {r['C_broken']:6d} {r['C_abst']:6d} | {r['errors_left']:8d} {r['precision']:9.4f}")

    none = np.zeros(n, bool)
    print(hdr)
    show("base", evaluate(none, none))
    for q in (0.01, 0.02, 0.05, 0.10, 0.20):
        t = float(np.quantile(Dtr, q))
        f = D < t
        show(f"abstain  D<q{q:.0%} ({t:+.2f})", evaluate(none, f))
        show(f"swap     D<q{q:.0%} ({t:+.2f})", evaluate(f, none))
    print()
    for t in (0.0, -0.2, -0.4, -0.6):
        f = D < t
        show(f"swap     D<{t:+.1f}", evaluate(f, none))
    show(f"swap     D<lo ({lo:+.2f})", evaluate(D < lo, none))
    show(f"hybrid   swap<lo,abst<hi", evaluate(D < lo, (D >= lo) & (D < hi)))
    show(f"abstain  D<hi ({hi:+.2f})", evaluate(none, D < hi))

    # trade-off curve on a fine grid of train quantiles
    curve = []
    for q in np.linspace(0.0025, 0.3, 60):
        t = float(np.quantile(Dtr, q))
        f = D < t
        a, s = evaluate(none, f), evaluate(f, none)
        curve.append({"q": float(q), "tau": t, "abstain": a, "swap": s})
    res["curve"] = curve
    best = max(curve, key=lambda c: c["swap"]["precision"])
    print(f"\nbest swap on the grid: q {best['q']:.2%} tau {best['tau']:+.3f} precision {best['swap']['precision']:.4f} "
          f"(MIS fixed {best['swap']['MIS_fixed']}, C broken {best['swap']['C_broken']})")
    od = md / "swap_sim"
    od.mkdir(exist_ok=True)
    (od / "summary.json").write_text(json.dumps(res, indent=2))
    print(f"Wrote {od / 'summary.json'}")


if __name__ == "__main__":
    main()

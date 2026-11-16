"""Model-agnostic dominance evaluation: are CORRECT / MIS / FAB explained by the
dominance of the critical heads? Reproduces the Llama analysis for any model.

Inputs (all produced by the pipeline for that model):
  --phase1  06_phase1_critical_heads.py output (tv_grid, computed on train)
  --train / --test  14_extract_source_attention.py outputs (all heads, citation position)
Steps (everything chosen on TRAIN):
  1. source-tracking accuracy of every head on train CORRECT
     (argmax attention source == cited source)
  2. critical heads = TV top-K (default 15) with tracking >= --track-thr (default 0.7)
  3. dominance D = mean over critical heads of (share on cited source - max share on
     another source); share = attention on a source / attention on all 3 sources
  4. TEST: class medians, pairwise AUCs with bootstrap CIs, output-margin baseline
     (restricted p(cited digit) - p(2nd digit)), 3-class confusion with cuts at the
     midpoints of TRAIN class medians, binary error detection at TRAIN quantiles
Only instances whose forward pass reproduces the cited digit are used.

  venv/bin/python src/popqa_pilot/dominance_eval.py --phase1 results/qwen/phase1_critical_heads.json \
      --train results/qwen/attn_train.npz --test results/qwen/attn_test.npz --out results/qwen/dominance_eval.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

CLS = ["CORRECT", "MISATTRIBUTION", "FABRICATION"]


def load(p):
    d = dict(np.load(p, allow_pickle=True))
    m = d["model_agrees"]
    return {k: v[m] for k, v in d.items()}, int((~m).sum())


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def boot(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            v.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [float("nan")] * 2


def shares(d):
    return d["raw"] / np.maximum(d["raw"].sum(-1, keepdims=True), 1e-8)       # [n, L, H, 3]


def dominance(d, heads):
    s = shares(d)
    c = d["cited"] - 1
    ar = np.arange(len(c))
    vals = []
    for l, h in heads:
        x = s[:, l, h]
        o = x.copy()
        o[ar, c] = -1
        vals.append(x[ar, c] - o.max(1))
    return np.mean(vals, 0)


def margin(d):
    p = d["p_digits"]
    c = d["cited"] - 1
    ar = np.arange(len(c))
    o = p.copy()
    o[ar, c] = -1
    return p[ar, c] - o.max(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--track-thr", type=float, default=0.7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tr, dtr = load(args.train)
    te, dte = load(args.test)
    tv = np.array(json.load(open(args.phase1))["tv_grid"])
    L, H = tv.shape
    res = {"n_layers": int(L), "n_heads": int(H), "dropped_model_disagrees": {"train": dtr, "test": dte},
           "n_train": {c: int((tr["outcome"] == c).sum()) for c in CLS},
           "n_test": {c: int((te["outcome"] == c).sum()) for c in CLS}}
    print(f"model: {L} layers x {H} heads | train {res['n_train']} | test {res['n_test']} | dropped {res['dropped_model_disagrees']}")

    # 1-2. critical heads (train only)
    c = tr["outcome"] == "CORRECT"
    track = (tr["raw"][c].argmax(-1) + 1 == tr["cited"][c][:, None, None]).mean(0)          # [L, H]
    mu, sd = tv.mean(), tv.std()
    order = [divmod(int(i), H) for i in np.argsort(-tv.ravel())]
    top = order[: args.top_k]
    crit = [(l, h) for l, h in top if track[l, h] >= args.track_thr]
    res["tv_top"] = [{"head": f"L{l}H{h}", "tv": float(tv[l, h]), "z": float((tv[l, h] - mu) / sd),
                      "track_train": float(track[l, h])} for l, h in top]
    res["critical_heads"] = [f"L{l}H{h}" for l, h in crit]
    print(f"\nTV top-{args.top_k} (head, TV, z, tracking on train CORRECT):")
    for r in res["tv_top"]:
        print(f"  {r['head']:8s} TV {r['tv']:.4f}  z {r['z']:5.2f}  track {r['track_train']:.2f}" + ("  <- critical" if r["track_train"] >= args.track_thr else ""))
    if not crit:
        print("No TV top head reaches the tracking threshold -- reporting the most-tracking head among the TV top instead.")
        crit = [max(top, key=lambda x: track[x])]
        res["critical_heads"] = [f"L{crit[0][0]}H{crit[0][1]}"]
        res["note"] = "no head passed the tracking threshold; fallback to the best-tracking TV-top head"
    print(f"critical heads: {res['critical_heads']}")

    # 3-4. dominance
    Dtr, Dte = dominance(tr, crit), dominance(te, crit)
    Mte = margin(te)
    otr, ote = tr["outcome"], te["outcome"]
    C, M, F = (ote == x for x in CLS)
    E = ~C
    res["dominance_median"] = {"train": {k: float(np.median(Dtr[otr == k])) for k in CLS if (otr == k).any()},
                               "test": {k: float(np.median(Dte[ote == k])) for k in CLS if (ote == k).any()}}
    res["dominance_mean_test"] = {k: float(Dte[ote == k].mean()) for k in CLS if (ote == k).any()}
    print("\ndominance median  train: " + "  ".join(f"{k[:4]} {v:+.3f}" for k, v in res["dominance_median"]["train"].items())
          + " | test: " + "  ".join(f"{k[:4]} {v:+.3f}" for k, v in res["dominance_median"]["test"].items()))

    res["auc_test"] = {}
    print("\nTEST AUC [95% CI]   (lower dominance / margin = more error-like; FAB vs MIS: higher = FAB)")
    for name, x in (("dominance", Dte), ("output_margin", Mte)):
        row = {}
        for lab, y, m, sgn in (("err_vs_C", E, np.ones_like(E), -1), ("MIS_vs_C", M, C | M, -1),
                               ("FAB_vs_C", F, C | F, -1), ("FAB_vs_MIS", F, M | F, +1)):
            row[lab] = {"auc": auc(y[m], sgn * x[m]), "ci": boot(y[m], sgn * x[m])}
        res["auc_test"][name] = row
        print(f"  {name:14s} " + "  ".join(f"{k} {v['auc']:.3f} [{v['ci'][0]:.2f},{v['ci'][1]:.2f}]" for k, v in row.items()))
    rng = np.random.default_rng(1)
    dd = []
    for _ in range(1000):
        i = rng.integers(0, len(E), len(E))
        if E[i].any():
            dd.append(auc(E[i], -Dte[i]) - auc(E[i], -Mte[i]))
    res["auc_err_diff_dominance_minus_margin"] = {"mean": float(np.mean(dd)), "ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]}
    print(f"  paired AUC difference (dominance - margin), error vs C: {np.mean(dd):+.3f} "
          f"[{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}]")

    # 3-class with train-median midpoint cuts
    med = {k: np.median(Dtr[otr == k]) for k in CLS if (otr == k).any()}
    if len(med) == 3:
        ordr = sorted(CLS, key=lambda k: med[k])
        cuts = [(med[ordr[0]] + med[ordr[1]]) / 2, (med[ordr[1]] + med[ordr[2]]) / 2]
        pred = np.where(Dte < cuts[0], ordr[0], np.where(Dte < cuts[1], ordr[1], ordr[2]))
        conf = {t: {p: int(((ote == t) & (pred == p)).sum()) for p in CLS} for t in CLS}
        res["three_class"] = {"order_low_to_high": ordr, "cuts": [float(x) for x in cuts], "confusion_rows_true": conf}
        print(f"\n3-class (train order low->high {[o[:4] for o in ordr]}, cuts {np.round(cuts, 3).tolist()}), TEST rows = true:")
        for t in CLS:
            row = conf[t]
            print(f"  {t:15s} " + "  ".join(f"{p[:4]} {row[p]:5d}" for p in CLS) + f" | recall {row[t] / max(sum(row.values()), 1):.2f}")

    # binary detection at train quantiles (+ abstention effect)
    res["binary_test"] = {}
    print("\nbinary error detection (error if D < tau, tau = train quantile); flagged citations abstained:")
    for q in (0.05, 0.10, 0.20):
        t = float(np.quantile(Dtr, q))
        fl = Dte < t
        r = {"tau": t, "flag_rate": float(fl.mean()), "recall": float((fl & E).sum() / max(E.sum(), 1)),
             "precision": float((fl & E).sum() / max(fl.sum(), 1)),
             "citation_precision": float(C.mean()), "citation_precision_after_abstain": float(C[~fl].mean())}
        res["binary_test"][f"{q:.0%}"] = r
        print(f"  train {q:4.0%} (tau {t:+.3f}): flag {r['flag_rate']:.1%}  recall {r['recall']:.1%}  precision {r['precision']:.1%}  "
              f"citation precision {r['citation_precision']:.4f} -> {r['citation_precision_after_abstain']:.4f}")

    # MIS: is the head-attended non-cited source the evidence?
    s = shares(te)
    sh = np.mean([s[:, l, h] for l, h in crit], 0)
    sh[np.arange(len(sh)), te["cited"] - 1] = -1
    tgt = sh.argmax(1) + 1
    res["mis_head_target_is_evidence"] = float((tgt[M] == te["evidence"][M]).mean()) if M.any() else float("nan")
    print(f"\nMIS: head-attended non-cited source == evidence source: {res['mis_head_target_is_evidence']:.1%}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

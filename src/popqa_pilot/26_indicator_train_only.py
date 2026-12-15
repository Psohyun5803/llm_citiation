"""Derive the C/MIS/FAB indicator on TRAIN only, then evaluate it once on TEST.

Heads: the train-selected set from 22_steer_prep.py (crit20 by default).
Candidate indicators (fixed in advance; each = mean over the selected heads):
  H, A, share_cited, share_maxother, dla_margin, norm,
  dominance = share_cited - share_maxother, abs_dominance
Each candidate is oriented on TRAIN (sign chosen so that higher = more error-like
for error-vs-CORRECT, and higher = more FAB-like for FAB-vs-MIS). Selection score on
TRAIN: mean of the three pairwise AUCs (MIS vs COR, FAB vs COR, FAB vs MIS), each
computed with the orientation that makes the class-ordered comparison meaningful.
The best candidate (and its orientation) is then evaluated on TEST with bootstrap CIs.
Class-ordering thresholds are also fit on TRAIN (midpoints between class medians)
and the resulting 3-way confusion matrix is reported on TEST.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
_s = importlib.util.spec_from_file_location("p21", Path(__file__).with_name("21_head_selection.py"))
p21 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p21)
NAMES = ["H", "A", "share_cited", "share_maxother", "dla_margin", "norm"]
CLS = ["CORRECT", "MISATTRIBUTION", "FABRICATION"]


def candidates(d, heads):
    F = p21.head_features(d)
    idx = [l * 32 + h for l, h in heads]
    m = F[:, idx].mean(1)                      # [n, 6]
    c = {n: m[:, i] for i, n in enumerate(NAMES)}
    c["dominance"] = c["share_cited"] - c["share_maxother"]
    c["abs_dominance"] = np.abs(c["dominance"])
    return c


def pair_aucs(x, oc):
    """AUCs with the raw score x (no orientation)."""
    def a(pos, neg):
        m = np.isin(oc, [pos, neg])
        return float(roc_auc_score((oc[m] == pos).astype(int), x[m]))
    return {"mis_vs_cor": a("MISATTRIBUTION", "CORRECT"), "fab_vs_cor": a("FABRICATION", "CORRECT"),
            "fab_vs_mis": a("FABRICATION", "MISATTRIBUTION")}


def boot(x, oc, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("err_vs_cor", "fab_vs_mis")}
    idx = {c: np.where(oc == c)[0] for c in CLS}
    for _ in range(n):
        s = np.concatenate([rng.choice(v, len(v)) for v in idx.values()])  # stratified resample
        xs, os_ = x[s], oc[s]
        err = os_ != "CORRECT"
        out["err_vs_cor"].append(roc_auc_score(err.astype(int), xs))
        em = err
        out["fab_vs_mis"].append(roc_auc_score((os_[em] == "FABRICATION").astype(int), xs[em]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", default="crit20")
    ap.add_argument("--out", default=str(ROOT / "results/full/indicator_train_only.json"))
    args = ap.parse_args()
    heads = json.load(open(ROOT / "results/full/steer_head_sets.json"))[args.heads]
    tr, te = p21.load("train"), p21.load("test")
    ctr, cte = candidates(tr, heads), candidates(te, heads)
    otr, ote = tr["outcome"], te["outcome"]
    res = {"heads": args.heads, "n_train": {c: int((otr == c).sum()) for c in CLS},
           "n_test": {c: int((ote == c).sum()) for c in CLS}, "train": {}}

    print(f"== TRAIN only (n={res['n_train']}): class means and pairwise AUCs per candidate ==")
    print(f"{'candidate':15s} {'COR':>7s} {'MIS':>7s} {'FAB':>7s} | sign_err sign_fm | MISvC  FABvC  FABvMIS  mean")
    best, best_score = None, -1
    for name, x in ctr.items():
        mu = {c: float(x[otr == c].mean()) for c in CLS}
        raw = pair_aucs(x, otr)
        # orientation fixed on train: error direction from MIS/FAB vs COR, type direction from FAB vs MIS
        s_err = 1 if (raw["mis_vs_cor"] + raw["fab_vs_cor"]) / 2 >= 0.5 else -1
        s_fm = 1 if raw["fab_vs_mis"] >= 0.5 else -1
        aucs = {"mis_vs_cor": raw["mis_vs_cor"] if s_err > 0 else 1 - raw["mis_vs_cor"],
                "fab_vs_cor": raw["fab_vs_cor"] if s_err > 0 else 1 - raw["fab_vs_cor"],
                "fab_vs_mis": raw["fab_vs_mis"] if s_fm > 0 else 1 - raw["fab_vs_mis"]}
        score = float(np.mean(list(aucs.values())))
        res["train"][name] = {"means": mu, "sign_err": s_err, "sign_fm": s_fm, "aucs": aucs, "score": score}
        print(f"{name:15s} {mu['CORRECT']:+7.3f} {mu['MISATTRIBUTION']:+7.3f} {mu['FABRICATION']:+7.3f} | "
              f"{s_err:+d}       {s_fm:+d}      | {aucs['mis_vs_cor']:.3f}  {aucs['fab_vs_cor']:.3f}  {aucs['fab_vs_mis']:.3f}   {score:.3f}")
        if score > best_score:
            best, best_score = name, score
    res["selected"] = best
    print(f"\n-> selected on TRAIN: {best} (score {best_score:.3f})")

    # thresholds on TRAIN: order classes by train medians, cut at midpoints between adjacent medians
    x_tr, x_te = ctr[best], cte[best]
    med = {c: float(np.median(x_tr[otr == c])) for c in CLS}
    order = sorted(CLS, key=lambda c: med[c])
    cuts = [(med[order[0]] + med[order[1]]) / 2, (med[order[1]] + med[order[2]]) / 2]
    res["train_medians"], res["class_order_low_to_high"], res["cuts"] = med, order, cuts
    print(f"train medians {med}; order low->high {order}; cuts {np.round(cuts, 3).tolist()}")

    # TEST evaluation (single pass)
    t = res["train"][best]
    raw = pair_aucs(x_te, ote)
    aucs = {"mis_vs_cor": raw["mis_vs_cor"] if t["sign_err"] > 0 else 1 - raw["mis_vs_cor"],
            "fab_vs_cor": raw["fab_vs_cor"] if t["sign_err"] > 0 else 1 - raw["fab_vs_cor"],
            "fab_vs_mis": raw["fab_vs_mis"] if t["sign_fm"] > 0 else 1 - raw["fab_vs_mis"]}
    xe = x_te if t["sign_err"] > 0 else -x_te
    err_auc = float(roc_auc_score((ote != "CORRECT").astype(int), xe))
    # bootstrap CIs with the train-fixed orientation of each task
    ci_err = boot(xe, ote)["err_vs_cor"]
    ci_fm = boot(x_te if t["sign_fm"] > 0 else -x_te, ote)["fab_vs_mis"]
    res["test"] = {"means": {c: float(x_te[ote == c].mean()) for c in CLS}, "aucs": aucs,
                   "err_vs_cor": err_auc, "err_vs_cor_ci": ci_err, "fab_vs_mis_ci": ci_fm,
                   "score": float(np.mean(list(aucs.values())))}
    pred = np.where(x_te < cuts[0], order[0], np.where(x_te < cuts[1], order[1], order[2]))
    conf = {c: {p: int(((ote == c) & (pred == p)).sum()) for p in CLS} for c in CLS}
    res["test"]["confusion_rows_true"] = conf
    print(f"\n== TEST (n={res['n_test']}): {best} ==")
    print(f"  class means: " + ", ".join(f"{c[:4]} {v:+.3f}" for c, v in res['test']['means'].items()))
    print(f"  error vs CORRECT AUC {err_auc:.3f} {np.round(ci_err, 3).tolist()}")
    print(f"  MIS vs COR {aucs['mis_vs_cor']:.3f} | FAB vs COR {aucs['fab_vs_cor']:.3f} | "
          f"FAB vs MIS {aucs['fab_vs_mis']:.3f} {np.round(ci_fm, 3).tolist()} | mean {res['test']['score']:.3f}")
    print("  3-way confusion with train thresholds (rows = true):")
    for c in CLS:
        print(f"    {c:15s} " + "  ".join(f"{p[:4]}:{conf[c][p]:5d}" for p in CLS))
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

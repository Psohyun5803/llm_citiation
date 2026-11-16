"""Full-data Phase 2 analysis with a train/test split.

Inputs: Phase 1 result (run on the train split) and the all-head attention features
from 14_extract_source_attention.py for train and test.

Head sets (all chosen on TRAIN only):
  tv15      Phase-1 top-15 heads by ablation TV distance
  tracking  heads among tv15 whose attention-argmax source == cited source on
            >= --track-thr of train CORRECT instances
Evaluated on TEST:
  1. per-head mean H_source by class and monotonicity (CORRECT < MIS < FAB)
  2. AUC of H_source (single head, and mean over a head set; no fitting)
     for CORRECT vs error and MIS vs FAB
  3. confounds: logistic regression fit on train, AUC on test, with
     metadata only / H only / both (metadata = difficulty, distractor source,
     evidence position, cited position); and H-AUC within each stratum
  4. risk-coverage: rank test instances by risk score, error rate among the kept ones
Only instances whose TransformerLens forward reproduces the cited digit are used.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
CLS = ["CORRECT", "MISATTRIBUTION", "FABRICATION"]


def load(p):
    d = dict(np.load(p, allow_pickle=True))
    m = d["model_agrees"]
    return {k: v[m] for k, v in d.items()}, int((~m).sum())


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def meta(d):
    return np.stack([d["difficulty"], d["distractor_source"], d["evidence"].astype(str), d["cited"].astype(str)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", default=str(ROOT / "results/full/phase1_critical_heads.json"))
    ap.add_argument("--train", default=str(ROOT / "results/full/attn_train.npz"))
    ap.add_argument("--test", default=str(ROOT / "results/full/attn_test.npz"))
    ap.add_argument("--track-thr", type=float, default=0.7)
    ap.add_argument("--out", default=str(ROOT / "results/full/phase2_full_analysis.json"))
    args = ap.parse_args()

    tr, drop_tr = load(args.train)
    te, drop_te = load(args.test)
    out = {"dropped_model_disagrees": {"train": drop_tr, "test": drop_te}}
    for name, d in (("train", tr), ("test", te)):
        out[f"n_{name}"] = {c: int((d["outcome"] == c).sum()) for c in CLS}
    print("n:", out["n_train"], out["n_test"], "| dropped (TL argmax != cited):", out["dropped_model_disagrees"])

    p1 = json.load(open(args.phase1))
    tv15 = [tuple(h) for h in p1["validation"]["critical_heads"]]

    # source-tracking accuracy on train CORRECT, for every head
    c = tr["outcome"] == "CORRECT"
    track = (tr["raw"][c].argmax(-1) + 1 == tr["cited"][c][:, None, None]).mean(0)  # [L, H]
    tracking = [h for h in tv15 if track[h] >= args.track_thr]
    print(f"tv15: {tv15}")
    print(f"tracking (>= {args.track_thr} on train CORRECT): {tracking}")
    out["heads"] = {"tv15": tv15, "tracking": tracking,
                    "track_acc_tv15": {f"L{l}H{h}": float(track[l, h]) for l, h in tv15}}

    def per_head(d, heads):
        res = {}
        for l, h in heads:
            m = {k: float(d["H"][d["outcome"] == k, l, h].mean()) for k in CLS}
            err = d["outcome"] != "CORRECT"
            em = np.isin(d["outcome"], CLS[1:])
            res[f"L{l}H{h}"] = {
                **{f"H_{k[:4]}": m[k] for k in CLS},
                "monotone": m["CORRECT"] < m["MISATTRIBUTION"] < m["FABRICATION"],
                "auc_err": auc(err.astype(int), d["H"][:, l, h]),
                "auc_fab_vs_mis": auc((d["outcome"][em] == "FABRICATION").astype(int), d["H"][em, l, h]),
                "track_acc_train": float(track[l, h]),
            }
        return res

    for split, d in (("train", tr), ("test", te)):
        ph = per_head(d, tv15)
        out[f"per_head_{split}"] = ph
        print(f"\n== per head ({split}) ==  [H mean: COR / MIS / FAB | AUC err | AUC FAB-vs-MIS | track]")
        for k, v in ph.items():
            print(f"  {k:7s} {v['H_CORR']:.3f} / {v['H_MISA']:.3f} / {v['H_FABR']:.3f}  "
                  f"{'O' if v['monotone'] else 'X'}  {v['auc_err']:.3f}  {v['auc_fab_vs_mis']:.3f}  {v['track_acc_train']:.2f}")

    def score(d, heads):
        return np.mean([d["H"][:, l, h] for l, h in heads], 0)

    err_te = (te["outcome"] != "CORRECT").astype(int)
    em = np.isin(te["outcome"], CLS[1:])
    out["set_auc_test"] = {}
    print("\n== head-set score (mean H, no fitting), TEST ==")
    for name, hs in (("tv15", tv15), ("tracking", tracking)):
        if not hs:
            continue
        s = score(te, hs)
        r = {"auc_err": auc(err_te, s), "auc_fab_vs_mis": auc((te["outcome"][em] == "FABRICATION").astype(int), s[em]),
             "auc_mis_vs_cor": auc((te["outcome"][te["outcome"] != "FABRICATION"] == "MISATTRIBUTION").astype(int), s[te["outcome"] != "FABRICATION"]),
             "auc_fab_vs_cor": auc((te["outcome"][te["outcome"] != "MISATTRIBUTION"] == "FABRICATION").astype(int), s[te["outcome"] != "MISATTRIBUTION"])}
        out["set_auc_test"][name] = r
        print(f"  {name:9s} " + "  ".join(f"{k}={v:.3f}" for k, v in r.items()))

    # random head-set baseline for the tracking-set AUC
    rng = np.random.default_rng(0)
    k = max(len(tracking), 1)
    n_layers, n_heads = te["H"].shape[1:3]
    allh = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    rnd = [auc(err_te, score(te, [allh[i] for i in rng.choice(len(allh), k, replace=False)])) for _ in range(200)]
    out["random_set_auc_err_test"] = {"k": k, "mean": float(np.mean(rnd)), "p95": float(np.percentile(rnd, 95))}
    print(f"  random {k}-head sets: AUC err mean={np.mean(rnd):.3f}  95th pct={np.percentile(rnd, 95):.3f}")

    # confounds: fit on train, evaluate on test
    hs = tracking or tv15
    enc = OneHotEncoder(handle_unknown="ignore").fit(meta(tr))
    Htr = np.stack([tr["H"][:, l, h] for l, h in hs], 1)
    Hte = np.stack([te["H"][:, l, h] for l, h in hs], 1)
    sc = StandardScaler().fit(Htr)
    err_tr = (tr["outcome"] != "CORRECT").astype(int)
    feats = {
        "metadata_only": (enc.transform(meta(tr)).toarray(), enc.transform(meta(te)).toarray()),
        "H_only": (sc.transform(Htr), sc.transform(Hte)),
        "H_plus_metadata": (np.hstack([sc.transform(Htr), enc.transform(meta(tr)).toarray()]),
                            np.hstack([sc.transform(Hte), enc.transform(meta(te)).toarray()])),
    }
    out["confound_logreg_auc_err_test"] = {}
    print(f"\n== confounds: logistic regression (train -> test), CORRECT vs error, heads={hs} ==")
    for name, (a, b) in feats.items():
        clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(a, err_tr)
        v = auc(err_te, clf.predict_proba(b)[:, 1])
        out["confound_logreg_auc_err_test"][name] = v
        print(f"  {name:16s} AUC={v:.3f}")

    s = score(te, hs)
    out["strata_auc_err_test"] = {}
    print("\n== H-score AUC within strata (TEST) ==")
    for col, vals in (("difficulty", te["difficulty"]), ("distractor_source", te["distractor_source"]),
                      ("evidence", te["evidence"]), ("cited", te["cited"])):
        for v in np.unique(vals):
            m = vals == v
            r = auc(err_te[m], s[m])
            out["strata_auc_err_test"][f"{col}={v}"] = {"auc": r, "n": int(m.sum()), "n_err": int(err_te[m].sum())}
            print(f"  {col}={v}: AUC={r:.3f} (n={m.sum()}, err={err_te[m].sum()})")

    # risk-coverage on test: abstain on the highest-risk instances
    order = np.argsort(s)  # low risk first
    out["risk_coverage_test"] = {}
    print("\n== risk-coverage (TEST): keep lowest-risk fraction, error rate among kept ==")
    base = err_te.mean()
    for cov in (1.0, 0.95, 0.9, 0.8, 0.7, 0.5):
        kept = order[: int(round(cov * len(s)))]
        r = float(err_te[kept].mean())
        out["risk_coverage_test"][str(cov)] = {"error_rate": r, "errors_removed_frac": float(1 - err_te[kept].sum() / err_te.sum())}
        print(f"  coverage {cov:.2f}: error rate {r:.4f} (base {base:.4f}), errors removed {1 - err_te[kept].sum() / err_te.sum():.2f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2, default=str)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

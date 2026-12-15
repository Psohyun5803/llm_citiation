"""Does the attention get more spread out / inconsistent when the citation is wrong?

From the fixed-span source attention (14 -> results/llama31_8b_fixed/attn_{train,test}.npz),
at the token before the citation digit:

  within a head
    H_crit      mean entropy of the 3-source split, critical heads (L13H18, L17H24, L13H1)
    A_crit      mean total attention on the 3 sources, critical heads
    H_track     mean entropy over all source-tracking heads
  across heads  (tracking heads = tracking accuracy >= 0.7 on TRAIN CORRECT, any layer)
    var_pc      variance across tracking heads of the share on the cited source
    std_share   mean over sources of the across-head std of the share
    vote_ent    entropy of the tracking heads' argmax votes over sources 1/2/3
    agree       fraction of tracking heads whose argmax == cited digit
  reference: D (critical-head dominance), margin (restricted p_c - p_2nd)

TEST AUCs (oriented on TRAIN, so > 0.5 = the TRAIN direction) for error / MIS / FAB vs CORRECT and
FAB vs MIS; plus logistic regressions fit on TRAIN: D alone vs D + each feature, scored on TEST.

  venv/bin/python src/popqa_pilot/60_attention_dispersion.py
"""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
R = ROOT / "results/llama31_8b_fixed"
CRIT = [(13, 18), (17, 24), (13, 1)]


def load(split):
    d = dict(np.load(R / f"attn_{split}.npz", allow_pickle=True))
    m = d["model_agrees"]
    return {k: v[m] for k, v in d.items()}


def ent(p, axis=-1):
    return -(p * np.log(p + 1e-12)).sum(axis)


def features(d, track):
    raw = d["raw"]
    s = raw / np.maximum(raw.sum(-1, keepdims=True), 1e-8)                  # [n, 32, 32, 3]
    n = len(s)
    ar, c = np.arange(n), d["cited"] - 1
    crit = np.stack([s[:, l, h] for l, h in CRIT], 1)                       # [n, 3, 3]
    tr = np.stack([s[:, l, h] for l, h in track], 1)                        # [n, T, 3]
    pc_tr = tr[ar, :, c]                                                    # [n, T]
    votes = tr.argmax(-1)                                                   # [n, T]
    vfrac = np.stack([(votes == k).mean(1) for k in range(3)], 1)
    pc = crit[ar, :, c]
    other = np.where(np.eye(3, dtype=bool)[c][:, None, :], -1, crit).max(-1)
    p = np.sort(d["p_digits"], 1)
    return {
        "D": (pc - other).mean(1),
        "margin": p[:, -1] - p[:, -2],
        "H_crit": ent(crit).mean(1),
        "A_crit": np.mean([d["A"][:, l, h] for l, h in CRIT], 0),
        "H_track": ent(tr).mean(1),
        "var_pc": pc_tr.var(1),
        "std_share": tr.std(1).mean(1),
        "vote_ent": ent(vfrac),
        "agree": (votes == c[:, None]).mean(1),
    }


def auc(y, x):
    return roc_auc_score(y, x) if len(set(y)) == 2 else float("nan")


def main():
    tr, te = load("train"), load("test")
    # source-tracking heads, chosen on TRAIN CORRECT only
    C = tr["outcome"] == "CORRECT"
    am = tr["raw"][C].argmax(-1) + 1                                        # [nC, 32, 32]
    acc = (am == tr["cited"][C][:, None, None]).mean(0)
    track = [(l, h) for l in range(32) for h in range(32) if acc[l, h] >= 0.7]
    print(f"tracking heads (acc >= 0.7 on TRAIN CORRECT): {len(track)} -> "
          + " ".join(f"L{l}H{h}" for l, h in sorted(track, key=lambda x: -acc[x])[:20]) + (" ..." if len(track) > 20 else ""))
    Ftr, Fte = features(tr, track), features(te, track)
    otr, ote = tr["outcome"], te["outcome"]

    comps = [("err vs C", ["MISATTRIBUTION", "FABRICATION"], ["CORRECT"]),
             ("MIS vs C", ["MISATTRIBUTION"], ["CORRECT"]),
             ("FAB vs C", ["FABRICATION"], ["CORRECT"]),
             ("FAB vs MIS", ["FABRICATION"], ["MISATTRIBUTION"])]
    print("\nmedians TEST  C / MIS / FAB, and TEST AUC (oriented on TRAIN; the arrow = direction for the positive class)")
    print(f"  {'feature':10s} {'C':>7s} {'MIS':>7s} {'FAB':>7s}   " + "  ".join(f"{c[0]:>14s}" for c in comps))
    res = {"tracking_heads": [f"L{l}H{h}" for l, h in track], "auc": {}, "combo": {}}
    for k in Ftr:
        row = []
        for name, pos, neg in comps:
            mtr, mte = np.isin(otr, pos + neg), np.isin(ote, pos + neg)
            a_tr = auc(np.isin(otr[mtr], pos), Ftr[k][mtr])
            sign = 1 if a_tr >= 0.5 else -1
            a_te = auc(np.isin(ote[mte], pos), sign * Fte[k][mte])
            row.append((a_te, "up" if sign > 0 else "dn"))
            res["auc"].setdefault(k, {})[name] = {"test": a_te, "direction": "higher" if sign > 0 else "lower"}
        med = [np.median(Fte[k][ote == o]) for o in ("CORRECT", "MISATTRIBUTION", "FABRICATION")]
        print(f"  {k:10s} {med[0]:7.3f} {med[1]:7.3f} {med[2]:7.3f}   " + "  ".join(f"{a:.3f} ({d}){'':4s}" for a, d in row))

    print("\nlogistic regression fit on TRAIN (class-balanced), TEST AUC: does the feature add to D?")
    for name, pos, neg in comps[:3] + comps[3:]:
        mtr, mte = np.isin(otr, pos + neg), np.isin(ote, pos + neg)
        ytr, yte = np.isin(otr[mtr], pos), np.isin(ote[mte], pos)
        out = []
        for extra in [None, "margin", "H_crit", "A_crit", "H_track", "var_pc", "std_share", "vote_ent", "agree", "ALL"]:
            keys = ["D"] + ([] if extra is None else (list(Ftr) if extra == "ALL" else [extra]))
            keys = list(dict.fromkeys(keys))
            Xtr = np.stack([Ftr[k][mtr] for k in keys], 1)
            Xte = np.stack([Fte[k][mte] for k in keys], 1)
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(sc.transform(Xtr), ytr)
            a = auc(yte, clf.decision_function(sc.transform(Xte)))
            out.append((extra or "D only", a))
            res["combo"].setdefault(name, {})[extra or "D only"] = a
        print(f"  {name:10s} " + "  ".join(f"{e}:{a:.3f}" for e, a in out))
    json.dump(res, open(R / "attention_dispersion.json", "w"), indent=1)
    print("\nwrote", R / "attention_dispersion.json")


if __name__ == "__main__":
    main()

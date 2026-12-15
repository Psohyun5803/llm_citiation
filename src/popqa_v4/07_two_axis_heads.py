"""Two-axis head selection (TRAIN only) and the search for a FAB vs MIS indicator, v4 chat.

Inputs: results/v4/attn_chat_pre.npz (last prompt token, before the answer) and
        results/v4/attn_chat.npz (token before the citation digit). Rows with tf_ok.

Head-level features (P_h = attention over the K sources, renormalised; raw = un-normalised mass):
  D     P_h[cited]                     share on the source the model cites
  maxs  max_k P_h[k]                   concentration
  H     entropy of P_h
  comp  max over NON-cited sources of P_h   strength of a competing source (MIS: the evidence)
  A     sum_k raw_h[k]                 total attention on the sources (vs the rest of the prompt)

Axes:
  agreement      head looks at the cited source           MIS vs C   (feature D)
  concentration  head is focused on one source            FAB vs C   (feature maxs)
Per head and feature: TRAIN AUC for MIS vs C, FAB vs C, FAB vs MIS -> top-3 heads -> TEST AUC.
All-heads probe: L2 logistic over one feature of all L*H heads (TRAIN fit, TEST AUC).

Confound checks (FAB comes mostly from unanswerable prompts, which have no evidence passage):
  evidence-presence  same features, REFUSAL rows from answerable vs unanswerable prompts
                     (same behaviour, only the presence of an evidence passage differs)
  answerable FAB     the FAB-vs-MIS probe applied to the few FAB rows from ANSWERABLE prompts
                     vs MIS (answerable FAB rows are excluded from the probe's training)

  venv/bin/python src/popqa_v4/07_two_axis_heads.py
"""

import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
R = ROOT / os.environ.get("V4_RES", "results/v4")
TOPK = 3
C, MIS, FAB = "CORRECT", "MISATTRIBUTION", "FABRICATION"
CONTRASTS = {"MIS_vs_C": (MIS, C), "FAB_vs_C": (FAB, C), "FAB_vs_MIS": (FAB, MIS)}
FEATS = ("D", "maxs", "H", "comp", "A")


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def head_feats(d):
    raw = d["raw"]
    N, L, H, K = raw.shape
    A = raw.sum(-1)
    P = raw / np.maximum(A[..., None], 1e-8)
    ci = (d["cited"] - 1)[:, None, None, None]
    D = np.take_along_axis(P, np.broadcast_to(ci, (N, L, H, 1)), -1)[..., 0]
    Pn = P.copy()
    np.put_along_axis(Pn, np.broadcast_to(ci, (N, L, H, 1)), -1.0, -1)
    return {"D": D.reshape(N, -1), "maxs": P.max(-1).reshape(N, -1),
            "H": (-(P * np.log(P + 1e-12)).sum(-1)).reshape(N, -1),
            "comp": Pn.max(-1).reshape(N, -1), "A": A.reshape(N, -1)}, (L, H)


def main():
    out = {}
    for pos, f in (("pre", "attn_chat_pre.npz"), ("cite", "attn_chat.npz")):
        d = dict(np.load(R / f, allow_pickle=True))
        d.pop("pos", None)
        m = d["tf_ok"]
        d = {k: v[m] for k, v in d.items()}
        F, (L, H) = head_feats(d)
        lab, split = d["label"], d["split"]
        unans = np.char.find(d["src_file"].astype(str), "unans") >= 0
        tr, te = split == "train", split == "test"
        name = lambda j: f"L{j // H}H{j % H}"
        print("=" * 100 + f"\nposition: {pos}   rows {len(lab)}")
        res = {"top_heads": {}, "test_auc": {}, "probe": {}, "checks": {}}

        # ---- per-head selection on TRAIN, top-3 mean -> TEST
        print(f"{'contrast':11s} {'feat':5s} {'train':>6s} {'test':>6s}  heads (train AUC oriented)")
        for cn, (pos_l, neg_l) in CONTRASTS.items():
            mtr, mte = tr & np.isin(lab, [pos_l, neg_l]), te & np.isin(lab, [pos_l, neg_l])
            ytr, yte = (lab[mtr] == pos_l).astype(int), (lab[mte] == pos_l).astype(int)
            for ft in FEATS:
                X = F[ft]
                a = np.array([auc(ytr, X[mtr, j]) for j in range(X.shape[1])])
                score = np.abs(np.nan_to_num(a, nan=0.5) - 0.5)
                top = np.argsort(-score)[:TOPK]
                sign = np.where(a[top] >= 0.5, 1.0, -1.0)
                s = (X[:, top] * sign).mean(1)                       # orient each head, then average
                a_tr, a_te = auc(ytr, s[mtr]), auc(yte, s[mte])
                res["top_heads"][f"{cn}/{ft}"] = [[name(j), float(a[j])] for j in top]
                res["test_auc"][f"{cn}/{ft}"] = [a_tr, a_te]
                print(f"{cn:11s} {ft:5s} {a_tr:6.3f} {a_te:6.3f}  " + " ".join(f"{name(j)}({a[j]:.2f})" for j in top))

        # ---- all-heads probe per feature, FAB vs MIS; answerable FAB kept out of training
        print("\nall-heads L2 probe, FAB vs MIS (TRAIN fit without answerable FAB -> TEST AUC | answerable FAB vs MIS)")
        fm = np.isin(lab, [FAB, MIS])
        ans_fab = (lab == FAB) & ~unans
        for ft in FEATS + ("all",):
            X = np.concatenate([F[k] for k in FEATS], 1) if ft == "all" else F[ft]
            mtr = tr & fm & ~ans_fab
            mte = te & fm & ~ans_fab
            sc = StandardScaler().fit(X[mtr])
            clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(sc.transform(X[mtr]), lab[mtr] == FAB)
            p = clf.predict_proba(sc.transform(X))[:, 1]
            a_te = auc((lab[mte] == FAB).astype(int), p[mte])
            mm = (lab == MIS) | ans_fab                                   # answerable FAB vs all MIS
            a_af = auc((lab[mm] == FAB).astype(int), p[mm])
            res["probe"][ft] = {"test": a_te, "answerable_fab_vs_mis": a_af, "n_answerable_fab": int(ans_fab.sum())}
            print(f"  {ft:5s} test {a_te:.3f}   answerable FAB (n={ans_fab.sum()}) vs MIS {a_af:.3f}")

            # evidence-presence check on the same probe: REFUSAL rows, answerable vs unanswerable prompt
            mr = lab == "REFUSAL"
            a_ev = auc(unans[mr].astype(int), p[mr])
            res["probe"][ft]["refusal_unans_vs_ans"] = a_ev
            print(f"        same probe on REFUSAL rows, unanswerable vs answerable prompt: {a_ev:.3f}  "
                  f"(near 0.5 = probe does not just detect a missing evidence passage)")
        out[pos] = res
    json.dump(out, open(R / "two_axis_heads.json", "w"), indent=1, default=float)
    print(f"\nwrote {R / 'two_axis_heads.json'}")


if __name__ == "__main__":
    main()

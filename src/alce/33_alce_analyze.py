"""Does the PopQA dominance indicator transfer to ALCE-ASQA (5 documents, long answers)?

Heads are the PopQA critical heads (TV top-15 with source-tracking >= 0.7 on PopQA train):
L13H18, L17H24, L13H1 -- nothing is fit on ASQA.
  share_j   = attention on document j / attention on all 5 documents
  dominance = share_cited - max over the other 4 documents
Only citations whose forward pass reproduces the cited digit are used.
Reported for three units: every judged citation, the first marker of each sentence, and
sentences with exactly one marker. CIs: 1000x bootstrap clustered by answer (sample_id),
because one answer contributes several citations.
Baseline: output margin p(cited digit) - p(2nd digit) over the digits 1..5.
Binary use: error if dominance < tau, with tau taken from PopQA train (no ASQA tuning)
and, for reference, ASQA quantiles; flagged citations are abstained.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
CRIT = [(13, 18), (17, 24), (13, 1)]
POPQA_TAU = {"PopQA train 10% quantile": -0.067, "PopQA train medians midpoint": 0.161}


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def cluster_ci(y, s, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if 0 < y[pick].sum() < len(pick):
            vals.append(roc_auc_score(y[pick], s[pick]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(ROOT / "results/alce/asqa_attn.npz"))
    ap.add_argument("--out", default=str(ROOT / "results/alce/asqa_dominance.json"))
    args = ap.parse_args()
    z = dict(np.load(args.npz, allow_pickle=True))
    print(f"citations extracted {len(z['cited'])}; forward reproduces cited digit {z['agree'].mean():.3f}")
    m = z["agree"]
    z = {k: v[m] for k, v in z.items()}
    n = len(z["cited"])
    ar = np.arange(n)
    share = z["raw"] / np.maximum(z["raw"].sum(-1, keepdims=True), 1e-8)       # [n, L, H, 5]
    sh = np.mean([share[:, l, h] for l, h in CRIT], 0)                          # [n, 5]
    c = z["cited"] - 1
    other = sh.copy()
    other[ar, c] = -1
    dom_h = np.stack([share[:, l, h][ar, c] - np.max(np.where(np.arange(5)[None] == c[:, None], -1, share[:, l, h]), 1)
                      for l, h in CRIT], 1)
    D = dom_h.mean(1)
    head_target = other.argmax(1) + 1
    pd = z["p_digits"]
    pdo = pd.copy()
    pdo[ar, c] = -1
    margin = pd[ar, c] - pdo.max(1)
    oc, grp = z["outcome"], z["sample_id"]
    sup = [json.loads(s) for s in z["supported_by"]]

    res = {"n_used": int(n)}
    units = {"all citations": np.ones(n, bool), "first marker of sentence": z["occ"] == 0,
             "single-marker sentences": z["n_markers"] == 1}
    for uname, um in units.items():
        o, d, mg, g = oc[um], D[um], margin[um], grp[um]
        C, M, F = o == "CORRECT", o == "MISATTRIBUTION", o == "FABRICATION"
        E = ~C
        r = {"n": {k: int(v.sum()) for k, v in (("CORRECT", C), ("MIS", M), ("FAB", F))},
             "error_rate": float(E.mean())}
        print(f"\n== {uname}: C {C.sum()} / MIS {M.sum()} / FAB {F.sum()} (error rate {E.mean():.1%}) ==")
        print("   dominance median  C {:+.2f}  MIS {:+.2f}  FAB {:+.2f}".format(np.median(d[C]), np.median(d[M]), np.median(d[F])))
        for name, score in (("dominance", d), ("output margin", mg)):
            row = {}
            for lab, y, mm, sgn in (("err vs C", E, np.ones_like(E), -1), ("MIS vs C", M, C | M, -1),
                                    ("FAB vs C", F, C | F, -1), ("FAB vs MIS", F, M | F, +1)):
                a = auc(y[mm], sgn * score[mm])
                ci = cluster_ci(y[mm], sgn * score[mm], g[mm])
                row[lab] = {"auc": a, "ci": ci}
            r[name] = row
            print(f"   {name:13s} " + "  ".join(f"{k} {v['auc']:.3f} [{v['ci'][0]:.2f},{v['ci'][1]:.2f}]" for k, v in row.items()))
        if uname == "single-marker sentences":
            print("   binary: error if dominance < tau, flagged citations abstained")
            taus = dict(POPQA_TAU)
            for q in (0.05, 0.10, 0.20, 0.30):
                taus[f"ASQA {q:.0%} quantile"] = float(np.quantile(d, q))
            r["binary"] = {}
            for tn, t in taus.items():
                fl = d < t
                tp, fp = int((fl & E).sum()), int((fl & C).sum())
                kept = ~fl
                b = {"tau": t, "flagged": int(fl.sum()), "flag_rate": float(fl.mean()), "recall": tp / E.sum(),
                     "precision": tp / max(fl.sum(), 1), "mis_caught": int((fl & M).sum()), "fab_caught": int((fl & F).sum()),
                     "citation_precision_kept": float(C[kept].mean()), "base_precision": float(C.mean())}
                r["binary"][tn] = b
                print(f"     {tn:30s} tau {t:+.3f}: flag {fl.mean():5.1%}  error recall {b['recall']:.1%} "
                      f"(MIS {b['mis_caught']}/{M.sum()}, FAB {b['fab_caught']}/{F.sum()})  error precision {b['precision']:.1%}  "
                      f"citation precision {C.mean():.3f} -> {b['citation_precision_kept']:.3f}")
            supu = [s for s, k in zip(sup, um) if k]
            ht = head_target[um]
            acc = np.mean([ht[i] in supu[i] for i in np.where(M)[0]])
            r["head_target_supports_on_MIS"] = float(acc)
            print(f"   head-attended non-cited document is a supporting document on MIS: {acc:.1%} (random among 4: ~{np.mean([len(supu[i]) / 4 for i in np.where(M)[0]]):.1%})")
        res[uname] = r
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

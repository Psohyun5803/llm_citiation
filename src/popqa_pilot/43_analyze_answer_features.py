"""Does an answer-token feature (42) give a second axis separating FAB from MIS?

Joins af_{train,test}.npz with the citation-position dominance D (attn_{split}.npz, model_agrees
rows only, as in dominance_eval). All selection (head subsets, sign, thresholds, classifier) is
done on TRAIN; TEST AUCs carry bootstrap 95% CIs.

Scalar features: lex, lp_open, ent, pmi, dla_attn/dla_mlp sums and MLP fraction, src_mass and
copy averaged over (a) all heads, (b) top-10 "retrieval" heads = highest mean copy on TRAIN
CORRECT (uses no error labels), (c) top-10 heads by TRAIN FAB-vs-MIS AUC (supervised).
2D: multinomial logistic regression on (D, x) vs on D alone, TRAIN-fit (balanced), TEST confusion.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
_s = importlib.util.spec_from_file_location("de", Path(__file__).with_name("dominance_eval.py"))
de = importlib.util.module_from_spec(_s)
_s.loader.exec_module(de)
O3 = ("CORRECT", "MISATTRIBUTION", "FABRICATION")


def parse(h):
    l, hh = h[1:].split("H")
    return int(l), int(hh)


def load(split, res, crit):
    att, _ = de.load(str(res / f"attn_{split}.npz"))
    D = de.dominance(att, crit)
    dk = dict(zip(att["instance_key"], D))
    af = dict(np.load(res / f"answer_features/af_{split}.npz"))
    keep = np.array([k in dk for k in af["instance_key"]])
    af = {k: v[keep] for k, v in af.items()}
    af["D"] = np.array([dk[k] for k in af["instance_key"]], np.float32)
    return af


def auc(y, x):
    m = ~np.isnan(x)
    return roc_auc_score(y[m], x[m]) if len(set(y[m])) == 2 else np.nan


def boot(y, x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = ~np.isnan(x)
    y, x = y[m], x[m]
    i1, i0 = np.where(y)[0], np.where(~y)[0]
    v = [roc_auc_score(np.r_[np.ones(len(i1)), np.zeros(len(i0))], np.r_[x[rng.choice(i1, len(i1))], x[rng.choice(i0, len(i0))]]) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(ROOT / "results/llama31_8b_fixed"))
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    res = Path(a.res)
    ev = json.load(open(res / "dominance_eval.json"))
    crit = [parse(h) for h in ev["critical_heads"]]
    tr, te = load("train", res, crit), load("test", res, crit)

    # head subsets from TRAIN
    oc = tr["outcome"]
    ret = np.argsort(-np.nanmean(tr["copy"][oc == "CORRECT"], 0).ravel())[: a.k]
    mf = np.isin(oc, ["MISATTRIBUTION", "FABRICATION"])
    yf = oc[mf] == "FABRICATION"
    sup = {}
    for name in ("src_mass", "copy"):
        X = tr[name][mf].reshape(mf.sum(), -1)
        au = np.array([auc(yf, X[:, j]) for j in range(X.shape[1])])
        sup[name] = np.argsort(-np.abs(np.nan_to_num(au, nan=0.5) - 0.5))[: a.k]
        sup[name + "_sign"] = np.sign(au[sup[name]] - 0.5)
    H = tr["copy"].shape[2]
    heads = lambda idx: [f"L{i // H}H{i % H}" for i in idx]

    def scalars(d):
        f = {"D (citation)": d["D"], "lex overlap": d["lex"], "lp_open": d["lp_open"], "entropy": d["ent"],
             "PMI": d["lp_open_all"] - d["lp_closed_all"],
             "DLA attn": d["dla_attn"].sum(1), "DLA mlp": d["dla_mlp"].sum(1)}
        at, ml = d["dla_attn"].sum(1), d["dla_mlp"].sum(1)
        f["DLA mlp fraction"] = ml / (np.abs(at) + np.abs(ml) + 1e-6)
        for name in ("src_mass", "copy"):
            X = d[name].reshape(len(d["D"]), -1)
            f[f"{name} all heads"] = np.nanmean(X, 1)
            f[f"{name} retrieval top{a.k}"] = np.nanmean(X[:, ret], 1)
            f[f"{name} sup top{a.k}"] = np.nanmean(X[:, sup[name]] * sup[name + "_sign"], 1)
        return f

    ftr, fte = scalars(tr), scalars(te)
    L = [f"Answer-token features vs FAB/MIS, {res.name} (TRAIN-selected, TEST evaluated)",
         f"TRAIN n " + str({o[:4]: int((tr['outcome'] == o).sum()) for o in O3}) + "  TEST n " + str({o[:4]: int((te['outcome'] == o).sum()) for o in O3}),
         f"no answer tokens (NaN): train {int(np.isnan(tr['lp_open']).sum())} test {int(np.isnan(te['lp_open']).sum())}",
         f"retrieval heads (TRAIN CORRECT copy): {heads(ret)}",
         f"sup heads src_mass: {heads(sup['src_mass'])}", f"sup heads copy: {heads(sup['copy'])}", "",
         "AUC (oriented on TRAIN so >0.5 = TRAIN direction); TEST with bootstrap 95% CI",
         f"{'feature':26s} {'FvM train':>9s} {'FvM test [CI]':>24s} {'FvC test':>9s} {'MvC test':>9s}   medians TEST C / MIS / FAB"]
    out = {}

    def pair(d, f, a1, a0):
        m = np.isin(d["outcome"], [a1, a0])
        return d["outcome"][m] == a1, f[m]

    for name in ftr:
        y, x = pair(tr, ftr[name], "FABRICATION", "MISATTRIBUTION")
        s = 1.0 if auc(y, x) >= 0.5 else -1.0
        r = {}
        r["FvM_train"] = auc(y, s * x)
        y, x = pair(te, fte[name], "FABRICATION", "MISATTRIBUTION")
        r["FvM_test"] = auc(y, s * x)
        r["FvM_ci"] = boot(y, s * x).tolist()
        y, x = pair(te, fte[name], "FABRICATION", "CORRECT")
        r["FvC_test"] = max(auc(y, x), 1 - auc(y, x))
        y, x = pair(te, fte[name], "MISATTRIBUTION", "CORRECT")
        r["MvC_test"] = max(auc(y, x), 1 - auc(y, x))
        med = [np.nanmedian(fte[name][te["outcome"] == o]) for o in O3]
        out[name] = r | {"sign": s, "median_test": med}
        L.append(f"{name:26s} {r['FvM_train']:9.3f} {r['FvM_test']:9.3f} [{r['FvM_ci'][0]:.3f},{r['FvM_ci'][1]:.3f}] "
                 f"{r['FvC_test']:9.3f} {r['MvC_test']:9.3f}   " + " / ".join(f"{v:+.3f}" for v in med))

    # 2D: (D, best non-D feature by TRAIN FvM AUC) vs D alone
    cand = [n for n in ftr if n != "D (citation)"]
    best = max(cand, key=lambda n: out[n]["FvM_train"])
    L += ["", f"2D 3-class (multinomial logistic, balanced, TRAIN-fit): D alone vs D + other axes ('{best}' = best TRAIN FvM)"]

    def mat(d, f, names):
        X = np.c_[[f[n] for n in names]].T
        return X

    combos = [["D (citation)"], ["D (citation)", best], ["D (citation)", "PMI"], ["D (citation)", f"copy retrieval top{a.k}"],
              ["D (citation)", "PMI", f"copy retrieval top{a.k}", "DLA mlp fraction", "entropy"]]
    seen = []
    for names in combos:
        if names in seen:
            continue
        seen.append(names)
        Xtr = mat(tr, ftr, names)
        med = np.nanmedian(Xtr, 0)
        mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-9
        prep = lambda X: (np.where(np.isnan(X), med, X) - mu) / sd
        clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(prep(Xtr), tr["outcome"])
        pr = clf.predict(prep(mat(te, fte, names)))
        L.append(f"  features {names}")
        rec = {}
        for o in O3:
            m = te["outcome"] == o
            row = {p: int((pr[m] == p).sum()) for p in O3}
            rec[o] = row[o] / max(m.sum(), 1)
            L.append(f"    {o:15s} " + "  ".join(f"{p[:4]} {row[p]:5d}" for p in O3) + f" | recall {rec[o]:.2f}")
        out["3class_" + "+".join(names)] = rec
    txt = "\n".join(L)
    print(txt)
    (res / "answer_features/summary.log").write_text(txt + "\n")
    json.dump(out, open(res / "answer_features/summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

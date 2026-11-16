"""Probe every internal signal from 18_extract_internals.py (+ 14's source attention)
for (a) error vs CORRECT and (b) FABRICATION vs MISATTRIBUTION.

Protocol (no test information is used for any choice):
  - L2 logistic regression, class-balanced, features standardised on train
  - regularisation picked by 3-fold GroupKFold (groups = question id) on train
  - layer for the residual probes picked by train CV AUC
  - test AUC reported with a 1000x bootstrap 95% CI
  - (a) is trained on all train instances; its score is also evaluated on
    MIS-vs-CORRECT and FAB-vs-CORRECT subsets of test
  - (b) is trained on train errors only and evaluated on test errors
Only instances whose forward pass reproduces the cited digit are used.

Feature groups (digit-indexed values are aligned to the cited digit c):
  metadata    difficulty, distractor source, evidence position, cited position (one-hot)
  output      full-vocab entropy, top-1 prob, digit mass, p(c) among 1/2/3, margin, logit margin
  H_track3    H_source and A_source of L13H18, L17H24, L13H1
  attn_all    H_source and attention share on the cited source, every head (2048)
  logit_lens  per-layer digit logit-lens margin and p(c) (66)
  layer_dla   per-layer attn / MLP direct logit attribution margin and output norms (128)
  head_dla    per-head direct logit attribution margin and output norm (2048)
  scalars_all all of the above except metadata
  resid_tgt   residual stream before the citation digit, one probe per layer (4096)
  resid_pend  residual stream at "Answer:" (before any answer token), one probe per layer
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent.parent
TRACK3 = [(13, 18), (17, 24), (13, 1)]
LAMS = (1e-4, 1e-3, 1e-2, 1e-1)


def load_split(d, attn_path):
    fs = sorted(glob.glob(f"{d}/chunk_*.npz"))
    parts = [dict(np.load(f)) for f in fs]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    a = dict(np.load(attn_path, allow_pickle=True))
    pos = {k: i for i, k in enumerate(a["instance_key"])}
    idx = np.array([pos.get(k, -1) for k in out["instance_key"]])
    keep = (idx >= 0) & (out["final"][:, 9:12].argmax(1) + 1 == out["cited"])
    out = {k: v[keep] for k, v in out.items()}
    idx = idx[keep]
    out["attnH"], out["attnA"], out["attnraw"] = a["H"][idx], a["A"][idx], a["raw"][idx]
    out["_keep"] = keep
    return out, int((~keep).sum())


def align(x, c):
    """x [..., 3] digit-indexed, c [N] in 1..3 -> (value at c, max over others, mean over others)."""
    n = x.shape[0]
    ci = c - 1
    xc = np.take_along_axis(x, ci.reshape((n,) + (1,) * (x.ndim - 1)), -1)[..., 0]
    mask = np.ones_like(x, dtype=bool)
    np.put_along_axis(mask, ci.reshape((n,) + (1,) * (x.ndim - 1)), False, -1)
    xo = np.where(mask, x, np.nan)
    return xc, np.nanmax(xo, -1), np.nanmean(xo, -1)


def groups(d):
    n, c = len(d["cited"]), d["cited"]
    F = d["final"]
    pc, po, _ = align(F[:, 9:12], c)
    lc, lo, _ = align(F[:, 3:6], c)
    out = {"output": np.c_[F[:, 0], F[:, 1], F[:, 2], pc, pc - po, lc - lo]}
    out["H_track3"] = np.stack([d["attnH"][:, l, h] for l, h in TRACK3] + [d["attnA"][:, l, h] for l, h in TRACK3], 1)
    share = align(d["attnraw"] / np.maximum(d["attnA"][..., None], 1e-8), c)[0]
    out["attn_all"] = np.c_[d["attnH"].reshape(n, -1), share.reshape(n, -1)]
    lens = d["lens_digits"]
    lc, lo, _ = align(lens, c)
    e = np.exp(lens - lens.max(-1, keepdims=True))
    out["logit_lens"] = np.c_[lc - lo, align(e / e.sum(-1, keepdims=True), c)[0]]
    ac, _, am = align(d["attn_dla"], c)
    mc, _, mm = align(d["mlp_dla"], c)
    out["layer_dla"] = np.c_[ac - am, mc - mm, d["attn_norm"], d["mlp_norm"]]
    hc, _, hm = align(d["head_dla"], c)
    out["head_dla"] = np.c_[(hc - hm).reshape(n, -1), d["head_norm"].reshape(n, -1)]
    out["scalars_all"] = np.concatenate([out[k] for k in ("output", "attn_all", "logit_lens", "layer_dla", "head_dla")], 1)
    return out


def meta(d):
    return np.stack([d["difficulty"], d["distractor_source"], d["evidence"].astype(str), d["cited"].astype(str)], 1)


class Probe:
    def __init__(self, dev):
        self.dev = dev

    def fit(self, X, y, lam):
        X = torch.as_tensor(X, dtype=torch.float32, device=self.dev)
        y = torch.as_tensor(y, dtype=torch.float32, device=self.dev)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        wpos = (len(y) - y.sum()) / y.sum()
        sw = torch.where(y > 0, wpos, torch.ones_like(y))
        sw = sw / sw.mean()
        w = torch.zeros(X.shape[1], device=self.dev, requires_grad=True)
        b = torch.zeros(1, device=self.dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = X @ w + b
            loss = (sw * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).mean() + lam * (w ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        self.w, self.b = w.detach(), b.detach()
        return self

    def score(self, X):
        X = (torch.as_tensor(X, dtype=torch.float32, device=self.dev) - self.mu) / self.sd
        return (X @ self.w + self.b).cpu().numpy()


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def boot_ci(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            v.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def cv_fit(Xtr, ytr, gtr, dev):
    best, best_auc = None, -1
    for lam in LAMS:
        a = []
        for i, j in GroupKFold(3).split(Xtr, ytr, gtr):
            a.append(auc(ytr[j], Probe(dev).fit(Xtr[i], ytr[i], lam).score(Xtr[j])))
        if np.mean(a) > best_auc:
            best, best_auc = lam, float(np.mean(a))
    return Probe(dev).fit(Xtr, ytr, best), best, best_auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default=str(ROOT / "results/full/probe_internals.json"))
    args = ap.parse_args()
    dev = args.device

    tr, dtr = load_split(ROOT / "results/full/internals_train", ROOT / "results/full/attn_train.npz")
    te, dte = load_split(ROOT / "results/full/internals_test", ROOT / "results/full/attn_test.npz")
    ntr = {c: int((tr["outcome"] == c).sum()) for c in ("CORRECT", "MISATTRIBUTION", "FABRICATION")}
    nte = {c: int((te["outcome"] == c).sum()) for c in ("CORRECT", "MISATTRIBUTION", "FABRICATION")}
    print(f"train {ntr} (dropped {dtr}) | test {nte} (dropped {dte})", flush=True)

    Gtr, Gte = groups(tr), groups(te)
    enc = OneHotEncoder(handle_unknown="ignore").fit(meta(tr))
    Gtr["metadata"], Gte["metadata"] = enc.transform(meta(tr)).toarray(), enc.transform(meta(te)).toarray()

    yerr_tr, yerr_te = (tr["outcome"] != "CORRECT").astype(int), (te["outcome"] != "CORRECT").astype(int)
    em_tr, em_te = yerr_tr == 1, yerr_te == 1
    yfab_tr = (tr["outcome"][em_tr] == "FABRICATION").astype(int)
    yfab_te = (te["outcome"][em_te] == "FABRICATION").astype(int)
    nomis, nofab = te["outcome"] != "FABRICATION", te["outcome"] != "MISATTRIBUTION"
    res = {"n_train": ntr, "n_test": nte, "groups": {}, "resid_layers": {}}

    def evaluate(name, Xtr, Xte, store=True):
        p, lam, cv = cv_fit(Xtr, yerr_tr, tr["qid"], dev)
        s = p.score(Xte)
        r = {"dim": int(Xtr.shape[1]), "lam": lam, "cv_auc_train": cv,
             "auc_err": auc(yerr_te, s), "auc_err_ci": boot_ci(yerr_te, s),
             "auc_mis_vs_cor": auc(yerr_te[nomis], s[nomis]), "auc_fab_vs_cor": auc(yerr_te[nofab], s[nofab])}
        p2, lam2, cv2 = cv_fit(Xtr[em_tr], yfab_tr, tr["qid"][em_tr], dev)
        s2 = p2.score(Xte[em_te])
        r.update({"fab_vs_mis_lam": lam2, "fab_vs_mis_cv_train": cv2,
                  "auc_fab_vs_mis": auc(yfab_te, s2), "auc_fab_vs_mis_ci": boot_ci(yfab_te, s2)})
        if store:
            res["groups"][name] = r
        print(f"  {name:16s} dim={r['dim']:5d}  err AUC={r['auc_err']:.3f} [{r['auc_err_ci'][0]:.2f},{r['auc_err_ci'][1]:.2f}] "
              f"(cv {cv:.3f})  MISvC={r['auc_mis_vs_cor']:.3f} FABvC={r['auc_fab_vs_cor']:.3f}  "
              f"FABvMIS={r['auc_fab_vs_mis']:.3f} [{r['auc_fab_vs_mis_ci'][0]:.2f},{r['auc_fab_vs_mis_ci'][1]:.2f}] (cv {cv2:.3f})", flush=True)
        return r, s

    print("\n== feature groups (TEST) ==", flush=True)
    for name in ("metadata", "output", "H_track3", "attn_all", "logit_lens", "layer_dla", "head_dla", "scalars_all"):
        evaluate(name, Gtr[name], Gte[name])
    # unfitted reference: mean H of the 3 tracking heads (the Phase 2 score)
    s0 = Gte["H_track3"][:, :3].mean(1)
    res["groups"]["H_track3_mean_nofit"] = {"auc_err": auc(yerr_te, s0), "auc_err_ci": boot_ci(yerr_te, s0)}
    print(f"  H_track3 mean (no fit) err AUC={res['groups']['H_track3_mean_nofit']['auc_err']:.3f}", flush=True)

    best = {}
    for pos in ("resid_tgt", "resid_pend"):
        print(f"\n== {pos}: one probe per layer (err vs CORRECT; FAB vs MIS) ==", flush=True)
        # same chunk order and filtering as load_split
        Rtr = np.concatenate([np.load(f)[pos] for f in sorted(glob.glob(str(ROOT / "results/full/internals_train/chunk_*.npz")))])[tr["_keep"]]
        Rte = np.concatenate([np.load(f)[pos] for f in sorted(glob.glob(str(ROOT / "results/full/internals_test/chunk_*.npz")))])[te["_keep"]]
        res["resid_layers"][pos] = {}
        for l in range(Rtr.shape[1]):
            r, s = evaluate(f"{pos}_L{l}", Rtr[:, l].astype(np.float32), Rte[:, l].astype(np.float32), store=False)
            res["resid_layers"][pos][l] = r
        bl = max(res["resid_layers"][pos], key=lambda l: res["resid_layers"][pos][l]["cv_auc_train"])
        bf = max(res["resid_layers"][pos], key=lambda l: res["resid_layers"][pos][l]["fab_vs_mis_cv_train"])
        best[pos] = {"err_layer_by_train_cv": bl, **{k: res["resid_layers"][pos][bl][k] for k in ("auc_err", "auc_err_ci")},
                     "fab_vs_mis_layer_by_train_cv": bf,
                     **{k: res["resid_layers"][pos][bf][k] for k in ("auc_fab_vs_mis", "auc_fab_vs_mis_ci")}}
        print(f"  -> {pos}: best layer by train CV (err) L{bl}: test AUC {best[pos]['auc_err']:.3f}; "
              f"(FAB vs MIS) L{bf}: test AUC {best[pos]['auc_fab_vs_mis']:.3f}", flush=True)
        del Rtr, Rte
    res["resid_best"] = best

    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

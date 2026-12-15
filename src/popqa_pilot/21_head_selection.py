"""Which head-selection criterion yields heads that separate CORRECT / MIS / FAB?

Data: train + test pooled (only instances whose forward pass reproduces the cited
digit), evaluated by 5-fold GroupKFold over question id. Head selection AND the
probe are fit inside each outer training fold only (nested), so every score is
out-of-fold. Pooling gives FAB n~66 / MIS n~271 instead of 14 / 62 on test alone.

Per-head features (6): H_source, A_source, attention share on the cited source,
max share on a non-cited source, direct-logit-attribution margin to the cited digit
(cited - mean of the others), head output norm.

Selection criteria (ranking of the 1024 heads, computed on the outer training fold):
  tv          Phase-1 ablation TV (fixed ranking from Phase 1 on 120 train instances)
  tv_track    TV ranking restricted to heads with source-tracking acc >= 0.7
  track       source-tracking accuracy on CORRECT (attention argmax source == cited)
  H_auc_err   univariate AUC of H_source, error vs CORRECT (max(AUC, 1-AUC))
  probe_err   per-head 6-feature logistic probe, inner 3-fold CV AUC, error vs CORRECT
  probe_fm    same, FAB vs MIS (trained on errors only)
  probe_combo mean rank of probe_err and probe_fm
For each criterion and k, a probe on the selected heads' features gives
  error vs CORRECT AUC (and the same score on MIS-vs-CORRECT, FAB-vs-CORRECT)
  FAB vs MIS AUC (probe trained on errors only)
with bootstrap 95% CIs over the pooled out-of-fold scores.
"""

import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent.parent
_spec = importlib.util.spec_from_file_location("p19", Path(__file__).with_name("19_probe_internals.py"))
p19 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p19)
KS = (1, 3, 5, 10, 20, 50, 1024)
CRITERIA = ("tv", "tv_track", "track", "H_auc_err", "probe_err", "probe_fm", "probe_combo")


def load(split):
    fs = sorted(glob.glob(str(ROOT / f"results/full/internals_{split}/chunk_*.npz")))
    keys = ("head_dla", "head_norm", "final", "instance_key", "qid", "outcome", "cited")
    parts = [{k: np.load(f)[k] for k in keys} for f in fs]
    d = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    a = dict(np.load(ROOT / f"results/full/attn_{split}.npz", allow_pickle=True))
    pos = {k: i for i, k in enumerate(a["instance_key"])}
    idx = np.array([pos.get(k, -1) for k in d["instance_key"]])
    keep = (idx >= 0) & (d["final"][:, 9:12].argmax(1) + 1 == d["cited"])
    d = {k: v[keep] for k, v in d.items()}
    idx = idx[keep]
    d["H"], d["A"], d["raw"] = a["H"][idx], a["A"][idx], a["raw"][idx]
    return d


def head_features(d):
    n, c = len(d["cited"]), d["cited"]
    share = d["raw"] / np.maximum(d["A"][..., None], 1e-8)                 # [n, L, H, 3]
    sc, so, _ = p19.align(share, c)
    hc, _, hm = p19.align(d["head_dla"], c)
    F = np.stack([d["H"], d["A"], sc, so, hc - hm, d["head_norm"]], -1)     # [n, L, H, 6]
    return F.reshape(n, -1, 6).astype(np.float32)                           # [n, 1024, 6]


def auc_batch(scores, y):
    """scores [B, n] torch, y [n] {0,1} torch -> AUC per row (average ranks for ties ignored)."""
    r = scores.argsort(1).argsort(1).float() + 1
    P, N = y.sum(), (1 - y).sum()
    return ((r * y).sum(1) - P * (P + 1) / 2) / (P * N)


def batched_lr_oof(F, y, groups, dev, lam=1e-2, folds=3):
    """Per-head logistic probe, out-of-fold scores via GroupKFold. F [n, B, f]. Returns AUC per head."""
    n, B, f = F.shape
    oof = torch.zeros(B, n, device=dev)
    yt = torch.as_tensor(y, dtype=torch.float32, device=dev)
    for i, j in GroupKFold(folds).split(np.zeros(n), y, groups):
        X = torch.as_tensor(F[i], device=dev).transpose(0, 1)               # [B, ni, f]
        mu, sd = X.mean(1, keepdim=True), X.std(1, keepdim=True) + 1e-6
        X = (X - mu) / sd
        yi = yt[i]
        wpos = (len(yi) - yi.sum()) / yi.sum()
        sw = torch.where(yi > 0, wpos, torch.ones_like(yi))
        sw = sw / sw.mean()
        w = torch.zeros(B, f, device=dev, requires_grad=True)
        b = torch.zeros(B, 1, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=100, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = torch.einsum("bnf,bf->bn", X, w) + b
            loss = (sw * torch.nn.functional.binary_cross_entropy_with_logits(z, yi.expand_as(z), reduction="none")).mean(1).sum() \
                + lam * (w ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        Xj = (torch.as_tensor(F[j], device=dev).transpose(0, 1) - mu) / sd
        with torch.no_grad():
            oof[:, j] = torch.einsum("bnf,bf->bn", Xj, w) + b
        del X, Xj
    return auc_batch(oof, yt).cpu().numpy()


def rank_heads(F, oc, cited, raw, H, groups, tv, dev):
    """Return {criterion: head order (best first)} computed on this data only."""
    err = (oc != "CORRECT").astype(int)
    cor = oc == "CORRECT"
    track = (raw[cor].argmax(-1) + 1 == cited[cor][:, None, None]).mean(0).ravel()
    tv_order = np.argsort(-tv)
    out = {"tv": tv_order,
           "tv_track": np.array([h for h in tv_order if track[h] >= 0.7] + [h for h in tv_order if track[h] < 0.7]),
           "track": np.argsort(-track)}
    Ht = torch.as_tensor(H.reshape(len(H), -1).T, device=dev)
    a = auc_batch(Ht, torch.as_tensor(err, dtype=torch.float32, device=dev)).cpu().numpy()
    out["H_auc_err"] = np.argsort(-np.maximum(a, 1 - a))
    pe = batched_lr_oof(F, err, groups, dev)
    em = err == 1
    pf = batched_lr_oof(F[em], (oc[em] == "FABRICATION").astype(int), groups[em], dev)
    out["probe_err"], out["probe_fm"] = np.argsort(-pe), np.argsort(-pf)
    rk = lambda o: np.argsort(o)  # position of each head in an order
    out["probe_combo"] = np.argsort(rk(out["probe_err"]) + rk(out["probe_fm"]))
    return out, {"track": track, "probe_err_auc": pe, "probe_fm_auc": pf, "H_auc": a}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(ROOT / "results/full/head_selection.json"))
    args = ap.parse_args()
    dev = args.device

    tr, te = load("train"), load("test")
    d = {k: np.concatenate([tr[k], te[k]]) for k in tr}
    F = head_features(d)
    oc, qid, n = d["outcome"], d["qid"], len(d["outcome"])
    tv = np.array(json.load(open(ROOT / "results/full/phase1_critical_heads.json"))["tv_grid"]).ravel()
    print(f"pooled: {dict(zip(*np.unique(oc, return_counts=True)))}", flush=True)

    err = (oc != "CORRECT").astype(int)
    em = err == 1
    yfm = (oc == "FABRICATION").astype(int)
    oof_err = {(c, k): np.zeros(n) for c in CRITERIA for k in KS}
    oof_fm = {(c, k): np.full(n, np.nan) for c in CRITERIA for k in KS}
    chosen = {c: [] for c in CRITERIA}

    for fo, (i, j) in enumerate(GroupKFold(5).split(np.zeros(n), err, qid)):
        orders, _ = rank_heads(F[i], oc[i], d["cited"][i], d["raw"][i], d["H"][i], qid[i], tv, dev)
        for c in CRITERIA:
            chosen[c].append(orders[c][:10].tolist())
            for k in KS:
                if k == 1024 and c != CRITERIA[0]:
                    continue  # all heads: same for every criterion, computed once below
                hs = np.sort(orders[c][:k])
                Xi, Xj = F[i][:, hs].reshape(len(i), -1), F[j][:, hs].reshape(len(j), -1)
                p, _, _ = p19.cv_fit(Xi, err[i], qid[i], dev)
                oof_err[(c, k)][j] = p.score(Xj)
                ei, ej = em[i], em[j]
                p2, _, _ = p19.cv_fit(Xi[ei], yfm[i][ei], qid[i][ei], dev)
                oof_fm[(c, k)][j[ej]] = p2.score(Xj[ej])
                if k == 1024:  # identical across criteria; compute once
                    for c2 in CRITERIA:
                        oof_err[(c2, k)][j] = oof_err[(c, k)][j]
                        oof_fm[(c2, k)][j[ej]] = oof_fm[(c, k)][j[ej]]
            print(f"  fold {fo} {c} done", flush=True)

    res = {"n": {k: int(v) for k, v in zip(*np.unique(oc, return_counts=True))}, "table": {}, "top10_per_fold": chosen}
    nomis, nofab = oc != "FABRICATION", oc != "MISATTRIBUTION"
    print("\n== pooled out-of-fold AUC (5-fold nested GroupKFold) ==")
    print(f"{'criterion':12s} {'k':>5s}  {'err-vs-COR':>18s} {'MIS-vs-COR':>10s} {'FAB-vs-COR':>10s}  {'FAB-vs-MIS':>18s}")
    for c in CRITERIA:
        for k in KS:
            s, s2 = oof_err[(c, k)], oof_fm[(c, k)][em]
            r = {"auc_err": p19.auc(err, s), "auc_err_ci": p19.boot_ci(err, s),
                 "auc_mis_vs_cor": p19.auc(err[nomis], s[nomis]), "auc_fab_vs_cor": p19.auc(err[nofab], s[nofab]),
                 "auc_fab_vs_mis": p19.auc(yfm[em], s2), "auc_fab_vs_mis_ci": p19.boot_ci(yfm[em], s2)}
            res["table"][f"{c}|{k}"] = r
            print(f"{c:12s} {k:5d}  {r['auc_err']:.3f} [{r['auc_err_ci'][0]:.2f},{r['auc_err_ci'][1]:.2f}] "
                  f"{r['auc_mis_vs_cor']:10.3f} {r['auc_fab_vs_cor']:10.3f}  "
                  f"{r['auc_fab_vs_mis']:.3f} [{r['auc_fab_vs_mis_ci'][0]:.2f},{r['auc_fab_vs_mis_ci'][1]:.2f}]", flush=True)

    # rankings on all pooled data, for reporting which heads each criterion picks
    orders, stats = rank_heads(F, oc, d["cited"], d["raw"], d["H"], qid, tv, dev)
    lh = lambda i: f"L{i // 32}H{i % 32}"
    res["top10_all"] = {}
    print("\n== top-10 heads per criterion (all data) ==")
    for c in CRITERIA:
        top = [int(h) for h in orders[c][:10]]
        res["top10_all"][c] = [{"head": lh(h), "tv": float(tv[h]), "track": float(stats["track"][h]),
                                "probe_err_auc": float(stats["probe_err_auc"][h]),
                                "probe_fm_auc": float(stats["probe_fm_auc"][h])} for h in top]
        print(f"  {c:12s} " + ", ".join(lh(h) for h in top))
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

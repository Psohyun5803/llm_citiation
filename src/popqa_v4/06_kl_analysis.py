"""KL / JS divergence features of the source-attention distribution vs entropy & dominance, v4.

Per head h, P_h = attention on the K sources renormalised (sum 1), q = model's restricted
citation distribution over digits 1..K (p_out). Head-level features:
  H        entropy of P_h                         (KL to uniform = ln K - H: same information)
  D        P_h[cited]                             dominance of the cited source
  KL_aq    KL(P_h || q)       attention vs output: high = the head looks elsewhere than the model cites
  KL_qa    KL(q || P_h)
  JS_aq    JS(P_h, q)
  KL_proto KL(P_h || proto_h[cited]), proto = mean P_h over TRAIN CORRECT rows citing the same number
           (conditioned on the model's own citation, so usable at inference without gold)
Set-level: mean of the head features over the selected heads, plus
  JS_heads generalized JS across the selected heads = H(mean P) - mean H(P)  (head disagreement)
Output-only baselines: q entropy, q margin (top1 - top2).

Head sets, chosen on TRAIN only:
  track   top-3 heads by argmax(P_h) == cited on TRAIN CORRECT
  sel:<feature>:<contrast>  top-3 heads by |TRAIN AUC - 0.5| of that head-level feature for the contrast
Contrasts: MIS vs C, FAB vs C, FAB vs MIS, ERR (MIS+FAB) vs C. TEST AUCs oriented on TRAIN
(> 0.5 = same direction as train). Logistic regression on TRAIN, scored on TEST:
base (H, D, q-margin on track heads) vs base + divergence features.

  venv/bin/python src/popqa_v4/06_kl_analysis.py results/v4/attn_chat.npz
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

EPS = 1e-6
CONTRASTS = {"MIS_vs_C": (["MISATTRIBUTION"], ["CORRECT"]),
             "FAB_vs_C": (["FABRICATION"], ["CORRECT"]),
             "FAB_vs_MIS": (["FABRICATION"], ["MISATTRIBUTION"]),
             "ERR_vs_C": (["MISATTRIBUTION", "FABRICATION"], ["CORRECT"])}
HEAD_FEATS = ("H", "D", "KL_aq", "KL_qa", "JS_aq", "KL_proto")
TOPK = 3


def ent(p, axis=-1):
    return -(p * np.log(p + 1e-12)).sum(axis)


def kl(p, q, axis=-1):
    p, q = p + EPS, q + EPS
    p, q = p / p.sum(axis, keepdims=True), q / q.sum(axis, keepdims=True)
    return (p * np.log(p / q)).sum(axis)


def js(p, q, axis=-1):
    m = (p + q) / 2
    return 0.5 * kl(p, m, axis) + 0.5 * kl(q, m, axis)


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def main():
    d = dict(np.load(sys.argv[1], allow_pickle=True))
    out_dir = Path(sys.argv[1]).parent
    tag = Path(sys.argv[1]).stem.removeprefix("attn_")          # attn_chat -> chat, attn_chat_pre -> chat_pre
    d.pop("pos", None)
    keep = d["tf_ok"]
    d = {k: v[keep] for k, v in d.items()}
    raw, q, lab, cited, split = d["raw"], d["p_out"], d["label"], d["cited"], d["split"]
    N, L, H, K = raw.shape
    P = raw / np.maximum(raw.sum(-1, keepdims=True), 1e-8)                       # [N, L, H, K]
    tr, te = split == "train", split == "test"
    print(f"rows {N} (tf_ok) | train {tr.sum()} test {te.sum()}")
    for s_, m in (("train", tr), ("test", te)):
        u, c = np.unique(lab[m], return_counts=True)
        print(f"  {s_}: " + "  ".join(f"{a}={b}" for a, b in zip(u, c)))

    # ---- head-level features [N, L, H]
    qb = q[:, None, None, :]
    proto = np.zeros((K, L, H, K), np.float32)
    for c in range(1, K + 1):
        m = tr & (lab == "CORRECT") & (cited == c)
        proto[c - 1] = P[m].mean(0) if m.any() else 1.0 / K
    F = {"H": ent(P),
         "D": np.take_along_axis(P, (cited - 1)[:, None, None, None].repeat(L, 1).repeat(H, 2), -1)[..., 0],
         "KL_aq": kl(P, qb), "KL_qa": kl(qb, P), "JS_aq": js(P, qb),
         "KL_proto": kl(P, proto[cited - 1])}

    # ---- head selection on TRAIN
    cor_tr = tr & (lab == "CORRECT")
    track_acc = (P[cor_tr].argmax(-1) + 1 == cited[cor_tr][:, None, None]).mean(0)   # [L, H]
    sets = {"track": [tuple(np.unravel_index(j, (L, H))) for j in np.argsort(-track_acc.ravel())[:TOPK]]}
    head_auc = {}
    for cn, (pos, neg) in CONTRASTS.items():
        m = tr & np.isin(lab, pos + neg)
        y = np.isin(lab[m], pos).astype(int)
        if not 0 < y.sum() < len(y):
            continue
        for f in HEAD_FEATS:
            X = F[f][m].reshape(m.sum(), -1)
            A = np.array([auc(y, X[:, j]) for j in range(L * H)]).reshape(L, H)
            head_auc[(f, cn)] = A
            top = np.argsort(-np.abs(np.nan_to_num(A, nan=0.5) - 0.5).ravel())[:TOPK]
            sets[f"sel:{f}:{cn}"] = [tuple(np.unravel_index(j, (L, H))) for j in top]
    print("track heads:", [f"L{l}H{h} ({track_acc[l, h]:.2f})" for l, h in sets["track"]])

    def set_feats(heads):
        li, hi = np.array([h[0] for h in heads]), np.array([h[1] for h in heads])
        out = {f: F[f][:, li, hi].mean(1) for f in HEAD_FEATS}
        Ps = P[:, li, hi]                                                         # [N, S, K]
        out["JS_heads"] = ent(Ps.mean(1)) - ent(Ps).mean(1)
        return out

    qs = np.sort(q, -1)
    OUT = {"q_entropy": ent(q), "q_margin": qs[:, -1] - qs[:, -2]}

    def oriented_test_auc(x, cn):
        pos, neg = CONTRASTS[cn]
        r = {}
        for s_, m0 in (("train", tr), ("test", te)):
            m = m0 & np.isin(lab, pos + neg)
            r[s_] = auc(np.isin(lab[m], pos).astype(int), x[m])
        sign = 1 if np.isnan(r["train"]) or r["train"] >= 0.5 else -1
        return r["train"], (r["test"] if sign > 0 else 1 - r["test"])

    res = {"track_heads": [f"L{l}H{h}" for l, h in sets["track"]], "auc": {}, "logreg": {}, "selected_heads": {}}
    print("\n=== TEST AUC (oriented on TRAIN); feature averaged over the TRACK heads")
    tf = {**set_feats(sets["track"]), **OUT}
    hdr = f"{'feature':12s}" + "".join(f"{cn:>18s}" for cn in CONTRASTS)
    print(hdr)
    for f, x in tf.items():
        line = f"{f:12s}"
        for cn in CONTRASTS:
            a_tr, a_te = oriented_test_auc(x, cn)
            res["auc"][f"track/{f}/{cn}"] = [a_tr, a_te]
            line += f"   {a_tr:.3f} -> {a_te:.3f}"
        print(line)

    print("\n=== TEST AUC with heads selected per (feature, contrast) on TRAIN")
    for cn in CONTRASTS:
        for f in HEAD_FEATS:
            key = f"sel:{f}:{cn}"
            if key not in sets:
                continue
            x = set_feats(sets[key])[f]
            a_tr, a_te = oriented_test_auc(x, cn)
            hs = [f"L{l}H{h}" for l, h in sets[key]]
            res["auc"][f"{key}"] = [a_tr, a_te]
            res["selected_heads"][key] = hs
            print(f"  {cn:10s} {f:9s} train {a_tr:.3f} test {a_te:.3f}  heads {hs}")
        key = f"sel:KL_aq:{cn}"
        if key in sets:
            x = set_feats(sets[key])["JS_heads"]
            a_tr, a_te = oriented_test_auc(x, cn)
            res["auc"][f"sel_KL_aq_heads/JS_heads/{cn}"] = [a_tr, a_te]
            print(f"  {cn:10s} JS_heads  train {a_tr:.3f} test {a_te:.3f}  (on the KL_aq heads)")

    print("\n=== logistic regression (TRAIN fit -> TEST AUC), track heads")
    base = ["H", "D", "q_margin"]
    div = ["KL_aq", "KL_qa", "JS_aq", "KL_proto", "JS_heads"]
    for cn, (pos, neg) in CONTRASTS.items():
        line = f"  {cn:10s}"
        for name, cols in (("base", base), ("+div", base + div), ("div only", div)):
            m_tr, m_te = tr & np.isin(lab, pos + neg), te & np.isin(lab, pos + neg)
            y_tr, y_te = np.isin(lab[m_tr], pos).astype(int), np.isin(lab[m_te], pos).astype(int)
            if not (0 < y_tr.sum() < len(y_tr) and 0 < y_te.sum() < len(y_te)):
                line += f"   {name} n/a"
                continue
            X = np.stack([tf[c] for c in cols], 1)
            sc = StandardScaler().fit(X[m_tr])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X[m_tr]), y_tr)
            a = roc_auc_score(y_te, clf.predict_proba(sc.transform(X[m_te]))[:, 1])
            res["logreg"][f"{cn}/{name}"] = a
            line += f"   {name} {a:.3f}"
        print(line)

    # per-head AUC maps for later plotting
    np.savez_compressed(out_dir / f"kl_head_auc_{tag}.npz", track_acc=track_acc,
                        **{f"{f}__{cn}": A for (f, cn), A in head_auc.items()})
    json.dump(res, open(out_dir / f"kl_analysis_{tag}.json", "w"), indent=1, default=float)
    print(f"\nwrote {out_dir / f'kl_analysis_{tag}.json'}, {out_dir / f'kl_head_auc_{tag}.npz'}")


if __name__ == "__main__":
    main()

"""95% confidence intervals and p-values for the reported results (CPU, from saved outputs).

Resampling unit = the question: PopQA v4 puts each question in 5 rows (evidence at positions 1-5), which are not
independent, so rows are resampled by question (cluster bootstrap, B = 2000) and paired comparisons are tested
with a cluster sign-flip permutation test (10,000 flips) on per-question differences. NQ / HotpotQA rows are one
question each, so the same code resamples rows there. Holm correction within each comparison family.

Every ratio metric is (sum of hits) / (sum of eligible rows), so per-question sums are enough:
  C_keep    C rows whose readout is the evidence
  MIS_fix   MIS rows whose readout is the evidence
  cit_acc   C + MIS rows whose readout is the evidence
  changed   rows whose readout differs from the unsteered readout
  rand_hit  rows whose random target differs from the unsteered readout: readout == random target

  venv/bin/python src/popqa_v4/21_stats.py   -> results/figures/stats.json
"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/figures/stats.json"
MODELS = {"Llama": "v4", "Qwen": "v4_qwen", "Mistral": "v4_mistral", "Gemma": "v4_gemma"}
B, NPERM = 2000, 10000
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- resampling helpers
def cluster_index(groups):
    u, inv = np.unique(groups, return_inverse=True)
    return len(u), inv


def csum(x, inv, Q):
    return np.bincount(inv, weights=np.asarray(x, dtype=float), minlength=Q)


class Boot:
    """bootstrap weights over Q clusters, shared by every metric of one data set (paired CIs)."""

    def __init__(self, Q):
        self.Q = Q
        self.W = rng.multinomial(Q, np.full(Q, 1 / Q), size=B).astype(float)     # B x Q
        self.S = rng.choice([-1.0, 1.0], size=(NPERM, Q))                         # sign flips

    def ratio(self, num, den):
        est = num.sum() / den.sum()
        bs = (self.W @ num) / np.maximum(self.W @ den, 1e-12)
        return est, bs

    def diff_test(self, num_a, num_b, den):
        """paired difference of two ratios with the same eligible rows: CI + sign-flip p."""
        d = num_a - num_b
        est = d.sum() / den.sum()
        bs = (self.W @ d) / np.maximum(self.W @ den, 1e-12)
        perm = self.S @ d
        p = (np.sum(np.abs(perm) >= abs(d.sum()) - 1e-9) + 1) / (NPERM + 1)
        return est, bs, p


def ci(bs):
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def fmt(est, bs):
    return {"est": round(float(est), 4), "ci95": ci(bs)}


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---------------------------------------------------------------- PopQA: script 19 rows
def load19(sub):
    by = {}
    for fn in sorted(glob.glob(str(ROOT / "results" / sub / "necessity*.jsonl"))):
        for l in open(fn):
            r = json.loads(l)
            k = r["instance_key"]
            if k not in by:
                by[k] = r
            else:
                by[k]["p"] = {**r["p"], **by[k]["p"]}
    return list(by.values())


def popqa_stats(sub):
    rows = load19(sub)
    Q, inv = cluster_index([r["instance_key"].split("::")[0] for r in rows])
    bt = Boot(Q)
    lab = np.array([r["label"] for r in rows])
    ev = np.array([r["evidence"] for r in rows])
    C, M = lab == "CORRECT", lab == "MISATTRIBUTION"
    conds = sorted({c for r in rows for c in r["p"]})
    am = {c: np.array([int(np.argmax(r["p"][c])) + 1 if c in r["p"] else -1 for r in rows]) for c in conds}
    has = {c: np.array([c in r["p"] for r in rows]) for c in conds}
    base = am["base"]
    rt = np.array([r["rand_target"] for r in rows])
    nontriv = rt != base
    tgt = np.array([r["target"] for r in rows])
    gate = np.array([r["p_mis"] >= 0.5 and r["p_mis"] >= r["p_fab"] for r in rows])

    def parts(new, ok):
        hit = (new == ev) & ok
        return {"C_keep": (csum(hit & C, inv, Q), csum(C & ok, inv, Q)),
                "MIS_fix": (csum(hit & M, inv, Q), csum(M & ok, inv, Q)),
                "cit_acc": (csum(hit & (C | M), inv, Q), csum((C | M) & ok, inv, Q)),
                "changed": (csum((new != base) & ok, inv, Q), csum(ok, inv, Q))}

    P = {c: parts(am[c], has[c]) for c in conds}
    for c in conds:
        if c.endswith(":rand"):
            ok = has[c] & nontriv
            P[c]["rand_hit"] = (csum((am[c] == rt) & ok, inv, Q), csum(ok, inv, Q))
    allok = np.ones(len(rows), bool)
    P["rewrite"] = parts(tgt, allok)
    P["rewrite_gated"] = parts(np.where(gate, tgt, base), allok)
    res = {"n_rows": len(rows), "n_questions": Q, "n_C": int(C.sum()), "n_MIS": int(M.sum()), "metrics": {}, "tests": {}}
    for c, d in P.items():
        res["metrics"][c] = {m: fmt(*bt.ratio(*v)) for m, v in d.items()}

    # paired comparisons (same rows, same denominators)
    fam = []

    def cmp(name, a, b, metric):
        if a not in P or b not in P or metric not in P[a] or metric not in P[b]:
            return
        if not np.array_equal(P[a][metric][1], P[b][metric][1]):
            return
        est, bs, p = bt.diff_test(P[a][metric][0], P[b][metric][0], P[a][metric][1])
        fam.append((name, {"metric": metric, "a": a, "b": b, "diff": round(float(est), 4), "ci95": ci(bs), "p": float(p)}))

    for other in ("READ5", "RANDM_0", "RETR10", "QRH10"):
        cmp(f"rand_hit b5: mover vs {other}", "steer:STEER10:5:rand", f"steer:{other}:5:rand", "rand_hit")
        cmp(f"MIS_fix b2: mover vs {other}", "steer:STEER10:2:head", f"steer:{other}:2:head", "MIS_fix")
    for other in ("READ5", "RANDM_0", "RANDM_1", "RANDM_2"):
        cmp(f"ablation changed: mover vs {other}", "abl:STEER10", f"abl:{other}", "changed")
    cmp("cit_acc: steer b2 vs base", "steer:STEER10:2:head", "base", "cit_acc")
    cmp("MIS_fix: steer b2 vs base", "steer:STEER10:2:head", "base", "MIS_fix")
    cmp("C_keep: steer b2 vs base", "steer:STEER10:2:head", "base", "C_keep")
    cmp("cit_acc: steer b2 vs rewrite (always)", "steer:STEER10:2:head", "rewrite", "cit_acc")
    cmp("cit_acc: steer b2 vs rewrite (gated)", "steer:STEER10:2:head", "rewrite_gated", "cit_acc")
    cmp("MIS_fix: steer b2 vs rewrite (gated)", "steer:STEER10:2:head", "rewrite_gated", "MIS_fix")
    cmp("C_keep: steer b2 vs rewrite (gated)", "steer:STEER10:2:head", "rewrite_gated", "C_keep")
    adj = holm([t["p"] for _, t in fam])
    for (n, t), a in zip(fam, adj):
        t["p_holm"] = float(a)
        res["tests"][n] = t
    return res


# ---------------------------------------------------------------- detection AUC (PRE3 D at pre)
def detection(sub):
    R = ROOT / "results" / sub
    z = np.load(R / "attn_chat_pre.npz", allow_pickle=True)
    heads = json.load(open(R / "kl_analysis_chat_pre.json"))["selected_heads"]["sel:D:MIS_vs_C"]
    lab, cited, sp, qid = z["label"], z["cited"], z["split"], z["qid"]
    ok = z["tf_ok"] & np.isin(lab, ["CORRECT", "MISATTRIBUTION"]) & (cited >= 1)
    raw = z["raw"]
    D = []
    for h in heads:
        l, k = (int(x) for x in h[1:].split("H"))
        Ph = raw[:, l, k].astype(float)
        Ph = Ph / np.clip(Ph.sum(-1, keepdims=True), 1e-12, None)
        D.append(np.take_along_axis(Ph, np.clip(cited - 1, 0, None)[:, None], 1)[:, 0])
    D = np.mean(D, 0)
    out = {"heads": heads}
    y_tr = (lab[ok & (sp == "train")] == "MISATTRIBUTION").astype(int)
    sign = -1 if auc(y_tr, D[ok & (sp == "train")]) < 0.5 else 1
    te = np.where(ok & (sp == "test"))[0]
    y, s = (lab[te] == "MISATTRIBUTION").astype(int), sign * D[te]
    Q, inv = cluster_index(qid[te])
    members = [np.where(inv == q)[0] for q in range(Q)]
    bs = []
    for _ in range(B):
        idx = np.concatenate([members[q] for q in rng.integers(0, Q, Q)])
        if 0 < y[idx].sum() < len(idx):
            bs.append(auc(y[idx], s[idx]))
    out.update({"auc_MIS_vs_C_test": fmt(auc(y, s), np.array(bs)), "n_test": int(len(te)), "n_MIS": int(y.sum()),
                "n_questions": int(Q)})
    return out


# ---------------------------------------------------------------- observational vs causal (Spearman, head permutation)
def spearman_perm(sub):
    from scipy.stats import spearmanr
    R = ROOT / "results" / sub
    s = np.load(R / "steermap.npz")
    fix = s["flip"][s["cls"] == "M"].mean(0).ravel()
    track = np.load(R / "kl_head_auc_chat.npz")["track_acc"].ravel()
    rho = spearmanr(track, fix).statistic
    perm = np.array([spearmanr(rng.permutation(track), fix).statistic for _ in range(2000)])
    return {"rho": round(float(rho), 4), "p_perm": float((np.sum(np.abs(perm) >= abs(rho)) + 1) / (len(perm) + 1)),
            "n_heads": int(len(fix))}


# ---------------------------------------------------------------- NQ / HotpotQA (44_litm_steer.py)
def litm_stats():
    out = {}
    files = sorted(glob.glob(str(ROOT / "results/litm_steer/nq*g*.0.jsonl"))) + \
        sorted(glob.glob(str(ROOT / "results/litm_steer/hotpot.0.jsonl")))
    for fn in files:
        setting = Path(fn).name.split(".")[0]
        recs = [json.loads(l) for q in sorted(glob.glob(str(ROOT / f"results/litm_steer/{setting}.*.jsonl"))) for l in open(q)]
        recs = [r for r in recs if r["events"]]
        n = len(recs)
        bt = Boot(n)
        inv = np.arange(n)
        base = np.array([r["label"]["base"]["outcome"] for r in recs])
        C, M = base == "CORRECT", base == "MISATTRIBUTION"
        e0 = [r["events"][0] for r in recs]
        evp = np.array([r["evidence_position"] for r in recs])
        b0 = np.array([e["base_digit"] for e in e0])
        rt = np.array([e["rand_target"] for e in e0])
        tg = np.array([e["target"] for e in e0])
        gate = np.array([e["p_mis"] >= 0.5 and e["p_mis"] >= e["p_fab"] for e in e0])
        conds = list(e0[0]["new"])
        new = {c: np.array([e["new"][c] for e in e0]) for c in conds}
        new.update({"base": b0, "rewrite": tg, "rewrite_gated": np.where(gate, tg, b0)})

        def parts(x):
            hit = x == evp
            return {"C_keep": (csum(hit & C, inv, n), csum(C, inv, n)), "MIS_fix": (csum(hit & M, inv, n), csum(M, inv, n)),
                    "cit_acc": (csum(hit & (C | M), inv, n), csum(C | M, inv, n))}
        P = {c: parts(x) for c, x in new.items() if not c.startswith("rand:")}
        for c in conds:
            if c.startswith("rand:"):
                P[c] = {"rand_hit": (csum(new[c] == rt, inv, n), csum(np.ones(n), inv, n))}
        P["reader_target_is_gold_MIS"] = {"rate": (csum((tg == evp) & M, inv, n), csum(M, inv, n))}
        r_ = {"n": n, "n_C": int(C.sum()), "n_MIS": int(M.sum()), "metrics": {}, "tests": {}}
        for c, d in P.items():
            r_["metrics"][c] = {m: fmt(*bt.ratio(*v)) for m, v in d.items()}
        fam = []
        for a, b_, m in (("rand:STEER10:5", "rand:READ5:5", "rand_hit"), ("rand:STEER10:5", "rand:RANDM_0:5", "rand_hit"),
                         ("steer:STEER10:2", "base", "cit_acc"), ("steer:STEER10:2", "rewrite", "cit_acc"),
                         ("steer:STEER10:2", "rewrite_gated", "cit_acc"), ("steer:STEER10:5", "rewrite", "cit_acc")):
            if a in P and b_ in P:
                est, bs, p = bt.diff_test(P[a][m][0], P[b_][m][0], P[a][m][1])
                fam.append((f"{m}: {a} vs {b_}", {"diff": round(float(est), 4), "ci95": ci(bs), "p": float(p)}))
        for (nm, t), a in zip(fam, holm([t["p"] for _, t in fam])):
            t["p_holm"] = float(a)
            r_["tests"][nm] = t
        out[setting] = r_
    return out


def main():
    res = {"settings": {"B": B, "NPERM": NPERM, "unit": "question"}, "popqa": {}, "detection": {}, "spearman": {}}
    for name, sub in MODELS.items():
        print(f"== {name}", flush=True)
        res["popqa"][name] = popqa_stats(sub)
        res["detection"][name] = detection(sub)
        res["spearman"][name] = spearman_perm(sub)
    res["litm"] = litm_stats()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

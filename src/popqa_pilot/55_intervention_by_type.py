"""Per-error-type intervention checks from saved outputs (no GPU), Llama-3.1-8B TEST.

Exp 1  MIS <- critical-head attention steering (44_attention_steer_causal.py output):
       at the citation position the heads' attention row is replaced by (1-b)*a + b*uniform(source k).
       (a) oracle direction: steer toward a source that supports the answer (judge supported_by);
           control: toward the other non-cited (non-supporting) source; rand_same / rand_any head sets.
       (b) deployable: gate D < tau (TRAIN quantile), steer toward the critical heads' argmax
           non-cited source; new citation = argmax of the restricted 1/2/3 softmax; judged with the
           support set (supported_by if judged, else {cited, evidence}); MIS fixed vs C broken.
Exp 2  unsupported citations <- abstain when answer-token source attention is low:
       score = mean over the top-10 heads (chosen on TRAIN: low source mass separates
       "answer correct & gold string in no source" from "answer correct & gold in cited source")
       of -src_mass over answer tokens (citation-first rows: sentence after the citation).
       Compared with D-based and random abstention at equal coverage.
Exp 3  FAB-R (wrong entity role, answer read from a source): separability check on what is labelled.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
MD = ROOT / "results/llama31_8b_fixed"
REF = ROOT / "data/llama_reference/llama_outcomes_v3_analysis_"
CRIT = [(13, 18), (17, 24), (13, 1)]
MANUAL = {"2871596::hard::1": "P", "364870::easy::2": "R", "6458781::hard::2": "I", "6458781::hard::3": "I", "191775::easy::2": "I",
          "3064464::hard::2": "P", "4510178::hard::2": "P", "155031::easy::2": "R", "561496::hard::2": "P", "1342774::easy::2": "R",
          "201590::hard::3": "I", "3527521::hard::1": "P", "4066277::hard::1": "P", "406821::hard::3": "R"}


def recs(split):
    return {json.loads(l)["instance_key"]: json.loads(l) for l in open(f"{REF}{split}.jsonl")}


def support(r):
    j = r.get("judge_v3")
    if j and j.get("supported_by") is not None:
        return set(j["supported_by"])
    if r["citation_outcome"] == "CORRECT":
        return {int(r["cited_position"]), int(r["evidence_position"])}
    return set()


def attn_feats(split):
    d = dict(np.load(MD / f"attn_{split}.npz", allow_pickle=True))
    s = d["raw"] / np.maximum(d["raw"].sum(-1, keepdims=True), 1e-8)
    sh = np.mean([s[:, l, h] for l, h in CRIT], 0)
    ar, c = np.arange(len(sh)), d["cited"] - 1
    vals = []
    for l, h in CRIT:
        x = s[:, l, h].copy()
        o = x.copy()
        o[ar, c] = -1
        vals.append(x[ar, c] - o.max(1))
    nc = sh.copy()
    nc[ar, c] = -1
    return {k: (float(np.mean(vals, 0)[i]), int(nc[i].argmax() + 1), bool(d["model_agrees"][i])) for i, k in enumerate(d["instance_key"])}


def exp1(R, A, Dtr):
    print("=" * 30, "Exp 1: MIS <- critical-head steering (citation position, teacher-forced)")
    rows = [json.loads(l) for l in open(MD / "steer_causal/steer_test.jsonl")]
    sets = ("critical", "rand_same", "rand_any")
    for beta in ("1.0", "0.5"):
        res = {s: {"good_fix": [], "good_dp": [], "bad_to": [], "bad_dp": []} for s in sets}
        n = 0
        for x in rows:
            if x["outcome"] != "MISATTRIBUTION":
                continue
            sup = support(R[x["instance_key"]])
            good = [k for k in x["targets"] if k in sup]
            bad = [k for k in x["targets"] if k not in sup]
            if not good:
                continue
            n += 1
            for s in sets:
                g = good[0]
                p = x["steer"][f"{s}|{beta}|{x['targets'].index(g)}"]
                res[s]["good_fix"].append(int(np.argmax(p)) + 1 in sup)
                res[s]["good_dp"].append(p[g - 1] - x["base"][g - 1])
                if bad:
                    b = bad[0]
                    p = x["steer"][f"{s}|{beta}|{x['targets'].index(b)}"]
                    res[s]["bad_to"].append(int(np.argmax(p)) + 1 == b)
                    res[s]["bad_dp"].append(p[b - 1] - x["base"][b - 1])
        print(f" beta {beta}: MIS rows with a supporting non-cited source: {n}")
        for s in sets:
            r = res[s]
            print(f"   {s:9s} toward SUPPORTING source: citation fixed {np.sum(r['good_fix']):3d}/{n} ({np.mean(r['good_fix']):.1%})  dp {np.mean(r['good_dp']):+.3f}"
                  f" | toward OTHER source: moved there {np.mean(r['bad_to']):.1%}  dp {np.mean(r['bad_dp']):+.3f}  (n {len(r['bad_to'])})")
    # deployable: D gate + head target
    print("\n deployable: steer critical heads toward their argmax non-cited source when D < tau (TEST, all outcomes)")
    by = {x["instance_key"]: x for x in rows}
    keys = [k for k in by if k in A]
    base_ok = np.array([R[k]["citation_outcome"] == "CORRECT" for k in keys])
    out = np.array([R[k]["citation_outcome"] for k in keys])
    D = np.array([A[k][0] for k in keys])
    print(f"   rows {len(keys)} (C {int((out == 'CORRECT').sum())} / MIS {int((out == 'MISATTRIBUTION').sum())} / FAB {int((out == 'FABRICATION').sum())}),"
          f" citation precision before {base_ok.mean():.4f}")
    for beta in ("1.0", "0.5"):
        for q in (0.02, 0.05, 0.10, 0.20):
            tau = float(np.quantile(Dtr, q))
            new_ok = base_ok.copy()
            fixed = broken = changed = 0
            for i, k in enumerate(keys):
                if D[i] >= tau:
                    continue
                x, tgt = by[k], A[k][1]
                p = x["steer"][f"critical|{beta}|{x['targets'].index(tgt)}"]
                new = int(np.argmax(p)) + 1
                if new == x["cited"]:
                    continue
                changed += 1
                ok = new in support(R[k])
                fixed += (not base_ok[i]) and ok
                broken += base_ok[i] and not ok
                new_ok[i] = ok
            print(f"   beta {beta} D<q{q:4.0%} (tau {tau:+.2f}): citation changed {changed:4d}  errors fixed {fixed:3d}  C broken {broken:4d}"
                  f"  net {fixed - broken:+4d}  precision {base_ok.mean():.4f} -> {new_ok.mean():.4f}")


def merged_af(split):
    af = dict(np.load(MD / f"answer_features/af_{split}.npz", allow_pickle=True))
    cf = dict(np.load(MD / f"answer_features/af_{split}_cf.npz", allow_pickle=True))
    ci = {k: i for i, k in enumerate(cf["instance_key"])}
    nan = np.isnan(af["src_mass"].reshape(len(af["src_mass"]), -1)).any(1)
    for t in np.where(nan)[0]:
        k = af["instance_key"][t]
        if k in ci:
            af["src_mass"][t] = cf["src_mass"][ci[k]]
    return af


def param_label(R, keys):
    lab = []
    for k in keys:
        r = R[k]
        g = r["answer"].lower()
        src = [x.lower() for x in r["sources"]]
        ac = bool((r.get("judge_v2") or {}).get("answer_correct"))
        cp = r["cited_position"]
        lab.append("param" if ac and not any(g in x for x in src) else "ctx" if ac and 1 <= cp <= 3 and g in src[cp - 1] else "other")
    return np.array(lab)


def exp2(Rtr, Rte, A):
    print("\n" + "=" * 30, "Exp 2: abstain when answer-token source attention is low")
    atr, ate = merged_af("train"), merged_af("test")
    Xtr = atr["src_mass"].reshape(len(atr["src_mass"]), -1)
    Xte = ate["src_mass"].reshape(len(ate["src_mass"]), -1)
    ltr = param_label(Rtr, atr["instance_key"])
    m = np.isin(ltr, ["param", "ctx"]) & ~np.isnan(Xtr).any(1)
    y = ltr[m] == "param"
    auc = np.array([roc_auc_score(y, -Xtr[m][:, c]) for c in range(Xtr.shape[1])])
    top = np.argsort(-auc)[:10]
    print("   heads (TRAIN):", " ".join(f"L{c // 32}H{c % 32}" for c in top))
    keys = ate["instance_key"]
    ok = np.isin(keys, list(A))
    keys, Xte = keys[ok], Xte[ok]
    S = -np.nanmean(Xte[:, top], 1)
    S = np.where(np.isnan(S), np.nanmedian(S), S)
    Strain = -np.nanmean(Xtr[:, top], 1)
    out = np.array([Rte[k]["citation_outcome"] for k in keys])
    C = out == "CORRECT"
    D = np.array([A[k][0] for k in keys])
    man = np.array([MANUAL.get(k, "") for k in keys])
    print(f"   TEST rows {len(keys)}: C {C.sum()} / MIS {(out == 'MISATTRIBUTION').sum()} / FAB {(out == 'FABRICATION').sum()}  unsupported-citation rate {1 - C.mean():.4f}")
    lte = param_label(Rte, keys)
    mm = np.isin(lte, ["param", "ctx"])
    print(f"   sanity: TEST AUC param vs ctx {roc_auc_score(lte[mm] == 'param', S[mm]):.3f}")
    zS = (S - np.nanmedian(Strain)) / np.nanstd(Strain)
    Dtr_q = None
    rng = np.random.default_rng(0)
    print(f"   {'policy':34s} {'cover':>6s} {'unsupported kept':>16s} {'MIS abst':>9s} {'FAB abst':>9s} {'FAB-P/I':>8s} {'FAB-R':>6s} {'C abst':>7s}")
    for q in (0.05, 0.10, 0.20):
        k_ = int(round(q * len(keys)))
        for name, score in (("low source attn (param score)", S), ("low D (critical heads)", -D),
                            ("combined z(param) - z(D)", zS - (D - np.median(D)) / D.std()), ("random", rng.random(len(keys)))):
            fl = np.zeros(len(keys), bool)
            fl[np.argsort(-score)[:k_]] = True
            keep = ~fl
            print(f"   abstain {q:4.0%} {name:25s} {keep.mean():6.1%} {int((keep & ~C).sum()):5d} ({1 - C[keep].mean():.4f})"
                  f" {int((fl & (out == 'MISATTRIBUTION')).sum()):5d}/{(out == 'MISATTRIBUTION').sum()}"
                  f" {int((fl & (out == 'FABRICATION')).sum()):5d}/{(out == 'FABRICATION').sum()}"
                  f" {int((fl & np.isin(man, ['P', 'I'])).sum()):5d}/10 {int((fl & (man == 'R')).sum()):4d}/4 {int((fl & C).sum()):7d}")
        print()
    return keys, zS, D, man, out


def exp3(keys, zS, D, man, out, R):
    print("=" * 30, "Exp 3: FAB-R (answer read from a source, wrong entity role) -- is it separable?")
    C = out == "CORRECT"
    ac = np.array([bool((R[k].get("judge_v2") or {}).get("answer_correct")) for k in keys])
    for nm, mk in (("FAB-R (manual)", man == "R"), ("FAB-P/I (manual)", np.isin(man, ["P", "I"])), ("MIS", out == "MISATTRIBUTION"),
                   ("C, answer correct", C & ac), ("C, answer wrong (judge)", C & ~ac)):
        print(f"   {nm:26s} n {mk.sum():5d}  param z median {np.median(zS[mk]):+.2f}  D median {np.median(D[mk]):+.2f}")
    r_like = (zS < 0) & (D > 0)
    print(f"   region (param z < 0, D > 0): FAB-R {int((r_like & (man == 'R')).sum())}/4, FAB-P/I {int((r_like & np.isin(man, ['P', 'I'])).sum())}/10,"
          f" C {int((r_like & C).sum())} ({(r_like & C).sum() / C.sum():.0%} of C) -> FAB-R sits inside the bulk of CORRECT")


def main():
    Rtr, Rte = recs("train"), recs("test")
    Atr, Ate = attn_feats("train"), attn_feats("test")
    Dtr = np.array([v[0] for v in Atr.values() if v[2]])
    exp1(Rte, Ate, Dtr)
    keys, zS, D, man, out = exp2(Rtr, Rte, Ate)
    exp3(keys, zS, D, man, out, Rte)


if __name__ == "__main__":
    main()

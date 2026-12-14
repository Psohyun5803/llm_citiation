"""Critical-head-guided citation reranking (offline, CPU).

Instead of replacing the cited source c with the critical heads' source t (48: breaks many
CORRECT rows), every candidate source s is rescored:

  Score(s) = log p(s) + lambda * g(D) * A(s)          new citation = argmax_s Score(s)

  log p(s)  restricted log-softmax over the digit tokens 1/2/3 at the citation position
  A(s)      mean attention share of the critical heads (L13H18, L17H24, L13H1) on source s
  D         dominance of the cited source (A(c) - max_{k != c} A(k))
  g(D)      gate: 'hard'  1[D < tau]      'linear'  max(0, tau - D)
  kappa     extra condition: the head's top non-cited source must have A >= kappa

All of (gate, lambda, tau, kappa) are picked on TRAIN (fewest unsupported citations), then
reported on TEST. A citation is correct if the source is in the judge's supported_by, else
{cited, evidence} for CORRECT rows (same rule as 48_citation_swap_sim.py); FAB rows have no
supporting source. No abstention: coverage stays 100%.

  venv/bin/python src/popqa_pilot/59_head_guided_rerank.py --attn-dir results/full          # pre-fix spans
  venv/bin/python src/popqa_pilot/59_head_guided_rerank.py --attn-dir results/llama31_8b_fixed
"""

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
CRIT = [(13, 18), (17, 24), (13, 1)]


def read_jsonl(p):
    p = Path(p)
    if not p.exists():
        p = Path(str(p) + ".gz")
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt") as f:
        return {(r := json.loads(l))["instance_key"]: r for l in f}


def prepare(npz, outcomes):
    d = dict(np.load(npz, allow_pickle=True))
    m = d["model_agrees"]
    d = {k: v[m] for k, v in d.items()}
    s = d["raw"] / np.maximum(d["raw"].sum(-1, keepdims=True), 1e-8)
    A = np.mean([s[:, l, h] for l, h in CRIT], 0)                           # [n, 3]
    n = len(A)
    ar, c = np.arange(n), d["cited"] - 1
    D = np.mean([s[:, l, h][ar, c] - np.where(np.eye(3, dtype=bool)[c], -1, s[:, l, h]).max(1) for l, h in CRIT], 0)
    recs = read_jsonl(outcomes)
    ok = np.zeros((n, 3), bool)                                             # ok[i, k]: source k+1 supports row i
    for i, key in enumerate(d["instance_key"]):
        j = recs[key].get("judge_v3")
        if j and j.get("supported_by") is not None:
            sup = set(j["supported_by"])
        elif d["outcome"][i] == "CORRECT":
            sup = {int(d["cited"][i]), int(d["evidence"][i])}
        else:
            sup = set()
        for k in sup:
            if k in (1, 2, 3):
                ok[i, k - 1] = True
    logp = np.log(np.maximum(d["p_digits"], 1e-12))
    Anc = np.where(np.eye(3, dtype=bool)[c], -1, A)
    return {"A": A, "D": D, "logp": logp, "ok": ok, "c": c, "Atop_nc": Anc.max(1), "out": d["outcome"]}


def apply(x, gate, lam, tau, kappa):
    g = (x["D"] < tau).astype(float) if gate == "hard" else np.maximum(0.0, tau - x["D"])
    g = g * (x["Atop_nc"] >= kappa)
    new = (x["logp"] + lam * g[:, None] * x["A"]).argmax(1)
    ar = np.arange(len(new))
    C, M, F = (x["out"] == o for o in ("CORRECT", "MISATTRIBUTION", "FABRICATION"))
    changed = new != x["c"]
    good = x["ok"][ar, new]
    return {"changed": int(changed.sum()), "C_changed": int((changed & C).sum()),
            "C_broken": int((changed & C & ~good).sum()), "MIS_fixed": int((changed & M & good).sum()),
            "MIS_n": int(M.sum()), "errors": int((~good).sum()), "precision": float(good.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attn-dir", default=str(ROOT / "results/llama31_8b_fixed"))
    ap.add_argument("--ref", default=str(ROOT / "data/llama_reference/llama_outcomes_v3_analysis_"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ad = Path(a.attn_dir)
    tr = prepare(ad / "attn_train.npz", a.ref + "train.jsonl")
    te = prepare(ad / "attn_test.npz", a.ref + "test.jsonl")
    out = Path(a.out) if a.out else ROOT / "results/llama31_8b_fixed/rerank" / f"rerank_{ad.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    taus = sorted(set(np.quantile(tr["D"], [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]).round(3).tolist())) + [9.0]
    grid = list(itertools.product(["hard", "linear"], [0.25, 0.5, 1, 2, 4, 8, 16, 64], taus, [0.0, 0.4, 0.5, 0.6, 0.7]))
    base_tr, base_te = apply(tr, "hard", 0, 0, 0), apply(te, "hard", 0, 0, 0)
    print(f"attention from {ad} | TRAIN n {len(tr['D'])} errors {base_tr['errors']} prec {base_tr['precision']:.4f} | "
          f"TEST n {len(te['D'])} errors {base_te['errors']} prec {base_te['precision']:.4f}")
    print("tau grid (TRAIN D quantiles 1/2/5/10/20/30/50%, then 'always'):", taus)

    rows = []
    for gate, lam, tau, kappa in grid:
        r_tr, r_te = apply(tr, gate, lam, tau, kappa), apply(te, gate, lam, tau, kappa)
        rows.append({"gate": gate, "lam": lam, "tau": tau, "kappa": kappa, "train": r_tr, "test": r_te})
    rows.sort(key=lambda r: (r["train"]["errors"], r["train"]["changed"]))

    def line(r):
        t, s = r["train"], r["test"]
        return (f"  {r['gate']:6s} lam {r['lam']:>5} tau {r['tau']:>+6.3f} kappa {r['kappa']:.1f} | TRAIN err {t['errors']:4d} "
                f"(MIS fix {t['MIS_fixed']:3d}/{t['MIS_n']} C brk {t['C_broken']:3d}) | TEST changed {s['changed']:4d} "
                f"MIS fix {s['MIS_fixed']:2d}/{s['MIS_n']} C brk {s['C_broken']:3d} err {s['errors']:3d} prec {s['precision']:.4f}")

    print("\nTop 10 configurations by TRAIN errors (TEST shown for each; the first line is the TRAIN-selected policy):")
    for r in rows[:10]:
        print(line(r))
    print("\nReference points (TEST):")
    for name, cfg in [("swap-like: hard, lam 64, D<q5%, kappa 0", ("hard", 64, taus[2], 0.0)),
                      ("swap-like: hard, lam 64, D<q10%, kappa 0", ("hard", 64, taus[3], 0.0)),
                      ("no gate: lam 1, always", ("hard", 1, 9.0, 0.0)),
                      ("no gate: lam 4, always", ("hard", 4, 9.0, 0.0))]:
        r = next(x for x in rows if (x["gate"], x["lam"], x["tau"], x["kappa"]) == cfg)
        print(f"  {name:42s}" + line(r)[2:].split("|", 1)[1])
    print("\nBest net gain on TRAIN with at most 1% of rows changed:")
    small = [r for r in rows if r["train"]["changed"] <= 0.01 * len(tr["D"])]
    for r in small[:5]:
        print(line(r))
    json.dump({"attn_dir": str(ad), "base": {"train": base_tr, "test": base_te}, "taus": taus, "rows": rows}, open(out, "w"))
    print("\nwrote", out)


if __name__ == "__main__":
    main()

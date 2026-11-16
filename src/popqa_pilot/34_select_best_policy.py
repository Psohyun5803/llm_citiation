"""Lookback-Lens-style selection among candidate citations, gated by dominance (PopQA TEST).

Indicator heads: critical heads L13H18, L17H24, L13H1. For each candidate source k,
  D_k = share_k - max_{j != k} share_j      (mean over the 3 heads)
Policy "select-best" at threshold tau (tau fixed from the PopQA TRAIN distribution of D_c):
  if D_c >= tau                    -> keep the model's citation c
  else cite argmax_k D_k           (= the head-attended source; equals c when c is the
                                     most-attended source, so such citations are kept)
Compared with
  always-switch : D_c < tau -> cite the most-attended NON-cited source
  abstain       : D_c < tau -> drop the citation
The new citation is produced either by replacing the digit (readout) or by head-output
steering of the 3 heads toward it (alpha = 4, recorded in steer_tv_test.jsonl).
A changed citation is correct iff it is in judge supported_by (CORRECT rows from
29_judge_supported_by.py, MIS rows from 05c; FAB rows have none).
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
_s = importlib.util.spec_from_file_location("p21", Path(__file__).with_name("21_head_selection.py"))
p21 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p21)
CRIT = [(13, 18), (17, 24), (13, 1)]


def shares(d):
    s = d["raw"] / np.maximum(d["A"][..., None], 1e-8)
    return np.mean([s[:, l, h] for l, h in CRIT], 0)          # [n, 3]


def dom_all(sh):
    """D_k for every candidate k: share_k - max over the others."""
    out = np.zeros_like(sh)
    for k in range(sh.shape[1]):
        o = np.delete(sh, k, axis=1)
        out[:, k] = sh[:, k] - o.max(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steer", default=str(ROOT / "results/full/steer_tv_test.jsonl"))
    ap.add_argument("--supported", default=str(ROOT / "data/popqa_full/supported_by_test_correct.jsonl"))
    ap.add_argument("--alpha", default="4.0")
    ap.add_argument("--out", default=str(ROOT / "results/full/select_best_policy.json"))
    args = ap.parse_args()

    tr, te = p21.load("train"), p21.load("test")
    Dtr_all, Dte_all = dom_all(shares(tr)), dom_all(shares(te))
    ar_tr, ar_te = np.arange(len(tr["cited"])), np.arange(len(te["cited"]))
    Dc_tr = Dtr_all[ar_tr, tr["cited"] - 1]
    Dc_te = Dte_all[ar_te, te["cited"] - 1]
    best = Dte_all.argmax(1) + 1
    oth = Dte_all.copy()
    oth[ar_te, te["cited"] - 1] = -9
    best_other = oth.argmax(1) + 1
    info = {k: (dc, b, bo) for k, dc, b, bo in zip(te["instance_key"], Dc_te, best, best_other)}

    sup = {json.loads(l)["instance_key"]: json.loads(l)["supported_by"] for l in open(args.supported)}
    rows = [json.loads(l) for l in open(args.steer)]
    rows = [r for r in rows if int(np.argmax(r["base"])) + 1 == r["cited"] and r["instance_key"] in info]
    for r in rows:
        if r["outcome"] == "CORRECT":
            r["supported_by"] = sup.get(r["instance_key"], [r["cited"]])
    n = len(rows)
    oc = np.array([r["outcome"] for r in rows])
    base_ok = oc == "CORRECT"
    print(f"{n} test citations: {dict(zip(*np.unique(oc, return_counts=True)))}; baseline precision {base_ok.mean():.4f} "
          f"(wrong {(~base_ok).sum()})")

    taus = {f"train {q:.0%} quantile": float(np.quantile(Dc_tr, q)) for q in (0.01, 0.05, 0.10, 0.20, 0.30)}
    taus["train medians midpoint"] = 0.161
    taus = dict(sorted(taus.items(), key=lambda x: x[1]))

    def outcome(i, new):
        r = rows[i]
        if new == r["cited"]:
            return base_ok[i]
        return new in (r["supported_by"] or [])

    def steer_result(i, t):
        p = rows[i]["steer"][f"tvtrack3|{args.alpha}|{t}"]
        return int(np.argmax(p)) + 1

    res = {}
    print(f"\n{'tau':34s} {'policy':28s} {'flag':>5s} {'changed':>7s} {'fixed':>5s} {'broken':>6s} {'abst':>5s} "
          f"{'wrong':>5s} {'precision':>9s}")
    for tn, t in taus.items():
        for pol in ("abstain", "always-switch/readout", "always-switch/steer", "select-best/readout", "select-best/steer"):
            ok = wrong = ab = fixed = broken = changed = flag = 0
            for i, r in enumerate(rows):
                dc, b, bo = info[r["instance_key"]]
                if dc >= t:
                    ok += base_ok[i]; wrong += not base_ok[i]
                    continue
                flag += 1
                if pol == "abstain":
                    ab += 1
                    continue
                tgt = bo if pol.startswith("always") else b
                if tgt == r["cited"]:
                    new = r["cited"]
                elif pol.endswith("readout"):
                    new = tgt
                else:
                    new = steer_result(i, tgt)
                good = outcome(i, new)
                changed += new != r["cited"]
                ok += good; wrong += not good
                fixed += good and not base_ok[i]
                broken += base_ok[i] and not good
            prec = ok / max(ok + wrong, 1)
            res[f"{tn}|{pol}"] = {"tau": t, "flagged": flag, "changed": changed, "fixed": fixed, "broken": broken,
                                  "abstain": ab, "wrong": wrong, "precision": prec}
            print(f"{tn + f' ({t:+.3f})':34s} {pol:28s} {flag:5d} {changed:7d} {fixed:5d} {broken:6d} {ab:5d} {wrong:5d} {prec:9.4f}")
        print()
    Path(args.out).write_text(json.dumps(res, indent=2, default=lambda o: o.item()))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

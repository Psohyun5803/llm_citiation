"""Summarize interventions B (ablation) and C (steering) from 09_head_intervene.py (TEST rows).

Per condition (citation = argmax of the digit distribution):
  acc_ans   C + MIS rows: citation == evidence
  C_keep    C rows still citing the evidence          MIS_fix  MIS rows now citing the evidence
  flip      rows whose citation differs from the unmodified run (base)
  p_ev      mean probability of the evidence digit (C + MIS rows)
  hit_tgt   steering only: citation == the steering target (all rows incl. FAB)
Gated steering: apply the steered run only where the offline detector (08, PRE heads) says MIS
(p_mis >= 0.5 and p_mis >= p_fab); elsewhere keep base.

  venv/bin/python src/popqa_v4/10_intervene_summary.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent.parent / os.environ.get("V4_RES", "results/v4")


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "intervene_BC"          # stage 2: intervene_S2
    out_json = R / ("intervention_BC.json" if pat == "intervene_BC" else f"{pat}_summary.json")
    xs = [json.loads(l) for f in sorted(R.glob(f"{pat}.*.jsonl")) for l in open(f)]
    lab = np.array([x["label"] for x in xs])
    ev = np.array([x["evidence"] for x in xs])
    cited = np.array([x["cited"] for x in xs])
    C, M, F = lab == "CORRECT", lab == "MISATTRIBUTION", lab == "FABRICATION"
    ans = C | M
    conds = list(xs[0]["p"])
    P = {c: np.array([x["p"][c] for x in xs]) for c in conds}
    A = {c: P[c].argmax(1) + 1 for c in conds}
    base = A["base"]
    print(f"rows {len(xs)}  C {C.sum()} MIS {M.sum()} FAB {F.sum()}   base argmax == generated citation: {(base == cited).mean():.4f}")
    gate = np.array([x["p_mis"] >= 0.5 and x["p_mis"] >= x["p_fab"] for x in xs])

    def stats(a, p, tgt=None):
        r = {"acc_ans": (a == ev)[ans].mean(), "C_keep": (a == ev)[C].mean(), "MIS_fix": (a == ev)[M].mean(),
             "flip": (a != base).mean(), "flip_FAB": (a != base)[F].mean(),
             "p_ev": np.take_along_axis(p, (ev - 1)[:, None], 1)[ans].mean()}
        if tgt is not None:
            r["hit_tgt"] = (a == tgt).mean()
        return {k: float(v) for k, v in r.items()}

    out = {"base": stats(base, P["base"]), "ablation": {}, "steer": {}, "steer_gated": {}}
    if any(c.startswith("abl:") for c in conds):
        print("\n=== B. mean-ablation at the citation position")
        print(f"{'condition':22s} acc_ans  C_keep  MIS_fix  flip   p_ev")
    show = lambda n, r: print(f"{n:22s} {r['acc_ans']:.3f}   {r['C_keep']:.3f}   {r['MIS_fix']:.3f}   {r['flip']:.3f}  {r['p_ev']:.3f}")
    show("base", out["base"])
    for c in conds:
        if c.startswith("abl:"):
            out["ablation"][c] = stats(A[c], P[c])
            show(c, out["ablation"][c])

    print("\n=== C. attention steering at the citation position (target = heads' source before the answer | random)")
    print(f"{'condition':28s} acc_ans  C_keep  MIS_fix  flip   hit_tgt  flip_FAB   | gated: acc_ans C_keep MIS_fix")
    tgt_head = np.array([x["target"] for x in xs])
    tgt_rand = np.array([x["rand_target"] for x in xs])
    for c in conds:
        if not c.startswith("steer:"):
            continue
        tg = tgt_head if c.endswith(":head") else tgt_rand
        r = stats(A[c], P[c], tg)
        out["steer"][c] = r
        g = np.where(gate, A[c], base)
        gp = np.where(gate[:, None], P[c], P["base"])
        rg = stats(g, gp, tg)
        out["steer_gated"][c] = rg
        print(f"{c:28s} {r['acc_ans']:.3f}   {r['C_keep']:.3f}   {r['MIS_fix']:.3f}   {r['flip']:.3f}  {r['hit_tgt']:.3f}    {r['flip_FAB']:.3f}"
              f"      | {rg['acc_ans']:.3f}  {rg['C_keep']:.3f}  {rg['MIS_fix']:.3f}")
    json.dump(out, open(out_json, "w"), indent=1)
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()

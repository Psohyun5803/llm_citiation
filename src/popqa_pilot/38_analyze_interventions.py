"""Summarise 37_interventions.py (PopQA TEST, citation-position interventions).

For a gate tau (intervene only when dominance D < tau; tau <= tau_hi so every gated
instance is in the candidate set) and a condition, the final cited digit is the
intervened argmax for gated rows and the original citation otherwise.

  MIS fixed   : gated MIS row whose new citation is in its judged supported_by (05c, gpt-4o-mini)
  C broken    : gated CORRECT row whose citation changed (conservative: another source might
                also support the answer, which was not judged for CORRECT rows)
  FAB changed : gated FAB row whose citation changed. The answer itself is fabricated and is
                not changed by a citation-position intervention, so FAB can never become correct.
  citation precision = correctly cited rows / all TEST rows (model agrees), before -> after;
  "abstain" = precision over the rows kept when gated rows are withheld instead.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "results/llama31_8b_fixed/interventions"))
    ap.add_argument("--eval-json", default=str(ROOT / "results/llama31_8b_fixed/dominance_eval.json"))
    a = ap.parse_args()
    od = Path(a.out_dir)
    c = dict(np.load(od / "candidates.npz", allow_pickle=True))
    sets = json.load(open(od / "head_sets.json"))
    ev = json.load(open(a.eval_json))
    out, cited, D = c["outcome"], c["cited"], c["D"]
    sup = [json.loads(s) or [int(e)] for s, e in zip(c["supported_by"], c["evidence"])]
    n_test = int(c["n_test"])
    nC_all = int(c["n_test_by_class"][0])
    isC, isM, isF = out == "CORRECT", out == "MISATTRIBUTION", out == "FABRICATION"

    conds = {p.stem[5:]: np.load(p)["p"].argmax(1) + 1 for p in sorted(od.glob("cond_*.npz"))}
    if "base" in conds:
        bad = (conds["base"] != cited).sum()
        if bad:
            print(f"WARNING: base argmax != cited on {bad} candidate rows (excluded from nothing; counts include them)")

    gates = {"tau_lo(3-class)": float(c["tau_lo"])}
    for q, r in ev["binary_test"].items():
        if r["tau"] <= float(c["tau_hi"]):
            gates[f"train{q}"] = r["tau"]
    gates["tau_hi(3-class)"] = float(c["tau_hi"])
    gates = dict(sorted(gates.items(), key=lambda kv: kv[1]))

    def score(new, g):
        ch = g & (new != cited)
        fixed = np.array([g[i] and isM[i] and new[i] in sup[i] for i in range(len(new))])
        broken = ch & isC
        prec = (nC_all - broken.sum() + fixed.sum()) / n_test
        return {"gated": int(g.sum()), "MIS_gated": int((g & isM).sum()), "MIS_fixed": int(fixed.sum()),
                "MIS_changed": int((ch & isM).sum()), "C_gated": int((g & isC).sum()), "C_broken": int(broken.sum()),
                "FAB_gated": int((g & isF).sum()), "FAB_changed": int((ch & isF).sum()),
                "net": int(fixed.sum() - broken.sum()), "precision_after": float(prec)}

    res = {"n_test": n_test, "n_candidates": int(len(D)), "precision_before": nC_all / n_test,
           "gates": gates, "head_sets": sets["sets"], "conditions": {}, "abstain": {}}
    L = ["Citation-position interventions, Llama-3.1-8B-Instruct, PopQA TEST (fixed spans)",
         f"TEST rows {n_test} (C {nC_all}), candidates D < tau_hi: {len(D)} "
         f"(C {isC.sum()} / MIS {isM.sum()} / FAB {isF.sum()}); citation precision before {nC_all / n_test:.4f}",
         "head sets: " + "; ".join(f"{k} {v}" for k, v in sets["sets"].items()), ""]
    for gn, t in gates.items():
        g = D < t
        res["abstain"][gn] = float((nC_all - (g & isC).sum()) / (n_test - g.sum()))
    for name, new in conds.items():
        res["conditions"][name] = {gn: score(new, D < t) for gn, t in gates.items()}

    def table(title, names, gate):
        L.append(f"{title}   [gate {gate}: D < {gates[gate]:+.3f}, abstain-instead precision {res['abstain'][gate]:.4f}]")
        L.append(f"  {'condition':28s} {'MIS fixed':>11s} {'C broken':>11s} {'FAB chg':>8s} {'net':>5s}  precision")
        for n in names:
            if n not in res["conditions"]:
                continue
            r = res["conditions"][n][gate]
            L.append(f"  {n:28s} {r['MIS_fixed']:4d}/{r['MIS_gated']:<4d}  {r['C_broken']:5d}/{r['C_gated']:<5d} "
                     f"{r['FAB_changed']:3d}/{r['FAB_gated']:<3d} {r['net']:+5d}  {res['precision_before']:.4f} -> {r['precision_after']:.4f}")
        L.append("")

    from_37 = __import__("importlib").util.spec_from_file_location("i37", Path(__file__).with_name("37_interventions.py"))
    i37 = __import__("importlib").util.module_from_spec(from_37)
    from_37.loader.exec_module(i37)
    A, B, K = i37.AMP_ALPHAS, i37.SUP_BETAS, i37.ADAPT_KS
    nr = i37.N_RANDOM
    for gate in ("tau_hi(3-class)", "tau_lo(3-class)"):
        L.append(f"=================== gate {gate} ===================")
        table("1 amplification: critical vs random heads", ["base"] + [f"amp_crit_a{x:g}" for x in A]
              + [f"amp_random{s}_a{x:g}" for x in A for s in range(nr)], gate)
        table("3 suppression: MIS-/FAB-associated heads vs random", [f"sup_{k}_b{b:g}" for b in B
              for k in ("mis_heads", "fab_heads") + tuple(f"random{s}" for s in range(nr))], gate)
        table("2+5 contrastive steering (vector x layer band x alpha)",
              [f"steer_{v}_{bd}_a{x:g}" for v in ("err", "mis", "fab") for bd in ("early", "mid", "late", "all3") for x in i37.STEER_ALPHAS], gate)
        table("5 amplification of the best-tracking heads per layer band",
              [f"amp_band_{bd}_a{x:g}" for bd in ("early", "mid", "late") for x in A], gate)
        table("4 adaptive strength a = k (tau_hi - D)", [f"adapt_crit_k{k:g}" for k in K], gate)

    # 4 piecewise: weak a_lo on tau_lo <= D < tau_hi, strong a_hi on D < tau_lo (from family 1)
    lo, hi = gates["tau_lo(3-class)"], gates["tau_hi(3-class)"]
    zone_lo, zone_mid = D < lo, (D >= lo) & (D < hi)
    L.append(f"4 piecewise adaptive (critical heads): weak a on {lo:+.3f} <= D < {hi:+.3f} (FAB zone), strong a on D < {lo:+.3f} (MIS zone)")
    L.append(f"  {'a_weak':>6s} {'a_strong':>8s} {'MIS fixed':>11s} {'C broken':>11s} {'FAB chg':>8s} {'net':>5s}  precision")
    res["piecewise"] = {}
    for aw in (0.0,) + A:
        for as_ in A:
            if aw > as_ or f"amp_crit_a{as_:g}" not in conds or (aw and f"amp_crit_a{aw:g}" not in conds):
                continue
            new = cited.copy()
            new[zone_lo] = conds[f"amp_crit_a{as_:g}"][zone_lo]
            if aw:
                new[zone_mid] = conds[f"amp_crit_a{aw:g}"][zone_mid]
            r = score(new, D < hi)
            res["piecewise"][f"weak{aw:g}_strong{as_:g}"] = r
            L.append(f"  {aw:6g} {as_:8g} {r['MIS_fixed']:4d}/{r['MIS_gated']:<4d}  {r['C_broken']:5d}/{r['C_gated']:<5d} "
                     f"{r['FAB_changed']:3d}/{r['FAB_gated']:<3d} {r['net']:+5d}  {res['precision_before']:.4f} -> {r['precision_after']:.4f}")
    L.append("")

    best = sorted(((r[g]["net"], n, g) for n, r in res["conditions"].items() for g in r), reverse=True)[:10]
    L.append("top-10 (condition, gate) by net = MIS fixed - C broken:")
    for net, n, g in best:
        r = res["conditions"][n][g]
        L.append(f"  {n:28s} {g:16s} net {net:+d}  MIS fixed {r['MIS_fixed']}/{r['MIS_gated']}  C broken {r['C_broken']}  "
                 f"precision {r['precision_after']:.4f} (abstain {res['abstain'][g]:.4f})")
    L.append(f"\nconditions present: {len(conds)}")
    txt = "\n".join(L)
    print(txt)
    (od / "summary.log").write_text(txt + "\n")
    json.dump(res, open(od / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()

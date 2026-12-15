"""Summarise 39_regen_intervention.py after judging (05b -> 05c per condition).

Per condition: original label -> new label transitions on the regenerated rows, and for a
gate (regenerate only rows with D in a zone; every other TEST row keeps its original label):
  fixed  = originally MIS/FAB, now CORRECT      broken = originally CORRECT, now not CORRECT
  citation precision = CORRECT rows / all TEST rows (model agrees), before -> after.
The "base" condition (regeneration without intervention) shows how much changes from
regeneration alone; intervention rows should be read against it.
Oracle FAB: all TEST FABRICATION rows regardless of D (upper bound if FAB could be detected).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
O = ("CORRECT", "MISATTRIBUTION", "FABRICATION", "NO_CITATION")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "results/llama31_8b_fixed/regen"))
    ap.add_argument("--eval-json", default=str(ROOT / "results/llama31_8b_fixed/dominance_eval.json"))
    a = ap.parse_args()
    od = Path(a.out_dir)
    ev = json.load(open(a.eval_json))
    lo, hi = ev["three_class"]["cuts"]
    n_test = sum(ev["n_test"].values())
    nC = ev["n_test"]["CORRECT"]
    gates = {"MIS zone D<lo": lambda d: d < lo, "FAB zone lo<=D<hi": lambda d: lo <= d < hi, "all D<hi": lambda d: d < hi}

    conds = {}
    for p in sorted(od.glob("outcomes_v3_*.jsonl")):
        if ".cache" in p.name:
            continue
        name = p.stem[len("outcomes_v3_"):]
        conds[name] = [json.loads(l) for l in open(p)]
    order = ["base"] + sorted(k for k in conds if k != "base")
    base_text = {r["instance_key"]: r["generated_text"] for r in conds.get("base", [])}
    orig = {}
    for l in open(ROOT / "data/llama_reference/llama_outcomes_v3_analysis_test.jsonl"):
        r = json.loads(l)
        orig[r["instance_key"]] = r["generated_text_full"] if "generated_text_full" in r else r["generated_text"]

    res, Lg = {}, ["Regeneration with interventions, Llama-3.1-8B-Instruct, PopQA TEST (judge gpt-4o-mini, 05b->05c)",
                   f"TEST rows {n_test} (C {nC}); zones: MIS D < {lo:+.3f}, FAB {lo:+.3f} <= D < {hi:+.3f}; "
                   f"citation precision before {nC / n_test:.4f}", ""]
    if "base" in conds:
        same = np.mean([orig.get(r["instance_key"], "").strip() == r["generated_text"] for r in conds["base"]])
        Lg.append(f"base regeneration reproduces the original response text on {same:.1%} of rows")
        Lg.append("")
    for name in order:
        if name not in conds:
            continue
        rows = conds[name]
        r0 = {"transitions": {}, "gates": {}}
        Lg.append(f"--- {name}  ({len(rows)} rows)")
        for o in ("CORRECT", "MISATTRIBUTION", "FABRICATION"):
            c = Counter(r["citation_outcome"] for r in rows if r["orig_outcome"] == o)
            r0["transitions"][o] = dict(c)
            Lg.append(f"  {o:15s} -> " + "  ".join(f"{x[:4]} {c.get(x, 0):4d}" for x in O))
        fab = [r for r in rows if r["orig_outcome"] == "FABRICATION"]
        ac = sum(bool((r.get("judge_v2") or {}).get("answer_correct")) for r in fab)
        r0["oracle_fab"] = {"n": len(fab), "to_correct": sum(r["citation_outcome"] == "CORRECT" for r in fab), "answer_correct": ac}
        Lg.append(f"  oracle FAB: {r0['oracle_fab']['to_correct']}/{len(fab)} -> CORRECT  (answer_correct {ac}/{len(fab)})")
        for gn, g in gates.items():
            sel = [r for r in rows if g(r["D"])]
            fixed = sum(r["orig_outcome"] != "CORRECT" and r["citation_outcome"] == "CORRECT" for r in sel)
            broken = sum(r["orig_outcome"] == "CORRECT" and r["citation_outcome"] != "CORRECT" for r in sel)
            fx = {o: sum(r["orig_outcome"] == o and r["citation_outcome"] == "CORRECT" for r in sel) for o in ("MISATTRIBUTION", "FABRICATION")}
            nn = {o: sum(r["orig_outcome"] == o for r in sel) for o in ("CORRECT", "MISATTRIBUTION", "FABRICATION")}
            prec = (nC - broken + fixed) / n_test
            r0["gates"][gn] = {"n": nn, "fixed": fx, "broken": broken, "net": fixed - broken, "precision_after": prec}
            Lg.append(f"  gate {gn:18s} MIS fixed {fx['MISATTRIBUTION']}/{nn['MISATTRIBUTION']}  FAB fixed {fx['FABRICATION']}/{nn['FABRICATION']}  "
                      f"C broken {broken}/{nn['CORRECT']}  net {fixed - broken:+d}  precision {nC / n_test:.4f} -> {prec:.4f}")
        res[name] = r0
        Lg.append("")
    txt = "\n".join(Lg)
    print(txt)
    (od / "summary.log").write_text(txt + "\n")
    json.dump(res, open(od / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()

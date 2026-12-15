"""Summarise 16_steer_causal.py output.

Only instances whose baseline argmax equals the cited digit are used.
For each head set x beta, over targets k != cited:
  move    fraction where steered argmax == k (citation follows the steering)
  dp      mean increase of p(k)
Reported per outcome, plus:
  MIS fix      MIS instances, k = evidence source: argmax == evidence
  COR corrupt  CORRECT instances, k != cited: argmax == k (same as move on CORRECT)
"""

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=str(ROOT / "results/full/steer_causal_test.jsonl.shard*"))
    ap.add_argument("--out", default=str(ROOT / "results/full/steer_causal_summary.json"))
    args = ap.parse_args()

    rows = [json.loads(l) for p in sorted(glob.glob(args.glob)) for l in open(p)]
    am = lambda p: int(np.argmax(p)) + 1
    rows = [r for r in rows if am(r["base"]) == r["cited"]]
    conds = sorted({c.rsplit("|", 1)[0] for c in rows[0]["steer"]})
    print(f"{len(rows)} instances (baseline argmax == cited)")

    out = {}
    for oc in ("CORRECT", "MISATTRIBUTION", "FABRICATION", "ALL"):
        rs = [r for r in rows if oc == "ALL" or r["outcome"] == oc]
        print(f"\n== {oc} (n={len(rs)}) ==   move rate / mean dp(k), targets k != cited")
        for c in conds:
            mv, dp = [], []
            for r in rs:
                for k in (1, 2, 3):
                    if k == r["cited"]:
                        continue
                    p = r["steer"][f"{c}|{k}"]
                    mv.append(am(p) == k)
                    dp.append(p[k - 1] - r["base"][k - 1])
            out[f"{oc}|{c}"] = {"n": len(rs), "move": float(np.mean(mv)), "dp": float(np.mean(dp))}
            print(f"  {c:18s} move={np.mean(mv):.3f}  dp={np.mean(dp):+.3f}")

    print("\n== MIS fix: steer to the evidence source -> cites evidence ==")
    mis = [r for r in rows if r["outcome"] == "MISATTRIBUTION" and r["evidence"] != r["cited"]]
    for c in conds:
        fix = [am(r["steer"][f"{c}|{r['evidence']}"]) == r["evidence"] for r in mis]
        dp = [r["steer"][f"{c}|{r['evidence']}"][r["evidence"] - 1] - r["base"][r["evidence"] - 1] for r in mis]
        out[f"MIS_fix|{c}"] = {"n": len(mis), "fix": float(np.mean(fix)), "dp": float(np.mean(dp))}
        print(f"  {c:18s} fix={np.mean(fix):.3f} ({sum(fix)}/{len(mis)})  dp={np.mean(dp):+.3f}")

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

"""Summarise 23_steer_heads.py: critical vs random head steering.

Only instances whose baseline argmax equals the cited digit are used.
Per head set x alpha:
  move      steered argmax == target, averaged over the two non-cited targets
            (how well the set can redirect the citation at all)
  dp        mean increase of p(target)
  MIS fix   MIS rows, target = a supporting non-cited source (judge-v3 supported_by):
            steered argmax is a supporting source
Paired comparison on the same instances: crit set minus its size-matched random
control, with a 1000x bootstrap 95% CI over instances.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SETS = ("crit10", "crit20", "tv10", "rand10_any", "rand20_any", "rand10_mid", "rand20_mid")
ALPHAS = ("1.0", "2.0", "4.0")


def boot(x, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=[str(ROOT / "results/full/steer_heads_test.jsonl")])
    ap.add_argument("--out", default=str(ROOT / "results/full/steer_heads_summary.json"))
    ap.add_argument("--set-names", nargs="+", default=list(SETS))
    ap.add_argument("--alphas", nargs="+", default=list(ALPHAS))
    ap.add_argument("--pairs", nargs="+", default=["crit10:rand10_mid", "crit10:rand10_any", "crit20:rand20_mid",
                                                   "crit20:rand20_any", "tv10:rand10_any"],
                    help="crit:random pairs for paired differences")
    args = ap.parse_args()
    SETS_, ALPHAS_ = args.set_names, args.alphas
    PAIRS = [tuple(x.split(":")) for x in args.pairs]
    amax = ALPHAS_[-1]
    rows = [json.loads(l) for f in args.files for l in open(f)]
    rows = [r for r in rows if int(np.argmax(r["base"])) + 1 == r["cited"]]
    am = lambda p: int(np.argmax(p)) + 1
    res = {}
    for oc in ("CORRECT", "MISATTRIBUTION", "FABRICATION"):
        rs = [r for r in rows if r["outcome"] == oc]
        print(f"\n== {oc} (n={len(rs)}): move rate to target (mean of the 2 non-cited targets) / dp ==")
        print(f"{'set':12s} " + "  ".join(f"alpha={a:>3s}        " for a in ALPHAS_))
        per = {}
        for s in SETS_:
            line = []
            for a in ALPHAS_:
                mv = np.array([np.mean([am(r["steer"][f"{s}|{a}|{t}"]) == t for t in (1, 2, 3) if t != r["cited"]]) for r in rs])
                dp = np.array([np.mean([r["steer"][f"{s}|{a}|{t}"][t - 1] - r["base"][t - 1] for t in (1, 2, 3) if t != r["cited"]]) for r in rs])
                per[(s, a)] = mv
                res[f"{oc}|{s}|{a}"] = {"n": len(rs), "move": float(mv.mean()), "dp": float(dp.mean())}
                line.append(f"{mv.mean():.3f} ({dp.mean():+.3f})")
            print(f"{s:12s} " + "   ".join(line))
        for crit, rnd in PAIRS:
            for a in ALPHAS_:
                d = per[(crit, a)] - per[(rnd, a)]
                res[f"{oc}|diff|{crit}-{rnd}|{a}"] = {"diff": float(d.mean()), "ci": boot(d)}
        print(f"  paired move-rate differences (crit - random), alpha={amax}: " + ", ".join(
            f"{c}-{r} {res[f'{oc}|diff|{c}-{r}|{amax}']['diff']:+.3f} {np.round(res[f'{oc}|diff|{c}-{r}|{amax}']['ci'], 3).tolist()}"
            for c, r in PAIRS))

    # MIS fix with the oracle target
    mis = [r for r in rows if r["outcome"] == "MISATTRIBUTION"]
    mis = [(r, next(s for s in r["supported_by"] if s != r["cited"])) for r in mis
           if r["supported_by"] and any(s != r["cited"] for s in r["supported_by"])]
    print(f"\n== MIS fix: steer toward a supporting source (n={len(mis)}) ==")
    fixes = {}
    for s in SETS_:
        line = []
        for a in ALPHAS_:
            fx = np.array([am(r["steer"][f"{s}|{a}|{t}"]) in r["supported_by"] for r, t in mis], float)
            fixes[(s, a)] = fx
            res[f"MIS_fix|{s}|{a}"] = {"n": len(mis), "fix": float(fx.mean()), "ci": boot(fx), "k": int(fx.sum())}
            line.append(f"{fx.mean():.3f} ({int(fx.sum())}/{len(mis)})")
        print(f"  {s:12s} " + "   ".join(line))
    for crit, rnd in PAIRS:
        d = fixes[(crit, amax)] - fixes[(rnd, amax)]
        res[f"MIS_fix|diff|{crit}-{rnd}|{amax}"] = {"diff": float(d.mean()), "ci": boot(d)}
        print(f"  paired fix difference {crit}-{rnd} (alpha={amax}): {d.mean():+.3f} {np.round(boot(d), 3).tolist()}")

    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

"""Summarise 44_attention_steer_causal.py (RQ1): critical heads vs same-layer / any-layer random heads.

Rows: baseline argmax == cited digit. Each row contributes its two non-cited targets.
  move   steered argmax == target            (citation follows the attention)
  change steered argmax != cited
  dp     p(target) increase
Paired difference critical - rand_same per (row, target), bootstrap 95% CI over rows.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    a = ap.parse_args()
    res = Path(a.res)
    R = [json.loads(l) for l in open(res / "steer_causal/steer_test.jsonl")]
    R = [r for r in R if int(np.argmax(r["base"])) + 1 == r["cited"]]
    betas = sorted({k.split("|")[1] for k in R[0]["steer"]}, reverse=True)
    L = [f"RQ1 attention steering, {res.name}: rows with baseline argmax == cited: {len(R)}",
         "critical heads: " + str(json.load(open(res / "steer_causal/head_sets.json"))["critical"]), ""]
    out = {}
    rng = np.random.default_rng(0)
    for grp in ("ALL", "CORRECT", "MISATTRIBUTION", "FABRICATION"):
        G = R if grp == "ALL" else [r for r in R if r["outcome"] == grp]
        if not G:
            continue
        L.append(f"== {grp} (n rows {len(G)}, n row x target {2 * len(G)})")
        for beta in betas:
            M = {}
            for hs in ("critical", "rand_same", "rand_any"):
                mv, ch, dp = [], [], []
                for r in G:
                    for t in (0, 1):
                        p = r["steer"][f"{hs}|{beta}|{t}"]
                        k = r["targets"][t]
                        mv.append(int(np.argmax(p)) + 1 == k)
                        ch.append(int(np.argmax(p)) + 1 != r["cited"])
                        dp.append(p[k - 1] - r["base"][k - 1])
                M[hs] = (np.array(mv, float), np.array(ch, float), np.array(dp))
            line = f"  beta {beta}: " + "  |  ".join(
                f"{hs:9s} move {M[hs][0].mean():.3f}  change {M[hs][1].mean():.3f}  dp {M[hs][2].mean():+.4f}" for hs in M)
            # paired bootstrap over rows (2 entries per row)
            n = len(G)
            diff_mv = (M["critical"][0] - M["rand_same"][0]).reshape(n, 2).mean(1)
            diff_dp = (M["critical"][2] - M["rand_same"][2]).reshape(n, 2).mean(1)
            bs = rng.integers(0, n, (1000, n))
            ci_mv = np.percentile(diff_mv[bs].mean(1), [2.5, 97.5])
            ci_dp = np.percentile(diff_dp[bs].mean(1), [2.5, 97.5])
            L.append(line)
            L.append(f"      critical - rand_same: move {diff_mv.mean():+.3f} [{ci_mv[0]:+.3f},{ci_mv[1]:+.3f}]  dp {diff_dp.mean():+.4f} [{ci_dp[0]:+.4f},{ci_dp[1]:+.4f}]"
                     + (f"   dp ratio crit/rand_same {M['critical'][2].mean() / M['rand_same'][2].mean():.1f}x" if M['rand_same'][2].mean() > 1e-3 else ""))
            out[f"{grp}|{beta}"] = {hs: {"move": M[hs][0].mean(), "change": M[hs][1].mean(), "dp": M[hs][2].mean()} for hs in M} | {
                "diff_move": [diff_mv.mean(), *ci_mv], "diff_dp": [diff_dp.mean(), *ci_dp]}
        L.append("")
    txt = "\n".join(L)
    print(txt)
    (res / "steer_causal/summary.log").write_text(txt + "\n")
    json.dump(out, open(res / "steer_causal/summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

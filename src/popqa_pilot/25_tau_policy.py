"""Selective intervention driven by the dominance indicator, evaluated on TEST.

Indicator (per instance, from the selected heads, crit20 by default):
  dominance = mean over heads of (attention share on the cited source
                                  - max share on a non-cited source)
  target    = non-cited source with the largest mean share over the same heads
Policy with two thresholds set as quantiles of the (unlabeled) test dominance:
  lowest q_steer fraction             -> intervene toward `target`
  next q_abstain fraction             -> abstain (drop the citation)
  rest                                -> keep the model's citation
Intervention variants (from 23_steer_heads.py records, same instances):
  steer[<set>|<alpha>]  head-output steering with that head set
  readout               cite `target` directly, no model change
  abstain_only          steer zone is abstained too
A changed citation is correct iff it is in judge-v3 supported_by; CORRECT rows
without that field count as broken when changed (conservative); FAB is never fixed.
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
Q_STEER = (0.005, 0.01, 0.02, 0.03, 0.05, 0.1)
Q_ABST = (0.0, 0.01, 0.02, 0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steer", default=str(ROOT / "results/full/steer_heads_test.jsonl"))
    ap.add_argument("--indicator-set", default="crit20")
    ap.add_argument("--out", default=str(ROOT / "results/full/tau_policy.json"))
    ap.add_argument("--sets", default=str(ROOT / "results/full/steer_head_sets.json"))
    ap.add_argument("--supported", default=None,
                    help="jsonl from 29_judge_supported_by.py: supported_by for CORRECT rows "
                         "(without it, a switched CORRECT citation always counts as broken)")
    args = ap.parse_args()

    sets = json.load(open(args.sets))
    te = p21.load("test")
    F = p21.head_features(te)
    idx = [l * 32 + h for l, h in sets[args.indicator_set]]
    dom = (F[:, idx, 2] - F[:, idx, 3]).mean(1)
    share = te["raw"] / np.maximum(te["A"][..., None], 1e-8)
    ms = np.mean([share[:, l, h] for l, h in sets[args.indicator_set]], 0)      # [n, 3]
    ms[np.arange(len(ms)), te["cited"] - 1] = -1
    tgt = ms.argmax(1) + 1
    ind = {k: (float(d), int(t)) for k, d, t in zip(te["instance_key"], dom, tgt)}

    rows = [json.loads(l) for l in open(args.steer)]
    rows = [r for r in rows if int(np.argmax(r["base"])) + 1 == r["cited"] and r["instance_key"] in ind]
    if args.supported:
        sup = {}
        for l in open(args.supported):
            j = json.loads(l)
            sup[j["instance_key"]] = j["supported_by"]
        n_fill = n_miss = n_disagree = 0
        for r in rows:
            if r["outcome"] == "CORRECT":
                if r["instance_key"] in sup:
                    r["supported_by"] = sup[r["instance_key"]]
                    n_fill += 1
                    n_disagree += r["cited"] not in r["supported_by"]
                else:
                    n_miss += 1
        print(f"supported_by filled for {n_fill} CORRECT rows ({n_miss} missing -> counted as broken if switched); "
              f"judge says the cited source does NOT support the answer in {n_disagree} of them (label kept as CORRECT)")
    n = len(rows)
    D = np.array([ind[r["instance_key"]][0] for r in rows])
    T = np.array([ind[r["instance_key"]][1] for r in rows])
    oc = np.array([r["outcome"] for r in rows])
    base_ok = oc == "CORRECT"
    print(f"{n} test instances: {dict(zip(*np.unique(oc, return_counts=True)))}; baseline precision {base_ok.mean():.4f}")
    mis = oc == "MISATTRIBUTION"
    print(f"target == a supporting source on MIS: {np.mean([T[i] in (rows[i]['supported_by'] or []) for i in np.where(mis)[0]]):.3f}")

    variants = ["abstain_only", "readout"] + sorted({k.rsplit("|", 1)[0] for k in rows[0]["steer"]})
    order = np.argsort(D)  # lowest dominance first
    res = {}

    def new_cite(v, i):
        if v == "readout":
            return T[i]
        p = rows[i]["steer"][f"{v}|{T[i]}"]
        return int(np.argmax(p)) + 1

    print(f"\n{'variant':22s} {'q_steer':>7s} {'q_abst':>6s}  correct  wrong  abstain  fixed  broken  precision")
    for v in variants:
        for qs in Q_STEER:
            for qa in Q_ABST:
                ns, na = int(round(qs * n)), int(round(qa * n))
                zone = np.zeros(n, int)          # 0 keep, 1 steer, 2 abstain
                zone[order[:ns]] = 1
                zone[order[ns : ns + na]] = 2
                if v == "abstain_only":
                    zone[zone == 1] = 2
                ok = wrong = ab = fixed = broken = 0
                for i in range(n):
                    if zone[i] == 2:
                        ab += 1
                        continue
                    c = rows[i]["cited"] if zone[i] == 0 else new_cite(v, i)
                    good = base_ok[i] if c == rows[i]["cited"] else c in (rows[i]["supported_by"] or [])
                    ok += good; wrong += not good
                    fixed += good and not base_ok[i]
                    broken += base_ok[i] and not good
                r = {"correct": ok, "wrong": wrong, "abstain": ab, "fixed": fixed, "broken": broken,
                     "precision": ok / max(ok + wrong, 1)}
                res[f"{v}|{qs}|{qa}"] = r
                if qa in (0.0, 0.02):
                    print(f"{v:22s} {qs:7.3f} {qa:6.2f}  {ok:7d} {wrong:6d} {ab:8d} {fixed:6d} {broken:7d}  {r['precision']:.4f}")
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

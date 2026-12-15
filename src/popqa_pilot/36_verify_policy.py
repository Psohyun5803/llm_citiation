"""Detect (dominance) -> verify (source ablation) -> correct (critical-head steering), PopQA.

For flagged citations (dominance D(c) < tau, tau from the TRAIN distribution):
  t = argmax_{k != c} delta_k                  (the source the answer relies on most)
  switch c -> t  iff  delta_t >= theta1  and  delta_c <= theta2
  otherwise keep the citation (or abstain, reported separately).
theta1/theta2 are chosen on TRAIN to maximise (fixed - broken). On train, CORRECT rows
have no judgment of other supporting sources, so any switched CORRECT counts as broken
(conservative). On TEST, judged supported_by is used (29_judge_supported_by.py).
Test corrections: A = replace the digit, B = head-output steering of the 3 critical heads
toward t (alpha 4, recorded in steer_tv_test.jsonl).
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
TH1 = (0.5, 1, 2, 4, 8, 16)
TH2 = (0.25, 0.5, 1, 2, 4, float("inf"))


def load(split, supported=None):
    rows = {}
    for l in open(ROOT / f"data/popqa_full/llama_outcomes_v3_analysis_{split}.jsonl"):
        r = json.loads(l)
        rows[r["instance_key"]] = r
    sa = [json.loads(l) for l in open(ROOT / f"results/full/source_ablation_{split}.jsonl")]
    out = []
    for s in sa:
        r = rows[s["instance_key"]]
        if r["citation_outcome"] == "CORRECT":
            sb = supported.get(s["instance_key"], [r["cited_position"]]) if supported else [r["cited_position"]]
        else:
            sb = (r.get("judge_v3") or {}).get("supported_by") or []
        out.append({**s, "outcome": r["citation_outcome"], "cited": r["cited_position"], "supported_by": sb})
    return out


def decide(x, th1, th2):
    if not x.get("verifiable"):
        return None
    d = x["delta"]
    c = x["cited"]
    t = max((k for k in (1, 2, 3) if k != c), key=lambda k: d[k - 1])
    return t if (d[t - 1] >= th1 and d[c - 1] <= th2) else None


def evaluate(xs, tau, th1, th2, n_total, base_wrong, rest="keep", steer=None):
    fixed = broken = switched = ab = 0
    for x in xs:
        if x["D"] >= tau:
            continue
        t = decide(x, th1, th2)
        if t is None:
            ab += rest == "abstain"
            continue
        new = t if steer is None else steer(x["instance_key"], t)
        if new == x["cited"]:
            continue
        switched += 1
        good = new in x["supported_by"]
        base_ok = x["outcome"] == "CORRECT"
        fixed += good and not base_ok
        broken += base_ok and not good
    wrong = base_wrong - fixed + broken
    # abstained citations are removed: their base correctness leaves the pool
    if rest == "abstain":
        kept_wrong = 0
        for x in xs:
            if x["D"] < tau and decide(x, th1, th2) is None and x["outcome"] != "CORRECT":
                kept_wrong += 1
        wrong -= kept_wrong
        denom = n_total - ab
    else:
        denom = n_total
    return {"switched": switched, "fixed": fixed, "broken": broken, "abstain": ab, "wrong": wrong,
            "precision": 1 - wrong / denom}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/full/verify_policy.json"))
    args = ap.parse_args()
    sup = {json.loads(l)["instance_key"]: json.loads(l)["supported_by"]
           for l in open(ROOT / "data/popqa_full/supported_by_test_correct.jsonl")}
    tr, te = load("train"), load("test", sup)
    # totals (analysis rows whose forward reproduces the citation, as elsewhere): from steer file / counts
    steer_rows = {json.loads(l)["instance_key"]: json.loads(l) for l in open(ROOT / "results/full/steer_tv_test.jsonl")}
    te_all = [r for r in steer_rows.values() if int(np.argmax(r["base"])) + 1 == r["cited"]]
    n_te, wrong_te = len(te_all), sum(r["outcome"] != "CORRECT" for r in te_all)
    n_tr = sum(1 for _ in open(ROOT / "data/popqa_full/llama_outcomes_v3_analysis_train.jsonl"))
    wrong_tr = sum(json.loads(l)["citation_outcome"] != "CORRECT" for l in open(ROOT / "data/popqa_full/llama_outcomes_v3_analysis_train.jsonl"))
    print(f"train flagged (20%) {len(tr)}, verifiable {sum(x['verifiable'] for x in tr)} | "
          f"test flagged {len(te)}, verifiable {sum(x['verifiable'] for x in te)}")
    print(f"test: {n_te} citations, {wrong_te} wrong, baseline precision {1 - wrong_te / n_te:.4f}")

    def steer(k, t):
        return int(np.argmax(steer_rows[k]["steer"][f"tvtrack3|4.0|{t}"])) + 1

    # diagnostics on test: does delta pick the supporting source?
    for oc in ("MISATTRIBUTION", "CORRECT"):
        xs = [x for x in te if x["outcome"] == oc and x["verifiable"]]
        tsel = [max((k for k in (1, 2, 3) if k != x["cited"]), key=lambda k: x["delta"][k - 1]) for x in xs]
        print(f"  {oc}: argmax-delta non-cited source supports the answer {np.mean([t in x['supported_by'] for t, x in zip(tsel, xs)]):.1%}"
              f" | median delta_cited {np.median([x['delta'][x['cited'] - 1] for x in xs]):.2f}"
              f" | median max delta_other {np.median([max(x['delta'][k - 1] for k in (1, 2, 3) if k != x['cited']) for x in xs]):.2f}")

    res = {}
    # tau values: quantiles of the TRAIN dominance distribution (recompute from the stored D of all train rows)
    import importlib.util
    s = importlib.util.spec_from_file_location("sa", Path(__file__).with_name("35_source_ablation.py"))
    sa = importlib.util.module_from_spec(s)
    s.loader.exec_module(sa)
    Dtr = sa.dominance(sa.p21.load("train"))
    tau_q = {q: float(np.quantile(Dtr, q)) for q in (0.05, 0.10, 0.20)}

    print(f"\n{'tau':10s} {'theta1':>6s} {'theta2':>6s} {'set':6s} {'corr':8s} {'rest':7s} switched fixed broken abstain wrong precision")
    for q, tau in tau_q.items():
        best, bnet = None, -1e9
        for th1, th2 in itertools.product(TH1, TH2):
            r = evaluate(tr, tau, th1, th2, n_tr, wrong_tr)
            net = r["fixed"] - r["broken"]
            if net > bnet:
                best, bnet = (th1, th2), net
        th1, th2 = best
        rtr = evaluate(tr, tau, th1, th2, n_tr, wrong_tr)
        print(f"{q:>4.0%} {tau:+.3f} {th1:6g} {th2:6g} train  digit    keep    {rtr['switched']:8d} {rtr['fixed']:5d} {rtr['broken']:6d} {rtr['abstain']:7d} {rtr['wrong']:5d}  (conservative)")
        for corr, st in (("digit", None), ("steer", steer)):
            for rest in ("keep", "abstain"):
                r = evaluate(te, tau, th1, th2, n_te, wrong_te, rest=rest, steer=st)
                res[f"{q:.0%}|{corr}|{rest}"] = {"tau": tau, "theta1": th1, "theta2": th2, **r}
                print(f"{q:>4.0%} {tau:+.3f} {th1:6g} {th2:6g} test   {corr:8s} {rest:7s} {r['switched']:8d} {r['fixed']:5d} {r['broken']:6d} {r['abstain']:7d} {r['wrong']:5d} {r['precision']:.4f}")
        # reference: abstain-only at the same tau
        ab = sum(1 for x in te if x["D"] < tau)
        ab_wrong = sum(1 for x in te if x["D"] < tau and x["outcome"] != "CORRECT")
        print(f"{q:>4.0%} {tau:+.3f} {'':6s} {'':6s} test   (abstain only)         0     0      0 {ab:7d} {wrong_te - ab_wrong:5d} {1 - (wrong_te - ab_wrong) / (n_te - ab):.4f}\n")
    Path(args.out).write_text(json.dumps(res, indent=2, default=float))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

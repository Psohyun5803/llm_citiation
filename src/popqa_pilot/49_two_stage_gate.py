"""Two-stage gate for citation interventions: stage 1 = critical-head dominance D flags a
candidate, stage 2 = a second inference-time signal decides whether it is really an error
(and, for a swap, whether the head-attended source is the better citation).

Stage-2 signals (label-free, available after generation):
  margin   restricted output margin p(cited digit) - p(2nd digit) at the citation position
  lex      word overlap of the ANSWER text with each source: fraction of the answer's novel
           content words (not in the question, not stopwords) that occur in the source.
           Answer text = response before the answer citation (cut at the first "(" / "[");
           citation-first responses: first sentence after the citation (generated_text_full).
           lex_gap = lex(head target) - lex(cited)
  oracle   gold answer string occurs in the head-target source (NOT inference-time; upper bound)
Actions on rows passing both stages: swap (cite head target) or abstain (drop citation).
Correctness of a swapped citation: judge supported_by when available, else {cited, evidence}
(same as 48_citation_swap_sim.py). All thresholds are chosen on TRAIN (best TRAIN citation
precision), then evaluated once on TEST.

  venv/bin/python src/popqa_pilot/49_two_stage_gate.py --model-dir results/llama31_8b_fixed \
      --outcomes-train data/llama_reference/llama_outcomes_v3_analysis_train.jsonl \
      --outcomes-test data/llama_reference/llama_outcomes_v3_analysis_test.jsonl
"""

import argparse
import importlib.util
import itertools
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("sim", HERE / "48_citation_swap_sim.py")
sim = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sim)

CLS = ["CORRECT", "MISATTRIBUTION", "FABRICATION"]
CIT = re.compile(r"\[(\d+)\]")
WORD = re.compile(r"[a-z0-9]+")
STOP = set("""a an the of in on at to for from by with and or but is are was were be been being it its this that
these those as which who whom whose what when where why how not no source sources candidate provided based information
according mentioned stated states answer question also has have had he she they his her their there here than then
into about after before during over under between other another only one two three can could would should may might
do does did i we you our your them him so such some any all more most very just than both either neither""".split())


def words(t):
    return WORD.findall(t.lower())


def answer_text(r):
    gen = r["generated_text"]
    ac = r.get("answer_citation") or {}
    cs = ac.get("char_start")
    if cs is None:
        m = list(CIT.finditer(gen))
        cs = m[-1].start() if m else len(gen)
    cut = cs
    for ch in "([":
        i = gen.find(ch)
        if 0 <= i < cut:
            cut = i
    a = gen[:cut]
    if len([w for w in words(a) if w not in STOP]) == 0:          # citation-first response
        full = r.get("generated_text_full") or gen
        m = CIT.search(full, cs) if cs < len(full) else None
        rest = full[m.end():] if m else full[cs:]
        end = min(len(rest), 200)
        for sep in (". ", ".\n", "\n", " [", " ("):
            i = rest.find(sep, 1)
            if 0 < i < end:
                end = i
        a = rest[:end]
    return a


def lex_scores(r):
    q = set(words(r["question"]))
    nov = [w for w in dict.fromkeys(words(answer_text(r))) if w not in q and w not in STOP]
    if not nov:
        return np.full(3, np.nan)
    return np.array([np.mean([w in set(words(s)) for w in nov]) for s in r["sources"]])


def prepare(npz, outcomes, heads):
    d = sim.load(npz)
    recs = {}
    for l in open(outcomes):
        r = json.loads(l)
        recs[r["instance_key"]] = r
    n, ar = len(d["cited"]), np.arange(len(d["cited"]))
    D = sim.dominance(d, heads)
    sh = sim.mean_shares(d, heads)
    sh[ar, d["cited"] - 1] = -1
    tgt = sh.argmax(1) + 1
    p = d["p_digits"]
    o = p.copy()
    o[ar, d["cited"] - 1] = -1
    margin = p[ar, d["cited"] - 1] - o.max(1)
    lex = np.zeros((n, 3))
    new_ok = np.zeros(n, bool)
    oracle = np.zeros(n, bool)
    out = d["outcome"]
    for i, k in enumerate(d["instance_key"]):
        r = recs[k]
        lex[i] = lex_scores(r)
        j = r.get("judge_v3")
        if j and j.get("supported_by") is not None:
            sup = set(j["supported_by"])
        elif out[i] == "CORRECT":
            sup = {int(d["cited"][i]), int(d["evidence"][i])}
        else:
            sup = set()
        new_ok[i] = int(tgt[i]) in sup
        oracle[i] = r["answer"].lower() in r["sources"][tgt[i] - 1].lower()
    lc, lt = lex[ar, d["cited"] - 1], lex[ar, tgt - 1]
    return {"D": D, "margin": margin, "lex_cited": np.nan_to_num(lc, nan=1.0), "lex_gap": np.nan_to_num(lt - lc, nan=-1.0),
            "oracle": oracle, "new_ok": new_ok, "C": out == "CORRECT", "M": out == "MISATTRIBUTION", "F": out == "FABRICATION",
            "no_ans": np.isnan(lc)}


def evaluate(x, swap, abst):
    keep = ~abst
    ok = np.where(swap, x["new_ok"], x["C"])
    C, M, F = x["C"], x["M"], x["F"]
    return {"swap": int(swap.sum()), "abstain": int(abst.sum()), "coverage": float(keep.mean()),
            "MIS_fixed": int((swap & M & x["new_ok"]).sum()), "MIS_abst": int((abst & M).sum()), "FAB_abst": int((abst & F).sum()),
            "C_broken": int((swap & C & ~x["new_ok"]).sum()), "C_abst": int((abst & C).sum()),
            "errors_left": int((keep & ~ok).sum()), "precision": float(ok[keep].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--outcomes-train", required=True)
    ap.add_argument("--outcomes-test", required=True)
    args = ap.parse_args()
    md = Path(args.model_dir)
    ev = json.load(open(md / "dominance_eval.json"))
    heads = [tuple(int(v) for v in h[1:].split("H")) for h in ev["critical_heads"]]
    tr = prepare(md / "attn_train.npz", args.outcomes_train, heads)
    te = prepare(md / "attn_test.npz", args.outcomes_test, heads)

    # thresholds on TRAIN quantiles
    d_q = (0.02, 0.05, 0.10, 0.20, 0.30)
    m_q = (0.02, 0.05, 0.10, 0.20, 0.50, 1.01)                  # 1.01 = margin not used
    gaps = (-9, 0.0, 0.1, 0.2, 0.34, 0.5)                       # -9 = lex not used
    lcs = (0.25, 0.5, 0.75, 9)                                  # abstain: lex_cited < thr (9 = not used)

    def thr(x, q):
        return float(np.quantile(tr[x], q)) if q <= 1 else np.inf

    def masks(x, dq, mq, gap=None, lc=None, use_oracle=False):
        f = (x["D"] < thr("D", dq)) & (x["margin"] < thr("margin", mq))
        if gap is not None and gap > -9:
            f &= x["lex_gap"] > gap if gap == 0 else x["lex_gap"] >= gap
        if lc is not None and lc < 9:
            f &= x["lex_cited"] < lc
        if use_oracle:
            f &= x["oracle"]
        return f

    res = {"critical_heads": ev["critical_heads"], "policies": {}}
    C, M, F = te["C"], te["M"], te["F"]
    print(f"{md.name}: TEST C {C.sum()} / MIS {M.sum()} / FAB {F.sum()} | no answer words: train {tr['no_ans'].mean():.1%} test {te['no_ans'].mean():.1%}")
    print(f"stage-2 signal sanity on TEST, D < lo flagged rows:")
    lo = ev["three_class"]["cuts"][0]
    f = te["D"] < lo
    for nm, cl in (("C", C), ("MIS", M), ("FAB", F)):
        g = f & cl
        print(f"   {nm:3s} n {g.sum():4d}  lex_gap>0 {np.mean(te['lex_gap'][g] > 0):.1%}  lex_cited median {np.median(te['lex_cited'][g]):.2f}  "
              f"margin median {np.median(te['margin'][g]):+.3f}  oracle(gold in target) {te['oracle'][g].mean():.1%}  target ok {te['new_ok'][g].mean():.1%}")

    hdr = (f"\n  {'policy':52s} {'swap':>5s} {'abst':>5s} {'cover':>6s} | {'MIS fix':>7s} {'MIS abs':>7s} {'FAB abs':>7s} | "
           f"{'C brk':>5s} {'C abs':>5s} | {'err':>4s} {'prec':>7s}  (train prec)")

    def show(name, r, rtr=None):
        res["policies"][name] = {"test": r, "train": rtr}
        print(f"  {name:52s} {r['swap']:5d} {r['abstain']:5d} {r['coverage']:6.1%} | {r['MIS_fixed']:4d}/{M.sum():<2d} {r['MIS_abst']:4d}/{M.sum():<2d} "
              f"{r['FAB_abst']:4d}/{F.sum():<2d} | {r['C_broken']:5d} {r['C_abst']:5d} | {r['errors_left']:4d} {r['precision']:7.4f}"
              + (f"  ({rtr['precision']:.4f})" if rtr else ""))

    none_tr, none_te = np.zeros(len(tr["D"]), bool), np.zeros(len(te["D"]), bool)
    print(hdr)
    show("base", evaluate(te, none_te, none_te), evaluate(tr, none_tr, none_tr))

    def best(kind, grid):
        """kind: swap / abstain / hybrid ; grid of kwargs; pick best TRAIN precision."""
        def run(x, kw):
            if kind == "swap":
                return evaluate(x, masks(x, **kw), np.zeros(len(x["D"]), bool))
            if kind == "abstain":
                return evaluate(x, np.zeros(len(x["D"]), bool), masks(x, **kw))
            s = masks(x, kw["dq"], kw["mq"], gap=kw["gap"])           # hybrid: swap where lex agrees, abstain the rest of stage 1
            a = (x["D"] < thr("D", kw["dq"])) & ~s
            return evaluate(x, s, a)
        scored = [(run(tr, kw)["precision"], kw) for kw in grid]
        _, kw = max(scored, key=lambda t: t[0])
        return kw, run(tr, kw), run(te, kw)

    print("\n  -- swap: stage 1 D only (reference, from 48) vs + stage 2 (thresholds picked on TRAIN)")
    for dq in (0.05, 0.10):
        show(f"swap  D<q{dq:.0%}", evaluate(te, masks(te, dq, 1.01), none_te), evaluate(tr, masks(tr, dq, 1.01), none_tr))
    for name, grid in (
        ("swap  D + margin", [dict(dq=a, mq=b) for a, b in itertools.product(d_q, m_q[:-1])]),
        ("swap  D + lex_gap", [dict(dq=a, mq=1.01, gap=g) for a, g in itertools.product(d_q, gaps[1:])]),
        ("swap  D + margin + lex_gap", [dict(dq=a, mq=b, gap=g) for a, b, g in itertools.product(d_q, m_q, gaps)]),
    ):
        kw, rtr, rte = best("swap", grid)
        show(f"{name} {kw}", rte, rtr)
    for dq in (0.05, 0.10, 0.20):
        show(f"swap  D<q{dq:.0%} + ORACLE gold-in-target", evaluate(te, masks(te, dq, 1.01, use_oracle=True), none_te),
             evaluate(tr, masks(tr, dq, 1.01, use_oracle=True), none_tr))

    print("\n  -- abstain: stage 1 D only vs + stage 2 (TRAIN-picked; maximizing precision favours flagging more, so shown at fixed D)")
    for dq in (0.05, 0.10, 0.20):
        show(f"abstain D<q{dq:.0%}", evaluate(te, none_te, masks(te, dq, 1.01)), evaluate(tr, none_tr, masks(tr, dq, 1.01)))
        for mq in (0.2, 0.5):
            show(f"abstain D<q{dq:.0%} & margin<q{mq:.0%}", evaluate(te, none_te, masks(te, dq, mq)), evaluate(tr, none_tr, masks(tr, dq, mq)))
        for lc in (0.5, 0.75):
            show(f"abstain D<q{dq:.0%} & lex_cited<{lc}", evaluate(te, none_te, masks(te, dq, 1.01, lc=lc)),
                 evaluate(tr, none_tr, masks(tr, dq, 1.01, lc=lc)))
    print("\n  -- hybrid: stage 1 D; swap if lex_gap passes, otherwise abstain")
    kw, rtr, rte = best("hybrid", [dict(dq=a, mq=b, gap=g) for a, b, g in itertools.product(d_q, m_q, gaps[1:])])
    show(f"hybrid {kw}", rte, rtr)
    for dq in (0.05, 0.10):
        k2 = dict(dq=dq, mq=1.01, gap=0.34)
        s, s2 = masks(te, dq, 1.01, gap=0.34), masks(tr, dq, 1.01, gap=0.34)
        show(f"hybrid {k2}", evaluate(te, s, (te["D"] < thr("D", dq)) & ~s), evaluate(tr, s2, (tr["D"] < thr("D", dq)) & ~s2))

    od = md / "two_stage"
    od.mkdir(exist_ok=True)
    (od / "summary.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\nWrote {od / 'summary.json'}")


if __name__ == "__main__":
    main()

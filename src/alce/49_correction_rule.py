"""One decomposition of reader-guided citation correction, applied to every setting we have. CPU only.

For each row where the base answer is correct: m = the model's own (first) citation, t = the reader target,
"good" = cites the evidence (PopQA, NQ) / a supporting paragraph (HotpotQA first citation).
Correction changes only rows where t != m (disagreement), and only those that actually flip. So

  gain(steer) = P(disagree) * P(flip | disagree) * [P(t good | flipped) - P(m good | flipped)]

The rule to test: correction helps exactly when, on the rows it flips, the reader is right more often than the
model; and soft steering (b=2) flips mostly where the model is unsure, which is where the reader wins.
Output: results/figures/correction_rule.json
"""
import json, glob
import numpy as np

rows = {}   # setting -> list of (m, t, s2, s5, good_fn-applied tuple)

def add(name, m, t, s2, s5, good):
    rows.setdefault(name, []).append((good(m), good(t), good(s2), good(s5), m == t, s2 != m, s5 != m))

# PopQA v4: readout citations from necessity.jsonl, test C+MIS rows (base answer correct)
for sub, mdl in [("v4", "Llama"), ("v4_qwen", "Qwen"), ("v4_mistral", "Mistral"), ("v4_gemma", "Gemma")]:
    for l in open(f"results/{sub}/necessity.jsonl"):
        r = json.loads(l)
        if r.get("split") != "test" or r["label"] not in ("CORRECT", "MISATTRIBUTION"): continue
        P = r["p"]
        if "steer:STEER10:2:head" not in P: continue
        am = lambda k: int(np.argmax(P[k])) + 1
        ev = r["evidence"]
        add(f"PopQA {mdl}", am("base"), r["target"], am("steer:STEER10:2:head"), am("steer:STEER10:5:head"), lambda d: d == ev)

# NQ 10/20 documents (Llama): first citation event
for f in sorted(glob.glob("results/litm_steer/nq*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if not r["label"]["base"]["answer_correct"] or not r.get("events"): continue
        e = r["events"][0]; ev = r["evidence_position"]
        pos = "first" if r["gold_at"] == 0 else "last" if r["gold_at"] == r["ndoc"] - 1 else "middle"
        add(f"NQ{r['ndoc']} {pos}", e["base_digit"], e["target"], e["new"]["steer:STEER10:2"], e["new"]["steer:STEER10:5"], lambda d: d == ev)

# HotpotQA multi-citation (Llama): first citation; good = any supporting paragraph
for f in sorted(glob.glob("results/hotpot_multicite/hotpot_multi.*.jsonl")):
    for l in open(f):
        r = json.loads(l); b = r["resp"]["base"]
        if not b["answer_correct"] or not b.get("events"): continue
        fc = lambda c: (r["resp"][c]["cited"] or [None])[0]
        sup = set(r["support_positions"])
        add("HotpotQA", b["events"][0]["next"], b["events"][0]["reader_target"], fc("steer:STEER10:2"), fc("steer:STEER10:5"), lambda d: d in sup)

out = {}
print(f"{'setting':16s} {'n':>5s} {'base':>6s} {'disagr':>6s} | on disagreement: {'t ok':>5s} {'m ok':>5s} | b2: {'flip':>5s} {'t ok|flip':>9s} {'m ok|flip':>9s} {'t ok|keep':>9s} | {'pred':>7s} {'obs b2':>7s} {'obs b5':>7s} | b5 flip, (t-m)|flip")
for name, R in rows.items():
    A = np.array(R, float)
    mg, tg, s2g, s5g, agree, f2, f5 = A.T
    dis = agree == 0
    o = {"n": len(A), "base_good": mg.mean(), "disagree": dis.mean(),
         "t_good_dis": tg[dis].mean(), "m_good_dis": mg[dis].mean(),
         "flip2_dis": f2[dis].mean(), "t_good_flip2": tg[dis & (f2 == 1)].mean(), "m_good_flip2": mg[dis & (f2 == 1)].mean(),
         "t_good_keep2": tg[dis & (f2 == 0)].mean(), "m_good_keep2": mg[dis & (f2 == 0)].mean(),
         "flip5_dis": f5[dis].mean(), "t_good_flip5": tg[dis & (f5 == 1)].mean(), "m_good_flip5": mg[dis & (f5 == 1)].mean(),
         "obs_gain2": (s2g - mg).mean(), "obs_gain5": (s5g - mg).mean(),
         "always_rewrite_gain": (tg - mg).mean()}
    o["pred_gain2"] = o["disagree"] * o["flip2_dis"] * (o["t_good_flip2"] - o["m_good_flip2"])
    out[name] = {k: round(float(v), 4) for k, v in o.items()}
    print(f"{name:16s} {o['n']:5d} {o['base_good']:6.3f} {o['disagree']:6.3f} | {'':17s}{o['t_good_dis']:5.3f} {o['m_good_dis']:5.3f} | "
          f"{o['flip2_dis']:5.3f} {o['t_good_flip2']:9.3f} {o['m_good_flip2']:9.3f} {o['t_good_keep2']:9.3f} | "
          f"{o['pred_gain2']:+7.4f} {o['obs_gain2']:+7.4f} {o['obs_gain5']:+7.4f} | {o['flip5_dis']:.3f}, {o['t_good_flip5']-o['m_good_flip5']:+.3f}")
json.dump(out, open("results/figures/correction_rule.json", "w"), indent=1)

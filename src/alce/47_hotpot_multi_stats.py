"""Statistics for the HotpotQA multi-citation run (46). CPU only.

Per base-correct row: what the first citation is (evidence / bridge = the other supporting paragraph / distractor),
what the reader target is, and how each condition changes the first citation and the final citation set.
95% bootstrap CI over questions (B=2000); paired condition-vs-replay tests by sign-flip permutation (10,000).
Output: results/hotpot_multicite/stats.json
"""
import json, glob
import numpy as np

rng = np.random.default_rng(0)
recs = [json.loads(l) for p in sorted(glob.glob("results/hotpot_multicite/hotpot_multi.*.jsonl")) for l in open(p)]
recs = [r for r in recs if r["resp"]["base"]["answer_correct"]]
conds = [c for c in recs[0]["resp"] if c != "base"]

def kind(r, d):
    if d is None: return "none"
    if d == r["evidence_position"]: return "evidence"
    if d in r["support_positions"]: return "bridge"
    return "distractor"

def first(r, c):
    x = r["resp"][c]["cited"]
    return x[0] if x else None

def ci(v):
    v = np.asarray(v, float); idx = rng.integers(0, len(v), (2000, len(v)))
    m = v[idx].mean(1); return [float(v.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]

def perm_p(d):
    d = np.asarray(d, float); obs = abs(d.mean())
    s = rng.choice([-1, 1], (10000, len(d))); return float((np.abs((s * d).mean(1)) >= obs - 1e-12).mean())

out = {"n_base_correct": len(recs)}
# reader target vs base first citation
rt = [kind(r, r["resp"]["base"]["events"][0]["reader_target"]) if r["resp"]["base"].get("events") else "none" for r in recs]
bf = [kind(r, first(r, "base")) for r in recs]
for name, arr in [("reader_target", rt), ("base_first_cite", bf)]:
    out[name] = {k: ci([a == k for a in arr]) for k in ["evidence", "bridge", "distractor", "none"]}
out["reader_eq_base_first"] = ci([bool(r["resp"]["base"].get("events")) and r["resp"]["base"]["events"][0]["reader_target"] == first(r, "base") for r in recs])

metrics = ["evidence_cited", "both_cited", "distractor_cited", "support_precision", "n_cited"]
out["conds"] = {}
for c in ["base"] + conds:
    o = {}
    for m in metrics:
        v = [r["resp"][c][m] if r["resp"][c][m] is not None else 0.0 for r in recs]
        o[m] = ci(v)
        if c not in ("base", "replay:STEER10:0"):
            d = np.array(v, float) - np.array([r["resp"]["replay:STEER10:0"][m] or 0.0 for r in recs], float)
            o[m + "_vs_replay"] = {"diff": ci(d), "p": perm_p(d)}
    fk = [kind(r, first(r, c)) for r in recs]
    o["first_cite"] = {k: float(np.mean([f == k for f in fk])) for k in ["evidence", "bridge", "distractor", "none"]}
    o["first_changed_vs_base"] = float(np.mean([first(r, c) != first(r, "base") for r in recs]))
    out["conds"][c] = o

# steering effect split by what the reader picked
out["by_reader_target"] = {}
for k in ["evidence", "bridge", "distractor"]:
    sel = [r for r, t in zip(recs, rt) if t == k]
    o = {"n": len(sel)}
    for c in ["replay:STEER10:0", "steer:STEER10:2", "steer:STEER10:5", "rewrite"]:
        o[c] = {m: float(np.mean([r["resp"][c][m] for r in sel])) for m in ["evidence_cited", "both_cited", "distractor_cited"]}
    out["by_reader_target"][k] = o
json.dump(out, open("results/hotpot_multicite/stats.json", "w"), indent=1)

f = lambda x: f"{x[0]:.3f} [{x[1]:.3f},{x[2]:.3f}]"
print("n base-correct", len(recs))
print("reader target:", {k: f(v) for k, v in out["reader_target"].items()})
print("base first cite:", {k: f(v) for k, v in out["base_first_cite"].items()})
print("reader == base first:", f(out["reader_eq_base_first"]))
for c, o in out["conds"].items():
    print(f"\n{c}  first-changed {o['first_changed_vs_base']:.3f}  first={ {k: round(v,3) for k,v in o['first_cite'].items()} }")
    for m in metrics:
        s = f"  {m:18s} {f(o[m])}"
        if m + "_vs_replay" in o: s += f"   vs replay {f(o[m+'_vs_replay']['diff'])} p={o[m+'_vs_replay']['p']:.4f}"
        print(s)
print("\nby reader target:")
for k, o in out["by_reader_target"].items(): print(k, json.dumps(o))

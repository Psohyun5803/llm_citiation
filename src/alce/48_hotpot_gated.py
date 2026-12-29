"""Detector-gated steering on the HotpotQA multi-citation run (46). CPU only, no new generation.

Steering in 46 touches only the first citation, and the gate uses only the base pass (the reader shares at the
first bracket and the source the model was about to cite there). So a gated condition is exactly
"steered response if the gate opens, replay response otherwise", built from rows already generated.

Gate: D = reader (CITE3) share on the source the model cites first, at its first bracket. Steer only if D < tau.
tau is chosen without the test rows: 2-fold cross-fitting over questions (pick tau on one half by mean support F1,
apply to the other half), repeated over 20 random splits; the pooled out-of-fold predictions are reported.
A fixed sweep over tau is also saved for the figure.

Support F1 per row: precision = cited supporting / cited, recall = cited supporting / 2.
Output: results/hotpot_multicite/gated.json
"""
import json, glob
import numpy as np

rng = np.random.default_rng(0)
R = [json.loads(l) for p in sorted(glob.glob("results/hotpot_multicite/hotpot_multi.*.jsonl")) for l in open(p)]
R = [r for r in R if r["resp"]["base"]["answer_correct"] and r["resp"]["base"].get("events")]
N = len(R)

def f1(r, c):
    cited = set(r["resp"][c]["cited"]); sup = set(r["support_positions"])
    if not cited: return 0.0
    tp = len(cited & sup); 
    if tp == 0: return 0.0
    p, q = tp / len(cited), tp / len(sup); return 2 * p * q / (p + q)

def first(r, c):
    x = r["resp"][c]["cited"]; return x[0] if x else None

ev0 = [r["resp"]["base"]["events"][0] for r in R]
D = np.array([e["share"][e["next"] - 1] if 1 <= e["next"] <= len(e["share"]) else 0.0 for e in ev0])
retarget = np.array([e["reader_target"] != e["next"] for e in ev0])   # steering can only matter here
bfirst = [first(r, "base") for r in R]
base_sup = np.array([b in r["support_positions"] for b, r in zip(bfirst, R)])
base_dis = np.array([b is not None and b not in r["support_positions"] for b, r in zip(bfirst, R)])

M = {}
for c in ["replay:STEER10:0", "steer:STEER10:2", "steer:STEER10:5", "rewrite"]:
    M[c] = {"f1": np.array([f1(r, c) for r in R]),
            "evidence_cited": np.array([r["resp"][c]["evidence_cited"] for r in R], float),
            "both_cited": np.array([r["resp"][c]["both_cited"] for r in R], float),
            "distractor_cited": np.array([r["resp"][c]["distractor_cited"] for r in R], float),
            "n_cited": np.array([r["resp"][c]["n_cited"] for r in R], float),
            "first_sup": np.array([first(r, c) in r["support_positions"] for r in R], float)}
NO = "replay:STEER10:0"

def gated(c, gate):
    return {m: np.where(gate, M[c][m], M[NO][m]) for m in M[NO]}

def ci(v):
    idx = rng.integers(0, len(v), (2000, len(v))); m = v[idx].mean(1)
    return [round(float(v.mean()), 4), round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]

def perm_p(d):
    s = rng.choice([-1, 1], (10000, len(d))); return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())

taus = np.round(np.arange(0.05, 1.001, 0.05), 2)
out = {"n": N, "n_retarget": int(retarget.sum()), "n_base_first_distractor": int(base_dis.sum()),
       "D_quantiles": {q: round(float(np.quantile(D, q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
       "sweep": {}, "crossfit": {}}

# fixed sweep (uses all rows; descriptive only)
for c in ["steer:STEER10:2", "steer:STEER10:5", "rewrite"]:
    out["sweep"][c] = []
    for t in taus:
        g = D < t; G = gated(c, g)
        out["sweep"][c].append({"tau": float(t), "open": round(float(g.mean()), 4),
                                **{m: round(float(G[m].mean()), 4) for m in ["f1", "evidence_cited", "both_cited", "distractor_cited", "n_cited"]}})

# cross-fitted tau
for c in ["steer:STEER10:2", "steer:STEER10:5", "rewrite"]:
    preds = {m: [] for m in M[NO]}; opens, chosen = [], []
    for rep in range(20):
        fold = rng.permutation(N) % 2
        gate = np.zeros(N, bool)
        for k in (0, 1):
            tr, te = fold != k, fold == k
            score = [np.where(D[tr] < t, M[c]["f1"][tr], M[NO]["f1"][tr]).mean() for t in taus]
            best = 0.0 if max(score) <= M[NO]["f1"][tr].mean() else taus[int(np.argmax(score))]   # 0 = never steer
            chosen.append(float(best)); gate[te] = D[te] < best
        G = gated(c, gate); opens.append(gate.mean())
        for m in G: preds[m].append(G[m])
    o = {"tau_chosen": {"median": float(np.median(chosen)), "min": min(chosen), "max": max(chosen)},
         "open_rate": round(float(np.mean(opens)), 4)}
    for m in preds:
        v = np.mean(preds[m], 0)                      # averaged over splits, one value per question
        d = v - M[NO][m]; du = v - M[c][m]
        o[m] = {"value": ci(v), "vs_replay": {"diff": ci(d), "p": perm_p(d)}, "vs_ungated": {"diff": ci(du), "p": perm_p(du)}}
    # where the gate acts: base first citation was a distractor / was supporting
    g1 = np.mean([np.zeros(N)], 0)
    out["crossfit"][c] = o

for c in ["replay:STEER10:0", "steer:STEER10:2", "steer:STEER10:5", "rewrite"]:
    out.setdefault("ungated", {})[c] = {m: ci(M[c][m]) for m in M[c]}

# conditional view at the median chosen tau (descriptive): fix / keep on the first citation
for c in ["steer:STEER10:2", "steer:STEER10:5"]:
    t = out["crossfit"][c]["tau_chosen"]["median"]; g = D < t; G = gated(c, g)
    out["crossfit"][c]["at_median_tau"] = {
        "tau": t, "open": round(float(g.mean()), 4),
        "first_fix_on_base_distractor_rows": round(float(G["first_sup"][base_dis].mean()), 4),
        "first_fix_ungated": round(float(M[c]["first_sup"][base_dis].mean()), 4),
        "first_keep_on_base_support_rows": round(float(G["first_sup"][base_sup].mean()), 4),
        "first_keep_ungated": round(float(M[c]["first_sup"][base_sup].mean()), 4),
        "open_on_base_distractor_rows": round(float(g[base_dis].mean()), 4),
        "open_on_base_support_rows": round(float(g[base_sup].mean()), 4)}
json.dump(out, open("results/hotpot_multicite/gated.json", "w"), indent=1)

f = lambda x: f"{x[0]:.3f} [{x[1]:.3f},{x[2]:.3f}]"
print(f"n {N}  retarget {retarget.sum()}  base-first distractor {base_dis.sum()}  D quantiles {out['D_quantiles']}")
print("\nungated:"); [print(f"  {c:18s}", {m: round(v[0], 3) for m, v in o.items()}) for c, o in out["ungated"].items()]
print("\nsweep steer b2 (tau, open, f1, ev, both, dis):")
for s in out["sweep"]["steer:STEER10:2"]: print("  ", s["tau"], s["open"], s["f1"], s["evidence_cited"], s["both_cited"], s["distractor_cited"])
for c, o in out["crossfit"].items():
    print(f"\ncrossfit {c}  tau {o['tau_chosen']}  open {o['open_rate']}")
    for m in ["f1", "evidence_cited", "both_cited", "distractor_cited", "n_cited"]:
        print(f"  {m:17s} {f(o[m]['value'])}  vs replay {f(o[m]['vs_replay']['diff'])} p={o[m]['vs_replay']['p']:.4f}"
              f"  vs ungated {f(o[m]['vs_ungated']['diff'])} p={o[m]['vs_ungated']['p']:.4f}")
    if "at_median_tau" in o: print("  ", o["at_median_tau"])

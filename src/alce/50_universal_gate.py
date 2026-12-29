"""Is there one correction rule that transfers across datasets and models? CPU only.

Rule: when the reader target t differs from the model's citation m, switch to t only if the reader is confident:
  log-ratio margin  r = log(share[t] / share[m]) >= tau        (scale-free across 5/10/20 sources)
Applied as a rewrite of the first citation (b=5 steering matches it on 97.7-99.9% of rows).
tau is fit ONCE, on PopQA Llama train rows, by maximising citation accuracy, then applied unchanged to every
other model and dataset. Reference rules: never switch (base), always switch.

Reader shares: PopQA = PRE3 heads at the last prompt token (attn_chat_pre.npz, same as the steering target);
NQ / HotpotQA = the shares logged at the first citation by 44 / 46.
Output: results/figures/universal_gate.json

--labels nli: "good" and the row set come from the LLM judge (51_nli_judge.py) instead of the gold-document rules:
  rows   = the judge says the answer is correct (PopQA: among the rows 51 judged)
  good k = source k entails the sentence carrying the first citation
  output results/figures/universal_gate_nli.json

--mm9: also the 9-source NQ / HotpotQA runs of all four models (run_multimodel9.sh; settings "NQ9 <pos> <Model>",
"HotpotQA9 <Model>", labels from labels_mm9.jsonl); output name gets a _mm9 suffix. tau is still fit on PopQA Llama.
"""
import argparse, json, glob
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--labels", choices=["gold", "nli"], default="gold")
ap.add_argument("--tau", type=float, default=None, help="fixed tau instead of fitting (robustness check; no output file)")
ap.add_argument("--mm9", action="store_true")
ARGS = ap.parse_args(); LAB = ARGS.labels
NLI = {}
if LAB == "nli":
    for fn in ["results/nli_judge/labels.jsonl"] + (["results/nli_judge/labels_mm9.jsonl"] if ARGS.mm9 else []):
        for l in open(fn):
            j = json.loads(l)
            NLI[(j["setting"], j["instance_key"])] = j

rng = np.random.default_rng(0)
EPS = 1e-4
sets = {}  # name -> dict(r=..., tg=..., mg=..., split=...)

def put(name, r, tg, mg, split="test", key=None, t=None, m=None):
    if LAB == "nli":
        j = NLI.get((name, key))
        if j is None or j["answer_correct"] is not True or j["supported_by"] is None:
            return
        sb = set(j["supported_by"]); tg, mg = t in sb, m in sb
    d = sets.setdefault(name, {"r": [], "tg": [], "mg": [], "split": []})
    d["r"].append(r); d["tg"].append(tg); d["mg"].append(mg); d["split"].append(split)

for sub, mdl in [("v4", "Llama"), ("v4_qwen", "Qwen"), ("v4_mistral", "Mistral"), ("v4_gemma", "Gemma")]:
    z = np.load(f"results/{sub}/attn_chat_pre.npz", allow_pickle=True)
    heads = json.load(open(f"results/{sub}/kl_analysis_chat_pre.json"))["selected_heads"]["sel:D:MIS_vs_C"][:3]
    raw = z["raw"]; sh = 0
    for h in heads:
        l, k = (int(x) for x in h[1:].split("H")); P = raw[:, l, k].astype(float)
        sh = sh + P / np.clip(P.sum(-1, keepdims=True), 1e-12, None)
    sh = sh / len(heads)
    ok = z["tf_ok"] & np.isin(z["label"], ["CORRECT", "MISATTRIBUTION"]) & (z["cited"] >= 1)
    for i in np.where(ok)[0]:
        s = sh[i]; m = int(z["cited"][i]); t = int(np.argmax(s)) + 1; ev = int(z["evidence"][i])
        r = np.log((s[t - 1] + EPS) / (s[m - 1] + EPS))
        put(f"PopQA {mdl}", r, t == ev, m == ev, str(z["split"][i]), str(z["instance_key"][i]), t, m)

for f in sorted(glob.glob("results/litm_steer/nq*.jsonl")):
    for l in open(f):
        x = json.loads(l)
        if (LAB == "gold" and not x["label"]["base"]["answer_correct"]) or not x.get("events"): continue
        e = x["events"][0]; m, t = e["base_digit"], e["target"]
        if not 1 <= m <= x["ndoc"]: continue
        s = e["share"]; ev = x["evidence_position"]
        pos = "first" if x["gold_at"] == 0 else "last" if x["gold_at"] == x["ndoc"] - 1 else "middle"
        put(f"NQ{x['ndoc']} {pos}", np.log((s[t - 1] + EPS) / (s[m - 1] + EPS)), t == ev, m == ev, key=x["instance_key"], t=t, m=m)

for f in sorted(glob.glob("results/hotpot_multicite/hotpot_multi.*.jsonl")):
    for l in open(f):
        x = json.loads(l); b = x["resp"]["base"]
        if (LAB == "gold" and not b["answer_correct"]) or not b.get("events"): continue
        e = b["events"][0]; m, t = e["next"], e["reader_target"]
        if not 1 <= m <= 10: continue
        s = e["share"]; sup = set(x["support_positions"])
        put("HotpotQA", np.log((s[t - 1] + EPS) / (s[m - 1] + EPS)), t in sup, m in sup, key=x["instance_key"], t=t, m=m)

MODELS = {"llama": "Llama", "qwen": "Qwen", "mistral": "Mistral", "gemma": "Gemma"}
for tag, mdl in (MODELS.items() if ARGS.mm9 else []):
    for f in sorted(glob.glob(f"results/litm9/{tag}/nq9g*.jsonl")):
        for l in open(f):
            x = json.loads(l)
            if (LAB == "gold" and not x["label"]["base"]["answer_correct"]) or not x.get("events"): continue
            e = x["events"][0]; m, t = e["base_digit"], e["target"]
            if not 1 <= m <= x["ndoc"]: continue
            s = e["share"]; ev = x["evidence_position"]
            pos = {0: "first", 4: "middle", 8: "last"}[x["gold_at"]]
            put(f"NQ9 {pos} {mdl}", np.log((s[t - 1] + EPS) / (s[m - 1] + EPS)), t == ev, m == ev, key=x["instance_key"], t=t, m=m)
    for f in sorted(glob.glob(f"results/hotpot9/{tag}/hotpot_multi.*.jsonl")):
        for l in open(f):
            x = json.loads(l); b = x["resp"]["base"]
            if (LAB == "gold" and not b["answer_correct"]) or not b.get("events"): continue
            e = b["events"][0]; m, t = e["next"], e["reader_target"]
            s = e["share"]
            if m is None or not 1 <= m <= len(s): continue
            sup = set(x["support_positions"])
            put(f"HotpotQA9 {mdl}", np.log((s[t - 1] + EPS) / (s[m - 1] + EPS)), t in sup, m in sup, key=x["instance_key"], t=t, m=m)

for d in sets.values():
    for k in ("r", "tg", "mg"): d[k] = np.array(d[k], float)
    d["split"] = np.array(d["split"])

def acc(d, tau, sel):
    sw = d["r"][sel] >= tau
    return np.where(sw, d["tg"][sel], d["mg"][sel])

# fit tau on PopQA Llama train
fit = sets["PopQA Llama"]; tr = fit["split"] == "train"
grid = np.round(np.arange(0.0, 3.01, 0.1), 2)
score = [acc(fit, t, tr).mean() for t in grid]
tau = float(grid[int(np.argmax(score))]) if ARGS.tau is None else ARGS.tau

def ci(v):
    idx = rng.integers(0, len(v), (2000, len(v))); m = v[idx].mean(1)
    return [round(float(v.mean()), 4), round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]

def perm_p(d):
    s = rng.choice([-1, 1], (10000, len(d))); return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())

out = {"tau_fit_on": "PopQA Llama train", "tau": tau, "settings": {}}
print(f"tau (log share ratio) fit on PopQA Llama train = {tau}  (reader must give >= {np.exp(tau):.2f}x the cited source's share)\n")
print(f"{'setting':14s} {'n':>5s}  {'base':>6s} {'always':>7s} {'gated':>7s}  gated-base [95% CI] p        switched")
for name, d in sets.items():
    sel = d["split"] == "test"
    base = d["mg"][sel]; alw = np.where(d["r"][sel] > 0, d["tg"][sel], d["mg"][sel]); g = acc(d, tau, sel)
    dg = g - base
    o = {"n": int(sel.sum()), "base": round(float(base.mean()), 4), "always": round(float(alw.mean()), 4),
         "gated": ci(g), "gated_minus_base": ci(dg), "p_vs_base": perm_p(dg),
         "gated_minus_always": ci(g - alw), "p_vs_always": perm_p(g - alw),
         "switched": round(float((d["r"][sel] >= tau).mean()), 4),
         "best_tau_in_hindsight": float(grid[int(np.argmax([acc(d, t, sel).mean() for t in grid]))])}
    out["settings"][name] = o
    c = o["gated_minus_base"]
    print(f"{name:14s} {o['n']:5d}  {o['base']:6.3f} {o['always']:7.3f} {g.mean():7.3f}  {c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}] p={o['p_vs_base']:.4f}  {o['switched']:.3f}  (hindsight tau {o['best_tau_in_hindsight']})")
out["labels"] = LAB
if ARGS.tau is not None: raise SystemExit
fn = "results/figures/universal_gate" + ("" if LAB == "gold" else "_nli") + ("_mm9" if ARGS.mm9 else "") + ".json"
json.dump(out, open(fn, "w"), indent=1)

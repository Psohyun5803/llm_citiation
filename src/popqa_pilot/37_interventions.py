"""Citation-position interventions on Llama-3.1-8B-Instruct (PopQA TEST, fixed source spans).

Five families, all applied only at the position right before the answer-citation digit
(the same position the dominance indicator is read from); the generated answer text is
not changed, so an intervention can only change WHICH source number is cited.

  1 amp      critical-head amplification      O_h' = (1+a) O_h  (critical heads; random-head control)
  2 steer    contrastive activation steering  h' = h + a v,  v = mean(h|CORRECT) - mean(h|ERR)
             (ERR = MIS+FAB, MIS, FAB; residual stream after block l; vectors from TRAIN)
  3 sup      error-specific head suppression   O_h' = (1-b) O_h  (heads whose per-head dominance is
             higher in MIS (or FAB) than in CORRECT on TRAIN, among Phase-1 TV top-50; random control)
  4 adapt    adaptive strength                 a(D) = k (tau - D) for D < tau on the critical heads;
             piecewise policies (weak / strong by the 3-class cuts) are evaluated offline from family 1
  5 band     layer bands                       steering vectors at early / mid / late layers (family 2),
             and amplification of the 3 best source-tracking heads of each band

Candidate set: TEST instances (model argmax == cited digit, as in dominance_eval) with dominance
D < tau_hi (upper 3-class cut from dominance_eval.json). Instances with D >= tau_hi are never
intervened on by any gated policy, so every gated policy with tau <= tau_hi is evaluated exactly.

Subcommands
  prep     head sets (TRAIN only) + steering vectors (one clean forward pass over TRAIN)
  run      every condition on the candidate set; one .npz per condition, resumable,
           --num-shards/--shard-index split the conditions across GPUs
  analyze  summary.{json,log}  (38_analyze_interventions.py)
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent


def _load(name, fn):
    s = importlib.util.spec_from_file_location(name, HERE / fn)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


de = _load("de", "dominance_eval.py")

AMP_ALPHAS = (1.0, 2.0, 4.0)          # O' = (1+a) O
SUP_BETAS = (0.5, 1.0)                # O' = (1-b) O   (b = 1 is zero-ablation)
STEER_ALPHAS = (1.0, 2.0, 4.0)        # h' = h + a v
ADAPT_KS = (2.0, 4.0, 8.0)            # a_i = k (tau_hi - D_i)
N_RANDOM = 3                          # random-head control sets
N_SEL = 3                             # heads per selected set (= number of critical heads)


def hname(l, h):
    return f"L{l}H{h}"


def parse(s):
    l, h = s[1:].split("H")
    return int(l), int(h)


def bands(L):
    a, b = L // 3, 2 * L // 3
    return {"early": list(range(0, a)), "mid": list(range(a, b)), "late": list(range(b, L))}


def steer_layers(L):
    return {"early": [L // 4], "mid": [L // 2], "late": [3 * L // 4], "all3": [L // 4, L // 2, 3 * L // 4]}


def paths(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out / "head_sets.json", out / "steer_vectors.npz", out / "candidates.npz"


# ---------------------------------------------------------------- prep
def per_head_dominance(d):
    sh = de.shares(d)                                   # [n, L, H, 3]
    n = len(d["cited"])
    c = d["cited"] - 1
    ar = np.arange(n)
    x = sh[ar, :, :, c]                                 # [n, L, H]
    o = sh.copy()
    o[ar, :, :, c] = -1
    return x - o.max(-1)


def make_head_sets(a):
    tr, _ = de.load(a.train_npz)
    ev = json.load(open(a.eval_json))
    tv = np.array(json.load(open(a.phase1))["tv_grid"])
    L, H = tv.shape
    crit = [parse(h) for h in ev["critical_heads"]]
    otr = tr["outcome"]
    Dh = per_head_dominance(tr)
    medC = np.median(Dh[otr == "CORRECT"], 0)
    top50 = [divmod(int(i), H) for i in np.argsort(-tv.ravel())[:50]]
    sets = {"critical": [hname(*x) for x in crit]}
    info = {}
    for cls, key in (("MISATTRIBUTION", "mis_heads"), ("FABRICATION", "fab_heads")):
        score = np.median(Dh[otr == cls], 0) - medC         # > 0: head favours the cited source more in errors
        cand = [x for x in top50 if x not in crit]
        cand.sort(key=lambda x: -score[x])
        sets[key] = [hname(*x) for x in cand[:N_SEL]]
        info[key] = {hname(*x): float(score[x]) for x in cand[:N_SEL]}
    c = otr == "CORRECT"
    track = (tr["raw"][c].argmax(-1) + 1 == tr["cited"][c][:, None, None]).mean(0)
    for b, layers in bands(L).items():
        cand = [(l, h) for l in layers for h in range(H)]
        cand.sort(key=lambda x: -track[x])
        sets[f"band_{b}"] = [hname(*x) for x in cand[:N_SEL]]
        info[f"band_{b}"] = {hname(*x): float(track[x]) for x in cand[:N_SEL]}
    used = {parse(h) for k, v in sets.items() for h in v}
    pool = [(l, h) for l in range(L) for h in range(H) if (l, h) not in used]
    rng = np.random.default_rng(0)
    for s in range(N_RANDOM):
        pick = rng.choice(len(pool), N_SEL, replace=False)
        sets[f"random{s}"] = [hname(*pool[i]) for i in pick]
    return {"sets": sets, "score_or_tracking": info, "n_layers": int(L), "n_heads": int(H)}


def load_rows(path):
    return {r["instance_key"]: r for r in map(json.loads, open(path))}


def build(p2, tok, rows, keys):
    insts = []
    for k in keys:
        inst = p2.build_instance(tok, rows[k])
        if inst is None:
            raise RuntimeError(f"build_instance failed for {k} (it succeeded during extraction)")
        insts.append(inst)
    return insts


def forward_batches(model, p2, insts, bs, hooks_fn, digit_ids, cap_fn=None, log_every=50, tag=""):
    """Run batches sorted by length. hooks_fn(idx, tpos, ar) -> fwd_hooks. Returns P [n, 3]."""
    order = sorted(range(len(insts)), key=lambda i: len(insts[i]["ids"]))
    P = np.zeros((len(insts), 3), dtype=np.float32)
    t0 = time.time()
    for bi, b in enumerate(range(0, len(order), bs)):
        idx = order[b: b + bs]
        chunk = [insts[i] for i in idx]
        tokens, mask = p2.pad_batch(chunk, model.tokenizer.eos_token_id)
        tokens, mask = tokens.to(model.cfg.device), mask.to(model.cfg.device)
        tpos = torch.tensor([c["target_pos"] for c in chunk], device=model.cfg.device)
        ar = torch.arange(len(chunk), device=model.cfg.device)
        with torch.no_grad():
            logits = model.run_with_hooks(tokens, attention_mask=mask, fwd_hooks=hooks_fn(idx, tpos, ar))
        P[idx] = torch.softmax(logits[ar, tpos][:, digit_ids].float(), -1).cpu().numpy()
        if cap_fn is not None:
            cap_fn(idx)
        del logits
        if log_every and bi % log_every == 0:
            done = min(b + bs, len(order))
            rate = done / (time.time() - t0)
            print(f"  {tag} {done}/{len(order)}  {rate:.1f}/s", flush=True)
    return P


def cmd_prep(a):
    p_sets, p_vec, p_cand = paths(a)
    sets = make_head_sets(a)
    json.dump(sets, open(p_sets, "w"), indent=1)
    print("head sets (TRAIN only):")
    for k, v in sets["sets"].items():
        print(f"  {k:12s} {v}  {sets['score_or_tracking'].get(k, '')}")

    # candidate set (TEST)
    te, _ = de.load(a.test_npz)
    ev = json.load(open(a.eval_json))
    crit = [parse(h) for h in ev["critical_heads"]]
    D = de.dominance(te, crit)
    lo, hi = ev["three_class"]["cuts"]
    m = D < hi
    rows = load_rows(a.test_jsonl)
    sup = [(rows[k].get("judge_v3") or {}).get("supported_by") or [] for k in te["instance_key"][m]]
    np.savez(p_cand, instance_key=te["instance_key"][m], outcome=te["outcome"][m], cited=te["cited"][m],
             evidence=te["evidence"][m], D=D[m], p_base_extract=te["p_digits"][m],
             supported_by=np.array([json.dumps(s) for s in sup]),
             n_test=len(D), n_test_by_class=np.array([(te["outcome"] == c).sum() for c in de.CLS]),
             tau_lo=lo, tau_hi=hi)
    print(f"candidate set: {m.sum()} / {len(D)} TEST rows with D < {hi:+.3f}  "
          + str({c: int((te['outcome'][m] == c).sum()) for c in de.CLS}))

    if p_vec.exists():
        print(f"{p_vec} exists, skipping the TRAIN pass")
        return
    p2 = _load("p2", "07_phase2_decision_state.py")
    tr, _ = de.load(a.train_npz)
    model = p2.load_model(a.device)
    tok = model.tokenizer
    L = model.cfg.n_layers
    layers = sorted({l for v in steer_layers(L).values() for l in v})
    keys, outc = list(tr["instance_key"]), tr["outcome"]
    if a.limit > 0:                                     # smoke test only: a few rows of each class
        sel = np.concatenate([np.where(outc == c)[0][: a.limit] for c in de.CLS])
        keys, outc = [keys[i] for i in sel], outc[sel]
    insts = build(p2, tok, load_rows(a.train_jsonl), keys)
    d = model.cfg.d_model
    S = {c: np.zeros((len(layers), d)) for c in de.CLS}
    N = {c: 0 for c in de.CLS}
    cap = {}

    def hooks_fn(idx, tpos, ar):
        def mk(l):
            def hook(r, hook):
                cap[l] = r[ar, tpos].float().cpu().numpy()
            return hook
        return [(f"blocks.{l}.hook_resid_post", mk(l)) for l in layers]

    def cap_fn(idx):
        for j, i in enumerate(idx):
            c = outc[i]
            N[c] += 1
            for li, l in enumerate(layers):
                S[c][li] += cap[l][j]

    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in (1, 2, 3)]
    forward_batches(model, p2, insts, a.batch_size, hooks_fn, digit_ids, cap_fn, tag="train pass")
    mu = {c: S[c] / max(N[c], 1) for c in de.CLS}
    err = (S["MISATTRIBUTION"] + S["FABRICATION"]) / (N["MISATTRIBUTION"] + N["FABRICATION"])
    vec = {"err": mu["CORRECT"] - err, "mis": mu["CORRECT"] - mu["MISATTRIBUTION"], "fab": mu["CORRECT"] - mu["FABRICATION"]}
    np.savez(p_vec, layers=np.array(layers), **{f"v_{k}": v.astype(np.float32) for k, v in vec.items()},
             **{f"mu_{c[:3]}": mu[c].astype(np.float32) for c in de.CLS}, n=np.array([N[c] for c in de.CLS]))
    for k, v in vec.items():
        print(f"  v_{k}: |v| per layer {np.round(np.linalg.norm(v, axis=1), 2).tolist()}  "
              f"(|mu_C| {np.round(np.linalg.norm(mu['CORRECT'], axis=1), 1).tolist()})")
    print(f"wrote {p_vec}  n={N}")


# ---------------------------------------------------------------- run
def conditions(sets, L):
    S = sets["sets"]
    C = [("base", {"kind": "none"})]
    for a in AMP_ALPHAS:
        C.append((f"amp_crit_a{a:g}", {"kind": "head", "set": "critical", "scale": 1 + a}))
        for s in range(N_RANDOM):
            C.append((f"amp_random{s}_a{a:g}", {"kind": "head", "set": f"random{s}", "scale": 1 + a}))
    for b in SUP_BETAS:
        for key in ("mis_heads", "fab_heads") + tuple(f"random{s}" for s in range(N_RANDOM)):
            C.append((f"sup_{key}_b{b:g}", {"kind": "head", "set": key, "scale": 1 - b}))
    for v in ("err", "mis", "fab"):
        for band, layers in steer_layers(L).items():
            for a in STEER_ALPHAS:
                C.append((f"steer_{v}_{band}_a{a:g}", {"kind": "resid", "vec": v, "layers": layers, "alpha": a}))
    for band in bands(L):
        for a in AMP_ALPHAS:
            C.append((f"amp_band_{band}_a{a:g}", {"kind": "head", "set": f"band_{band}", "scale": 1 + a}))
    for k in ADAPT_KS:
        C.append((f"adapt_crit_k{k:g}", {"kind": "head", "set": "critical", "adaptive_k": k}))
    assert all(sp.get("set", "critical") in S for _, sp in C)
    return C


def cmd_run(a):
    p_sets, p_vec, p_cand = paths(a)
    p2 = _load("p2", "07_phase2_decision_state.py")
    sets = json.load(open(p_sets))
    cand = dict(np.load(p_cand, allow_pickle=True))
    vecs = dict(np.load(p_vec))
    model = p2.load_model(a.device)
    tok = model.tokenizer
    L = model.cfg.n_layers
    conds = conditions(sets, L)
    mine = [c for i, c in enumerate(conds) if i % a.num_shards == a.shard_index]
    if a.only:
        mine = [c for c in mine if any(c[0].startswith(p) for p in a.only)]
    todo = [c for c in mine if not (Path(a.out_dir) / f"cond_{c[0]}.npz").exists()]
    print(f"{len(conds)} conditions total; this shard {len(mine)}; to do {len(todo)}", flush=True)
    if not todo:
        return
    if a.limit > 0:                                     # smoke test only
        cand = {k: (v[: a.limit] if getattr(v, "ndim", 0) else v) for k, v in cand.items()}
    keys = list(cand["instance_key"])
    insts = build(p2, tok, load_rows(a.test_jsonl), keys)
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in (1, 2, 3)]
    D = torch.tensor(cand["D"], dtype=torch.float32)
    tau_hi = float(cand["tau_hi"])
    vl = {int(l): i for i, l in enumerate(vecs["layers"])}
    dt = next(model.parameters()).dtype

    for name, sp in todo:
        t0 = time.time()

        def hooks_fn(idx, tpos, ar, sp=sp):
            if sp["kind"] == "none":
                return []
            if sp["kind"] == "resid":
                hooks = []
                for l in sp["layers"]:
                    v = torch.tensor(vecs[f"v_{sp['vec']}"][vl[l]], device=tpos.device, dtype=dt) * sp["alpha"]

                    def hook(r, hook, v=v):
                        r[ar, tpos] = r[ar, tpos] + v
                        return r
                    hooks.append((f"blocks.{l}.hook_resid_post", hook))
                return hooks
            heads = [parse(h) for h in sets["sets"][sp["set"]]]
            if "adaptive_k" in sp:
                s = 1 + sp["adaptive_k"] * (tau_hi - D[idx]).clamp(min=0)
            else:
                s = torch.full((len(idx),), float(sp["scale"]))
            s = s.to(tpos.device, dt)
            by_layer = {}
            for l, h in heads:
                by_layer.setdefault(l, []).append(h)
            hooks = []
            for l, hs in by_layer.items():
                def hook(z, hook, hs=hs):                        # z [b, pos, head, d_head]
                    for h in hs:
                        z[ar, tpos, h] = z[ar, tpos, h] * s[:, None]
                    return z
                hooks.append((f"blocks.{l}.attn.hook_z", hook))
            return hooks

        P = forward_batches(model, p2, insts, a.batch_size, hooks_fn, digit_ids, log_every=0)
        np.savez(Path(a.out_dir) / f"cond_{name}.npz", p=P, instance_key=cand["instance_key"])
        moved = (P.argmax(1) + 1 != cand["cited"]).mean()
        print(f"[{time.strftime('%H:%M:%S')}] {name}: {time.time() - t0:.0f}s  citation changed {moved:.1%}", flush=True)
        if name == "base":
            agree = (P.argmax(1) == cand["p_base_extract"].argmax(1)).mean()
            print(f"  base sanity: argmax agrees with the extraction pass on {agree:.1%} of rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run"])
    ref = ROOT / "data/llama_reference"
    res = ROOT / "results/llama31_8b_fixed"
    ap.add_argument("--train-jsonl", default=str(ref / "llama_outcomes_v3_analysis_train.jsonl"))
    ap.add_argument("--test-jsonl", default=str(ref / "llama_outcomes_v3_analysis_test.jsonl"))
    ap.add_argument("--phase1", default=str(ref / "phase1_critical_heads.json"))
    ap.add_argument("--train-npz", default=str(res / "attn_train.npz"))
    ap.add_argument("--test-npz", default=str(res / "attn_test.npz"))
    ap.add_argument("--eval-json", default=str(res / "dominance_eval.json"))
    ap.add_argument("--out-dir", default=str(res / "interventions"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="smoke test only (use with a scratch --out-dir)")
    ap.add_argument("--only", nargs="*", default=None, help="run only conditions whose name starts with these prefixes")
    a = ap.parse_args()
    {"prep": cmd_prep, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()

"""RQ1 causal test (fixed spans, any model): does the critical heads' attention MEDIATE the citation?

At the position right before the citation digit, the attention row of every head in a set is
replaced by  (1 - beta) * a + beta * u_k,  u_k uniform over the tokens of source k (a NON-cited
source; both alternatives are run). Nothing else changes. We read the restricted 1/2/3 softmax.

Head sets (all sizes = number of critical heads):
  critical     the model's critical heads (dominance_eval.json)
  rand_same    for each critical head a random other head of the SAME layer, outside TV top-30
               (10 fixed sets, instance i uses set i % 10)
  rand_any     random heads outside TV top-30, any layer (10 fixed sets), as in 16_steer_causal

Output: one JSON line per instance (resumable): instance_key, outcome, cited, evidence,
base [p1,p2,p3], steer {set|beta|target: [p1,p2,p3]}.

  CITE_MODEL_ID=... venv/bin/python src/popqa_pilot/44_attention_steer_causal.py \
      --generations <analysis_test.jsonl> --res results/<tag> --device cuda:0
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np
import torch

_spec = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("07_phase2_decision_state.py"))
p2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p2)


def parse(h):
    l, hh = h[1:].split("H")
    return int(l), int(hh)


def random_sets(tv, crit, n_sets=10, seed=0):
    L, H = tv.shape
    top30 = {divmod(int(i), H) for i in np.argsort(-tv.ravel())[:30]}
    rng = np.random.default_rng(seed)
    same, anyl = [], []
    pool_any = [(l, h) for l in range(L) for h in range(H) if (l, h) not in top30]
    for _ in range(n_sets):
        s = []
        for l, _h in crit:
            cand = [(l, h) for h in range(H) if (l, h) not in top30 and (l, h) not in crit and (l, h) not in s]
            s.append(cand[rng.integers(len(cand))])
        same.append(s)
        idx = rng.choice(len(pool_any), len(crit), replace=False)
        anyl.append([pool_any[i] for i in idx])
    return same, anyl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", required=True)
    ap.add_argument("--res", required=True, help="results/<tag> with dominance_eval.json and phase1_critical_heads.json")
    ap.add_argument("--phase1", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--betas", type=float, nargs="+", default=[1.0, 0.5])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mem-frac", type=float, default=0.0)
    a = ap.parse_args()
    res = Path(a.res)
    out = Path(a.out or res / "steer_causal" / "steer_test.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    crit = [parse(h) for h in json.load(open(res / "dominance_eval.json"))["critical_heads"]]
    p1 = a.phase1 or (res / "phase1_critical_heads.json")
    tv = np.array(json.load(open(p1))["tv_grid"])
    rsame, rany = random_sets(tv, crit)
    json.dump({"critical": crit, "rand_same": rsame, "rand_any": rany}, open(out.parent / "head_sets.json", "w"))
    print(f"critical {crit}\nrand_same {rsame[:3]}...\nrand_any {rany[:3]}...", flush=True)

    done = set()
    if out.exists():
        for l in open(out):
            try:
                done.add(json.loads(l)["instance_key"])
            except json.JSONDecodeError:
                pass
    rows = [json.loads(l) for l in open(a.generations)]
    rows = [r for r in rows if r["citation_outcome"] in ("CORRECT", "MISATTRIBUTION", "FABRICATION") and r["instance_key"] not in done]

    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, torch.device(a.device))
    model = p2.load_model(a.device)
    tok = model.tokenizer
    dev = model.cfg.device
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in (1, 2, 3)]
    items = [(r, i) for r, i in ((r, p2.build_instance(tok, r)) for r in rows) if i is not None]
    items.sort(key=lambda x: (x[0]["citation_outcome"] == "CORRECT", len(x[1]["ids"])))
    print(f"{len(items)} instances to run ({len(done)} already done)", flush=True)

    f = open(out, "a")
    for b in range(0, len(items), a.batch_size):
        chunk = items[b: b + a.batch_size]
        insts = [c[1] for c in chunk]
        tokens, mask = p2.pad_batch(insts, tok.eos_token_id)
        tokens, mask = tokens.to(dev), mask.to(dev)
        n, seq = tokens.shape
        tpos = torch.tensor([c["target_pos"] for c in insts], device=dev)
        ar = torch.arange(n, device=dev)
        u = torch.zeros(n, 3, seq, device=dev)
        for j, c in enumerate(insts):
            for k in (1, 2, 3):
                s, e = c["spans"][k]
                u[j, k - 1, s:e] = 1.0 / (e - s)
        alts = [[k for k in (1, 2, 3) if k != c["cited_position"]] for c in insts]   # two non-cited targets
        ridx = [(b + j) % len(rsame) for j in range(n)]

        def run(hooks):
            with torch.no_grad():
                lg = model.run_with_hooks(tokens, attention_mask=mask, fwd_hooks=hooks)
            p = torch.softmax(lg[ar, tpos][:, digit_ids].float(), -1).cpu().numpy()
            del lg
            return p

        base = run([])
        resd = {}
        for hs in ("critical", "rand_same", "rand_any"):
            heads = [crit] * n if hs == "critical" else [(rsame if hs == "rand_same" else rany)[i] for i in ridx]
            for beta in a.betas:
                for t in (0, 1):
                    tk = torch.tensor([alts[j][t] - 1 for j in range(n)], device=dev)
                    by_layer = {}
                    for j, hl in enumerate(heads):
                        for l, h in hl:
                            by_layer.setdefault(l, []).append((j, h))

                    def make_hook(pairs, beta=beta, tk=tk):
                        js = torch.tensor([p[0] for p in pairs], device=dev)
                        hh = torch.tensor([p[1] for p in pairs], device=dev)

                        def hook(pattern, hook):
                            tp = tpos[js]
                            row = pattern[js, hh, tp, :]
                            pattern[js, hh, tp, :] = ((1 - beta) * row.float() + beta * u[js, tk[js]]).to(pattern.dtype)
                            return pattern
                        return hook

                    hooks = [(f"blocks.{l}.attn.hook_pattern", make_hook(pairs)) for l, pairs in by_layer.items()]
                    resd[f"{hs}|{beta}|{t}"] = run(hooks)
        for j, (r, inst) in enumerate(chunk):
            f.write(json.dumps({
                "instance_key": r["instance_key"], "outcome": r["citation_outcome"],
                "cited": r["cited_position"], "evidence": r["evidence_position"], "targets": alts[j],
                "rand_same": rsame[ridx[j]], "rand_any": rany[ridx[j]],
                "base": base[j].round(5).tolist(),
                "steer": {c: v[j].round(5).tolist() for c, v in resd.items()},
            }) + "\n")
        f.flush()
        if (b // a.batch_size) % 50 == 0:
            print(f"  {min(b + a.batch_size, len(items))}/{len(items)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

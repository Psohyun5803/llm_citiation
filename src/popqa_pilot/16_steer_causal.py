"""Stage-1 causal check: attention steering on source-tracking heads.

At the position right before the answer-citation digit, the attention row of each
steered head is replaced by
    (1 - beta) * a  +  beta * u_k
where u_k is uniform over the tokens of source k. We then read the restricted
softmax over digit tokens 1/2/3 at that position. Earlier positions are untouched.

Head sets:
  tracking     L13H18, L17H24, L13H1   (top-TV heads that track the cited source)
  tracking6    tracking + L14H5, L13H0, L13H16 (all 6 top-30 TV heads with track >= 0.7)
  tv_nontrack  L15H8, L10H2, L31H14    (top-TV heads at chance-level tracking)
  random       3 random heads outside the top-30 TV heads; 10 fixed sets,
               instance i uses set i % 10
Conditions: head set x beta in {0.5, 1.0} x target source k in {1,2,3}, plus baseline.

Output is one JSON line per instance (appended after every batch, resumable):
  instance_key, outcome, cited, evidence, base [p1,p2,p3], steer {cond: [p1,p2,p3]}

  venv/bin/python src/popqa_pilot/16_steer_causal.py --shard 0 --n-shards 2 --device cuda:1
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
_spec = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("07_phase2_decision_state.py"))
p2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p2)

TRACKING = [(13, 18), (17, 24), (13, 1)]
TV_NONTRACK = [(15, 8), (10, 2), (31, 14)]
TRACKING6 = TRACKING + [(14, 5), (13, 0), (13, 16)]
BETAS = (0.5, 1.0)


def random_sets(phase1, n_sets=10, k=3, seed=0):
    tv = np.array(json.load(open(phase1))["tv_grid"])
    top30 = set(np.argsort(-tv.ravel())[:30].tolist())
    pool = [i for i in range(tv.size) if i not in top30]
    rng = np.random.default_rng(seed)
    return [[divmod(int(i), tv.shape[1]) for i in rng.choice(pool, k, replace=False)] for _ in range(n_sets)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", default=str(ROOT / "data/popqa_full/llama_outcomes_v3_analysis_test.jsonl"))
    ap.add_argument("--phase1", default=str(ROOT / "results/full/phase1_critical_heads.json"))
    ap.add_argument("--out", default=str(ROOT / "results/full/steer_causal_test.jsonl"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()

    out = Path(f"{args.out}.shard{args.shard}")
    done = set()
    if out.exists():
        for l in open(out):
            try:
                done.add(json.loads(l)["instance_key"])
            except json.JSONDecodeError:
                pass

    rows = [json.loads(l) for l in open(args.generations)]
    rows = [r for r in rows if r["citation_outcome"] in ("CORRECT", "MISATTRIBUTION", "FABRICATION")]
    rows = [r for i, r in enumerate(rows) if i % args.n_shards == args.shard]
    rsets = random_sets(args.phase1)
    print(f"shard {args.shard}: {len(rows)} rows, {len(done)} already done", flush=True)
    print(f"random sets: {rsets}", flush=True)

    model = p2.load_model(args.device)
    tok = model.tokenizer
    dev = model.cfg.device
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in (1, 2, 3)]

    items = []
    for r in rows:
        if r["instance_key"] in done:
            continue
        inst = p2.build_instance(tok, r)
        if inst is not None:
            items.append((r, inst))
    # errors first so the rare classes finish early; then by length within each group
    items.sort(key=lambda x: (x[0]["citation_outcome"] == "CORRECT", len(x[1]["ids"])))
    print(f"{len(items)} instances to run", flush=True)

    conds = [(hs, beta, k) for hs in ("tracking", "tracking6", "tv_nontrack", "random") for beta in BETAS for k in (1, 2, 3)]
    f = open(out, "a")
    for b in range(0, len(items), args.batch_size):
        chunk = items[b : b + args.batch_size]
        insts = [c[1] for c in chunk]
        tokens, mask = p2.pad_batch(insts, tok.eos_token_id)
        tokens, mask = tokens.to(dev), mask.to(dev)
        n, seq = tokens.shape
        tpos = torch.tensor([c["target_pos"] for c in insts], device=dev)
        ar = torch.arange(n, device=dev)
        # u[j, k-1, :] = uniform over source k's tokens
        u = torch.zeros(n, 3, seq, device=dev)
        for j, c in enumerate(insts):
            for k in (1, 2, 3):
                s, e = c["spans"][k]
                u[j, k - 1, s:e] = 1.0 / (e - s)
        ridx = [(b + j) % len(rsets) for j in range(n)]

        def run(hooks):
            with torch.no_grad():
                lg = model.run_with_hooks(tokens, attention_mask=mask, fwd_hooks=hooks)
            p = torch.softmax(lg[ar, tpos][:, digit_ids].float(), -1).cpu().numpy()
            del lg
            return p

        base = run([])
        res = {}
        for hs, beta, k in conds:
            # per item: list of heads to steer
            heads = [TRACKING] * n if hs == "tracking" else [TRACKING6] * n if hs == "tracking6" else [TV_NONTRACK] * n if hs == "tv_nontrack" else [rsets[i] for i in ridx]
            by_layer = {}
            for j, hl in enumerate(heads):
                for l, h in hl:
                    by_layer.setdefault(l, []).append((j, h))

            def make_hook(pairs, beta=beta, k=k):
                js = torch.tensor([p[0] for p in pairs], device=dev)
                hh = torch.tensor([p[1] for p in pairs], device=dev)

                def hook(pattern, hook):
                    tp = tpos[js]
                    row = pattern[js, hh, tp, :]
                    pattern[js, hh, tp, :] = ((1 - beta) * row.float() + beta * u[js, k - 1]).to(pattern.dtype)
                    return pattern
                return hook

            hooks = [(f"blocks.{l}.attn.hook_pattern", make_hook(pairs)) for l, pairs in by_layer.items()]
            res[f"{hs}|{beta}|{k}"] = run(hooks)

        for j, (r, inst) in enumerate(chunk):
            f.write(json.dumps({
                "instance_key": r["instance_key"], "outcome": r["citation_outcome"],
                "cited": r["cited_position"], "evidence": r["evidence_position"],
                "difficulty": r["difficulty"], "random_set": rsets[ridx[j]],
                "base": base[j].round(5).tolist(),
                "steer": {c: v[j].round(5).tolist() for c, v in res.items()},
            }) + "\n")
        f.flush()
        if (b // args.batch_size) % 20 == 0:
            print(f"  {min(b + args.batch_size, len(items))}/{len(items)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

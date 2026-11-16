"""Head-output steering toward a target source: critical heads vs random heads.

For each instance, at the position right before the citation digit, every head (l, h)
in the steered set gets
    z_lh  <-  z_lh + alpha * (mu[target, l, h] - mu[cited, l, h])
where mu[k] is the mean z of that head over TRAIN CORRECT instances citing source k
(22_steer_prep.py). Only that one position is changed; the prefix is computed once
and reused through the KV cache, so all conditions share one prefix pass.

Conditions: head set x alpha in {1, 2, 4} x target in the two non-cited sources.
  crit10, crit20, tv10                  fixed sets
  rand10_any, rand20_any, rand10_mid, rand20_mid
                                        5 sets each; instance i uses set i % 5
Recorded: restricted 1/2/3 softmax for the baseline and every condition.

Instances: --which test (all test rows) or train_err (train MIS + FAB).
Output is one JSON line per instance, appended (resumable).

  venv/bin/python src/popqa_pilot/23_steer_heads.py --which test --device cuda:0
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np
import torch
from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache

ROOT = Path(__file__).resolve().parent.parent.parent
_s = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("07_phase2_decision_state.py"))
p2 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p2)
ALPHAS = (1.0, 2.0, 4.0)
FIXED = ("crit10", "crit20", "tv10")
RANDOM = ("rand10_any", "rand20_any", "rand10_mid", "rand20_mid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["test", "train_err"], default="test")
    ap.add_argument("--sets", default=str(ROOT / "results/full/steer_head_sets.json"))
    ap.add_argument("--mu", default=str(ROOT / "results/full/steer_mu.npz"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=-1, help="smoke test only")
    ap.add_argument("--fixed", nargs="+", default=list(FIXED), help="fixed head-set names in --sets")
    ap.add_argument("--random", nargs="+", default=list(RANDOM), help="random-set names (5 sets each, i %% 5)")
    ap.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    args = ap.parse_args()
    out = Path(args.out or ROOT / f"results/full/steer_heads_{args.which}.jsonl")

    sets = json.load(open(args.sets))
    mu = torch.as_tensor(np.load(args.mu)["mu"])  # [3, L, H, dh]
    split = "test" if args.which == "test" else "train"
    rows = [json.loads(l) for l in open(ROOT / f"data/popqa_full/llama_outcomes_v3_analysis_{split}.jsonl")]
    rows = [r for r in rows if r["citation_outcome"] in ("CORRECT", "MISATTRIBUTION", "FABRICATION")]
    if args.which == "train_err":
        rows = [r for r in rows if r["citation_outcome"] != "CORRECT"]
    rows.sort(key=lambda r: r["citation_outcome"] == "CORRECT")  # errors first
    done = set()
    if out.exists():
        for l in open(out):
            try:
                done.add(json.loads(l)["instance_key"])
            except json.JSONDecodeError:
                pass
    print(f"{len(rows)} rows, {len(done)} done", flush=True)

    model = p2.load_model(args.device)
    tok, dev = model.tokenizer, model.cfg.device
    mu = mu.to(dev, dtype=model.cfg.dtype)
    H, dh = model.cfg.n_heads, model.cfg.d_head
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in (1, 2, 3)]

    f = open(out, "a")
    n_run = 0
    for i, r in enumerate(rows):
        if r["instance_key"] in done:
            continue
        if 0 <= args.limit <= n_run:
            break
        inst = p2.build_instance(tok, r)
        if inst is None:
            continue
        c, tp = r["cited_position"], inst["target_pos"]
        targets = [k for k in (1, 2, 3) if k != c]
        conds = [("base", 0.0, c, [])]
        for name in args.fixed + args.random:
            hs = sets[name] if name in args.fixed else sets[name][i % 5]
            for a in args.alphas:
                for t in targets:
                    conds.append((name, a, t, hs))
        B = len(conds)
        # per-layer additive term on z at the target position: [B, H, dh]
        add = {}
        for b, (_, a, t, hs) in enumerate(conds):
            for l, h in hs:
                if l not in add:
                    add[l] = torch.zeros(B, H, dh, device=dev, dtype=model.cfg.dtype)
                add[l][b, h] += a * (mu[t - 1, l, h] - mu[c - 1, l, h])

        ids = torch.tensor([inst["ids"][: tp + 1]], device=dev)
        cache = TransformerLensKeyValueCache.init_cache(model.cfg, dev, 1)
        with torch.no_grad():
            model(ids[:, :tp], attention_mask=torch.ones_like(ids[:, :tp]), past_kv_cache=cache)
            for e in cache.entries:
                e.past_keys = e.past_keys.expand(B, -1, -1, -1)
                e.past_values = e.past_values.expand(B, -1, -1, -1)
            cache.previous_attention_mask = cache.previous_attention_mask.expand(B, -1)
            cache.freeze()

            def mk(l):
                def hook(z, hook):
                    z[:, -1] = z[:, -1] + add[l]
                    return z
                return hook
            last = ids[:, tp:].expand(B, 1)
            logits = model.run_with_hooks(last, attention_mask=torch.ones_like(last), past_kv_cache=cache,
                                          fwd_hooks=[(f"blocks.{l}.attn.hook_z", mk(l)) for l in add])
            p = torch.softmax(logits[:, -1, digit_ids].float(), -1).cpu().numpy()
        del cache, logits
        rec = {"instance_key": r["instance_key"], "outcome": r["citation_outcome"], "cited": c,
               "evidence": r["evidence_position"], "difficulty": r["difficulty"],
               "supported_by": (r.get("judge_v3") or {}).get("supported_by"),
               "base": p[0].round(5).tolist(),
               "steer": {f"{n}|{a}|{t}": p[b].round(5).tolist() for b, (n, a, t, _) in enumerate(conds) if b > 0}}
        f.write(json.dumps(rec) + "\n")
        f.flush()
        n_run += 1
        if n_run % 200 == 0:
            print(f"  {n_run} done (row {i + 1}/{len(rows)})", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

"""Prepare head-output steering: head sets (train only) and per-source mean head outputs.

1. Head sets (written to --sets):
     crit10, crit20  top heads by the recommended criterion (probe_combo: per-head probe,
                     rank sum of error-vs-CORRECT and FAB-vs-MIS CV AUC), TRAIN only
     tv10            Phase-1 ablation-TV top 10 (Phase 1 used train instances only)
     rand{10,20}_any 5 random sets from heads outside crit20 / tv top-30
     rand{10,20}_mid 5 random sets from layers 13-22, outside crit20 / tv top-30
                     (layer-matched control)
2. Directions (written to --mu): mean of every head's z (hook_z, before W_O) at the
   position right before the citation digit, over TRAIN CORRECT instances, separately
   for cited source k = 1,2,3. Shape [3, 32, 32, d_head]. Resumable: partial sums are
   checkpointed every --ckpt batches.

  venv/bin/python src/popqa_pilot/22_steer_prep.py --device cuda:0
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
HERE = Path(__file__).parent


def _imp(name, fn):
    s = importlib.util.spec_from_file_location(name, HERE / fn)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def make_sets(dev, path):
    p21 = _imp("p21", "21_head_selection.py")
    tr = p21.load("train")
    F = p21.head_features(tr)
    tv = np.array(json.load(open(ROOT / "results/full/phase1_critical_heads.json"))["tv_grid"]).ravel()
    orders, stats = p21.rank_heads(F, tr["outcome"], tr["cited"], tr["raw"], tr["H"], tr["qid"], tv, dev)
    crit = [int(h) for h in orders["probe_combo"][:20]]
    tv_order = [int(h) for h in np.argsort(-tv)]
    excl = set(crit) | set(tv_order[:30])
    rng = np.random.default_rng(0)
    any_pool = [h for h in range(1024) if h not in excl]
    mid_pool = [h for h in any_pool if 13 <= h // 32 <= 22]
    lh = lambda h: [h // 32, h % 32]
    sets = {"crit10": [lh(h) for h in crit[:10]], "crit20": [lh(h) for h in crit],
            "tv10": [lh(h) for h in tv_order[:10]]}
    for k in (10, 20):
        sets[f"rand{k}_any"] = [[lh(int(h)) for h in rng.choice(any_pool, k, replace=False)] for _ in range(5)]
        sets[f"rand{k}_mid"] = [[lh(int(h)) for h in rng.choice(mid_pool, k, replace=False)] for _ in range(5)]
    sets["_probe_auc_train"] = {f"L{h // 32}H{h % 32}": [float(stats["probe_err_auc"][h]), float(stats["probe_fm_auc"][h])]
                                for h in crit}
    json.dump(sets, open(path, "w"), indent=1)
    print("crit20:", [f"L{l}H{h}" for l, h in sets["crit20"]], flush=True)
    del F, tr
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sets", default=str(ROOT / "results/full/steer_head_sets.json"))
    ap.add_argument("--mu", default=str(ROOT / "results/full/steer_mu.npz"))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--ckpt", type=int, default=200)
    args = ap.parse_args()

    if not Path(args.sets).exists():
        make_sets(args.device, args.sets)
    if Path(args.mu).exists():
        print("directions already done")
        return

    p2 = _imp("p2", "07_phase2_decision_state.py")
    model = p2.load_model(args.device)
    tok, dev = model.tokenizer, model.cfg.device
    L, H, dh = model.cfg.n_layers, model.cfg.n_heads, model.cfg.d_head
    rows = [json.loads(l) for l in open(ROOT / "data/popqa_full/llama_outcomes_v3_analysis_train.jsonl")]
    rows = [r for r in rows if r["citation_outcome"] == "CORRECT"]
    insts = [x for x in ((r, p2.build_instance(tok, r)) for r in rows) if x[1] is not None]
    insts.sort(key=lambda x: len(x[1]["ids"]))
    print(f"{len(insts)} train CORRECT instances", flush=True)

    part = Path(args.mu + ".partial.npz")
    S = np.zeros((3, L, H, dh), np.float64)
    N = np.zeros(3, np.int64)
    start = 0
    if part.exists():
        z = np.load(part)
        S, N, start = z["S"], z["N"], int(z["next"])
        print(f"resuming at {start}", flush=True)

    for bi, b in enumerate(range(start, len(insts), args.batch_size)):
        chunk = insts[b : b + args.batch_size]
        tokens, mask = p2.pad_batch([c[1] for c in chunk], tok.eos_token_id)
        tokens, mask = tokens.to(dev), mask.to(dev)
        ar = torch.arange(len(chunk), device=dev)
        tp = torch.tensor([c[1]["target_pos"] for c in chunk], device=dev)
        cap = {}

        def grab(l):
            def hook(z, hook):
                cap[l] = z[ar, tp].float()  # [b, H, dh]
                return z
            return hook
        with torch.no_grad():
            logits = model.run_with_hooks(tokens, attention_mask=mask,
                                          fwd_hooks=[(f"blocks.{l}.attn.hook_z", grab(l)) for l in range(L)])
            agree = (logits[ar, tp][:, [16, 17, 18]].argmax(-1) + 1).cpu().numpy()
        Z = torch.stack([cap[l] for l in range(L)], 1).cpu().numpy()  # [b, L, H, dh]
        for j, (r, _) in enumerate(chunk):
            k = r["cited_position"]
            if agree[j] == k:  # only instances whose forward reproduces the citation
                S[k - 1] += Z[j]
                N[k - 1] += 1
        del logits, cap
        if (bi + 1) % args.ckpt == 0:
            np.savez(part, S=S, N=N, next=b + args.batch_size)
            print(f"  {b + len(chunk)}/{len(insts)}  counts={N.tolist()}", flush=True)

    np.savez(args.mu, mu=(S / N[:, None, None, None]).astype(np.float32), n=N)
    part.unlink(missing_ok=True)
    print(f"wrote {args.mu}  counts={N.tolist()}", flush=True)


if __name__ == "__main__":
    main()

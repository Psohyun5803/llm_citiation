"""Extract per-instance source-attention features for EVERY head (32x32), at the
position right before the answer-citation digit.

For each instance and head (l, h), with attention row a over keys at the target position:
  raw_k    = sum of attention on source k's token span (k = 1..3)
  A_source = raw_1 + raw_2 + raw_3
  H_source = entropy of raw / A_source  (ln 3 = uniform over the 3 sources)
  argmax   = argmax_k raw_k
Also stores the restricted softmax over the digit tokens 1/2/3 at that position and
whether its argmax equals the cited digit (sanity check that the TransformerLens
forward pass reproduces the generation's citation).

Saving every head lets head selection (on train) and evaluation (on test) be done
offline without rerunning the model.

Instance construction (prompt, truncation, source spans) reuses
07_phase2_decision_state.build_instance, so features match Phase 2.

Usage:
  venv/bin/python src/popqa_pilot/14_extract_source_attention.py \
      --generations data/popqa_full/llama_outcomes_v3_analysis_test.jsonl \
      --out results/full/attn_test.npz --n-correct -1 --device cuda:2
"""

import argparse
import importlib.util
import json
import os
import random
from collections import Counter
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
_spec = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("07_phase2_decision_state.py"))
p2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-correct", type=int, default=-1, help="-1 = all CORRECT rows")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.generations)]
    rows = [r for r in rows if r["citation_outcome"] in ("CORRECT", "MISATTRIBUTION", "FABRICATION")]
    rng = random.Random(args.seed)
    cor = [r for r in rows if r["citation_outcome"] == "CORRECT"]
    err = [r for r in rows if r["citation_outcome"] != "CORRECT"]
    rng.shuffle(cor)
    if args.n_correct >= 0:
        cor = cor[: args.n_correct]
    rows = err + cor
    print(f"rows: {Counter(r['citation_outcome'] for r in rows)}", flush=True)

    model = p2.load_model(args.device)
    tok = model.tokenizer
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in (1, 2, 3)]
    L, H = model.cfg.n_layers, model.cfg.n_heads

    insts, kept = [], []
    for r in rows:
        inst = p2.build_instance(tok, r)
        if inst is not None:
            insts.append(inst)
            kept.append(r)
    print(f"{len(insts)} instances built ({len(rows) - len(insts)} dropped)", flush=True)

    # sort by length to cut padding; results are re-ordered back via `order`
    order = sorted(range(len(insts)), key=lambda i: len(insts[i]["ids"]))
    N = len(insts)
    RAW = np.zeros((N, L, H, 3), dtype=np.float32)
    PD = np.zeros((N, 3), dtype=np.float32)

    for b in range(0, N, args.batch_size):
        idx = order[b : b + args.batch_size]
        chunk = [insts[i] for i in idx]
        tokens, mask = p2.pad_batch(chunk, tok.eos_token_id)
        tokens, mask = tokens.to(model.cfg.device), mask.to(model.cfg.device)
        tpos = torch.tensor([c["target_pos"] for c in chunk], device=model.cfg.device)
        ar = torch.arange(len(chunk), device=model.cfg.device)
        # span indicator [b, 3, seq]
        seq = tokens.shape[1]
        ind = torch.zeros(len(chunk), 3, seq, device=model.cfg.device)
        for j, c in enumerate(chunk):
            for k in (1, 2, 3):
                s, e = c["spans"][k]
                ind[j, k - 1, s:e] = 1
        cap = {}

        def make_hook(l):
            def hook(pattern, hook):
                rows_ = pattern[ar, :, tpos, :].float()  # [b, H, seq]
                cap[l] = torch.einsum("bhs,bks->bhk", rows_, ind).cpu().numpy()
                return pattern
            return hook

        hooks = [(f"blocks.{l}.attn.hook_pattern", make_hook(l)) for l in range(L)]
        with torch.no_grad():
            logits = model.run_with_hooks(tokens, attention_mask=mask, fwd_hooks=hooks)
        pd = torch.softmax(logits[ar, tpos][:, digit_ids].float(), -1).cpu().numpy()
        del logits
        for j, i in enumerate(idx):
            for l in range(L):
                RAW[i, l] = cap[l][j]
            PD[i] = pd[j]
        if (b // args.batch_size) % 50 == 0:
            print(f"  {min(b + args.batch_size, N)}/{N}", flush=True)

    A = RAW.sum(-1)
    P = RAW / np.maximum(A[..., None], 1e-8)
    Hs = -(P * np.log(P + 1e-12)).sum(-1)
    cited = np.array([r["cited_position"] for r in kept])
    np.savez_compressed(
        args.out,
        raw=RAW, A=A, H=Hs, p_digits=PD,
        model_agrees=(PD.argmax(1) + 1 == cited),
        outcome=np.array([r["citation_outcome"] for r in kept]),
        cited=cited,
        evidence=np.array([r["evidence_position"] for r in kept]),
        difficulty=np.array([r["difficulty"] for r in kept]),
        distractor_source=np.array([r.get("distractor_source", "") for r in kept]),
        instance_key=np.array([r["instance_key"] for r in kept]),
        qid=np.array([r["id"] for r in kept]),
    )
    agree = (PD.argmax(1) + 1 == cited)
    print(f"model argmax == cited digit: {agree.mean():.3f}")
    for o in ("CORRECT", "MISATTRIBUTION", "FABRICATION"):
        m = np.array([r["citation_outcome"] == o for r in kept])
        if m.any():
            print(f"  {o}: n={m.sum()} agree={agree[m].mean():.3f}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

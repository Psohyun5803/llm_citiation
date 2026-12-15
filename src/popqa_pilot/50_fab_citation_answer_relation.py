"""Relation between the citation-selection state and the answer-generation state, per
instance (FAB cases that cite the gold evidence vs CORRECT / MIS), Llama-3.1-8B.

One teacher-forced pass over prompt + the model's own response (batch 1, so it also runs
on CPU). Positions:
  t   = citation position (token before the cited digit, = where dominance D is read)
  Q   = novel answer tokens (42_answer_features.build): before the citation for answer-first
        responses, first sentence after the citation for citation-first responses
        (cite_first=True -> answer NOT yet generated at t)
Pre-registered features (no fitting):
  D                 critical-head dominance at t (recomputed; sanity check vs stored)
  cit_share[k]      critical-head mean share on source k at t
  ans_share[k]      retrieval-head (TRAIN CORRECT copy heads) mean share on source k over Q
  ans_copy_cited    retrieval-head attention on cited-source tokens equal to the produced token
  ans_copy_any      same, on all source tokens
  per layer L in LAYERS, centred cosine (x - c, S_k - c), S_k = mean resid over source k span,
  c = mean of the three S_k:
     cit_sim[L,k]  x = resid_post at t
     ans_sim[L,k]  x = mean resid_post over Q-1 (positions producing the answer tokens)
     cit_ans_cos[L] cosine(resid at t - c, mean answer resid - c)

  venv/bin/python src/popqa_pilot/50_fab_citation_answer_relation.py --device cpu --n-correct 250 \
      --out results/llama31_8b_fixed/fab_relation/feat_test.npz
"""

import argparse
import importlib.util
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
_s = importlib.util.spec_from_file_location("af", HERE / "42_answer_features.py")
af = importlib.util.module_from_spec(_s)
_s.loader.exec_module(af)
p2 = af.p2

CRIT = [(13, 18), (17, 24), (13, 1)]
RETR = [(15, 30), (20, 14), (16, 20), (24, 27), (27, 5), (26, 15), (27, 7), (16, 1), (27, 6), (2, 22)]   # answer_features/summary.log
LAYERS = [8, 13, 17, 24, 31]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcomes", default=str(ROOT / "data/llama_reference/llama_outcomes_v3_analysis_test.jsonl"))
    ap.add_argument("--n-correct", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.device == "cpu":
        os.environ.setdefault("CITE_DTYPE", "float32")

    rows = [json.loads(l) for l in open(a.outcomes)]
    err = [r for r in rows if r["citation_outcome"] in ("FABRICATION", "MISATTRIBUTION")]
    cor = [r for r in rows if r["citation_outcome"] == "CORRECT"]
    random.Random(a.seed).shuffle(cor)
    rows = sorted(err, key=lambda r: r["citation_outcome"] != "FABRICATION") + cor[: a.n_correct]
    if a.limit:
        rows = rows[: a.limit]

    model = p2.load_model(a.device)
    tok = model.tokenizer
    print(f"model loaded ({p2.model_dtype()}) on {a.device}; {len(rows)} rows", flush=True)

    hook_layers_attn = sorted({l for l, _ in CRIT + RETR})
    out = {k: [] for k in ("key", "outcome", "cite_first", "cited", "evidence", "n_q", "D", "cit_share", "ans_share",
                           "ans_copy_cited", "ans_copy_any", "cit_sim", "ans_sim", "cit_ans_cos")}
    t0 = time.time()
    for n, r in enumerate(rows):
        inst = p2.build_instance(tok, r)
        if inst is None:
            continue
        b = af.build(tok, r, after=False)
        cite_first = b is not None and not b["Q"]
        if cite_first or b is None:
            b2 = af.build(tok, r, after=True)
            if b2 is not None and b2["Q"]:
                b, cite_first = b2, True
        if b is None:
            continue
        ids = b["ids"]
        t = inst["target_pos"]
        assert ids[: len(inst["ids"])] == inst["ids"]
        Q = b["Q"]
        spans = inst["spans"]
        tokens = torch.tensor([ids])
        cited = int(r["cited_position"])
        src_mask = torch.zeros(3, len(ids))
        for k in (1, 2, 3):
            src_mask[k - 1, spans[k][0]: spans[k][1]] = 1
        cap = {}

        def pat(l):
            def f(p, hook):
                cap[("pat", l)] = p[0].float()                           # [H, S, S]
            return f

        def res(l):
            def f(x, hook):
                cap[("res", l)] = x[0].float()                           # [S, d]
            return f

        hooks = [(f"blocks.{l}.attn.hook_pattern", pat(l)) for l in hook_layers_attn]
        hooks += [(f"blocks.{l}.hook_resid_post", res(l)) for l in LAYERS]
        with torch.no_grad():
            model.run_with_hooks(tokens.to(model.cfg.device), fwd_hooks=hooks, return_type=None)

        def share(l, h, pos):
            m = cap[("pat", l)][h, pos].cpu() @ src_mask.T                # [3]
            return m / m.sum().clamp_min(1e-8)

        cs = torch.stack([share(l, h, t) for l, h in CRIT])              # [3 heads, 3]
        c = cited - 1
        o = cs.clone()
        o[:, c] = -1
        D = float((cs[:, c] - o.max(1).values).mean())
        qp = torch.tensor(Q) - 1                                          # positions producing answer tokens
        if len(Q):
            ans = torch.stack([torch.stack([share(l, h, p) for p in qp.tolist()]).mean(0) for l, h in RETR]).mean(0)
            tgt = tokens[0, torch.tensor(Q)]
            same = (tokens[0][None, :] == tgt[:, None]).float()           # [q, S]
            cp_c, cp_a = [], []
            for l, h in RETR:
                pr = cap[("pat", l)][h, qp].cpu()                         # [q, S]
                cp_c.append(float((pr * same * src_mask[c]).sum(1).mean()))
                cp_a.append(float((pr * same * src_mask.sum(0).clamp_max(1)).sum(1).mean()))
            cc, ca = float(np.mean(cp_c)), float(np.mean(cp_a))
        else:
            ans, cc, ca = torch.full((3,), float("nan")), np.nan, np.nan
        cit_sim, ans_sim, cac = [], [], []
        for l in LAYERS:
            R = cap[("res", l)].cpu()
            S = torch.stack([R[spans[k][0]: spans[k][1]].mean(0) for k in (1, 2, 3)])
            cen = S.mean(0)
            Sc = torch.nn.functional.normalize(S - cen, dim=-1)
            xc = torch.nn.functional.normalize(R[t] - cen, dim=-1)
            cit_sim.append((Sc @ xc).numpy())
            if len(Q):
                xa = torch.nn.functional.normalize(R[qp].mean(0) - cen, dim=-1)
                ans_sim.append((Sc @ xa).numpy())
                cac.append(float(xc @ xa))
            else:
                ans_sim.append(np.full(3, np.nan, np.float32))
                cac.append(np.nan)
        for k, v in (("key", r["instance_key"]), ("outcome", r["citation_outcome"]), ("cite_first", cite_first), ("cited", cited),
                     ("evidence", int(r["evidence_position"])), ("n_q", len(Q)), ("D", D), ("cit_share", cs.mean(0).numpy()),
                     ("ans_share", ans.numpy()), ("ans_copy_cited", cc), ("ans_copy_any", ca), ("cit_sim", np.array(cit_sim)),
                     ("ans_sim", np.array(ans_sim)), ("cit_ans_cos", np.array(cac))):
            out[k].append(v)
        cap.clear()
        if n % 10 == 0:
            print(f"  {n + 1}/{len(rows)}  {time.time() - t0:.0f}s  ({r['citation_outcome']}, D {D:+.3f})", flush=True)
            if n % 50 == 0:
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(a.out, **{k: np.array(v) for k, v in out.items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **{k: np.array(v) for k, v in out.items()})
    print(f"wrote {a.out} ({len(out['key'])} rows) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

"""All-head source attention at the first citation bracket, for NQ with 9 and 20 documents.

Question: is the reader a fixed head set, or does the head that tracks the cited source change with context length
(Gemma's CITE3, chosen at 9 documents, points at documents 13-15 whatever the gold position at 20 documents)?
The responses already generated are fed back (teacher forcing: prompt + response up to and including the first
' ['), and at that last position every head's attention summed over each source span is stored (raw sums, not
normalized). No generation, one forward pass per row.

Inputs:  9 docs  results/litm9/<tag>/nq9g{0,4,8}.0.jsonl
         20 docs results/longctx/<tag>/nq20g{0,9,19}.jsonl  (Llama: results/litm_steer/nq20g*.0.jsonl)
Output:  results/allhead/<tag>/<setting>.part<NNN>.npz, each with keys (instance keys), att [n, L, H, K] float16,
         meta (json: cited, gold_at, answer_correct, tok_match). Resumable: rows already in a part are skipped.

  CUDA_VISIBLE_DEVICES=0 CITE_MODEL_ID=google/gemma-2-9b-it CITE_DTYPE=bfloat16 V4_RES=results/v4_gemma \
      venv/bin/python src/alce/59_allhead.py --tag gemma
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src/popqa_v4"))
import common as cm  # noqa: E402


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def rows_path(tag, ndoc, gold):
    if ndoc == 9:
        return ROOT / f"results/litm9/{tag}/nq9g{gold}.0.jsonl"
    if tag == "llama":
        return ROOT / f"results/litm_steer/nq20g{gold}.0.jsonl"
    return ROOT / f"results/longctx/{tag}/nq20g{gold}.jsonl"


def base_label(r):
    lab = r["label"]
    return lab["base"] if "base" in lab else lab


def run(a):
    import torch
    torch.set_grad_enabled(False)
    from transformer_lens import HookedTransformer
    import transformer_lens.loading_from_pretrained as _lp
    lt = mod("lt", "src/alce/44_litm_steer.py")
    p2 = mod("p2", "src/popqa_pilot/07_phase2_decision_state.py")
    if p2.MODEL_ID not in _lp.OFFICIAL_MODEL_NAMES:
        _lp.OFFICIAL_MODEL_NAMES.append(p2.MODEL_ID)
        _lp.MODEL_ALIASES[p2.MODEL_ID] = []
    model = HookedTransformer.from_pretrained_no_processing(p2.MODEL_ID, dtype=p2.model_dtype(),
                                                            device=os.environ.get("AH_DEVICE", "cuda"), n_ctx=8192)
    model.eval()
    tok = model.tokenizer
    L, H = model.cfg.n_layers, model.cfg.n_heads
    bracket = {i for i in range(len(tok)) if tok.decode([i]).strip() == "["}
    out_dir = ROOT / "results/allhead" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    for fs in a.files.split(","):
        ndoc, gold = (int(x) for x in fs.split(":"))
        setting = f"nq{ndoc}g{gold}"
        parts = sorted(glob.glob(str(out_dir / f"{setting}.part*.npz")))
        done = set()
        for p in parts:
            done |= set(np.load(p, allow_pickle=False)["keys"].tolist())
        rows = [json.loads(l) for l in open(rows_path(a.tag, ndoc, gold))][: a.limit]
        insts = {i["instance_key"]: i for i in lt.load_instances(ndoc, gold)[: a.limit]}
        todo = [r for r in rows if r["instance_key"] not in done and r["events"]]
        print(f"{setting}: {len(rows)} rows, {len(done)} done, {len(todo)} to do", flush=True)
        buf_k, buf_a, buf_m = [], [], []
        pi, t0 = len(parts), time.time()

        def flush():
            nonlocal pi, buf_k, buf_a, buf_m
            if not buf_k:
                return
            np.savez(out_dir / f"{setting}.part{pi:03d}.npz", keys=np.array(buf_k), att=np.stack(buf_a),
                     meta=np.array([json.dumps(m) for m in buf_m]))
            pi += 1
            buf_k, buf_a, buf_m = [], [], []

        for n, r in enumerate(todo, 1):
            inst = insts[r["instance_key"]]
            ids, spans = cm.build_prompt(tok, inst, "chat")
            K = len(inst["sources"])
            gen = tok(r["text"], add_special_tokens=False).input_ids
            b = next((i for i, t in enumerate(gen) if t in bracket), None)
            if b is None:
                continue
            cap = {}

            def mk(l):
                def fn(pat, hook):
                    p = pat[0, :, -1].float()
                    cap[l] = torch.stack([p[:, spans[k][0]:spans[k][1]].sum(-1) for k in range(1, K + 1)], -1)
                return fn
            model.run_with_hooks(torch.tensor([ids + gen[: b + 1]], device=model.cfg.device),
                                 fwd_hooks=[(f"blocks.{l}.attn.hook_pattern", mk(l)) for l in range(L)])
            att = torch.stack([cap[l] for l in range(L)]).cpu().numpy().astype(np.float16)  # [L, H, K]
            lab = base_label(r)
            buf_k.append(r["instance_key"])
            buf_a.append(att)
            buf_m.append({"cited": lab.get("cited"), "gold_at": r["gold_at"], "answer_correct": lab.get("answer_correct"),
                          "tok_match": r["events"][0]["tok_idx"] == b + 1})
            if len(buf_k) >= 200:
                flush()
                print(f"  {setting}: {n}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)
        flush()
        print(f"finished {setting}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--files", default="9:0,9:4,9:8,20:0,20:9,20:19")
    ap.add_argument("--limit", type=int, default=1000)
    run(ap.parse_args())

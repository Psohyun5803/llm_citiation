"""Source attention of EVERY head (L x H) at the position that predicts the citation digit,
for v4 generations (judged files). Teacher-forced forward over prompt + response up to that
position, TransformerLens fp16, batch 1 (same engine as 02_generate, so it reproduces the run).

Per row:
  raw[l, h, k]  attention mass of head (l, h) on source span k (k = 1..K, '[k] <passage>')
  p_out[k]      softmax of the logits restricted to the digit tokens '1'..'K' (model's citation choice)
  p_digit_mass  full-vocab probability on those K digit tokens
Rows: citation in range, digit is its own token. Labels from label_final (04_judge_nongold).
--pos cite (default): attention at the token before the digit (' [', after the answer is written).
--pos pre: attention at the last prompt token (predicts the first response token, before any answer
  is written); p_out is still the citation distribution at the digit position (same forward).

  CUDA_VISIBLE_DEVICES=GPU-... venv/bin/python src/popqa_v4/05_extract_attention.py \
      --gen data/popqa_v4/full_gen_chat.judged.jsonl data/popqa_v4/full_unans_gen_chat.judged.jsonl \
      --out results/v4/attn_chat.npz
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import K, Checkpoint, save_npz_atomic  # noqa: E402

ROOT = HERE.parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--pos", choices=["cite", "pre"], default="cite")
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    s = importlib.util.spec_from_file_location("p2", ROOT / "src/popqa_pilot/07_phase2_decision_state.py")
    p2 = importlib.util.module_from_spec(s)
    s.loader.exec_module(p2)
    model = p2.load_model(a.device)
    tok = model.tokenizer
    L, H = model.cfg.n_layers, model.cfg.n_heads
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[-1] for k in range(1, K + 1)]
    dev = model.cfg.device

    rows = []
    for p in a.gen:
        for l in open(p):
            r = json.loads(l)
            if r.get("cit_tok") is None or r.get("cited") is None or not 1 <= r["cited"] <= K:
                continue
            if r["gen_ids"][r["cit_tok"]] != digit_ids[r["cited"] - 1]:
                continue
            r["src_file"] = Path(p).name
            rows.append(r)
    N = len(rows)
    print(f"{N} rows", flush=True)

    # resumable: rows land in memmaps under <out>.ckpt/ and progress is marked every 200 rows
    ck = Checkpoint(a.out, {"raw": ((N, L, H, K), "float32"), "po": ((N, K), "float32"), "dm": ((N,), "float32")},
                    meta={"N": N, "pos": a.pos, "model": p2.MODEL_ID, "first": rows[0]["instance_key"] if rows else None,
                          "last": rows[-1]["instance_key"] if rows else None})
    RAW, PO, DM = ck["raw"], ck["po"], ck["dm"]
    t0 = time.time()
    for i, r in enumerate(rows):
        if i < ck.start:
            continue
        tpos = len(r["prompt_ids"]) + r["cit_tok"] - 1          # position whose next token is the digit
        ids = (r["prompt_ids"] + r["gen_ids"])[: tpos + 1]
        x = torch.tensor([ids], device=dev)
        ind = torch.zeros(K, len(ids), device=dev)
        for k in range(1, K + 1):
            s0, s1 = r["spans"][str(k)] if str(k) in r["spans"] else r["spans"][k]
            ind[k - 1, s0:s1] = 1
        apos = len(r["prompt_ids"]) - 1 if a.pos == "pre" else tpos
        cap = {}

        def hook(pattern, hook):
            cap[hook.layer()] = (pattern[0, :, apos, :].float() @ ind.T).cpu().numpy()   # [H, K]

        logits = model.run_with_hooks(x, fwd_hooks=[(lambda n: n.endswith("hook_pattern"), hook)])
        lg = logits[0, -1].float()
        PO[i] = torch.softmax(lg[digit_ids], -1).cpu().numpy()
        DM[i] = torch.softmax(lg, -1)[digit_ids].sum().item()
        for l in range(L):
            RAW[i, l] = cap[l]
        if (i + 1) % 200 == 0:
            ck.mark(i + 1)
        if i % 500 == 0:
            print(f"  {i + 1}/{N}  {(time.time() - t0) / 60:.1f} min", flush=True)
    ck.mark(N)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    g = lambda k, d=None: np.array([r.get(k, d) for r in rows])
    RAW, PO, DM = np.asarray(RAW), np.asarray(PO), np.asarray(DM)
    save_npz_atomic(a.out, pos=a.pos, raw=RAW, p_out=PO, p_digit_mass=DM,
                        label=g("label_final"), cited=g("cited"), evidence=g("evidence_position"),
                        split=g("split"), relation=g("relation"), qid=g("id"), instance_key=g("instance_key"),
                        tf_ok=g("tf_ok", False).astype(bool), src_file=g("src_file"))
    agree = (PO.argmax(1) + 1 == g("cited"))
    print(f"restricted argmax == cited: {agree.mean():.4f}")
    ck.cleanup()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

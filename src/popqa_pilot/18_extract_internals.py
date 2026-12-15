"""Extract every internal signal we can read off the model for each analysis instance.

Two positions per instance:
  tgt  position right before the answer-citation digit (same as 14 / Phase 2)
  pend last prompt token ("Answer:") -- before any answer token is generated

Saved per instance:
  resid_tgt   [33, 4096] fp16  residual stream at tgt (resid_pre of layer 0, then resid_post of every layer)
  resid_pend  [33, 4096] fp16  same at pend
  head_dla    [32, 32, 3]      direct logit attribution of every head's output at tgt to digit tokens 1/2/3
                               (through the final RMSNorm scale of the actual forward pass)
  head_norm   [32, 32]         L2 norm of every head's output (z @ W_O) at tgt
  attn_dla, mlp_dla [32, 3]    same DLA for each layer's attention block / MLP output
  attn_norm, mlp_norm [32]
  lens_digits [33, 3]          logit lens: each residual layer -> final norm -> unembed, digit logits
  final       full-vocab stats at tgt: entropy, top1 prob, prob mass on digits 1-3,
              digit logits/probs (full softmax), and the restricted 1/2/3 softmax
Source-attention features (raw/A/H for all heads) are already in 14's attn_*.npz and
can be joined on instance_key.

Saved in chunks of --chunk instances (resumable: existing chunk files are skipped).

  venv/bin/python src/popqa_pilot/18_extract_internals.py \
      --generations data/popqa_full/llama_outcomes_v3_analysis_test.jsonl \
      --out-dir results/full/internals_test --device cuda:2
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--device", default="cuda:2")
    args = ap.parse_args()
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in open(args.generations)]
    rows = [r for r in rows if r["citation_outcome"] in ("CORRECT", "MISATTRIBUTION", "FABRICATION")]

    model = p2.load_model(args.device)
    tok = model.tokenizer
    dev = model.cfg.device
    L, H = model.cfg.n_layers, model.cfg.n_heads
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in (1, 2, 3)]
    WUd = model.W_U[:, digit_ids].float()                 # [d_model, 3]
    w_ln = model.ln_final.w.float()                       # [d_model]
    eps = model.cfg.eps
    WO = model.W_O.float()                                # [L, H, d_head, d_model]

    items = []
    n_pend_mismatch = 0
    for r in rows:
        inst = p2.build_instance(tok, r)
        if inst is None:
            continue
        prompt = p2.PROMPT_TEMPLATE.format(question=r["question"], doc1=r["sources"][0],
                                           doc2=r["sources"][1], doc3=r["sources"][2])
        pids = tok(prompt, add_special_tokens=True)["input_ids"]
        if inst["ids"][: len(pids)] != pids:
            n_pend_mismatch += 1
        inst["pend"] = len(pids) - 1
        items.append((r, inst))
    items.sort(key=lambda x: len(x[1]["ids"]))  # deterministic order -> stable chunks
    print(f"{len(items)} instances, prompt-prefix tokenization mismatches: {n_pend_mismatch}", flush=True)
    meta = {"n": len(items), "chunk": args.chunk, "digit_ids": digit_ids,
            "keys": [r["instance_key"] for r, _ in items]}
    json.dump(meta, open(od / "meta.json", "w"))

    for c0 in range(0, len(items), args.chunk):
        fn = od / f"chunk_{c0 // args.chunk:04d}.npz"
        if fn.exists():
            continue
        part = items[c0 : c0 + args.chunk]
        n = len(part)
        R_t = np.zeros((n, L + 1, model.cfg.d_model), np.float16)
        R_p = np.zeros_like(R_t)
        HD = np.zeros((n, L, H, 3), np.float32)
        HN = np.zeros((n, L, H), np.float32)
        AD = np.zeros((n, L, 3), np.float32); MD = np.zeros_like(AD)
        AN = np.zeros((n, L), np.float32); MN = np.zeros_like(AN)
        LENS = np.zeros((n, L + 1, 3), np.float32)
        FIN = np.zeros((n, 12), np.float32)  # entropy, top1, digit_mass, logit1-3, prob1-3, restricted1-3

        for b in range(0, n, args.batch_size):
            chunk = [x[1] for x in part[b : b + args.batch_size]]
            tokens, mask = p2.pad_batch(chunk, tok.eos_token_id)
            tokens, mask = tokens.to(dev), mask.to(dev)
            bs = len(chunk)
            ar = torch.arange(bs, device=dev)
            tp = torch.tensor([c["target_pos"] for c in chunk], device=dev)
            pp = torch.tensor([c["pend"] for c in chunk], device=dev)
            cap = {}

            def grab(name):
                def hook(x, hook):
                    # keep only the two positions we need (full tensors would not fit)
                    cap[name] = x[ar, tp].clone()
                    if "resid" in name:
                        cap[name + "@pend"] = x[ar, pp].clone()
                    return x
                return hook

            names = ["blocks.0.hook_resid_pre", "ln_final.hook_scale"]
            for l in range(L):
                names += [f"blocks.{l}.hook_resid_post", f"blocks.{l}.attn.hook_z",
                          f"blocks.{l}.hook_attn_out", f"blocks.{l}.hook_mlp_out"]
            with torch.no_grad():
                logits = model.run_with_hooks(tokens, attention_mask=mask,
                                              fwd_hooks=[(nm, grab(nm)) for nm in names])
                logits = logits[ar, tp]
                scale = cap["ln_final.hook_scale"].float()            # [b, 1]
                proj = (w_ln[:, None] * WUd) / 1.0                             # [d_model, 3]
                res_names = ["blocks.0.hook_resid_pre"] + [f"blocks.{l}.hook_resid_post" for l in range(L)]
                rt = torch.stack([cap[nm] for nm in res_names], 1).float()   # [b, 33, d]
                rp = torch.stack([cap[nm + "@pend"] for nm in res_names], 1)
                # logit lens with each layer's own RMSNorm
                rms = torch.sqrt((rt ** 2).mean(-1, keepdim=True) + eps)
                lens = (rt / rms) @ proj                                         # [b, 33, 3]
                hd, hn, ad, md, an, mn = [], [], [], [], [], []
                for l in range(L):
                    z = cap[f"blocks.{l}.attn.hook_z"].float()          # [b, H, d_head]
                    ho = torch.einsum("bhe,hed->bhd", z, WO[l])                # [b, H, d_model]
                    hd.append((ho / scale[:, :, None]) @ proj)
                    hn.append(ho.norm(dim=-1))
                    ao = cap[f"blocks.{l}.hook_attn_out"].float()
                    mo = cap[f"blocks.{l}.hook_mlp_out"].float()
                    ad.append((ao / scale) @ proj); md.append((mo / scale) @ proj)
                    an.append(ao.norm(dim=-1)); mn.append(mo.norm(dim=-1))
                lg = logits.float()
                lp = torch.log_softmax(lg, -1)
                pr = lp.exp()
                fin = torch.cat([
                    -(pr * lp).sum(-1, keepdim=True), pr.max(-1, keepdim=True).values,
                    pr[:, digit_ids].sum(-1, keepdim=True), lg[:, digit_ids], pr[:, digit_ids],
                    torch.softmax(lg[:, digit_ids], -1)], -1)
            s = slice(b, b + bs)
            R_t[s] = rt.half().cpu().numpy(); R_p[s] = rp.half().cpu().numpy()
            HD[s] = torch.stack(hd, 1).cpu().numpy(); HN[s] = torch.stack(hn, 1).cpu().numpy()
            AD[s] = torch.stack(ad, 1).cpu().numpy(); MD[s] = torch.stack(md, 1).cpu().numpy()
            AN[s] = torch.stack(an, 1).cpu().numpy(); MN[s] = torch.stack(mn, 1).cpu().numpy()
            LENS[s] = lens.cpu().numpy(); FIN[s] = fin.cpu().numpy()
            del logits, cap

        rs = [x[0] for x in part]
        tmp = fn.with_suffix(".tmp.npz")
        np.savez(tmp, resid_tgt=R_t, resid_pend=R_p, head_dla=HD, head_norm=HN,
                 attn_dla=AD, mlp_dla=MD, attn_norm=AN, mlp_norm=MN, lens_digits=LENS, final=FIN,
                 instance_key=np.array([r["instance_key"] for r in rs]),
                 qid=np.array([r["id"] for r in rs]),
                 outcome=np.array([r["citation_outcome"] for r in rs]),
                 cited=np.array([r["cited_position"] for r in rs]),
                 evidence=np.array([r["evidence_position"] for r in rs]),
                 difficulty=np.array([r["difficulty"] for r in rs]),
                 distractor_source=np.array([r.get("distractor_source", "") for r in rs]))
        tmp.rename(fn)
        print(f"  wrote {fn.name} ({c0 + n}/{len(items)})", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

"""Find the components that WRITE the citation digit, and the heads whose attention steers it.
v4 chat, teacher-forced up to the token before the citation digit (' ['). The prefix runs once into
a frozen KV cache; every condition re-runs only that last token. Discovery on TRAIN rows only.

--mode dla        TRAIN C + MIS rows: direct logit attribution of every head (z @ W_O) and every MLP
                  output at ' [' to the 5 digit logits, through the final RMSNorm (scale from the
                  clean run, ln_final.w), centred over the 5 digits.
                  -> results/v4/writer_dla.npz  head [N,L,H,K], mlp [N,L,K], label, cited, evidence
--mode patch      activation patching between two CORRECT runs of the SAME question with different
                  evidence positions (A cites a, B cites b). At B's ' [' replace one component's
                  output (head z / MLP out) or the residual stream (resid_pre of layer l) by A's.
                  effect = (LD_patched - LD_B) / (LD_A - LD_B),  LD = logit[a] - logit[b]
                  -> results/v4/writer_patch.npz  head [P,L,H], mlp [P,L], resid [P,L]
--mode steermap   each head ALONE, +5 on its attention logits over a target source's span at ' [':
                  C rows: target = a random non-cited source; MIS rows: target = the source the PRE3
                  heads attend to most before the answer (no gold), rows where it equals the cited one skipped.
                  -> results/v4/steermap.npz  dp [N,L,H] (change of p(target)), flip [N,L,H] (argmax == target)

  CUDA_VISIBLE_DEVICES=GPU-... venv/bin/python src/popqa_v4/11_writer_search.py --mode dla
"""

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import K, Checkpoint, save_npz_atomic  # noqa: E402

ROOT = HERE.parent.parent
R = ROOT / os.environ.get("V4_RES", "results/v4")
D = ROOT / os.environ.get("V4_GEN", "data/popqa_v4")
from common import reader_heads  # noqa: E402
PRE3 = reader_heads()[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dla", "patch", "steermap"], required=True)
    ap.add_argument("--n", type=int, default=300, help="rows per class (dla, steermap) / pairs (patch)")
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    import torch
    from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache as KVC
    torch.set_grad_enabled(False)
    s = importlib.util.spec_from_file_location("p2", ROOT / "src/popqa_pilot/07_phase2_decision_state.py")
    p2 = importlib.util.module_from_spec(s)
    s.loader.exec_module(p2)
    model = p2.load_model(a.device)
    tok = model.tokenizer
    L, H = model.cfg.n_layers, model.cfg.n_heads
    dev = model.cfg.device
    dig = [tok.encode(str(k), add_special_tokens=False)[-1] for k in range(1, K + 1)]
    WU = model.W_U[:, dig].float()                                         # [d, K]
    lnw = model.ln_final.w.float()

    rows = []
    for l in open(D / "full_gen_chat.judged.jsonl"):
        r = json.loads(l)
        if r["split"] == "train" and r.get("tf_ok") and r["label_final"] in ("CORRECT", "MISATTRIBUTION") \
                and r.get("cit_tok") is not None and r["gen_ids"][r["cit_tok"]] == dig[r["cited"] - 1]:
            rows.append(r)
    rng = random.Random(0)
    rng.shuffle(rows)

    def prefix(r):
        tpos = len(r["prompt_ids"]) + r["cit_tok"] - 1
        ids = (r["prompt_ids"] + r["gen_ids"])[: tpos + 1]
        cache = KVC.init_cache(model.cfg, dev, 1)
        model(torch.tensor([ids[:-1]], device=dev), past_kv_cache=cache)
        cache.freeze()
        return cache, torch.tensor([[ids[-1]]], device=dev)

    def last_logits(last, cache, hooks=()):
        return model.run_with_hooks(last, past_kv_cache=cache, fwd_hooks=list(hooks))[0, -1].float()

    from transformer_lens.cache.key_value_cache_entry import TransformerLensKeyValueCacheEntry as KVE

    def expand(cache, B):
        """batch-B view of a frozen batch-1 cache (no copy): run B conditions in one forward."""
        return KVC(entries=[KVE(past_keys=e.past_keys.expand(B, -1, -1, -1), past_values=e.past_values.expand(B, -1, -1, -1), frozen=True)
                            for e in cache.entries],
                   previous_attention_mask=cache.previous_attention_mask.expand(B, -1), frozen=True)

    def batch_logits(last, cacheB, B, hooks):
        return model.run_with_hooks(last.expand(B, -1), past_kv_cache=cacheB, fwd_hooks=hooks)[:, -1].float()   # [B, vocab]

    t0 = time.time()
    if a.mode == "dla":
        pick = [r for r in rows if r["label_final"] == "CORRECT"][: a.n] + [r for r in rows if r["label_final"] == "MISATTRIBUTION"][: a.n]
        N = len(pick)
        out_p = R / "writer_dla.npz"
        ck = Checkpoint(out_p, {"hd": ((N, L, H, K), "float32"), "md": ((N, L, K), "float32")},
                        meta={"mode": "dla", "model": p2.MODEL_ID, "keys": [r["instance_key"] for r in pick]})
        HD, MD = ck["hd"], ck["md"]
        for i, r in enumerate(pick):
            if i < ck.start:
                continue
            cache, last = prefix(r)
            cap = {}
            hooks = [(f"blocks.{l}.attn.hook_z", (lambda l: lambda z, hook: cap.__setitem__(("z", l), z[0, -1].float()))(l)) for l in range(L)]
            hooks += [(f"blocks.{l}.hook_mlp_out", (lambda l: lambda x, hook: cap.__setitem__(("m", l), x[0, -1].float()))(l)) for l in range(L)]
            hooks += [("ln_final.hook_scale", lambda x, hook: cap.__setitem__("scale", x[0, -1].float()))]
            last_logits(last, cache, hooks)
            sc = cap["scale"]
            proj = (WU * lnw[:, None]) / sc                                  # [d, K]
            for l in range(L):
                hd = torch.einsum("hd,hdm->hm", cap[("z", l)], model.W_O[l].float()) @ proj   # [H, K]
                HD[i, l] = (hd - hd.mean(-1, keepdim=True)).cpu().numpy()
                md = cap[("m", l)] @ proj
                MD[i, l] = (md - md.mean()).cpu().numpy()
            if (i + 1) % 20 == 0:
                ck.mark(i + 1)
            if i % 50 == 0:
                print(f"  {i + 1}/{N}  {(time.time() - t0) / 60:.1f} min", flush=True)
        ck.mark(N)
        save_npz_atomic(out_p, head=np.asarray(HD), mlp=np.asarray(MD), label=np.array([r["label_final"] for r in pick]),
                        cited=np.array([r["cited"] for r in pick]), evidence=np.array([r["evidence_position"] for r in pick]),
                        instance_key=np.array([r["instance_key"] for r in pick]))
        ck.cleanup()

    elif a.mode == "patch":
        byq = defaultdict(list)
        for r in rows:
            if r["label_final"] == "CORRECT":
                byq[r["id"]].append(r)
        pairs = []
        for q, rs in byq.items():
            rs = sorted(rs, key=lambda r: r["evidence_position"])
            if len(rs) >= 2:
                i, j = rng.sample(range(len(rs)), 2)
                pairs.append((rs[i], rs[j]))
        rng.shuffle(pairs)
        pairs = pairs[: a.n]
        P = len(pairs)
        out_p = R / "writer_patch.npz"
        ck = Checkpoint(out_p, {"eh": ((P, L, H), "float32"), "em": ((P, L), "float32"), "er": ((P, L), "float32"),
                                "lab": ((P, 2), "float64")},
                        meta={"mode": "patch", "model": p2.MODEL_ID,
                              "pairs": [[A["instance_key"], B["instance_key"]] for A, B in pairs]})
        EH, EM, ER, LAB = ck["eh"], ck["em"], ck["er"], ck["lab"]

        def save_patch(n):
            info = [(A["instance_key"], B["instance_key"], float(LAB[j, 0]), float(LAB[j, 1])) for j, (A, B) in enumerate(pairs[:n])]
            save_npz_atomic(out_p, head=np.asarray(EH[:n]), mlp=np.asarray(EM[:n]), resid=np.asarray(ER[:n]),
                            pairs=np.array(info, dtype=object))
        for pi, (A, B) in enumerate(pairs):
            if pi < ck.start:
                continue
            ca, la = prefix(A)
            src = {}
            hooks = [(f"blocks.{l}.attn.hook_z", (lambda l: lambda z, hook: src.__setitem__(("z", l), z[0, -1].clone()))(l)) for l in range(L)]
            hooks += [(f"blocks.{l}.hook_mlp_out", (lambda l: lambda x, hook: src.__setitem__(("m", l), x[0, -1].clone()))(l)) for l in range(L)]
            hooks += [(f"blocks.{l}.hook_resid_pre", (lambda l: lambda x, hook: src.__setitem__(("r", l), x[0, -1].clone()))(l)) for l in range(L)]
            lgA = last_logits(la, ca, hooks)
            del ca
            cb, lb = prefix(B)
            ia, ib = dig[A["cited"] - 1], dig[B["cited"] - 1]
            ld = lambda lg: (lg[ia] - lg[ib]).item()
            LA, LB = ld(lgA), ld(last_logits(lb, cb))
            den = LA - LB
            LAB[pi] = (LA, LB)
            cB = expand(cb, H)
            ar = torch.arange(H, device=dev)
            for l in range(L):                                   # batch j: head (l, j) patched
                def f(z, hook, l=l):
                    z[ar, -1, ar] = src[("z", l)]
                    return z
                lg = batch_logits(lb, cB, H, [(f"blocks.{l}.attn.hook_z", f)])
                EH[pi, l] = ((lg[:, ia] - lg[:, ib]).cpu().numpy() - LB) / den
            cL = expand(cb, L)
            for kind, hk, out_arr in (("m", "hook_mlp_out", EM), ("r", "hook_resid_pre", ER)):
                hooks = []
                for l in range(L):                               # batch j: component of layer j patched
                    def g(x, hook, l=l, kind=kind):
                        x[l, -1] = src[(kind, l)]
                        return x
                    hooks.append((f"blocks.{l}.{hk}", g))
                lg = batch_logits(lb, cL, L, hooks)
                out_arr[pi] = ((lg[:, ia] - lg[:, ib]).cpu().numpy() - LB) / den
            print(f"  pair {pi + 1}/{P}  LA {LA:+.2f} LB {LB:+.2f}  {(time.time() - t0) / 60:.1f} min", flush=True)
            if (pi + 1) % 10 == 0:
                ck.mark(pi + 1)
        ck.mark(P)
        save_patch(P)
        ck.cleanup()

    else:  # steermap
        pre = dict(np.load(R / "attn_chat_pre.npz", allow_pickle=True))
        key2i = {k: i for i, k in enumerate(pre["instance_key"])}
        Pp = pre["raw"] / np.maximum(pre["raw"].sum(-1, keepdims=True), 1e-8)
        tgt_pre = np.stack([Pp[:, l, h] for l, h in PRE3], 1).mean(1).argmax(1) + 1
        pick = []
        for r in rows:
            if r["instance_key"] not in key2i:
                continue
            if r["label_final"] == "CORRECT" and sum(x[1] == "C" for x in pick) < a.n:
                rr = random.Random(r["instance_key"])
                pick.append((r, "C", rr.choice([k for k in range(1, K + 1) if k != r["cited"]])))
            elif r["label_final"] == "MISATTRIBUTION" and sum(x[1] == "M" for x in pick) < a.n:
                t = int(tgt_pre[key2i[r["instance_key"]]])
                if t != r["cited"]:
                    pick.append((r, "M", t))
        N = len(pick)
        out_p = R / "steermap.npz"
        ck = Checkpoint(out_p, {"dp": ((N, L, H), "float32"), "fl": ((N, L, H), "bool")},
                        meta={"mode": "steermap", "model": p2.MODEL_ID, "beta": a.beta,
                              "pick": [[r["instance_key"], c, int(t)] for r, c, t in pick]})
        DP, FL = ck["dp"], ck["fl"]
        for i, (r, c, t) in enumerate(pick):
            if i < ck.start:
                continue
            cache, last = prefix(r)
            spans = {int(k): v for k, v in r["spans"].items()}
            s0, s1 = spans[t]
            p0 = torch.softmax(last_logits(last, cache)[dig], -1)[t - 1].item()
            cB = expand(cache, H)
            ar = torch.arange(H, device=dev)
            for l in range(L):                                   # batch j: head (l, j) steered alone
                def f(sc, hook):
                    sc[ar, ar, -1, s0:s1] += a.beta
                    return sc
                p = torch.softmax(batch_logits(last, cB, H, [(f"blocks.{l}.attn.hook_attn_scores", f)])[:, dig], -1)
                DP[i, l] = (p[:, t - 1] - p0).cpu().numpy()
                FL[i, l] = (p.argmax(-1) + 1 == t).cpu().numpy()
            if (i + 1) % 10 == 0:
                ck.mark(i + 1)
            if i % 10 == 0:
                print(f"  {i + 1}/{N}  {(time.time() - t0) / 60:.1f} min", flush=True)
        ck.mark(N)
        save_npz_atomic(out_p, dp=np.asarray(DP), flip=np.asarray(FL), cls=np.array([c for _, c, _ in pick]),
                        target=np.array([t for _, _, t in pick]), cited=np.array([r["cited"] for r, _, _ in pick]),
                        evidence=np.array([r["evidence_position"] for r, _, _ in pick]),
                        instance_key=np.array([r["instance_key"] for r, _, _ in pick]))
        ck.cleanup()
    print("done", flush=True)


if __name__ == "__main__":
    main()

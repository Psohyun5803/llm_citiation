"""Why does a MIS citation not follow the critical heads? DLA + path patching at the
citation position, Llama-3.1-8B (fp16, GPU).

Background (55_intervention_by_type.py): in MIS the critical heads (L13H18, L17H24, L13H1)
already lean toward the supporting source (76%), yet the emitted digit is another one, and
steering the heads further toward the supporting source fixes only 9/66 (rand_same 5/66),
while steering toward the OTHER non-cited source moves 21%. Hypothesis: the failure is
downstream of the critical heads (readout / override).

Metric at the citation position t (token before the digit):
  LD(target) = logit[cited digit] - logit[target digit]      (> 0: model prefers the cited one)
Targets per row: 'good' = a non-cited source in the judge's supported_by (MIS); 'bad' = the
other non-cited source. CORRECT controls: 'alt' = the non-cited source with the higher p.

A. DLA (clean run): per-head (z @ W_O) and per-MLP contribution to LD(target) through the
   final RMSNorm (scale from the clean run), plus embed. -> who pushes toward the cited digit.
B. Path patching, sender = critical heads with their attention row at t replaced by uniform
   attention over the target source span (beta = 1), as in 44_attention_steer_causal.py.
     total     : everything downstream recomputed
     direct    : all other heads (z) and all MLPs frozen to clean values -> sender -> logits only
     recv_attn_l / recv_mlp_l (l = 14..31): like direct, but layer l's attention (all heads) or
                 MLP is recomputed -> sender -> receiver -> logits
   Effect = LD_patched - LD_clean (negative = moved toward the target).
   --head-receivers L1 L2 ...: additionally per-head receivers in those layers.

Output: one JSON line per (row, target) (resumable).
  venv/bin/python src/popqa_pilot/56_path_patching_mis.py --device cuda:0 \
      --out results/llama31_8b_fixed/path_patching/pp.jsonl
  venv/bin/python src/popqa_pilot/56_path_patching_mis.py --summarize --out results/llama31_8b_fixed/path_patching/pp.jsonl
"""

import argparse
import gzip
import importlib.util
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CRIT = [(13, 18), (17, 24), (13, 1)]


def read_jsonl(p):
    p = Path(p)
    if not p.exists() and Path(str(p) + ".gz").exists():
        p = Path(str(p) + ".gz")
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt") as f:
        return [json.loads(l) for l in f]


def support(r):
    j = r.get("judge_v3")
    if j and j.get("supported_by") is not None:
        return set(j["supported_by"])
    if r["citation_outcome"] == "CORRECT":
        return {int(r["cited_position"]), int(r["evidence_position"])}
    return set()


def select_rows(a):
    ref = ROOT / "data/llama_reference/llama_outcomes_v3_analysis_"
    rows = []
    for split in ("test", "train"):
        for r in read_jsonl(f"{ref}{split}.jsonl"):
            r["_split"] = split
            rows.append(r)
    mis = [r for r in rows if r["citation_outcome"] == "MISATTRIBUTION"]
    fab = [r for r in rows if r["citation_outcome"] == "FABRICATION"]
    cor = [r for r in rows if r["citation_outcome"] == "CORRECT" and r["_split"] == "test"]
    random.Random(a.seed).shuffle(cor)
    return mis + fab + cor[: a.n_correct]


def run(a):
    import torch
    # Inference only. The DLA block runs outside the no_grad contexts and multiplies by W_O
    # (requires_grad=True), so .numpy() raised "Can't call numpy() on Tensor that requires grad".
    torch.set_grad_enabled(False)
    _s = importlib.util.spec_from_file_location("p2", HERE / "07_phase2_decision_state.py")
    p2 = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(p2)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in open(out):
            try:
                x = json.loads(l)
                done.add((x["instance_key"], x["target_kind"]))
            except json.JSONDecodeError:
                pass
    rows = select_rows(a)
    if a.limit:
        rows = rows[: a.limit]
    model = p2.load_model(a.device)
    tok = model.tokenizer
    dev = model.cfg.device
    L, H = model.cfg.n_layers, model.cfg.n_heads
    digit = [tok.encode(str(k), add_special_tokens=False)[0] for k in (1, 2, 3)]
    WU = model.W_U
    lnw = model.ln_final.w
    first_recv = min(l for l, _ in CRIT) + 1
    recv_layers = list(range(first_recv, L))
    crit_by_layer = {}
    for l, h in CRIT:
        crit_by_layer.setdefault(l, []).append(h)
    f = open(out, "a")
    t0 = time.time()
    for n, r in enumerate(rows):
        inst = p2.build_instance(tok, r)
        if inst is None:
            continue
        cited = int(r["cited_position"])
        if cited not in (1, 2, 3):
            continue
        tokens = torch.tensor([inst["ids"]], device=dev)
        t = inst["target_pos"]
        sup = support(r)
        others = [k for k in (1, 2, 3) if k != cited]

        cache = {}

        def save(name):
            def f_(x, hook):
                cache[name] = x.detach().clone()
            return f_

        hooks = [(f"blocks.{l}.attn.hook_z", save(("z", l))) for l in range(L)]
        hooks += [(f"blocks.{l}.hook_mlp_out", save(("mlp", l))) for l in range(L)]
        hooks += [("ln_final.hook_scale", save("scale")), ("hook_embed", save("embed"))]
        with torch.no_grad():
            lg = model.run_with_hooks(tokens, fwd_hooks=hooks)[0, t]
        p_clean = torch.softmax(lg[digit].float(), -1).cpu().numpy()
        if int(np.argmax(p_clean)) + 1 != cited:
            continue                                                       # forward pass must reproduce the cited digit
        if r["citation_outcome"] == "CORRECT":
            targets = [("alt", max(others, key=lambda k: p_clean[k - 1]))]
        else:
            good = [k for k in others if k in sup]
            bad = [k for k in others if k not in sup]
            targets = ([("good", good[0])] if good else []) + ([("bad", bad[0])] if bad else [])
        targets = [x for x in targets if (r["instance_key"], x[0]) not in done]
        if not targets:
            continue
        spans = inst["spans"]
        scale = cache["scale"][0, t].float()                               # [1]

        for kind, tgt in targets:
            dvec = (WU[:, digit[cited - 1]] - WU[:, digit[tgt - 1]]).float() * lnw.float()   # [d]

            def LD(logits):
                return float(logits[digit[cited - 1]].float() - logits[digit[tgt - 1]].float())

            ld_clean = LD(lg)
            # A. DLA
            dla_h = np.zeros((L, H), np.float32)
            dla_m = np.zeros(L, np.float32)
            for l in range(L):
                z = cache[("z", l)][0, t].float()                          # [H, dh]
                res = torch.einsum("hd,hdm->hm", z, model.W_O[l].float())  # [H, d]
                dla_h[l] = ((res / scale) @ dvec).cpu().numpy()
                dla_m[l] = float((cache[("mlp", l)][0, t].float() / scale) @ dvec)
            dla_e = float((cache["embed"][0, t].float() / scale) @ dvec)

            s, e = spans[tgt]
            u = torch.zeros(tokens.shape[1], device=dev)
            u[s:e] = 1.0 / (e - s)

            def steer_hook(l):
                hs = crit_by_layer[l]

                def f_(pat, hook):
                    for h in hs:
                        pat[0, h, t, :] = u.to(pat.dtype)
                    return pat
                return f_

            def freeze_z(l, free_heads):
                def f_(z, hook):
                    keep = [h for h in range(H) if h not in free_heads]
                    z[:, :, keep] = cache[("z", l)][:, :, keep]
                    return z
                return f_

            def freeze_mlp(l):
                def f_(x, hook):
                    return cache[("mlp", l)]
                return f_

            def patched(recv=None):
                """recv: None (direct), 'total', ('attn', l), ('mlp', l), ('head', l, h)."""
                hk = [(f"blocks.{l}.attn.hook_pattern", steer_hook(l)) for l in crit_by_layer]
                if recv != "total":
                    for l in range(L):
                        free = set(crit_by_layer.get(l, []))
                        if recv is not None and recv[0] == "attn" and recv[1] == l:
                            free = set(range(H))
                        if recv is not None and recv[0] == "head" and recv[1] == l:
                            free |= {recv[2]}
                        if len(free) < H:
                            hk.append((f"blocks.{l}.attn.hook_z", freeze_z(l, free)))
                        if not (recv is not None and recv[0] == "mlp" and recv[1] == l):
                            hk.append((f"blocks.{l}.hook_mlp_out", freeze_mlp(l)))
                with torch.no_grad():
                    return LD(model.run_with_hooks(tokens, fwd_hooks=hk)[0, t]) - ld_clean

            eff = {"total": patched("total"), "direct": patched(None)}
            for l in recv_layers:
                eff[f"attn{l}"] = patched(("attn", l))
                eff[f"mlp{l}"] = patched(("mlp", l))
            for l in a.head_receivers:
                for h in range(H):
                    if (l, h) not in CRIT:
                        eff[f"L{l}H{h}"] = patched(("head", l, h))
            f.write(json.dumps({"instance_key": r["instance_key"], "split": r["_split"], "outcome": r["citation_outcome"],
                                "cited": cited, "target": tgt, "target_kind": kind, "p_clean": p_clean.round(5).tolist(),
                                "ld_clean": ld_clean, "dla_heads": dla_h.round(4).tolist(), "dla_mlp": dla_m.round(4).tolist(),
                                "dla_embed": round(dla_e, 4), "effects": {k: round(v, 4) for k, v in eff.items()}}) + "\n")
            f.flush()
        cache.clear()
        if n % 10 == 0:
            print(f"  {n + 1}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


def summarize(a):
    xs = [json.loads(l) for l in open(a.out)]
    groups = {}
    for x in xs:
        groups.setdefault(f"{x['outcome'][:4]}/{x['target_kind']}", []).append(x)
    print(f"rows: " + "  ".join(f"{g} {len(v)}" for g, v in sorted(groups.items())))
    for g, v in sorted(groups.items()):
        E = {k: np.array([x["effects"][k] for x in v]) for k in v[0]["effects"]}
        ld = np.array([x["ld_clean"] for x in v])
        print(f"\n== {g}  n {len(v)}  LD_clean median {np.median(ld):+.2f}")
        tot, dr = E["total"], E["direct"]
        print(f"   total {tot.mean():+.3f}   direct {dr.mean():+.3f}   indirect (total - direct) {(tot - dr).mean():+.3f}"
              f"   flipped by total {np.mean(ld + tot < 0):.1%}")
        recv = sorted([k for k in E if k.startswith(("attn", "mlp"))], key=lambda k: (E[k] - dr).mean())
        print("   receivers, mean (path - direct), most negative = carries the push toward target:")
        print("     " + "  ".join(f"{k}:{(E[k] - dr).mean():+.3f}" for k in recv[:6]))
        print("   most positive = counteracts it (pushes back to the cited digit):")
        print("     " + "  ".join(f"{k}:{(E[k] - dr).mean():+.3f}" for k in recv[::-1][:6]))
        heads = [k for k in E if k.startswith("L")]
        if heads:
            hs = sorted(heads, key=lambda k: (E[k] - dr).mean())
            print("   head receivers  -: " + " ".join(f"{k}:{(E[k] - dr).mean():+.3f}" for k in hs[:5])
                  + "  +: " + " ".join(f"{k}:{(E[k] - dr).mean():+.3f}" for k in hs[::-1][:5]))
        dh = np.mean([np.array(x["dla_heads"]) for x in v], 0)
        dm = np.mean([np.array(x["dla_mlp"]) for x in v], 0)
        top = np.argsort(-dh.ravel())[:8]
        print("   DLA toward the CITED digit (heads): " + " ".join(f"L{i // dh.shape[1]}H{i % dh.shape[1]}:{dh.ravel()[i]:+.2f}" for i in top))
        print("   DLA toward the TARGET digit (heads): " + " ".join(f"L{i // dh.shape[1]}H{i % dh.shape[1]}:{dh.ravel()[i]:+.2f}" for i in np.argsort(dh.ravel())[:8]))
        print("   DLA MLP by layer (top +): " + " ".join(f"mlp{l}:{dm[l]:+.2f}" for l in np.argsort(-dm)[:6]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/llama31_8b_fixed/path_patching/pp.jsonl"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-correct", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--head-receivers", type=int, nargs="*", default=[])
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize(a) if a.summarize else run(a)


if __name__ == "__main__":
    main()

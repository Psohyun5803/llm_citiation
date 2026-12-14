"""Interventions B (head ablation) and C (attention steering) at the citation readout, v4 chat, TEST rows.

Teacher-forced: prompt + response up to the token before the citation digit (' ['). The prefix is
run once into a frozen KV cache; each condition re-runs only that last token with hooks, so the
intervention acts at the citation position only. Read-out: softmax over the digit tokens 1..K.

Head sets
  CITE3   L16H11 L18H22 L18H18   (track the cited source at ' [', chosen on TRAIN)
  PRE3    L20H14 L22H14 L17H24   (two-axis heads, before the answer)
  UNION6  CITE3 + PRE3
  TRACK20 top-20 heads by TRAIN tracking accuracy at ' ['
  RAND6_s / RAND20  random heads from the same layers, excluding TRACK20 and UNION6 (controls)
B  abl:<set>          head output z at ' [' replaced by its mean over 300 TRAIN CORRECT rows
C  steer:<set>:<b>:<tgt>  attention logits of the set's heads at ' [' get +b on the key span of
     tgt = head    the source the PRE3 heads attend to most before the answer (no gold;
                   results/v4/intervention_targets.json from 08_intervene_offline.py)
     tgt = rand    a random other source (control: does steering move the citation at all)
Writes one jsonl row per instance with the digit distribution of every condition.

  CUDA_VISIBLE_DEVICES=GPU-... venv/bin/python src/popqa_v4/09_head_intervene.py --shard 0 --nshards 2 \
      --out results/v4/intervene_BC.0.jsonl
"""

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import K  # noqa: E402

ROOT = HERE.parent.parent
R = ROOT / os.environ.get("V4_RES", "results/v4")
D = ROOT / os.environ.get("V4_GEN", "data/popqa_v4")
from common import reader_heads  # noqa: E402
CITE3, PRE3 = reader_heads()


def head_sets(L, H):
    ta = np.load(R / "kl_head_auc_chat.npz")["track_acc"]
    track20 = [tuple(int(x) for x in np.unravel_index(j, (L, H))) for j in np.argsort(-ta.ravel())[:20]]
    union6 = CITE3 + PRE3
    excl = set(track20) | set(union6)
    sets = {"CITE3": CITE3, "PRE3": PRE3, "UNION6": union6, "TRACK20": track20}

    def rand_like(ref, seed):
        rng = random.Random(seed)
        out = []
        for l, _ in ref:
            h = rng.choice([h for h in range(H) if (l, h) not in excl and (l, h) not in out])
            out.append((l, h))
        return out
    for s in range(3):
        sets[f"RAND6_{s}"] = rand_like(union6, s)
    sets["RAND20"] = rand_like(track20, 10)
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n-mean", type=int, default=300)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--targets", default="intervention_targets.json", help="file under results/v4")
    ap.add_argument("--sets-json", default=None, help='{"NAME": ["L18H13", ...]}: steer ONLY these sets (stage 2)')
    a = ap.parse_args()

    import torch
    from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache as KVC
    torch.set_grad_enabled(False)
    s = importlib.util.spec_from_file_location("p2", ROOT / "src/popqa_pilot/07_phase2_decision_state.py")
    p2 = importlib.util.module_from_spec(s)
    s.loader.exec_module(p2)
    model = p2.load_model(a.device)
    tok = model.tokenizer
    L, H, dh = model.cfg.n_layers, model.cfg.n_heads, model.cfg.d_head
    dev = model.cfg.device
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[-1] for k in range(1, K + 1)]
    sets = head_sets(L, H)
    print({k: [f"L{l}H{h}" for l, h in v] for k, v in sets.items()}, flush=True)

    rows = {}
    for p in ("full_gen_chat.judged.jsonl", "full_unans_gen_chat.judged.jsonl"):
        for l in open(D / p):
            r = json.loads(l)
            if r.get("tf_ok") and r.get("cit_tok") is not None and r.get("cited") and 1 <= r["cited"] <= K \
                    and r["gen_ids"][r["cit_tok"]] == digit_ids[r["cited"] - 1]:
                rows[r["instance_key"]] = r
    targets = json.load(open(R / a.targets))
    targets = [t for i, t in enumerate(targets) if i % a.nshards == a.shard]

    def prefix_cache(r):
        tpos = len(r["prompt_ids"]) + r["cit_tok"] - 1
        ids = (r["prompt_ids"] + r["gen_ids"])[: tpos + 1]
        cache = KVC.init_cache(model.cfg, dev, 1)
        model(torch.tensor([ids[:-1]], device=dev), past_kv_cache=cache)
        cache.freeze()
        return cache, torch.tensor([[ids[-1]]], device=dev)

    def readout(last, cache, hooks):
        lg = model.run_with_hooks(last, past_kv_cache=cache, fwd_hooks=hooks)[0, -1].float()
        return torch.softmax(lg[digit_ids], -1).cpu().numpy()

    # ---- mean z at ' [' over TRAIN CORRECT rows (for mean-ablation)
    rng = random.Random(0)
    train_c = [r for r in rows.values() if r["split"] == "train" and r["label_final"] == "CORRECT"]
    rng.shuffle(train_c)
    zsum = torch.zeros(L, H, dh, device=dev)
    for r in train_c[: a.n_mean]:
        cache, last = prefix_cache(r)
        cap = {}
        hooks = [(f"blocks.{l}.attn.hook_z", (lambda l: lambda z, hook: cap.__setitem__(l, z[0, -1].float()))(l)) for l in range(L)]
        model.run_with_hooks(last, past_kv_cache=cache, fwd_hooks=hooks)
        for l in range(L):
            zsum[l] += cap[l]
    zmean = (zsum / a.n_mean).half()
    print(f"mean z from {a.n_mean} TRAIN CORRECT rows", flush=True)

    def by_layer(heads):
        g = {}
        for l, h in heads:
            g.setdefault(l, []).append(h)
        return g

    def abl_hooks(heads):
        def mk(l, hs):
            def f(z, hook):
                z[0, -1, hs] = zmean[l, hs].to(z.dtype)
                return z
            return f
        return [(f"blocks.{l}.attn.hook_z", mk(l, hs)) for l, hs in by_layer(heads).items()]

    def steer_hooks(heads, b, span):
        s0, s1 = span

        g = {}
        for hd in heads:
            g.setdefault(hd[0], []).append((hd[1], hd[2] if len(hd) > 2 else 1))

        def mk(hsg):
            hs = [h for h, _ in hsg]
            sg = torch.tensor([float(x) for _, x in hsg])

            def f(sc, hook):
                sc[0, hs, -1, s0:s1] += (b * sg).to(sc.device, sc.dtype)[:, None]
                return sc
            return f
        return [(f"blocks.{l}.attn.hook_attn_scores", mk(hsg)) for l, hsg in g.items()]

    if a.sets_json:
        extra = json.load(open(a.sets_json))
        # "-L18H22" = push this head AWAY from the target (bias -b)
        sets.update({k: [(*(int(x) for x in n.lstrip("-")[1:].split("H")), -1 if n.startswith("-") else 1) for n in v]
                     for k, v in extra.items()})
        conds, steer_sets = [("base", None)], list(extra)
    else:
        conds = [("base", None)] + [(f"abl:{k}", ("abl", k)) for k in ("CITE3", "PRE3", "UNION6", "TRACK20", "RAND6_0", "RAND6_1", "RAND6_2", "RAND20")]
        steer_sets = ["CITE3", "UNION6", "TRACK20", "RAND6_0"]
    for k in steer_sets:
        for b in (2.0, 5.0):
            for tg in ("head", "rand"):
                conds.append((f"steer:{k}:{b:g}:{tg}", ("steer", k, b, tg)))

    out = Path(a.out)
    done = {json.loads(l)["instance_key"] for l in open(out)} if out.exists() else set()
    f = open(out, "a")
    t0 = time.time()
    for n, t in enumerate(targets):
        if t["instance_key"] in done:
            continue
        r = rows[t["instance_key"]]
        spans = {int(k): v for k, v in r["spans"].items()}
        rr = random.Random(t["instance_key"])
        rand_t = rr.choice([k for k in range(1, K + 1) if k != t["target"]])
        cache, last = prefix_cache(r)
        res = {}
        for name, c in conds:
            if c is None:
                hooks = []
            elif c[0] == "abl":
                hooks = abl_hooks(sets[c[1]])
            else:
                tgt = t["target"] if c[3] == "head" else rand_t
                hooks = steer_hooks(sets[c[1]], c[2], spans[tgt])
            res[name] = [round(float(x), 5) for x in readout(last, cache, hooks)]
        f.write(json.dumps({**t, "rand_target": rand_t, "split": r["split"], "src_file_unans": "::v4u::" in t["instance_key"],
                            "p": res}) + "\n")
        if n % 100 == 0:
            f.flush()
            print(f"  {n + 1}/{len(targets)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    f.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()

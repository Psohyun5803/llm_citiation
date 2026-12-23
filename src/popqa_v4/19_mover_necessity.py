"""Mover necessity and steering collateral at the citation readout (' ['), TEST C/MIS rows.

Same teacher-forced, frozen-KV-cache setup as 09_head_intervene.py; only the last token re-runs.

Conditions
  base
  abl:<set>                 head output z at ' [' -> its mean over 300 TRAIN CORRECT rows
      STEER10, STEER6       movers (stage2_sets.json)
      READ5                 readers (stage3_sets.json)
      RANDM_0..2            random heads, one per STEER10 head from the same layer, excluding
                            STEER10, READ5 and the TRACK20 heads (controls)
  steer:<set>:<b>:<tgt>     +b on the attention logits of the target source span
      sets STEER10, RANDM_0; b 2, 5; tgt head (PRE3 target) / rand (random other source)
Per condition it stores the 1..K digit distribution and, for collateral, the full-vocabulary
probability mass on the K digits and whether the vocabulary argmax is a citation digit.

  CUDA_VISIBLE_DEVICES=3 V4_RES=results/v4 venv/bin/python src/popqa_v4/19_mover_necessity.py \
      --out results/v4/necessity.jsonl
  V4_RES=results/v4 venv/bin/python src/popqa_v4/19_mover_necessity.py --summary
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
from common import K, done_keys  # noqa: E402

ROOT = HERE.parent.parent
R = ROOT / os.environ.get("V4_RES", "results/v4")
D = ROOT / os.environ.get("V4_GEN", "data/popqa_v4")


def parse(h):
    l, k = h[1:].split("H")
    return int(l), int(k)


def head_sets(L, H):
    st2 = json.load(open(R / "stage2_sets.json"))
    if (R / "stage3_sets.json").exists():
        read = json.load(open(R / "stage3_sets.json"))["READ5"]
    else:  # no stage 3 (Qwen/Mistral/Gemma): reader candidates CITE3 + PRE3 not in STEER10, as in scripts 16/18
        read = [h for h in dict.fromkeys(json.load(open(R / "kl_analysis_chat.json"))["track_heads"]
                                         + json.load(open(R / "kl_analysis_chat_pre.json"))["selected_heads"]["sel:D:MIS_vs_C"])
                if h not in st2["STEER10"]]
    ta = np.load(R / "kl_head_auc_chat.npz")["track_acc"]
    track20 = {tuple(int(x) for x in np.unravel_index(j, (L, H))) for j in np.argsort(-ta.ravel())[:20]}
    sets = {"STEER10": [parse(h) for h in st2["STEER10"]], "STEER6": [parse(h) for h in st2["STEER6"]],
            "READ5": [parse(h) for h in read]}
    excl = set(sets["STEER10"]) | set(sets["READ5"]) | track20
    for s in range(3):
        rng, out = random.Random(100 + s), []
        for l, _ in sets["STEER10"]:
            out.append((l, rng.choice([h for h in range(H) if (l, h) not in excl and (l, h) not in out])))
        sets[f"RANDM_{s}"] = out
    if (R / "baseline_head_sets.json").exists():  # literature head sets from 20_baseline_head_sets.py
        bl = json.load(open(R / "baseline_head_sets.json"))
        sets.update({k: [parse(h) for h in bl[k]] for k in ("RETR10", "QRH10") if k in bl})
    return sets


ABL = ["STEER10", "STEER6", "READ5", "RANDM_0", "RANDM_1", "RANDM_2"]
STEER = ["STEER10", "RANDM_0", "READ5"]


def run(a):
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
    digit_t = torch.tensor(digit_ids, device=dev)
    sets = head_sets(L, H)
    print({k: [f"L{l}H{h}" for l, h in v] for k, v in sets.items()}, flush=True)

    rows = {}
    for p in ("full_gen_chat.judged.jsonl", "full_unans_gen_chat.judged.jsonl"):
        if not (D / p).exists():
            continue
        for l in open(D / p):
            r = json.loads(l)
            if r.get("tf_ok") and r.get("cit_tok") is not None and r.get("cited") and 1 <= r["cited"] <= K \
                    and r["gen_ids"][r["cit_tok"]] == digit_ids[r["cited"] - 1]:
                rows[r["instance_key"]] = r
    targets = [t for t in json.load(open(R / "intervention_targets.json"))
               if t["label"] in ("CORRECT", "MISATTRIBUTION") and t["instance_key"] in rows]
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
        pv = torch.softmax(lg, -1)
        return (torch.softmax(lg[digit_t], -1).cpu().numpy(), float(pv[digit_t].sum()),
                bool(int(lg.argmax()) in digit_ids))

    only = a.only_steer.split(",") if a.only_steer else None
    rng = random.Random(0)
    train_c = [r for r in rows.values() if r["split"] == "train" and r["label_final"] == "CORRECT"]
    rng.shuffle(train_c)
    zsum = torch.zeros(L, H, dh, device=dev)
    for r in ([] if only else train_c[: a.n_mean]):  # steering-only runs need no mean z
        cache, last = prefix_cache(r)
        cap = {}
        hooks = [(f"blocks.{l}.attn.hook_z", (lambda l: lambda z, hook: cap.__setitem__(l, z[0, -1].float()))(l)) for l in range(L)]
        model.run_with_hooks(last, past_kv_cache=cache, fwd_hooks=hooks)
        for l in range(L):
            zsum[l] += cap[l]
    zmean = zsum / max(1, a.n_mean)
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

        def mk(hs):
            def f(sc, hook):
                sc[0, hs, -1, s0:s1] += b
                return sc
            return f
        return [(f"blocks.{l}.attn.hook_attn_scores", mk(hs)) for l, hs in by_layer(heads).items()]

    conds = [("base", None)] + [(f"abl:{k}", ("abl", k)) for k in ABL]
    conds += [(f"steer:{k}:{b:g}:{tg}", ("steer", k, b, tg)) for k in STEER for b in (2.0, 5.0) for tg in ("head", "rand")]
    if only:  # add steering conditions for these sets to an earlier run, in a separate file (summary merges by key)
        conds = [("base", None)] + [(f"steer:{k}:{b:g}:{tg}", ("steer", k, b, tg)) for k in only
                                    for b in (2.0, 5.0) for tg in ("head", "rand")]

    out = Path(a.out)
    done = done_keys(out)
    f = open(out, "a")
    t0 = time.time()
    for n, t in enumerate(targets):
        if t["instance_key"] in done:
            continue
        r = rows[t["instance_key"]]
        spans = {int(k): v for k, v in r["spans"].items()}
        rand_t = random.Random(t["instance_key"]).choice([k for k in range(1, K + 1) if k != t["target"]])
        cache, last = prefix_cache(r)
        res, mass, topd = {}, {}, {}
        for name, c in conds:
            if c is None:
                hooks = []
            elif c[0] == "abl":
                hooks = abl_hooks(sets[c[1]])
            else:
                hooks = steer_hooks(sets[c[1]], c[2], spans[t["target"] if c[3] == "head" else rand_t])
            p, m, d = readout(last, cache, hooks)
            res[name], mass[name], topd[name] = [round(float(x), 5) for x in p], round(m, 5), d
        f.write(json.dumps({**t, "rand_target": rand_t, "split": r["split"], "p": res, "digit_mass": mass,
                            "top_is_digit": topd}) + "\n")
        if n % 200 == 0:
            f.flush()
            print(f"  {n + 1}/{len(targets)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    f.close()
    print("done", flush=True)


def summary(a):
    import glob
    by = {}
    for fn in sorted(glob.glob(str(R / "necessity*.jsonl"))):
        for l in open(fn):
            r = json.loads(l)
            k = r["instance_key"]
            if k not in by:
                by[k] = r
            else:  # same row from another file (e.g. --only-steer): add its conditions
                for f in ("p", "digit_mass", "top_is_digit"):
                    by[k][f] = {**r[f], **by[k][f]}
    names = sorted({n for r in by.values() for n in r["p"]}, key=lambda n: (n != "base", n))
    out = {"n": len(by)}
    for name in names:
        rows = [r for r in by.values() if name in r["p"]]
        C = [r for r in rows if r["label"] == "CORRECT"]
        M = [r for r in rows if r["label"] == "MISATTRIBUTION"]
        am = lambda r: int(np.argmax(r["p"][name])) + 1  # noqa: E731
        o = {"cit_acc": float(np.mean([am(r) == r["evidence"] for r in C + M])),
             "C_keep": float(np.mean([am(r) == r["evidence"] for r in C])),
             "MIS_fix": float(np.mean([am(r) == r["evidence"] for r in M])),
             "changed_vs_base": float(np.mean([am(r) != int(np.argmax(r["p"]["base"])) + 1 for r in rows])),
             "p_cited_drop_C": float(np.mean([r["p"]["base"][r["cited"] - 1] - r["p"][name][r["cited"] - 1] for r in C])),
             "digit_mass": float(np.mean([r["digit_mass"][name] for r in rows])),
             "digit_mass_min": float(np.min([r["digit_mass"][name] for r in rows])),
             "top_is_digit": float(np.mean([r["top_is_digit"][name] for r in rows]))}
        if name.endswith(":rand"):
            nt = [r for r in rows if r["rand_target"] != int(np.argmax(r["p"]["base"])) + 1]
            o["n"] = len(rows)
            o["rand_hit_nontrivial"] = float(np.mean([am(r) == r["rand_target"] for r in nt]))
        out[name] = {k: round(v, 4) for k, v in o.items()}
    fn = R / "necessity_summary.json"
    json.dump(out, open(fn, "w"), indent=1)
    print(f"n={out['n']}")
    print(f"{'condition':26s} cit_acc C_keep MIS_fix changed pC_drop mass  mass_min top_digit rand_hit")
    for k, v in out.items():
        if k == "n":
            continue
        print(f"{k:26s} {v['cit_acc']:.3f}  {v['C_keep']:.3f}  {v['MIS_fix']:.3f}  {v['changed_vs_base']:.3f}  "
              f"{v['p_cited_drop_C']:+.3f}  {v['digit_mass']:.3f} {v['digit_mass_min']:.3f}  {v['top_is_digit']:.3f}  "
              f"{v.get('rand_hit_nontrivial', float('nan')):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n-mean", type=int, default=300)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--only-steer", default=None, help="comma-separated head sets: run only base + their steering conditions")
    a = ap.parse_args()
    summary(a) if a.summary else run(a)


if __name__ == "__main__":
    main()

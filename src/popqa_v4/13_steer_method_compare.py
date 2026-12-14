"""Why did attention steering flip sign vs the earlier experiment (44_attention_steer_causal.py)?
Same v4 TEST rows, crossing HEAD SET x STEERING METHOD at the citation position (' ['):

  sets    OLDCRIT  L13H18 L17H24 L13H1        (critical heads of the earlier experiment)
          CITE3    L16H11 L18H22 L18H18       (this study, readers at ' [')
          PRE3     L20H14 L22H14 L17H24
          SAME_s   random heads of the same layers as OLDCRIT (s = 0..2), excluding the sets above
  methods mix:b    pattern row replaced by (1-b)*a + b*u_k, u_k uniform over the tokens of source k
                   (exactly the earlier method), b in {0.5, 1}
          bias:b   +b on the attention logits of source k's span (this study's method), b in {2, 5}
  target  k = a random non-cited source (C rows), or the PRE3 heads' source before the answer
          (MIS rows; skipped when it equals the cited one)
Read-out: change of p(k) among the 5 digits, and whether the citation moves to k.

Ablation (the earlier screen, 06_phase1_critical_heads.py, chose OLDCRIT by this criterion):
  zabl_all   hook_z of the set's heads = 0 at ALL positions (full forward, earlier method)
  zabl_cite  hook_z = 0 only at ' ['
  read-out: TV distance of the 5-digit distribution from base, citation changed, C kept, MIS fixed
Writes results/v4/steer_compare.jsonl (one line per row).

  CUDA_VISIBLE_DEVICES=GPU-... venv/bin/python src/popqa_v4/13_steer_method_compare.py --n-c 400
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import K, reader_heads  # noqa: E402

ROOT = HERE.parent.parent
R = ROOT / os.environ.get("V4_RES", "results/v4")
D = ROOT / os.environ.get("V4_GEN", "data/popqa_v4")
SETS = {"OLDCRIT": [(13, 18), (17, 24), (13, 1)], "CITE3": reader_heads()[0],
        "PRE3": reader_heads()[1]}
METHODS = [("mix", 0.5), ("mix", 1.0), ("bias", 2.0), ("bias", 5.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-c", type=int, default=400)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(R / "steer_compare.jsonl"))
    a = ap.parse_args()

    import torch
    from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache as KVC
    torch.set_grad_enabled(False)
    s = importlib.util.spec_from_file_location("p2", ROOT / "src/popqa_pilot/07_phase2_decision_state.py")
    p2 = importlib.util.module_from_spec(s)
    s.loader.exec_module(p2)
    model = p2.load_model(a.device)
    tok = model.tokenizer
    H = model.cfg.n_heads
    dev = model.cfg.device
    dig = [tok.encode(str(k), add_special_tokens=False)[-1] for k in range(1, K + 1)]

    used = {hh for v in SETS.values() for hh in v}
    sets = dict(SETS)
    for sd in range(3):
        rng = random.Random(100 + sd)
        sets[f"SAME_{sd}"] = [(l, rng.choice([h for h in range(H) if (l, h) not in used])) for l, _ in SETS["OLDCRIT"]]
    print({k: [f"L{l}H{h}" for l, h in v] for k, v in sets.items()}, flush=True)

    rows = {}
    for l in open(D / "full_gen_chat.judged.jsonl"):
        r = json.loads(l)
        if r.get("tf_ok") and r.get("cit_tok") is not None and r.get("cited") and 1 <= r["cited"] <= K \
                and r["gen_ids"][r["cit_tok"]] == dig[r["cited"] - 1]:
            rows[r["instance_key"]] = r
    T = json.load(open(R / "intervention_targets.json"))                   # TEST rows, PRE3 targets
    rng = random.Random(0)
    cs = [t for t in T if t["label"] == "CORRECT"]
    rng.shuffle(cs)
    pick = [(t, rng.choice([k for k in range(1, K + 1) if k != t["cited"]])) for t in cs[: a.n_c]]
    pick += [(t, t["target"]) for t in T if t["label"] == "MISATTRIBUTION" and t["target"] != t["cited"]]

    def by_layer(heads):
        g = {}
        for l, h in heads:
            g.setdefault(l, []).append(h)
        return g

    out = Path(a.out)
    done = {json.loads(l)["instance_key"] for l in open(out)} if out.exists() else set()
    f = open(out, "a")
    t0 = time.time()
    for n, (t, k) in enumerate(pick):
        if t["instance_key"] in done:
            continue
        r = rows[t["instance_key"]]
        tpos = len(r["prompt_ids"]) + r["cit_tok"] - 1
        ids = (r["prompt_ids"] + r["gen_ids"])[: tpos + 1]
        cache = KVC.init_cache(model.cfg, dev, 1)
        model(torch.tensor([ids[:-1]], device=dev), past_kv_cache=cache)
        cache.freeze()
        last = torch.tensor([[ids[-1]]], device=dev)
        s0, s1 = r["spans"][str(k)]
        u = torch.zeros(len(ids), device=dev)
        u[s0:s1] = 1.0 / (s1 - s0)

        def rd(hooks):
            lg = model.run_with_hooks(last, past_kv_cache=cache, fwd_hooks=hooks)[0, -1].float()
            return [round(float(x), 5) for x in torch.softmax(lg[dig], -1)]

        res = {"base": rd([])}
        full = torch.tensor([ids], device=dev)
        for sn, heads in sets.items():
            def zall(z, hook, hs=None):
                z[:, :, hs] = 0
                return z
            def zlast(z, hook, hs=None):
                z[0, -1, hs] = 0
                return z
            hk_all = [(f"blocks.{l}.attn.hook_z", (lambda hs: lambda z, hook: zall(z, hook, hs))(hs)) for l, hs in by_layer(heads).items()]
            hk_last = [(f"blocks.{l}.attn.hook_z", (lambda hs: lambda z, hook: zlast(z, hook, hs))(hs)) for l, hs in by_layer(heads).items()]
            lg = model.run_with_hooks(full, fwd_hooks=hk_all)[0, -1].float()
            res[f"{sn}|zabl_all"] = [round(float(x), 5) for x in torch.softmax(lg[dig], -1)]
            res[f"{sn}|zabl_cite"] = rd(hk_last)
        for sn, heads in sets.items():
            for meth, b in METHODS:
                hooks = []
                for l, hs in by_layer(heads).items():
                    if meth == "mix":
                        def fpat(p, hook, hs=hs, b=b):
                            p[0, hs, -1] = ((1 - b) * p[0, hs, -1].float() + b * u).to(p.dtype)
                            return p
                        hooks.append((f"blocks.{l}.attn.hook_pattern", fpat))
                    else:
                        def fsc(sc, hook, hs=hs, b=b):
                            sc[0, hs, -1, s0:s1] += b
                            return sc
                        hooks.append((f"blocks.{l}.attn.hook_attn_scores", fsc))
                res[f"{sn}|{meth}:{b:g}"] = rd(hooks)
        f.write(json.dumps({"instance_key": t["instance_key"], "label": t["label"], "cited": t["cited"],
                            "evidence": t["evidence"], "target": k, "p": res}) + "\n")
        if n % 50 == 0:
            f.flush()
            print(f"  {n + 1}/{len(pick)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    f.close()

    # ---- summary
    xs = [json.loads(l) for l in open(out)]
    print(f"\nrows {len(xs)}  (C {sum(x['label'] == 'CORRECT' for x in xs)}, MIS {sum(x['label'] != 'CORRECT' for x in xs)})")
    conds = [c for c in xs[0]["p"] if c != "base" and "zabl" not in c]
    print(f"{'condition':22s}  C: dp(k)  moved   |  MIS: dp(k)  moved  fixed(k==evidence)")
    summ = {}
    for c in conds:
        r = {}
        for lab in ("CORRECT", "MISATTRIBUTION"):
            v = [x for x in xs if x["label"] == lab]
            dp = [x["p"][c][x["target"] - 1] - x["p"]["base"][x["target"] - 1] for x in v]
            mv = [max(range(K), key=lambda i: x["p"][c][i]) + 1 == x["target"] for x in v]
            fx = [m and x["target"] == x["evidence"] for m, x in zip(mv, v)]
            r[lab] = {"dp": sum(dp) / len(dp), "moved": sum(mv) / len(mv), "fixed": sum(fx) / len(fx)}
        summ[c] = r
        print(f"{c:22s}  {r['CORRECT']['dp']:+.4f}  {r['CORRECT']['moved']:.3f}   |  {r['MISATTRIBUTION']['dp']:+.4f}  "
              f"{r['MISATTRIBUTION']['moved']:.3f}  {r['MISATTRIBUTION']['fixed']:.3f}")
    print(f"\n{'ablation':22s}  TV(all rows)  changed  C kept  MIS fixed")
    for c in [c for c in xs[0]["p"] if "zabl" in c]:
        tv = [0.5 * sum(abs(a_ - b_) for a_, b_ in zip(x["p"][c], x["p"]["base"])) for x in xs]
        am = lambda p: max(range(K), key=lambda i: p[i]) + 1
        ch = [am(x["p"][c]) != am(x["p"]["base"]) for x in xs]
        ck = [am(x["p"][c]) == x["evidence"] for x in xs if x["label"] == "CORRECT"]
        mf = [am(x["p"][c]) == x["evidence"] for x in xs if x["label"] != "CORRECT"]
        summ[c] = {"tv": sum(tv) / len(tv), "changed": sum(ch) / len(ch), "C_kept": sum(ck) / len(ck), "MIS_fixed": sum(mf) / len(mf)}
        print(f"{c:22s}  {summ[c]['tv']:.4f}        {summ[c]['changed']:.3f}    {summ[c]['C_kept']:.3f}   {summ[c]['MIS_fixed']:.3f}")
    json.dump(summ, open(R / "steer_compare_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()

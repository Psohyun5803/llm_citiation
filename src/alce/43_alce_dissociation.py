"""Reader / mover causal dissociation on ALCE (Llama-3.1-8B-Instruct, heads from PopQA v4 as is).

Teacher-forced on the base ALCE generations (results/alce_steer/{dataset}.*.jsonl): for each of the first
--max-cites '[' tokens of the base output, the prompt + output prefix through '[' is prefilled once
(KV cache, frozen), then the '[' step is re-run under each condition with +b on the attention logits of the
head set's last query over the key span of a RANDOM target document (uniform over the 4 non-cited docs).

Conditions: none; STEER10 / STEER6 (movers); READ5 / CITE3 (readers, toward target); nREAD5 (readers, away);
RAND10 / RAND5 (random heads with the same layer profile as STEER10 / READ5, excluding mover/reader heads).
Metrics per condition: hit = argmax digit == target, changed = argmax != unsteered argmax,
dlogp = log p(target) - log p_none(target) (softmax over the 5 digits).

  CUDA_VISIBLE_DEVICES=GPU-... venv/bin/python src/alce/43_alce_dissociation.py --dataset asqa --n 300
"""
import argparse
import importlib.util
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/alce_steer"


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def parse(names):
    return [(int(n.lstrip("-")[1:].split("H")[0]), int(n.split("H")[1]), -1 if n.startswith("-") else 1) for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["asqa", "qampari"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-cites", type=int, default=3)
    ap.add_argument("--biases", default="2,5")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    g40 = mod("g40", "src/alce/40_alce_steer_generate.py")
    p2 = mod("p2", "src/popqa_pilot/07_phase2_decision_state.py")

    s2 = json.load(open(ROOT / "results/v4/stage2_sets.json"))
    s3 = json.load(open(ROOT / "results/v4/stage3_sets.json"))
    sets = {"STEER10": parse(s2["STEER10"]), "STEER6": parse(s2["STEER6"]),
            "READ5": parse(s3["READ5"]), "CITE3": parse(s3["READ5"][:3]), "nREAD5": parse(s3["nREAD5"])}
    used = {(l, h) for v in sets.values() for l, h, _ in v}
    rng = random.Random(0)

    def rand_like(base):
        out = []
        for l, _, _ in base:
            h = rng.choice([h for h in range(32) if (l, h) not in used and (l, h, 1) not in out])
            out.append((l, h, 1))
        return out
    sets["RAND10"] = rand_like(sets["STEER10"])
    sets["RAND5"] = rand_like(sets["READ5"])
    print({k: [f"{'-' if s < 0 else ''}L{l}H{h}" for l, h, s in v] for k, v in sets.items()}, flush=True)

    from transformer_lens import HookedTransformer
    from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache as KVC
    model = HookedTransformer.from_pretrained_no_processing(p2.MODEL_ID, dtype=p2.model_dtype(), device=a.device,
                                                            n_ctx=8192)
    model.eval()
    tok = model.tokenizer
    dev = model.cfg.device
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in range(1, 6)]
    bracket = {i for i in range(len(tok)) if tok.decode([i]).strip() == "["}

    path, ppath = g40.DATA[a.dataset]
    data = json.load(open(ROOT / path))
    p = json.load(open(ROOT / ppath))
    demos = p["demos"][:2]
    key = "sample_id" if a.dataset == "asqa" else "id"
    gens = {}
    for f in sorted(OUT.glob(f"{a.dataset}.[0-9].jsonl")):
        for l in open(f):
            r = json.loads(l)
            gens[r[key]] = r["gen"]["base"]["output"]
    data = [x for x in data if x[key] in gens][: a.n]

    out_p = OUT / f"dissociation_{a.dataset}.jsonl"
    done = {json.loads(l)["qid"] for l in open(out_p)} if out_p.exists() else set()
    fo = open(out_p, "a")
    biases = [float(b) for b in a.biases.split(",")]
    t0 = time.time()
    for qi, x in enumerate(data):
        if x[key] in done:
            continue
        ids, spans = g40.build(tok, p, x, demos)
        oids = tok(gens[x[key]], add_special_tokens=False)["input_ids"]
        pos = [i for i, t in enumerate(oids) if t in bracket][: a.max_cites]
        rows = []
        for ci in pos:
            full = ids + oids[: ci + 1]
            cache = KVC.init_cache(model.cfg, dev, 1)
            model(torch.tensor([full[:-1]], device=dev), past_kv_cache=cache)
            cache.freeze()
            last = torch.tensor([[full[-1]]], device=dev)

            def run(heads=None, b=0.0, tgt=None):
                if heads is None:
                    lg = model(last, past_kv_cache=cache)
                else:
                    s0, s1 = spans[tgt - 1]
                    g = {}
                    for l, h, sg in heads:
                        g.setdefault(l, []).append((h, sg))

                    def mk(hs):
                        hi = [h for h, _ in hs]
                        sv = torch.tensor([sg for _, sg in hs], device=dev)

                        def f(sc, hook):
                            sc[0, hi, -1, s0:s1] += (b * sv).to(sc.dtype)[:, None]
                            return sc
                        return f
                    lg = model.run_with_hooks(last, past_kv_cache=cache,
                                              fwd_hooks=[(f"blocks.{l}.attn.hook_attn_scores", mk(hs)) for l, hs in g.items()])
                return torch.log_softmax(lg[0, -1, digit_ids].float(), -1).cpu().numpy()

            lp0 = run()
            c0 = int(lp0.argmax()) + 1
            tgt = rng.choice([k for k in range(1, 6) if k != c0])
            row = {"qid": x[key], "cite_idx": ci, "base_digit": c0, "target": tgt, "res": {}}
            for name, heads in sets.items():
                for b in biases:
                    lp = run(heads, b, tgt)
                    c1 = int(lp.argmax()) + 1
                    row["res"][f"{name}:b{b:g}"] = {"hit": c1 == tgt, "changed": c1 != c0,
                                                     "dlogp": float(lp[tgt - 1] - lp0[tgt - 1])}
            rows.append(row)
        fo.write(json.dumps({"qid": x[key], "rows": rows}) + "\n")
        fo.flush()
        if (qi + 1) % 25 == 0:
            print(f"  {qi + 1}/{len(data)}  {(time.time() - t0) / 60:.1f} min", flush=True)

    # summary
    recs = [r for l in open(out_p) for r in json.loads(l)["rows"]]
    summ = {"n_cites": len(recs)}
    for c in recs[0]["res"]:
        v = [r["res"][c] for r in recs]
        summ[c] = {"hit": float(np.mean([z["hit"] for z in v])), "changed": float(np.mean([z["changed"] for z in v])),
                   "dlogp": float(np.mean([z["dlogp"] for z in v]))}
        print(f"{c:14s} hit {summ[c]['hit']:.3f}  changed {summ[c]['changed']:.3f}  dlogp {summ[c]['dlogp']:+.3f}")
    json.dump(summ, open(OUT / f"dissociation_{a.dataset}_summary.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()

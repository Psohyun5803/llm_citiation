"""Regenerate answers WITH an intervention active during generation (Llama, PopQA TEST).

37_interventions.py only acts at the citation position, so it can change which source is
cited but never the answer text -> FABRICATION (answer supported by no source) cannot be
fixed there. Here the same interventions are applied while the whole answer is generated,
and the new responses are re-judged with the unchanged gpt-4o-mini judge (05b -> 05c).

Generation is identical to 04_generate_llama.py (same loader, raw prompt, left padding,
greedy, max 100 new tokens); the intervention acts only on generated positions (the last
prompt position in the prefill step, then every decoded token), never on the prompt.

Rows: TEST rows (model argmax == cited digit, as in dominance_eval) with dominance D < tau_hi
(the candidate set of 37) plus every TEST FABRICATION row (oracle detection upper bound).
A "base" condition regenerates without intervention, so intervention effects are measured
against the same regeneration, not only against the original labels.

Interventions (HF modules; equal to the TransformerLens hooks of 37):
  head  : scale head h's slice of the o_proj input (= TL hook_z) by s
  resid : add a * v_l to the output of decoder layer l (= TL hook_resid_post)

Outputs: <out-dir>/gen_<cond>.jsonl in the 04 schema (+ orig_outcome, D), resumable.
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent


def _load(name, fn):
    s = importlib.util.spec_from_file_location(name, HERE / fn)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


gen = _load("gen04", "04_generate_llama.py")
de = _load("de", "dominance_eval.py")

DEFAULT_CONDS = ["base", "amp_crit_a1", "amp_crit_a2", "amp_random0_a2",
                 "sup_fab_heads_b1", "steer_fab_mid_a1", "steer_err_mid_a1"]


def parse(s):
    l, h = s[1:].split("H")
    return int(l), int(h)


def spec_of(name, L):
    """Condition name (37 naming) -> spec."""
    if name == "base":
        return {"kind": "none"}
    p = name.split("_")
    if p[0] in ("amp", "sup"):
        val = float(p[-1][1:])
        key = "_".join(p[1:-1])
        key = {"crit": "critical", "band_early": "band_early", "band_mid": "band_mid", "band_late": "band_late"}.get(key, key)
        return {"kind": "head", "set": key, "scale": 1 + val if p[0] == "amp" else 1 - val}
    if p[0] == "steer":
        band = {"early": [L // 4], "mid": [L // 2], "late": [3 * L // 4], "all3": [L // 4, L // 2, 3 * L // 4]}[p[2]]
        return {"kind": "resid", "vec": p[1], "layers": band, "alpha": float(p[3][1:])}
    raise ValueError(name)


class Intervention:
    """Registers HF hooks; acts on the last position of every forward call (= generated positions)."""

    def __init__(self, model, sp, sets, vecs):
        self.handles = []
        if sp["kind"] == "none":
            return
        layers = model.model.layers
        cfg = model.config
        dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        if sp["kind"] == "head":
            by_layer = {}
            for l, h in map(parse, sets["sets"][sp["set"]]):
                by_layer.setdefault(l, []).append(h)
            s = float(sp["scale"])
            for l, hs in by_layer.items():
                def pre(mod, args, hs=hs):
                    x = args[0].clone()
                    for h in hs:
                        x[:, -1, h * dh:(h + 1) * dh] *= s
                    return (x,) + tuple(args[1:])
                self.handles.append(layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
        else:
            li = {int(l): i for i, l in enumerate(vecs["layers"])}
            for l in sp["layers"]:
                v = torch.tensor(vecs[f"v_{sp['vec']}"][li[l]] * sp["alpha"])

                def post(mod, args, out, v=v):
                    hs = out[0] if isinstance(out, tuple) else out
                    hs = hs.clone()
                    hs[:, -1] += v.to(hs.device, hs.dtype)
                    return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
                self.handles.append(layers[l].register_forward_hook(post))

    def remove(self):
        for h in self.handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    res = ROOT / "results/llama31_8b_fixed"
    ap.add_argument("--test-jsonl", default=str(ROOT / "data/llama_reference/llama_outcomes_v3_analysis_test.jsonl"))
    ap.add_argument("--test-npz", default=str(res / "attn_test.npz"))
    ap.add_argument("--eval-json", default=str(res / "dominance_eval.json"))
    ap.add_argument("--int-dir", default=str(res / "interventions"), help="head_sets.json + steer_vectors.npz from 37 prep")
    ap.add_argument("--out-dir", default=str(res / "regen"))
    ap.add_argument("--model-id", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--conds", nargs="+", default=DEFAULT_CONDS)
    ap.add_argument("--limit", type=int, default=0, help="smoke test only")
    a = ap.parse_args()
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)

    te, _ = de.load(a.test_npz)
    ev = json.load(open(a.eval_json))
    D = de.dominance(te, [parse(h) for h in ev["critical_heads"]])
    hi = ev["three_class"]["cuts"][1]
    m = (D < hi) | (te["outcome"] == "FABRICATION")
    keys = list(te["instance_key"][m])
    Dk = dict(zip(keys, D[m].tolist()))
    rows = {r["instance_key"]: r for r in map(json.loads, open(a.test_jsonl))}
    target = [rows[k] for k in keys]
    if a.limit:
        fab = [r for r in target if r["citation_outcome"] == "FABRICATION"][: a.limit]
        target = fab + [r for r in target if r["citation_outcome"] != "FABRICATION"][: a.limit]
    from collections import Counter
    print(f"rows: {len(target)} {dict(Counter(r['citation_outcome'] for r in target))}", flush=True)

    sets = json.load(open(Path(a.int_dir) / "head_sets.json"))
    vecs = dict(np.load(Path(a.int_dir) / "steer_vectors.npz"))
    tok, model = gen.load_model(a.model_id, a.device)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    L = model.config.num_hidden_layers

    for name in a.conds:
        out = od / f"gen_{name}.jsonl"
        done = {json.loads(l)["instance_key"] for l in open(out)} if out.exists() else set()
        todo = [r for r in target if r["instance_key"] not in done]
        if not todo:
            print(f"{name}: done", flush=True)
            continue
        iv = Intervention(model, spec_of(name, L), sets, vecs)
        t0, f = time.time(), open(out, "a")
        try:
            for b in range(0, len(todo), a.batch_size):
                batch = todo[b: b + a.batch_size]
                prompts = [gen.PROMPT_TEMPLATE.format(question=r["question"], doc1=r["sources"][0],
                                                      doc2=r["sources"][1], doc3=r["sources"][2]) for r in batch]
                enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    o = model.generate(**enc, max_new_tokens=100, do_sample=False, pad_token_id=tok.eos_token_id)
                for r, oo in zip(batch, o):
                    text = tok.decode(oo[enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
                    f.write(json.dumps({k: r[k] for k in ("instance_key", "id", "question", "answer", "difficulty",
                                                          "evidence_position", "sources", "split")}
                                       | {"generated_text": text, "cited_position": gen.find_cited_position(text),
                                          "orig_outcome": r["citation_outcome"], "D": Dk[r["instance_key"]]},
                                       ensure_ascii=False) + "\n")
                f.flush()
        finally:
            f.close()
            iv.remove()
        print(f"[{time.strftime('%H:%M:%S')}] {name}: {len(todo)} rows in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

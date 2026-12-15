"""ALCE (ASQA / QAMPARI) generation with live reader -> mover citation steering (no gold at inference).

Prompt: ALCE default prompt (official instruction, 'Document [k](Title: T): P' format, top-5 GTR docs,
2 demos), wrapped in the Llama-3.1 chat template (the setting the v4 heads were selected in).
Greedy, at most --max-new tokens, stop at the first newline (ALCE rule) or end of turn.
TransformerLens fp16, batch 1, KV cache.

At every generated '[' token (the model is about to write a citation digit) the condition decides:
  base        no intervention
  steer:<S>:<b>        ungated: mover set S gets +b on the attention logits over the key span of
                       the reader target (argmax of the CITE3 reader heads' source shares at this '[')
  gate:<S>:<b>         same, only if the v4 reader detector says MIS
                       (p_MIS >= 0.5 and p_MIS >= p_FAB; features D, comp of CITE3, trained on v4 TRAIN)
Reader heads (CITE3) and mover sets (stage2_sets.json) are taken from PopQA v4 as is (no retuning).
Only the 5 documents of the current question are candidate targets (demo documents are ignored).

One JSON line per question: generations per condition + per-citation events.

  CUDA_VISIBLE_DEVICES=GPU-... venv/bin/python src/alce/40_alce_steer_generate.py --dataset qampari \
      --shard 0 --nshards 2 --out results/alce_steer/qampari.0.jsonl
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
K = 5
DATA = {"asqa": ("data/alce_raw/ALCE-data/asqa_eval_gtr_top100.json", "data/alce_raw/asqa_default.json"),
        "qampari": ("data/alce_raw/ALCE-data/qampari_eval_gtr_top100.json", "third_party/ALCE/prompts/qampari_default.json")}


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def build(tok, p, item, demos, ndoc=K):
    def docs(ds):
        return "".join(p["doc_prompt"].format(ID=i, T=d["title"], P=d["text"]) for i, d in enumerate(ds, 1))

    parts = [p["demo_prompt"].format(INST=p["instruction"], Q=d["question"], D=docs(d["docs"][:ndoc]), A=d["answer"])
             for d in demos]
    cur_docs = item["docs"][:ndoc]
    D = docs(cur_docs)
    parts.append(p["demo_prompt"].format(INST=p["instruction"], Q=item["question"], D=D, A="").rstrip())
    user = p["demo_sep"].join(parts)
    text = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
    base = text.find(user) + user.rfind(D)
    cspans, c = [], base
    for i, d in enumerate(cur_docs, 1):
        s = p["doc_prompt"].format(ID=i, T=d["title"], P=d["text"])
        cspans.append((c, c + len(s)))
        c += len(s)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    off = enc["offset_mapping"]
    spans = []
    for cs, ce in cspans:
        idx = [i for i, (a, b) in enumerate(off) if a >= cs and b <= ce and b > a]
        spans.append((idx[0], idx[-1] + 1))
    return enc["input_ids"], spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATA), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conds", default="base,steer:STEER10:2,gate:STEER6:5")
    ap.add_argument("--shot", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.set_grad_enabled(False)

    # ---- v4 reader detector (heads_cite: D, comp of CITE3 at ' [')
    off = mod("off", "src/popqa_v4/08_intervene_offline.py")
    READ = off.HEADS["cite"]
    dc = off.load("cite")
    S = off.share(dc, READ)
    cited = dc["cited"]
    Dv = np.take_along_axis(S, (cited - 1)[:, None], 1)[:, 0]
    Sn = S.copy()
    np.put_along_axis(Sn, (cited - 1)[:, None], -1, 1)
    X = np.stack([Dv, Sn.max(1)], 1)
    tr = dc["split"] == "train"
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(class_weight="balanced", max_iter=3000).fit(sc.transform(X[tr]), dc["label"][tr])
    ci = {c: i for i, c in enumerate(clf.classes_)}
    movers = {k: [tuple(int(x) for x in n[1:].split("H")) for n in v]
              for k, v in json.load(open(ROOT / "results/v4/stage2_sets.json")).items()}

    from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache as KVC
    from transformer_lens import HookedTransformer
    p2 = mod("p2", "src/popqa_pilot/07_phase2_decision_state.py")
    # TL's default n_ctx for Llama-3.1 is 2048; ALCE prompts (2 demos + 5 docs) are ~2.9k tokens
    model = HookedTransformer.from_pretrained_no_processing(p2.MODEL_ID, dtype=p2.model_dtype(), device=a.device,
                                                            n_ctx=8192)
    model.eval()
    tok = model.tokenizer
    dev = model.cfg.device
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in range(1, K + 1)]
    bracket = {i for i in range(len(tok)) if tok.decode([i]).strip() == "["}
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")}
    print("bracket tokens", sorted(bracket), "digits", digit_ids, flush=True)

    conds = []
    for c in a.conds.split(","):
        f = c.split(":")
        conds.append((c, None) if f[0] == "base" else (c, (f[0], movers[f[1]], float(f[2]))))

    def by_layer(heads):
        g = {}
        for l, h in heads:
            g.setdefault(l, []).append(h)
        return g

    read_layers = by_layer(READ)

    def step_with_policy(inp, cache, spans, spec):
        """'[' step: read the reader heads, decide, run the (possibly steered) step that commits to the cache."""
        cap = {}

        def mk_cap(l, hs):
            def f(pat, hook):
                cap[l] = pat[0, hs, -1].float()
                return pat
            return f
        cache.freeze()
        lg0 = model.run_with_hooks(inp, past_kv_cache=cache,
                                   fwd_hooks=[(f"blocks.{l}.attn.hook_pattern", mk_cap(l, hs)) for l, hs in read_layers.items()])
        cache.unfreeze()
        raw = np.zeros((len(READ), K))
        j = 0
        for l, hs in read_layers.items():
            for r in range(len(hs)):
                for k, (s0, s1) in enumerate(spans):
                    raw[j, k] = cap[l][r, s0:s1].sum().item()
                j += 1
        P = raw / np.maximum(raw.sum(-1, keepdims=True), 1e-8)
        Sx = P.mean(0)
        c0 = int(torch.argmax(lg0[0, -1, digit_ids]).item()) + 1
        tgt = int(Sx.argmax()) + 1
        oth = Sx.copy()
        oth[c0 - 1] = -1
        pr = clf.predict_proba(sc.transform([[Sx[c0 - 1], oth.max()]]))[0]
        pm, pf = float(pr[ci["MISATTRIBUTION"]]), float(pr[ci["FABRICATION"]])
        kind, heads, b = spec
        do = kind == "steer" or (pm >= 0.5 and pm >= pf)
        if do:
            s0, s1 = spans[tgt - 1]

            def mk(hs):
                def f(sc_, hook):
                    sc_[0, hs, -1, s0:s1] += b
                    return sc_
                return f
            lg = model.run_with_hooks(inp, past_kv_cache=cache,
                                      fwd_hooks=[(f"blocks.{l}.attn.hook_attn_scores", mk(hs)) for l, hs in by_layer(heads).items()])
        else:
            lg = model(inp, past_kv_cache=cache)
        c1 = int(torch.argmax(lg[0, -1, digit_ids]).item()) + 1
        ev = {"base_digit": c0, "target": tgt, "p_mis": round(pm, 4), "p_fab": round(pf, 4), "steered": bool(do),
              "new_digit": c1, "share": [round(float(x), 4) for x in Sx]}
        return lg, ev

    def generate(ids, spans, spec):
        cache = KVC.init_cache(model.cfg, dev, 1)
        lg = model(torch.tensor([ids], device=dev), past_kv_cache=cache)
        out, events = [], []
        for _ in range(a.max_new):
            nxt = int(lg[0, -1].argmax().item())
            if nxt in stop:
                break
            out.append(nxt)
            if "\n" in tok.decode([nxt]):
                break
            inp = torch.tensor([[nxt]], device=dev)
            if spec is not None and nxt in bracket:
                lg, ev = step_with_policy(inp, cache, spans, spec)
                ev["tok_idx"] = len(out)
                events.append(ev)
            else:
                lg = model(inp, past_kv_cache=cache)
        text = tok.decode(out).split("\n")[0].strip()
        return text, events

    path, ppath = DATA[a.dataset]
    data = json.load(open(ROOT / path))
    p = json.load(open(ROOT / ppath))
    demos = p["demos"][: a.shot]
    if a.limit:
        data = data[: a.limit]
    data = [x for i, x in enumerate(data) if i % a.nshards == a.shard]
    key = "sample_id" if a.dataset == "asqa" else "id"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)[key] for l in open(out)} if out.exists() else set()
    f = open(out, "a")
    t0, n = time.time(), 0
    for x in data:
        if x[key] in done:
            continue
        ids, spans = build(tok, p, x, demos)
        rec = {k: v for k, v in x.items() if k != "docs"}
        rec["docs"] = [{"title": d["title"], "text": d["text"]} for d in x["docs"][:K]]
        rec["n_prompt_tok"] = len(ids)
        rec["gen"] = {}
        for name, spec in conds:
            text, events = generate(ids, spans, spec)
            rec["gen"][name] = {"output": text, "events": events}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        n += 1
        if n % 10 == 0:
            print(f"  {n}/{len(data) - len(done)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

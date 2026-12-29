"""HotpotQA distractor, multi-citation: cite EVERY supporting source; steering during real generation.

Data: the 4,453 questions of 44_litm_steer.load_hotpot (10 paragraphs, 2 supporting; the answer string is in
exactly one of them = evidence, the other = bridge). Prompt: the v4 chat prompt with the instruction asking for
all supporting sources, e.g. [2][5]. Llama-3.1-8B-Instruct, greedy, PopQA v4 heads unchanged.

Each condition is a real greedy generation (unlike 44, which swaps one digit on a frozen cache). Every condition
shares the base answer up to its first bracket token (' [', '[', ']['), after which the next token is a source
number. At that FIRST citation only:
  1. reader shares (CITE3, frozen cache) -> reader target = the most-attended source
  2. the condition's steering on the mover heads, +b on the target span; this steered step is COMMITTED,
     so everything after it (whether and which further sources are cited, any more text) is the model's own
     continuation from the steered state. Later citations are not steered (their reader shares are recorded).
Conditions
  base                 no intervention (token-by-token generation)
  replay:STEER10:0     no intervention, but the same path as the steered conditions (prompt + base prefix in one
                       pass): measures fp16 path noise; steered conditions should be compared with replay
  steer:STEER10:<b>    target = reader target (no gold)
  oracle:STEER10:5     target = the evidence source: upper bound
  rand:STEER10:5       target = a random source other than the base's first citation (hit = first citation)
Baseline without steering (computed from base): rewrite = replace the base's first citation by the reader target
at that step (post hoc; the rest of the text, including later citations, unchanged).

Metrics per response (answered-correct rows): evidence cited, both supporting cited, support precision
(share of cited sources that are supporting), number of citations, distractor cited.

  CUDA_VISIBLE_DEVICES=3 venv/bin/python src/alce/46_hotpot_multicite.py --limit 1500
  venv/bin/python src/alce/46_hotpot_multicite.py --summary
"""
import argparse
import importlib.util
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / os.environ.get("HOTPOT_OUT", "results/hotpot_multicite")
R = ROOT / os.environ.get("V4_RES", "results/v4")
NDOC = int(os.environ.get("HOTPOT_NDOC", "10"))   # 9 for models that write 10 as two digit tokens
sys.path.insert(0, str(ROOT / "src/popqa_v4"))
import common as cm  # noqa: E402

MULTI_INSTR = ("Answer the question in one sentence using the provided sources. "
               "Cite every source that supports your answer by writing each number in brackets, "
               "e.g. [2][5], at the end of the sentence.")
CONDS = "replay:STEER10:0,steer:STEER10:2,steer:STEER10:5,oracle:STEER10:5,rand:STEER10:5"
CIT_LIST_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def cited_list(text):
    out = []
    for m in CIT_LIST_RE.finditer(text):
        out += [int(x) for x in re.split(r"\s*,\s*", m.group(1))]
    return out


def score(text, inst, lit):
    m = re.search(r"\[\d", text)
    ans = text[: m.start()] if m else text
    correct = cm.has_alias(ans, inst["aliases"]) or lit.token_recall(ans, inst["aliases"][0]) >= 0.5
    cl = cited_list(text)
    S = set(k for k in cl if 1 <= k <= len(inst["sources"]))
    sup = set(inst["support_positions"])
    return {"answer": ans.strip(), "answer_correct": bool(correct), "cited": cl,
            "evidence_cited": inst["evidence_position"] in S, "both_cited": sup <= S,
            "distractor_cited": bool(S - sup), "n_cited": len(S),
            "support_precision": (len(S & sup) / len(S)) if S else None}


def run(a):
    import torch
    torch.set_grad_enabled(False)
    lit = mod("lit", "src/alce/44_litm_steer.py")
    off = mod("off", "src/popqa_v4/08_intervene_offline.py")
    READ = off.HEADS["cite"]
    sets = {k: [tuple(int(x) for x in n[1:].split("H")) for n in v]
            for k, v in json.load(open(R / "stage2_sets.json")).items()}
    nec = mod("nec", "src/popqa_v4/19_mover_necessity.py")

    from transformer_lens import HookedTransformer
    from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache as KVC
    p2 = mod("p2", "src/popqa_pilot/07_phase2_decision_state.py")
    import transformer_lens.loading_from_pretrained as _lp   # e.g. Mistral-7B-Instruct-v0.3 is not listed by name
    if p2.MODEL_ID not in _lp.OFFICIAL_MODEL_NAMES:
        _lp.OFFICIAL_MODEL_NAMES.append(p2.MODEL_ID)
        _lp.MODEL_ALIASES[p2.MODEL_ID] = []
    model = HookedTransformer.from_pretrained_no_processing(p2.MODEL_ID, dtype=p2.model_dtype(), device=a.device,
                                                            n_ctx=8192)
    model.eval()
    hs = nec.head_sets(model.cfg.n_layers, model.cfg.n_heads)
    sets.update({"READ5": hs["READ5"], "RANDM_0": hs["RANDM_0"]})
    conds = [(c, c.split(":")[0], sets[c.split(":")[1]], float(c.split(":")[2])) for c in a.conds.split(",")]
    tok = model.tokenizer
    dev = model.cfg.device
    bracket = {i for i in range(len(tok)) if tok.decode([i]).strip() in ("[", "][")}
    stop = {tok.eos_token_id} | {tok.convert_tokens_to_ids(t) for t in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<end_of_turn>")
                                 if t in tok.get_vocab()}
    K = NDOC
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[-1] for k in range(1, K + 1)]
    assert all(tok.decode([d]).strip() == str(k) for k, d in enumerate(digit_ids, 1))
    cm.INSTR = MULTI_INSTR   # build_prompt reads the module-level instruction

    def by_layer(heads):
        g = {}
        for l, h in heads:
            g.setdefault(l, []).append(h)
        return g
    read_layers = by_layer(READ)

    def reader_shares(inp, cache, spans):
        cap = {}

        def mk(l, hs):
            def fn(pat, hook):
                cap[l] = pat[0, hs, -1].float()
                return pat
            return fn
        cache.freeze()
        model.run_with_hooks(inp, past_kv_cache=cache, fwd_hooks=[
            (f"blocks.{l}.attn.hook_pattern", mk(l, hs)) for l, hs in read_layers.items()])
        cache.unfreeze()
        raw = np.zeros((len(READ), K))
        j = 0
        for l, hs in read_layers.items():
            for r in range(len(hs)):
                for k in range(1, K + 1):
                    s0, s1 = spans[k]
                    raw[j, k - 1] = cap[l][r, s0:s1].sum().item()
                j += 1
        return (raw / np.maximum(raw.sum(-1, keepdims=True), 1e-8)).mean(0)

    def generate(ids, spans, inst, cond, prefix=None, first_bracket=None, base_d0=None):
        """greedy generation. cond = None (base) or (name, kind, heads, b): steering on the FIRST citation only,
        committed, then free generation. With prefix (the base tokens before the first bracket, identical for every
        condition), the prompt + prefix is run in one pass and the bracket token is forced next."""
        cache = KVC.init_cache(model.cfg, dev, 1)
        lg = model(torch.tensor([ids + (prefix or [])], device=dev), past_kv_cache=cache)
        gen, events = list(prefix or []), []
        forced = [first_bracket] if first_bracket is not None else []
        for _ in range(a.max_new - len(gen)):
            nxt = forced.pop(0) if forced else int(lg[0, -1].argmax().item())
            if nxt in stop:
                break
            gen.append(nxt)
            inp = torch.tensor([[nxt]], device=dev)
            if nxt in bracket and len(events) < 6:
                Sx = reader_shares(inp, cache, spans)
                rtgt = int(Sx.argmax()) + 1
                ev = {"tok_idx": len(gen), "share": [round(float(x), 4) for x in Sx], "reader_target": rtgt}
                hooks = []
                if cond is not None and not events and cond[1] != "replay":
                    name, kind, heads, b = cond
                    if kind == "oracle":
                        t = inst["evidence_position"]
                    elif kind == "rand":
                        t = random.Random(f"{inst['instance_key']}:rand").choice([k for k in range(1, K + 1) if k != base_d0])
                    else:
                        t = rtgt
                    ev["target"] = t
                    s0, s1 = spans[t]

                    def mk(hs):
                        def fn(sc_, hook):
                            sc_[0, hs, -1, s0:s1] += b
                            return sc_
                        return fn
                    hooks = [(f"blocks.{l}.attn.hook_attn_scores", mk(hs)) for l, hs in by_layer(heads).items()]
                lg = model.run_with_hooks(inp, past_kv_cache=cache, fwd_hooks=hooks)   # committed step
                top = int(lg[0, -1].argmax().item())
                ev["digit_top10"] = int(torch.argmax(lg[0, -1, digit_ids]).item()) + 1
                ev["next"] = digit_ids.index(top) + 1 if top in digit_ids else None
                events.append(ev)
                continue
            lg = model(inp, past_kv_cache=cache)
        return tok.decode(gen).strip(), events, gen

    lit_insts = lit.load_hotpot(NDOC)[: a.limit]
    insts = [x for i, x in enumerate(lit_insts) if i % a.nshards == a.shard]
    OUT.mkdir(parents=True, exist_ok=True)
    out_p = OUT / f"hotpot_multi.{a.shard}.jsonl"
    done = cm.done_keys(out_p)
    f = open(out_p, "a")
    t0, n = time.time(), 0
    for inst in insts:
        if inst["instance_key"] in done:
            continue
        ids, spans = cm.build_prompt(tok, inst, "chat")
        rec = {"instance_key": inst["instance_key"], "evidence_position": inst["evidence_position"],
               "support_positions": inst["support_positions"], "type": inst["type"], "resp": {}}
        text, events, gen = generate(ids, spans, inst, None)
        rec["resp"]["base"] = {"text": text, "events": events, **score(text, inst, lit)}
        # post-hoc rewrite baseline: the first citation -> the reader target at that step (text otherwise unchanged)
        rw = text
        if events:
            rw = re.sub(r"(?<=\[)\d+", str(events[0]["reader_target"]), text, count=1)
        rec["resp"]["rewrite"] = {"text": rw, **score(rw, inst, lit)}
        jb = next((i for i, t in enumerate(gen) if t in bracket), None)
        base_d0 = events[0]["next"] if events else None
        for c in conds:
            if jb is None:   # no citation: nothing to steer
                rec["resp"][c[0]] = {**rec["resp"]["base"], "events": []}
                continue
            t2, ev2, _ = generate(ids, spans, inst, c, prefix=gen[:jb], first_bracket=gen[jb], base_d0=base_d0)
            rec["resp"][c[0]] = {"text": t2, "events": ev2, **score(t2, inst, lit)}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1
        if n % 20 == 0:
            f.flush()
            print(f"  {n}/{len(insts) - len(done)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    f.close()
    print("done", flush=True)


def summary():
    recs = [json.loads(l) for p in sorted(OUT.glob("hotpot_multi.*.jsonl")) for l in open(p)]
    names = list(recs[0]["resp"])
    res = {"n": len(recs)}
    base_ok = np.array([r["resp"]["base"]["answer_correct"] for r in recs])
    print(f"n {len(recs)}  base answer correct {base_ok.mean():.3f}")
    print(f"{'condition':20s} ans_ok  ans_changed  ev_cited  both_cited  distractor  sup_prec  n_cit   (on base-correct rows)")
    for c in names:
        R = [r["resp"][c] for r in recs]
        ok = np.array([x["answer_correct"] for x in R])
        sel = [x for x, b in zip(R, base_ok) if b]
        changed = np.mean([x["answer"] != r["resp"]["base"]["answer"] for x, r in zip(R, recs)])
        sp = [x["support_precision"] for x in sel if x["support_precision"] is not None]
        o = {"answer_correct": float(ok.mean()), "answer_changed": float(changed),
             "evidence_cited": float(np.mean([x["evidence_cited"] for x in sel])),
             "both_cited": float(np.mean([x["both_cited"] for x in sel])),
             "distractor_cited": float(np.mean([x["distractor_cited"] for x in sel])),
             "support_precision": float(np.mean(sp)) if sp else None,
             "n_cited": float(np.mean([x["n_cited"] for x in sel]))}
        if c.startswith("rand:"):
            ev = [e for r in recs for e in r["resp"][c].get("events", []) if "target" in e]
            o["rand_hit_per_event"] = float(np.mean([e["next"] == e["target"] for e in ev])) if ev else None
        res[c] = o
        print(f"{c:20s} {o['answer_correct']:.3f}  {o['answer_changed']:.3f}        {o['evidence_cited']:.3f}     "
              f"{o['both_cited']:.3f}       {o['distractor_cited']:.3f}       {o['support_precision'] or float('nan'):.3f}     "
              f"{o['n_cited']:.2f}" + (f"   rand hit {o['rand_hit_per_event']:.3f}" if "rand_hit_per_event" in o else ""))
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default=CONDS)
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else run(a)

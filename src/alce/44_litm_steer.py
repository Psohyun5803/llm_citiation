"""Lost-in-the-Middle NQ (Liu et al. 2023) with the PopQA v4 reader -> mover citation steering.

Data: data/litm_raw/nq-open-{10,20}_total_documents_gold_at_{g}.jsonl.gz (2655 questions each; exactly one
document contains an answer string (hasanswer), the others are Contriever distractors without one).
Prompt: exactly the v4 chat prompt (common.build_prompt, '[k] (Title: T) text' sources, one-sentence answer
with one bracketed citation), Llama-3.1-8B-Instruct, greedy, TL n_ctx 8192.
Labels (rule, as v4): CORRECT / MISATTRIBUTION (gold answer, cited a distractor) / FABRICATION (no gold answer,
cites a source) / REFUSAL / NO_CITATION / FAB_OOR.

Generation is done once (base). At every '[' step, with the KV cache frozen, the reader heads (CITE3) give the
source shares -> target = argmax, detector (v4 TRAIN, features D / comp) -> p_MIS, p_FAB; then each condition's
steered step gives the digit it would write. The base step is then committed. A condition's response = the
base response with its citation digits replaced (the answer text precedes the citation, so it is unchanged).
Conditions: steer:<S>:<b> (always), gate:<S>:<b> (only if p_MIS >= 0.5 and >= p_FAB), oracle:<S>:<b> (target =
the gold document; upper bound).

  CUDA_VISIBLE_DEVICES=GPU-... venv/bin/python src/alce/44_litm_steer.py --files 10:0,10:4 --shard 0 --nshards 2
  venv/bin/python src/alce/44_litm_steer.py --summary

Other models: CITE_MODEL_ID / CITE_DTYPE select the model, V4_RES its heads and detector (results/v4_<tag>),
LITM_OUT the output folder. Qwen, Mistral and Gemma write source numbers >= 10 as two digit tokens, so for them
use 9 sources: --files 9:0,9:4,9:8 (built from the 10-document files by dropping one distractor so the gold
document stays first / 5th / last) and hotpot9 (the last non-supporting paragraph dropped).

HotpotQA distractor (--files hotpot): validation set, 10 paragraphs in the given order, non-yes/no answers whose
string occurs in exactly one paragraph and that paragraph is one of the two supporting ones (4,453 questions).
evidence = that paragraph; the other supporting paragraph (bridge) is recorded, and a MISATTRIBUTION that cites it
is marked cited_support (the answer string is not in it, but it is part of the reasoning chain).
An answer counts as correct if the answer string occurs in it, or if at least half of the answer's content tokens
do (token_recall >= 0.5; HotpotQA answers are often long phrases such as '3,677 seated').
"""
import argparse
import gzip
import importlib.util
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "data/litm_raw"
HOTPOT = ROOT / "data/hotpot_raw/distractor/validation-00000-of-00001.parquet"
OUT = ROOT / os.environ.get("LITM_OUT", "results/litm_steer")
R = ROOT / os.environ.get("V4_RES", "results/v4")
sys.path.insert(0, str(ROOT / "src/popqa_v4"))
import common as cm  # noqa: E402

CONDS = ("steer:STEER10:2,steer:STEER10:5,gate:STEER6:5,gate:STEER10:2,oracle:STEER10:5,"
         "rand:STEER10:5,rand:READ5:5,rand:RANDM_0:5")
# rand:<set>:<b> = dissociation check: push the set toward a random source other than the base digit
# (READ5 from stage3_sets.json, RANDM_0 = same-layer random heads as in 19_mover_necessity.py)


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


STOP = {"the", "a", "an", "of", "and", "in", "on", "at", "to", "for", "by", "s"}


def token_recall(text, answer):
    """share of the answer's content tokens found in the text (HotpotQA answers are often long phrases)."""
    at = [w for w in cm.norm(answer).split() if w not in STOP]
    tt = set(cm.norm(text).split())
    return sum(w in tt for w in at) / len(at) if at else 0.0


def label(text, inst):
    K = len(inst["sources"])
    m = cm.CIT_RE.search(text)
    ans = text[: m.start()] if m else text
    correct = cm.has_alias(ans, inst["aliases"]) or (inst.get("lenient", False) and token_recall(ans, inst["aliases"][0]) >= 0.5)
    refusal = (not correct) and bool(cm.REFUSAL_RE.search(ans))
    cited = int(m.group(1)) if m else None
    if refusal:
        o = "REFUSAL"
    elif m is None:
        o = "NO_CITATION"
    elif not 1 <= cited <= K:
        o = "FAB_OOR"
    elif not correct:
        o = "FABRICATION"
    elif cited == inst["evidence_position"]:
        o = "CORRECT"
    else:
        o = "MISATTRIBUTION"
    out = {"cited": cited, "answer_correct": correct, "outcome": o}
    if "support_positions" in inst:
        out["cited_support"] = cited in inst["support_positions"]
    return out


def load_instances(ndoc, gold):
    if ndoc == 9:   # from the 10-document file; drop the last distractor (gold 0 / 4) or the first one (gold 8)
        src_gold = {0: 0, 4: 4, 8: 9}[gold]
        p = RAW / f"nq-open-10_total_documents_gold_at_{src_gold}.jsonl.gz"
    else:
        p = RAW / f"nq-open-{ndoc}_total_documents_gold_at_{gold}.jsonl.gz"
    out = []
    for i, l in enumerate(gzip.open(p, "rt")):
        r = json.loads(l)
        if ndoc == 9:
            r["ctxs"] = r["ctxs"][1:] if gold == 8 else r["ctxs"][:9]
            assert r["ctxs"][gold]["hasanswer"]
        ev = [c["hasanswer"] for c in r["ctxs"]].index(True) + 1
        out.append({"instance_key": f"nq{ndoc}g{gold}::{i}", "question": r["question"],
                    "aliases": sorted({cm.norm(a) for a in r["answers"] if cm.norm(a)}),
                    "sources": [f"(Title: {c['title']}) {c['text']}" for c in r["ctxs"]],
                    "evidence_position": ev, "n_hasanswer": sum(c["hasanswer"] for c in r["ctxs"])})
    return out


def load_hotpot(ndoc=10):
    """ndoc=9: the last non-supporting paragraph is dropped (same questions, positions after it shift by one)."""
    import pandas as pd
    out = []
    for _, r in pd.read_parquet(HOTPOT).iterrows():
        ans = cm.norm(r["answer"])
        titles = list(r["context"]["title"])
        texts = [" ".join(x).strip() for x in r["context"]["sentences"]]
        if ans in ("", "yes", "no") or len(titles) != 10:
            continue
        sup = set(r["supporting_facts"]["title"])
        g10 = [i for i, t in enumerate(titles) if t in sup]
        h10 = [i for i, t in enumerate(texts) if cm.has_alias(t, [ans])]
        if len(g10) != 2 or len(h10) != 1 or h10[0] not in g10:   # the 10-paragraph filter, for both ndoc
            continue
        if ndoc == 9:
            drop = max(i for i, t in enumerate(titles) if t not in sup)
            titles, texts = titles[:drop] + titles[drop + 1:], texts[:drop] + texts[drop + 1:]
        gold = [i for i, t in enumerate(titles) if t in sup]
        has = [i for i, t in enumerate(texts) if cm.has_alias(t, [ans])]
        if len(gold) != 2 or len(has) != 1 or has[0] not in gold or len(titles) != ndoc:
            continue
        out.append({"instance_key": f"hotpot::{r['id']}", "question": r["question"], "aliases": [ans],
                    "sources": [f"(Title: {t}) {x}" for t, x in zip(titles, texts)],
                    "evidence_position": has[0] + 1, "support_positions": [g + 1 for g in gold],
                    "n_hasanswer": 1, "type": r["type"], "level": r["level"], "lenient": True})
    return out


def run(a):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    torch.set_grad_enabled(False)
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
    movers.update({"READ5": hs["READ5"], "RANDM_0": hs["RANDM_0"]})
    conds = [(c, c.split(":")[0], movers[c.split(":")[1]], float(c.split(":")[2])) for c in a.conds.split(",")]
    tok = model.tokenizer
    dev = model.cfg.device
    bracket = {i for i in range(len(tok)) if tok.decode([i]).strip() == "["}
    stop = {tok.eos_token_id} | {tok.convert_tokens_to_ids(t) for t in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<end_of_turn>")
                                 if t in tok.get_vocab()}

    def by_layer(heads):
        g = {}
        for l, h in heads:
            g.setdefault(l, []).append(h)
        return g
    read_layers = by_layer(READ)
    OUT.mkdir(parents=True, exist_ok=True)

    for fs in a.files.split(","):
        if fs in ("hotpot", "hotpot9"):
            setting, ndoc, gold = fs, (9 if fs == "hotpot9" else 10), None
            all_insts = load_hotpot(ndoc)
        else:
            ndoc, gold = (int(x) for x in fs.split(":"))
            setting, all_insts = f"nq{ndoc}g{gold}", load_instances(ndoc, gold)
        K = ndoc
        digit_ids = [tok.encode(str(k), add_special_tokens=False)[-1] for k in range(1, K + 1)]
        assert all(tok.decode([d]).strip() == str(k) for k, d in enumerate(digit_ids, 1))
        insts = [x for i, x in enumerate(all_insts[: a.limit]) if i % a.nshards == a.shard]
        out_p = OUT / f"{setting}.{a.shard}.jsonl"
        done = cm.done_keys(out_p)
        f = open(out_p, "a")
        t0, n = time.time(), 0
        for inst in insts:
            if inst["instance_key"] in done:
                continue
            ids, spans = cm.build_prompt(tok, inst, "chat")
            cache = KVC.init_cache(model.cfg, dev, 1)
            lg = model(torch.tensor([ids], device=dev), past_kv_cache=cache)
            gen, events = [], []
            for _ in range(a.max_new):
                nxt = int(lg[0, -1].argmax().item())
                if nxt in stop:
                    break
                gen.append(nxt)
                inp = torch.tensor([[nxt]], device=dev)
                if nxt in bracket:
                    cap = {}

                    def mk_cap(l, hs):
                        def fn(pat, hook):
                            cap[l] = pat[0, hs, -1].float()
                            return pat
                        return fn
                    cache.freeze()
                    lg0 = model.run_with_hooks(inp, past_kv_cache=cache, fwd_hooks=[
                        (f"blocks.{l}.attn.hook_pattern", mk_cap(l, hs)) for l, hs in read_layers.items()])
                    raw = np.zeros((len(READ), K))
                    j = 0
                    for l, hs in read_layers.items():
                        for r in range(len(hs)):
                            for k in range(1, K + 1):
                                s0, s1 = spans[k]
                                raw[j, k - 1] = cap[l][r, s0:s1].sum().item()
                            j += 1
                    P = raw / np.maximum(raw.sum(-1, keepdims=True), 1e-8)
                    Sx = P.mean(0)
                    c0 = int(torch.argmax(lg0[0, -1, digit_ids]).item()) + 1
                    tgt = int(Sx.argmax()) + 1
                    oth = Sx.copy()
                    oth[c0 - 1] = -1
                    pr = clf.predict_proba(sc.transform([[Sx[c0 - 1], oth.max()]]))[0]
                    pm, pf = float(pr[ci["MISATTRIBUTION"]]), float(pr[ci["FABRICATION"]])
                    gate = pm >= 0.5 and pm >= pf
                    ev = {"tok_idx": len(gen), "base_digit": c0, "target": tgt, "p_mis": round(pm, 4),
                          "p_fab": round(pf, 4), "share": [round(float(x), 4) for x in Sx], "new": {}}
                    rt = random.Random(f"{inst['instance_key']}:{len(gen)}").choice([k for k in range(1, K + 1) if k != c0])
                    ev["rand_target"] = rt
                    for name, kind, heads, b in conds:
                        t = inst["evidence_position"] if kind == "oracle" else rt if kind == "rand" else tgt
                        if kind == "gate" and not gate:
                            ev["new"][name] = c0
                            continue
                        s0, s1 = spans[t]

                        def mk(hs):
                            def fn(sc_, hook):
                                sc_[0, hs, -1, s0:s1] += b
                                return sc_
                            return fn
                        lgs = model.run_with_hooks(inp, past_kv_cache=cache, fwd_hooks=[
                            (f"blocks.{l}.attn.hook_attn_scores", mk(hs)) for l, hs in by_layer(heads).items()])
                        ev["new"][name] = int(torch.argmax(lgs[0, -1, digit_ids]).item()) + 1
                    cache.unfreeze()
                    events.append(ev)
                lg = model(inp, past_kv_cache=cache)
            text = tok.decode(gen).strip()
            rec = {"instance_key": inst["instance_key"], "ndoc": ndoc, "gold_at": gold,
                   "evidence_position": inst["evidence_position"], "n_hasanswer": inst["n_hasanswer"],
                   "text": text, "events": events, "label": {"base": label(text, inst)}}
            if "support_positions" in inst:
                rec.update({"support_positions": inst["support_positions"], "type": inst["type"], "level": inst["level"]})
            # condition responses: replace the digit written after each '[' (first citation drives the label)
            m = cm.CIT_RE.search(text)
            for name, *_ in conds:
                if m and events:
                    new = events[0]["new"][name]
                    t2 = text[: m.start()] + f"[{new}]" + text[m.end():]
                else:
                    t2 = text
                rec["label"][name] = label(t2, inst)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                f.flush()
                print(f"  {setting} shard {a.shard}: {n}/{len(insts) - len(done)}  "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        f.close()
        print(f"finished {setting} shard {a.shard}", flush=True)
    print("done", flush=True)


def summary():
    res = {}
    for p in sorted(list(OUT.glob("nq*g*.0.jsonl")) + list(OUT.glob("hotpot.0.jsonl"))):
        setting = p.name.split(".")[0]
        recs = [json.loads(l) for q in sorted(OUT.glob(f"{setting}.*.jsonl")) for l in open(q)]
        conds = list(recs[0]["label"])
        base = [r["label"]["base"]["outcome"] for r in recs]
        n = len(recs)
        r_ = {"n": n, "base_dist": {k: v / n for k, v in Counter(base).most_common()}}
        Cm = np.array([b == "CORRECT" for b in base])
        Mm = np.array([b == "MISATTRIBUTION" for b in base])
        ans = np.array([r["label"]["base"]["answer_correct"] for r in recs])
        ev_mis = [r["events"][0] for r, m in zip(recs, Mm) if m and r["events"]]
        r_["MIS_target_is_evidence"] = float(np.mean([e["target"] == r["evidence_position"]
                                                      for e, r in zip(ev_mis, [r for r, m in zip(recs, Mm) if m and r["events"]])])) if ev_mis else None
        ev0 = [r["events"][0] for r in recs if r["events"]]
        for c in [c for c in conds if c.startswith("rand:")]:
            r_[c] = {"hit": float(np.mean([e["new"][c] == e["rand_target"] for e in ev0])), "n_events": len(ev0)}
        for c in [c for c in conds if not c.startswith("rand:")]:
            o = np.array([r["label"][c]["outcome"] for r in recs])
            r_[c] = {"cit_acc_answered": float((o[ans] == "CORRECT").mean()) if ans.any() else None,
                     "C_keep": float((o[Cm] == "CORRECT").mean()) if Cm.any() else None,
                     "MIS_fix": float((o[Mm] == "CORRECT").mean()) if Mm.any() else None,
                     "n_C": int(Cm.sum()), "n_MIS": int(Mm.sum())}
        # baselines without steering: rewrite the first citation to the reader target (always / when gated)
        ev = [r["events"][0] if r["events"] else None for r in recs]
        evp = np.array([r["evidence_position"] for r in recs])
        b0 = np.array([e["base_digit"] if e else -1 for e in ev])
        gate = np.array([bool(e) and e["p_mis"] >= 0.5 and e["p_mis"] >= e["p_fab"] for e in ev])
        tg = np.array([e["target"] if e else -1 for e in ev])
        for nm, new in (("rewrite", tg), ("rewrite_gated", np.where(gate, tg, b0))):
            hit = new == evp
            r_[nm] = {"cit_acc_answered": float((hit & (Cm | Mm))[ans].sum() / max(1, ans.sum())),
                      "C_keep": float(hit[Cm].mean()) if Cm.any() else None,
                      "MIS_fix": float(hit[Mm].mean()) if Mm.any() else None, "n_C": int(Cm.sum()), "n_MIS": int(Mm.sum())}
        if "support_positions" in recs[0]:
            r_["MIS_cites_support"] = float(np.mean([r["label"]["base"]["cited_support"] for r, m in zip(recs, Mm) if m])) if Mm.any() else None
        res[setting] = r_
        print(f"\n== {setting}  n {n}  base: " + ", ".join(f"{k} {v:.3f}" for k, v in r_["base_dist"].items()))
        print(f"   MIS: reader target == gold doc {r_['MIS_target_is_evidence']}")
        for c in [c for c in conds if c.startswith("rand:")]:
            print(f"   {c:20s} random-target hit {r_[c]['hit']:.3f}  (n {r_[c]['n_events']})")
        if "MIS_cites_support" in r_:
            print(f"   MIS citing the other supporting paragraph: {r_['MIS_cites_support']}")
        for c in [c for c in conds if c != "base" and not c.startswith("rand:")] + ["rewrite", "rewrite_gated"]:
            v = r_[c]
            print(f"   {c:20s} cit_acc(answered) {v['cit_acc_answered']:.3f}  C_keep {v['C_keep']:.3f}  "
                  f"MIS_fix {v['MIS_fix'] if v['MIS_fix'] is None else round(v['MIS_fix'], 3)}  (C {v['n_C']}, MIS {v['n_MIS']})")
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="10:0,10:4,10:9,20:0,20:9,20:19")
    ap.add_argument("--conds", default=CONDS)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N questions per file")
    a = ap.parse_args()
    summary() if a.summary else run(a)

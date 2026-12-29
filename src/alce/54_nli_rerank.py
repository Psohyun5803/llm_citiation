"""External baseline for the citation correction rule: post-hoc NLI re-citation with TRUE (google/t5_xxl_true_nli_mixture).

Rows: the 9-source NQ (first / middle / last) and HotpotQA9 rows of all four models that 50_universal_gate.py --mm9
--labels nli evaluates (LLM judge: answer correct, support list present; first citation in range).
For every row, TRUE scores every source k against the sentence carrying the first citation
("premise: <source k> hypothesis: <sentence>"; entailed iff the first greedy token is "1", as ALCE's output "1";
score p = probability of "1" as the first token, used to rank sources).

  --run   (GPU) score the pairs; shard with --shard / --nshards; resumable -> results/nli_rerank/true_scores.<shard>.jsonl
  --eval  (CPU) compare, per setting, on two independent criteria (LLM judge support list; gold document / supporting
          paragraphs): base, the reader rule (tau from PopQA Llama, 0.7), TRUE-fix (keep the citation if TRUE
          entails it, else the source TRUE scores highest if entailed), TRUE-argmax (always the highest-scoring
          source), rule+TRUE-check (switch to the reader target only if TRUE entails it).
  -> results/nli_rerank/compare.json

  CUDA_VISIBLE_DEVICES=0 venv/bin/python src/alce/54_nli_rerank.py --run --shard 0 --nshards 4
  venv/bin/python src/alce/54_nli_rerank.py --eval
"""
import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/nli_rerank"
MODELS = {"llama": "Llama", "qwen": "Qwen", "mistral": "Mistral", "gemma": "Gemma"}
EPS = 1e-4
TAU = 0.7


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def rows():
    lab = {(x["setting"], x["instance_key"]): x for x in map(json.loads, open(ROOT / "results/nli_judge/labels_mm9.jsonl"))}
    lt = mod("lt", "src/alce/44_litm_steer.py")
    nq = {g: {x["instance_key"]: x for x in lt.load_instances(9, g)} for g in (0, 4, 8)}
    hp = {x["instance_key"]: x for x in lt.load_hotpot(9)}
    out = []
    for tag, mdl in MODELS.items():
        for f in sorted(glob.glob(str(ROOT / f"results/litm9/{tag}/nq9g*.jsonl"))):
            for l in open(f):
                x = json.loads(l)
                if not x.get("events"):
                    continue
                e = x["events"][0]
                pos = {0: "first", 4: "middle", 8: "last"}[x["gold_at"]]
                out.append({"setting": f"NQ9 {pos} {mdl}", "key": x["instance_key"], "m": e["base_digit"],
                            "t": e["target"], "share": e["share"], "gold": [x["evidence_position"]],
                            "sources": nq[x["gold_at"]][x["instance_key"]]["sources"]})
        for f in sorted(glob.glob(str(ROOT / f"results/hotpot9/{tag}/hotpot_multi.*.jsonl"))):
            for l in open(f):
                x = json.loads(l)
                b = x["resp"]["base"]
                if not b.get("events"):
                    continue
                e = b["events"][0]
                out.append({"setting": f"HotpotQA9 {mdl}", "key": x["instance_key"], "m": e["next"],
                            "t": e["reader_target"], "share": e["share"], "gold": x["support_positions"],
                            "sources": hp[x["instance_key"]]["sources"]})
    keep = []
    for r in out:
        j = lab.get((r["setting"], r["key"]))
        if j is None or j["answer_correct"] is not True or j["supported_by"] is None or not j["sentence"]:
            continue
        if r["m"] is None or not 1 <= r["m"] <= len(r["sources"]):
            continue
        r["sentence"], r["sb"] = j["sentence"], set(j["supported_by"])
        keep.append(r)
    return keep


def run(a):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    torch.set_grad_enabled(False)
    OUT.mkdir(parents=True, exist_ok=True)
    R = [r for i, r in enumerate(rows()) if i % a.nshards == a.shard]
    out_p = OUT / f"true_scores.{a.shard}.jsonl"
    done = set()
    if out_p.exists():
        good = []
        for l in open(out_p):
            try:
                j = json.loads(l)
                done.add((j["setting"], j["key"]))
                good.append(l)
            except json.JSONDecodeError:
                break
        open(out_p, "w").writelines(good)
    R = [r for r in R if (r["setting"], r["key"]) not in done]
    print(f"shard {a.shard}: {len(R)} rows to do ({len(done)} done)", flush=True)
    tok = AutoTokenizer.from_pretrained("google/t5_xxl_true_nli_mixture", use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained("google/t5_xxl_true_nli_mixture", torch_dtype=torch.bfloat16).to("cuda")
    model.eval()
    one = tok("1").input_ids[0]
    assert tok.convert_ids_to_tokens(one) == "▁1"
    start = model.config.decoder_start_token_id
    f = open(out_p, "a")
    for n, r in enumerate(R, 1):
        texts = [f"premise: {s} hypothesis: {r['sentence']}" for s in r["sources"]]
        L = max(len(tok(t).input_ids) for t in texts)
        bs = max(1, min(len(texts), 6000 // max(L, 1)))   # long HotpotQA paragraphs: smaller batches
        lgs = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
            dec = torch.full((enc.input_ids.shape[0], 1), start, device="cuda")
            lgs.append(model(**enc, decoder_input_ids=dec, use_cache=False).logits[:, 0].float())
        lg = torch.cat(lgs)
        ent = (lg.argmax(-1) == one).tolist()
        p = torch.softmax(lg, -1)[:, one]
        f.write(json.dumps({"setting": r["setting"], "key": r["key"], "p": [round(float(x), 4) for x in p],
                            "ent": ent}) + "\n")
        if n % 200 == 0:
            f.flush()
            print(f"  {n}/{len(R)}", flush=True)
    f.close()
    print("done", flush=True)


def evaluate():
    sc = {}
    for p in sorted(OUT.glob("true_scores.*.jsonl")):
        for l in open(p):
            j = json.loads(l)
            sc[(j["setting"], j["key"])] = j
    R = [r for r in rows() if (r["setting"], r["key"]) in sc]
    rng = np.random.default_rng(0)
    print(f"{len(R)} rows with TRUE scores; entailed pairs: "
          f"{np.mean([x for r in R for x in sc[(r['setting'], r['key'])]['ent']]):.4f}")

    def ci(v):
        idx = rng.integers(0, len(v), (2000, len(v)))
        mm = v[idx].mean(1)
        return [round(float(v.mean()), 4), round(float(np.quantile(mm, .025)), 4), round(float(np.quantile(mm, .975)), 4)]

    def perm(d):
        s = rng.choice([-1, 1], (10000, len(d)))
        return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())

    res = {"tau": TAU, "settings": {}}
    meths = ["base", "rule", "true_fix", "true_argmax", "rule_true_check"]
    for crit in ("llm", "gold"):
        print(f"\n===== criterion: {crit}")
        print(f"{'setting':20s} {'n':>5s} " + " ".join(f"{m:>15s}" for m in meths) + "   rule - true_fix [CI] p    TRUE calls/row (fix)")
        allrows = {m: [] for m in meths}
        for name in dict.fromkeys(r["setting"] for r in R):
            S = [r for r in R if r["setting"] == name]
            ch = {m: [] for m in meths}
            calls = []
            for r in S:
                p = np.array(sc[(r["setting"], r["key"])]["p"])
                en = np.array(sc[(r["setting"], r["key"])]["ent"])
                m, t, s = r["m"], r["t"], r["share"]
                rr = np.log((s[t - 1] + EPS) / (s[m - 1] + EPS))
                rule = t if rr >= TAU else m
                best = int(p.argmax()) + 1
                fix = m if en[m - 1] else (best if en[best - 1] else m)
                calls.append(1 if en[m - 1] else len(p))
                chk = t if (rr >= TAU and en[t - 1]) else m
                ok = (lambda k: k in r["sb"]) if crit == "llm" else (lambda k: k in r["gold"])
                for meth, k in zip(meths, [m, rule, fix, best, chk]):
                    ch[meth].append(float(ok(k)))
            ch = {k: np.array(v) for k, v in ch.items()}
            for k in meths:
                allrows[k].append(ch[k])
            d = ch["rule"] - ch["true_fix"]
            o = {"n": len(S), **{k: round(float(v.mean()), 4) for k, v in ch.items()},
                 "rule_minus_truefix": ci(d), "p_rule_vs_truefix": perm(d),
                 "rule_minus_base": ci(ch["rule"] - ch["base"]), "truefix_minus_base": ci(ch["true_fix"] - ch["base"]),
                 "true_calls_per_row_fix": round(float(np.mean(calls)), 2)}
            res["settings"].setdefault(crit, {})[name] = o
            print(f"{name:20s} {o['n']:5d} " + " ".join(f"{o[m]:15.3f}" for m in meths)
                  + f"   {d.mean():+.3f} [{o['rule_minus_truefix'][1]:+.3f},{o['rule_minus_truefix'][2]:+.3f}] p={o['p_rule_vs_truefix']:.4f}"
                  + f"   {o['true_calls_per_row_fix']}")
        tot = {k: np.concatenate(v) for k, v in allrows.items()}
        res.setdefault("pooled", {})[crit] = {k: round(float(v.mean()), 4) for k, v in tot.items()}
        print("pooled " + " ".join(f"{k} {v.mean():.4f}" for k, v in tot.items()))
    json.dump(res, open(OUT / "compare.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    if a.run:
        run(a)
    if a.eval:
        evaluate()

"""Closed-book test of the hypothesis "FABRICATION answers come from parametric knowledge".

gen     : ask every question of the analysis split WITHOUT sources (same loader / raw prompt
          style / greedy as 04, no chat template), one answer per question id.
judge   : gpt-4o-mini compares, per instance, the open-book response (with sources) to the
          closed-book response of the same question: same answer entity? and is the
          closed-book answer correct (gold aliases)? Cached per (question, A, B).
analyze : per outcome class: closed-book accuracy and open/closed agreement, FAB split by
          gold-correctness, and a popularity-matched CORRECT baseline (PopQA s_pop quartiles).
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent

CB_PROMPT = """You are given a question.
Question: {question}
Answer the question.
Answer:"""

JUDGE_PROMPT = """Question: {question}
Gold answers (any alias is correct): {gold}

Response A: {a}

Response B: {b}

1. "same": Do responses A and B give the same answer to the question (the same entity/value, allowing aliases, abbreviations or different levels of detail of the same entity)? If either response gives no answer, "same" is false.
2. "b_correct": Does response B answer the question correctly according to the gold answers?
Reply with JSON only: {{"same": true/false, "b_correct": true/false}}"""

O3 = ("CORRECT", "MISATTRIBUTION", "FABRICATION")


def rows_of(files):
    return [json.loads(l) for f in files for l in open(f)]


def cmd_gen(a):
    s = importlib.util.spec_from_file_location("gen04", HERE / "04_generate_llama.py")
    gen = importlib.util.module_from_spec(s)
    s.loader.exec_module(gen)
    import torch
    qs = {}
    for r in rows_of(a.rows):
        qs.setdefault(r["id"], r["question"])
    out = Path(a.out)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    todo = [(i, q) for i, q in qs.items() if i not in done]
    print(f"questions {len(qs)}  todo {len(todo)}", flush=True)
    if not todo:
        return
    tok, model = gen.load_model(a.model_id, a.device)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    t0 = time.time()
    with open(out, "a") as f:
        for b in range(0, len(todo), a.batch_size):
            batch = todo[b: b + a.batch_size]
            enc = tok([CB_PROMPT.format(question=q) for _, q in batch], return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                o = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            for (i, q), oo in zip(batch, o):
                text = tok.decode(oo[enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
                f.write(json.dumps({"id": i, "question": q, "closed_book": text}, ensure_ascii=False) + "\n")
            f.flush()
            if (b // a.batch_size) % 20 == 0:
                print(f"  {b + len(batch)}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    print(f"done {len(todo)} in {time.time() - t0:.0f}s", flush=True)


def load_env_key():
    if os.environ.get("OPENAI_API_KEY"):
        return
    for line in open(ROOT / ".env"):
        if "=" in line:
            n, v = line.split("=", 1)
            if n.strip().removeprefix("export ").strip() == "OPENAI_API_KEY":
                os.environ["OPENAI_API_KEY"] = v.strip().strip('"').strip("'")
                return


def cmd_judge(a):
    load_env_key()
    from openai import OpenAI
    client = OpenAI()
    cb = {json.loads(l)["id"]: json.loads(l)["closed_book"] for l in open(a.closed_book)}
    gold = {json.loads(l)["id"]: json.loads(l)["possible_answers"] for l in open(ROOT / "data/popqa_full/aliases.jsonl")}
    rows = [r for r in rows_of(a.rows) if r["citation_outcome"] in O3]
    open_text = lambda r: r.get("generated_text_full") or r["generated_text"]

    def key(r):
        return hashlib.sha1(json.dumps([r["question"], open_text(r), cb[r["id"]]]).encode()).hexdigest()

    cache_path = Path(a.out + ".cache.jsonl")
    cache = {}
    if cache_path.exists():
        for l in open(cache_path):
            c = json.loads(l)
            cache[c["k"]] = c["j"]
    pend = {}
    for r in rows:
        k = key(r)
        if k not in cache:
            pend.setdefault(k, r)
    print(f"instances {len(rows)}  unique pairs pending {len(pend)}", flush=True)

    def call(r):
        p = JUDGE_PROMPT.format(question=r["question"], gold=json.dumps(gold.get(r["id"], [r["answer"]]), ensure_ascii=False),
                                a=open_text(r)[:1500], b=cb[r["id"]][:600])
        for att in range(5):
            try:
                resp = client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": p}],
                                                      temperature=0, max_tokens=30, response_format={"type": "json_object"})
                j = json.loads(resp.choices[0].message.content)
                return {"same": bool(j.get("same")), "b_correct": bool(j.get("b_correct"))}
            except Exception as e:
                if "insufficient_quota" in str(e) or "no credits" in str(e):
                    raise
                time.sleep(2 ** att)
        return None

    n = 0
    with open(cache_path, "a") as cf, ThreadPoolExecutor(a.workers) as ex:
        fut = {ex.submit(call, r): k for k, r in pend.items()}
        for f in as_completed(fut):
            j = f.result()
            if j is not None:
                cache[fut[f]] = j
                cf.write(json.dumps({"k": fut[f], "j": j}) + "\n")
            n += 1
            if n % 1000 == 0:
                print(f"  judged {n}/{len(pend)}", flush=True)
    with open(a.out, "w") as f:
        for r in rows:
            j = cache.get(key(r))
            f.write(json.dumps({"instance_key": r["instance_key"], "id": r["id"], "outcome": r["citation_outcome"],
                                "answer_correct": bool((r.get("judge_v2") or {}).get("answer_correct")),
                                "closed_book": cb[r["id"]], "cb": j}, ensure_ascii=False) + "\n")
    print(f"wrote {a.out}  missing judgments {sum(cache.get(key(r)) is None for r in rows)}", flush=True)


def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan")
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cmd_analyze(a):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("akariasai/PopQA", "test.tsv", repo_type="dataset")
    pop = {r["id"]: float(r["s_pop"]) for r in csv.DictReader(open(p), delimiter="\t")}
    L = []
    res = {}
    for tag, path in zip(a.tags, a.judged):
        R = [json.loads(l) for l in open(path)]
        R = [r for r in R if r["cb"] is not None]
        lp = np.log10(np.array([pop[r["id"]] for r in R]) + 1)
        qs = np.quantile(lp, [0.25, 0.5, 0.75])
        for r, x in zip(R, lp):
            r["bin"] = int(np.searchsorted(qs, x))
        L.append(f"===== {tag}  (judged instances {len(R)})")
        L.append(f"{'class':28s} {'n':>6s}  {'closed-book correct':>22s}  {'open==closed (same)':>28s}")
        res[tag] = {}

        def line(name, S):
            n = len(S)
            kc = sum(r["cb"]["b_correct"] for r in S)
            ks = sum(r["cb"]["same"] for r in S)
            lo, hi = wilson(ks, n)
            res[tag][name] = {"n": n, "cb_correct": kc / max(n, 1), "same": ks / max(n, 1), "same_ci": [lo, hi]}
            L.append(f"{name:28s} {n:6d}  {kc / max(n, 1):22.3f}  {ks / max(n, 1):10.3f} [{lo:.3f},{hi:.3f}]")

        by = {o: [r for r in R if r["outcome"] == o] for o in O3}
        for o in O3:
            line(o, by[o])
        line("FAB, answer gold-correct", [r for r in by["FABRICATION"] if r["answer_correct"]])
        line("FAB, answer gold-wrong", [r for r in by["FABRICATION"] if not r["answer_correct"]])
        line("MIS, answer gold-wrong", [r for r in by["MISATTRIBUTION"] if not r["answer_correct"]])
        line("C, answer gold-wrong", [r for r in by["CORRECT"] if not r["answer_correct"]])
        # popularity-matched CORRECT baseline: weight C's per-bin agreement by the class's bin mix
        L.append("popularity-matched CORRECT baseline (s_pop quartiles over all instances):")
        cbin = {b: [r for r in by["CORRECT"] if r["bin"] == b] for b in range(4)}
        for o in ("MISATTRIBUTION", "FABRICATION"):
            mix = Counter(r["bin"] for r in by[o])
            n = sum(mix.values())
            m_same = sum(mix[b] / n * np.mean([r["cb"]["same"] for r in cbin[b]]) for b in mix)
            m_cor = sum(mix[b] / n * np.mean([r["cb"]["b_correct"] for r in cbin[b]]) for b in mix)
            res[tag][f"C_matched_to_{o}"] = {"same": m_same, "cb_correct": m_cor, "bin_mix": dict(mix)}
            L.append(f"  C matched to {o[:4]} bins {dict(sorted(mix.items()))}: same {m_same:.3f}  closed-book correct {m_cor:.3f}")
        L.append("per popularity quartile, same rate (n):")
        for o in O3:
            L.append(f"  {o[:4]} " + "  ".join(
                f"Q{b + 1} {np.mean([r['cb']['same'] for r in by[o] if r['bin'] == b]) if any(r['bin'] == b for r in by[o]) else float('nan'):.2f} ({sum(r['bin'] == b for r in by[o])})"
                for b in range(4)))
        L.append("FAB examples (open-book answer | closed-book answer | same):")
        for r in by["FABRICATION"][: a.examples]:
            L.append(f"  [{r['instance_key']}] same={r['cb']['same']} gold_ok={r['answer_correct']} | CB: {r['closed_book'][:90]!r}")
        L.append("")
    txt = "\n".join(L)
    print(txt)
    Path(a.out).write_text(txt + "\n")
    json.dump(res, open(Path(a.out).with_suffix(".json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen")
    g.add_argument("--rows", nargs="+", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--model-id", required=True)
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--max-new-tokens", type=int, default=30)
    j = sp.add_parser("judge")
    j.add_argument("--rows", nargs="+", required=True)
    j.add_argument("--closed-book", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--workers", type=int, default=16)
    z = sp.add_parser("analyze")
    z.add_argument("--tags", nargs="+", required=True)
    z.add_argument("--judged", nargs="+", required=True)
    z.add_argument("--out", required=True)
    z.add_argument("--examples", type=int, default=15)
    a = ap.parse_args()
    {"gen": cmd_gen, "judge": cmd_judge, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()

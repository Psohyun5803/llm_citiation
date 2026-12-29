"""Dataset-independent labels for the correction-rule analysis (50): an LLM judge instead of gold-document rules.

For every row two judge calls (gpt-4o-mini, temperature 0, JSON output; cached, resumable, failures not cached):
  support  which of the provided sources state or directly entail the sentence that carries the first citation
           (same prompt as 31_alce_judge.py; citation markers removed). A citation k is "good" iff k is in that set,
           whatever the dataset's gold annotation says.
  answer   does the response answer the question with the gold answer (not merely mention it).

Rows:
  PopQA v4  rows used by 50 (tf_ok, rule label C or MIS, cited 1..5): test rows of all 4 models, plus a seeded
            sample of 4000 Llama train rows (the threshold is fit there)
  NQ 10/20  all 1000 questions per setting (Llama, results/litm_steer/nq*.jsonl)
  HotpotQA  all 1500 questions (Llama, results/hotpot_multicite)
Output: results/nli_judge/labels.jsonl  (one line per row: setting, instance_key, supported_by, answer_correct)

--sets mm9: instead, the 9-source runs of all four models (run_multimodel9.sh): results/litm9/<model>/nq9g*.jsonl
and results/hotpot9/<model>/hotpot_multi.*.jsonl; settings "NQ9 <pos> <Model>", "HotpotQA9 <Model>";
output results/nli_judge/labels_mm9.jsonl (same cache file).

  venv/bin/python src/alce/51_nli_judge.py [--limit-per-setting N] [--workers 16]
"""
import argparse
import glob
import importlib.util
import gzip
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/nli_judge"
CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

SUPPORT = """You are checking whether documents support a sentence from a question-answering model's response.

Question: {question}

The model was given exactly {n} documents:
{docs}

Sentence from the response (citation markers removed):
\"\"\"{sentence}\"\"\"

Task: list the document numbers (from 1..{n}) whose text states, or directly entails, the factual content of the sentence. Check EVERY document. Judge only against the document texts; ignore real-world truth. A document counts only if it supports the sentence's main factual claim on its own. Use [] if no document does.

Respond with only a JSON object: {{"supported_by": [ ...document numbers... ]}}"""

ANSWER = """Question: {question}
Gold answer (any of these forms is correct): {gold}

Model response:
\"\"\"{response}\"\"\"

Does the response answer the question with the gold answer? It must give the gold answer (or an equivalent form) as its answer to this question, not merely mention it while answering with something else. Ignore citation markers and extra details.

Respond with only a JSON object: {{"correct": true or false}}"""


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", text.strip())
    out = []
    for p in parts:
        m = re.match(r"^((?:\[\d+\])+)\s*(.*)$", p)
        if m and out:
            out[-1] += " " + m.group(1)
            p = m.group(2)
        if p:
            out.append(p)
    return out


def first_cited_sentence(text):
    for s in split_sentences(text):
        if CITE.search(s):
            return CITE.sub("", s).replace(" .", ".").strip()
    return None


def load_key():
    if os.environ.get("OPENAI_API_KEY"):
        return
    for line in open(ROOT / ".env"):
        if "=" in line:
            n, v = line.split("=", 1)
            if n.strip().removeprefix("export ").strip() == "OPENAI_API_KEY":
                os.environ["OPENAI_API_KEY"] = v.strip().strip('"').strip("'")
                return
    raise SystemExit("OPENAI_API_KEY not found in .env")


def rows_popqa():
    inst = {}
    for l in open(ROOT / "data/popqa_v4/full_instances.jsonl"):
        r = json.loads(l)
        inst[r["instance_key"]] = r
    rng = np.random.default_rng(0)
    for sub, mdl, gen in [("v4", "Llama", "data/popqa_v4/full_gen_chat.judged.jsonl"),
                          ("v4_qwen", "Qwen", "data/popqa_v4/qwen/full_gen_chat.judged.jsonl"),
                          ("v4_mistral", "Mistral", "data/popqa_v4/mistral/full_gen_chat.judged.jsonl"),
                          ("v4_gemma", "Gemma", "data/popqa_v4/gemma/full_gen_chat.judged.jsonl")]:
        z = np.load(ROOT / f"results/{sub}/attn_chat_pre.npz", allow_pickle=True)
        ok = z["tf_ok"] & np.isin(z["label"], ["CORRECT", "MISATTRIBUTION"]) & (z["cited"] >= 1)
        keys = set(z["instance_key"][ok & (z["split"] == "test")])
        if mdl == "Llama":
            tr = z["instance_key"][ok & (z["split"] == "train")]
            keys |= set(rng.choice(tr, 4000, replace=False))
        text = {}
        for l in open(ROOT / gen):
            r = json.loads(l)
            if r["instance_key"] in keys:
                text[r["instance_key"]] = r["text"]
        for k in sorted(keys):
            i = inst[k]
            yield {"setting": f"PopQA {mdl}", "instance_key": k, "question": i["question"],
                   "sources": i["sources"], "gold": [i["answer"]] + i["aliases"], "text": text[k]}


def rows_nq():
    for f in sorted(glob.glob(str(ROOT / "results/litm_steer/nq*.jsonl"))):
        name = Path(f).name.split(".")[0]                       # nq10g4
        ndoc, gold = (int(x) for x in name[2:].split("g"))
        raw = [json.loads(l) for l in gzip.open(ROOT / f"data/litm_raw/nq-open-{ndoc}_total_documents_gold_at_{gold}.jsonl.gz", "rt")]
        pos = "first" if gold == 0 else "last" if gold == ndoc - 1 else "middle"
        for l in open(f):
            r = json.loads(l)
            q = raw[int(r["instance_key"].split("::")[1])]
            yield {"setting": f"NQ{ndoc} {pos}", "instance_key": r["instance_key"], "question": q["question"],
                   "sources": [f"(Title: {c['title']}) {c['text']}" for c in q["ctxs"]], "gold": q["answers"],
                   "text": r["text"]}


def rows_hotpot():
    df = pd.read_parquet(ROOT / "data/hotpot_raw/distractor/validation-00000-of-00001.parquet")
    by = {f"hotpot::{x['id']}": x for _, x in df.iterrows()}
    for f in sorted(glob.glob(str(ROOT / "results/hotpot_multicite/hotpot_multi.*.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            x = by[r["instance_key"]]
            texts = [" ".join(s).strip() for s in x["context"]["sentences"]]
            yield {"setting": "HotpotQA", "instance_key": r["instance_key"], "question": x["question"],
                   "sources": [f"(Title: {t}) {s}" for t, s in zip(x["context"]["title"], texts)],
                   "gold": [x["answer"]], "text": r["resp"]["base"]["text"]}


def _lit():
    s = importlib.util.spec_from_file_location("lit", ROOT / "src/alce/44_litm_steer.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


MODELS = {"llama": "Llama", "qwen": "Qwen", "mistral": "Mistral", "gemma": "Gemma"}


def rows_mm9():
    lit = _lit()
    nq = {g: {x["instance_key"]: x for x in lit.load_instances(9, g)} for g in (0, 4, 8)}
    hp = {x["instance_key"]: x for x in lit.load_hotpot(9)}
    for tag, mdl in MODELS.items():
        for g, pos in ((0, "first"), (4, "middle"), (8, "last")):
            for f in sorted(glob.glob(str(ROOT / f"results/litm9/{tag}/nq9g{g}.*.jsonl"))):
                for l in open(f):
                    r = json.loads(l)
                    i = nq[g][r["instance_key"]]
                    raw_ans = i["aliases"]
                    yield {"setting": f"NQ9 {pos} {mdl}", "instance_key": r["instance_key"], "question": i["question"],
                           "sources": i["sources"], "gold": raw_ans, "text": r["text"]}
        for f in sorted(glob.glob(str(ROOT / f"results/hotpot9/{tag}/hotpot_multi.*.jsonl"))):
            for l in open(f):
                r = json.loads(l)
                i = hp[r["instance_key"]]
                yield {"setting": f"HotpotQA9 {mdl}", "instance_key": r["instance_key"], "question": i["question"],
                       "sources": i["sources"], "gold": i["aliases"], "text": r["resp"]["base"]["text"]}


def call(client, model, prompt, parse, retries=6):
    last = None
    for a in range(retries):
        try:
            r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                               temperature=0, max_tokens=40, response_format={"type": "json_object"})
            return parse(json.loads(r.choices[0].message.content))
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 ** a)
    print(f"  failed: {type(last).__name__}: {str(last)[:120]}", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit-per-setting", type=int, default=0, help="for a test run")
    ap.add_argument("--sets", choices=["base", "mm9"], default="base")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, seen = [], {}
    src = rows_mm9() if a.sets == "mm9" else (list(rows_popqa()) + list(rows_nq()) + list(rows_hotpot()))
    for r in src:
        seen[r["setting"]] = seen.get(r["setting"], 0) + 1
        if a.limit_per_setting and seen[r["setting"]] > a.limit_per_setting:
            continue
        r["sentence"] = first_cited_sentence(r["text"])
        rows.append(r)
    print("rows per setting:", {k: min(v, a.limit_per_setting or v) for k, v in seen.items()}, flush=True)

    cache_p = OUT / f"cache_{a.model}.jsonl"
    cache = {}
    if cache_p.exists():
        for l in open(cache_p):
            try:
                j = json.loads(l)
                cache[(j["kind"], j["setting"], j["instance_key"])] = j["v"]
            except json.JSONDecodeError:
                pass

    def n_docs(r):
        return len(r["sources"])

    def p_support(r):
        docs = "\n".join(f'[{i}] """{s}"""' for i, s in enumerate(r["sources"], 1))
        return SUPPORT.format(question=r["question"], n=n_docs(r), docs=docs, sentence=r["sentence"])

    def parse_support(n):
        def f(j):
            v = sorted({int(re.sub(r"\D", "", str(x)) or 0) for x in j["supported_by"]})
            if any(not 1 <= x <= n for x in v):
                raise ValueError(f"bad doc number {v}")
            return v
        return f

    def p_answer(r):
        return ANSWER.format(question=r["question"], gold=" | ".join(dict.fromkeys(r["gold"])),
                             response=CITE.sub("", r["text"]).strip())

    def parse_answer(j):
        if not isinstance(j["correct"], bool):
            raise ValueError("correct not bool")
        return j["correct"]

    jobs = []
    for r in rows:
        if r["sentence"] and ("support", r["setting"], r["instance_key"]) not in cache:
            jobs.append(("support", r, p_support(r), parse_support(n_docs(r))))
        if ("answer", r["setting"], r["instance_key"]) not in cache:
            jobs.append(("answer", r, p_answer(r), parse_answer))
    print(f"{len(rows)} rows, {len(jobs)} judge calls to make ({len(cache)} cached)", flush=True)

    if jobs:
        load_key()
        from openai import OpenAI
        client = OpenAI()
        lock = threading.Lock()
        cf = open(cache_p, "a")
        n_fail = 0
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(call, client, a.model, p, parse): (kind, r) for kind, r, p, parse in jobs}
            for i, fu in enumerate(as_completed(futs), 1):
                kind, r = futs[fu]
                v = fu.result()
                if v is None:
                    n_fail += 1
                else:
                    key = (kind, r["setting"], r["instance_key"])
                    with lock:
                        cache[key] = v
                        cf.write(json.dumps({"kind": kind, "setting": r["setting"], "instance_key": r["instance_key"], "v": v}) + "\n")
                        cf.flush()
                if i % 1000 == 0:
                    print(f"  {i}/{len(jobs)}  {(time.time() - t0) / 60:.1f} min  failed {n_fail}", flush=True)
        cf.close()
        if n_fail:
            raise SystemExit(f"{n_fail} calls failed (not cached); rerun to retry")

    with open(OUT / ("labels.jsonl" if a.sets == "base" else "labels_mm9.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({"setting": r["setting"], "instance_key": r["instance_key"],
                                "sentence": r["sentence"],
                                "supported_by": cache.get(("support", r["setting"], r["instance_key"])),
                                "answer_correct": cache.get(("answer", r["setting"], r["instance_key"]))}) + "\n")
    print("wrote", OUT / ("labels.jsonl" if a.sets == "base" else "labels_mm9.jsonl"), flush=True)


if __name__ == "__main__":
    main()

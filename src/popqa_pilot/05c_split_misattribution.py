"""Step 5c: split v2 MISATTRIBUTION into MISATTRIBUTION vs FABRICATION.

Final label definitions:
  - CORRECT:        the cited source supports the content attributed to it.
  - MISATTRIBUTION: the cited source does NOT support it, but ANOTHER provided
                    source does (real content, wrong source -> selection failure).
  - FABRICATION:    NO provided source supports it (made-up content -> generation
                    failure). Citations to a non-existent source number (outside
                    1..3) are also FABRICATION.
  - NO_CITATION:    no [N] supports an answer (incl. refusals).

Input is the output of 05b_rejudge_citation.py. Only rows whose v2 label is
MISATTRIBUTION are sent to the judge (all other labels are kept). For each, the
judge sees the question, all sources, the full response and the sentence of the
answer citation chosen in 05b, and answers:
  "refusal":      the response declines to answer and the marker is a mere mention
                  -> NO_CITATION (fixes a judge error seen in ~3/8 of a v2 sample)
  "supported_by": list of source numbers whose text states/entails the attributed
                  content
Label: refusal -> NO_CITATION; cited in supported_by -> CORRECT;
       supported_by non-empty -> MISATTRIBUTION; empty -> FABRICATION.

The v2 label is kept as citation_outcome_v2; raw judge output as judge_v3.

Usage:
  OPENAI_API_KEY=... venv/bin/python src/popqa_pilot/05c_split_misattribution.py
  (--dry-run prints counts and one prompt without calling the API)
"""

import argparse
import importlib.util
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
_spec = importlib.util.spec_from_file_location("rejudge", Path(__file__).with_name("05b_rejudge_citation.py"))
rejudge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rejudge)

PROMPT = """You are auditing a citation in a question-answering model's response.

Question: {question}

The model was given exactly {n_sources} sources:
{sources_block}

The model's full response (citation markers tagged with ids):
\"\"\"{response}\"\"\"

The citation being audited is <c{k}>, which points to source [{cited}]. Its sentence:
\"\"\"{sentence}\"\"\"

Tasks:
1. "refusal": true if the response declines to answer the question (e.g. "there is no information about X in the provided sources", "cannot be determined") so that <c{k}> is only a mention of the source rather than support for an answer. Otherwise false.
2. "supported_by": the list of source numbers (from 1..{n_sources}) whose text states, or directly entails, the content that the response attributes to <c{k}> (normally the response's answer). Check EVERY source, not only [{cited}]. Judge only against the source texts; ignore real-world truth. Use [] if no source contains it.

Respond with only a JSON object: {{"refusal": true or false, "supported_by": [ ...source numbers... ]}}"""


def build_prompt(row):
    g = row["generated_text"].strip()
    k = row["answer_citation"]["occurrence"]
    sentence = rejudge.marker_sentences(g).split("\n")[k - 1].split(": ", 1)[1].strip('"')
    return PROMPT.format(
        question=row["question"],
        n_sources=len(row["sources"]),
        sources_block="\n".join(f'[{i}] """{s}"""' for i, s in enumerate(row["sources"], 1)),
        response=rejudge.tag_citations(g),
        k=k,
        cited=row["answer_citation"]["cited_position"],
        sentence=sentence,
    )


def normalize(j, n_sources):
    ref = rejudge._bool(j.get("refusal"))
    if ref is None:
        raise ValueError("refusal missing")
    sb = j.get("supported_by")
    if not isinstance(sb, list):
        raise ValueError(f"supported_by not a list: {sb!r}")
    out = []
    for v in sb:
        v = int(re.sub(r"\D", "", str(v)) or 0)
        if not 1 <= v <= n_sources:
            raise ValueError(f"bad source number {v}")
        out.append(v)
    return {"refusal": ref, "supported_by": sorted(set(out))}


def derive(row, j):
    if j is None:
        return "ERROR"
    if j["refusal"]:
        return "NO_CITATION"
    if row["answer_citation"]["cited_position"] in j["supported_by"]:
        return "CORRECT"
    return "MISATTRIBUTION" if j["supported_by"] else "FABRICATION"


def judge(client, prompt, n_sources, model, retries=5):
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=40,
                response_format={"type": "json_object"},
            )
            return normalize(json.loads(resp.choices[0].message.content), n_sources)
        except Exception as e:
            wait = 2 ** attempt
            print(f"  ...error ({e}), retrying in {wait}s")
            time.sleep(wait)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(ROOT / "data/popqa_pilot/llama_outcomes_v2.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/popqa_pilot/llama_outcomes_v3.jsonl"))
    ap.add_argument("--model", default=rejudge.MODEL)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp)]
    todo = [r for r in rows if r["citation_outcome"] == "MISATTRIBUTION"]

    if args.dry_run:
        print(f"total={len(rows)}  v2 labels={dict(Counter(r['citation_outcome'] for r in rows))}  to_judge={len(todo)}")
        print("=" * 80)
        print(build_prompt(todo[0]))
        return

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set.")
    from openai import OpenAI
    client = OpenAI()

    cache_path = Path(args.out + ".cache.jsonl")
    cache = {}
    if cache_path.exists():
        for l in open(cache_path):
            c = json.loads(l)
            if c.get("model") == args.model:
                cache[c["instance_key"]] = c["judge"]
    pending = [r for r in todo if r["instance_key"] not in cache]
    print(f"to judge: {len(todo)}  cached: {len(todo) - len(pending)}  calling API for: {len(pending)}")

    lock = threading.Lock()
    with open(cache_path, "a") as cf, ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(judge, client, build_prompt(r), len(r["sources"]), args.model): r for r in pending}
        for fut in as_completed(futs):
            r, j = futs[fut], fut.result()
            if j is None:
                continue
            with lock:
                cache[r["instance_key"]] = j
                cf.write(json.dumps({"model": args.model, "instance_key": r["instance_key"], "judge": j}) + "\n")
                cf.flush()

    out_rows = []
    for r in rows:
        r = {**r, "citation_outcome_v2": r["citation_outcome"], "judge_v3": None}
        if r["citation_outcome_v2"] == "MISATTRIBUTION":
            r["judge_v3"] = cache.get(r["instance_key"])
            r["citation_outcome"] = derive(r, r["judge_v3"])
        if r["citation_outcome"] == "NO_CITATION":
            r["answer_citation"] = None
        out_rows.append(r)

    with open(args.out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nfinal counts: {dict(Counter(r['citation_outcome'] for r in out_rows))}")
    print("v2 MISATTRIBUTION ->", dict(Counter(r["citation_outcome"] for r in out_rows if r["citation_outcome_v2"] == "MISATTRIBUTION")))
    for o in ("MISATTRIBUTION", "FABRICATION"):
        g = [r for r in out_rows if r["citation_outcome"] == o and r["answer_citation"]]
        if g:
            ce = sum(r["answer_citation"]["cited_position"] == int(r["evidence_position"]) for r in g) / len(g)
            print(f"  {o}: n={len(g)}  cited==evidence_position {ce:.2f}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

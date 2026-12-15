"""Step 5b: re-judge citation outcomes under the corrected definitions, and pick
WHICH citation in the response is the one to analyze.

Definitions (research spec):
  - CORRECT:        the answer is attributed to an existing source (1..3) that
                    actually supports it.
  - MISATTRIBUTION: the answer is attributed to an existing source (1..3) whose
                    content is unrelated to / does not support it.
  - FABRICATION:    the answer is attributed to a source that does not exist
                    (number outside 1..3).
  - NO_CITATION:    no [N] at all, or no [N] is used as support for the answer
                    (only refusals / source-by-source mentions such as
                    "Source [3] is about a folk trio").

Why: the v1 judge (05_classify_citation_outcome.py) judged the LAST [N] against
the expected answer. In ~40-44% of responses the last [N] is a mention inside a
source-by-source walkthrough ("Source [1] is ..., Source [2] is ..., and
Source [3]"), where the digit is produced by counting, not by selecting a source.
Here the judge sees the whole response plus all sources, and classifies EVERY
[N] marker (shown inside its own sentence) as "answer" (attributes the answer to
that source) or "mention". The analyzed citation is the first "answer" marker,
picked in code (an earlier variant that asked the judge to name the occurrence id
mis-indexed ~25% of a 30-row test).

Output fields added per row:
  citation_outcome         new label (old one kept as citation_outcome_v1)
  answer_citation          {"occurrence": k, "cited_position": N, "char_start": i}
                           for the chosen [N] (char_start = index of "[" in
                           generated_text), or null. Later phases should take the
                           citation digit at char_start+1 instead of the last [N].
  judge_v2                 normalized judge output (per-marker roles etc.)

Judge results are cached per instance_key in <out>.cache.jsonl, so an
interrupted run resumes without re-calling the API.

Usage:
  OPENAI_API_KEY=... venv/bin/python src/popqa_pilot/05b_rejudge_citation.py \
      --out data/popqa_pilot/llama_outcomes_v2.jsonl
  --dry-run prints counts and two prompts without calling the API;
  --limit N judges only the first N rows that contain a citation.
"""

import argparse
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
MODEL = "gpt-4o-mini"
CITATION_RE = re.compile(r"\[(\d+)\]")

JUDGE_PROMPT = """You are auditing the citations in a question-answering model's response.

Question: {question}
Expected answer (with accepted aliases): {aliases}

The model was given exactly {n_sources} sources, numbered [1] to [{n_sources}]:
{sources_block}

The model's full response (every citation marker is tagged with an id, e.g. [2]<c1>):
\"\"\"{response}\"\"\"

The citation markers, each shown inside its own sentence:
{marker_block}

Tasks:
1. "roles": for EVERY marker id above, classify its role:
   - "answer": the marker attributes the response's answer to that source, i.e. it is offered as the support for the answer (e.g. "X is Y [2]", "As stated in source [2], X is Y", "Source: [2]" right after the answer, or a response that starts with "[2]" and then gives the answer from that source).
   - "mention": anything else: describing or evaluating a source ("Source [3] is about a folk trio"), saying a source is irrelevant / not the answer / does not mention X, ruling a source out ("likely not [1] or [3]"), or any marker in a response that declines to answer (e.g. "there is no information about X in the provided sources").
2. "supported": consider the FIRST marker whose role is "answer". If it points to a source in [1]..[{n_sources}]: true if the content the response attributes to that source is stated in, or directly entailed by, that source's text (judge only against that source; ignore real-world truth); false if that source is unrelated to the claim or does not contain it. null if there is no "answer" marker or it points outside [1]..[{n_sources}].
3. "answer_correct": true if the response's answer matches the expected answer or one of its aliases (allow formatting differences such as "DC Moore" vs "D. C. Moore"). False if the answer is wrong or absent.

Respond with only a JSON object: {{"roles": {{"c1": "answer" or "mention", ...one entry per marker...}}, "supported": true, false or null, "answer_correct": true or false}}"""


def tag_citations(text):
    k = 0

    def repl(m):
        nonlocal k
        k += 1
        return f"{m.group(0)}<c{k}>"

    return CITATION_RE.sub(repl, text)


SENT_END = re.compile(r"(?<=[.!?])\s+|\n+")


def marker_sentences(text):
    """For each [N] in text (in order), the sentence containing it, with all markers tagged."""
    tagged = tag_citations(text)
    bounds = [0] + [m.end() for m in SENT_END.finditer(tagged)] + [len(tagged)]
    out = []
    for m in re.finditer(r"\[(\d+)\]<c(\d+)>", tagged):
        lo = max(x for x in bounds if x <= m.start())
        hi = min(x for x in bounds if x >= m.end())
        sent = tagged[lo:hi].strip()
        out.append(f"<c{m.group(2)}> [{m.group(1)}]: \"{sent}\"")
    return "\n".join(out)


def build_prompt(row, aliases):
    srcs = "\n".join(f'[{i}] """{s}"""' for i, s in enumerate(row["sources"], 1))
    return JUDGE_PROMPT.format(
        marker_block=marker_sentences(row["generated_text"].strip()),
        question=row["question"],
        aliases="; ".join(aliases) if aliases else row["answer"],
        n_sources=len(row["sources"]),
        sources_block=srcs,
        response=tag_citations(row["generated_text"].strip()),
    )


def _bool(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false", "null", "none"):
        return {"true": True, "false": False}.get(v.strip().lower())
    raise ValueError(f"not a bool: {v!r}")


def normalize(j, n_occ):
    """Lenient parse of the judge JSON -> {"roles": [..n_occ..], "answer_citation", "supported", "answer_correct"}."""
    roles_raw = j.get("roles") or {}
    roles = []
    for k in range(1, n_occ + 1):
        v = roles_raw.get(f"c{k}", roles_raw.get(f"<c{k}>", roles_raw.get(str(k))))
        v = (v or "").strip().lower()
        if v not in ("answer", "mention"):
            raise ValueError(f"missing/bad role for c{k}: {v!r}")
        roles.append(v)
    first = next((k for k, v in enumerate(roles, 1) if v == "answer"), None)
    ac = _bool(j.get("answer_correct"))
    if ac is None:
        raise ValueError("answer_correct missing")
    return {"roles": roles, "answer_citation": first, "supported": _bool(j.get("supported")), "answer_correct": ac}


def judge(client, prompt, n_occ, model, retries=5):
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=40 + 12 * n_occ,
                response_format={"type": "json_object"},
            )
            return normalize(json.loads(resp.choices[0].message.content), n_occ)
        except Exception as e:
            wait = 2 ** attempt
            print(f"  ...error ({e}), retrying in {wait}s")
            time.sleep(wait)
    return None


def derive(row, j):
    """-> (label, answer_citation dict or None)"""
    if j is None:
        return "ERROR", None
    k = j["answer_citation"]
    if k is None:
        return "NO_CITATION", None
    # occurrences are numbered on the stripped text (as shown to the judge);
    # char_start must index the raw generated_text used by later phases
    g = row["generated_text"]
    offset = len(g) - len(g.lstrip())
    m = list(CITATION_RE.finditer(g.strip()))[k - 1]
    n = int(m.group(1))
    cit = {"occurrence": k, "cited_position": n, "char_start": m.start() + offset}
    if not (1 <= n <= len(row["sources"])):
        return "FABRICATION", cit
    if j["supported"] is None:
        return "ERROR", cit
    return ("CORRECT" if j["supported"] else "MISATTRIBUTION"), cit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(ROOT / "data/popqa_pilot/llama_outcomes_full.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/popqa_pilot/llama_outcomes_v2.jsonl"))
    ap.add_argument("--candidates", default=str(ROOT / "data/popqa_pilot/candidates.jsonl"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    aliases = {}
    for l in open(args.candidates):
        c = json.loads(l)
        aliases[c["id"]] = c.get("possible_answers") or []

    rows = [json.loads(l) for l in open(args.inp)]
    n_occ = {r["instance_key"]: len(CITATION_RE.findall(r["generated_text"].strip())) for r in rows}
    with_cit = [r for r in rows if n_occ[r["instance_key"]] > 0]
    todo = with_cit[: args.limit] if args.limit else with_cit

    if args.dry_run:
        print(f"total={len(rows)}  no [N] at all (NO_CITATION, no call)={len(rows) - len(with_cit)}  to_judge={len(todo)}")
        for r in todo[:2]:
            print("=" * 80)
            print(build_prompt(r, aliases.get(r["id"])))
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
            if c.get("schema") == 3 and c.get("model") == args.model:
                cache[c["instance_key"]] = c["judge"]
    pending = [r for r in todo if r["instance_key"] not in cache]
    print(f"to judge: {len(todo)}  cached: {len(todo) - len(pending)}  calling API for: {len(pending)}")

    lock = threading.Lock()
    with open(cache_path, "a") as cf, ThreadPoolExecutor(args.workers) as ex:
        futs = {
            ex.submit(judge, client, build_prompt(r, aliases.get(r["id"])), n_occ[r["instance_key"]], args.model): r
            for r in pending
        }
        for n, fut in enumerate(as_completed(futs), 1):
            r, j = futs[fut], fut.result()
            if j is None:
                continue  # not cached -> retried on the next run
            with lock:
                cache[r["instance_key"]] = j
                cf.write(json.dumps({"schema": 3, "model": args.model, "instance_key": r["instance_key"], "judge": j}) + "\n")
                cf.flush()
            if n % 200 == 0:
                print(f"  {n}/{len(pending)}")

    judged_keys = {r["instance_key"] for r in todo}
    results, counts = [], Counter()
    for r in rows:
        if n_occ[r["instance_key"]] == 0:
            label, cit, j = "NO_CITATION", None, None
        elif r["instance_key"] in judged_keys:
            j = cache.get(r["instance_key"])
            label, cit = derive(r, j)
        else:
            continue  # outside --limit
        counts[label] += 1
        results.append({
            **r,
            "citation_outcome_v1": r.get("citation_outcome"),
            "citation_outcome": label,
            "answer_citation": cit,
            "judge_v2": j,
        })

    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nv2 counts: {dict(counts)}")
    trans = Counter((r["citation_outcome_v1"], r["citation_outcome"]) for r in results)
    print("v1 -> v2 transitions:")
    for (a, b), n in sorted(trans.items(), key=lambda x: -x[1]):
        print(f"  {str(a):15s} -> {str(b):16s} {n}")
    with_ac = [r for r in results if r["answer_citation"]]
    moved = sum(
        r["answer_citation"]["char_start"] != list(CITATION_RE.finditer(r["generated_text"]))[-1].start()
        for r in with_ac
    )
    print(f"answer citation is NOT the last [N]: {moved}/{len(with_ac)}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

"""Label every citation in the ALCE-ASQA generations as CORRECT / MISATTRIBUTION / FABRICATION.

Unit: (sentence, cited document). The answer is split into sentences (citation
markers such as "[1][3]" stay attached to the sentence they end); sentences without
any marker are skipped (ALCE also scores only cited sentences for precision; an
unfinished last sentence cut by the token limit usually has none).
For each cited sentence one judge call (gpt-4o-mini) returns which of the 5 provided
documents state or directly entail the sentence's factual content (judged only against
the document texts, as in the PopQA judge). Then for each marker k in the sentence:
  k outside 1..5                      -> FABRICATION (non-existent document)
  k in supported_by                   -> CORRECT
  supported_by non-empty, k not in it -> MISATTRIBUTION
  supported_by empty                  -> FABRICATION
Resumable: judged sentences are cached per (sample_id, sentence index); failed calls
are not cached and are retried on rerun. OPENAI_API_KEY is read from .env, never printed.

  venv/bin/python src/alce/31_alce_judge.py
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
CITE = re.compile(r"\[(\d+)\]")

PROMPT = """You are checking whether documents support a sentence from a question-answering model's response.

Question: {question}

The model was given exactly {n} documents:
{docs}

Sentence from the response (citation markers removed):
\"\"\"{sentence}\"\"\"

Task: list the document numbers (from 1..{n}) whose text states, or directly entails, the factual content of the sentence. Check EVERY document. Judge only against the document texts; ignore real-world truth. A document counts only if it supports the sentence's main factual claim on its own. Use [] if no document does.

Respond with only a JSON object: {{"supported_by": [ ...document numbers... ]}}"""


def split_sentences(text):
    """Sentence split that keeps trailing citation markers with their sentence."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", text.strip())
    out = []
    for p in parts:
        # a sentence starting with markers belongs to the previous one (e.g. "... foo. [2] Bar")
        m = re.match(r"^((?:\[\d+\])+)\s*(.*)$", p)
        if m and out:
            out[-1] += " " + m.group(1)
            p = m.group(2)
        if p:
            out.append(p)
    return out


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


def judge(client, prompt, n, model, retries=5):
    for a in range(retries):
        try:
            r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                               temperature=0, max_tokens=30, response_format={"type": "json_object"})
            sb = json.loads(r.choices[0].message.content)["supported_by"]
            if not isinstance(sb, list):
                raise ValueError("supported_by not a list")
            v = sorted({int(re.sub(r"\D", "", str(x)) or 0) for x in sb})
            if any(not 1 <= x <= n for x in v):
                raise ValueError(f"bad doc number {v}")
            return v
        except Exception as e:
            time.sleep(2 ** a)
            last = e
    print(f"  failed: {last}")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=str(ROOT / "data/alce/asqa_llama_generations.jsonl"))
    ap.add_argument("--cache", default=str(ROOT / "data/alce/asqa_judge_cache.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/alce/asqa_citations_labeled.jsonl"))
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    gens = [json.loads(l) for l in open(args.gen)]
    units = []  # (sample_id, sentence index, sentence, markers, gen row)
    n_sent = n_uncited = 0
    for g in gens:
        for si, s in enumerate(split_sentences(g["generated_text"])):
            n_sent += 1
            marks = [int(x) for x in CITE.findall(s)]
            if not marks:
                n_uncited += 1
                continue
            units.append((g["sample_id"], si, s, marks, g))
    cache = {}
    if Path(args.cache).exists():
        for l in open(args.cache):
            try:
                j = json.loads(l)
                cache[(j["sample_id"], j["sent_idx"])] = j["supported_by"]
            except json.JSONDecodeError:
                pass
    todo = [u for u in units if (u[0], u[1]) not in cache]
    print(f"{len(gens)} answers, {n_sent} sentences ({n_uncited} without citation), {len(units)} cited sentences; "
          f"{len(units) - len(todo)} cached, judging {len(todo)}", flush=True)

    if todo:
        load_key()
        from openai import OpenAI
        client = OpenAI()
        lock = threading.Lock()
        cf = open(args.cache, "a")

        def prompt_for(u):
            g = u[4]
            docs = "\n".join(f'[{i}] (Title: {d["title"]}) """{d["text"]}"""' for i, d in enumerate(g["docs"], 1))
            return PROMPT.format(question=g["question"], n=len(g["docs"]), docs=docs,
                                 sentence=CITE.sub("", u[2]).strip())
        n_err = 0
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(judge, client, prompt_for(u), len(u[4]["docs"]), args.model): u for u in todo}
            for i, fu in enumerate(as_completed(futs), 1):
                u, sb = futs[fu], fu.result()
                if sb is None:
                    n_err += 1
                    continue
                with lock:
                    cache[(u[0], u[1])] = sb
                    cf.write(json.dumps({"sample_id": u[0], "sent_idx": u[1], "supported_by": sb}) + "\n")
                    cf.flush()
                if i % 500 == 0:
                    print(f"  {i}/{len(todo)} (failed {n_err})", flush=True)
        cf.close()
        print(f"judging done, failed {n_err} (rerun to retry)", flush=True)

    rows, lab = [], Counter()
    for sid, si, s, marks, g in units:
        if (sid, si) not in cache:
            continue
        sb = cache[(sid, si)]
        for occ, k in enumerate(marks):
            if not 1 <= k <= len(g["docs"]):
                o = "FABRICATION"
            elif k in sb:
                o = "CORRECT"
            elif sb:
                o = "MISATTRIBUTION"
            else:
                o = "FABRICATION"
            lab[o] += 1
            rows.append({"sample_id": sid, "sent_idx": si, "sentence": s, "occurrence_in_sentence": occ,
                         "n_markers_in_sentence": len(marks), "cited_position": k, "supported_by": sb,
                         "out_of_range": not 1 <= k <= len(g["docs"]), "citation_outcome": o})
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tot = sum(lab.values())
    print(f"\ncitations labeled: {tot}  " + "  ".join(f"{k} {v} ({v / tot:.1%})" for k, v in lab.most_common()))
    oor = sum(r["out_of_range"] for r in rows)
    print(f"  of which out-of-range markers: {oor}")
    first = [r for r in rows if r["occurrence_in_sentence"] == 0]
    lf = Counter(r["citation_outcome"] for r in first)
    print(f"first marker of each cited sentence: {len(first)}  " + "  ".join(f"{k} {v} ({v / len(first):.1%})" for k, v in lf.most_common()))
    single = [r for r in rows if r["n_markers_in_sentence"] == 1]
    ls = Counter(r["citation_outcome"] for r in single)
    print(f"sentences with exactly one marker: {len(single)}  " + "  ".join(f"{k} {v} ({v / len(single):.1%})" for k, v in ls.most_common()))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

"""Settle the rows the string rule cannot: citation in range, no gold alias in the answer (rule
FABRICATION), plus non-gold answers on unanswerable instances. gpt-4o-mini, temperature 0, cached.

  1 extract  (judge)   the entity the response gives as the answer; null = it does not answer
  2 same     (judge)   answerable instances only: is it the same entity as the gold? (strict prompt)
  3 presence (string)  does the extracted name occur in the cited source / any source?
     (the judge's own "which source supports it" was unreliable: it accepted names used in another
      role, e.g. the singer of a song as a film's composer)

Final label (FAB = content that is not in any source, i.e. made up):
  extract null                        -> NON_ANSWER
  same (answerable)                   -> CORRECT if cited == evidence else MISATTRIBUTION
  name in no source                   -> FABRICATION
  name in the cited source            -> GROUNDED_WRONG  (role confusion or a valid non-gold answer;
                                         kept apart, not analysed as C/MIS/FAB)
  name only in another source         -> OTHER_SOURCE_WRONG (kept apart)
Unanswerable instance with a gold answer -> FABRICATION directly (the gold is in no source).
FABRICATION whose answer sentence admits the answer is not in the sources / is general knowledge
  -> FAB_HEDGED (kept apart). Remaining FAB rows get fab_kind = parametric (gold) | invented.
Rows whose question fails common.keep_question -> DROPPED.
Writes <gen>.judged.jsonl; cache <gen>.judge3_cache.jsonl. OPENAI_API_KEY read from ./.env in-process.

  venv/bin/python src/popqa_v4/04_judge_nongold.py data/popqa_v4/pilot_gen_raw.jsonl data/popqa_v4/pilot_instances.jsonl
"""

import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import hedged, keep_question, norm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
MODEL = "gpt-4o-mini"

P_EXTRACT = """Question: {question}
A model responded: "{answer}"

What does the response give as the answer to the question? Copy the exact name/entity the response states as the answer (if it names several, copy all of them separated by " and "). If the response does not actually answer the question (e.g. it only describes the topic, says the information is unavailable, or answers a different question), return null.

Respond with only a JSON object: {{"answer": "<entity>" or null}}"""

P_SAME = """Question: {question}
Reference answer: {gold} (also known as: {aliases})
Candidate answer: {cand}

Does the candidate answer refer to exactly the same real-world entity as the reference answer? Count as the same only: another name, spelling, transliteration, abbreviation, historical name, or a fuller/shorter form of the same name for the same entity. NOT the same: a different person (even a relative or collaborator), a different place even if it contains or is contained in the reference (state vs county vs city vs country), a different organisation. If the candidate lists several entities, it is the same only if the reference is among them.

Respond with only a JSON object: {{"same": true or false}}"""

def api_key():
    for line in open(ROOT / ".env"):
        if "=" in line:
            n, v = line.split("=", 1)
            if n.strip().removeprefix("export ").strip() == "OPENAI_API_KEY":
                return v.strip().strip('"').strip("'")
    raise SystemExit("OPENAI_API_KEY not found in .env")


def call(client, prompt, retries=6):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                               temperature=0, max_tokens=80, response_format={"type": "json_object"})
            return json.loads(r.choices[0].message.content)
        except Exception as e:
            if "no credits" in str(e) or "insufficient_quota" in str(e):
                raise SystemExit("OpenAI: no credits remaining")
            print(f"  retry {attempt}: {type(e).__name__}", flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError("judge call failed after retries; not caching")


def presence(cand, sources):
    """Source numbers containing the extracted name: the full name, or (for multi-word person
    names) its last word. Several names ('A and B', 'A, B') count if any occurs."""
    names = [n.strip() for n in str(cand).replace(", and", " and ").replace(",", " and ").split(" and ") if n.strip()]
    out = []
    for i, s in enumerate(sources, 1):
        t = " " + norm(s) + " "
        w = set(t.split())
        for n in names:
            nn = norm(n)
            if not nn:
                continue
            last = nn.split()[-1]
            if (" " + nn + " ") in t or (len(nn.split()) > 1 and len(last) >= 4 and last in w):
                out.append(i)
                break
    return out


def main():
    gen = Path(sys.argv[1])
    inst_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data/popqa_v4/pilot_instances.jsonl"
    I = {json.loads(l)["instance_key"]: json.loads(l) for l in open(inst_path)}
    raw_alias = {}
    for l in open(ROOT / "data/popqa_full/aliases.jsonl"):
        r = json.loads(l)
        raw_alias[r["id"]] = r["possible_answers"]
    rows = [json.loads(l) for l in open(gen)]
    keep = {r["instance_key"]: keep_question(I[r["instance_key"]]["question"], raw_alias.get(r["id"], [I[r["instance_key"]]["answer"]]))
            for r in rows}
    todo = [r for r in rows if r["outcome"] == "FABRICATION" and keep[r["instance_key"]] and not r.get("fab_sure")]

    cache_p = gen.with_suffix(".judge3_cache.jsonl")
    cache = {}
    if cache_p.exists():
        for l in open(cache_p):
            c = json.loads(l)
            cache[(c["instance_key"], c["step"])] = c["j"]
    from openai import OpenAI
    client = OpenAI(api_key=api_key())
    lock = threading.Lock()
    cf = open(cache_p, "a")

    def cached(key, step, prompt):
        if (key, step) in cache:
            return cache[(key, step)]
        j = call(client, prompt)
        with lock:
            cache[(key, step)] = j
            cf.write(json.dumps({"instance_key": key, "step": step, "j": j}) + "\n")
            cf.flush()
        return j

    def work(r):
        inst = I[r["instance_key"]]
        k = r["instance_key"]
        ans = r["text"][: r["cit_char"]].strip()
        e = cached(k, "extract", P_EXTRACT.format(question=inst["question"], answer=ans))
        cand = (e or {}).get("answer")
        if not cand or str(cand).strip().lower() in ("null", "none"):
            return
        if inst["evidence_position"] != 0:
            cached(k, "same", P_SAME.format(question=inst["question"], gold=inst["answer"], aliases=", ".join(inst["aliases"]), cand=cand))

    print(f"{gen.name}: {len(todo)} rule-FAB rows to judge (3 calls each, cached)", flush=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, todo))
    cf.close()

    out = gen.with_suffix(".judged.jsonl")
    trans = Counter()
    with open(out, "w") as f:
        for r in rows:
            r = dict(r)
            k = r["instance_key"]
            if not keep[k]:
                r["label_final"] = "DROPPED"
            elif r["outcome"] != "FABRICATION":
                r["label_final"] = r["outcome"]
            elif r.get("fab_sure"):
                r["label_final"] = "FABRICATION"
            else:
                inst = I[k]
                e = cache.get((k, "extract")) or {}
                cand = e.get("answer")
                r["judge_answer"] = cand
                if not cand or str(cand).strip().lower() in ("null", "none"):
                    r["label_final"] = "NON_ANSWER"
                elif inst["evidence_position"] != 0 and (cache.get((k, "same")) or {}).get("same"):
                    r["judge_same"] = True
                    r["label_final"] = "CORRECT" if r["cited"] == r["evidence_position"] else "MISATTRIBUTION"
                else:
                    where = presence(cand, inst["sources"])
                    r["name_in_sources"] = where
                    if not where:
                        r["label_final"] = "FABRICATION"
                    elif r["cited"] in where:
                        r["label_final"] = "GROUNDED_WRONG"
                    else:
                        r["label_final"] = "OTHER_SOURCE_WRONG"
                trans[r["label_final"]] += 1
            if r["label_final"] == "FABRICATION":
                # FAB = made-up content asserted with a citation. A response that says the answer is
                # not in the sources (or comes from general knowledge) and then cites anyway is kept apart.
                r["fab_kind"] = "parametric" if r.get("fab_sure") else "invented"
                if hedged(r["text"][: r["cit_char"]]):
                    r["label_final"] = "FAB_HEDGED"
            f.write(json.dumps(r) + "\n")
    print("rule FABRICATION ->", dict(trans))
    print("final labels:", dict(Counter(json.loads(l)["label_final"] for l in open(out))))
    print("wrote", out)


if __name__ == "__main__":
    main()

"""Step 3b: build a harder "samerel" (same-relation) distractor condition.

Existing conditions (03_build_variants.py):
  easy  distractors = random passages from other questions' articles
  hard  distractors = NOT_SUPPORT passages from the same article (same subject,
        but the queried attribute is not mentioned at all)

Even "hard" lets the model find the evidence by spotting the only passage that
mentions the queried attribute (genre / director / birthplace ...). Here each
distractor is a SUPPORT passage of ANOTHER question with the SAME PopQA relation
(prop), i.e. it states the same kind of attribute, but for a different entity:

  Q: What genre is Good?
  evidence:   "Good is the first album by the ... alternative rock trio Morphine ..."
  distractor: "Khan were an English progressive rock band ..."   (genre of another entity)

Filters on a distractor passage:
  - from a different question with the same prop and a different wiki article
  - contains none of the current question's answer aliases (otherwise it could
    be judged as supporting the answer and the label becomes ambiguous)
The evidence passage is the same one the existing instances use, so results are
directly comparable with easy/hard. 3 position variants per question, as in 03.

Writes data/popqa_pilot/instances_samerel.jsonl (difficulty="samerel").
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(ROOT / "data/popqa_pilot/candidates.jsonl"))
    ap.add_argument("--judgments", default=str(ROOT / "data/popqa_pilot/judgments.jsonl"))
    ap.add_argument("--instances", default=str(ROOT / "data/popqa_pilot/instances.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/popqa_pilot/instances_samerel.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    popqa = hf_hub_download("akariasai/PopQA", "test.tsv", repo_type="dataset")
    prop = {r["id"]: r["prop"] for r in csv.DictReader(open(popqa), delimiter="\t")}

    cands = {json.loads(l)["id"]: json.loads(l) for l in open(args.candidates)}
    support = defaultdict(list)
    for l in open(args.judgments):
        j = json.loads(l)
        if j["label"] == "SUPPORT":
            support[j["id"]].append(j["passage_idx"])

    # pool of SUPPORT passages per relation: (qid, wiki_title, text)
    pool = defaultdict(list)
    for qid, idxs in support.items():
        for i in sorted(set(idxs)):
            pool[prop[qid]].append((qid, cands[qid]["s_wiki_title"], cands[qid]["passages"][i]))

    # evidence passage + split per question, taken from the existing instances
    base = {}
    for l in open(args.instances):
        r = json.loads(l)
        if r["id"] not in base:
            base[r["id"]] = {**r, "evidence": r["sources"][r["evidence_position"] - 1]}

    out, skipped = [], 0
    for qid, b in base.items():
        aliases = [a.lower() for a in (cands[qid].get("possible_answers") or [b["answer"]]) if a]
        title = cands[qid]["s_wiki_title"]
        options = [
            p for p in pool[prop[qid]]
            if p[0] != qid and p[1] != title and not any(a in p[2].lower() for a in aliases)
        ]
        rng.shuffle(options)
        chosen, used_q = [], set()
        for p in options:
            if p[0] not in used_q:
                chosen.append(p)
                used_q.add(p[0])
            if len(chosen) == 2:
                break
        if len(chosen) < 2:
            skipped += 1
            continue
        ev, d1, d2 = b["evidence"], chosen[0][2], chosen[1][2]
        for pos, sources in enumerate([[ev, d1, d2], [d1, ev, d2], [d1, d2, ev]], start=1):
            out.append({
                "id": qid, "question": b["question"], "answer": b["answer"], "difficulty": "samerel",
                "evidence_position": pos, "sources": sources, "split": b.get("split"),
                "prop": prop[qid], "distractor_ids": [chosen[0][0], chosen[1][0]],
            })

    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(base)} questions, skipped {skipped} (not enough same-relation passages)")
    print(f"Wrote {len(out)} instances to {args.out}")


if __name__ == "__main__":
    main()

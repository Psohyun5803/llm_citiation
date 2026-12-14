"""Build v4 instances (CPU): K=5 sources, one alias-containing evidence, 4 answer-free same-article distractors.

Evidence: a passage judged SUPPORT (data/popqa_full/judgments.jsonl) that contains an alias.
Distractors: passages of the same article containing no alias (NOT_SUPPORT ones first).
Distractors also contain no distinctive alias word (len >= 4, e.g. the surname).
Only single-entity relations (common.KEEP_RELATIONS). Questions with fewer than 4 such passages are skipped. Split = data/popqa_full/splits.json.
Each question gets ONE instance with a uniformly random evidence position (seeded),
unless --all-positions.

  venv/bin/python src/popqa_v4/01_build.py --split train --n 1000 --out data/popqa_v4/pilot_instances.jsonl
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import K, KEEP_RELATIONS, alias_tokens, clean_aliases, has_alias, has_token, keep_question, relation  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
F = ROOT / "data/popqa_full"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "test", "all"])
    ap.add_argument("--n", type=int, default=0, help="number of questions (0 = all eligible)")
    ap.add_argument("--all-positions", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--relations", nargs="+", default=list(KEEP_RELATIONS))
    ap.add_argument("--unanswerable", action="store_true",
                    help="K answer-free passages, no evidence (evidence_position 0): any answer + citation is unsupported")
    ap.add_argument("--same-questions", default=None,
                    help="instances file: build only for these question ids (paired with the answerable set)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    splits = json.load(open(F / "splits.json"))
    split_of = {q: s for s in ("train", "test") for q in splits[s]}
    J = {}
    for l in open(F / "judgments.jsonl"):
        j = json.loads(l)
        J[(j["id"], j["passage_idx"])] = j["label"]

    skip = Counter()
    pool = []
    for l in open(F / "candidates.jsonl"):
        c = json.loads(l)
        s = split_of.get(c["id"])
        if s is None:
            skip["no split"] += 1
            continue
        if a.split != "all" and s != a.split:
            continue
        rel = relation(c["question"])
        if rel not in a.relations:
            skip[f"relation {rel}"] += 1
            continue
        if not keep_question(c["question"], c["possible_answers"]):
            skip["reverse-capital / answer in question"] += 1
            continue
        al = clean_aliases(c["possible_answers"], c["question"])
        tk = alias_tokens(al, c["question"])
        if not al or not tk:
            skip["no usable alias"] += 1
            continue
        P = c["passages"]
        ev = [i for i, p in enumerate(P) if J.get((c["id"], i)) == "SUPPORT" and has_alias(p, al)]
        # distractors: no alias AND no distinctive alias word (surname etc.)
        free = [i for i, p in enumerate(P) if not has_alias(p, al) and not has_token(p, tk) and len(set(P[i].split())) > 20]
        if not ev:
            skip["no alias evidence"] += 1
            continue
        ns = [i for i in free if J.get((c["id"], i)) == "NOT_SUPPORT"]
        other = [i for i in free if i not in ns]
        rng.shuffle(ns)
        rng.shuffle(other)
        need = K if a.unanswerable else K - 1
        dist = (ns + other)[:need]
        if len(dist) < need:
            skip[f"< {need} answer-free passages"] += 1
            continue
        pool.append((c, al, tk, rel, P[rng.choice(ev)], [P[i] for i in dist], s))
    if a.same_questions:
        want = list(dict.fromkeys(json.loads(l)["id"] for l in open(a.same_questions)))
        byid = {p[0]["id"]: p for p in pool}
        missing = [q for q in want if q not in byid]
        pool = [byid[q] for q in want if q in byid]
        print(f"paired: {len(pool)} of {len(want)} questions ({len(missing)} lack enough answer-free passages / filtered)")
    else:
        rng.shuffle(pool)
    if a.n:
        pool = pool[: a.n]

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w") as f:
        for c, al, tk, rel, ev, dist, s in pool:
            positions = [0] if a.unanswerable else (range(1, K + 1) if a.all_positions else [rng.randint(1, K)])
            for e in positions:
                src = list(dist)
                if e:
                    src.insert(e - 1, ev)
                f.write(json.dumps({"instance_key": f"{c['id']}::v4{'u' if e == 0 else ''}::{e}", "id": c["id"], "question": c["question"],
                                    "answer": c["possible_answers"][0], "aliases": al, "alias_tokens": tk, "relation": rel, "evidence_position": e,
                                    "sources": src, "split": s}, ensure_ascii=False) + "\n")
                n += 1
    print(f"eligible questions {len(pool)} (after --n) | skipped {dict(skip)} | wrote {n} instances -> {a.out}")


if __name__ == "__main__":
    main()

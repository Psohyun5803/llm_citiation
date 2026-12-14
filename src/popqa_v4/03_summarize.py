"""Summarize v4 pilot generations: format compliance, label distribution, position bias,
teacher-forced reproducibility, and example responses per label for manual checking.

  venv/bin/python src/popqa_v4/03_summarize.py data/popqa_v4/pilot_gen_raw.jsonl data/popqa_v4/pilot_gen_chat.jsonl
"""

import json
import random
import sys
from collections import Counter, defaultdict

LABELS = ("CORRECT", "MISATTRIBUTION", "FABRICATION", "FAB_OOR", "REFUSAL", "NO_CITATION")


def pct(a, b):
    return f"{a}/{b} ({100 * a / max(b, 1):.1f}%)"


def main():
    for p in sys.argv[1:]:
        xs = [json.loads(l) for l in open(p)]
        n = len(xs)
        print("=" * 100 + f"\n{p}  rows {n}\n" + "=" * 100)
        c = Counter(x["outcome"] for x in xs)
        for k in LABELS:
            print(f"  {k:15s} {pct(c[k], n)}")
        err = c["MISATTRIBUTION"] + c["FABRICATION"]
        cited = c["CORRECT"] + err
        print(f"  error rate among in-range answer citations: {pct(err, cited)}  (MIS {c['MISATTRIBUTION']}, FAB {c['FABRICATION']})")
        print(f"  answer_correct overall {pct(sum(x['answer_correct'] for x in xs), n)}")
        print(f"  response has >1 citation marker: {pct(sum(x['text'].count('[') > 1 for x in xs), n)}")
        print(f"  teacher-forced reproducible up to citation (tf_ok): {pct(sum(bool(x['tf_ok']) for x in xs), n)}  by label: "
              + "  ".join(f"{k[:4]} {pct(sum(bool(x['tf_ok']) for x in xs if x['outcome'] == k), c[k])}" for k in LABELS if c[k]))
        pos = defaultdict(Counter)
        for x in xs:
            pos[x["evidence_position"]][x["outcome"]] += 1
        print("  by evidence position:")
        for e in sorted(pos):
            m = sum(pos[e].values())
            print(f"    ev {e} n {m:4d}  " + "  ".join(f"{k[:4]} {100 * pos[e][k] / m:5.1f}%" for k in LABELS))
        rel = defaultdict(Counter)
        for x in xs:
            rel[x.get("relation")][x["outcome"]] += 1
        print("  by relation:")
        for r in sorted(rel, key=lambda r: -sum(rel[r].values())):
            m = sum(rel[r].values())
            print(f"    {str(r):13s} n {m:4d}  " + "  ".join(f"{k[:4]} {100 * rel[r][k] / m:5.1f}%" for k in LABELS))
        flag = [x for x in xs if x["outcome"] == "MISATTRIBUTION" and x.get("cited_has_alias_token")]
        print(f"  MIS whose cited source contains a gold-answer word (should be 0 by construction): {len(flag)}")
        cc = Counter(x["cited"] for x in xs if x["cited"])
        print("  cited number distribution:", dict(sorted(cc.items())))
        rng = random.Random(0)
        for k in ("MISATTRIBUTION", "FABRICATION", "REFUSAL", "NO_CITATION"):
            v = [x for x in xs if x["outcome"] == k]
            for x in rng.sample(v, min(4, len(v))):
                print(f"   [{k[:4]} ev {x['evidence_position']} cited {x['cited']}] {x['text'][:220]!r}")


if __name__ == "__main__":
    main()

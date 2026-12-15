"""Build the train/test analysis files from judged outcomes (05b -> 05c output).

Keeps rows labelled CORRECT / MISATTRIBUTION / FABRICATION whose answer citation
(chosen by 05b) points to source 1..3, and for each row:
  cited_position       = the answer citation's source number
  generated_text       = response truncated right after that answer citation "[N]"
                         (later scripts read the citation digit as the last [N])
  generated_text_full  = the untruncated response
  distractor_source    = easy | hard_same | hard_mixed | hard_fallback (from --meta)
Split comes from the instance's "split" field (question-level split of 03).

  venv/bin/python src/popqa_pilot/make_analysis_split.py \
      --outcomes data/popqa_qwen/outcomes_v3.jsonl --out-prefix data/popqa_qwen/outcomes_v3_analysis
"""

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
KEEP = ("CORRECT", "MISATTRIBUTION", "FABRICATION")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcomes", required=True)
    ap.add_argument("--out-prefix", required=True, help="writes <prefix>_train.jsonl and <prefix>_test.jsonl")
    ap.add_argument("--meta", default=str(ROOT / "data/popqa_full/instance_meta.jsonl"))
    args = ap.parse_args()

    meta = {}
    if Path(args.meta).exists():
        for l in open(args.meta):
            m = json.loads(l)
            meta[m["instance_key"]] = m["distractor_source"]
    out = {s: open(f"{args.out_prefix}_{s}.jsonl", "w") for s in ("train", "test")}
    cnt = Counter()
    for l in open(args.outcomes):
        r = json.loads(l)
        ac = r.get("answer_citation") or {}
        k = ac.get("cited_position")
        if r.get("citation_outcome") not in KEEP or k not in (1, 2, 3):
            continue
        full = r["generated_text"]
        end = ac["char_start"] + len(f"[{k}]")
        assert full[ac["char_start"]:end] == f"[{k}]", (r["instance_key"], full[ac["char_start"]:end])
        row = {**r, "cited_position": k, "generated_text": full[:end], "generated_text_full": full,
               "distractor_source": meta.get(r["instance_key"], "easy" if r["difficulty"] == "easy" else "")}
        out[r["split"]].write(json.dumps(row, ensure_ascii=False) + "\n")
        cnt[(r["split"], r["citation_outcome"])] += 1
    for s in out:
        out[s].close()
        print(f"{s}: " + "  ".join(f"{o} {cnt[(s, o)]}" for o in KEEP) + f"  -> {args.out_prefix}_{s}.jsonl")


if __name__ == "__main__":
    main()

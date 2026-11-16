"""Judge which sources support the answer for rows that never got that judgment.

05c only asked "which sources support the attributed content" (supported_by) for
rows whose v2 label was MISATTRIBUTION. For CORRECT rows we only know that the cited
source supports the answer, not whether another source does too. Evaluating a
citation that an intervention switched to another source needs that, so this script
runs the exact 05c prompt (gpt-4o-mini) on those rows.

Input rows: CORRECT rows of the analysis split (default test); the full response text
is taken from llama_outcomes_v3.jsonl (the analysis file keeps a truncated copy).
Output: one JSON line per instance_key {instance_key, refusal, supported_by};
appended as results arrive, so a rerun only judges rows not done yet. Failed calls are
not written (a rerun retries them). OPENAI_API_KEY is read from .env, never printed.

  venv/bin/python src/popqa_pilot/29_judge_supported_by.py --split test
"""

import argparse
import importlib.util
import json
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
_s = importlib.util.spec_from_file_location("p5c", Path(__file__).with_name("05c_split_misattribution.py"))
p5c = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p5c)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out or ROOT / f"data/popqa_full/supported_by_{args.split}_correct.jsonl")

    keys = {json.loads(l)["instance_key"] for l in open(ROOT / f"data/popqa_full/llama_outcomes_v3_analysis_{args.split}.jsonl")
            if json.loads(l)["citation_outcome"] == "CORRECT"}
    rows = [r for r in (json.loads(l) for l in open(ROOT / "data/popqa_full/llama_outcomes_v3.jsonl"))
            if r["instance_key"] in keys]
    done = set()
    if out.exists():
        for l in open(out):
            try:
                done.add(json.loads(l)["instance_key"])
            except json.JSONDecodeError:
                pass
    todo = [r for r in rows if r["instance_key"] not in done]
    print(f"{len(rows)} CORRECT rows in {args.split}; {len(done)} done; judging {len(todo)} with {args.model}", flush=True)
    if not todo:
        return

    load_key()
    from openai import OpenAI
    client = OpenAI()
    lock = threading.Lock()
    f = open(out, "a")
    n_ok = n_err = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(p5c.judge, client, p5c.build_prompt(r), len(r["sources"]), args.model): r for r in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            r, j = futs[fu], fu.result()
            if j is None:
                n_err += 1
            else:
                with lock:
                    f.write(json.dumps({"instance_key": r["instance_key"], **j}) + "\n")
                    f.flush()
                n_ok += 1
            if i % 500 == 0:
                print(f"  {i}/{len(todo)} (ok {n_ok}, failed {n_err})", flush=True)
    f.close()
    res = [json.loads(l) for l in open(out)]
    print(f"done: ok {n_ok}, failed {n_err} (rerun to retry failures)")
    print("number of supporting sources:", dict(Counter(len(r["supported_by"]) for r in res)),
          "| refusal:", sum(r["refusal"] for r in res))


if __name__ == "__main__":
    main()

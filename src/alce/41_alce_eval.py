"""Score ALCE steering generations (results/alce_steer/{dataset}.*.jsonl) with the official ALCE eval code.

Uses third_party/ALCE/eval.py unchanged (sentence split, at_most_citations=3, citation recall /
precision rules, str_em, QAMPARI P/R/F1). Only the NLI call differs by --judge:
  true  official TRUE model (google/t5_xxl_true_nli_mixture), loaded by eval.py itself
  gpt   gpt-4o-mini, temperature 0, same premise/hypothesis question; cached + prefetched in parallel
        (OPENAI_API_KEY read from ./.env in-process)
Also reports citation-level intervention statistics from the generation events.

  venv/bin/python src/alce/41_alce_eval.py --dataset qampari --judge gpt
"""
import argparse
import copy
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/alce_steer"
sys.path.insert(0, str(ROOT / "third_party/ALCE"))

PROMPT = """Premise:
{p}

Hypothesis:
{h}

Is the hypothesis fully entailed by (supported by) the premise? Judge only from the premise text. Respond with only a JSON object: {{"entailed": true or false}}"""


def api_key():
    for line in open(ROOT / ".env"):
        if "=" in line:
            n, v = line.split("=", 1)
            if n.strip().removeprefix("export ").strip() == "OPENAI_API_KEY":
                return v.strip().strip('"').strip("'")
    raise SystemExit("OPENAI_API_KEY not found in .env")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["asqa", "qampari"])
    ap.add_argument("--judge", required=True, choices=["gpt", "true"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    import eval as ev                                      # third_party/ALCE/eval.py
    qampari = a.dataset == "qampari"

    recs = [json.loads(l) for f in sorted(OUT.glob(f"{a.dataset}.*.jsonl")) for l in open(f)]
    conds = list(recs[0]["gen"])
    print(f"{a.dataset}: {len(recs)} questions, conditions {conds}", flush=True)

    def data_for(c):
        out = []
        for r in recs:
            d = {k: v for k, v in r.items() if k != "gen"}
            d["output"] = r["gen"][c]["output"].strip().split("\n")[0]
            out.append(d)
        return out

    if a.judge == "gpt":
        from openai import OpenAI
        client = OpenAI(api_key=api_key())
        cache_p = OUT / "nli_cache_gpt.jsonl"
        cache = {}
        if cache_p.exists():
            for l in open(cache_p):
                c = json.loads(l)
                cache[c["k"]] = c["v"]
        lock = threading.Lock()
        cf = open(cache_p, "a")

        def key(p, h):
            return hashlib.sha1((p + "\x00" + h).encode()).hexdigest()

        def call(p, h):
            k = key(p, h)
            if k in cache:
                return cache[k]
            v = None
            for attempt in range(8):
                try:
                    r = client.chat.completions.create(
                        model="gpt-4o-mini", temperature=0, max_tokens=20, response_format={"type": "json_object"},
                        messages=[{"role": "user", "content": PROMPT.format(p=p, h=h)}])
                    v = int(bool(json.loads(r.choices[0].message.content).get("entailed")))
                    break
                except Exception as e:
                    if "no credits" in str(e) or "insufficient_quota" in str(e):
                        raise SystemExit("OpenAI: no credits remaining")
                    print(f"  retry {attempt}: {type(e).__name__}", flush=True)
                    time.sleep(2 ** attempt)
            if v is None:
                raise RuntimeError("NLI call failed after retries; not caching")
            with lock:
                cache[k] = v
                cf.write(json.dumps({"k": k, "v": v}) + "\n")
                cf.flush()
            return v

        # prefetch every (premise, hypothesis) pair compute_autoais can ask for (superset), in parallel
        def fmt(doc):
            return "Title: %s\n%s" % (doc["title"], doc["text"])

        pairs = set()
        for c in conds:
            for item in data_for(c):
                if qampari:
                    sents = [item["question"] + " " + x.strip()
                             for x in item["output"].rstrip().rstrip(".").rstrip(",").split(",")]
                else:
                    sents = ev.sent_tokenize(item["output"])
                for s in sents:
                    t = ev.remove_citations(s).strip()
                    ref = [int(r[1:]) - 1 for r in re.findall(r"\[\d+", s)]
                    if not ref or any(x >= len(item["docs"]) for x in ref):
                        continue
                    ref = ref[:3]
                    pairs.add(("\n".join(fmt(item["docs"][i]) for i in ref), t))
                    if len(ref) > 1:
                        for i in ref:
                            pairs.add((fmt(item["docs"][i]), t))
                            rest = [j for j in ref if j != i]
                            pairs.add(("\n".join(fmt(item["docs"][j]) for j in rest), t))
        todo = [p for p in pairs if key(*p) not in cache]
        print(f"NLI pairs {len(pairs)}, to query {len(todo)}", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            for n, _ in enumerate(ex.map(lambda p: call(*p), todo)):
                if n % 1000 == 0:
                    print(f"  {n}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)
        ev._run_nli_autoais = lambda passage, claim: call(passage, claim)
        ev.autoais_model = object()                        # skip loading TRUE

    res = {}
    for c in conds:
        data = data_for(c)
        norm = copy.deepcopy(data)
        for d in norm:
            d["output"] = ev.remove_citations(d["output"])
        r = {"length": ev.compute_len(norm)}
        r["str_em"], r["str_hit"] = ev.compute_str_em(norm) if not qampari else (None, None)
        if qampari:
            r.update(ev.compute_qampari_f1(norm))
        r.update(ev.compute_autoais(data, qampari=qampari, at_most_citations=3))
        evs = [e for x in recs for e in x["gen"][c]["events"]]
        if evs:
            r["n_cite_events"] = len(evs)
            r["steered_frac"] = sum(e["steered"] for e in evs) / len(evs)
            r["digit_changed_frac"] = sum(e["new_digit"] != e["base_digit"] for e in evs) / len(evs)
        res[c] = {k: (float(v) if v is not None else None) for k, v in r.items()}
        print(c, json.dumps(res[c]), flush=True)
    json.dump(res, open(OUT / f"eval_{a.judge}_{a.dataset}.json", "w"), indent=1)
    print(f"wrote {OUT / f'eval_{a.judge}_{a.dataset}.json'}")


if __name__ == "__main__":
    main()

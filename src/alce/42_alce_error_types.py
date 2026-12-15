"""Classify ALCE citation-recall failures by type, and check whether the reader/detector could have fixed them.

Per statement (ALCE's own split: sentences for ASQA, comma items for QAMPARI), with cited docs (<=3):
  OK        joint cited docs entail the statement (ALCE citation recall = 1)
  NOCITE    no citation
  MIS       not supported by cited docs, but some single uncited doc among the 5 entails it
  COMBINE   no single doc entails it, but all 5 docs together do
  FAB       even all 5 docs together do not entail it
NLI = gpt-4o-mini, same prompt and cache as 41_alce_eval.py.
For MIS statements, the citation events of the generation (one per '[') are aligned to the statement's
citations to see the reader target, the detector p_mis/p_fab, and whether gating would have steered.

  venv/bin/python src/alce/42_alce_error_types.py --dataset asqa
"""
import argparse
import importlib.util
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/alce_steer"
sys.path.insert(0, str(ROOT / "third_party/ALCE"))
spec = importlib.util.spec_from_file_location("e41", ROOT / "src/alce/41_alce_eval.py")
e41 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e41)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["asqa", "qampari"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    import eval as ev
    import hashlib
    import threading
    import time
    from openai import OpenAI
    qampari = a.dataset == "qampari"
    recs = [json.loads(l) for f in sorted(OUT.glob(f"{a.dataset}.*.jsonl")) for l in open(f)]
    conds = list(recs[0]["gen"])

    client = OpenAI(api_key=e41.api_key())
    cache_p = OUT / "nli_cache_gpt.jsonl"
    cache = {}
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
                    messages=[{"role": "user", "content": e41.PROMPT.format(p=p, h=h)}])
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

    def fmt(d):
        return "Title: %s\n%s" % (d["title"], d["text"])

    # build statements
    stmts = []                                   # dicts
    for c in conds:
        for qi, r in enumerate(recs):
            out = r["gen"][c]["output"].strip().split("\n")[0]
            events = r["gen"][c].get("events", [])
            if qampari:
                raw = out.rstrip().rstrip(".").rstrip(",").split(",")
                sents = [(r["question"] + " " + x.strip(), x) for x in raw]
            else:
                sents = [(s, s) for s in ev.sent_tokenize(out)]
            n_marks = len(re.findall(r"\[\d+", out))
            aligned = n_marks == len(events)
            ei = 0
            for s, src in sents:
                refs_all = [int(x[1:]) - 1 for x in re.findall(r"\[\d+", src)]
                ev_s = events[ei:ei + len(refs_all)] if aligned else []
                ei += len(refs_all)
                docs = r["docs"][:5]
                refs = [x for x in refs_all if 0 <= x < len(docs)][:3]
                stmts.append(dict(cond=c, qi=qi, text=ev.remove_citations(s).strip(), refs=refs,
                                  events=ev_s, ndocs=len(docs)))

    # queries
    jobs = set()
    for st in stmts:
        docs = recs[st["qi"]]["docs"][:5]
        if st["refs"]:
            jobs.add(("\n".join(fmt(docs[i]) for i in st["refs"]), st["text"]))
        for i in range(len(docs)):
            jobs.add((fmt(docs[i]), st["text"]))
        jobs.add(("\n".join(fmt(d) for d in docs), st["text"]))
    todo = [j for j in jobs if key(*j) not in cache]
    print(f"{a.dataset}: {len(stmts)} statements, NLI pairs {len(jobs)}, to query {len(todo)}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for n, _ in enumerate(ex.map(lambda p: call(*p), todo)):
            if n % 2000 == 0:
                print(f"  {n}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)

    res = {}
    for c in conds:
        cnt = Counter()
        mis_diag = Counter()
        for st in (s for s in stmts if s["cond"] == c):
            docs = recs[st["qi"]]["docs"][:5]
            single = [cache[key(fmt(d), st["text"])] for d in docs]
            allv = cache[key("\n".join(fmt(d) for d in docs), st["text"])]
            if not st["refs"]:
                t = "NOCITE"
                t2 = "NOCITE_supportable" if (allv or any(single)) else "NOCITE_unsupported"
                cnt[t2] += 1
            elif cache[key("\n".join(fmt(docs[i]) for i in st["refs"]), st["text"])]:
                t = "OK"
            elif any(single[i] for i in range(len(docs)) if i not in st["refs"]):
                t = "MIS"
                good = {i for i in range(len(docs)) if single[i]}
                if st["events"]:
                    e0 = st["events"][0]
                    mis_diag["aligned"] += 1
                    mis_diag["base_digit_in_good"] += (e0["base_digit"] - 1) in good
                    mis_diag["reader_target_in_good"] += (e0["target"] - 1) in good
                    gate = e0["p_mis"] >= 0.5 and e0["p_mis"] >= e0["p_fab"]
                    mis_diag["detector_flag"] += gate
                    mis_diag["flag_and_target_good"] += gate and (e0["target"] - 1) in good
            elif allv:
                t = "COMBINE"
            else:
                t = "FAB"
            cnt[t] += 1
        n = sum(cnt[k] for k in ["OK", "NOCITE", "MIS", "COMBINE", "FAB"])
        res[c] = {"n_statements": n, **{k: cnt[k] / n for k in sorted(cnt)}, "mis_diag": dict(mis_diag)}
        print(c, json.dumps(res[c]), flush=True)

    # detector false-positive view (base): among OK statements, how often gate fires
    fp = Counter()
    for st in (s for s in stmts if s["cond"] == conds[0] and s["events"] and s["refs"]):
        docs = recs[st["qi"]]["docs"][:5]
        if cache[key("\n".join(fmt(docs[i]) for i in st["refs"]), st["text"])]:
            e0 = st["events"][0]
            fp["ok"] += 1
            fp["ok_flagged"] += e0["p_mis"] >= 0.5 and e0["p_mis"] >= e0["p_fab"]
            fp["ok_target_differs"] += e0["target"] != e0["base_digit"]
    res["base_ok_detector"] = dict(fp)
    print("base OK:", dict(fp))
    json.dump(res, open(OUT / f"error_types_{a.dataset}.json", "w"), indent=1)
    print("wrote", OUT / f"error_types_{a.dataset}.json")


if __name__ == "__main__":
    main()

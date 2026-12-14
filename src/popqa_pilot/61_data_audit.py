"""Audit of the PopQA citation dataset and its label / analysis-file chain (CPU only, no API).

  A. instance construction  (data/popqa_full/instances.jsonl, aliases, splits)
  B. generation + judged outcome distribution (llama_outcomes_v3.jsonl)
  C. label versions: v1 (last [N], 05) -> v2 (05b) -> v3 (05c), judge self-consistency
  D. rule-based check of the judge labels (alias string in cited / evidence / other sources)
  E. analysis files: popqa_full vs llama_reference, attn npz (pre-fix / fixed), internals chunks
  F. regeneration reproducibility (results/llama31_8b_fixed/regen/outcomes_v3_base.jsonl)

  venv/bin/python src/popqa_pilot/61_data_audit.py > results/data_audit.log
"""

import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
F = ROOT / "data/popqa_full"
OUTC = ("CORRECT", "MISATTRIBUTION", "FABRICATION")


def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def has(text, aliases):
    t = " " + norm(text) + " "
    return any((" " + a + " ") in t for a in aliases if a)


def pct(a, b):
    return f"{a}/{b} ({100 * a / max(b, 1):.1f}%)"


def section(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


def main():
    inst = jl(F / "instances.jsonl")
    aliases = {r["id"]: [norm(a) for a in r["possible_answers"]] for r in jl(F / "aliases.jsonl")}
    meta = {r["instance_key"]: r["distractor_source"] for r in jl(F / "instance_meta.jsonl")}
    key = lambda r: f"{r['id']}::{r['difficulty']}::{r['evidence_position']}"

    # ------------------------------------------------------------------ A
    section("A. instance construction")
    qids = Counter(r["id"] for r in inst)
    print(f"instances {len(inst)}  questions {len(qids)}  per-question count {Counter(qids.values())}")
    sp = defaultdict(set)
    for r in inst:
        sp[r["split"]].add(r["id"])
    print("split questions", {k: len(v) for k, v in sp.items()}, " overlap train/test:", len(sp["train"] & sp["test"]))
    print("distractor_source", Counter(meta.values()))
    print("relation (question template) top:", Counter(re.sub(r" (is|was|of|in) .*", "", r["question"]) for r in inst if r["evidence_position"] == 1 and r["difficulty"] == "easy").most_common(8))
    # alias string presence
    stat = defaultdict(Counter)
    for r in inst:
        al = aliases.get(r["id"], [norm(r["answer"])])
        e = r["evidence_position"] - 1
        ds = meta.get(key(r), r["difficulty"])
        stat[ds]["n"] += 1
        stat[ds]["ev_has"] += has(r["sources"][e], al)
        stat[ds]["dist_has"] += any(has(s, al) for i, s in enumerate(r["sources"]) if i != e)
        stat[ds]["dup"] += len(set(r["sources"])) < 3
    print("\nalias string present (normalized match):")
    for ds, c in stat.items():
        print(f"  {ds:14s} n {c['n']:6d}  evidence contains answer {pct(c['ev_has'], c['n'])}  "
              f"a distractor contains answer {pct(c['dist_has'], c['n'])}  duplicate sources {c['dup']}")

    # ------------------------------------------------------------------ B
    section("B. outcome distribution (final label, llama_outcomes_v3)")
    out = jl(F / "llama_outcomes_v3.jsonl")
    print(f"rows {len(out)}  (instances {len(inst)}; missing {len({key(r) for r in inst} - {r['instance_key'] for r in out})})")
    lab = Counter(r["citation_outcome"] for r in out)
    for k, v in lab.most_common():
        print(f"  {k:15s} {pct(v, len(out))}")
    by = defaultdict(Counter)
    for r in out:
        by[(r["split"], meta.get(r["instance_key"], r["difficulty"]))][r["citation_outcome"]] += 1
    print("\nby split x distractor source:")
    for k in sorted(by):
        c = by[k]
        n = sum(c.values())
        print(f"  {k[0]:5s} {k[1]:14s} n {n:6d} " + " ".join(f"{o[:4]} {100 * c[o] / n:5.1f}%" for o in OUTC + ("NO_CITATION", "ERROR")))
    pos = defaultdict(Counter)
    for r in out:
        ac = r.get("answer_citation") or {}
        pos[r["evidence_position"]][ac.get("cited_position")] += 1
    print("\nevidence position -> cited position (answer citation):")
    for e in sorted(pos):
        n = sum(pos[e].values())
        print(f"  ev {e}: " + "  ".join(f"{k}:{100 * v / n:.1f}%" for k, v in sorted(pos[e].items(), key=lambda x: str(x[0]))))

    # ------------------------------------------------------------------ C
    section("C. label versions and judge consistency")
    t = Counter((r.get("citation_outcome_v1"), r.get("citation_outcome_v2"), r["citation_outcome"]) for r in out)
    print("v1 (last [N]) -> v2 (05b) -> v3 (05c), top transitions:")
    for k, v in t.most_common(16):
        print(f"  {str(k[0]):15s} -> {str(k[1]):15s} -> {k[2]:15s} {v}")
    inc = Counter()
    for r in out:
        j2 = r.get("judge_v2") or {}
        j3 = r.get("judge_v3") or {}
        o = r["citation_outcome"]
        if o in OUTC:
            inc[f"{o} answer_correct=False"] += j2.get("answer_correct") is False
            inc[f"{o} n"] += 1
        if o == "MISATTRIBUTION" and j3:
            ev = r["evidence_position"]
            inc["MIS supported_by contains evidence"] += ev in (j3.get("supported_by") or [])
            inc["MIS supported_by len>1"] += len(j3.get("supported_by") or []) > 1
    print("\njudge answer_correct=False within each label (wrong answer but labelled by support only):")
    for o in OUTC:
        print(f"  {o:15s} {pct(inc[f'{o} answer_correct=False'], inc[f'{o} n'])}")
    nm = inc["MISATTRIBUTION n"]
    print(f"MIS: supported_by contains the designed evidence {pct(inc['MIS supported_by contains evidence'], nm)};"
          f" supported_by has >1 source {pct(inc['MIS supported_by len>1'], nm)}")

    # ------------------------------------------------------------------ D
    section("D. rule check of labels: does the CITED source contain the answer string?")
    rc = defaultdict(Counter)
    for r in out:
        o = r["citation_outcome"]
        ac = r.get("answer_citation") or {}
        k = ac.get("cited_position")
        if o not in OUTC or k not in (1, 2, 3):
            continue
        al = aliases.get(r["id"], [norm(r["answer"])])
        ans_in_resp = has(r["generated_text"], al)
        cit_has = has(r["sources"][k - 1], al)
        ev_has = has(r["sources"][r["evidence_position"] - 1], al)
        rc[o]["n"] += 1
        rc[o]["resp_has_answer"] += ans_in_resp
        rc[o]["cited_has_answer"] += cit_has
        rc[o]["cited_is_evidence"] += k == r["evidence_position"]
        rc[o]["evidence_has_answer"] += ev_has
    for o in OUTC:
        c = rc[o]
        print(f"  {o:15s} n {c['n']:6d}  response has gold {pct(c['resp_has_answer'], c['n'])}  cited==designed evidence "
              f"{pct(c['cited_is_evidence'], c['n'])}  cited source has gold {pct(c['cited_has_answer'], c['n'])}")
    print("  -> MIS with the gold string inside the cited source, or C with cited != evidence, are label/design conflicts")

    # ------------------------------------------------------------------ E
    section("E. analysis files: are the rows and labels the same everywhere?")
    ref = {}
    for s in ("train", "test"):
        a = {r["instance_key"]: r for r in jl(F / f"llama_outcomes_v3_analysis_{s}.jsonl")}
        b = {r["instance_key"]: r for r in jl(ROOT / f"data/llama_reference/llama_outcomes_v3_analysis_{s}.jsonl")}
        diff_lab = sum(a[k]["citation_outcome"] != b[k]["citation_outcome"] for k in a.keys() & b.keys())
        diff_txt = sum(a[k]["generated_text"] != b[k]["generated_text"] for k in a.keys() & b.keys())
        print(f"{s}: popqa_full {len(a)} vs llama_reference {len(b)}  only-full {len(a.keys() - b.keys())} only-ref "
              f"{len(b.keys() - a.keys())}  label diff {diff_lab}  text diff {diff_txt}")
        print(f"   labels {dict(Counter(r['citation_outcome'] for r in b.values()))}")
        ref.update(b)
    for tag in ("results/full", "results/llama31_8b_fixed"):
        for s in ("train", "test"):
            p = ROOT / tag / f"attn_{s}.npz"
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=True)
            ks, oc, ag = z["instance_key"], z["outcome"], z["model_agrees"]
            lab_diff = sum(ref[k]["citation_outcome"] != o for k, o in zip(ks, oc) if k in ref)
            cit_diff = sum(int(ref[k]["cited_position"]) != c for k, c in zip(ks, z["cited"]) if k in ref)
            print(f"{tag}/attn_{s}: rows {len(ks)} missing-from-ref {sum(k not in ref for k in ks)} label diff {lab_diff} cited diff {cit_diff}")
            print("   model_agrees (TL forward argmax digit == cited) by outcome: "
                  + "  ".join(f"{o[:4]} {pct(int(ag[oc == o].sum()), int((oc == o).sum()))}" for o in OUTC))
    for s in ("train", "test"):
        fs = sorted(glob.glob(str(ROOT / f"results/full/internals_{s}/chunk_*.npz")))
        ks, oc = [], []
        for f in fs:
            z = np.load(f)
            ks += list(z["instance_key"])
            oc += list(z["outcome"])
        lab_diff = sum(ref[k]["citation_outcome"] != o for k, o in zip(ks, oc) if k in ref)
        print(f"internals_{s}: rows {len(ks)} unique {len(set(ks))} label diff vs ref {lab_diff} " + str(dict(Counter(oc))))

    # ------------------------------------------------------------------ F
    section("F. regeneration reproducibility (base regeneration, no intervention)")
    p = ROOT / "results/llama31_8b_fixed/regen/outcomes_v3_base.jsonl"
    if p.exists():
        rg = {r["instance_key"]: r for r in jl(p)}
        same_txt = sum(rg[k]["generated_text"].strip() == ref[k]["generated_text_full"].strip() for k in rg if k in ref)
        print(f"rows {len(rg)}  identical response text {pct(same_txt, len(rg))}")
        tr = Counter((ref[k]["citation_outcome"], rg[k]["citation_outcome"]) for k in rg if k in ref)
        for o in OUTC:
            n = sum(v for (a, _), v in tr.items() if a == o)
            print(f"  {o:15s} n {n:5d}  same label {pct(tr[(o, o)], n)}   -> " +
                  "  ".join(f"{b[:4]} {v}" for (a, b), v in sorted(tr.items()) if a == o))
        same_lab_txt = Counter()
        for k in rg:
            if k in ref:
                s = rg[k]["generated_text"].strip() == ref[k]["generated_text_full"].strip()
                same_lab_txt[(s, rg[k]["citation_outcome"] == ref[k]["citation_outcome"])] += 1
        print("  (text identical, label identical):", dict(same_lab_txt))


if __name__ == "__main__":
    main()

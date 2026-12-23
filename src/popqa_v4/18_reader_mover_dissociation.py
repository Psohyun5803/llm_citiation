"""Reader-mover dissociation checks on existing data (CPU only).

(a) position control / counterfactual evidence: the 5 variants of a question keep the
    distractors in order and insert the evidence at position 1..5. A position-driven head
    cannot follow the evidence across variants; a content-driven head does.
(b) what each head group attends to on MIS rows: the gold source (evidence) or the source the
    model went on to cite. Readers should hold the gold, movers the model's (wrong) choice.
(c) target specificity of the random-target steering (intervene_S2): hit, flip, conditional
    hit, excluding rows whose random target was already the base citation.

  V4_RES=results/v4 venv/bin/python src/popqa_v4/18_reader_mover_dissociation.py
"""
import json, os
from collections import defaultdict
import numpy as np

RES = os.environ.get("V4_RES", "results/v4")
OUT = os.environ.get("OUT", f"results/figures/reader_mover_dissociation{'' if RES.endswith('v4') else '_' + RES.split('_')[-1]}.json")
K = 5


def parse(h):
    l, k = h[1:].split("H")
    return int(l), int(k)


sets = json.load(open(f"{RES}/stage2_sets.json"))
st3 = json.load(open(f"{RES}/stage3_sets.json")) if os.path.exists(f"{RES}/stage3_sets.json") else {}
READ = st3.get("READ5") or st3.get("READ") or []
if not READ:  # no stage 3 (Qwen/Mistral/Gemma): reader candidates CITE3 + PRE3, as in script 16
    READ = list(dict.fromkeys(json.load(open(f"{RES}/kl_analysis_chat.json"))["track_heads"]
                              + json.load(open(f"{RES}/kl_analysis_chat_pre.json"))["selected_heads"]["sel:D:MIS_vs_C"]))
STEER10 = sets["STEER10"]
GROUPS = {"reader": [h for h in READ if h not in STEER10], "mover": [h for h in STEER10 if h not in READ]}


def load(pos):
    z = np.load(f"{RES}/attn_chat{'' if pos == 'cite' else '_pre'}.npz", allow_pickle=True)
    raw = z["raw"].astype(np.float64)
    P = raw / np.clip(raw.sum(-1, keepdims=True), 1e-12, None)
    return P, {k: z[k] for k in ("label", "cited", "evidence", "split", "qid", "tf_ok")}


def gpick(P, heads, idx):
    """argmax source (1-based) of the group-mean share, and per-head argmaxes."""
    ij = [parse(h) for h in heads]
    sub = np.stack([P[idx, l, k] for l, k in ij], 1)  # n x h x 5
    return sub.mean(1).argmax(-1) + 1, sub.argmax(-1) + 1


def main():
    out = {"groups": GROUPS}
    for pos in ("pre", "cite"):
        P, m = load(pos)
        ok = m["tf_ok"] & np.isin(m["label"], ["CORRECT", "MISATTRIBUTION"]) & (m["evidence"] > 0)
        lab, ev, cit, qid, sp = m["label"], m["evidence"], m["cited"], m["qid"], m["split"]
        res = {}
        for g, heads in GROUPS.items():
            r = {}
            # (a) evidence tracking by evidence position, C and MIS separately (test split)
            for L, nm in (("CORRECT", "C"), ("MISATTRIBUTION", "MIS")):
                idx = np.where(ok & (lab == L) & (sp == "test"))[0]
                pick, _ = gpick(P, heads, idx)
                r[f"{nm}_follow_evidence_by_pos"] = {int(e): round(float((pick[ev[idx] == e] == e).mean()), 3) for e in range(1, K + 1)}
                r[f"{nm}_pick_position_hist"] = np.bincount(pick, minlength=K + 1)[1:].round(0).tolist()
                # (b) on MIS: gold vs cited
                if nm == "MIS":
                    r["MIS_n"] = int(len(idx))
                    r["MIS_pick_is_gold"] = round(float((pick == ev[idx]).mean()), 3)
                    r["MIS_pick_is_cited"] = round(float((pick == cit[idx]).mean()), 3)
                    _, ph = gpick(P, heads, idx)
                    r["MIS_per_head"] = {h: {"gold": round(float((ph[:, j] == ev[idx]).mean()), 3),
                                             "cited": round(float((ph[:, j] == cit[idx]).mean()), 3)} for j, h in enumerate(heads)}
            # (a') per question: does the pick move with the evidence across all 5 variants? (C rows, all splits)
            idx = np.where(ok & (lab == "CORRECT"))[0]
            pick, _ = gpick(P, heads, idx)
            byq = defaultdict(dict)
            for i, p in zip(idx, pick):
                byq[qid[i]][int(ev[i])] = int(p)
            full = [d for d in byq.values() if len(d) == K]
            r["C_questions_all5"] = len(full)
            r["C_follow_in_all5"] = round(float(np.mean([all(d[e] == e for e in d) for d in full])), 3) if full else None
            r["C_same_pick_all5"] = round(float(np.mean([len(set(d.values())) == 1 for d in full])), 3) if full else None
            res[g] = r
        out[pos] = res

    # (c) target specificity of random-target steering
    rows = []
    import glob
    for f in sorted(glob.glob(f"{RES}/intervene_S2*.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    seen, spec = set(), {}
    rows = [r for r in rows if not (r["instance_key"] in seen or seen.add(r["instance_key"]))]
    rows = [r for r in rows if r["split"] == "test" and r["label"] in ("CORRECT", "MISATTRIBUTION")]
    for cond in [c for c in rows[0]["p"] if c.endswith(":rand")]:
        R = [r for r in rows if cond in r["p"]]
        base = np.array([np.argmax(r["p"]["base"]) + 1 for r in R])
        new = np.array([np.argmax(r["p"][cond]) + 1 for r in R])
        tgt = np.array([r["rand_target"] for r in R])
        nontriv = tgt != base
        flip = new != base
        spec[cond] = {"n": int(len(R)), "hit_all": round(float((new == tgt).mean()), 3),
                      "hit_nontrivial": round(float((new[nontriv] == tgt[nontriv]).mean()), 3),
                      "flip": round(float(flip[nontriv].mean()), 3),
                      "hit_given_flip": round(float((new[nontriv & flip] == tgt[nontriv & flip]).mean()), 3) if (nontriv & flip).any() else None,
                      "trivial_share": round(float((~nontriv).mean()), 3)}
    out["rand_target_specificity"] = spec
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Is the mover selection post hoc? Checks on the TRAIN steering map, for Llama (results/v4) and Qwen (results/v4_qwen).

1. split-half: split the 300 MIS and 300 C rows of the steering map in two at random (by row). Select the top-10
   heads on half A with the stage-2 score (MIS fix - 2 * C moved), measure their single-head MIS fix on half B.
   Compare with random 10-head sets, and report the top-10 overlap between halves and the rank correlation.
   (Single-head effects only: the steering map has no multi-head runs.)
2. independent evidence: patching (two CORRECT runs, no steering) and DLA (direct effect on the digit logits,
   no steering) on other rows. Does the steering score agree with them across all heads?
3. reader check: the reader candidates (CITE3 + PRE3) against the same mover threshold.

  python3 src/popqa_v4/17_mover_selection_checks.py   -> results/figures/mover_selection_checks.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
NSPLIT = 500
K = 10


def rank(a):
    return a.argsort().argsort().astype(float)


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def auc(pos, neg):
    """P(score of a positive > score of a negative), ties count 1/2."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


res = {}
for tag, sub in (("Llama-3.1-8B", "v4"), ("Qwen2.5-7B", "v4_qwen"), ("Mistral-7B-v0.3", "v4_mistral"), ("Gemma-2-9B", "v4_gemma")):
    if not (ROOT / "results" / sub / "steermap.npz").exists():
        print(f"skip {tag}: no steermap"); continue
    R = ROOT / "results" / sub
    s = np.load(R / "steermap.npz")
    cls, flip = s["cls"], s["flip"].astype(float)
    L, H = flip.shape[1:]
    F = flip.reshape(len(cls), -1)
    M, C = np.where(cls == "M")[0], np.where(cls == "C")[0]
    fix, mov = F[M].mean(0), F[C].mean(0)
    score = fix - 2 * mov
    thr = float(np.percentile(fix, 95))
    name = lambda j: f"L{j // H}H{j % H}"  # noqa: E731
    steer10 = json.load(open(R / "stage2_sets.json"))["STEER10"]
    ph = lambda n: int(n[1:].split("H")[0]) * H + int(n.split("H")[1])  # noqa: E731
    r = {"n_heads": L * H, "thr_p95_fix": thr, "n_above_thr": int((fix > thr).sum()),
         "STEER10": {n: round(float(fix[ph(n)]), 3) for n in steer10}}

    # 1. split-half
    sel_fix, rnd_fix, overlap, rho = [], [], [], []
    for _ in range(NSPLIT):
        pm, pc = rng.permutation(M), rng.permutation(C)
        Ma, Mb, Ca, Cb = pm[:150], pm[150:], pc[:150], pc[150:]
        sa = F[Ma].mean(0) - 2 * F[Ca].mean(0)
        sb = F[Mb].mean(0) - 2 * F[Cb].mean(0)
        fb = F[Mb].mean(0)
        top_a, top_b = np.argsort(-sa)[:K], np.argsort(-sb)[:K]
        sel_fix.append(fb[top_a].mean())
        rnd_fix.append(fb[rng.choice(L * H, K, replace=False)].mean())
        overlap.append(len(set(top_a) & set(top_b)))
        rho.append(spearman(sa, sb))
    full_top = np.argsort(-score)[:K]
    r["split_half"] = {
        "top10_on_A_fix_on_B_mean": float(np.mean(sel_fix)), "ci95": [float(np.percentile(sel_fix, 2.5)), float(np.percentile(sel_fix, 97.5))],
        "top10_full_data_fix_mean": float(fix[full_top].mean()),
        "random10_fix_on_B_mean": float(np.mean(rnd_fix)),
        "top10_overlap_A_vs_B_mean": float(np.mean(overlap)),
        "spearman_score_A_vs_B_mean": float(np.mean(rho)),
    }

    # 2. independent evidence
    pt = np.load(R / "writer_patch.npz", allow_pickle=True)["head"].reshape(300, -1).mean(0)     # restore fraction
    d = np.load(R / "writer_dla.npz", allow_pickle=True)
    lab, cit = d["label"], d["cited"]
    i = np.arange(len(lab))
    hc = d["head"][i, :, :, cit - 1].reshape(len(lab), -1)                                     # direct effect on cited digit
    dla = hc[lab == "CORRECT"].mean(0)
    movers = fix > thr
    r["independent"] = {
        "spearman_fix_vs_patch_all_heads": spearman(fix, pt),
        "spearman_fix_vs_dla_all_heads": spearman(fix, dla),
        "auc_patch_movers_vs_rest": auc(pt[movers], pt[~movers]),
        "auc_dla_movers_vs_rest": auc(dla[movers], dla[~movers]),
        "patch_rank_of_STEER10": {n: int((pt > pt[ph(n)]).sum()) + 1 for n in steer10},
        "patch_top10": [[name(j), round(float(pt[j]), 3), round(float(fix[j]), 3)] for j in np.argsort(-pt)[:10]],
        "dla_top10": [[name(j), round(float(dla[j]), 3), round(float(fix[j]), 3)] for j in np.argsort(-dla)[:10]],
        "patch_top20_above_thr": int((fix[np.argsort(-pt)[:20]] > thr).sum()),
    }

    # 3. readers
    cite = json.load(open(R / "kl_analysis_chat.json"))["track_heads"]
    pre = json.load(open(R / "kl_analysis_chat_pre.json"))["selected_heads"]["sel:D:MIS_vs_C"]
    track = np.load(R / "kl_head_auc_chat.npz")["track_acc"].ravel()
    dauc = (np.abs(np.load(R / "kl_head_auc_chat_pre.npz")["D__MIS_vs_C"] - 0.5) + 0.5).ravel()
    r["readers"] = {n: {"track": round(float(track[ph(n)]), 3), "dauc": round(float(dauc[ph(n)]), 3),
                        "fix": round(float(fix[ph(n)]), 3), "above_thr": bool(fix[ph(n)] > thr)} for n in dict.fromkeys(cite + pre)}
    r["observational_vs_causal"] = {
        "spearman_track_vs_fix": spearman(track, fix), "spearman_dauc_vs_fix": spearman(dauc, fix),
        "track_top20_above_thr": int((fix[np.argsort(-track)[:20]] > thr).sum()),
        "dauc_top20_above_thr": int((fix[np.argsort(-dauc)[:20]] > thr).sum()),
        "median_track_movers": float(np.median(track[movers])), "median_track_rest": float(np.median(track[~movers])),
    }
    res[tag] = r

json.dump(res, open(OUT / "mover_selection_checks.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))

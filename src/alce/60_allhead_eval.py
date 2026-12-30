"""Is the reader a fixed head set across context length? Analysis of 59_allhead.py outputs.

Rows: answer-correct rows (the gold document is real support). Each head's normalized source share at the first ' ['.
Head score at a length = mean over the three gold positions of P(head argmax == gold); a pure position head scores
<= 1/3 (right at one position only), a content-reading head scores high at every position.
Selection on one half of the questions (md5 of the question index), evaluation on the other half.

  1. top-3 heads chosen at 9 docs (NQ): held-out tracking at 9 and at 20 docs   -> does the reader transfer in length?
  2. top-3 heads chosen at 20 docs: held-out tracking at 20 docs               -> does some head read at 20 docs?
  3. rank correlation of head scores 9 vs 20, overlap of the top-10; CITE3 ranks at 9 and 20.
  4. the correction rule (tau 0.7, fixed from PopQA) on held-out 20-doc rows with CITE3 / 9-doc-chosen / 20-doc-chosen
     heads / random same-number heads (mean over 50 draws). Gold labels.
Output results/allhead/summary.json
"""
import glob
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src/popqa_v4"))
RES = {"llama": "results/v4", "qwen": "results/v4_qwen", "mistral": "results/v4_mistral", "gemma": "results/v4_gemma"}
SETS = {9: (0, 4, 8), 20: (0, 9, 19)}
TAU, TOPK = 0.7, 3


def sel_half(key):
    return int(hashlib.md5(key.split("::")[1].encode()).hexdigest(), 16) % 2 == 0


def load(tag, ndoc, gold):
    K, A, M = [], [], []
    for p in sorted(glob.glob(str(ROOT / f"results/allhead/{tag}/nq{ndoc}g{gold}.part*.npz"))):
        z = np.load(p)
        K += z["keys"].tolist()
        A.append(z["att"].astype(np.float32))
        M += [json.loads(m) for m in z["meta"]]
    if not K:
        return None
    A = np.concatenate(A)
    A = A / np.maximum(A.sum(-1, keepdims=True), 1e-8)   # per-head normalized share [n, L, H, K]
    return K, A, M


def head_scores(data, half):
    """mean over gold positions of P(argmax == gold), per head [L, H]."""
    acc = []
    for K, A, M in data:
        idx = [i for i, (k, m) in enumerate(zip(K, M)) if m["answer_correct"] and sel_half(k) == half]
        g = np.array([M[i]["gold_at"] for i in idx])
        acc.append((A[idx].argmax(-1) == g[:, None, None]).mean(0))
    return np.mean(acc, 0)


def group_track(data, heads, half):
    """held-out per-position tracking of the head group (mean of per-head shares)."""
    out = []
    for K, A, M in data:
        idx = [i for i, (k, m) in enumerate(zip(K, M)) if m["answer_correct"] and sel_half(k) == half]
        g = np.array([M[i]["gold_at"] for i in idx])
        s = np.mean([A[idx, l, h] for l, h in heads], 0)
        out.append(float((s.argmax(-1) == g).mean()))
    return out


def rule(data, heads, half):
    """base and rule accuracy (gold labels) on held-out answer-correct rows with a valid citation, pooled over positions."""
    b = r = n = 0
    per = []
    for K, A, M in data:
        bb = rr = nn = 0
        for i, (k, m) in enumerate(zip(K, M)):
            c = m["cited"]
            if not m["answer_correct"] or sel_half(k) != half or not c or not 1 <= c <= A.shape[-1]:
                continue
            s = np.mean([A[i, l, h] for l, h in heads], 0)
            mm, t = c - 1, int(s.argmax())
            new = t if math.log(max(s[t], 1e-9) / max(s[mm], 1e-9)) >= TAU else mm
            bb += mm == m["gold_at"]
            rr += new == m["gold_at"]
            nn += 1
        per.append((bb / nn, rr / nn, nn))
        b, r, n = b + bb, r + rr, n + nn
    return {"base": b / n, "rule": r / n, "n": n, "per_pos": per}


def top(sc, k=TOPK):
    flat = np.argsort(-sc, axis=None)[:k]
    return [tuple(int(x) for x in np.unravel_index(f, sc.shape)) for f in flat]


def rank_of(sc, heads):
    order = np.argsort(-sc, axis=None).tolist()
    return [order.index(int(np.ravel_multi_index(h, sc.shape))) + 1 for h in heads]


def main():
    import os
    out = {}
    for tag in ["llama", "qwen", "mistral", "gemma"]:
        d9 = [load(tag, 9, g) for g in SETS[9]]
        d20 = [load(tag, 20, g) for g in SETS[20]]
        if any(x is None for x in d9 + d20):
            print(tag, "incomplete, skipped")
            continue
        os.environ["V4_RES"] = RES[tag]
        import common as cm
        cite3, _ = cm.reader_heads()
        s9, s20 = head_scores(d9, True), head_scores(d20, True)
        h9, h20 = top(s9), top(s20)
        e9, e20 = head_scores(d9, False), head_scores(d20, False)
        from scipy.stats import spearmanr
        rho = float(spearmanr(e9.ravel(), e20.ravel())[0])
        t10 = len(set(top(e9, 10)) & set(top(e20, 10)))
        L, H = s9.shape
        rnd = random.Random(0)
        rand_rule = [rule(d20, [(rnd.randrange(L), rnd.randrange(H)) for _ in range(TOPK)], False)["rule"] for _ in range(50)]
        rand_trk = [np.mean(group_track(d20, [(rnd.randrange(L), rnd.randrange(H)) for _ in range(TOPK)], False)) for _ in range(50)]
        res = {
            "cite3": cite3, "top9": h9, "top20": h20,
            "track_heldout": {
                "cite3@9": group_track(d9, cite3, False), "cite3@20": group_track(d20, cite3, False),
                "top9@9": group_track(d9, h9, False), "top9@20": group_track(d20, h9, False),
                "top20@20": group_track(d20, h20, False), "random@20_mean": float(np.mean(rand_trk))},
            "best_single_head_score_heldout": {"9": float(e9.max()), "20": float(e20.max())},
            "spearman_9_vs_20": rho, "top10_overlap": t10,
            "cite3_rank_heldout": {"9": rank_of(e9, cite3), "20": rank_of(e20, cite3)},
            "rule20_heldout": {"cite3": rule(d20, cite3, False), "top9": rule(d20, h9, False),
                               "top20": rule(d20, h20, False), "random_mean": float(np.mean(rand_rule)),
                               "random_p95": float(np.percentile(rand_rule, 95))},
        }
        out[tag] = res
        tr = res["track_heldout"]
        f = lambda v: "/".join(f"{x:.2f}" for x in v)  # noqa: E731
        print(f"\n== {tag}  CITE3 {cite3}  top9 {h9}  top20 {h20}")
        print(f"  tracking (held-out, per gold position): CITE3@9 {f(tr['cite3@9'])}  CITE3@20 {f(tr['cite3@20'])}")
        print(f"     top9@9 {f(tr['top9@9'])}  top9@20 {f(tr['top9@20'])}  top20@20 {f(tr['top20@20'])}  random@20 {tr['random@20_mean']:.2f}")
        print(f"  spearman(9,20) {rho:.2f}  top10 overlap {t10}/10  CITE3 rank @9 {res['cite3_rank_heldout']['9']} @20 {res['cite3_rank_heldout']['20']}")
        rr = res["rule20_heldout"]
        print(f"  rule@20 held-out: base {rr['cite3']['base']:.3f}  CITE3 {rr['cite3']['rule']:.3f}  top9 {rr['top9']['rule']:.3f}"
              f"  top20 {rr['top20']['rule']:.3f}  random {rr['random_mean']:.3f} (p95 {rr['random_p95']:.3f})  n {rr['cite3']['n']}")
        sys.modules.pop("common", None)
    json.dump(out, open(ROOT / "results/allhead/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()

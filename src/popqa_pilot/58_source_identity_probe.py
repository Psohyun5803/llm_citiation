"""Steps 1-2: teacher-forced layer-wise tracing + source-identity probe (CPU, no model needed).

Input: residual streams already extracted by 18_extract_internals.py (teacher-forced on the
model's own response, so the cited digit is fixed):
  resid_tgt  [33, 4096]  token before the citation digit (resid_pre L0, then resid_post of each layer)
  resid_pend [33, 4096]  last prompt token "Answer:" (before any answer token)
  lens_digits [33, 3]    logit lens on digits 1/2/3 at tgt
The residual stream does not depend on the source-span bug, so these files are still valid.

Probe: per (position, layer), 3-class logistic regression "which source (1/2/3)", trained on
TRAIN CORRECT only, where cited == evidence (one unambiguous label). Weight decay chosen on a
question-grouped 10% hold-out of TRAIN CORRECT.
Applied to rows the probe never saw:
  CORRECT test       -> accuracy (sanity)
  MISATTRIBUTION all -> does layer l encode the EVIDENCE source (supporting) or the CITED one?
  FABRICATION all    -> same, relative to evidence / cited
If in MIS the probe reads 'evidence' in the middle layers and 'cited' only late, the source
identity is present and is overridden downstream (the flip layer is where it happens).

  venv/bin/python src/popqa_pilot/58_source_identity_probe.py
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
OUTC = ("CORRECT", "MISATTRIBUTION", "FABRICATION")


def load(split, keep):
    """keep(outcome, split) -> bool. Returns dict of arrays for the kept rows."""
    parts = {k: [] for k in ("resid_tgt", "resid_pend", "lens_digits", "instance_key", "qid", "outcome", "cited", "evidence")}
    for f in sorted(glob.glob(str(ROOT / f"results/full/internals_{split}/chunk_*.npz"))):
        z = np.load(f)
        m = np.array([keep(o, split) for o in z["outcome"]])
        if not m.any():
            continue
        for k in parts:
            parts[k].append(z[k][m])
    d = {k: np.concatenate(v) for k, v in parts.items()}
    d["split"] = np.array([split] * len(d["cited"]))
    return d


def cat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def fit(X, y, wd, iters=200):
    """Multinomial logistic regression, full-batch L-BFGS. X already standardised (float32 tensor)."""
    W = torch.zeros(X.shape[1], 3, requires_grad=True)
    b = torch.zeros(3, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    yt = torch.as_tensor(y)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ W + b, yt) + wd * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/llama31_8b_fixed/source_probe/source_probe.json"))
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    tr = load("train", lambda o, s: o in OUTC)
    te = load("test", lambda o, s: o in OUTC)
    print("train", {o: int((tr["outcome"] == o).sum()) for o in OUTC}, " test", {o: int((te["outcome"] == o).sum()) for o in OUTC}, flush=True)

    trC = {k: v[tr["outcome"] == "CORRECT"] for k, v in tr.items()}
    trC_ok = trC["cited"] == trC["evidence"]
    trC = {k: v[trC_ok] for k, v in trC.items()}
    teC = {k: v[te["outcome"] == "CORRECT"] for k, v in te.items()}
    err = cat({k: v[tr["outcome"] != "CORRECT"] for k, v in tr.items()}, {k: v[te["outcome"] != "CORRECT"] for k, v in te.items()})
    # rows where evidence and cited differ are the informative ones
    err_ok = (err["evidence"] != err["cited"]) & np.isin(err["evidence"], [1, 2, 3])
    print(f"train CORRECT (cited == evidence) {len(trC['cited'])} | test CORRECT {len(teC['cited'])} | "
          f"errors with evidence != cited: MIS {int((err_ok & (err['outcome'] == 'MISATTRIBUTION')).sum())} "
          f"FAB {int((err_ok & (err['outcome'] == 'FABRICATION')).sum())} "
          f"(evidence == cited: MIS {int((~err_ok & (err['outcome'] == 'MISATTRIBUTION')).sum())} FAB {int((~err_ok & (err['outcome'] == 'FABRICATION')).sum())})", flush=True)

    # question-grouped hold-out of TRAIN CORRECT for the weight decay
    rng = np.random.default_rng(0)
    q = np.unique(trC["qid"])
    hold_q = set(rng.choice(q, size=len(q) // 10, replace=False))
    hold = np.array([x in hold_q for x in trC["qid"]])
    y_tr = trC["cited"] - 1

    res = {"n": {"train_C": int(len(y_tr)), "test_C": int(len(teC["cited"]))}, "layers": {}}
    for pos in ("resid_tgt", "resid_pend"):
        for l in range(33):
            Xtr = torch.as_tensor(trC[pos][:, l].astype(np.float32))
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-3
            Xtr = (Xtr - mu) / sd
            best = None
            for wd in (1e-4, 1e-3, 1e-2):
                W, b = fit(Xtr[~hold], y_tr[~hold], wd)
                acc = float(((Xtr[hold] @ W + b).argmax(1).numpy() == y_tr[hold]).mean())
                if best is None or acc > best[0]:
                    best = (acc, wd)
            W, b = fit(Xtr, y_tr, best[1])

            def probs(d):
                X = (torch.as_tensor(d[pos][:, l].astype(np.float32)) - mu) / sd
                return torch.softmax(X @ W + b, 1).numpy()

            pC = probs(teC)
            r = {"wd": best[1], "holdout_acc": best[0], "test_C_acc": float((pC.argmax(1) + 1 == teC["cited"]).mean())}
            pE = probs(err)
            for o in ("MISATTRIBUTION", "FABRICATION"):
                m = err_ok & (err["outcome"] == o)
                P, c, e = pE[m], err["cited"][m], err["evidence"][m]
                idx = np.arange(len(c))
                am = P.argmax(1) + 1
                r[o] = {"n": int(m.sum()),
                        "argmax_evidence": float((am == e).mean()), "argmax_cited": float((am == c).mean()),
                        "argmax_other": float(((am != e) & (am != c)).mean()),
                        "p_evidence": float(P[idx, e - 1].mean()), "p_cited": float(P[idx, c - 1].mean())}
                r[o + "_per_row"] = {"key": err["instance_key"][m].tolist(), "p_ev": P[idx, e - 1].round(4).tolist(),
                                     "p_cit": P[idx, c - 1].round(4).tolist()}
            if pos == "resid_tgt":                                     # logit lens on the digits, same rows
                L = err["lens_digits"][:, l]
                for o in ("MISATTRIBUTION", "FABRICATION"):
                    m = err_ok & (err["outcome"] == o)
                    c, e = err["cited"][m], err["evidence"][m]
                    idx = np.arange(len(c))
                    r[o]["lens_cited_minus_evidence"] = float((L[m][idx, c - 1] - L[m][idx, e - 1]).mean())
                LC = teC["lens_digits"][:, l]
                r["lens_C_top_is_cited"] = float((LC.argmax(1) + 1 == teC["cited"]).mean())
            res["layers"][f"{pos}|{l}"] = r
            M, F = r["MISATTRIBUTION"], r["FABRICATION"]
            print(f"{pos:10s} L{l:<2d} C acc {r['test_C_acc']:.3f} | MIS ev {M['argmax_evidence']:.2f} cit {M['argmax_cited']:.2f} "
                  f"(p {M['p_evidence']:.2f}/{M['p_cited']:.2f}) | FAB ev {F['argmax_evidence']:.2f} cit {F['argmax_cited']:.2f}"
                  + (f" | lens MIS cit-ev {M['lens_cited_minus_evidence']:+.2f}" if pos == "resid_tgt" else ""), flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

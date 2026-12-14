"""Intervention A (offline, no GPU): detect from head attention, then re-cite or abstain.

Detector (fit on TRAIN C/MIS/FAB, balanced multinomial logistic): two features from 3 heads,
  D    = share on the cited source,   comp = max share on a non-cited source
  heads PRE  = L20H14 L22H14 L17H24 at the last prompt token (before the answer)  [default]
        CITE = L16H11 L18H22 L18H18 at the token before the citation digit
Baseline detector: output only (q_margin, q_entropy of the restricted digit distribution).

Policies, applied to TEST rows (no gold used at decision time):
  none            keep the model's citation
  always-head     always cite the source the heads look at most (argmax of mean share)
  gated           p_MIS >= t -> re-cite to the competing source (heads' argmax over non-cited)
                  p_FAB >= u -> abstain (drop the citation)
  (baseline gated: re-cite to the 2nd most probable digit, abstain by the same rule)
Metrics:
  cit_acc   answerable rows (C + MIS): final citation == evidence (abstain counts as wrong)
  MIS_fixed MIS rows whose final citation == evidence
  C_broken  C rows whose citation was changed or dropped
  FAB_abst  FAB rows abstained
  C_abst    C rows abstained,  MIS_abst  MIS rows abstained
  act_bal   balanced "right action" rate: mean over classes of (C,MIS -> evidence cited; FAB -> abstain)

Also writes results/v4/intervention_targets.json: per TEST row the steering target for
intervention C (heads' argmax source at the PRE position) and the detector probabilities.

  venv/bin/python src/popqa_v4/08_intervene_offline.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
R = ROOT / os.environ.get("V4_RES", "results/v4")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import reader_heads  # noqa: E402
_c, _p = reader_heads()
HEADS = {"pre": _p, "cite": _c}
LABS = ["CORRECT", "MISATTRIBUTION", "FABRICATION"]


def load(pos):
    d = dict(np.load(R / ("attn_chat_pre.npz" if pos == "pre" else "attn_chat.npz"), allow_pickle=True))
    d.pop("pos", None)
    m = d["tf_ok"] & np.isin(d["label"], LABS)
    return {k: v[m] for k, v in d.items()}


def share(d, heads):
    raw = d["raw"]
    P = raw / np.maximum(raw.sum(-1, keepdims=True), 1e-8)
    return np.stack([P[:, l, h] for l, h in heads], 1).mean(1)            # [N, K]


def evaluate(lab, ev, new, abst):
    """new: final cited number (0 = abstain)."""
    C, M, F = lab == "CORRECT", lab == "MISATTRIBUTION", lab == "FABRICATION"
    ans = C | M
    ok = new == ev
    r = {"cit_acc": ok[ans].mean(), "MIS_fixed": ok[M].mean(), "C_broken": (~ok[C]).mean(),
         "FAB_abst": abst[F].mean(), "C_abst": abst[C].mean(), "MIS_abst": abst[M].mean()}
    r["act_bal"] = np.mean([ok[C].mean(), ok[M].mean(), abst[F].mean()])
    return {k: float(v) for k, v in r.items()}


def main():
    out = {"policies": {}}
    dp = load("pre")
    dc = load("cite")
    assert (dp["instance_key"] == dc["instance_key"]).all()
    lab, ev, cited, split = dp["label"], dp["evidence"], dp["cited"], dp["split"]
    tr, te = split == "train", split == "test"
    q = dp["p_out"]
    n_te = {l: int((te & (lab == l)).sum()) for l in LABS}
    print("TEST rows:", n_te)
    out["n_test"] = n_te

    def head_feats(S):
        D = np.take_along_axis(S, (cited - 1)[:, None], 1)[:, 0]
        Sn = S.copy()
        np.put_along_axis(Sn, (cited - 1)[:, None], -1, 1)
        return np.stack([D, Sn.max(1)], 1), S.argmax(1) + 1, Sn.argmax(1) + 1

    qs = np.sort(q, 1)
    q_feats = np.stack([qs[:, -1] - qs[:, -2], -(q * np.log(q + 1e-12)).sum(1)], 1)
    q2 = np.argsort(-q, 1)[:, 1] + 1                                         # 2nd most probable digit

    detectors = {}
    for name, (X, top, alt) in {"heads_pre": head_feats(share(dp, HEADS["pre"])),
                                "heads_cite": head_feats(share(dc, HEADS["cite"])),
                                "output_only": (q_feats, None, q2)}.items():
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(class_weight="balanced", max_iter=3000).fit(sc.transform(X[tr]), lab[tr])
        p = clf.predict_proba(sc.transform(X))
        cls = list(clf.classes_)
        detectors[name] = (p[:, cls.index("MISATTRIBUTION")], p[:, cls.index("FABRICATION")], top, alt)

    def run(name, new, abst):
        r = evaluate(lab[te], ev[te], new[te], abst[te])
        out["policies"][name] = r
        print(f"  {name:38s} " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()))

    print("\npolicies (TEST)")
    zero = np.zeros(len(lab), bool)
    run("none", cited.copy(), zero)
    for dn in ("heads_pre", "heads_cite"):
        run(f"always-head [{dn}]", detectors[dn][2].copy(), zero)
    for dn, (pm, pf, top, alt) in detectors.items():
        for t in (0.5, 0.7, 0.9):
            for u in (0.5, 0.7, 0.9, 1.01):
                recite = (pm >= t) & (pm >= pf)
                abst = (pf >= u) & ~recite
                new = np.where(recite, alt, cited)
                new = np.where(abst, 0, new)
                run(f"gated [{dn}] t={t} u={u if u <= 1 else 'off'}", new, abst)

    # steering targets for intervention C (TEST rows): heads' argmax source before the answer
    pm, pf, top, alt = detectors["heads_pre"]
    tgt = [{"instance_key": str(dp["instance_key"][i]), "label": str(lab[i]), "evidence": int(ev[i]), "cited": int(cited[i]),
            "target": int(top[i]), "competitor": int(alt[i]), "p_mis": float(pm[i]), "p_fab": float(pf[i])}
           for i in np.where(te)[0]]
    json.dump(tgt, open(R / "intervention_targets.json", "w"))
    t_ok = np.array([t["target"] == t["evidence"] for t in tgt if t["label"] != "FABRICATION"])
    print(f"\nsteering target == evidence on TEST answerable rows: {t_ok.mean():.3f}  "
          f"(MIS only: {np.mean([t['target'] == t['evidence'] for t in tgt if t['label'] == 'MISATTRIBUTION']):.3f})")
    json.dump(out, open(R / "intervention_A.json", "w"), indent=1)
    print(f"wrote {R / 'intervention_A.json'}, {R / 'intervention_targets.json'}")


if __name__ == "__main__":
    main()

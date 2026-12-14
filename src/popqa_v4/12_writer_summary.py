"""Summarize 11_writer_search.py (TRAIN discovery): writers of the citation digit and steerable heads.

  DLA    C rows: mean direct effect on the cited digit (centred over the 5 digits)
         MIS rows: mean direct effect on (cited - evidence) digits = push toward the wrong source
  patch  mean fraction of the A-vs-B citation logit difference moved by patching one component at ' ['
  steer  each head alone, +5 toward a target source: mean change of p(target),
         C rows (random non-cited target) and MIS rows (PRE3 target = heads' source before the answer),
         MIS fix rate = citation becomes the evidence; C break rate = citation leaves the evidence
Writes results/v4/writer_summary.json (top components and the steering head ranking).

  venv/bin/python src/popqa_v4/12_writer_summary.py
"""

import json
import sys
import os
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent.parent / os.environ.get("V4_RES", "results/v4")
TOP = 15


def name(l, h=None):
    return f"L{l}H{h}" if h is not None else f"MLP{l}"


def top_heads(M, k=TOP, sign=1):
    L, H = M.shape
    idx = np.argsort(-sign * M.ravel())[:k]
    return [(name(*np.unravel_index(j, (L, H))), float(M.ravel()[j])) for j in idx]


def main():
    out = {}
    d = dict(np.load(R / "writer_dla.npz", allow_pickle=True))
    lab, cit, ev = d["label"], d["cited"], d["evidence"]
    C, M = lab == "CORRECT", lab == "MISATTRIBUTION"
    hd, md = d["head"], d["mlp"]                                  # [N,L,H,K], [N,L,K]
    i = np.arange(len(lab))
    h_cit = hd[i, :, :, cit - 1]                                  # [N,L,H]
    h_ev = hd[i, :, :, ev - 1]
    m_cit, m_ev = md[i, :, cit - 1], md[i, :, ev - 1]
    print(f"DLA rows: C {C.sum()} MIS {M.sum()}")
    tc = top_heads(h_cit[C].mean(0))
    print("\n[DLA] heads pushing the CITED digit (C rows):", ", ".join(f"{n} {v:+.2f}" for n, v in tc))
    print("[DLA] MLPs on the cited digit (C rows):", ", ".join(f"MLP{l} {v:+.2f}" for l, v in sorted(enumerate(m_cit[C].mean(0)), key=lambda x: -x[1])[:10]))
    tot_h = h_cit[C].sum((1, 2)).mean()
    tot_m = m_cit[C].sum(1).mean()
    print(f"[DLA] total on cited digit (C rows): heads {tot_h:+.2f}  MLPs {tot_m:+.2f}")
    wm = (h_cit - h_ev)[M].mean(0)
    tm = top_heads(wm)
    print("[DLA] heads pushing cited-over-evidence in MIS rows:", ", ".join(f"{n} {v:+.2f}" for n, v in tm))
    print("[DLA] MLPs pushing cited-over-evidence in MIS rows:", ", ".join(f"MLP{l} {v:+.2f}" for l, v in sorted(enumerate((m_cit - m_ev)[M].mean(0)), key=lambda x: -x[1])[:10]))
    print("[DLA] heads pushing the EVIDENCE digit in MIS rows (losing side):", ", ".join(f"{n} {v:+.2f}" for n, v in top_heads(-wm)))
    out["dla"] = {"C_cited_top_heads": tc, "MIS_cited_minus_ev_top_heads": tm, "MIS_ev_minus_cited_top_heads": top_heads(-wm),
                  "C_cited_mlp": m_cit[C].mean(0).tolist(), "MIS_cited_minus_ev_mlp": (m_cit - m_ev)[M].mean(0).tolist(),
                  "C_total_heads": float(tot_h), "C_total_mlps": float(tot_m)}

    p = R / "writer_patch.npz"
    if p.exists():
        d = dict(np.load(p, allow_pickle=True))
        eh, em, er = d["head"], d["mlp"], d["resid"]
        print(f"\n[patch] pairs {len(eh)}")
        print("[patch] resid_pre at ' [' (fraction restored) by layer:", " ".join(f"{l}:{v:.2f}" for l, v in enumerate(np.median(er, 0))))
        print("[patch] top heads (mean fraction):", ", ".join(f"{n} {v:+.3f}" for n, v in top_heads(eh.mean(0))))
        print("[patch] MLPs (mean fraction):", ", ".join(f"MLP{l} {v:+.3f}" for l, v in sorted(enumerate(em.mean(0)), key=lambda x: -x[1])[:10]))
        out["patch"] = {"resid_median": np.median(er, 0).tolist(), "top_heads": top_heads(eh.mean(0)),
                        "mlp_mean": em.mean(0).tolist(), "n_pairs": int(len(eh))}

    p = R / "steermap.npz"
    if p.exists():
        d = dict(np.load(p, allow_pickle=True))
        dp, fl, cls, tg, cit, ev = d["dp"], d["flip"], d["cls"], d["target"], d["cited"], d["evidence"]
        Cm, Mm = cls == "C", cls == "M"
        dpC, dpM = dp[Cm].mean(0), dp[Mm].mean(0)
        fix = (fl[Mm] & (tg[Mm] == ev[Mm])[:, None, None]).mean(0)      # MIS rows whose citation becomes the evidence
        brk = fl[Cm].mean(0)                                              # C rows pushed to the random target
        print(f"\n[steer] rows: C {Cm.sum()} MIS {Mm.sum()} (MIS target == evidence: {(tg[Mm] == ev[Mm]).mean():.2f})")
        print("[steer] heads raising p(target) most, C rows (random target):", ", ".join(f"{n} {v:+.3f}" for n, v in top_heads(dpC)))
        print("[steer] heads LOWERING p(target) most, C rows:", ", ".join(f"{n} {v:+.3f}" for n, v in top_heads(-dpC)))
        print("[steer] heads raising p(target) most, MIS rows:", ", ".join(f"{n} {v:+.3f}" for n, v in top_heads(dpM)))
        print("[steer] heads fixing MIS most (citation -> evidence):", ", ".join(f"{n} {v:.3f}" for n, v in top_heads(fix)))
        print("[steer] RAND6_0 heads one by one (dp C / dp MIS / MIS fix / C moved):")
        for l, h in [x for x in [(16, 28), (18, 13), (18, 28), (20, 29), (22, 15), (17, 1)] if x[1] < dpC.shape[1]]:
            print(f"    L{l}H{h}: {dpC[l, h]:+.3f} / {dpM[l, h]:+.3f} / {fix[l, h]:.3f} / {brk[l, h]:.3f}")
        print("[steer] selected reader heads one by one:")
        sys.path.insert(0, str(Path(__file__).parent))
        from common import reader_heads
        for l, h in list(dict.fromkeys(sum(reader_heads(), []))):
            print(f"    L{l}H{h}: {dpC[l, h]:+.3f} / {dpM[l, h]:+.3f} / {fix[l, h]:.3f} / {brk[l, h]:.3f}")
        by_layer = dpM.mean(1)
        print("[steer] mean dp(target) on MIS rows by layer:", " ".join(f"{l}:{v:+.3f}" for l, v in enumerate(by_layer)))
        rank = np.argsort(-(dpM + dpC).ravel())
        L, H = dpM.shape
        out["steer"] = {"top_dpC": top_heads(dpC), "top_dpM": top_heads(dpM), "top_fix": top_heads(fix),
                        "rank_dp_sum": [name(*np.unravel_index(j, (L, H))) for j in rank[:30]],
                        "by_layer_dpM": by_layer.tolist()}
    json.dump(out, open(R / "writer_summary.json", "w"), indent=1)
    print(f"\nwrote {R / 'writer_summary.json'}")


if __name__ == "__main__":
    main()

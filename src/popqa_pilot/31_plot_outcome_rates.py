"""Slide figure: citation outcomes of Llama-3.1-8B-Instruct on the full PopQA set.

(A) composition of all generated responses (100% bar): CORRECT / MIS / FAB / NO_CITATION
(B) zoom on the errors among responses that cite: count and % of cited responses,
    FAB split into "not in any source" and "non-existent source number".
Counts are read from data/popqa_full/llama_outcomes_v3.jsonl (judge ERROR rows are
reported in the subtitle and left out of the bars).

  venv/bin/python src/popqa_pilot/31_plot_outcome_rates.py
"""

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#c3c2b7"


def main():
    c, fab_oor = Counter(), 0
    for l in open(ROOT / "data/popqa_full/llama_outcomes_v3.jsonl"):
        r = json.loads(l)
        o = r["citation_outcome"]
        c[o] += 1
        if o == "FABRICATION" and (r.get("answer_citation") or {}).get("cited_position") not in (1, 2, 3):
            fab_oor += 1
    total = sum(c.values())
    n_err_judge = c.get("ERROR", 0)
    cor, mis, fab, noc = c["CORRECT"], c["MISATTRIBUTION"], c["FABRICATION"], c["NO_CITATION"]
    fab_in = fab - fab_oor
    cited = cor + mis + fab
    shown = cited + noc
    print(dict(c), "fab_oor", fab_oor, "cited", cited)

    fig = plt.figure(figsize=(10, 5.8), dpi=200)
    a1 = fig.add_axes([0.02, 0.60, 0.96, 0.20])
    a2 = fig.add_axes([0.40, 0.09, 0.42, 0.38])
    fig.patch.set_facecolor(SURFACE)
    for ax in (a1, a2):
        ax.set_facecolor(SURFACE)
        for s in ax.spines.values():
            s.set_visible(False)

    # (A) 100% stacked bar of all responses
    segs = [("CORRECT", cor, BLUE), ("MIS", mis, ORANGE), ("FAB", fab, AQUA), ("No citation", noc, GRAY)]
    left = 0
    for name, n, col in segs:
        w = n / shown
        a1.barh(0, w, left=left, color=col, height=0.5, edgecolor=SURFACE, linewidth=2)
        if w > 0.05:
            a1.text(left + w / 2, 0, f"{name}\n{n:,} ({w:.1%})", ha="center", va="center", fontsize=10,
                    color="#ffffff" if col != GRAY else INK)
        left += w
    a1.annotate(f"MIS {mis} + FAB {fab}\n= {(mis + fab) / shown:.1%} of all responses",
                xy=(cor / shown + (mis + fab) / shown / 2, 0.25), xytext=(cor / shown - 0.02, 0.75),
                ha="right", fontsize=9, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    a1.set_xlim(0, 1)
    a1.set_ylim(-0.45, 1.05)
    a1.set_yticks([])
    a1.set_xticks([])
    a1.set_title(f"(A) All generated responses (n = {shown:,})", loc="left", color=INK, fontsize=11)

    # (B) errors among cited responses
    rows = [("MIS — cited source wrong, another source supports", mis, ORANGE, None),
            ("FAB — answer not in any source", fab_in, AQUA, None),
            ("FAB — non-existent source number ([4]+)", fab_oor, AQUA, "//")]
    for i, (name, n, col, hatch) in enumerate(rows):
        a2.barh(i, n, color=col, height=0.55, hatch=hatch, edgecolor=SURFACE if hatch is None else "#ffffff", linewidth=0)
        a2.text(n + 4, i, f"{n}  ({n / cited:.2%} of cited)", va="center", fontsize=10, color=INK)
    a2.set_yticks(range(len(rows)))
    a2.set_yticklabels([r[0] for r in rows], fontsize=10, color=INK)
    a2.invert_yaxis()
    a2.set_xlim(0, max(r[1] for r in rows) * 1.45)
    a2.tick_params(axis="x", colors=MUTED, labelsize=9, length=0)
    a2.tick_params(axis="y", length=0)
    a2.set_xlabel("number of responses", color=INK2, fontsize=10)
    a2.set_title(f"(B) Citation errors among responses that cite (n = {cited:,}; error rate {(mis + fab) / cited:.2%})",
                 loc="left", color=INK, fontsize=11)

    fig.suptitle("Citation outcomes — Llama-3.1-8B-Instruct, PopQA (3 sources, greedy)", x=0.01, y=0.97, ha="left",
                 color=INK, fontsize=13)
    fig.text(0.01, 0.905, f"{total:,} instances; labels by gpt-4o-mini judge on the first answer citation"
             + (f"; {n_err_judge} judge failures excluded" if n_err_judge else ""), color=MUTED, fontsize=8.5)
    out = ROOT / "results/full/fig_outcome_rates.png"
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

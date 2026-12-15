"""Slide figure: distribution of dominance D (critical heads) vs output probability margin,
by class, on TEST. Left: D. Right: p(cited digit) - p(2nd digit).
CORRECT and MIS as normalised step histograms; FAB (n=14) as individual points.

  venv/bin/python src/popqa_pilot/30_plot_dominance_vs_margin.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COL = {"CORRECT": "#2a78d6", "MISATTRIBUTION": "#eb6834", "FABRICATION": "#1baf7a"}


def main():
    z = np.load(ROOT / "results/full/dominance_vs_margin_test.npz", allow_pickle=True)
    oc = z["outcome"]
    panels = [("D", "dominance D (critical heads L13H18, L17H24, L13H1)", np.linspace(-1, 1, 41), "AUC error vs CORRECT 0.889"),
              ("pmargin", "output margin  p(cited digit) − p(2nd digit)", np.linspace(0, 1, 41), "AUC error vs CORRECT 0.835")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200, sharey=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, (key, xlabel, bins, note) in zip(axes, panels):
        x = z[key]
        ax.set_facecolor(SURFACE)
        top = 0
        for c in ("CORRECT", "MISATTRIBUTION"):
            h, _ = np.histogram(x[oc == c], bins=bins, density=True)
            ax.step(bins[:-1], h, where="post", color=COL[c], lw=2, label=f"{c} (n={int((oc == c).sum())})")
            top = max(top, h.max())
        f = x[oc == "FABRICATION"]
        rng = np.random.default_rng(0)
        ax.scatter(f, -0.06 * top - rng.uniform(0, 0.05 * top, len(f)), s=36, marker="^", color=COL["FABRICATION"],
                   edgecolor=SURFACE, lw=1, label=f"FABRICATION (n={len(f)}, each point)", zorder=3)
        ax.axhline(0, color="#c3c2b7", lw=1)
        ax.set_ylim(-0.14 * top, top * 1.08)
        ax.set_yticks([])
        ax.set_xlabel(f"{xlabel}\n{note}", color=INK2, fontsize=10)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_title("Attention dominance separates MIS from CORRECT better than output confidence",
                      loc="left", color=INK, fontsize=12.5, pad=24)
    axes[0].text(0, 1.03, "TEST split · class-normalised histograms (density)", transform=axes[0].transAxes,
                 color=MUTED, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9.5, labelcolor=INK2, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = ROOT / "results/full/fig_dominance_vs_margin.png"
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

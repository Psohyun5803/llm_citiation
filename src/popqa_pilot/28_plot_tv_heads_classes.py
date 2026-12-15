"""Slide figure: how CORRECT / MIS / FAB separate in each TV top-15 head.

x = dominance (attention share on the cited source - max share on a non-cited source),
class mean with a 95% CI (1.96 x standard error), train + test pooled.
Heads ordered by Phase-1 TV rank. Right column: AUC of dominance for
error vs CORRECT and FAB vs MIS.

  venv/bin/python src/popqa_pilot/28_plot_tv_heads_classes.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
CLS = [("C", "CORRECT", "#2a78d6", "o"), ("M", "MISATTRIBUTION", "#eb6834", "s"), ("F", "FABRICATION", "#1baf7a", "^")]


def main():
    rows = json.load(open(ROOT / "results/full/tv_heads_class_profile.json"))
    n = len(rows)
    fig, ax = plt.subplots(figsize=(9.5, 7.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axvline(0, color="#c3c2b7", lw=1, zorder=1)
    for y in range(n):
        ax.axhline(y, color=GRID, lw=0.6, zorder=0)
    offs = {"C": -0.22, "M": 0.0, "F": 0.22}
    for key, name, col, mk in CLS:
        xs = [r[f"dom_{key}"] for r in rows]
        es = [1.96 * r[f"dom_{key}_se"] for r in rows]
        ys = [i + offs[key] for i in range(n)]
        ax.errorbar(xs, ys, xerr=es, fmt=mk, color=col, ms=6.5, mec=SURFACE, mew=1.2,
                    elinewidth=1.6, capsize=0, label=name, zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{r['rank']:>2d}. {r['head']}" for r in rows], fontsize=9.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("dominance = share on cited source − max share on another source", color=INK2, fontsize=10.5)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0)
    ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    x1 = ax.get_xlim()[1]
    ax.text(1.02, 1.0, "AUC\nerror vs C", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, color=MUTED)
    ax.text(1.14, 1.0, "AUC\nFAB vs MIS", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, color=MUTED)
    for i, r in enumerate(rows):
        ax.text(1.02, i, f"{r['auc_err']:.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=INK2)
        ax.text(1.14, i, f"{r['auc_fm']:.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=3, frameon=False, fontsize=9.5, labelcolor=INK2)
    ax.set_title("CORRECT / MIS / FAB by head — TV top-15 heads (Phase 1)", loc="left", color=INK, fontsize=12.5, pad=26)
    ax.text(0, 1.015, "class mean ± 95% CI · train+test pooled (C 31,137 / MIS 271 / FAB 66) · ordered by TV rank",
            transform=ax.transAxes, color=MUTED, fontsize=8.5)
    fig.tight_layout()
    out = ROOT / "results/full/fig_tv_heads_classes.png"
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

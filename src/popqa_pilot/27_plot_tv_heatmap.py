"""Slide figure: Phase-1 zero-ablation TV distance for every head (32 layers x 32 heads).

- Sequential single-hue (blue) scale. The colour scale is capped at --vmax so that
  heads other than the outlier L13H18 remain visible; capped cells are labelled
  with their value.
- Thin dark outline: TV top-15 heads.
- Thick orange outline + label: TV top-15 heads that also track the cited source
  (train CORRECT source-tracking accuracy >= 0.7) = the critical heads.

  venv/bin/python src/popqa_pilot/27_plot_tv_heatmap.py
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent.parent
SURFACE, INK, INK2, MUTED, HIGHLIGHT = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#eb6834"
BLUES = ["#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", default=str(ROOT / "results/full/phase1_critical_heads.json"))
    ap.add_argument("--sets", default=str(ROOT / "results/full/steer_head_sets_tv.json"))
    ap.add_argument("--vmax", type=float, default=0.09)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out", default=str(ROOT / "results/full/fig_tv_heatmap.png"))
    ap.add_argument("--plain", action="store_true", help="TV values only: no outlines, labels or colour cap")
    args = ap.parse_args()
    if args.plain:
        args.top = 0

    p1 = json.load(open(args.phase1))
    tv = np.array(p1["tv_grid"])
    L, H = tv.shape
    track = json.load(open(args.sets)).get("_track_train", {})
    order = np.argsort(-tv.ravel())[: args.top]
    top = [divmod(int(i), H) for i in order]
    crit = [(l, h) for l, h in top if track.get(f"L{l}H{h}", 0) >= 0.7]

    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUES)
    fig, ax = plt.subplots(figsize=(9.2, 8.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    vmax = float(tv.max()) if args.plain else args.vmax
    im = ax.imshow(tv, cmap=cmap, vmin=0, vmax=vmax, aspect="equal", interpolation="nearest")

    for l, h in top:
        is_crit = (l, h) in crit
        ax.add_patch(Rectangle((h - 0.5, l - 0.5), 1, 1, fill=False,
                               ec=HIGHLIGHT if is_crit else INK2, lw=2.4 if is_crit else 1.0, zorder=3))
    for l, h in crit:  # direct labels for the critical heads only
        ax.annotate(f"L{l}H{h}", xy=(h, l), xytext=(h + 1.6, l - 1.1), color=INK, fontsize=9,
                    fontweight="bold", zorder=4,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    for l, h in zip(*np.where(tv > vmax)):
        ax.text(h, l, f"{tv[l, h]:.2f}", ha="center", va="center", fontsize=5.5, color="#ffffff", zorder=4)

    ax.set_xticks(range(0, H, 4))
    ax.set_yticks(range(0, L, 4))
    ax.set_xlabel("Head", color=INK2, fontsize=11)
    ax.set_ylabel("Layer", color=INK2, fontsize=11)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, extend="neither" if args.plain else "max")
    cb.set_label("mean TV distance" if args.plain else f"mean TV distance (colour capped at {args.vmax})",
                 color=INK2, fontsize=10)
    cb.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    cb.outline.set_visible(False)

    handles = [Line2D([0], [0], marker="s", ls="", mfc="none", mec=INK2, mew=1.0, ms=10,
                      label=f"TV top-{args.top}"),
               Line2D([0], [0], marker="s", ls="", mfc="none", mec=HIGHLIGHT, mew=2.4, ms=10,
                      label="TV top-15 & source-tracking ≥ 0.7 (critical)")]
    if not args.plain:
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False,
                  fontsize=9.5, labelcolor=INK2)
    ax.set_title("Zero-ablation TV distance per attention head", loc="left", color=INK, fontsize=13, pad=22)
    ax.text(0, 1.012, f"Llama-3.1-8B-Instruct · citation-digit position · n = {p1['n_instances']} train instances",
            transform=ax.transAxes, color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, facecolor=SURFACE, bbox_inches="tight")
    print(f"critical heads: {crit}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

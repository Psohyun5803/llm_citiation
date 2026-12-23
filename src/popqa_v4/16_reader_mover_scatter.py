"""Reader vs mover scatter (Llama v4, TRAIN only).

x: observational criterion for reader candidates
   left  = tracking accuracy at ' [' (TRAIN CORRECT: argmax source share == cited)   -> CITE3 rule
   right = D AUC for MIS vs C before the answer, direction-aligned (|AUC-0.5|+0.5)  -> PRE3 rule
y: causal criterion = single-head steering MIS fix rate (+5 toward the PRE3 target, TRAIN MIS 300 rows)
dashed line = 95th percentile of y over all 1,024 heads.

Inputs (HF sso5803/StoS): results/v4/steermap.npz, kl_head_auc_chat.npz, kl_head_auc_chat_pre.npz
  venv/bin/python src/popqa_v4/16_reader_mover_scatter.py   -> results/figures/reader_mover_scatter.{png,svg}
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.text
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
import os
SUB = os.environ.get("V4_RES", "results/v4")          # results/v4 (Llama) or results/v4_qwen
R = ROOT / SUB
_TAG = SUB.rstrip("/").split("_")[-1] if "_" in SUB else ""
QWEN = _TAG != ""                                       # non-Llama: no OLDCRIT heads
MODEL = {"": "Llama-3.1-8B", "qwen": "Qwen2.5-7B", "mistral": "Mistral-7B-v0.3", "gemma": "Gemma-2-9B"}[_TAG]
SUFFIX = f"_{_TAG}" if _TAG else ""
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

for f in font_manager.findSystemFonts():
    if "NotoSansCJK-Regular" in f:
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
C_READ, C_MOVE, C_OTHER = "#257de0", "#f47230", "#b8b8b8"

s = np.load(R / "steermap.npz")
cls = s["cls"]
fix = s["flip"][cls == "M"].mean(0)                     # [L, H]
track = np.load(R / "kl_head_auc_chat.npz")["track_acc"]
dauc = np.abs(np.load(R / "kl_head_auc_chat_pre.npz")["D__MIS_vs_C"] - 0.5) + 0.5
L, H = fix.shape
thr = float(np.percentile(fix, 95))

ph = lambda n: tuple(int(x) for x in n[1:].split("H"))  # noqa: E731
STEER10 = json.load(open(R / "stage2_sets.json"))["STEER10"]
# readers = reader candidates (CITE3 + PRE3) that are not in the mover set (Llama: READ5, i.e. minus L17H24)
_cand = json.load(open(R / "kl_analysis_chat.json"))["track_heads"] + \
    json.load(open(R / "kl_analysis_chat_pre.json"))["selected_heads"]["sel:D:MIS_vs_C"]
READ5 = [n for n in dict.fromkeys(_cand) if n not in STEER10]
OLD = [] if QWEN else ["L13H18", "L13H1"]                # OLDCRIT minus L17H24 (which is in STEER10)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
panels = [
    (axes[0], track, "추적 정확도 (인용 직전 ' [', train C)", "CITE3 기준"),
    (axes[1], dauc, "D의 MIS vs C AUC (답 쓰기 전, 방향 맞춤)", "PRE3 기준"),
]
special = set(READ5) | set(STEER10) | set(OLD)
mask = np.ones((L, H), bool)
for n in special:
    mask[ph(n)] = False



def place_labels(ax, pts, names, avoid):
    """Greedy label placement: try offsets around each point, keep the first that overlaps no placed
    label and no marker. pts/avoid in data coords."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    tr = ax.transData
    from matplotlib.transforms import Bbox
    r = 7 * fig.dpi / 100                                  # marker half-size in display px
    marks = [Bbox.from_extents(*(tr.transform(p) - r), *(tr.transform(p) + r)) for p in avoid]
    placed = []
    cands = [(7, 0), (7, 9), (7, -9), (-7, 0), (-7, 9), (-7, -9), (7, 18), (7, -18), (-7, 18), (-7, -18),
             (0, 13), (0, -13), (7, 27), (-7, 27), (7, -27), (-7, -27),
             (-25, 0), (-25, 16), (-25, -16), (25, 16), (25, -16), (-40, 28), (-40, -28), (40, 28), (40, -28),
             (-55, 0), (-55, 20), (-55, -20), (0, 30), (0, -30), (-20, 40), (-20, -40)]
    axbb = ax.get_window_extent(rend)

    def make(n, x, y, dx, dy):
        lead = dict(arrowstyle="-", color=TEXT2, lw=0.6, shrinkA=1, shrinkB=5) if abs(dy) >= 9 or abs(dx) > 7 or dx == 0 else None
        t = ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=TEXT,
                        va="center", ha="left" if dx > 0 else ("right" if dx < 0 else "center"), zorder=6,
                        arrowprops=lead)
        t.update_positions(rend)
        # text box only: Annotation.get_window_extent would also include the leader line
        return t, matplotlib.text.Text.get_window_extent(t, rend).expanded(1.06, 1.15)

    order = np.argsort([-p[1] for p in pts])
    for k in order:
        (x, y), n = pts[k], names[k]
        scored = []
        for dx, dy in cands:
            t, bb = make(n, x, y, dx, dy)
            t.remove()
            bad = sum(bb.overlaps(o) for o in placed) * 10 + sum(bb.overlaps(m) for m in marks) * 3
            bad += 0 if (axbb.contains(bb.x0, bb.y0) and axbb.contains(bb.x1, bb.y1)) else 100
            scored.append((bad, dx, dy))
            if bad == 0:
                break
        bad, dx, dy = min(scored, key=lambda s: s[0])   # first zero-cost candidate, else the least overlap
        t, bb = make(n, x, y, dx, dy)
        placed.append(bb)


for i, (ax, X, xlabel, crit) in enumerate(panels):
    ax.axhline(thr, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.scatter(X[mask], fix[mask], s=12, c=C_OTHER, alpha=0.55, lw=0, zorder=2, label=f"나머지 head ({int(mask.sum()):,}개)")
    for names, col, lab in ((STEER10, C_MOVE, "mover (STEER10)"), (READ5, C_READ, f"reader ({len(READ5)}개)")):
        xy = np.array([(X[ph(n)], fix[ph(n)]) for n in names])
        ax.scatter(xy[:, 0], xy[:, 1], s=64, c=col, edgecolors="white", linewidths=2, zorder=4, label=lab)
    if OLD:
        xy = np.array([(X[ph(n)], fix[ph(n)]) for n in OLD]).reshape(-1, 2)
        ax.scatter(xy[:, 0], xy[:, 1], s=64, facecolors="white", edgecolors=TEXT2, linewidths=1.5, zorder=4,
                   label="이전 critical (L13H18, L13H1)")
    ax.set_xlim(0.0 if i == 0 else 0.48, 1.01)
    ax.set_ylim(-0.02, 0.52)
    # readers sit on y~0: one grouped label with a leader line to each
    tx, ty = (0.40, 0.17) if i == 0 else (0.30, 0.17)
    ax.text(tx, ty, f"reader {len(READ5)}개: " + ", ".join(READ5[:3]) + ",\n" + ", ".join(READ5[3:]), transform=ax.transAxes,
            fontsize=8.5, color=TEXT, va="bottom")
    for n in READ5:
        ax.annotate("", xy=(X[ph(n)], fix[ph(n)]), xytext=(tx + 0.02, ty - 0.005), textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-", color=C_READ, lw=0.7, alpha=0.7, shrinkB=4), zorder=3)
    ax.text(0.005, thr + 0.008, f"전체 head 95백분위 = {thr:.3f}", transform=ax.get_yaxis_transform(),
            fontsize=8.5, color=TEXT2)
    ax.set_xlabel(f"{xlabel}  →\n관찰 기준: 클수록 어느 문서를 보는지가 인용·오류와 잘 맞음 ({crit})", fontsize=10, color=TEXT)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)

axes[0].set_ylabel("단독 steering MIS 교정률 (b=+5, train MIS 300행)  →\n개입 기준: 클수록 attention을 옮기면 인용이 따라 옮겨감",
                   fontsize=10, color=TEXT)
h, lab = axes[0].get_legend_handles_labels()
order = [2, 1] + ([3] if OLD else []) + [0]
fig.legend([h[k] for k in order], [lab[k] for k in order], loc="upper center", ncol=len(order), frameon=False, fontsize=9.5,
           bbox_to_anchor=(0.5, 0.995))
fig.suptitle(f"reader와 mover: 잘 보는 head와 인용을 옮기는 head는 다르다 ({MODEL}, PopQA v4, head {L * H:,}개)",
             fontsize=12.5, color=TEXT, y=1.05)
fig.tight_layout()
# labels last: tight_layout resizes the axes, which would shift point-offset labels against their points
lab_names = STEER10 + OLD
for ax, X, _, _ in panels:
    place_labels(ax, [(X[ph(n)], fix[ph(n)]) for n in lab_names], lab_names,
                 [(X[ph(n)], fix[ph(n)]) for n in special])
for ext in ("png", "svg"):
    fig.savefig(OUT / f"reader_mover_scatter{SUFFIX}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")

# numbers for the caption
hi_track = track >= 0.95
print(f"threshold (p95) {thr:.4f}")
print(f"heads with tracking >= 0.95: {hi_track.sum()}, of which above threshold: {(hi_track & (fix > thr)).sum()}")
print(f"heads above threshold: {(fix > thr).sum()}")
for n in READ5 + STEER10 + OLD:
    print(f"{n:7s} track {track[ph(n)]:.3f}  dAUC {dauc[ph(n)]:.3f}  fix {fix[ph(n)]:.3f}")

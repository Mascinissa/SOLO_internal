#!/usr/bin/env python3
"""Figure 4 (extended + per-schedule column): feasibility vs. decode width, single column.

Left: per-program feasibility at decode widths K in {1,2,3,5,10,15,20,30} (best outcome among the
K candidates; K=1 = SOLO@0), stacked to 100% of the 150 programs.
Right (separated): the per-schedule breakdown of the full beam-30 decode — every candidate, ignored
of rank — stacked to 100% of all decoded schedules. Same four segments.

Reads fig4_data_extended.csv and fig4_perschedule_beam30.csv.
Usage:  python3 plot_fig_extended_plus_from_csv.py
Output: fig4_feasibility_extended_plus.pdf / .png
Deps:   matplotlib only.
"""
import csv
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# =============================================================================
#  STYLE CONFIG — shared across figures; copy this section into new figure scripts
# =============================================================================
PALETTE = {
    "purple": "#6C3FA4", "sky": "#56B4E9", "amber": "#E69F00", "green": "#009E73",
    "vermillion": "#D55E00", "lavender": "#9E9AC8", "grey": "#999999",
}
INK = "#2B2B2B"; MUTED = "#7A7A7A"; GRID = "#DCDCDC"; RULE = "#C8C8C8"
FONTS = ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
FS = {"base": 7.5, "label": 7.5, "tick": 6.8, "tick_x": 6.0, "legend": 6.6, "panel": 6.6, "annot": 5.6}
SIZES = {"single": (3.5, 2.2), "double": (7.2, 2.55), "double_tall": (7.2, 3.4)}
LINE_W = 0.5


def setup():
    matplotlib.use("Agg")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONTS, "font.size": FS["base"],
        "axes.labelsize": FS["label"], "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
        "legend.fontsize": FS["legend"],
        "axes.linewidth": LINE_W, "xtick.major.width": LINE_W, "ytick.major.width": LINE_W,
        "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.labelcolor": INK,
        "legend.frameon": True, "legend.facecolor": "white", "legend.edgecolor": "none",
        "legend.framealpha": 1.0, "legend.borderpad": 0.4,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def clean_axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", pad=2); ax.tick_params(axis="y", pad=3)


def save(fig, path):
    fig.savefig(path + ".pdf", facecolor="white")
    fig.savefig(path + ".png", dpi=300, facecolor="white")


# =============================================================================
#  FIGURE 4+ — settings / data
# =============================================================================
SEGMENTS = [
    ("runnable",              "legal",        PALETTE["purple"]),
    ("illegal",               "illegal",      PALETTE["sky"]),
    ("semantically_invalid",  "inapplicable", PALETTE["amber"]),
    ("syntactically_invalid", "malformed",    PALETTE["vermillion"]),
]
# HERE = os.path.dirname(os.path.abspath(__file__))
HERE = sys.argv[1] if len(sys.argv) > 1 else "."
krows = list(csv.DictReader(open(os.path.join(HERE, "fig4_data_extended.csv"))))
Ks = [int(r["K"]) for r in krows]
kdata = {seg: [float(r[seg]) for r in krows] for seg, _, _ in SEGMENTS}
psrow = list(csv.DictReader(open(os.path.join(HERE, "fig4_perschedule_beam30.csv"))))[0]
psdata = {seg: float(psrow[seg]) for seg, _, _ in SEGMENTS}

# =============================================================================
#  FIGURE 4+ — draw (single column)
# =============================================================================
setup()
fig = plt.figure(figsize=(3.5, 2.75))
ax = fig.add_subplot(111)
BARW = 0.70
xK = list(range(len(Ks)))
GAP = 1.3
xPS = len(Ks) - 1 + GAP                     # per-schedule bar position, after a gap

MIN_H = 4.0        # only place an in-bar label if the segment is at least this tall (%)
LBLFS = 6.0


def vlab(seg, v):
    if seg == "runnable":
        return f"{v:.0f}" if v < 99.5 else f"{v:.1f}"   # avoid rounding 99.7 up to a misleading 100
    return f"{v:.0f}"


def stack_bar(x, vals, label_segs):
    """draw one stacked bar at x; white in-bar labels for segs in label_segs when tall enough."""
    b = 0.0
    for seg, _, col in SEGMENTS:
        v = vals[seg]
        ax.bar([x], [v], BARW, bottom=[b], color=col, linewidth=0, zorder=3)
        if seg in label_segs and v >= MIN_H:
            ax.text(x, b + v - 1.0, vlab(seg, v), ha="center", va="top",
                    fontsize=LBLFS, color="white", zorder=4)
        b += v


# left: per-program best-of-K bars — label runnable + illegal in-bar
for xi in xK:
    stack_bar(xi, {s: kdata[s][xi] for s, _, _ in SEGMENTS}, {"runnable", "illegal"})
# right: per-schedule beam-30 bar — label runnable + illegal + semantically invalid in-bar
stack_bar(xPS, psdata, {"runnable", "illegal", "semantically_invalid"})

# dashed divider between the two panels
divx = (len(Ks) - 1 + xPS) / 2
ax.axvline(divx, color=RULE, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)

# sub-headers over each region
ax.text((len(Ks) - 1) / 2, 102, "per program (best of top-$K$)", ha="center", va="bottom",
        fontsize=FS["panel"], color=MUTED)
ax.text(xPS, 102, "per\nschedule", ha="center", va="bottom", fontsize=FS["panel"], color=MUTED)

clean_axes(ax)
ax.set_ylim(0, 100)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_xticks(xK + [xPS])
ax.set_xticklabels([str(k) for k in Ks] + ["beam-30\n(all)"])
ax.set_xlim(-0.6, xPS + 0.9)
ax.set_ylabel("Share (%)", labelpad=4)
ax.set_xlabel("Decode width $K$", labelpad=2, x=(len(Ks) - 1) / 2 / (xPS + 1.2))

handles = [Rectangle((0, 0), 1, 1, color=col) for _, _, col in SEGMENTS]
ax.legend(handles, [lab for _, lab, _ in SEGMENTS], loc="lower center",
          bbox_to_anchor=(0.48, 1.15), ncol=4, handlelength=0.85, columnspacing=2.5,
          handletextpad=0.35, labelspacing=1.25, borderaxespad=0.0, fontsize=FS["legend"])

fig.subplots_adjust(left=0.125, right=0.995, top=0.80, bottom=0.16)
OUT = os.path.join(HERE, "fig4_feasibility_extended_plus")
save(fig, OUT)
print(f"wrote {OUT}.pdf / .png")

#!/usr/bin/env python3
"""Figure 3: cost–quality Pareto — wall-clock per program vs. speedup over gcc -O3.

Reads fig3_data.csv (columns: method, label, wall_s, gcc_speedup). Same encoding as Figure 2
(SOLO purple circles, cost-model LOOPer blue squares, exec-guided LOOPer grey triangles) so the
legend carries over.

Usage:  python3 plot_fig_from_csv.py [fig3_data.csv]
Output: fig3_pareto.pdf / .png
Deps:   matplotlib only.
"""
import csv
import math
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

# =============================================================================
#  STYLE CONFIG — shared across figures; copy this section into new figure scripts
# =============================================================================

PALETTE = {
    "purple":     "#6C3FA4",
    "sky":        "#56B4E9",
    "amber":      "#E69F00",
    "green":      "#009E73",
    "vermillion": "#D55E00",
    "lavender":   "#9E9AC8",
    "grey":       "#999999",
}
SERIES_COLORS = [PALETTE[k] for k in ("purple", "sky", "amber", "green", "vermillion",
                                      "lavender", "grey")]

INK = "#2B2B2B"
MUTED = "#7A7A7A"
GRID = "#DCDCDC"
RULE = "#C8C8C8"
BASELINE_COLOR = MUTED

FONTS = ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
FS = {
    "base": 7.5, "label": 7.5, "tick": 6.8, "tick_x": 6.6,
    "legend": 6.8, "panel": 7.2, "annot": 6.0,
}

SIZES = {
    "single": (3.5, 2.2),
    "double": (7.2, 2.55),
    "double_tall": (7.2, 3.4),
}

BAR_WIDTH = 0.36
BAR_ROUND = 0.2
LINE_W = 0.5

# =============================================================================
#  STYLE HELPERS — setup
# =============================================================================


def setup():
    matplotlib.use("Agg")
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in FONTS if f in installed), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONTS,
        "font.size": FS["base"],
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
    return family


def size(name="double", height=None):
    w, h = SIZES[name]
    return (w, height if height is not None else h)


def clean_axes(ax, floor=True):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(floor)
    ax.spines["bottom"].set_color(RULE)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", pad=2)
    ax.tick_params(axis="y", pad=3)


DASH = (0, (3.5, 2.2))


def save(fig, path_without_ext, png_dpi=300):
    fig.savefig(path_without_ext + ".pdf", facecolor="white")
    fig.savefig(path_without_ext + ".png", dpi=png_dpi, facecolor="white")
    return path_without_ext


# =============================================================================
#  FIGURE 3 — settings
# =============================================================================
STYLE = {   # method -> (color, marker, legend label)
    "SOLO":   (PALETTE["purple"], "o", "SOLO"),
    "LOOPer": (PALETTE["sky"],    "s", "cost-model-guided LOOPer"),
    "exec":   (PALETTE["grey"],   "^", "execution-guided LOOPer"),
}
EXPERT_VS_GCC = None  # read from the data below (the expert row)
X_TICKS = [0.01, 0.1, 1, 10, 100, 1000]
X_TICKLAB = ["10 ms", "100 ms", "1 s", "10 s", "100 s", "1000 s"]
X_RANGE = (0.008, 2600)
Y_TICKS = [2.0, 2.4, 2.8, 3.2]
Y_RANGE = (1.72, 3.36)
Y_LABEL = "Geomean speedup over gcc -O3"
X_LABEL = "Mean wall-clock per program to obtain a schedule"
FIGSIZE = size("single", height=2.55)
MARGINS = dict(left=0.135, right=0.975, top=0.965, bottom=0.16)
# per-point label placement: (dx_pts, dy_pts, ha, va)
LABELPOS = {
    ("SOLO", "@0"):        (-15, 3, "left", "bottom"),
    ("SOLO", "@5"):        (0, 6, "center", "bottom"),
    ("SOLO", "@20"):       (0, 6, "center", "bottom"),
    ("LOOPer", "top-1"):   (5, -3, "left", "top"),
    ("LOOPer", "top-5"):   (0, -7, "center", "top"),
    ("LOOPer", "top-20"):  (6, -3, "left", "top"),
    ("exec", "full search"): (-6, 4, "right", "bottom"),
}
# (method, CSV label) -> displayed label; anything not listed is shown as-is
LABEL_TEXT = {
    ("SOLO", "@0"):       "SOLO@0",
    ("LOOPer", "top-1"):  "CM@0",
    ("LOOPer", "top-5"):  "@5",
    ("LOOPer", "top-20"): "@20",
}

# =============================================================================
#  FIGURE 3 — data
# =============================================================================
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fig3_data.csv")
OUT = os.path.join(os.path.dirname(os.path.abspath(CSV)), "fig3_pareto")

rows = list(csv.DictReader(open(CSV, newline="")))
by = {}
for r in rows:
    by.setdefault(r["method"], []).append((float(r["wall_s"]), float(r["gcc_speedup"]), r["label"]))

# =============================================================================
#  FIGURE 3 — draw
# =============================================================================
setup()
fig = plt.figure(figsize=FIGSIZE)
ax = fig.add_subplot(111)
ax.set_xscale("log")

EXPERT_VS_GCC = float(next(r["gcc_speedup"] for r in rows if r["method"] == "exec"))  # expert reference (= exec-guided LOOPer, full search)
ax.axhline(EXPERT_VS_GCC, color=BASELINE_COLOR, linewidth=0.8, linestyle=DASH, zorder=2, alpha=0.6)
ax.text(X_RANGE[0] * 1.3, EXPERT_VS_GCC - 0.02, "expert (execution-guided)", ha="left",
        va="top", fontsize=FS["annot"], color=MUTED, style="italic", zorder=6)

# per-method connectors + markers
for meth in ("SOLO", "LOOPer", "exec"):
    col, mk, _ = STYLE[meth]
    pts = sorted(by[meth], key=lambda p: p[0])
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    if len(pts) > 1:
        ax.plot(xs, ys, color=col, linewidth=1.0, alpha=0.55, zorder=3)
    ax.scatter(xs, ys, s=26, color=col, marker=mk, zorder=5, linewidths=0)
    for x, y, lab in pts:
        dx, dy, ha, va = LABELPOS[(meth, lab)]
        ax.annotate(LABEL_TEXT.get((meth, lab), lab), (x, y), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, va=va, fontsize=FS["annot"], color=col)

clean_axes(ax)
ax.set_xlim(*X_RANGE); ax.set_ylim(*Y_RANGE)
ax.xaxis.set_major_locator(FixedLocator(X_TICKS))
ax.set_xticklabels(X_TICKLAB)
ax.xaxis.set_minor_locator(FixedLocator([]))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_yticks(Y_TICKS)
ax.set_yticklabels([f"{t:g}×" for t in Y_TICKS])
ax.set_xlabel(X_LABEL, labelpad=3)
ax.set_ylabel(Y_LABEL, labelpad=4)

handles = [Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], markersize=4.2,
                  linewidth=0, markeredgewidth=0) for m in ("SOLO", "LOOPer", "exec")]
ax.legend(handles, [STYLE[m][2] for m in ("SOLO", "LOOPer", "exec")],
          loc="lower left", handlelength=1.2, labelspacing=0.3, borderaxespad=0.5)

fig.subplots_adjust(**MARGINS)
save(fig, OUT)
print(f"wrote {OUT}.pdf / .png")
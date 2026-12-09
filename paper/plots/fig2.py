#!/usr/bin/env python3
"""Figure 2: speedup vs. execution budget M — SOLO@M vs. cost-model-guided LOOPer top-M.

Reads fig2_data.csv (columns: M, solo_geomean, solo_std, looper_geomean).
Same style/palette/fonts as Figure 1 (STYLE block copied verbatim).

Usage:  python3 plot_fig_from_csv.py [fig2_data.csv]
Output: fig2_speedup_vs_executions.pdf / .png
Deps:   matplotlib only.
"""
import csv
import math
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, NullFormatter

# =============================================================================
#  STYLE CONFIG — shared across figures; copy this section into new figure scripts
# =============================================================================

# --- palette (Okabe–Ito based; colourblind- and greyscale-safe pairs are noted) ---------------
PALETTE = {
    "purple":     "#6C3FA4",
    "sky":        "#56B4E9",
    "amber":      "#E69F00",
    "green":      "#009E73",
    "vermillion": "#D55E00",
    "lavender":   "#9E9AC8",   # muted variant of purple — use for de-emphasised / baseline series
    "grey":       "#999999",   # neutral — use for baselines, "other", or a 3rd de-emphasised series
}
# Default order for multi-series plots. Index 0 and 1 are the paper's two "main" methods.
SERIES_COLORS = [PALETTE[k] for k in ("purple", "sky", "amber", "green", "vermillion",
                                      "lavender", "grey")]

INK = "#2B2B2B"          # primary text, reference lines
MUTED = "#7A7A7A"        # secondary text (annotations, sub-labels)
GRID = "#DCDCDC"         # horizontal gridlines
RULE = "#C8C8C8"         # separators, axis floor
BASELINE_COLOR = MUTED     # "expert = 1x" line

# --- typography ------------------------------------------------------------------------------
FONTS = ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
FS = {                               # font sizes in pt
    "base": 7.5,
    "label": 7.5,                    # axis labels
    "tick": 6.8,
    "tick_x": 6.6,                   # category tick labels (often rotated)
    "legend": 6.8,
    "panel": 7.2,                    # panel headers
    "annot": 6.0,                    # inline annotations ("expert = ...")
}

# --- figure sizes in inches (IEEE/ACM two-column defaults) -----------------------------------
SIZES = {
    "single": (3.5, 2.2),            # one column
    "double": (7.2, 2.55),           # full width
    "double_tall": (7.2, 3.4),
}

# --- bars ------------------------------------------------------------------------------------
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


# =============================================================================
#  STYLE HELPERS — axes
# =============================================================================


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


def log_y(ax, ticks, lo=None, hi=None, fmt="{:g}×"):
    ax.set_yscale("log")
    ax.set_ylim(lo if lo is not None else ticks[0] * 0.9, hi if hi is not None else ticks[-1] * 1.2)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.set_yticklabels([fmt.format(t) for t in ticks])
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_minor_formatter(NullFormatter())


def category_x(ax, positions, labels, rotation=50, pad=0.65):
    ax.set_xlim(positions[0] - pad, positions[-1] + pad)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, rotation=rotation, ha="right" if rotation else "center",
                       rotation_mode="anchor" if rotation else "default", fontsize=FS["tick_x"])


def panel_title(ax, text, align="center"):
    x = {"left": 0.0, "center": 0.5, "right": 1.0}[align]
    ax.text(x, 1.0, text, transform=ax.transAxes, ha=align, va="bottom",
            fontsize=FS["panel"], color=MUTED, fontweight="medium")


DASH = (0, (3.5, 2.2))


def hline(ax, y, label=None, x=None, dashed=True, color=BASELINE_COLOR, label_above=True):
    ax.axhline(y, color=color, linewidth=0.8, linestyle=DASH if dashed else "-", zorder=5, alpha=0.6)
    if label:
        x = ax.get_xlim()[1] - 0.1 if x is None else x
        ax.text(x, y * (1.01 if label_above else 0.94), label, ha="right",
                va="bottom" if label_above else "top", fontsize=FS["annot"], color=MUTED,
                style="italic", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.9))


def line_handle(dashed=True, color=BASELINE_COLOR):
    return Line2D([], [], color=color, linewidth=0.8, linestyle=DASH if dashed else "-", alpha=0.7)


def separator(fig, ax_left, ax_right, extend_top=0.06, color=RULE):
    bl, br = ax_left.get_position(), ax_right.get_position()
    x = (bl.x1 + br.x0) / 2
    fig.add_artist(Line2D([x, x], [bl.y0, bl.y1 + extend_top], transform=fig.transFigure,
                          color=color, linewidth=0.6))


def legend(ax, labels, colors=None, loc="upper right", extra=(), **kw):
    colors = colors or SERIES_COLORS
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in colors[:len(labels)]]
    labels = list(labels)
    for h, l in extra:
        handles.append(h); labels.append(l)
    opts = dict(loc=loc, handlelength=1.4, handleheight=0.9, labelspacing=0.35, borderaxespad=0.2)
    opts.update(kw)
    return ax.legend(handles, labels, **opts)


# =============================================================================
#  STYLE HELPERS — bars / misc
# =============================================================================


def geomean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def save(fig, path_without_ext, png_dpi=300):
    fig.savefig(path_without_ext + ".pdf", facecolor="white")
    fig.savefig(path_without_ext + ".png", dpi=png_dpi, facecolor="white")
    return path_without_ext


# =============================================================================
#  FIGURE 2 — settings
# =============================================================================
# [SOLO, model-guided LOOPer, exec-guided LOOPer] — SOLO/LOOPer colors match Figure 1
COLORS = [PALETTE["purple"], PALETTE["sky"], PALETTE["grey"]]
MARKERS = ["o", "s", "^"]
Y_TICKS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
Y_RANGE = (0.38, 1.27)
X_RANGE = (-0.6, 20.6)
X_TICKS = [0, 1, 2, 3, 4, 5, 7, 10, 15, 20]
Y_LABEL = "Geomean speedup over expert"
X_LABEL = "Timed executions per program, $M$"
BASELINE_LABEL = "expert (execution-guided at full search)"
FIGSIZE = size("single", height=2.45)
MARGINS = dict(left=0.135, right=0.975, top=0.965, bottom=0.155)

# =============================================================================
#  FIGURE 2 — data
# =============================================================================
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fig2_data.csv")
OUT = os.path.join(os.path.dirname(os.path.abspath(CSV)), "fig2_speedup_vs_executions")

M, solo, solo_sd, loop, execg = [], [], [], [], []
with open(CSV, newline="") as f:
    for r in csv.DictReader(f):
        M.append(float(r["M"])); solo.append(float(r["solo_geomean"]))
        solo_sd.append(float(r["solo_std"])); loop.append(float(r["looper_geomean"]))
        execg.append(float(r["execguided_geomean"]))

# =============================================================================
#  FIGURE 2 — draw
# =============================================================================
setup()
fig = plt.figure(figsize=FIGSIZE)
ax = fig.add_subplot(111)

# exec-guided LOOPer (single run, approximate/corrected) — drawn first (lowest).
# Starts at M=1: it is purely execution-driven, so it has no M=0 (zero-execution) deployment.
ex_x = [m for m in M if m >= 1]
ex_y = [e for m, e in zip(M, execg) if m >= 1]
ax.plot(ex_x, ex_y, color=COLORS[2], marker=MARKERS[2], markersize=3.2, linewidth=1.3,
        markeredgewidth=0, zorder=4, clip_on=True)
# model-guided LOOPer (single run, no band)
ax.plot(M, loop, color=COLORS[1], marker=MARKERS[1], markersize=3.2, linewidth=1.3,
        markeredgewidth=0, zorder=4, clip_on=True)
# SOLO seed band (±std over 5 seeds) + line
band_lo = [s - d for s, d in zip(solo, solo_sd)]
band_hi = [s + d for s, d in zip(solo, solo_sd)]
ax.fill_between(M, band_lo, band_hi, color=COLORS[0], alpha=0.18, linewidth=0, zorder=3)
ax.plot(M, solo, color=COLORS[0], marker=MARKERS[0], markersize=3.2, linewidth=1.3,
        markeredgewidth=0, zorder=5, clip_on=True)

# expert reference (= exec-guided LOOPer run to completion == 1.0x)
hline(ax, 1.0, label=BASELINE_LABEL)

clean_axes(ax)
# faint vertical gridlines at selected budgets
for xv in [0, 1, 5, 10, 15, 20]:
    ax.axvline(xv, color=GRID, linewidth=0.5, zorder=0)
ax.set_xlim(*X_RANGE)
ax.set_ylim(*Y_RANGE)
ax.set_xticks(X_TICKS)
ax.set_yticks(Y_TICKS)
ax.set_yticklabels([f"{t:g}×" for t in Y_TICKS])
ax.set_xlabel(X_LABEL, labelpad=3)
ax.set_ylabel(Y_LABEL, labelpad=4)

# legend — line handles (not swatches), for the two methods
handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], markersize=3.2, linewidth=1.3,
                  markeredgewidth=0) for i in range(3)]
ax.legend(handles,
          [r"SOLO@$M$",
           r"model-guided LOOPer - $\mathit{top}$-$M$",
           r"exec-guided LOOPer - $\mathit{progression}$"],
          loc="lower right", handlelength=1.6, labelspacing=0.3,
          borderaxespad=0.6, fontsize=6)

fig.subplots_adjust(**MARGINS)
save(fig, OUT)
print(f"read {CSV} ({len(M)} budgets)\nwrote {OUT}.pdf / .png")

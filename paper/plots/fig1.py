#!/usr/bin/env python3
"""Figure 1: SOLO@0 vs model-guided LOOPer — geomean speedup over the expert (exec-guided LOOPer).

Reads the precomputed geomeans in fig1_data.csv. Panel A: per kernel (CSV order, already sorted
by SOLO@0 speedup, desc). Panel B: per problem size. Shared log y-axis.

Usage:  python3 plot_fig1_from_csv.py [fig1_data.csv]
Output: fig1_per_benchmark_speedup.pdf / .png   (next to the CSV)
Deps:   matplotlib only.

Layout of this file
  1. STYLE CONFIG  — palette, fonts, sizes. Shared look for all paper figures; edit here.
  2. STYLE HELPERS — small wrappers (clean_axes, log_y, grouped_bars, ...). Reuse as-is.
  3. FIGURE 1      — settings, data loading, drawing. The only part that changes per figure.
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
# First available font in this list is used. All are standard system fonts; DejaVu Sans ships
# with matplotlib, so the list always resolves.
FONTS = ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
FS = {                               # font sizes in pt
    "base": 7.5,
    "label": 7.5,                    # axis labels
    "tick": 6.8,
    "tick_x": 6.6,                   # category tick labels (often rotated)
    "legend": 6.8,
    "panel": 7.2,                    # panel headers ("Aggregated by kernel")
    "annot": 6.0,                    # inline annotations ("expert = ...")
}

# --- figure sizes in inches (IEEE/ACM two-column defaults) -----------------------------------
SIZES = {
    "single": (3.5, 2.2),            # one column
    "double": (7.2, 2.55),           # full width
    "double_tall": (7.2, 3.4),
}

# --- bars ------------------------------------------------------------------------------------
BAR_WIDTH = 0.36                     # per series, in x-units (2 series -> group width 0.72)
BAR_ROUND = 0.2                      # top-corner radius as a fraction of the bar width (0 = square)
LINE_W = 0.5                         # axis / tick line width

# =============================================================================
#  STYLE HELPERS — setup
# =============================================================================


def setup():
    """Apply the global rcParams. Call once per script. Returns the font family in use."""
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
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",   # embed real fonts
    })
    return family


def size(name="double", height=None):
    """Figure size tuple by name; optionally override the height."""
    w, h = SIZES[name]
    return (w, height if height is not None else h)


# =============================================================================
#  STYLE HELPERS — axes
# =============================================================================


def clean_axes(ax, floor=True):
    """Remove the box, keep a light floor line, horizontal grid only, no tick marks."""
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
    """Log y-axis with exactly the given ticks (no minor ticks). lo/hi default to a small pad."""
    ax.set_yscale("log")
    ax.set_ylim(lo if lo is not None else ticks[0] * 0.9, hi if hi is not None else ticks[-1] * 1.2)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.set_yticklabels([fmt.format(t) for t in ticks])
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_minor_formatter(NullFormatter())


def category_x(ax, positions, labels, rotation=50, pad=0.65):
    """Rotated category labels with a small margin either side."""
    ax.set_xlim(positions[0] - pad, positions[-1] + pad)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, rotation=rotation, ha="right" if rotation else "center",
                       rotation_mode="anchor" if rotation else "default", fontsize=FS["tick_x"])


def panel_title(ax, text, align="center"):
    """Small header sitting just above the axes."""
    x = {"left": 0.0, "center": 0.5, "right": 1.0}[align]
    ax.text(x, 1.0, text, transform=ax.transAxes, ha=align, va="bottom",
            fontsize=FS["panel"], color=MUTED, fontweight="medium")


DASH = (0, (3.5, 2.2))


def hline(ax, y, label=None, x=None, dashed=True, color=BASELINE_COLOR, label_above=True):
    """Reference line (e.g. expert = 1x) with an optional italic label at the right end."""
    ax.axhline(y, color=color, linewidth=0.8, linestyle=DASH if dashed else "-", zorder=5, alpha=0.6)
    if label:
        x = ax.get_xlim()[1] - 0.1 if x is None else x
        ax.text(x, y * (1.06 if label_above else 0.94), label, ha="right",
                va="bottom" if label_above else "top", fontsize=FS["annot"], color=MUTED,
                style="italic", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.9))


def line_handle(dashed=True, color=BASELINE_COLOR):
    """Legend handle matching `hline`."""
    return Line2D([], [], color=color, linewidth=0.8, linestyle=DASH if dashed else "-", alpha=0.7)


def separator(fig, ax_left, ax_right, extend_top=0.06, color=RULE):
    """Faint vertical rule centred in the gap between two side-by-side axes."""
    bl, br = ax_left.get_position(), ax_right.get_position()
    x = (bl.x1 + br.x0) / 2
    fig.add_artist(Line2D([x, x], [bl.y0, bl.y1 + extend_top], transform=fig.transFigure,
                          color=color, linewidth=0.6))


def legend(ax, labels, colors=None, loc="upper right", extra=(), **kw):
    """Frameless colour-swatch legend; `colors` defaults to SERIES_COLORS.
    `extra` is a list of (handle, label) pairs appended after the swatches, e.g. a reference line
    made with `line_handle()`."""
    colors = colors or SERIES_COLORS
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in colors[:len(labels)]]
    labels = list(labels)
    for h, l in extra:
        handles.append(h); labels.append(l)
    opts = dict(loc=loc, handlelength=1.4, handleheight=0.9, labelspacing=0.35, borderaxespad=0.2)
    opts.update(kw)
    return ax.legend(handles, labels, **opts)


# =============================================================================
#  STYLE HELPERS — bars
# =============================================================================


def grouped_bars(ax, positions, series, colors=None, width=BAR_WIDTH):
    """Queue grouped bars for `ax`. `series` is a list of value-lists, one per series.

    Bars are not drawn immediately: rounded corners must be computed after the layout is
    final (they are sized in axes coordinates so they stay circular on log axes and in panels
    of different widths). Call `finalize_bars(fig)` after `fig.subplots_adjust(...)`.
    """
    colors = colors or SERIES_COLORS
    n = len(series)
    offsets = [(i - (n - 1) / 2) * width for i in range(n)]
    ax._pf_bars = getattr(ax, "_pf_bars", [])
    for vals, off, col in zip(series, offsets, colors):
        ax._pf_bars += [(x + off, v, col, width) for x, v in zip(positions, vals)]


def finalize_bars(fig, base=None, round_frac=BAR_ROUND):
    """Draw all queued bars on every axes of `fig`. `base` is the y-value the bars grow from
    (defaults to the bottom of each axis)."""
    for ax in fig.axes:
        bars = getattr(ax, "_pf_bars", None)
        if not bars:
            continue
        y_base = ax.get_ylim()[0] if base is None else base
        if round_frac <= 0:
            for xc, top, col, w in bars:
                ax.bar(xc, top - y_base, w, bottom=y_base, color=col, linewidth=0, zorder=3)
            continue
        to_axes = ax.transScale + ax.transLimits             # data -> axes fraction
        bb = ax.get_position()
        w_in, h_in = bb.width * fig.get_figwidth(), bb.height * fig.get_figheight()
        aspect = w_in / h_in
        for xc, top, col, w in bars:
            (x0, y0), (x1, y1) = to_axes.transform([(xc - w / 2, y_base), (xc + w / 2, top)])
            r = round_frac * (x1 - x0)
            ext = r * aspect                                # extend below the floor -> flat bottom
            ax.add_patch(FancyBboxPatch((x0, y0 - ext), x1 - x0, (y1 - y0) + ext,
                                        boxstyle=f"round,pad=0,rounding_size={r}",
                                        mutation_aspect=aspect, transform=ax.transAxes,
                                        facecolor=col, linewidth=0, clip_on=True, zorder=3))
        ax._pf_bars = []


# =============================================================================
#  STYLE HELPERS — misc
# =============================================================================


def geomean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def save(fig, path_without_ext, png_dpi=300):
    """Write vector PDF (for LaTeX) and a PNG (for slides / quick viewing)."""
    fig.savefig(path_without_ext + ".pdf", facecolor="white")
    fig.savefig(path_without_ext + ".png", dpi=png_dpi, facecolor="white")
    return path_without_ext


# =============================================================================
#  FIGURE 1 — settings
# =============================================================================
SERIES = ["SOLO@0", "Model-guided LOOPer"]         # legend labels, in CSV-column order
COLUMNS = ["SOLO@0_geomean", "model_guided_LOOPer_geomean"]
COLORS = [PALETTE["purple"], PALETTE["sky"]]
Y_TICKS = [0.1, 0.2, 0.5, 1, 2, 3]
Y_RANGE = (0.09, 3.6)
Y_LABEL = "Geometric mean speedup over expert"
BASELINE_LABEL = "Exec-guided LOOPer"
PANEL_TITLES = ("Aggregated by kernel", "Aggregated by size")
FIGSIZE = (6.0, 2.55)   # single panel; keeps the original left-panel width
MARGINS = dict(left=0.09, right=0.992, top=0.92, bottom=0.24)
PANEL_GAP = 0.04                                   # wspace between the two panels
DISP = {"floyd_warshall": "floyd-warshall", "fdtd_2d": "fdtd-2d", "seidel2d": "seidel-2d",
        "heat3d": "heat-3d", "jacobi1d": "jacobi-1d", "jacobi2d": "jacobi-2d"}

# =============================================================================
#  FIGURE 1 — data
# =============================================================================
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fig1_data.csv")
OUT = os.path.join(os.path.dirname(os.path.abspath(CSV)), "fig1_per_benchmark_speedup_perkernel")

panels = {"kernel": {"labels": [], "vals": [[] for _ in COLUMNS]},
          "size":   {"labels": [], "vals": [[] for _ in COLUMNS]}}
with open(CSV, newline="") as f:
    for r in csv.DictReader(f):
        p = panels.get(r["panel"])
        if p is None:
            continue
        name = r["group"]
        p["labels"].append(DISP.get(name, name) if r["panel"] == "kernel" else name.capitalize())
        for vals, col in zip(p["vals"], COLUMNS):
            vals.append(float(r[col]))
K, S = panels["kernel"], panels["size"]

# =============================================================================
#  FIGURE 1 — draw
# =============================================================================
setup()
fig = plt.figure(figsize=FIGSIZE)
ax = fig.add_subplot(111)

xs = range(len(K["labels"]))
grouped_bars(ax, xs, K["vals"], colors=COLORS)
category_x(ax, list(xs), K["labels"])
clean_axes(ax)

log_y(ax, Y_TICKS, *Y_RANGE)
ax.set_ylabel(Y_LABEL, labelpad=5)

hline(ax, 1.0)
legend(ax, SERIES, colors=COLORS, extra=[(line_handle(), BASELINE_LABEL)])

fig.subplots_adjust(**MARGINS)
finalize_bars(fig)

save(fig, OUT)
print(f"read {CSV} ({len(K['labels'])} kernels)\nwrote {OUT}.pdf / .png")

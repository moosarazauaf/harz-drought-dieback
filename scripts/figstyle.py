"""House style for every figure: journal sizes, one font, colour-blind-safe colours, panel letters.

Sizes follow common journal rules (Elsevier, AGU, Nature): figures 3.5 in (single column) or 7.2 in
(double column) wide at final size, text 7 to 9 pt, lines at least 0.5 pt, 400 dpi raster output.
Colours are the Okabe-Ito set, distinguishable with the common forms of colour blindness.
"""
import matplotlib as mpl

SINGLE, DOUBLE = 3.5, 7.2  # figure widths in inches
C = {"blue": "#0072B2", "vermilion": "#D55E00", "green": "#009E73", "orange": "#E69F00", "sky": "#56B4E9",
     "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000", "grey": "#8C8C8C", "light": "#D9D9D9"}


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.title_fontsize": 7, "figure.titlesize": 8.5,
        "axes.titlelocation": "left", "axes.titlepad": 4,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "grid.linewidth": 0.4, "grid.color": "#D9D9D9",
        "lines.linewidth": 1.1, "lines.markersize": 4, "patch.linewidth": 0.5,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.3,
        "axes.prop_cycle": mpl.cycler(color=[C[k] for k in ("blue", "vermilion", "green", "orange", "sky", "purple", "black")]),
        "image.cmap": "viridis", "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def panel_labels(axes, x=-0.02, y=1.02, start=0):
    """Bold lower-case letters just above the top-left corner of each axes, left of a left-aligned title."""
    for i, ax in enumerate(axes):
        ax.text(x, y, "abcdefghijklmnop"[start + i], transform=ax.transAxes, fontsize=9, fontweight="bold",
                ha="right", va="bottom")


def stat_box():
    """Background for statistics written over data, so they stay readable."""
    return dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85)

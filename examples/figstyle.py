"""Shared style of the paper figures.

Every figure keeps its own design width in inches but is printed at the full
text width of the Acta A two-column layout (``PRINT_WIDTH``).  ``apply(width)``
scales the fonts, lines and ticks so that, once printed, every figure has the
same ``FONT``-point text and line weights, and sets the dpi so the printed
raster resolution is ``PRINT_DPI``.  Explicit sizes in the scripts are relative
("small", "medium", "large"), so they follow the base size set here.
"""

import matplotlib as mpl

PRINT_WIDTH = 7.24  # in: \textwidth of the IUCr two-column layout (523.5 pt)
FONT = 7.5  # pt, printed
PRINT_DPI = 450  # printed raster resolution

INTENSITY = "Intensity, $I$ (arb. unit)"
DIFFERENCE = r"Intensity, $\Delta I$ (arb. unit)"
CORR_CMAP = "bwr"
INTENSITY_CMAP = "viridis"


def apply(width):
    """Set rcParams for a figure ``width`` inches wide; returns the scale factor."""
    s = width / PRINT_WIDTH
    f = FONT * s
    mpl.rcParams.update({
        "font.size": f,
        "axes.labelsize": f,
        "axes.titlesize": f,
        "xtick.labelsize": 0.9 * f,
        "ytick.labelsize": 0.9 * f,
        "legend.fontsize": 0.85 * f,
        "legend.frameon": True,  # outlined legends with a shadow (the user's style for the paper figures)
        "legend.shadow": True,
        "legend.fancybox": False,
        "legend.edgecolor": "k",
        "legend.framealpha": 1.0,
        "axes.linewidth": 0.6 * s,
        "lines.linewidth": 0.9 * s,
        "lines.markersize": 3.0 * s,
        "lines.markeredgewidth": 0.5 * s,
        "patch.linewidth": 0.5 * s,
        "xtick.major.width": 0.6 * s, "ytick.major.width": 0.6 * s,
        "xtick.minor.width": 0.45 * s, "ytick.minor.width": 0.45 * s,
        "xtick.major.size": 2.8 * s, "ytick.major.size": 2.8 * s,
        "xtick.minor.size": 1.6 * s, "ytick.minor.size": 1.6 * s,
        "xtick.major.pad": 2.0 * s, "ytick.major.pad": 2.0 * s,
        "axes.labelpad": 2.5 * s,
        "errorbar.capsize": 0,
        "savefig.dpi": PRINT_DPI / s,
        "mathtext.fontset": "dejavusans",
    })
    return s


def panel_label(ax, letter, x=-0.02, y=1.01, **kw):
    """Panel label "(a)" just above the top-left corner of ``ax`` (axes fraction)."""
    return ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="bottom",
                   fontsize="large", **kw)


def save(fig, path):
    """Save at the print resolution with a small, fixed margin."""
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03 * mpl.rcParams["font.size"] / FONT)
    return path

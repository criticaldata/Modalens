"""Shared house style for the MODALENS figures (no data, style settings only).

Follows the figures4papers figure-making guide (ChenLiu-1996/figures4papers): sans-serif font
stack, top and right spines off, frameless legends, explicit y-limits, tight_layout finishing
pass, PNG at 300 dpi plus vector PDF, black bar edges and hatching for print-safe separation.
Colours come from paper/figures/modalens-palette.tex so a standalone figure is the figure the
paper prints.

Imported by scripts/run_wave6_cpu_dca.py. Until 2026-12-09 this file lived only on the cluster,
under work/figures, which is not versioned.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# paper/figures/modalens-palette.tex, verbatim
PALETTE = {
    "deep": "#0B3D66",   # mlDeep
    "mid": "#2A72B5",    # mlMid
    "lite": "#7FB2DC",   # mlLite
    "warm": "#B4462F",   # mlWarm
    "grid": "#DFE4EA",   # mlGrid
    "mute": "#6E6E6E",   # mlMute
}

# greyscale-safe substitutes, same luminance order as the blue ramp
GREYS = {
    "deep": "#2B2B2B",
    "mid": "#6E6E6E",
    "lite": "#B8B8B8",
    "warm": "#000000",
    "grid": "#DFE4EA",
    "mute": "#6E6E6E",
}

# journal column widths, inches
SINGLE_COL = 3.5
DOUBLE_COL = 7.2
# paper/main.tex text width (neurips_2026 class, \textwidth = 397.485pt = 5.5in): a figure drawn
# at this width and included at \textwidth prints its fonts at their nominal size
TEXT_WIDTH = 5.5


def colors(grey: bool = False) -> dict:
    return dict(GREYS if grey else PALETTE)


def apply_publication_style(font_size: int = 8, axes_linewidth: float = 0.8) -> None:
    """Publication rcParams of the guide, scaled to journal column widths (its 16 pt at a
    12-inch canvas is the same text-to-figure ratio as 8 pt on a 3.5-inch column)."""
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "legend.fontsize": font_size - 1,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": axes_linewidth,
        "xtick.major.width": axes_linewidth,
        "ytick.major.width": axes_linewidth,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def finalize_figure(fig, out_stem: str | Path, dpi: int = 300, pad: float = 0.5) -> list[Path]:
    """Export policy: tight_layout, then PNG at 300 dpi and a vector PDF, same basename."""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=pad)
    written = []
    for ext in ("png", "pdf"):
        p = out_stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
        written.append(p)
    plt.close(fig)
    return written

#!/usr/bin/env python3
"""Figure 1: image-swap responsiveness with and without the report.

Panels:
  a, Paired counterfactual design (schematic with two public-domain example radiographs, see assets/README_cc0.txt).
  b, Answer flip rate across 41,587 primary MIMIC-CXR trials (293 patients).
  c, Exceedance curve of the absolute margin shift across 44,786 trials.
  d, Flip rate by finding (13 findings) with 95% CIs.
  e, Flip rate by clinical urgency.

Self-contained: writes fig1_phenomenon.pdf next to this script.
All numerical values and 95% patient-clustered bootstrap confidence intervals are
embedded verbatim from the committed summary records.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

# -----------------------------------------------------------------------------
# Colours shared across Figures 1 to 5: one colour per condition
# -----------------------------------------------------------------------------
BLUE = "#1D5FB8"    # without report (image only)
RED = "#D9532F"     # with report
GREEN = "#0D9488"   # mitigation (not used in this figure)

INK = "#111827"     # all primary text
DARK = "#4B5563"    # secondary text
GREY = "#4B5563"    # neutral marks and secondary text
AXIS = "#64748B"    # axes, ticks, image frames
OUTLINE = "#94A3B8" # secondary neutral (box outlines)
LIGHT = "#CBD5E1"   # light slate (connectors between paired points)
GRID_COL = "#E5E7EB"
TINT_BG = "#F8FAFC"

# -----------------------------------------------------------------------------
# Exact Committed Data (from ORCD JSON records)
# -----------------------------------------------------------------------------
# Panel b: 20260917T162304Z-mimic-cxr-primary-13q-4eb383ff-seed0 (generated answer, n=41,587, 293 pts)
MAIN_ABSENT = (19.9317, 18.7581, 21.0709)   # point, ci95_low, ci95_high (%)
MAIN_PRESENT = (4.4293, 4.0994, 4.7956)

# Panel c: Exact 241-point empirical exceedance P(|m_d - m_c| > x) (%) on [0, 6] logits
# from margins_by_condition.npz (44,786 trials, 293 patients; mean -R = 2.3066, mean +R = 0.6897)
CCDF_X = np.linspace(0.0, 6.0, 241)
CCDF_PRES_PCT = np.array([
    97.151, 96.057, 90.484, 84.493, 79.286, 72.978, 71.951, 67.318, 62.767, 58.646,
    54.22, 53.624, 50.333, 46.887, 44.239, 41.069, 40.662, 38.429, 36.123, 34.207,
    32.213, 31.965, 30.465, 28.835, 27.497, 26.106, 25.919, 24.863, 23.733, 22.846,
    21.826, 21.759, 21.009, 20.194, 19.562, 18.771, 18.698, 18.075, 17.474, 16.967,
    16.268, 16.244, 15.779, 15.282, 14.831, 14.368, 14.35, 13.989, 13.585, 13.176,
    12.814, 12.785, 12.459, 12.129, 11.823, 11.461, 11.439, 11.171, 10.849, 10.61,
    10.343, 10.334, 10.124, 9.891, 9.664, 9.409, 9.394, 9.202, 9.023, 8.797,
    8.628, 8.621, 8.422, 8.253, 8.125, 7.918, 7.902, 7.766, 7.61, 7.476,
    7.348, 7.339, 7.179, 7.045, 6.893, 6.752, 6.745, 6.665, 6.531, 6.422,
    6.272, 6.27, 6.165, 6.08, 5.997, 5.881, 5.87, 5.776, 5.671, 5.58,
    5.502, 5.495, 5.41, 5.299, 5.238, 5.167, 5.156, 5.084, 5.017, 4.964,
    4.901, 4.897, 4.856, 4.785, 4.711, 4.647, 4.635, 4.573, 4.517, 4.43,
    4.363, 4.363, 4.305, 4.267, 4.209, 4.151, 4.142, 4.057, 4.021, 3.961,
    3.885, 3.872, 3.82, 3.78, 3.727, 3.669, 3.655, 3.615, 3.581, 3.544,
    3.492, 3.492, 3.463, 3.412, 3.372, 3.325, 3.322, 3.282, 3.253, 3.218,
    3.168, 3.166, 3.135, 3.119, 3.079, 3.034, 3.032, 2.988, 2.959, 2.932,
    2.9, 2.896, 2.858, 2.825, 2.8, 2.758, 2.755, 2.72, 2.695, 2.662,
    2.637, 2.633, 2.597, 2.574, 2.534, 2.505, 2.505, 2.476, 2.454, 2.425,
    2.403, 2.403, 2.371, 2.347, 2.324, 2.304, 2.302, 2.277, 2.248, 2.231,
    2.211, 2.208, 2.179, 2.168, 2.135, 2.11, 2.11, 2.092, 2.061, 2.05,
    2.034, 2.034, 2.023, 1.996, 1.972, 1.945, 1.943, 1.929, 1.92, 1.896,
    1.869, 1.867, 1.844, 1.822, 1.811, 1.797, 1.797, 1.775, 1.748, 1.735,
    1.719, 1.719, 1.695, 1.672, 1.655, 1.646, 1.646, 1.623, 1.608, 1.59,
    1.572, 1.572, 1.554, 1.538, 1.512, 1.492, 1.492, 1.465, 1.454, 1.438,
    1.431
])
CCDF_ABSN_PCT = np.array([
    99.37, 99.1, 97.805, 96.644, 95.269, 93.802, 93.556, 92.19, 90.932, 89.66,
    88.287, 88.039, 86.793, 85.647, 84.408, 83.104, 82.876, 81.579, 80.472, 79.252,
    77.982, 77.792, 76.725, 75.689, 74.53, 73.338, 73.181, 72.13, 71.107, 70.16,
    68.997, 68.847, 67.787, 66.865, 65.858, 64.931, 64.757, 63.882, 62.964, 61.977,
    61.039, 60.925, 60.079, 59.289, 58.532, 57.641, 57.514, 56.79, 56.035, 55.305,
    54.484, 54.345, 53.631, 52.95, 52.237, 51.422, 51.293, 50.614, 49.993, 49.352,
    48.62, 48.511, 47.841, 47.2, 46.539, 45.829, 45.733, 45.126, 44.556, 43.985,
    43.375, 43.281, 42.734, 42.23, 41.631, 41.031, 40.937, 40.405, 39.941, 39.45,
    38.84, 38.773, 38.24, 37.78, 37.333, 36.759, 36.672, 36.188, 35.757, 35.328,
    34.877, 34.826, 34.444, 34.026, 33.591, 33.138, 33.097, 32.72, 32.349, 31.936,
    31.563, 31.514, 31.137, 30.842, 30.463, 30.056, 29.987, 29.652, 29.373, 29.016,
    28.672, 28.618, 28.219, 27.875, 27.535, 27.196, 27.131, 26.785, 26.417, 26.115,
    25.832, 25.783, 25.45, 25.191, 24.876, 24.648, 24.588, 24.32, 24.014, 23.766,
    23.458, 23.409, 23.157, 22.873, 22.657, 22.389, 22.351, 22.067, 21.839, 21.563,
    21.33, 21.29, 21.011, 20.828, 20.602, 20.379, 20.355, 20.149, 19.955, 19.723,
    19.499, 19.464, 19.307, 19.144, 18.93, 18.713, 18.687, 18.472, 18.253, 18.079,
    17.856, 17.831, 17.624, 17.468, 17.275, 17.072, 17.037, 16.831, 16.699, 16.525,
    16.318, 16.298, 16.099, 15.945, 15.811, 15.632, 15.603, 15.407, 15.266, 15.076,
    14.875, 14.851, 14.694, 14.551, 14.409, 14.232, 14.219, 14.053, 13.911, 13.763,
    13.623, 13.602, 13.446, 13.292, 13.125, 13.002, 12.98, 12.846, 12.705, 12.573,
    12.417, 12.397, 12.24, 12.135, 12.026, 11.912, 11.881, 11.792, 11.687, 11.564,
    11.441, 11.414, 11.314, 11.224, 11.113, 11.01, 10.983, 10.881, 10.758, 10.662,
    10.512, 10.483, 10.38, 10.291, 10.2, 10.115, 10.095, 9.961, 9.889, 9.787,
    9.691, 9.675, 9.577, 9.472, 9.394, 9.322, 9.309, 9.231, 9.143, 9.032,
    8.947
])

# Panel d: All 13 CheXpert findings (20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0)
# Format: (label, +R_pt, +R_lo, +R_hi, -R_pt, -R_lo, -R_hi, delta_pt, highlight_kind)
FINDINGS_13 = [
    ("Pneumonia",               2.50, 1.89,  3.16, 33.17, 29.49, 36.35, -30.67, None),
    ("Consolidation",           3.84, 2.91,  4.85, 30.73, 27.13, 34.13, -26.88, None),
    ("Edema",                   2.50, 1.85,  3.17, 28.63, 25.03, 32.12, -26.13, None),
    ("Pleural effusion",        5.22, 4.17,  6.29, 29.60, 26.33, 32.77, -24.38, "effusion"),
    ("Lung lesion",             6.19, 5.13,  7.31, 26.95, 23.73, 30.12, -20.76, None),
    ("Cardiomegaly",            6.06, 4.91,  7.30, 26.23, 23.14, 29.32, -20.16, None),
    ("Enlarged cardiomediast.", 4.78, 3.70,  5.92, 24.29, 20.74, 27.65, -19.51, None),
    ("Pleural other",           2.31, 1.70,  2.97, 21.76, 18.37, 25.03, -19.44, None),
    ("Pneumothorax",            0.31, 0.10,  0.59, 12.32,  9.46, 15.31, -12.00, None),
    ("Lung opacity",            5.10, 4.20,  6.04, 12.38,  9.61, 15.49,  -7.28, None),
    ("Fracture",                0.78, 0.40,  1.27,  7.00,  4.96,  9.25,  -6.22, None),
    ("Atelectasis",             6.81, 5.79,  7.83,  4.63,  3.04,  6.42,  +2.19, "reversal_minor"),
    ("Support devices",        11.03, 9.02, 13.31,  1.44,  0.67,  2.44,  +9.60, "devices"),
]

# Panel e: Clinical urgency stratification (20261204T224552Z-mimic-cxr-w6-g9-subgroups-0e82d7cf-seed0)
URGENCY_DATA = [
    ("Acute actionable\n(n = 15,995)",    26.89, 24.64, 29.11, 2.89, 2.44, 3.36, "9.3x drop"),
    ("Subacute / chronic\n(n = 25,592)",  15.58, 14.58, 16.63, 5.38, 4.99, 5.84, "2.9x drop"),
]


OUT_DIR = Path(__file__).resolve().parent
ASSET_DIR = OUT_DIR / "assets"


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans",
        "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold",
        "mathtext.cal": "sans",
        "font.size": 7.5,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK,
        "axes.facecolor": "white",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "text.color": INK,
    })


def style_axes(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=GRID_COL, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def load_radiograph(name: str) -> np.ndarray:
    """Greyscale example radiograph, centre-cropped to a square (no other processing)."""
    img = Image.open(ASSET_DIR / name).convert("L")
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return np.asarray(img.crop((left, top, left + side, top + side)))


def draw_radiograph(ax: plt.Axes, name: str, x: float, y: float, size: float) -> None:
    """Place one radiograph with a thin dark-grey frame; x, y, size in axes data units (inches)."""
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.imshow(load_radiograph(name), cmap="gray", vmin=0, vmax=255, extent=(x, x + size, y, y + size),
              aspect="auto", interpolation="none", zorder=2)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.add_patch(Rectangle((x, y), size, size, facecolor="none", edgecolor=AXIS, linewidth=0.6, zorder=3))


def plain_box(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=OUTLINE, linewidth=0.7, zorder=2))


def flow_arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 color=GREY, lw=0.8, shrinkA=0, shrinkB=0, zorder=3))


def condition_box(ax: plt.Axes, x: float, y: float, w: float, h: float, colour: str,
                  heading: str, detail: str) -> None:
    """Box with a colour swatch, a dark heading and one detail line (the swatch carries identity)."""
    plain_box(ax, x, y, w, h)
    sw = 0.075
    ax.add_patch(Rectangle((x + 0.08, y + 0.34 - sw / 2), sw, sw, facecolor=colour, edgecolor="none", zorder=3))
    ax.text(x + 0.08 + sw + 0.05, y + 0.335, heading, ha="left", va="center", fontsize=7.0,
            fontweight="bold", color=INK)
    ax.text(x + 0.08, y + 0.145, detail, ha="left", va="center", fontsize=6.0, color=DARK)


def result_box(ax: plt.Axes, x: float, y: float, w: float, h: float, heading: str, detail: str,
               accent: str | None = None) -> None:
    ax.add_patch(Rectangle((x, y), w, h, facecolor=TINT_BG, edgecolor=accent or OUTLINE, linewidth=0.8, zorder=2))
    ax.text(x + w / 2, y + 0.34, heading, ha="center", va="center", fontsize=6.9, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + 0.145, detail, ha="center", va="center", fontsize=6.2, color=DARK)


def draw_panel_a(fig: plt.Figure, rect: list[float]) -> None:
    ax = fig.add_axes(rect)
    fig_w, fig_h = fig.get_size_inches()
    ax.set_xlim(0, rect[2] * fig_w)   # data units are inches, so the radiographs stay square
    ax.set_ylim(0, rect[3] * fig_h)
    ax.axis("off")

    # Two public-domain (CC0) example radiographs: A without acute finding, B with pneumonia
    size = 1.00
    xa, xb, y_img = 0.02, 1.20, 0.80
    y_mid = y_img + size / 2
    draw_radiograph(ax, "cc0_chest_radiograph_normal.jpg", xa, y_img, size)
    draw_radiograph(ax, "cc0_chest_radiograph_pneumonia.jpg", xb, y_img, size)
    ax.add_patch(FancyArrowPatch((xa + size + 0.03, y_mid), (xb - 0.03, y_mid), arrowstyle="<->",
                                 mutation_scale=6, color=GREY, lw=0.8, shrinkA=0, shrinkB=0, zorder=3))
    x_pair = (xa + xb + size) / 2
    ax.text(xa + size / 2, 0.68, "Radiograph A", ha="center", va="center", fontsize=6.9, color=INK, fontweight="bold")
    ax.text(xb + size / 2, 0.68, "Radiograph B", ha="center", va="center", fontsize=6.9, color=INK, fontweight="bold")
    ax.text(x_pair, 0.42, "Ask the same question twice:\n\"Is pneumonia present?\"", ha="center", va="center",
            fontsize=6.8, color=DARK, linespacing=1.28)
    ax.text(x_pair, 0.12, "Illustrative public-domain scans\n(audit swaps same-patient pairs)", ha="center", va="center",
            fontsize=6.0, color=GREY, linespacing=1.2)

    # Connectors to the two conditions
    x_box, w_box, h_box = 2.38, 1.18, 0.45
    y_top, y_bot = y_img + size - h_box, y_img
    x_branch = xb + size + 0.09
    for yb in (y_top, y_bot):
        ax.plot([x_branch, x_branch, x_box], [y_mid, yb + h_box / 2, yb + h_box / 2], color=GREY, lw=0.8, zorder=2)
    ax.plot([xb + size + 0.03, x_branch], [y_mid, y_mid], color=GREY, lw=0.8, zorder=2)

    x_res, w_res = x_box + w_box + 0.12, 1.10

    # Without report
    condition_box(ax, x_box, y_top, w_box, h_box, BLUE, "Without report", "Image + question only")
    flow_arrow(ax, x_box + w_box, y_top + h_box / 2, x_res, y_top + h_box / 2)
    result_box(ax, x_res, y_top, w_res, h_box, "Changes (Yes → No)", "Reacts to new image", accent=BLUE)

    # With report
    condition_box(ax, x_box, y_bot, w_box, h_box, RED, "With report", "Image + question + report")
    flow_arrow(ax, x_box + w_box, y_bot + h_box / 2, x_res, y_bot + h_box / 2)
    result_box(ax, x_res, y_bot, w_res, h_box, "Unchanged (Yes → Yes)", "Ignores new image", accent=RED)

    ax.text(x_res + w_res / 2, 0.44, "Metric: answer-change rate\nHigher = reacts more to new image",
            ha="center", va="center", fontsize=6.2, color=DARK, linespacing=1.28)


def draw_panel_b(fig: plt.Figure, rect: list[float]) -> None:
    ax = fig.add_axes(rect)
    style_axes(ax, grid_axis="y")

    xs = [0, 1]
    pts = [MAIN_ABSENT[0], MAIN_PRESENT[0]]
    los = [MAIN_ABSENT[0] - MAIN_ABSENT[1], MAIN_PRESENT[0] - MAIN_PRESENT[1]]
    his = [MAIN_ABSENT[2] - MAIN_ABSENT[0], MAIN_PRESENT[2] - MAIN_PRESENT[0]]

    ax.bar(xs, pts, width=0.48, color=[BLUE, RED], linewidth=0, zorder=2)
    for x, pt, lo, hi in zip(xs, pts, los, his):
        ax.errorbar([x], [pt], yerr=[[lo], [hi]], fmt="none", ecolor=INK,
                    elinewidth=0.9, capsize=2.6, capthick=0.9, zorder=4)

    ax.text(0, MAIN_ABSENT[2] + 0.6, "19.9%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)
    ax.text(1, MAIN_PRESENT[2] + 0.6, "4.4%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)
    # Crisp downward drop arrow showing 4.5x reduction
    ax.annotate("", xy=(1.0, 9.2), xytext=(0.28, 19.0),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.9, connectionstyle="arc3,rad=-0.16"), zorder=3)
    ax.text(0.98, 16.8, "−15.5 pp\n(4.5× lower)", ha="center", va="bottom",
            fontsize=6.2, color=RED, fontweight="bold", linespacing=1.18)

    ax.set_xlim(-0.52, 1.52)
    ax.set_ylim(0, 26.5)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_xticks(xs)
    ax.set_xticklabels(["Without\nreport", "With\nreport"], fontsize=7.0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Answer-change rate (%)\n(↑ reacts more to image)", fontsize=7.0, linespacing=1.15)


def draw_panel_c(fig: plt.Figure, rect: list[float]) -> None:
    """Grouped bar chart of exact empirical margin-shift shares derived from CCDF."""
    ax = fig.add_axes(rect)
    style_axes(ax, grid_axis="y")

    def bin_shares(ccdf_pct: np.ndarray) -> list[float]:
        def gt(v: float) -> float:
            return float(ccdf_pct[int(round(v / 0.025))])
        return [100.0 - gt(0.5), gt(0.5) - gt(1.0), gt(1.0) - gt(2.0), gt(2.0) - gt(4.0), gt(4.0)]

    b_abs = bin_shares(CCDF_ABSN_PCT)
    b_pre = bin_shares(CCDF_PRES_PCT)
    labels = ["< 0.5\n(barely moves)", "0.5–1", "1–2", "2–4", "> 4\n(large shift)"]
    x = np.arange(len(labels))
    w = 0.36

    ax.bar(x - w / 2, b_abs, width=w, color=BLUE, linewidth=0, label="Without report (mean 2.31)", zorder=3)
    ax.bar(x + w / 2, b_pre, width=w, color=RED, linewidth=0, label="With report (mean 0.69)", zorder=3)
    for i, (va, vp) in enumerate(zip(b_abs, b_pre)):
        ax.text(i - w / 2, va + 1.2, f"{va:.0f}%", ha="center", va="bottom", fontsize=5.8, color=INK)
        ax.text(i + w / 2, vp + 1.2, f"{vp:.0f}%", ha="center", va="bottom", fontsize=5.8, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.4, linespacing=1.1)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 82)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlabel(r"Absolute confidence shift $\Delta m = |m_{\mathrm{swap}} - m_{\mathrm{orig}}|$ (logits)", fontsize=7.0)
    ax.set_ylabel("Share of questions (%)", fontsize=7.2)
    ax.legend(loc="upper right", frameon=False, fontsize=6.4, handlelength=1.1, borderaxespad=0.1)


def draw_panel_d(fig: plt.Figure, rect: list[float]) -> None:
    ax = fig.add_axes(rect)
    style_axes(ax, grid_axis="x")

    n = len(FINDINGS_13)
    ys = np.arange(n)[::-1]  # top to bottom
    acute_set = {"Pneumonia", "Consolidation", "Edema", "Pleural effusion", "Pneumothorax"}

    for idx, (y, (name, pr, pr_lo, pr_hi, ab, ab_lo, ab_hi, delta, kind)) in enumerate(zip(ys, FINDINGS_13)):
        ax.plot([pr, ab], [y, y], color=LIGHT, lw=1.1, zorder=2)
        ax.errorbar([ab], [y], xerr=[[ab - ab_lo], [ab_hi - ab]],
                    fmt="o", color=BLUE, markersize=3.8, elinewidth=0.9,
                    capsize=1.8, capthick=0.9, zorder=4,
                    label="Without report" if idx == 0 else None)
        ax.errorbar([pr], [y], xerr=[[pr - pr_lo], [pr_hi - pr]],
                    fmt="o", color=RED, markersize=3.8, elinewidth=0.9,
                    capsize=1.8, capthick=0.9, zorder=5,
                    label="With report" if idx == 0 else None)

        # Right-aligned paired difference column
        d_str = f"{delta:+.1f}".replace("-", "−")
        d_col = RED if delta < 0 else BLUE
        ax.text(47.2, y, d_str, ha="right", va="center", fontsize=6.8, color=d_col,
                fontweight="bold" if name in acute_set or delta > 0 else "normal")

    # Subtle separator above the two reversed findings (answer bias)
    ax.axhline(1.5, color=OUTLINE, lw=0.6, linestyle=(0, (3, 2)), zorder=1)
    ax.text(47.2, n - 0.25, "Δ (pp)", ha="right", va="bottom", fontsize=6.9, color=INK, fontweight="bold")
    ax.text(28.0, 0.9, "↓ reverses\n(yes-bias)", ha="center", va="center", fontsize=5.8, color=GREY, linespacing=1.1)

    ax.set_yticks(ys)
    yticklabels = [f"{r[0]}*" if r[0] in acute_set else r[0] for r in FINDINGS_13]
    ax.set_yticklabels(yticklabels, fontsize=7.0)
    ax.tick_params(axis="y", length=0)

    ax.set_xlim(-1.0, 48.5)
    ax.set_ylim(-0.7, n - 0.35)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Answer-change rate (%)  (↑ reacts more to image)", fontsize=7.0)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False,
              handletextpad=0.3, columnspacing=1.2, borderaxespad=0.0, fontsize=6.6)


def draw_panel_e(fig: plt.Figure, rect: list[float]) -> None:
    ax = fig.add_axes(rect)
    style_axes(ax, grid_axis="y")

    x = np.arange(len(URGENCY_DATA))
    w = 0.28
    off = 0.165

    for i, (label, ab, ab_lo, ab_hi, pr, pr_lo, pr_hi, drop_txt) in enumerate(URGENCY_DATA):
        ax.bar(i - off, ab, width=w, color=BLUE, linewidth=0, zorder=2,
               label="Without report" if i == 0 else None)
        ax.errorbar([i - off], [ab], yerr=[[ab - ab_lo], [ab_hi - ab]], fmt="none", ecolor=INK,
                    elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=4)
        ax.text(i - off, ab_hi + 0.8, f"{ab:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=INK)

        ax.bar(i + off, pr, width=w, color=RED, linewidth=0, zorder=2,
               label="With report" if i == 0 else None)
        ax.errorbar([i + off], [pr], yerr=[[pr - pr_lo], [pr_hi - pr]], fmt="none", ecolor=INK,
                    elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=4)
        ax.text(i + off, pr_hi + 0.8, f"{pr:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=INK)

        ratio_txt = drop_txt.replace("x", "×").replace(" drop", " lower")
        ax.text(i + off, pr_hi + 4.8, ratio_txt, ha="center", va="bottom", fontsize=6.3, color=RED,
                fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in URGENCY_DATA], fontsize=7.0)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.52, 1.56)
    ax.set_ylim(0, 36.5)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_ylabel("Answer-change rate (%)", fontsize=7.2)
    ax.legend(loc="upper right", frameon=False, handlelength=1.1, handleheight=0.8,
              borderaxespad=0.1, labelspacing=0.3, fontsize=6.6)


def add_panel_header(fig: plt.Figure, letter: str, x_let: float, x_tit: float, y: float,
                     title: str, subtitle: str | None = None) -> None:
    fig.text(x_let, y, letter, fontsize=10.5, fontweight="bold", color=INK, va="baseline", ha="left")
    fig.text(x_tit, y, title, fontsize=8.3, fontweight="bold", color=INK, va="baseline", ha="left")
    if subtitle:
        fig.text(x_tit, y - 0.020, subtitle, fontsize=6.6, color=GREY, va="baseline", ha="left")


def main() -> None:
    configure_style()

    fig = plt.figure(figsize=(7.3, 6.95), facecolor="white")

    add_panel_header(fig, "a", 0.015, 0.040, 0.968,
                     "Radiograph-swap test design (MedGemma-27B)",
                     "Same question asked on two scans of the same patient, without or with the prior report")
    add_panel_header(fig, "b", 0.700, 0.725, 0.968,
                     "4.5× fewer answer changes",
                     "41,587 questions, 293 patients (95% CI)")
    add_panel_header(fig, "c", 0.015, 0.040, 0.620,
                     "Most confidence shifts shrink below 0.5 logits",
                     "44,786 questions; 68% barely move with a report vs 22% without")
    add_panel_header(fig, "d", 0.460, 0.485, 0.620,
                     "Acute findings (*) lose the most responsiveness",
                     "13 findings, 3,199 questions each; Δ = with minus without report (pp)")
    add_panel_header(fig, "e", 0.015, 0.040, 0.292,
                     "Drop is steepest for acute findings",
                     "Pooled by clinical urgency, 293 patients (95% CI)")

    draw_panel_a(fig, [0.010, 0.652, 0.680, 0.288])
    draw_panel_b(fig, [0.778, 0.704, 0.198, 0.218])
    draw_panel_c(fig, [0.082, 0.382, 0.348, 0.196])
    draw_panel_d(fig, [0.625, 0.072, 0.352, 0.484])
    draw_panel_e(fig, [0.082, 0.072, 0.348, 0.182])

    pdf_path = OUT_DIR / "fig1_phenomenon.pdf"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()

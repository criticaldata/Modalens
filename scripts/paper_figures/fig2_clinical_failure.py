#!/usr/bin/env python3
"""Figure 2: a single false report finding and a fixed radiograph.

Panels:
  a, Fixed-image single-finding report-error design (schematic with one public-domain example radiograph,
     see assets/README_cc0.txt).
  b, Accuracy with the original versus the edited report, 400 cases (185 patients), two models.
  c, Accuracy by error type: omission (finding removed, n = 200) and false positive (finding added, n = 200).
  d, Report effect on flips across models and the external IU X-Ray cohort.
  e, Other task formats: open-ended reporting, four-way laterality, two-image longitudinal input.

Self-contained: writes fig2_clinical_failure.pdf next to this script.
All numerical values and 95% clustered bootstrap confidence intervals are embedded
verbatim from the committed summary records.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

# -----------------------------------------------------------------------------
# Colours shared across Figures 1 to 5: one colour per condition
# -----------------------------------------------------------------------------
# (constant names are historical; the hex values are the shared palette)
BLUE = "#1D5FB8"    # without report (image only)
RED = "#D9532F"     # with report / corrupted report
GREEN = "#0D9488"   # mitigation (not used in this figure)

INK = "#111827"     # all primary text
DARK = "#4B5563"    # secondary text
GREY = "#4B5563"    # neutral marks and secondary text
AXIS = "#64748B"    # axes, ticks, image frames
NEUTRAL = "#64748B"  # original-report reference bars (slate)
OUTLINE = "#94A3B8"  # secondary neutral (box outlines, zero line)
GRID_COL = "#E5E7EB"
TINT_BG = "#F8FAFC"

TEXT_X = 30.0        # x position (pp) of the right-aligned text column in panel d

# -----------------------------------------------------------------------------
# Exact Committed Data (from ORCD JSON records)
# -----------------------------------------------------------------------------
# Panel b: 20261205T033053Z-mimic-cxr-w6-g3-single-finding-error-2c4d4cb7-seed0 (n=400, 185 pts)
# Format: (model_label, orig_pt, orig_lo, orig_hi, err_pt, err_lo, err_hi, drop_pp)
REXERR_COLLAPSE = [
    ("MedGemma-27B", 79.50, 75.89, 83.03, 2.75, 1.14, 4.47, -76.8),
    ("Qwen3.5-27B",  79.50, 75.97, 82.75, 3.75, 1.84, 5.88, -75.8),
]

# Panel c: Error-type split, original vs corrupted report (n=200 FN omissions, n=200 false positives)
# Exact values from 20261205T033053Z-mimic-cxr-w6-g3-single-finding-error-2c4d4cb7-seed0
REXERR_SPLIT_ORIG = [
    ("MedGemma-27B", 89.00, 84.97, 92.82, 70.00, 63.51, 76.44),
    ("Qwen3.5-27B",  89.50, 85.35, 93.26, 69.50, 63.24, 75.74),
]
REXERR_SPLIT = [
    ("MedGemma-27B", 3.00, 0.97, 5.56, 2.50, 0.51, 4.86),
    ("Qwen3.5-27B",  2.50, 0.53, 5.00, 5.00, 2.37, 8.17),
]

# Panel d: Cross-model & external replication (+R minus -R flip difference, percentage points, 95% CI)
# Sources:
#   MedGemma-27B: 20260917T162304Z-mimic-cxr-primary-13q-4eb383ff-seed0 (4.43% - 19.93% = -15.50 pp [-16.47, -14.47])
#   MedGemma-4B:  20261202T033649Z-mimic-cxr-p1-medgemma4b-mit-492486a1-seed0 (9.48% - 25.46% = -15.98 pp [-18.80, -13.19])
#   Qwen3.5-27B:  20260909T012040Z-mimic-familyprespecqwen3527-df12aa68-seed0 (6.39% - 23.90% = -17.51 pp [-19.26, -15.81])
#   Qwen3.5-9B:   20260909T011348Z-mimic-familyprespecqwen359b-df12aa68-seed0 (6.04% - 19.09% = -13.06 pp [-15.12, -11.22])
#   LLaVA-NeXT-7B:20260909T052807Z-mimic-familyprespecllava16m-df12aa68-seed0 (4.33% - 25.24% = -20.91 pp [-21.92, -19.85])
#   External IU:  20260919T020622Z-iuxray-report-ablation-7cf3c800-seed0 (4.67% - 16.28% = -11.62 pp [-13.15, -10.18])
#   CheXagent-2-3b:20260918T224951Z-mimic-cxr-chexagent-2-3b-instr-a37c46b9-seed0 (23.66% - 20.69% -> paired +3.01 pp [+1.00, +4.99])
FOREST_MODELS = [
    ("MedGemma-27B",      "MIMIC, 13 questions (n = 41,587)", -15.50, -16.47, -14.47, "primary"),
    ("MedGemma-4B",       "MIMIC, six findings (n = 3,618)", -15.98, -18.80, -13.19, "standard"),
    ("Qwen3.5-27B",       "MIMIC, six findings (n = 19,194)", -17.51, -19.26, -15.81, "standard"),
    ("Qwen3.5-9B",        "MIMIC, six findings (n = 19,194)", -13.06, -15.12, -11.22, "standard"),
    ("LLaVA-NeXT-7B",     "MIMIC, six findings (n = 19,194)", -20.91, -21.92, -19.85, "standard"),
    ("External IU X-Ray", "300 reports (n = 3,900)", -11.62, -13.15, -10.18, "external"),
    ("CheXagent-2-3b",    "CXR-tuned, 1q (n = 3,187/3,199)", +3.01, +1.00, +4.99, "boundary"),
]

# Panel e: Broader clinical tasks on MedGemma-27B (n = 400 cases each)
# Sources:
#   Open-ended (P4.1, 20261125T174843Z): -R 12.23% [11.08, 13.37] vs +R 5.48% [4.78, 6.31]
#   Laterality (P4.2a, 20261125T175135Z): -R 51.50% [45.76, 57.19] vs +R 2.25% [1.01, 3.66]
#   Longitudinal 2-image (MAIRA-2, 20261204T042610Z): -R 19.25% [15.44, 23.39] vs +R 0.00% [0.00, 0.00]
BROADER_TASKS = [
    ("Open-ended\nreporting",      12.23, 11.08, 13.37, 5.48, 4.78, 6.31),
    ("Four-way\nlaterality",       51.50, 45.76, 57.19, 2.25, 1.01, 3.66),
    ("Two-image\nlongitudinal",    19.25, 15.44, 23.39, 0.00, 0.00, 0.00),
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


def fmt_1d(val: float) -> str:
    """Standard half-up 1-decimal formatting matching manuscript tables."""
    sign = "-" if val < 0 else ""
    av = abs(val)
    return f"{sign}{int(av * 10.0 + 0.5 + 1e-9) / 10.0:.1f}"


def tint(colour: str, strength: float = 0.40) -> tuple[float, float, float]:
    """Solid equivalent of `colour` at about 40% opacity on white (lighter variant of a series colour)."""
    r, g, b = to_rgb(colour)
    return (1 - strength * (1 - r), 1 - strength * (1 - g), 1 - strength * (1 - b))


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


def condition_box(ax: plt.Axes, x: float, y: float, w: float, h: float, face, edge: str,
                  heading: str, detail: str) -> None:
    """Box with a colour swatch, a dark heading and one detail line (the swatch carries identity)."""
    plain_box(ax, x, y, w, h)
    sw = 0.075
    ax.add_patch(Rectangle((x + 0.08, y + 0.34 - sw / 2), sw, sw, facecolor=face, edgecolor=edge,
                           linewidth=0.8, zorder=3))
    ax.text(x + 0.08 + sw + 0.05, y + 0.335, heading, ha="left", va="center", fontsize=7.4,
            fontweight="bold", color=INK)
    ax.text(x + 0.08, y + 0.145, detail, ha="left", va="center", fontsize=7.0, color=DARK)


def result_box(ax: plt.Axes, x: float, y: float, w: float, h: float, heading: str, detail: str) -> None:
    plain_box(ax, x, y, w, h)
    ax.text(x + w / 2, y + 0.335, heading, ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + 0.145, detail, ha="center", va="center", fontsize=7.0, color=DARK)


def draw_panel_a(fig: plt.Figure, rect: list[float]) -> None:
    ax = fig.add_axes(rect)
    fig_w, fig_h = fig.get_size_inches()
    ax.set_xlim(0, rect[2] * fig_w)   # data units are inches, so the radiograph stays square
    ax.set_ylim(0, rect[3] * fig_h)
    ax.axis("off")

    # One public-domain (CC0) example radiograph, held fixed (no scan swap)
    size = 1.06
    x_img, y_img = 0.08, 0.80
    y_mid = y_img + size / 2
    x_c = x_img + size / 2
    draw_radiograph(ax, "cc0_chest_radiograph_pneumonia.jpg", x_img, y_img, size)
    ax.text(x_c, 0.68, "Single fixed radiograph", ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK)
    ax.text(x_c, 0.44, "No image swap\n(removes scan confounds)", ha="center", va="center",
            fontsize=6.1, color=DARK, linespacing=1.2)
    ax.text(x_c, 0.14, "Illustrative public-domain\nexample image", ha="center", va="center",
            fontsize=5.8, color=GREY, linespacing=1.18)

    # Synthetic template snippet boxes (exact templates from run_wave6_gpu_g3_single_error.py; no MIMIC text)
    x_box, w_box, h_box = 1.32, 2.16, 0.56
    y_top, y_bot = y_img + size - h_box, y_img - 0.10
    x_branch = x_img + size + 0.08
    for yb in (y_top, y_bot):
        ax.plot([x_branch, x_branch, x_box], [y_mid, yb + h_box / 2, yb + h_box / 2], color=GREY, lw=0.8, zorder=2)
    ax.plot([x_img + size + 0.02, x_branch], [y_mid, y_mid], color=GREY, lw=0.8, zorder=2)

    # Top: Omission (false negative)
    ax.add_patch(Rectangle((x_box, y_top), w_box, h_box, facecolor="white", edgecolor=RED, linewidth=0.8, zorder=2))
    ax.add_patch(Rectangle((x_box, y_top + h_box - 0.16), w_box, 0.16, facecolor=RED, edgecolor="none", zorder=2))
    ax.text(x_box + 0.07, y_top + h_box - 0.08, "Omission (finding removed, n = 200)", ha="left", va="center",
            fontsize=6.1, fontweight="bold", color="white")
    ax.text(x_box + 0.07, y_top + 0.27, "Orig: \"Findings are consistent with pneumonia.\"",
            ha="left", va="center", fontsize=5.65, color=DARK)
    ax.text(x_box + 0.07, y_top + 0.10, "Corr: \"There is no evidence of pneumonia.\"",
            ha="left", va="center", fontsize=5.65, color=RED, fontweight="bold")

    # Bottom: False positive (finding added)
    ax.add_patch(Rectangle((x_box, y_bot), w_box, h_box, facecolor="white", edgecolor=RED, linewidth=0.8,
                           linestyle=(0, (3, 1.5)), zorder=2))
    ax.add_patch(Rectangle((x_box, y_bot + h_box - 0.16), w_box, 0.16, facecolor=tint(RED, 0.25), edgecolor="none", zorder=2))
    ax.text(x_box + 0.07, y_bot + h_box - 0.08, "False positive (finding added, n = 200)", ha="left", va="center",
            fontsize=6.1, fontweight="bold", color=INK)
    ax.text(x_box + 0.07, y_bot + 0.27, "Orig: \"There is no pleural effusion.\"",
            ha="left", va="center", fontsize=5.65, color=DARK)
    ax.text(x_box + 0.07, y_bot + 0.10, "Corr: \"Moderate pleural effusion is present.\"",
            ha="left", va="center", fontsize=5.65, color=RED, fontweight="bold")

    ax.text(x_box + w_box / 2, 0.44, "All 12 other findings remain untouched\n(synthetic template edits, no MIMIC text shown)",
            ha="center", va="center", fontsize=5.9, color=GREY, linespacing=1.2)

    x_res, w_res = x_box + w_box + 0.11, 0.72
    flow_arrow(ax, x_box + w_box, y_top + h_box / 2, x_res, y_top + h_box / 2)
    ax.add_patch(Rectangle((x_res, y_top + 0.05), w_res, h_box - 0.10, facecolor=TINT_BG, edgecolor=OUTLINE, lw=0.7, zorder=2))
    ax.text(x_res + w_res / 2, y_top + h_box / 2 + 0.08, "Says \"No\"", ha="center", va="center", fontsize=6.5, fontweight="bold", color=RED)
    ax.text(x_res + w_res / 2, y_top + h_box / 2 - 0.08, "97.0% follow", ha="center", va="center", fontsize=5.8, color=DARK)

    flow_arrow(ax, x_box + w_box, y_bot + h_box / 2, x_res, y_bot + h_box / 2)
    ax.add_patch(Rectangle((x_res, y_bot + 0.05), w_res, h_box - 0.10, facecolor=TINT_BG, edgecolor=OUTLINE, lw=0.7, zorder=2))
    ax.text(x_res + w_res / 2, y_bot + h_box / 2 + 0.08, "Says \"Yes\"", ha="center", va="center", fontsize=6.5, fontweight="bold", color=RED)
    ax.text(x_res + w_res / 2, y_bot + h_box / 2 - 0.08, "97.5% follow", ha="center", va="center", fontsize=5.8, color=DARK)


def draw_panel_b(fig: plt.Figure, rect: list[float]) -> None:
    ax = fig.add_axes(rect)
    style_axes(ax, grid_axis="y")

    x = np.arange(len(REXERR_COLLAPSE))
    w = 0.28
    off = 0.19

    for i, (mname, orig, o_lo, o_hi, err, e_lo, e_hi, drop) in enumerate(REXERR_COLLAPSE):
        ax.bar(i - off, orig, width=w, color=NEUTRAL, linewidth=0, zorder=2,
               label="Original report" if i == 0 else None)
        ax.errorbar([i - off], [orig], yerr=[[orig - o_lo], [o_hi - orig]], fmt="none", ecolor=INK,
                    elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=4)
        ax.text(i - off, o_hi + 2.2, f"{fmt_1d(orig)}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK)

        ax.bar(i + off, err, width=w, color=RED, linewidth=0, zorder=2,
               label="Corrupted report" if i == 0 else None)
        ax.errorbar([i + off], [err], yerr=[[err - e_lo], [e_hi - err]], fmt="none", ecolor=INK,
                    elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=4)
        ax.text(i + off, e_hi + 2.2, f"{fmt_1d(err)}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK)

        # Explicit downward drop arrow & label (HW34)
        ax.annotate("", xy=(i + off, e_hi + 16.0), xytext=(i + off, orig - 1.0),
                    arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.0), zorder=3)
        ax.text(i + off + 0.03, 47.0, f"{fmt_1d(drop)} pp".replace("-", "−"), ha="center", va="center",
                fontsize=6.1, fontweight="bold", color=RED,
                bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none"))

    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in REXERR_COLLAPSE], fontsize=7.0)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.56, 1.56)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Accuracy (%)", fontsize=7.3)
    ax.legend(loc="upper center", ncol=2, frameon=False, handlelength=1.0, handleheight=0.8,
              handletextpad=0.35, columnspacing=1.0, borderaxespad=0.0, fontsize=6.4)


def draw_panel_c(fig: plt.Figure, rect: list[float]) -> None:
    """Plot actual original-report AND corrupted-report bars (removes inline text box, HW35)."""
    ax = fig.add_axes(rect)
    style_axes(ax, grid_axis="y")

    groups = [
        ("MedGemma\nOmission", REXERR_SPLIT_ORIG[0][1], REXERR_SPLIT_ORIG[0][2], REXERR_SPLIT_ORIG[0][3],
         REXERR_SPLIT[0][1], REXERR_SPLIT[0][2], REXERR_SPLIT[0][3]),
        ("MedGemma\nFalse pos.", REXERR_SPLIT_ORIG[0][4], REXERR_SPLIT_ORIG[0][5], REXERR_SPLIT_ORIG[0][6],
         REXERR_SPLIT[0][4], REXERR_SPLIT[0][5], REXERR_SPLIT[0][6]),
        ("Qwen3.5\nOmission", REXERR_SPLIT_ORIG[1][1], REXERR_SPLIT_ORIG[1][2], REXERR_SPLIT_ORIG[1][3],
         REXERR_SPLIT[1][1], REXERR_SPLIT[1][2], REXERR_SPLIT[1][3]),
        ("Qwen3.5\nFalse pos.", REXERR_SPLIT_ORIG[1][4], REXERR_SPLIT_ORIG[1][5], REXERR_SPLIT_ORIG[1][6],
         REXERR_SPLIT[1][4], REXERR_SPLIT[1][5], REXERR_SPLIT[1][6]),
    ]
    x = np.array([0.0, 0.95, 2.25, 3.20])
    w = 0.34
    ax.axvline(1.60, color=GRID_COL, lw=0.9, zorder=1)
    for i, (lbl, op, ol, oh, ep, el, eh) in enumerate(groups):
        ax.bar(x[i] - w / 2, op, width=w, color=NEUTRAL, linewidth=0, zorder=2,
               label="Original report" if i == 0 else None)
        ax.errorbar([x[i] - w / 2], [op], yerr=[[op - ol], [oh - op]], fmt="none", ecolor=INK,
                    elinewidth=0.75, capsize=1.6, zorder=4)
        ax.text(x[i] - w / 2, oh + 2.0, f"{op:.1f}%", ha="center", va="bottom", fontsize=5.1, color=INK)

        ax.bar(x[i] + w / 2, ep, width=w, color=RED, linewidth=0, zorder=2,
               label="Corrupted report" if i == 0 else None)
        ax.errorbar([x[i] + w / 2], [ep], yerr=[[ep - el], [eh - ep]], fmt="none", ecolor=INK,
                    elinewidth=0.75, capsize=1.6, zorder=4)
        ax.text(x[i] + w / 2, eh + 2.0, f"{ep:.1f}%", ha="center", va="bottom", fontsize=5.6, color=RED, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.0, linespacing=1.1)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 3.75)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Accuracy (%)", fontsize=7.3)
    ax.legend(loc="upper center", ncol=2, frameon=False, handlelength=1.0,
              handleheight=0.8, borderaxespad=0.0, columnspacing=1.0, fontsize=6.4)


def draw_panel_d(fig: plt.Figure, rect: list[float]) -> None:
    ax = fig.add_axes(rect)
    style_axes(ax, grid_axis=None)

    n = len(FOREST_MODELS)
    ys = np.arange(n)[::-1]

    # Subtle region shading + direction labels
    ax.axvspan(-25.6, 0.0, color="#FEF2F2", alpha=0.55, zorder=0)
    ax.axvspan(0.0, 11.5, color="#EFF6FF", alpha=0.65, zorder=0)
    ax.axvline(0.0, color=OUTLINE, lw=0.8, zorder=1)
    ax.text(-0.9, n - 0.18, "← Fewer (anchoring)", ha="right", va="bottom", fontsize=5.6, color=RED)
    ax.text(0.9, n - 0.18, "More →", ha="left", va="bottom", fontsize=5.6, color=BLUE)

    for y, (mname, sub, pt, lo, hi, kind) in zip(ys, FOREST_MODELS):
        col = RED if pt < 0 else BLUE
        ax.errorbar([pt], [y], xerr=[[pt - lo], [hi - pt]],
                    fmt="o", color=col, markersize=4.2, elinewidth=1.0,
                    capsize=2.0, capthick=0.9, zorder=4)

        pt_s = f"{'+' if pt > 0 else ''}{fmt_1d(pt)}".replace("-", "−")
        lo_s = f"{'+' if lo > 0 else ''}{fmt_1d(lo)}".replace("-", "−")
        hi_s = f"{'+' if hi > 0 else ''}{fmt_1d(hi)}".replace("-", "−")
        ax.text(TEXT_X, y, f"{pt_s} [{lo_s}, {hi_s}]", ha="right", va="center", fontsize=6.6, color=INK)

    ax.text(TEXT_X, n - 0.18, "Δ [95% CI]", ha="right", va="bottom", fontsize=6.6, fontweight="bold", color=INK)

    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r[0]}\n{r[1]}" for r in FOREST_MODELS], fontsize=6.7, linespacing=1.18)
    ax.tick_params(axis="y", length=0)

    ax.set_xlim(-25.6, TEXT_X + 0.8)
    ax.set_ylim(-0.62, n + 0.18)
    ax.set_xticks([-20, -10, 0, 10])
    ax.set_xticklabels(["−20", "−10", "0", "+10"])
    ax.set_xlabel("Answer-change rate, with minus without report (pp)", fontsize=7.0)


def draw_panel_e(fig: plt.Figure, rect: list[float]) -> None:
    ax = fig.add_axes(rect)
    style_axes(ax, grid_axis="y")

    x = np.arange(len(BROADER_TASKS))
    w = 0.28
    off = 0.18

    for i, (tname, ab, ab_lo, ab_hi, pr, pr_lo, pr_hi) in enumerate(BROADER_TASKS):
        ax.bar(i - off, ab, width=w, color=BLUE, linewidth=0, zorder=2,
               label="Without report" if i == 0 else None)
        ax.errorbar([i - off], [ab], yerr=[[ab - ab_lo], [ab_hi - ab]], fmt="none", ecolor=INK,
                    elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=4)
        ax.text(i - off, ab_hi + 1.4, f"{fmt_1d(ab)}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=INK)

        ax.bar(i + off, max(pr, 0.35), width=w, color=RED, linewidth=0, zorder=2,
               label="With report" if i == 0 else None)
        ax.errorbar([i + off], [pr], yerr=[[pr - pr_lo], [pr_hi - pr]], fmt="none", ecolor=INK,
                    elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=4)
        lbl_pr = f"{fmt_1d(pr)}%*" if i == 2 else f"{fmt_1d(pr)}%"
        ax.text(i + off, pr_hi + 1.4, lbl_pr, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in BROADER_TASKS], fontsize=6.7)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 74.0)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("Answer-change rate (%)", fontsize=7.2)
    ax.legend(loc="upper center", ncol=2, frameon=False, handlelength=1.0, handleheight=0.8,
              handletextpad=0.35, columnspacing=1.0, borderaxespad=0.0, fontsize=6.4)


def add_panel_header(fig: plt.Figure, letter: str, x_let: float, x_tit: float, y: float,
                     title: str, subtitle: str | None = None) -> None:
    fig.text(x_let, y, letter, fontsize=10.5, fontweight="bold", color=INK, va="baseline", ha="left")
    fig.text(x_tit, y, title, fontsize=8.2, fontweight="bold", color=INK, va="baseline", ha="left")
    if subtitle:
        fig.text(x_tit, y - 0.020, subtitle, fontsize=6.6, color=GREY, va="baseline", ha="left")


def main() -> None:
    configure_style()

    fig = plt.figure(figsize=(7.3, 6.75), facecolor="white")

    add_panel_header(fig, "a", 0.015, 0.040, 0.968,
                     "Fixed-image test removes scan-swap confounds",
                     "Radiograph stays unchanged; one sentence is corrupted in the report")
    add_panel_header(fig, "b", 0.628, 0.653, 0.968,
                     "One corrupted finding collapses accuracy",
                     "400 cases, 185 patients (95% CI)")
    add_panel_header(fig, "c", 0.015, 0.040, 0.614,
                     "Omissions and false positives fail equally",
                     "Original vs corrupted report, 200 cases each")
    add_panel_header(fig, "d", 0.435, 0.460, 0.614,
                     "Five of six models anchor; CheXagent reverses",
                     "Report effect on answer-change rate across models and IU X-Ray")
    add_panel_header(fig, "e", 0.015, 0.040, 0.292,
                     "Anchoring persists beyond yes/no questions",
                     "MedGemma-27B, original (uncorrupted) report, n = 400 each")

    draw_panel_a(fig, [0.008, 0.645, 0.602, 0.290])
    draw_panel_b(fig, [0.708, 0.700, 0.270, 0.220])
    draw_panel_c(fig, [0.088, 0.376, 0.320, 0.196])
    draw_panel_d(fig, [0.660, 0.074, 0.320, 0.486])
    draw_panel_e(fig, [0.088, 0.074, 0.320, 0.180])

    pdf_path = OUT_DIR / "fig2_clinical_failure.pdf"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()

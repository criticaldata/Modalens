#!/usr/bin/env python3
"""Generate Figure 4 (fig4_mitigation.pdf).

Self-contained: every plotted value is written in this file and the PDF is
saved next to this script.

Colours: blue = without report, orange = with report, green = mitigation,
blue-grey = controls and baselines.

Every number and 95% clustered bootstrap CI was copied from these MODALENS run
records (names only, nothing is read at run time):
  - Panel a: 13-question primary (G4 20261204T224526Z, MIT-2 20261125T020701Z,
             MIT-3 20261125T035845Z, G5 LoRA 20261205T041545Z) and the n=400
             decoding baselines (W5B 20261203T140648Z). The x values are the
             balanced changed-case accuracy scored on the asked finding's own
             label of the swapped study (asked-label pack, arms13 record
             20261209T123218Z, keys fig4a.medgemma27b and fig4a.decoding_400)
  - Panel b: fixed-image single-finding errors (G3 20261205T033053Z, n=400, 185 patients)
  - Panel c: other models and IU X-Ray (G5, W5A 27B 20261204T023108Z,
             W5A 4B 20261203T131516Z, P1 4B 20261202T033649Z,
             G7 Qwen3.5-9B 20261205T052938Z, IU base 27B 20260919T020622Z)
  - Panel d: MedGemma-4B training ablations and 3 seeds (G2 20261205T043048Z,
             n=3,618, 62 patients); BALANCED changed-case accuracy scored on the
             asked finding's own label (asked-label pack, sixfinding record
             20261209T123222Z, key fig4d_table_s6_ablations, field
             balanced_changed_acc.new; chance = 50%, as in panel a)
  - Panel e: 20% image-disjoint VQA replay (G11 27B 20261207T175132Z and
             4B 20261207T175848Z)
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

# One colour per condition, shared across the figures
# (constant names are historical; the hex values are the shared palette).
BLUE = "#1D5FB8"        # without report (image only)
RED = "#D9532F"         # with report / corrupted report
GREEN = "#0D9488"       # mitigation
GREY = "#4B5563"        # secondary text, leader lines, chance line
GREY_DARK = "#64748B"   # axes, ticks, secondary text
GREY_LIGHT = "#94A3B8"  # divider lines between blocks of a panel
NEUTRAL_DARK = "#475569"   # dark slate: control and baseline data marks
NEUTRAL_MID = "#94A3B8"    # mid slate: secondary control data marks
NEUTRAL_LIGHT = "#CBD5E1"  # light slate: light neutral marks (connectors)
INK = "#111827"         # all primary text
GRID = "#E5E7EB"
LIGHT_ALPHA = 0.38

FIG_W, FIG_H = 7.4, 8.2
OUT_DIR = Path(__file__).resolve().parent


def pick_sans() -> str:
    """Return the first installed sans-serif family so all text shares one font."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"):
        if name in installed:
            return name
    return "DejaVu Sans"


def setup_rcparams() -> None:
    sans = pick_sans()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [sans, "DejaVu Sans"],
        "font.size": 7.2,
        "axes.labelsize": 7.4,
        "axes.labelcolor": INK,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": GREY_DARK,
        "xtick.color": GREY_DARK,
        "ytick.color": GREY_DARK,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "legend.frameon": False,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def r1(val: float) -> str:
    """Half-up 1-decimal formatting matching manuscript rounding (e.g., 58.25 -> 58.3)."""
    return str(Decimal(f"{val:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def light(col: str):
    """Solid equivalent of `col` at LIGHT_ALPHA opacity on white (gridlines do not show through)."""
    r, g, b = to_rgb(col)
    return (1 - LIGHT_ALPHA * (1 - r), 1 - LIGHT_ALPHA * (1 - g), 1 - LIGHT_ALPHA * (1 - b))


def axes_in(fig: plt.Figure, left: float, bottom: float, width: float, height: float) -> plt.Axes:
    """Add axes with the rectangle given in inches."""
    return fig.add_axes([left / FIG_W, bottom / FIG_H, width / FIG_W, height / FIG_H])


def style_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, color=GRID, linewidth=0.5)


def panel_heading(
    fig: plt.Figure, ax: plt.Axes, x_in: float, letter: str, title: str, subtitle: str,
    key_handles: list | None = None,
) -> None:
    """Letter, title, one subtitle line and an optional key row above the axes."""
    top_in = ax.get_position().y1 * FIG_H
    y_key = top_in + 0.045
    y_sub = top_in + 0.245
    y_title = y_sub + 0.135
    x_text = x_in + 0.18
    fig.text(x_in / FIG_W, y_title / FIG_H, letter, fontsize=10, fontweight="bold", color=INK, ha="left", va="baseline")
    fig.text(x_text / FIG_W, y_title / FIG_H, title, fontsize=8.2, fontweight="bold", color=INK, ha="left", va="baseline")
    fig.text(x_text / FIG_W, y_sub / FIG_H, subtitle, fontsize=6.8, color=GREY, ha="left", va="baseline")
    if key_handles:
        leg = fig.legend(
            handles=key_handles, loc="lower left",
            bbox_to_anchor=(x_text / FIG_W, y_key / FIG_H),
            ncol=len(key_handles), frameon=False, fontsize=6.2,
            borderpad=0.0, borderaxespad=0.0, handlelength=0.95, handletextpad=0.35, columnspacing=0.95,
        )
        for txt in leg.get_texts():
            txt.set_color(INK)


def build_figure4() -> plt.Figure:
    setup_rcparams()
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    # Axes rectangles in inches: left, bottom, width, height
    ax_a = axes_in(fig, 0.60, 5.82, 3.05, 1.84)
    ax_b = axes_in(fig, 4.35, 5.82, 2.95, 1.84)
    ax_c = axes_in(fig, 1.62, 2.98, 2.03, 1.85)
    ax_d = axes_in(fig, 4.95, 2.98, 2.35, 1.85)
    ax_e = axes_in(fig, 0.60, 0.50, 6.70, 1.37)

    # ==========================================================================
    # Panel a: accuracy trade-off across interventions (HW53: single marker type,
    # NO bubble-area encoding, explicit colour legend, dashed subset box)
    # ==========================================================================
    style_grid(ax_a, "both")

    pts_13q = [
        ("With report",          34.82, 33.68, 35.94, 79.65, 78.89, 80.40, 4.43, RED),
        ("Stale-prior warning",  36.55, 35.49, 37.69, 80.47, 79.75, 81.20, 3.98, NEUTRAL_DARK),
        ("Without report",       54.80, 53.81, 55.79, 69.80, 69.00, 70.64, 19.93, BLUE),
        ("Indication-only",      52.50, 51.48, 53.54, 71.10, 70.28, 71.94, 14.56, GREEN),
        ("Describe-first",       48.21, 47.09, 49.29, 72.42, 71.54, 73.24, 18.28, GREEN),
        ("Counterfactual LoRA",  52.30, 50.66, 53.84, 74.43, 73.37, 75.49, 27.98, GREEN),
    ]

    # n = 400 decoding subset (balanced changed-case accuracy, same x axis)
    pts_400 = [
        ("VCD",  7.10, 4.34, 10.43, 93.57, 90.83, 95.93, 1.00, NEUTRAL_DARK),
        ("PAI",  7.99, 4.45, 12.08, 93.29, 90.30, 95.89, 1.50, NEUTRAL_DARK),
        ("+R",   7.51, 4.60, 10.86, 93.57, 90.83, 95.93, 0.50, RED),
    ]

    # Subtle dashed rectangle grouping the n = 400 decoding subset
    ax_a.add_patch(mpatches.Rectangle(
        (3.4, 89.2), 10.0, 7.6, facecolor="#F8FAFC", edgecolor=GREY_LIGHT,
        linewidth=0.6, linestyle=(0, (3, 2)), zorder=1,
    ))

    MARKER_S = 34.0  # uniform circle size for every arm (no area encoding)
    for lbl, x, xlo, xhi, y, ylo, yhi, fl, col in pts_400 + pts_13q:
        ax_a.errorbar(
            x, y, xerr=[[x - xlo], [xhi - x]], yerr=[[y - ylo], [yhi - y]],
            fmt="none", ecolor=NEUTRAL_MID, elinewidth=0.65, capsize=1.4, zorder=3,
        )
        ax_a.scatter(
            x, y, s=MARKER_S, marker="o", color=col, edgecolor="white",
            linewidth=0.6, zorder=4,
        )

    # Direct labels (answer-change rate in parentheses)
    label_specs = [
        ("Stale-prior warning (4.0%)", (35.8, 80.9), (32.8, 84.5), "right", (1.0, 0.5)),
        ("Indication-only (14.6%)", (51.5, 70.7), (44.6, 69.5), "right", (1.0, 0.5)),
        ("Without report (19.9%)", (53.8, 69.1), (44.6, 66.6), "right", (1.0, 0.5)),
        ("Counterfactual LoRA (28.0%)", (51.1, 74.8), (45.2, 76.2), "right", (1.0, 0.5)),
    ]
    for txt, xy, xytext, ha, relpos in label_specs:
        ax_a.annotate(
            txt, xy=xy, xytext=xytext, fontsize=6.2, color=INK, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY, shrinkA=1.0, shrinkB=1.0, relpos=relpos),
            zorder=6,
        )
    ax_a.text(32.8, 79.4, "With report (4.4%)", fontsize=6.2, color=INK, ha="right", va="center", zorder=6)
    ax_a.text(46.2, 72.7, "Describe-first (18.3%)", fontsize=6.2, color=INK, ha="right", va="center", zorder=6)
    ax_a.text(
        14.6, 93.0, "n = 400 subset:\nwith report (0.5%),\nVCD (1.0%), PAI (1.5%)",
        fontsize=6.0, color=INK, ha="left", va="center", linespacing=1.18, zorder=6,
    )

    ax_a.axvline(50.0, color=GREY, linestyle=(0, (4, 2)), linewidth=0.7, zorder=1)
    ax_a.text(50.6, 97.2, "50% chance", fontsize=6.1, color=INK, ha="left", va="top", zorder=6)

    ax_a.set_xlim(2.0, 60.0)
    ax_a.set_ylim(65.0, 98.0)
    ax_a.set_xlabel("Balanced changed-case accuracy (%)")
    ax_a.set_ylabel("Unchanged balanced accuracy (%)")

    key_a = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=BLUE, markeredgecolor="none", ms=4.3, label="Without report"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=RED, markeredgecolor="none", ms=4.3, label="With report"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=NEUTRAL_DARK, markeredgecolor="none", ms=4.3, label="Failed baseline"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=GREEN, markeredgecolor="none", ms=4.3, label="Mitigation"),
    ]
    panel_heading(
        fig, ax_a, 0.10, "a", "Mitigations stay near 50% chance on changed cases",
        "MedGemma-27B; answer-change rate (%) in parentheses; 95% CI",
        key_handles=key_a,
    )

    # ==========================================================================
    # Panel b: accuracy when the report contains one corrupted finding (HW54)
    # ==========================================================================
    style_grid(ax_b, "y")

    arms_b = [
        ("Corrupted\nreport",      2.75,  1.14,  4.47,  3.00,  0.97,  5.56, RED),
        ("Indication-\nonly",     63.86, 58.99, 68.56, 71.98, 65.48, 78.45, GREEN),
        ("Describe-\nfirst",      58.25, 53.32, 63.05, 56.00, 48.92, 62.83, GREEN),
        ("Counterfactual\nLoRA",  56.25, 51.79, 60.96, 73.50, 66.84, 79.69, GREEN),
    ]

    x_b = np.arange(len(arms_b))
    w_b = 0.36
    gap_b = 0.07   # small gap between the two bars of a pair

    ax_b.axhline(79.50, color=NEUTRAL_DARK, linestyle=(0, (4, 2)), linewidth=0.8, zorder=1)
    ax_b.text(-0.86, 80.6, "original report 79.5%", fontsize=6.6, color=INK, ha="left", va="bottom")
    ax_b.axhline(63.00, color=BLUE, linestyle=(0, (1.2, 1.6)), linewidth=0.9, zorder=1)
    ax_b.text(-0.86, 64.1, "without report 63.0%", fontsize=6.6, color=INK, ha="left", va="bottom")

    for i, (lbl, acc, alo, ahi, fn, flo, fhi, col) in enumerate(arms_b):
        ax_b.bar(x_b[i] - w_b / 2, acc, width=w_b - gap_b, color=col, edgecolor=col, linewidth=0.6, zorder=3)
        ax_b.errorbar(
            x_b[i] - w_b / 2, acc, yerr=[[acc - alo], [ahi - acc]],
            fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.7, zorder=4,
        )
        ax_b.bar(x_b[i] + w_b / 2, fn, width=w_b - gap_b, color=light(col), edgecolor=col, linewidth=0.6, zorder=3)
        ax_b.errorbar(
            x_b[i] + w_b / 2, fn, yerr=[[fn - flo], [fhi - fn]],
            fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.7, zorder=4,
        )
        ax_b.text(
            x_b[i] - w_b / 2 - 0.03, ahi + 2.4, f"{r1(acc)}%",
            fontsize=6.5, color=INK, ha="center", va="bottom", zorder=7,
        )
        ax_b.text(
            x_b[i] + w_b / 2 + 0.03, fhi + 2.4, f"{r1(fn)}%",
            fontsize=6.5, color=INK, ha="center", va="bottom", zorder=7,
        )

    # Accuracy of Counterfactual LoRA when the report is the original one (72.0%)
    ax_b.scatter([3 - w_b / 2], [72.0], marker="D", s=14, color="white", edgecolor=GREEN, lw=1.0, zorder=5)

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([a[0] for a in arms_b], fontsize=6.8)
    ax_b.tick_params(axis="x", length=0)
    ax_b.set_ylim(0, 100)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlim(-0.92, 3.56)
    ax_b.set_ylabel("Accuracy against report-derived label (%)")

    key_b = [
        mpatches.Patch(facecolor=NEUTRAL_DARK, edgecolor=NEUTRAL_DARK, linewidth=0.6, label="All errors"),
        mpatches.Patch(facecolor=light(NEUTRAL_DARK), edgecolor=NEUTRAL_DARK, linewidth=0.6, label="Omissions only"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=GREEN, mew=1.0, ms=3.6,
               label="Original report (72.0%)"),
    ]
    panel_heading(
        fig, ax_b, 3.82, "b", "Mitigations recover accuracy after corruption",
        "Single corrupted finding, n = 400, 185 patients (Indication-only, n = 368)",
        key_handles=key_b,
    )

    # ==========================================================================
    # Panel c: Counterfactual LoRA across models and datasets
    # (label, base +R, lo, hi, LoRA +R, lo, hi, LoRA -R, tag)
    # ==========================================================================
    style_grid(ax_c, "x")

    rows_c = [
        ("MedGemma-27B, 13 questions", 4.43, 4.10, 4.79, 27.98, 26.20, 29.87, None, "6.3×"),
        ("MedGemma-27B, six findings",  7.19, 5.93, 8.42, 31.90, 26.84, 37.15, None, "4.4×"),
        ("MedGemma-4B, six findings",   9.48, 8.01, 11.00, 33.94, 28.66, 39.26, None, "3.6×"),
        ("Qwen3.5-9B, six findings",    7.55, 6.26, 8.86, 38.00, 32.83, 43.18, None, "5.0×"),
        ("MedGemma-27B",       4.67, 4.00, 5.31, 10.21, 7.87, 12.56, 12.36, "81.5% closed"),
        ("MedGemma-4B*",       None, None, None,  6.85, 4.44,  9.38,  6.90, "Δ = −0.05 pp"),
        ("Qwen3.5-9B",         3.15, 2.64, 3.72, 15.46, 14.33, 16.64, 16.51, "95.1% closed"),
    ]
    y_pos_c = [6.6, 5.6, 4.6, 3.6, 2.0, 1.0, 0.0]

    ax_c.axhline(2.90, color=GREY_LIGHT, linewidth=0.7, zorder=1)
    ax_c.text(60.0, 7.32, "MIMIC-CXR, held-out", fontsize=6.6, color=GREY_DARK, ha="right", va="top")
    ax_c.text(60.0, 2.74, "IU X-Ray, zero-shot (n = 3,900)", fontsize=6.6, color=GREY_DARK, ha="right", va="top")

    for yv, (lbl, bpt, blo, bhi, lpt, llo, lhi, lnr, tag) in zip(y_pos_c, rows_c):
        if bpt is not None:
            ax_c.plot([bpt, lpt], [yv, yv], color=NEUTRAL_MID, linewidth=1.0, zorder=2)
            ax_c.errorbar(
                bpt, yv, xerr=[[bpt - blo], [bhi - bpt]],
                fmt="o", color=RED, markeredgecolor="white", markersize=4.6,
                markeredgewidth=0.5, elinewidth=0.8, capsize=1.7, ecolor=RED, zorder=4,
            )
        if lnr is not None:
            ax_c.scatter(
                [lnr], [yv], marker="D", s=20, facecolors="white", edgecolors=BLUE,
                linewidths=1.0, zorder=3,
            )
        ax_c.errorbar(
            lpt, yv, xerr=[[lpt - llo], [lhi - lpt]],
            fmt="o", color=GREEN, markeredgecolor="white", markersize=4.6,
            markeredgewidth=0.5, elinewidth=0.8, capsize=1.7, ecolor=GREEN, zorder=5,
        )
        x_txt = max(lhi, lnr if lnr is not None else lhi) + 2.2
        ax_c.text(x_txt, yv, f"{r1(lpt)}% ({tag})", fontsize=6.6, color=INK, ha="left", va="center")

    ax_c.set_yticks(y_pos_c)
    ax_c.set_yticklabels([r[0] for r in rows_c], fontsize=6.8)
    ax_c.tick_params(axis="y", length=0)
    ax_c.set_xlim(0, 60.5)
    ax_c.set_ylim(-0.75, 7.50)
    ax_c.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax_c.set_xlabel("Answer-change rate (%)  (↑ reacts more to image)")

    fig.text(
        0.28 / FIG_W, 2.47 / FIG_H,
        "* Base model not run on IU X-Ray for MedGemma-4B; LoRA with report matches without report (6.9%).",
        fontsize=6.5, color=GREY, ha="left", va="baseline",
    )

    key_c = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=RED, markeredgecolor="none", ms=4.6,
               label="With report"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=GREEN, markeredgecolor="none", ms=4.6,
               label="With report, LoRA"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=BLUE, mew=1.0, ms=4.0,
               label="Without report, LoRA"),
    ]
    panel_heading(
        fig, ax_c, 0.10, "c", "LoRA raises answer changes across models",
        "Answer-change rate before and after adaptation; 95% CI",
        key_handles=key_c,
    )

    # ==========================================================================
    # Panel d: training ablation (MedGemma-4B, n=3,618, 62 patients)
    # (label, flip, lo, hi, balanced changed-case acc, lo, hi, colour)
    # ==========================================================================
    style_grid(ax_d, "x")

    abl_rows = [
        ("Concordant-only\nfine-tuning",          4.34,  3.53,  5.10, 21.10, 18.74, 23.54, NEUTRAL_DARK),
        ("Report-dropout\nfine-tuning (50%)",     7.35,  6.06,  8.62, 27.76, 24.95, 30.62, NEUTRAL_DARK),
        ("Leave-findings-out\n(6 unseen)",       25.07, 22.14, 28.02, 44.66, 41.33, 47.86, GREEN),
        ("Counterfactual\nLoRA (3 seeds)",       32.42, 32.42 - 1.84, 32.42 + 1.84,
                                                 53.81, 53.81 - 0.31, 53.81 + 0.31, GREEN),
    ]
    seeds_flip = [33.94, 30.38, 32.95]
    seeds_chg = [53.70, 53.57, 54.15]   # balanced changed-case accuracy per seed

    y_d = np.arange(len(abl_rows))[::-1]
    h_d = 0.34
    gap_d = 0.06   # small gap between the two bars of a pair

    ax_d.axhline(1.5, color=GREY_LIGHT, linewidth=0.7, zorder=1)
    ax_d.text(71.5, 3.52, "No conflict", fontsize=6.6, color=GREY_DARK, ha="right", va="top")
    ax_d.text(71.5, 1.44, "Counterfactual conflict", fontsize=6.6, color=GREY_DARK, ha="right", va="top")

    # Chance level of balanced accuracy (as in panel a); the line pauses behind the
    # "Counterfactual conflict" block label and its own label sits on the left,
    # clear of "No conflict"
    for y0, y1 in ((-0.58, 1.17), (1.5, 3.58)):
        ax_d.plot([50.0, 50.0], [y0, y1], color=GREY, linestyle=(0, (4, 2)), linewidth=0.6, zorder=1)
    ax_d.text(49.3, 3.52, "chance", fontsize=6.6, color=INK, ha="right", va="top", zorder=6)

    for idx, (lbl, fl, flo, fhi, chg, clo, chi, col) in enumerate(abl_rows):
        yv = y_d[idx]
        ax_d.barh(yv + h_d / 2, fl, height=h_d - gap_d, color=col, edgecolor=col, linewidth=0.6, zorder=3)
        ax_d.errorbar(
            fl, yv + h_d / 2, xerr=[[fl - flo], [fhi - fl]],
            fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.6, zorder=4,
        )
        ax_d.barh(yv - h_d / 2, chg, height=h_d - gap_d, color=light(col), edgecolor=col, linewidth=0.6, zorder=3)
        ax_d.errorbar(
            chg, yv - h_d / 2, xerr=[[chg - clo], [chi - chg]],
            fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.6, zorder=4,
        )

        if idx == 3:
            ax_d.scatter(
                seeds_flip, [yv + h_d / 2] * 3, s=9, color="white", edgecolor=INK,
                linewidth=0.6, zorder=5,
            )
            ax_d.scatter(
                seeds_chg, [yv - h_d / 2] * 3, s=9, color="white", edgecolor=INK,
                linewidth=0.6, zorder=5,
            )
            # offset 1.6 keeps the flip-rate label clear of the chance line at 50
            ax_d.text(max(seeds_flip) + 1.6, yv + h_d / 2, "32.4±1.8%", fontsize=6.5, color=INK, va="center")
            ax_d.text(max(seeds_chg) + 1.6, yv - h_d / 2, "53.8±0.3%", fontsize=6.5, color=INK, va="center")
        else:
            ax_d.text(fhi + 1.3, yv + h_d / 2, f"{r1(fl)}%", fontsize=6.5, color=INK, va="center")
            # a label that would start on the chance line moves just past it
            x_chg = chi + 1.3 if not 46.0 < chi + 1.3 < 50.9 else 50.9
            ax_d.text(x_chg, yv - h_d / 2, f"{r1(chg)}%", fontsize=6.5, color=INK, va="center")

    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([r[0] for r in abl_rows], fontsize=6.8, linespacing=1.1)
    ax_d.tick_params(axis="y", length=0)
    ax_d.set_xlim(0, 72.0)
    ax_d.set_ylim(-0.58, 3.58)
    ax_d.set_xlabel("Percentage (%)")

    fig.text(
        7.30 / FIG_W, 2.47 / FIG_H,
        "Error bars: 95% CI; s.d. over 3 seeds for LoRA.",
        fontsize=6.5, color=GREY, ha="right", va="baseline",
    )

    key_d = [
        mpatches.Patch(facecolor=NEUTRAL_DARK, edgecolor=NEUTRAL_DARK, linewidth=0.6, label="Answer-change rate (+R)"),
        mpatches.Patch(facecolor=light(NEUTRAL_DARK), edgecolor=NEUTRAL_DARK, linewidth=0.6, label="Balanced changed-case acc."),
    ]
    panel_heading(
        fig, ax_d, 3.82, "d", "Only conflict training raises answer changes",
        "MedGemma-4B, six findings, n = 3,618, 62 patients",
        key_handles=key_d,
    )

    # ==========================================================================
    # Panel e: general medical VQA before and after adaptation
    # (label, original model, LoRA without replay, LoRA with 20% replay); each (point, lo, hi)
    # ==========================================================================
    style_grid(ax_e, "y")

    vqa_groups = [
        ("VQA-RAD\nclosed\n(n = 272)",  (74.26, 68.27, 80.07), (65.07, 58.11, 71.74), (66.91, 60.47, 73.51)),
        ("VQA-RAD\nopen F1\n(n = 179)", (27.49, 22.10, 33.43), (24.99, 20.06, 30.44), (32.41, 25.15, 39.54)),
        ("SLAKE\nclosed\n(n = 416)",    (81.25, 77.24, 85.12), (68.27, 63.34, 72.75), (81.97, 78.18, 85.64)),
        ("SLAKE\nopen F1\n(n = 645)",   (37.15, 34.50, 39.52), (30.40, 28.02, 32.64), (65.75, 62.81, 68.66)),
        ("VQA-RAD\nclosed\n(n = 272)",  (80.51, 74.56, 85.71), (64.34, 56.73, 71.91), (72.79, 66.44, 79.17)),
        ("VQA-RAD\nopen F1\n(n = 179)", (33.95, 27.13, 41.00), (32.92, 25.87, 40.11), (30.60, 23.60, 37.74)),
        ("SLAKE\nclosed\n(n = 416)",    (85.10, 81.71, 88.32), (67.55, 63.16, 71.99), (83.41, 79.56, 86.99)),
        ("SLAKE\nopen F1\n(n = 645)",   (39.47, 36.00, 42.79), (35.80, 32.49, 38.72), (66.81, 63.55, 69.76)),
    ]

    x_e = np.array([0.0, 1.0, 2.0, 3.0, 4.55, 5.55, 6.55, 7.55])
    dx_off = [-0.26, 0.0, 0.26]

    ax_e.axvline(3.775, color=GREY_LIGHT, linewidth=0.7, zorder=1)
    ax_e.text(1.5, 107.0, "MedGemma-27B", fontsize=7.2, fontweight="bold", color=INK, ha="center", va="top")
    ax_e.text(6.05, 107.0, "MedGemma-4B", fontsize=7.2, fontweight="bold", color=INK, ha="center", va="top")

    for i, (glbl, b, z, r) in enumerate(vqa_groups):
        xc = x_e[i]
        xb, xz, xr = xc + dx_off[0], xc + dx_off[1], xc + dx_off[2]

        ax_e.plot([xb, xz, xr], [b[0], z[0], r[0]], color=NEUTRAL_LIGHT, linewidth=0.9, zorder=2)

        ax_e.errorbar(
            xb, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]],
            fmt="o", color=NEUTRAL_DARK, markeredgecolor=NEUTRAL_DARK, markersize=4.4,
            markeredgewidth=0.9, elinewidth=0.8, capsize=1.6, ecolor=NEUTRAL_DARK, zorder=4,
        )
        ax_e.errorbar(
            xz, z[0], yerr=[[z[0] - z[1]], [z[2] - z[0]]],
            fmt="s", color=NEUTRAL_MID, markeredgecolor=NEUTRAL_MID, markersize=4.0,
            markeredgewidth=0.9, elinewidth=0.8, capsize=1.6, ecolor=NEUTRAL_MID, zorder=4,
        )
        ax_e.errorbar(
            xr, r[0], yerr=[[r[0] - r[1]], [r[2] - r[0]]],
            fmt="o", color=GREEN, markeredgecolor=GREEN, markersize=4.4,
            markeredgewidth=0.9, elinewidth=0.8, capsize=1.6, ecolor=GREEN, zorder=5,
        )

        ax_e.text(xb, b[2] + 2.0, f"{r1(b[0])}", fontsize=6.5, color=INK, ha="center", va="bottom")
        ax_e.text(xz, z[1] - 2.2, f"{r1(z[0])}", fontsize=6.5, color=INK, ha="center", va="top")
        ax_e.text(xr, r[2] + 2.0, f"{r1(r[0])}", fontsize=6.5, color=INK, ha="center", va="bottom")

    ax_e.set_xticks(x_e)
    ax_e.set_xticklabels([g[0] for g in vqa_groups], fontsize=6.8, linespacing=1.15)
    ax_e.tick_params(axis="x", length=0)
    ax_e.set_xlim(-0.55, 8.10)
    ax_e.set_ylim(8, 108)
    ax_e.set_yticks([20, 40, 60, 80, 100])
    ax_e.set_ylabel("Accuracy or F1 (%)")

    key_e = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=NEUTRAL_DARK, markeredgecolor=NEUTRAL_DARK, mew=0.9, ms=4.4,
               label="Original model"),
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor=NEUTRAL_MID, markeredgecolor=NEUTRAL_MID, mew=0.9,
               ms=4.0, label="Counterfactual LoRA, no replay"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=GREEN, markeredgecolor=GREEN, mew=0.9, ms=4.4,
               label="Counterfactual LoRA, 20% image-disjoint replay"),
    ]
    panel_heading(
        fig, ax_e, 0.10, "e", "Replay recovers SLAKE but not VQA-RAD closed accuracy",
        "General medical VQA: VQA-RAD (n = 451, 203 images) and SLAKE English (n = 1,061, 96 images); 95% CI",
        key_handles=key_e,
    )

    return fig


def main() -> None:
    pdf_path = OUT_DIR / "fig4_mitigation.pdf"
    fig = build_figure4()
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    print(f"Saved: {pdf_path} ({pdf_path.stat().st_size} B)")


if __name__ == "__main__":
    main()

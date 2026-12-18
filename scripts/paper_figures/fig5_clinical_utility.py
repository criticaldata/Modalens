#!/usr/bin/env python3
"""Figure 5: hybrid visual-margin gating and decision utility.

Five-panel vector figure (7.4 x 7.55 in). Colours shared with Figures 1 to 4:
blue = without report, orange = with report, green = mitigation.

Self-contained: writes fig5_clinical_utility.pdf next to this script.

Every quantity below comes from the decision-curve summary recomputed on the asked finding's own label
of the swapped study (asked-label pack, utility record 20261209T123223Z, key fig5_script_data_block_new;
2,000-draw patient-clustered bootstrap, 293 patients / 62 in the six-finding held-out subset):
  * DATA['arms6q'][*]: per-arm concordant sensitivity / specificity and label-changed neg->pos / pos->neg
    sensitivity, with the stratum sizes (n_pos_conc, n_neg_conc, n_neg_to_pos, n_pos_to_neg, n_changed).
  * Vickers-Elkin NB = TP_mix - FP_mix * p_t / (1 - p_t) on the prevalence-weighted mixture
    TP_mix = (1 - p) * TP_conc + p * TP_chg, FP_mix likewise.
    verify_against_committed_json() asserts that this reproduces every committed NB value (all arms, all nine
    p_t) at p_change = 0.20 to < 2e-6 before anything is drawn, so panels b and e are exact, not interpolated.
  * Panel c: committed tau sweeps (conc_bal_acc, chg_disc_acc, pareto_optimal flag).
  * Panel d: committed break_even_prevalence_vs_full (point estimates; the summary stores no CI for p*).
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

# ==============================================================================
# Committed data on the asked-finding label (embedded verbatim from the asked-label pack).
# Label-changed trials: 1,278 of 3,618 (675 newly positive, 603 resolved).
# The hybrid gate uses tau = 6.0, the threshold with the largest net benefit under this label.
# 'mit6_4b' p_star = 0.0: at least as accurate as with report at every prevalence (no crossing).
# ==============================================================================
DATA = {'n_trials': 3618,
 'n_patients': 62,
 'n_changed': 1278,
 'n_neg_to_pos': 675,
 'n_pos_to_neg': 603,
 'n_pos_conc': 1026,
 'n_neg_conc': 2592,
 'arms6q': {'full': {'conc_sens': 0.962963,
                     'conc_spec': 0.559799,
                     'neg_to_pos_sens': 0.637037,
                     'pos_to_neg_sens': 0.05141,
                     'conc_bal': 0.761381,
                     'chg_disc': 0.36072,
                     'p_star': 0.0},
            'no_report': {'conc_sens': 0.877193,
                          'conc_spec': 0.367284,
                          'neg_to_pos_sens': 0.828148,
                          'pos_to_neg_sens': 0.242123,
                          'conc_bal': 0.622238,
                          'chg_disc': 0.551643,
                          'p_star': 0.459397},
            'mit2_fallback': {'conc_sens': 0.874269,
                              'conc_spec': 0.396219,
                              'neg_to_pos_sens': 0.813333,
                              'pos_to_neg_sens': 0.230514,
                              'conc_bal': 0.635244,
                              'chg_disc': 0.538341,
                              'p_star': 0.444873},
            'mit3b': {'conc_sens': 0.889864,
                      'conc_spec': 0.424769,
                      'neg_to_pos_sens': 0.765926,
                      'pos_to_neg_sens': 0.200663,
                      'conc_bal': 0.657316,
                      'chg_disc': 0.499218,
                      'p_star': 0.458921},
            'mit6_27b': {'conc_sens': 0.904483,
                         'conc_spec': 0.549769,
                         'neg_to_pos_sens': 0.765926,
                         'pos_to_neg_sens': 0.320066,
                         'conc_bal': 0.727126,
                         'chg_disc': 0.555556,
                         'p_star': 0.108735},
            'hybrid_full_to_mit6_27b_tau6.0': {'conc_sens': 0.968811,
                                               'conc_spec': 0.507716,
                                               'neg_to_pos_sens': 0.773333,
                                               'pos_to_neg_sens': 0.067993,
                                               'conc_bal': 0.738263,
                                               'chg_disc': 0.440532,
                                               'p_star': 0.308789},
            'mit6_4b': {'p_star': 0.0}},
 'treat_all_check': {'0.20': {'0.05': 0.297368,
                              '0.0909 (10:1)': 0.265749,
                              '0.10': 0.258333,
                              '0.15': 0.214705,
                              '0.1667 (5:1)': 0.198999,
                              '0.20': 0.165624,
                              '0.25 (3:1)': 0.109999,
                              '0.3333 (2:1)': -0.001251,
                              '0.50 (1:1)': -0.335001}},
 'nb_check_p20': {'0.05': {'full': 0.267766,
                           'mit2_fallback': 0.262222,
                           'mit3b': 0.261465,
                           'mit6_27b': 0.269146,
                           'hybrid_full_to_mit6_27b_tau6.0': 0.282001},
                  '0.0909 (10:1)': {'full': 0.251575,
                                    'mit2_fallback': 0.242391,
                                    'mit3b': 0.242276,
                                    'mit6_27b': 0.253883,
                                    'hybrid_full_to_mit6_27b_tau6.0': 0.264471},
                  '0.10': {'full': 0.247777,
                           'mit2_fallback': 0.237739,
                           'mit3b': 0.237774,
                           'mit6_27b': 0.250303,
                           'hybrid_full_to_mit6_27b_tau6.0': 0.260358},
                  '0.15': {'full': 0.225437,
                           'mit2_fallback': 0.210376,
                           'mit3b': 0.211296,
                           'mit6_27b': 0.229244,
                           'hybrid_full_to_mit6_27b_tau6.0': 0.236169},
                  '0.1667 (5:1)': {'full': 0.217394,
                                   'mit2_fallback': 0.200525,
                                   'mit3b': 0.201764,
                                   'mit6_27b': 0.221663,
                                   'hybrid_full_to_mit6_27b_tau6.0': 0.227461},
                  '0.20': {'full': 0.200304,
                           'mit2_fallback': 0.179592,
                           'mit3b': 0.181508,
                           'mit6_27b': 0.205552,
                           'hybrid_full_to_mit6_27b_tau6.0': 0.208956},
                  '0.25 (3:1)': {'full': 0.17182,
                                 'mit2_fallback': 0.144703,
                                 'mit3b': 0.147749,
                                 'mit6_27b': 0.178702,
                                 'hybrid_full_to_mit6_27b_tau6.0': 0.178115},
                  '0.3333 (2:1)': {'full': 0.114851,
                                   'mit2_fallback': 0.074927,
                                   'mit3b': 0.08023,
                                   'mit6_27b': 0.125001,
                                   'hybrid_full_to_mit6_27b_tau6.0': 0.116433},
                  '0.50 (1:1)': {'full': -0.056053,
                                 'mit2_fallback': -0.134404,
                                 'mit3b': -0.122328,
                                 'mit6_27b': -0.036102,
                                 'hybrid_full_to_mit6_27b_tau6.0': -0.068615}},
 'pt_labels': {'0.05': 0.05,
               '0.0909 (10:1)': 0.090909,
               '0.10': 0.1,
               '0.15': 0.15,
               '0.1667 (5:1)': 0.166667,
               '0.20': 0.2,
               '0.25 (3:1)': 0.25,
               '0.3333 (2:1)': 0.333333,
               '0.50 (1:1)': 0.5},
 'sweep6q_mit6': [('always_fallback', 0.727126, 0.555556, True, 0.214243),
                  ('-2.0', 0.710222, 0.507042, False, 0.21894),
                  ('-1.0', 0.713988, 0.500782, False, 0.219222),
                  ('0.0', 0.716983, 0.492958, False, 0.219458),
                  ('0.5', 0.718049, 0.491393, False, 0.21988),
                  ('1.0', 0.719989, 0.485915, False, 0.220045),
                  ('1.5', 0.719796, 0.482003, False, 0.219599),
                  ('2.0', 0.721248, 0.476526, False, 0.219341),
                  ('2.5', 0.722324, 0.473396, False, 0.219671),
                  ('3.0', 0.724649, 0.474178, False, 0.220587),
                  ('4.0', 0.727156, 0.464006, True, 0.220423),
                  ('5.0', 0.731309, 0.454617, True, 0.220987),
                  ('6.0', 0.738263, 0.440532, True, 0.221646),
                  ('8.0', 0.756183, 0.386541, True, 0.21848),
                  ('always_full', 0.761381, 0.36072, True, 0.215547)],
 'sweep13q_mit3b': [('always_fallback', 0.722299, 0.482058, True, 0.09427),
                    ('-2.0', 0.741864, 0.468988, True, 0.100527),
                    ('-1.0', 0.747339, 0.465185, True, 0.101722),
                    ('0.0', 0.751744, 0.46067, True, 0.102609),
                    ('0.5', 0.753745, 0.458531, True, 0.103022),
                    ('1.0', 0.755986, 0.455798, True, 0.103536),
                    ('1.5', 0.757822, 0.454254, True, 0.103938),
                    ('2.0', 0.759411, 0.448788, True, 0.104056),
                    ('2.5', 0.761588, 0.445105, True, 0.104563),
                    ('3.0', 0.764348, 0.442372, True, 0.105215),
                    ('4.0', 0.769435, 0.433935, True, 0.106144),
                    ('5.0', 0.775355, 0.423004, True, 0.106995),
                    ('6.0', 0.781479, 0.408389, True, 0.107528),
                    ('8.0', 0.794346, 0.370128, True, 0.106456),
                    ('always_full', 0.79649, 0.347552, True, 0.103581)],
 'sweep13q_noreport': [('always_fallback', 0.698046, 0.54741, True, 0.094095),
                       ('-2.0', 0.69831, 0.544439, True, 0.094354),
                       ('-1.0', 0.700898, 0.539805, True, 0.09525),
                       ('0.0', 0.703167, 0.534458, True, 0.095999),
                       ('0.5', 0.704916, 0.530181, True, 0.096473),
                       ('1.0', 0.707205, 0.526022, True, 0.097198),
                       ('1.5', 0.708982, 0.522576, True, 0.097672),
                       ('2.0', 0.71064, 0.514853, True, 0.097969),
                       ('2.5', 0.713024, 0.508317, True, 0.098509),
                       ('3.0', 0.71919, 0.500119, True, 0.099814),
                       ('4.0', 0.732248, 0.482414, True, 0.102227),
                       ('5.0', 0.748139, 0.462452, True, 0.105019),
                       ('6.0', 0.766781, 0.436431, True, 0.107532),
                       ('8.0', 0.793704, 0.374762, True, 0.107022),
                       ('always_full', 0.79649, 0.347552, True, 0.103581)],
 'ref13q': {'full': (0.79649, 0.347552, 0.0),
            'no_report': (0.698046, 0.54741, 0.335161),
            'mit2_fallback': (0.716018, 0.515684, 0.299746),
            'mit3b': (0.722299, 0.482058, 0.359747)},
 'n13': (41587, 293)}


# ==============================================================================
# Derived exact quantities (all from the committed G4 summary JSON above)
# ==============================================================================
def mixes(arm: dict) -> tuple[float, float, float, float]:
    """Exact (tp_c, fp_c, tp_chg, fp_chg) per-trial fractions of the 6q cohort.

    Concordant stratum (all n trials): TP = sens * n_pos / n, FP = (1 - spec) * n_neg / n.
    Label-changed stratum (n_changed trials): yd == 1 iff neg->pos, so
    TP = neg_to_pos_sens * n_neg_to_pos / n_changed, FP = (1 - pos_to_neg_sens) * n_pos_to_neg / n_changed.
    """
    n, nc = DATA["n_trials"], DATA["n_changed"]
    tp_c = arm["conc_sens"] * DATA["n_pos_conc"] / n
    fp_c = (1.0 - arm["conc_spec"]) * DATA["n_neg_conc"] / n
    tp_g = arm["neg_to_pos_sens"] * DATA["n_neg_to_pos"] / nc
    fp_g = (1.0 - arm["pos_to_neg_sens"]) * DATA["n_pos_to_neg"] / nc
    return tp_c, fp_c, tp_g, fp_g


def net_benefit(arm: dict, p_change: float, p_t: float) -> float:
    """Vickers-Elkin NB = TP_mix - FP_mix * p_t / (1 - p_t) on the prevalence-weighted mixture."""
    tp_c, fp_c, tp_g, fp_g = mixes(arm)
    tp = (1.0 - p_change) * tp_c + p_change * tp_g
    fp = (1.0 - p_change) * fp_c + p_change * fp_g
    return tp - fp * p_t / (1.0 - p_t)


def treat_all(p_change: float, p_t: float) -> float:
    pi_c = DATA["n_pos_conc"] / DATA["n_trials"]
    pi_g = DATA["n_neg_to_pos"] / DATA["n_changed"]
    prev = (1.0 - p_change) * pi_c + p_change * pi_g
    return prev - (1.0 - prev) * p_t / (1.0 - p_t)


ARM = DATA["arms6q"]
HYB = ARM["hybrid_full_to_mit6_27b_tau6.0"]


def verify_against_committed_json() -> float:
    """Max |recomputed NB - committed G4 NB| over every (arm, p_t) at p_change = 0.20."""
    worst = 0.0
    for lab, row in DATA["nb_check_p20"].items():
        p_t = DATA["pt_labels"][lab]
        for key, nb_json in row.items():
            worst = max(worst, abs(net_benefit(ARM[key], 0.20, p_t) - nb_json))
        worst = max(worst, abs(treat_all(0.20, p_t) - DATA["treat_all_check"]["0.20"][lab]))
    return worst


def delta_nb_grid(p_changes: np.ndarray, ratios: np.ndarray) -> np.ndarray:
    """Delta NB (Hybrid +R->LoRA 27B tau=6.0 minus +R); rows = cost ratio R, cols = p_change; p_t = 1/(1+R)."""
    z = np.zeros((len(ratios), len(p_changes)))
    for i, r in enumerate(ratios):
        p_t = 1.0 / (1.0 + r)
        for j, p in enumerate(p_changes):
            z[i, j] = net_benefit(HYB, p, p_t) - net_benefit(ARM["full"], p, p_t)
    return z


def zero_crossing_p(ratio: float) -> float:
    """Exact p_change where Delta NB = 0 at a given cost ratio (linear in p_change)."""
    p_t = 1.0 / (1.0 + ratio)
    a = net_benefit(HYB, 0.0, p_t) - net_benefit(ARM["full"], 0.0, p_t)
    b = net_benefit(HYB, 1.0, p_t) - net_benefit(ARM["full"], 1.0, p_t)
    return -a / (b - a)


# ==============================================================================
# Style
# ==============================================================================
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
    "legend.fontsize": 6.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#666666",
    "axes.labelcolor": "#191919",
    "text.color": "#191919",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "xtick.labelcolor": "#191919",
    "ytick.labelcolor": "#191919",
})

# Colours shared across Figures 1 to 5: one colour per condition
# (constant names are historical; the hex values are the shared palette)
BLUE = "#1D5FB8"         # without report (image only)
RED = "#D9532F"          # with report
GREEN = "#0D9488"        # mitigation
GREEN_LIGHT = "#0D9488"  # other mitigations (distinguished by line style)
GREEN_DARK = "#0F766E"   # hybrid gate
ZERO = "#F3F4F6"         # neutral midpoint of the diverging map in Supplementary Fig.

INK = "#111827"          # all primary text
DARK = "#4B5563"         # secondary text, axes, reference lines
GREY = "#4B5563"         # secondary text and schematic connectors
NEUTRAL_DARK = "#475569" # dark slate: reference strategies (treat all, treat none)
OUTLINE = "#94A3B8"      # secondary neutral (box outlines)
GRID = "#E5E7EB"
TINT_BG = "#F8FAFC"

OUT_DIR = Path(__file__).resolve().parent


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def add_panel_header(fig, letter, x_let, x_tit, y, title, subtitle=None):
    fig.text(x_let, y, letter, fontsize=10.5, fontweight="bold", color=INK, va="baseline", ha="left")
    fig.text(x_tit, y, title, fontsize=8.6, fontweight="bold", color=INK, va="baseline", ha="left")
    if subtitle:
        fig.text(x_tit, y - 0.019, subtitle, fontsize=7.0, color=GREY, va="baseline", ha="left")


def r1(v: float) -> str:
    return str(Decimal(f"{v:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def plain_box(ax, x, y, w, h, dashed=False):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=OUTLINE, linewidth=0.8,
                           linestyle=(0, (4, 3)) if dashed else "-", zorder=2))


def swatch(ax, x, y, colour, w=1.05, h=1.92):
    """Small square colour key (about 0.075 in) centred vertically on y, left edge at x."""
    ax.add_patch(Rectangle((x, y - h / 2), w, h, facecolor=colour, edgecolor="none", zorder=3))


def flow_arrow(ax, x0, y0, x1, y1, dashed=False):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 color=GREY, lw=0.8, linestyle=(0, (4, 3)) if dashed else "-",
                                 shrinkA=0, shrinkB=0, zorder=3))


def build_figure5() -> None:
    """Main Figure 5: spacious 4-panel layout (a: tested gate workflow, b: DCA,
    c: threshold frontier, d: break-even prevalence). Former panel e (heatmap)
    is saved to figS_dca_heatmap.pdf per HW59."""
    worst = verify_against_committed_json()
    assert worst < 2e-6, f"NB recomputation deviates from the committed summary by {worst:.2e}"

    fig = plt.figure(figsize=(7.4, 5.15))

    ax_a = fig.add_axes([0.020, 0.720, 0.960, 0.195])
    ax_b = fig.add_axes([0.072, 0.118, 0.270, 0.455])
    ax_c = fig.add_axes([0.415, 0.118, 0.268, 0.455])
    ax_d = fig.add_axes([0.812, 0.118, 0.168, 0.455])

    add_panel_header(fig, "a", 0.012, 0.036, 0.955,
                     "How the hybrid gate decides when to override the report (tested logic only)",
                     "Run two passes; override the report only when the image-only pass strongly disagrees")
    add_panel_header(fig, "b", 0.012, 0.036, 0.635,
                     "Hybrid gate edges above baseline",
                     "Decision curves, 6 findings (p = 0.20)")
    add_panel_header(fig, "c", 0.355, 0.379, 0.635,
                     r"Threshold $\tau$ trades two accuracies",
                     "Frontier of deferral thresholds")
    add_panel_header(fig, "d", 0.708, 0.732, 0.635,
                     "Break-even change rate",
                     "Net accuracy; lower is better")

    # ==========================================================================
    # PANEL A: clean 4-step tested workflow (unevaluated escalation removed, HW57)
    # ==========================================================================
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 32)
    ax_a.axis("off")

    plain_box(ax_a, 0.8, 9.0, 14.0, 14.0)
    ax_a.text(7.8, 19.2, "Input", fontsize=6.4, fontweight="bold", color=GREY, ha="center", va="center")
    ax_a.text(7.8, 13.8, "Current radiograph\n+ prior report", fontsize=6.9, color=INK, ha="center", va="center", linespacing=1.25)

    ax_a.plot([14.8, 17.6, 17.6], [16.0, 16.0, 22.8], color=GREY, lw=0.85, zorder=2)
    ax_a.plot([17.6, 17.6], [16.0, 9.2], color=GREY, lw=0.85, zorder=2)
    flow_arrow(ax_a, 17.6, 22.8, 20.4, 22.8)
    flow_arrow(ax_a, 17.6, 9.2, 20.4, 9.2)

    plain_box(ax_a, 20.4, 17.5, 22.6, 10.6)
    swatch(ax_a, 22.0, 24.8, RED)
    ax_a.text(23.8, 24.7, "Step 1: With report", fontsize=7.0, fontweight="bold", color=INK, ha="left", va="center")
    ax_a.text(22.0, 20.4, "Draft answer $\\hat{y}_{+R}$", fontsize=6.6, color=DARK, ha="left", va="center")

    plain_box(ax_a, 20.4, 3.9, 22.6, 10.6)
    swatch(ax_a, 22.0, 11.2, BLUE)
    ax_a.text(23.8, 11.1, "Step 2: Image alone", fontsize=7.0, fontweight="bold", color=INK, ha="left", va="center")
    ax_a.text(22.0, 6.8, "Visual margin $m_{-R}$ (logits)", fontsize=6.6, color=DARK, ha="left", va="center")

    flow_arrow(ax_a, 43.0, 22.8, 47.4, 22.8)
    flow_arrow(ax_a, 43.0, 9.2, 47.4, 9.2)

    ax_a.add_patch(Rectangle((47.4, 3.9), 26.8, 24.2, facecolor=TINT_BG, edgecolor=GREEN_DARK, linewidth=0.95, zorder=2))
    ax_a.text(49.2, 24.8, "Step 3: Conflict check (tested)", fontsize=7.0, fontweight="bold", color=GREEN_DARK, ha="left", va="center")
    ax_a.text(49.2, 18.8, "Does $m_{-R}$ contradict $\\hat{y}_{+R}$\nby more than threshold $\\tau$?", fontsize=6.7,
              color=INK, ha="left", va="center", linespacing=1.28)
    swatch(ax_a, 49.2, 11.6, RED)
    ax_a.text(51.0, 11.5, "No: keep report answer $\\hat{y}_{+R}$", fontsize=6.5, color=DARK, ha="left", va="center")
    swatch(ax_a, 49.2, 7.0, GREEN)
    ax_a.text(51.0, 6.9, "Yes: switch to fallback arm", fontsize=6.5, color=DARK, ha="left", va="center")

    flow_arrow(ax_a, 74.2, 16.0, 78.8, 16.0)
    plain_box(ax_a, 78.8, 8.2, 20.4, 15.6)
    ax_a.text(89.0, 20.2, "Step 4: Final answer", fontsize=7.0, fontweight="bold", color=INK, ha="center", va="center")
    ax_a.text(89.0, 14.0, "Fallback = counterfactual\nLoRA (6 findings) or\ndescribe-first (13 questions)", fontsize=6.2,
              color=DARK, ha="center", va="center", linespacing=1.22)

    # ==========================================================================
    # PANEL B: decision curve analysis (NO inline text box, HW58)
    # ==========================================================================
    clean_ax(ax_b, grid_axis="y")
    pt = np.linspace(0.05, 0.40, 200)
    curves = [
        ("Treat all", lambda p: treat_all(0.20, p), NEUTRAL_DARK, (0, (4, 2)), 0.9, 2),
        ("With report", lambda p: net_benefit(ARM["full"], 0.20, p), RED, "-", 1.35, 4),
        ("Indication-only", lambda p: net_benefit(ARM["mit2_fallback"], 0.20, p), GREEN_LIGHT, (0, (4, 1.5)), 1.0, 3),
        ("Describe-first", lambda p: net_benefit(ARM["mit3b"], 0.20, p), GREEN_LIGHT, (0, (1, 1.3)), 1.2, 3),
        ("LoRA (27B)", lambda p: net_benefit(ARM["mit6_27b"], 0.20, p), GREEN_LIGHT, "-", 1.15, 5),
        (r"Hybrid gate ($\tau$ = 6.0)", lambda p: net_benefit(HYB, 0.20, p), GREEN_DARK, "-", 1.85, 6),
    ]
    ax_b.axhline(0.0, color=NEUTRAL_DARK, linewidth=0.7, zorder=2, label="Treat none")
    for name, fn, col, ls, lw, z in curves:
        ax_b.plot(pt, [fn(p) for p in pt], color=col, linestyle=ls, linewidth=lw, zorder=z, label=name)
    ax_b.plot([1 / 6, 1 / 6], [0.0, 0.40], color=OUTLINE, linestyle=(0, (1.5, 2)), linewidth=0.8, zorder=1)
    ax_b.text(1 / 6 + 0.005, 0.392, "5:1\ncost", fontsize=5.8, color=GREY, ha="left", va="top", linespacing=1.1)
    ax_b.set_xlim(0.05, 0.40)
    ax_b.set_ylim(-0.005, 0.40)
    ax_b.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_b.set_xlabel(r"Threshold probability $p_t$", fontsize=7.0)
    ax_b.set_ylabel("Net benefit", fontsize=7.0)
    handles, labels = ax_b.get_legend_handles_labels()
    order = [1, 0, 2, 3, 4, 5, 6]
    ax_b.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper right", frameon=False,
                handlelength=1.7, labelspacing=0.22, borderaxespad=0.1, fontsize=5.7)

    # ==========================================================================
    # PANEL C: frontier across tau
    # ==========================================================================
    clean_ax(ax_c, grid_axis="both")

    def arr(sweep):
        return (np.array([100 * r[1] for r in sweep]), np.array([100 * r[2] for r in sweep]),
                [r[0] for r in sweep], [r[3] for r in sweep])

    x6, y6, lab6, par6 = arr(DATA["sweep6q_mit6"])
    x13, y13, lab13, par13 = arr(DATA["sweep13q_mit3b"])
    ax_c.plot(x13, y13, color=GREEN_DARK, linewidth=1.0, linestyle=(0, (3, 1.5)), zorder=3)
    ax_c.scatter(x13, y13, s=11, facecolor="white", edgecolor=GREEN_DARK, linewidth=0.8, zorder=4)
    ax_c.plot(x6, y6, color=GREEN_DARK, linewidth=1.05, zorder=3)
    ax_c.scatter(x6, y6, s=11, facecolor=GREEN_DARK, edgecolor=GREEN_DARK, linewidth=0.8, zorder=4)

    i6 = lab6.index("6.0")
    i13 = lab13.index("6.0")
    ax_c.scatter([x6[i6]], [y6[i6]], s=46, marker="o", facecolor=GREEN_DARK, edgecolor=INK, linewidth=0.95, zorder=6)
    ax_c.scatter([x13[i13]], [y13[i13]], s=46, marker="o", facecolor="white", edgecolor=INK, linewidth=0.95, zorder=6)
    ax_c.text(x6[i6] - 0.5, y6[i6] - 0.9, r"$\tau=6.0$", fontsize=6.1, fontweight="bold", color=INK, ha="right", va="top")
    ax_c.text(x13[i13] + 0.5, y13[i13] + 0.8, r"$\tau=6.0$", fontsize=6.1, fontweight="bold", color=INK, ha="left", va="bottom")

    ax_c.scatter([x6[-1]], [y6[-1]], s=28, marker="s", facecolor=RED, edgecolor=RED, linewidth=0.9, zorder=6)
    ax_c.scatter([x13[-1]], [y13[-1]], s=28, marker="s", facecolor="white", edgecolor=RED, linewidth=0.9, zorder=6)
    ax_c.scatter([x6[0]], [y6[0]], s=30, marker="D", facecolor=GREEN, edgecolor=GREEN, linewidth=0.9, zorder=6)
    ax_c.scatter([x13[0]], [y13[0]], s=30, marker="D", facecolor="white", edgecolor=GREEN, linewidth=0.9, zorder=6)

    legend_handles = [
        Line2D([0], [0], color=GREEN_DARK, lw=1.0, marker="o", markersize=3.4, markerfacecolor=GREEN_DARK,
               markeredgecolor=GREEN_DARK, label="6 findings (LoRA)"),
        Line2D([0], [0], color=GREEN_DARK, lw=1.0, linestyle=(0, (3, 1.5)), marker="o", markersize=3.4,
               markerfacecolor="white", markeredgecolor=GREEN_DARK, label="13q (describe-first)"),
        Line2D([0], [0], color="none", marker="s", markersize=4.5, markerfacecolor=RED, markeredgecolor=RED,
               label="Always keep report"),
        Line2D([0], [0], color="none", marker="D", markersize=4.5, markerfacecolor=GREEN, markeredgecolor=GREEN,
               label="Always use fallback"),
    ]
    ax_c.legend(handles=legend_handles, loc="upper right", frameon=False, handlelength=1.6,
                labelspacing=0.22, borderaxespad=0.2, fontsize=5.7)
    ax_c.set_xlim(67.5, 84.5)
    ax_c.set_ylim(30, 70)
    ax_c.set_xticks([70, 75, 80])
    ax_c.set_yticks([30, 40, 50, 60, 70])
    ax_c.set_xlabel("Unchanged balanced acc. (%)", fontsize=7.0)
    ax_c.set_ylabel("Changed-case accuracy (%)", fontsize=7.0)

    # ==========================================================================
    # PANEL D: break-even prevalence p*
    # ==========================================================================
    clean_ax(ax_d, grid_axis="x")
    p_rows = [
        ("Without report", ARM["no_report"]["p_star"], BLUE),
        ("Indication-only", ARM["mit2_fallback"]["p_star"], GREEN),
        ("Describe-first", ARM["mit3b"]["p_star"], GREEN),
        (r"Hybrid ($\tau=6.0$)", ARM["hybrid_full_to_mit6_27b_tau6.0"]["p_star"], GREEN_DARK),
        ("LoRA (27B)", ARM["mit6_27b"]["p_star"], GREEN),
        ("LoRA (4B)", ARM["mit6_4b"]["p_star"], GREEN),
    ]
    yd = np.arange(len(p_rows))[::-1]
    ax_d.axvspan(10, 20, color="#F1F5F9", zorder=0)
    for xv in (10, 20):
        ax_d.plot([xv, xv], [-0.6, 5.5], color=OUTLINE, linestyle=(0, (1.5, 2)), linewidth=0.7, zorder=1)
    for y, (lbl, v, col) in zip(yd, p_rows):
        ax_d.barh(y, 100 * v, height=0.58, color=col, linewidth=0, zorder=3)
        ax_d.text(100 * v + 1.2, y, f"{r1(100 * v)}%", fontsize=6.2, color=INK, va="center", ha="left", zorder=4)
    ax_d.text(15.0, 5.6, "10–20%", fontsize=5.8, color=GREY, ha="center", va="bottom")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([r[0] for r in p_rows], fontsize=6.3)
    ax_d.tick_params(axis="y", length=0)
    ax_d.set_xlim(0, 62)
    ax_d.set_ylim(-0.6, 6.4)
    ax_d.set_xticks([0, 20, 40, 60])
    ax_d.set_xlabel("Break-even prev. (%)", fontsize=7.0)

    pdf_path = OUT_DIR / "fig5_clinical_utility.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {pdf_path}")

    # ==========================================================================
    # Standalone Supplementary Figure: sensitivity heatmap (HW59)
    # ==========================================================================
    sfig = plt.figure(figsize=(5.4, 3.85))
    ax_e = sfig.add_axes([0.14, 0.14, 0.68, 0.70])
    sfig.text(0.03, 0.92, "Hybrid gate minus report-present baseline across assumptions",
              fontsize=9.2, fontweight="bold", color=INK)
    sfig.text(0.03, 0.875, r"Six findings, n = 3,618; $\tau = 6.0$; teal = gate wins, orange = report baseline wins",
              fontsize=7.2, color=GREY)
    pcs = np.linspace(0.05, 0.35, 121)
    rats = np.linspace(2.0, 10.0, 121)
    Z = delta_nb_grid(pcs, rats) * 1000.0
    vmax = float(np.max(np.abs(Z)))
    cmap = LinearSegmentedColormap.from_list("orange_grey_green", [RED, ZERO, GREEN])
    im = ax_e.pcolormesh(100 * pcs, rats, Z, cmap=cmap, vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
    ax_e.contour(100 * pcs, rats, Z, levels=[0.0], colors=[INK], linewidths=1.0)
    for xv in (10, 20):
        ax_e.axvline(xv, color=DARK, linestyle=(0, (1.5, 2)), linewidth=0.75)
    for r in (3, 5, 8):
        for p in (0.075, 0.15, 0.225, 0.30):
            v = float(delta_nb_grid(np.array([p]), np.array([float(r)]))[0, 0]) * 1000.0
            if abs(v) < 0.5:
                continue
            ax_e.text(100 * p, r, f"{v:+.1f}".replace("-", "−"), fontsize=7.2, ha="center", va="center", color=INK)
    ax_e.text(15, 9.75, "assumed 10–20%", fontsize=6.6, color=INK, ha="center", va="top")
    ax_e.text(5.35, 2.15, "baseline\nwins (< 0)", fontsize=6.0, color=INK, ha="left", va="bottom", linespacing=1.1)
    ax_e.text(34.2, 6.5, "gate wins (> 0)", fontsize=6.4, color=INK, ha="right", va="center")
    ax_e.set_xlim(5, 35)
    ax_e.set_ylim(2, 10)
    ax_e.set_xticks([5, 10, 15, 20, 25, 30, 35])
    ax_e.set_yticks([2, 3, 4, 5, 6, 8, 10])
    ax_e.set_yticklabels(["2:1", "3:1", "4:1", "5:1", "6:1", "8:1", "10:1"])
    ax_e.set_xlabel("Interval-change prevalence (%)")
    ax_e.set_ylabel("Miss to false-alarm cost ratio")
    for sp in ("top", "right"):
        ax_e.spines[sp].set_visible(False)
    cax = ax_e.inset_axes([1.04, 0.0, 0.04, 1.0])
    cb = sfig.colorbar(im, cax=cax)
    cb.set_label(r"Net benefit difference ($\times 10^{-3}$)", fontsize=7.4, labelpad=4)
    cb.ax.tick_params(labelsize=6.8, length=2)
    cb.outline.set_linewidth(0.5)
    spdf = OUT_DIR / "figS_dca_heatmap.pdf"
    sfig.savefig(spdf)
    plt.close(sfig)
    print(f"Saved {spdf}")
    print(f"max |NB recomputed - committed summary| over all arms/p_t at p=0.20: {worst:.2e}")


if __name__ == "__main__":
    build_figure5()

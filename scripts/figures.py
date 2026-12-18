"""Legacy figure rendering for the earlier commitment-layer draft (WR-01 #40).

For the current Nature Machine Intelligence submission figures (Main Figs. 1-5
and Supplementary Figs. S1-S2), use the self-contained scripts in
``scripts/paper_figures/`` instead.

Kept apart from `build_paper_results.py` so the tables build with numpy alone and the
matplotlib dependency stays optional.

Three choices worth stating, because each is a guard against a misleading figure:

* **ECDFs, not histograms, for the commitment distributions.** The groups differ by two
  orders of magnitude in size (thousands of image-ignoring cases against a dozen grounded
  ones). Overlaid histograms would render the grounded group as a few invisible bars and
  the comparison as a solid one; an ECDF is a proportion, so both curves are readable and
  the group size is stated in the legend rather than implied by bar height.
* **A step plot for the risk-coverage curves**, which is what a coverage sweep is, and one
  neutral dashed reference for the random baseline so it reads as the floor rather than as
  a fourth competitor.
* **Colour carries no information that the text does not.** Every series is in the legend,
  each panel is titled with what it is, and the palette below passes the CVD checks, so a
  reader who cannot separate two hues still has the labels.
"""
from __future__ import annotations

import numpy as np

# Okabe-Ito, in an order validated for colourblind separation (deltaE >= 11 deutan on
# every adjacent pair) and for 3:1 contrast against a white page.
SERIES = ("#0072B2", "#D55E00", "#009E73")
REFERENCE = "#8a8f98"      # neutral: the random baseline and other non-competing marks

# One dash pattern per categorical slot, so identity survives greyscale and CVD without
# relying on hue. (1, 0) is matplotlib's solid.
DASHES = ((1, 0), (6, 2), (2, 2))
INK = "#1c1c1c"
MUTED = "#5b5f66"
GRID = "#dfe1e4"

# Below this many answered cases a risk estimate is one or two cases wide, so the
# risk-coverage window starts here rather than at coverage 0.
MIN_ANSWERED = 10

# Breathing room so nothing sits against the crop edge once a figure is scaled into a
# paper column.
PADS = dict(w_pad=0.08, h_pad=0.08)

LABELS = {
    "probe_1_minus_p_ignoring": "MODALENS trigger",
    "max_softmax": "max softmax",
    "neg_semantic_entropy": "semantic entropy",
    "one_minus_confidence_deferral": "confidence deferral",
    "random": "random",
}


def _style(ax) -> None:
    """Recessive axes: the data is the only thing drawn at full strength."""
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_fontsize(10)
    ax.yaxis.label.set_fontsize(10)


def _ecdf(values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=float))
    return x, np.arange(1, x.size + 1) / x.size


def _check_capacity(names) -> None:
    """Refuse to draw more series than the palette can distinguish.

    `zip` against a fixed palette silently truncates, which drops a series from the figure
    with nothing in the legend to say so. A missing curve in a results figure is worse than
    a failed build, so this raises instead. Adding a slot means extending SERIES and DASHES
    and re-running the palette validator, not cycling a hue.
    """
    if len(names) > len(SERIES):
        raise SystemExit(
            f"{len(names)} series but only {len(SERIES)} validated palette slots: "
            f"{', '.join(map(str, names))}. Extend SERIES and DASHES, or facet the figure.")


def figure_commitment(plt, data: dict):
    """Where each group locks its answer, as a proportion of cases at or before a depth.

    An ECDF rises to the right, so the top-left corner is the one region guaranteed to be
    free of both curves; the legend goes there and cannot collide with the data.
    """
    datasets = sorted(data)
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.6 * len(datasets), 4.2),
                             squeeze=False, layout="constrained")
    for ax, name in zip(axes[0], datasets):
        entry = data[name]
        _style(ax)
        for colour, dashes, key, label in (
                (SERIES[1], (), "ignoring", "image-ignoring"),
                (SERIES[0], (5, 2), "grounded", "grounded")):
            x, y = _ecdf(entry[key])
            # dash pattern as well as hue: the two curves run close together at the top
            # and a paper is read in greyscale as often as not
            ax.step(x, y, where="post", color=colour, linewidth=2, dashes=dashes or (1, 0),
                    label=f"{label}  (n = {len(entry[key])})")
        # Commitment sits in the last quarter of the network on every lane measured so
        # far, so a 0-to-1 axis spends three quarters of its width on empty space and
        # squashes the separation the panel exists to show. The window is set from the
        # data and the tick labels state where it starts.
        lo = min(min(entry["ignoring"]), min(entry["grounded"]))
        ax.set_xlim(max(0.0, lo - 0.04), 1.02)
        ax.set_ylim(0, 1.04)
        ax.set_xlabel("commitment depth (fraction of decoder layers)")
        ax.set_ylabel("cumulative fraction of cases")
        runs = len(entry.get("runs", []))
        subtitle = (f"{name}, {runs} disjoint run{'s' if runs != 1 else ''}"
                    f"  ({entry['never_diverged']} never-diverged cases excluded)")
        ax.set_title(subtitle, color=INK, fontsize=10, pad=8)
        ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK,
                  handlelength=1.6, borderaxespad=0.8)
    fig.suptitle("Commitment depth by causal label", color=INK, fontsize=12)
    fig.get_layout_engine().set(**PADS)
    return fig


def figure_probe_curve(plt, curves: dict):
    """Per-layer AUROC of the 'this case ignored the image' probe.

    With one series there is no legend: the title names it, so colour carries nothing.
    The peak marker is labelled above the point, in the band reserved by the y limit, so
    the text never lands on the curve it describes.
    """
    _check_capacity(sorted(curves))
    fig, ax = plt.subplots(figsize=(6.8, 4.2), layout="constrained")
    _style(ax)
    lowest = 1.0
    for colour, (label, values) in zip(SERIES, sorted(curves.items())):
        layers = np.arange(len(values))
        ax.plot(layers, values, color=colour, linewidth=2, label=label)
        peak = int(np.argmax(values))
        lowest = min(lowest, min(values))
        ax.plot([peak], [values[peak]], marker="o", markersize=7, color=colour,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        # a leader line, because the callout has to sit clear of the curve and the
        # secondary maxima a few layers along are nearly as tall as the peak
        ax.annotate(f"peak L{peak}, AUROC {values[peak]:.2f}", (peak, values[peak]),
                    textcoords="offset points", xytext=(26, 22), fontsize=9, color=INK,
                    ha="left", arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.9,
                                               shrinkA=0, shrinkB=6))
    ax.axhline(0.5, color=REFERENCE, linewidth=1.4, linestyle="--")
    ax.annotate("chance", (0.02, 0.5), xycoords=("axes fraction", "data"),
                textcoords="offset points", xytext=(0, 6), fontsize=9, color=MUTED)
    # keep chance in frame, since distance above it is the point, but crop the empty
    # band above the data rather than padding out to 1.0
    ax.set_ylim(min(0.47, lowest - 0.05), 1.0)
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("probe AUROC")
    title = ("Probe accuracy by depth" if len(curves) > 1
             else f"Probe accuracy by depth: {sorted(curves)[0]}")
    ax.set_title(title, color=INK, fontsize=11, pad=10)
    if len(curves) > 1:
        ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK)
    fig.get_layout_engine().set(**PADS)
    return fig


def figure_risk_coverage(plt, data: dict):
    """Risk against coverage for the trigger and its pre-registered baselines.

    Four series cross each other across the whole plot area, so there is no in-axes corner
    a legend can occupy without landing on a line. It goes underneath the axes instead,
    where it cannot collide with anything at any data value.
    """
    curves = data["curves"]
    ordered = [name for name in ("probe_1_minus_p_ignoring", "max_softmax",
                                 "neg_semantic_entropy") if name in curves]
    ordered += [n for n in sorted(curves) if n not in ordered and n != "random"]

    # The first coverage points answer a handful of cases, so their risk is 0/1 or 1/1 and
    # every series drops from 1.0 on the same x, stacking three lines into one smear. The
    # window starts where at least MIN_ANSWERED cases are answered; the AURC in the legend
    # is the committed value over the whole curve, not a recomputation of this window.
    n_test = data.get("n_test")
    left = MIN_ANSWERED / n_test if isinstance(n_test, int) and n_test else 0.0

    _check_capacity(ordered)
    fig, ax = plt.subplots(figsize=(6.8, 5.2), layout="constrained")
    _style(ax)
    # Distinct dashes, not hue alone. The trigger and max softmax are the comparison the
    # figure exists to make, and they run within a few pixels of each other around
    # coverage 0.44 with almost no luminance between them: in greyscale, or for a reader
    # who cannot separate blue from orange, that is where the figure stops working.
    for colour, dashes, name in zip(SERIES, DASHES, ordered):
        curve = curves[name]
        label = LABELS.get(name, name)
        for alias in curve.get("aliases", []):
            label += f", also {LABELS.get(alias, alias)}"
        ax.step(curve["coverage"], curve["risk"], where="post", color=colour, linewidth=2,
                dashes=dashes, label=f"{label}  (AURC {curve['aurc']:.3f})")
    if "random" in curves:
        random = curves["random"]
        ax.step(random["coverage"], random["risk"], where="post", color=REFERENCE,
                linewidth=1.5, linestyle="--",
                label=f"random  (AURC {random['aurc']:.3f})")

    ax.set_xlim(left, 1.0)
    ax.set_xlabel(f"coverage (fraction of cases answered, from {MIN_ANSWERED} cases)"
                  if left else "coverage (fraction of cases answered)")
    ax.set_ylabel("risk (error rate on answered cases; lower is better)")
    title = "Risk-coverage against the pre-registered baselines"
    if data.get("title"):
        title += f"\n{data['title']}, n = {n_test if n_test else 'unknown'}"
    ax.set_title(title, color=INK, fontsize=11, pad=10)
    # one column: with four entries of very uneven length, two columns leave a cavernous
    # gutter on one row and none on the other
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, frameon=False,
              fontsize=9, labelcolor=INK, handlelength=1.8)
    fig.get_layout_engine().set(**PADS)
    return fig

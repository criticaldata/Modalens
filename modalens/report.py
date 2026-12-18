"""Assemble the pre-registered results across lanes (WR-01 #40, applying ST-01 #56).

Three things the paper needs and no code produced:

1. **The confirmatory family, on the cases the test is defined over.** The pre-registration
   (CONTRIBUTING §9) names one primary test, and it has been run on more than one lane,
   model and lens. Reporting each raw `p_less` on its own is many uncorrected comparisons,
   which is exactly what ST-01 (#56) was opened to prevent, and `benjamini_hochberg` had
   never been called outside its own unit test. `bh_family` calls it. The stored p-values
   are not usable as they stand: every record written before #241 ran the test over the
   raw `commitment_layer`, so the never-diverged sentinels sat in the image-ignoring group
   at depth 0. `primary_test_from_cases` recomputes from the committed per-case rows, and
   `stored_test_excludes_sentinels` is what a stored p has to demonstrate to be reported.

2. **Interval estimates on the rates.** Flip rate and image-ignoring rate are counts out
   of n, quoted everywhere as bare point estimates. `rate_rows` attaches a Wilson interval
   so a 61.5% on 52 cases and a 1.4% on 976 stop looking equally precise.

3. **A verdict per pre-registered hypothesis**, including the ones that fail. The
   secondary confirmatory hypothesis (the trigger beats confidence and semantic entropy on
   AURC) is currently false on MIMIC, and nothing in the repo says so in one place.

Pure numpy and plain dicts. Reads records that callers loaded; touches no filesystem, so
the figures script owns all I/O and this stays unit-testable without matplotlib.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .eval import earlier_commitment_test
from .stats import CI, benjamini_hochberg, wilson_ci
from .trajectory import stored_commitment_depth

PRIMARY_TEST_KEY = "earlier_commitment_test"

# Several committed records report p_less as exactly 0.0. That is the normal approximation
# in eval.mann_whitney_u underflowing, not a p-value of zero. Reported as a bound.
P_UNDERFLOW_FLOOR = 1e-16


@dataclass(frozen=True)
class PrimaryTest:
    """One committed instance of the pre-registered primary test."""

    dataset: str
    run_id: str
    arm: str
    p_less: float
    u: float | None
    n_ignoring: int | None
    n_grounded: int | None
    # the cell the arm was measured on, filled in by the caller from the record; the
    # confirmatory family is matched on these, so an unstated one keeps the arm out of it
    model: str | None = None
    readout: str | None = None
    split: str = "unspecified"
    split_inferred: bool = False   # split read from the run id token, not a committed field
    n_cases: int | None = None     # total cohort size, not the post-partition n_ignoring+n_grounded
    # The paper builder sets this only when the run record carries an explicit, validated
    # release sign-off. It is deliberately false by default: a plausible number is not
    # confirmatory evidence merely because it lands in a pre-declared cell.
    confirmatory_eligible: bool = False
    # Keep the reason for a failed release gate so sensitivity rows explain why they were
    # not promoted to the confirmatory family.
    confirmatory_gate_reason: str | None = None

    @property
    def underflowed(self) -> bool:
        """True when the record stored 0.0, i.e. the normal approximation bottomed out."""
        return self.p_less <= 0.0

    @property
    def p_reported(self) -> float:
        """The p-value to correct on, with underflow raised to the representable floor."""
        return max(self.p_less, P_UNDERFLOW_FLOOR)

    @property
    def identity(self) -> tuple:
        """What makes two rows the same test.

        The same arm is committed in two places: a comparison record writes its headline
        arm both under `comparison.<arm>` and at the top level, and the model-scale record
        repeats the 27B arms from the lens record on the identical 3199 cases. Correcting
        over duplicates would inflate the family and weaken every adjusted p in it.
        """
        return (self.u, self.n_ignoring, self.n_grounded, self.p_less)


def find_primary_tests(record: dict, dataset: str, run_id: str) -> list[PrimaryTest]:
    """Every primary-test payload in one record, wherever it is nested.

    Records place it at `metrics.earlier_commitment_test`, at the top level of a summary,
    and under `comparison.earlier_commitment_test.<arm>`. Rather than encode those three
    shapes, any dict carrying a numeric `p_less` counts, and the arm is read from the path.
    A null `p_less` (VQA-RAD, where no case is grounded so the test is undefined) is not a
    result and is skipped.
    """
    found: list[PrimaryTest] = []

    def walk(node, path: tuple[str, ...]) -> None:
        if not isinstance(node, dict):
            return
        p = node.get("p_less")
        if isinstance(p, (int, float)) and not isinstance(p, bool):
            arm = next((part for part in reversed(path)
                        if part not in (PRIMARY_TEST_KEY, "metrics", "comparison")), "primary")
            found.append(PrimaryTest(
                dataset=dataset,
                run_id=run_id,
                arm=arm,
                p_less=float(p),
                u=_maybe_float(node.get("u")),
                n_ignoring=_maybe_int(node.get("n_ignoring")),
                n_grounded=_maybe_int(node.get("n_grounded")),
            ))
        for key, value in node.items():
            walk(value, path + (key,))

    walk(record, ())
    return found


def _maybe_float(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _maybe_int(value) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def commitment_groups(cases: list, relative: bool = False) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-case commitment depths, split by the causal label, sentinels removed.

    Returns the image-ignoring depths, the grounded depths, and how many cases were
    dropped as never-diverged. Rows missing either field contribute nothing rather than
    defaulting: a case with no `image_ignoring` is not a grounded case.

    `relative` divides each depth by that case's own layer count, which is what puts a
    34-layer and a 62-layer model on one axis. The test uses absolute depth, the figure
    uses relative, and both go through the same partition.
    """
    groups, never_diverged = {True: [], False: []}, 0
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("image_ignoring"), bool):
            continue
        layer, n_layers = case.get("commitment_layer"), case.get("n_layers")
        if not isinstance(n_layers, int) or isinstance(n_layers, bool) or n_layers <= 0:
            continue
        if layer is not None and (not isinstance(layer, int) or isinstance(layer, bool)):
            continue
        depth = stored_commitment_depth(layer, n_layers)
        if depth is None:
            never_diverged += 1
            continue
        groups[case["image_ignoring"]].append(depth / n_layers if relative else depth)
    return (np.array(groups[True]), np.array(groups[False]), never_diverged)


def primary_test_from_cases(dataset: str, run_id: str, arm: str,
                            cases: list) -> PrimaryTest | None:
    """Recompute the primary test from a record's own per-case rows.

    The stored `earlier_commitment_test` of every pre-#241 record was taken over the raw
    `commitment_layer`, so the never-diverged sentinels entered the image-ignoring group at
    depth 0 and dragged the one-sided test toward significance. On the MIMIC test split
    that is 276 of 962 ignoring cases, and removing them moves p_less from 0.0012 to 0.051.
    Recomputing from the committed per-case rows is the only way to get the number the
    pre-registration actually asks for out of those records.
    """
    ignoring, grounded, _ = commitment_groups(cases)
    if not ignoring.size or not grounded.size:
        return None
    result = earlier_commitment_test(ignoring, grounded)
    return PrimaryTest(dataset=dataset, run_id=run_id, arm=arm, p_less=float(result.p_less),
                       u=float(result.u), n_ignoring=int(ignoring.size),
                       n_grounded=int(grounded.size))


def stored_test_excludes_sentinels(payload: dict, test: PrimaryTest) -> bool:
    """Whether a stored test demonstrably dropped the never-diverged cases first.

    A test block alone cannot show this: a contaminated test and a correct one look
    identical. The post-#241 drivers also write the never-diverged rates, and the group
    sizes they imply reconcile exactly with the stored `n_ignoring` and `n_grounded`. A
    record that does not carry the rates, or whose sizes do not reconcile, is not taken on
    trust, because reporting the contaminated p as the pre-registered result is the one
    error this table cannot make.
    """
    n_cases = _maybe_int(payload.get("n_cases"))
    n_ignoring = _maybe_int(payload.get("n_image_ignoring"))
    rate_ignoring = _maybe_float(payload.get("never_diverged_rate_ignoring"))
    rate_grounded = _maybe_float(payload.get("never_diverged_rate_grounded"))
    if None in (n_cases, n_ignoring, rate_ignoring, rate_grounded):
        return False
    return (round(n_ignoring * (1 - rate_ignoring)) == test.n_ignoring
            and round((n_cases - n_ignoring) * (1 - rate_grounded)) == test.n_grounded)


def dedupe_tests(tests: list[PrimaryTest]) -> list[PrimaryTest]:
    """Collapse rows that are the same test committed in more than one place.

    The named arm wins over the unnamed one. A comparison record writes its headline arm
    both at the top level, where the path gives no arm and it reads as `primary`, and under
    `comparison.<arm>`, where the path names it. Keeping whichever came first labels a
    4B tuned-lens arm `primary` and hides that the row is a different model from the rows
    around it.
    """
    best: dict[tuple, PrimaryTest] = {}
    for test in tests:
        current = best.get(test.identity)
        if current is None or (current.arm == "primary" and test.arm != "primary"):
            best[test.identity] = test
    return list(best.values())


@dataclass(frozen=True)
class FamilyRow:
    test: PrimaryTest
    adjusted_p: float
    rejected: bool


def bh_family(tests: list[PrimaryTest], alpha: float = 0.05) -> list[FamilyRow]:
    """Benjamini-Hochberg across the confirmatory family, ordered most significant first.

    The family is dependent: four of the current arms are the same 3199 MIMIC test cases
    read through a different lens or model, and the split-level arms overlap the full-split
    ones. BH controls FDR under positive dependence, which this is, but the family is not
    independent evidence and the tables say so rather than implying four confirmations.
    """
    if not tests:
        return []
    corrected = benjamini_hochberg(
        np.array([t.p_reported for t in tests], dtype=float), alpha=alpha)
    rows = [FamilyRow(test=t, adjusted_p=float(a), rejected=bool(r))
            for t, a, r in zip(tests, corrected.adjusted_p, corrected.rejected)]
    return sorted(rows, key=lambda row: (row.adjusted_p, row.test.run_id, row.test.arm))


def format_p(value: float, underflowed: bool = False) -> str:
    """Render a p-value without ever printing a bare 0."""
    if underflowed or value < P_UNDERFLOW_FLOOR:
        return f"< {P_UNDERFLOW_FLOOR:.0e}"
    return f"{value:.2e}" if value < 1e-3 else f"{value:.4f}"


@dataclass(frozen=True)
class RateRow:
    dataset: str
    run_id: str
    label: str
    successes: int
    n: int
    ci: CI


# A rate and its denominator come from different fields of the same record, and rates are
# stored rounded (0.9512 for 3043/3199). The recovered count has to reproduce the stored
# rate to within that rounding, not exactly: an exact test drops correctly-recorded rows,
# and no test at all invents a count for a genuinely mismatched pair of fields.
RATE_TOLERANCE = 1e-3


def rate_row(dataset: str, run_id: str, label: str, rate: float, n: int) -> RateRow | None:
    """Attach a Wilson interval to a rate stored as a fraction plus a denominator.

    Records store the rate, not the count, so the count is recovered by rounding and then
    checked back against the stored rate. A pair that cannot be reconciled returns None
    rather than a fabricated interval.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        return None
    if not np.isfinite(rate) or not 0 <= rate <= 1:
        return None
    successes = round(rate * n)
    if abs(rate - successes / n) > RATE_TOLERANCE:
        return None
    return RateRow(dataset=dataset, run_id=run_id, label=label, successes=successes, n=n,
                   ci=wilson_ci(successes, n))


@dataclass(frozen=True)
class AbstentionVerdict:
    """Whether the pre-registered secondary hypothesis holds on one lane.

    AURC is a risk measure, so lower is better and the trigger has to come in *below* every
    baseline for the hypothesis to hold.
    """

    dataset: str
    trigger_aurc: float
    baselines: dict[str, float]

    @property
    def best_baseline(self) -> tuple[str, float] | None:
        """None when the record commits no baseline, so there is nothing to compare."""
        return min(self.baselines.items(), key=lambda kv: kv[1]) if self.baselines else None

    @property
    def holds(self) -> bool:
        """A hypothesis with no baseline to beat is not satisfied, it is untested.

        `all()` over an empty set is True, which would report the pre-registered comparison
        as holding on a record that contains no comparison at all.
        """
        if not self.baselines:
            return False
        return all(self.trigger_aurc < value for value in self.baselines.values())

    @property
    def margin(self) -> float | None:
        """Trigger minus the best baseline. Positive means the trigger is worse."""
        best = self.best_baseline
        return None if best is None else self.trigger_aurc - best[1]

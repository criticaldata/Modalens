"""Concordant/discordant pair builder (issue #12, DA-02).

This is the causal core of MODALENS. For each case we keep the image with its own
report (concordant) and construct a discordant variant where the image is swapped
for a different one, report unchanged. If the model is grounded its answer and its
internal trajectory should change between the two; if it is text-dominant, both stay
the same. Turning that difference into a ground-truth "should have changed" signal is
what makes the probes causal rather than correlational.

Swap-source priority, best signal first:
  1. same_patient    -> a different image from the same patient (cleanest)
  2. different_label  -> an image with a clinically different label
  3. random           -> any other image (last resort; recorded so it can be excluded)

Deterministic given a seed. No torch/data dependency: operates on ``Case`` records.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence

import numpy as np

from .schema import Case, Pair, PairingReport


def build_pairs(
    cases: Sequence[Case],
    seed: int = 0,
    allow_random_fallback: bool = True,
    group_key: Callable[[Case], Hashable] | None = None,
) -> tuple[list[Pair], PairingReport]:
    """Build one discordant pair per case.

    Args:
        cases: the case pool.
        seed: RNG seed; the same seed reproduces the same swaps exactly.
        allow_random_fallback: if False, a case with no same-patient or
            different-label swap is skipped instead of paired randomly.
        group_key: optional per-case grouping key (e.g. a study/exam id). A
            same-patient candidate sharing the case's own group is treated as a
            sibling (e.g. another view from the same exam) and excluded from the
            same-patient swap tier -- it is not a real discordance manipulation.
            ``None`` (default) disables this filtering.

    Returns:
        (pairs, report). ``report`` records how each swap was chosen.
    """
    rng = np.random.default_rng(seed)
    report = PairingReport(n_cases=len(cases))

    by_patient: dict[str, list[Case]] = defaultdict(list)
    by_label: dict[str | None, list[Case]] = defaultdict(list)
    for c in cases:
        by_patient[c.patient_id].append(c)
        by_label[c.label].append(c)

    all_image_ids = [c.image_id for c in cases]
    pairs: list[Pair] = []

    for c in cases:
        swap_id, source = _pick_swap(c, by_patient, by_label, all_image_ids, rng,
                                     allow_random_fallback, group_key)
        if swap_id is None:
            report.n_skipped += 1
            report.skipped_case_ids.append(c.case_id)
            continue
        pairs.append(
            Pair(
                case_id=c.case_id,
                report=c.report,
                concordant_image_id=c.image_id,
                discordant_image_id=swap_id,
                swap_source=source,
                label=c.label,
                question=c.question,
                answer=c.answer,
            )
        )
        report.n_paired += 1
        if source == "same_patient":
            report.n_same_patient += 1
        elif source == "different_label":
            report.n_different_label += 1
        else:
            report.n_random += 1

    return pairs, report


def _pick_swap(
    case: Case,
    by_patient: dict[str, list[Case]],
    by_label: dict[str | None, list[Case]],
    all_image_ids: list[str],
    rng: np.random.Generator,
    allow_random_fallback: bool,
    group_key: Callable[[Case], Hashable] | None = None,
) -> tuple[str | None, str]:
    # 1. same patient, different image, excluding same-group (e.g. same-study) siblings
    same_patient = [
        c
        for c in by_patient[case.patient_id]
        if c.image_id != case.image_id
        and (group_key is None or group_key(c) != group_key(case))
    ]
    if same_patient:
        # prefer a candidate with a genuinely different label (cleanest signal);
        # fall back to any other same-patient image otherwise
        different_label = [c for c in same_patient if c.label != case.label]
        pool = different_label if different_label else same_patient
        return _choice(pool, rng).image_id, "same_patient"

    # 2. clinically different label (only meaningful if labels exist)
    if case.label is not None:
        different_label = [
            c
            for lbl, group in by_label.items()
            if lbl is not None and lbl != case.label
            for c in group
        ]
        if different_label:
            return _choice(different_label, rng).image_id, "different_label"

    # 3. random other image
    if allow_random_fallback:
        others = [iid for iid in all_image_ids if iid != case.image_id]
        if others:
            idx = int(rng.integers(len(others)))
            return others[idx], "random"

    return None, "none"


def _choice(items: list[Case], rng: np.random.Generator) -> Case:
    return items[int(rng.integers(len(items)))]

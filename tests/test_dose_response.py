"""Unit tests for the #272 dose-response sentinel guard.

The spearman_trend tests that used to live here tested a SHADOWED duplicate definition:
this branch and main each independently added a ``spearman_trend``/``SpearmanTrend`` to
``modalens.eval`` (this branch's for #272, main's for the same statistic elsewhere), inserted
in non-overlapping regions of the file, so a normal line-based merge saw no textual conflict
and silently kept both. Python only keeps the LAST definition, so this branch's own
``spearman_trend`` was dead code the moment the two were merged, and its two real callers
(``run_image_corruption_dose.py``, ``summarize_severity_and_label_policy.py``) were
silently reading fields (``.pvalue``, ``.n``) that no longer existed on the object actually
returned. Fixed by deleting the shadowed definition and migrating both callers to the live
one (``.p_two_sided``, and ``len(x)`` for what used to be ``.n``), which raises on a constant
array instead of returning ``rho=0, pvalue=1`` -- already covered by
``tests/test_contracts.py::test_spearman_trend_perfect_monotone_and_no_trend``, so the
duplicate coverage is not rebuilt here.
"""

from __future__ import annotations

import numpy as np

from modalens.trajectory import CaseTrajectory, commitment_layer, partition_commitment


def _trajectory(case_id: str, divergence: list[float], threshold: float = 0.05) -> CaseTrajectory:
    div = np.array(divergence, dtype=float)
    return CaseTrajectory(
        case_id=case_id,
        divergence=div,
        image_ignoring=True,
        commitment_layer=commitment_layer(div, threshold),
        n_layers=int(div.size),
        threshold=threshold,
    )


def test_partition_commitment_keeps_never_diverged_cases_out_of_the_statistic():
    """The layer-0 sentinel trap, asserted rather than commented.

    A case whose divergence never rises above threshold returns commitment_layer 0, which is a
    finite int and therefore survives both ``is not None`` and ``np.isfinite``. Never-diverged
    cases are image-ignoring by construction, so pooling their zeros into a median manufactures
    exactly the direction a commitment test asks about. Excluding them once moved a one-sided p
    from 0.001167 to 0.050561 while leaving every median at 59.0, so a median-identity check does
    not clear a p-value claim.
    """
    never = _trajectory("never", [0.0, 0.01, 0.02, 0.0])
    committed = _trajectory("committed", [0.9, 0.8, 0.01, 0.0])

    part = partition_commitment([never, committed])

    assert never.commitment_layer == 0, "the sentinel is a finite 0, which is why it is a trap"
    assert "never" in part.never_diverged
    assert "never" not in part.reconverged
    assert "committed" in part.reconverged
    # The sentinel 0 must not appear among the pooled commitment depths.
    assert 0 not in list(part.layers)
    assert part.median == 2.0

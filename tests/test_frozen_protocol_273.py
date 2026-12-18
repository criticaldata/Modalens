"""Unit tests for the #273 frozen-protocol replication drivers.

Covers the pure-function logic in ``scripts/sample_frozen_protocol_cohort.py`` (disjointness
bookkeeping, stratified quota rounding, store/finding name parsing) and
``scripts/run_frozen_protocol_stats.py`` (patient-clustered bootstrap, AUROC with averaged
ties, patient resolution from a pairs record). Nothing here touches a real cached store or the
model; that is exactly the split the issue asks for (CPU analysis vs GPU decode), and it means
these tests need no GPU and no real MIMIC data to run.

Pure numpy, CPU, no store and no model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_frozen_protocol_stats import (  # noqa: E402
    _auroc,
    _resolve_patients,
    patient_cluster_bootstrap,
)
from sample_frozen_protocol_cohort import (  # noqa: E402
    _finding_of,
    _largest_remainder_quota,
    _split_of,
    subject_of,
)


def test_subject_of_extracts_the_mimic_patient_id_from_a_real_path_shape():
    synth_pat = "p" + f"{10_000_005}"
    synth_stu = "s" + f"{50_000_022}"
    path = (
        "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files/"
        f"p10/{synth_pat}/{synth_stu}/img_002554.jpg"
    )
    assert subject_of(path) == synth_pat


def test_subject_of_returns_none_for_a_path_with_no_patient_segment():
    assert subject_of("/some/other/layout/image.jpg") is None
    assert subject_of("") is None
    assert subject_of(None) is None


def test_largest_remainder_quota_sums_exactly_to_the_requested_total():
    """A naive floor() allocation undershoots; the remainder must be handed out until the sum
    matches exactly, which is what a stratified sample size promise actually requires."""
    shares = {"a": 966, "b": 227, "c": 179, "d": 4}
    quota = _largest_remainder_quota(shares, 50)
    assert sum(quota.values()) == 50


def test_largest_remainder_quota_never_zeros_a_nonempty_stratum():
    """A rare stratum (Pleural Other's 4 available patients) must still get at least 1 slot,
    not be rounded away by its small proportional share."""
    shares = {"common": 1800, "rare": 4}
    quota = _largest_remainder_quota(shares, 20)
    assert quota["rare"] >= 1
    assert sum(quota.values()) == 20


def test_largest_remainder_quota_never_exceeds_a_strata_available_pool():
    shares = {"a": 3, "b": 100}
    quota = _largest_remainder_quota(shares, 10)
    assert quota["a"] <= shares["a"]
    assert sum(quota.values()) == 10


def test_split_of_reads_the_split_out_of_real_store_filename_shapes():
    assert _split_of("perfinding_atelectasis_train_n12000_27b") == "train"
    assert _split_of("perfinding_atelectasis_test_n3199_27b_resid") == "test"
    assert _split_of("ablation_27b-val-resid_val_n882") == "val"
    assert _split_of("mimic_grounded_cohort") is None


def test_finding_of_reads_the_finding_out_of_a_perfinding_store_name():
    assert _finding_of("perfinding_atelectasis_train_n12000_27b") == "atelectasis"
    assert _finding_of("perfinding_enlarged_cardiomediastinum_test_n3199_27b_resid") == \
        "enlarged_cardiomediastinum"
    # a non-perfinding store (e.g. an ablation store) has no single finding
    assert _finding_of("ablation_27b-test-resid_test_n976") is None


def test_the_cluster_bootstrap_resamples_patients_not_cases():
    """Mirrors run_abstention_regime_sweep.py's identical test: one patient must be able to
    drop out of a replicate entirely, which is what widens the interval over a case-level
    bootstrap and is the whole point of clustering by patient here."""
    patients = np.array(["p1"] * 50 + ["p2"] * 50, dtype=object)
    values = np.array([1.0] * 50 + [0.0] * 50)

    point, ci = patient_cluster_bootstrap(
        lambda v: float(v.mean()), patients, 500, 0, values
    )

    assert point == pytest.approx(0.5)
    assert ci[0] == pytest.approx(0.0)
    assert ci[1] == pytest.approx(1.0)


def test_the_cluster_bootstrap_drops_none_valued_resamples_instead_of_propagating_nan():
    """A resample can, by chance, contain zero cases of the minority class, which makes a
    per-resample AUROC undefined. Those replicates must be dropped, not turned into a NaN that
    poisons the percentile interval."""
    patients = np.array([f"p{i}" for i in range(20)], dtype=object)
    y = np.array([1.0] + [0.0] * 19)  # only one positive patient in the whole cohort

    def maybe_none(vals):
        if vals.sum() == 0 or vals.sum() == vals.size:
            return None
        return float(vals.mean())

    point, ci = patient_cluster_bootstrap(maybe_none, patients, 200, 0, y)
    assert np.isfinite(point)
    assert np.isfinite(ci[0]) and np.isfinite(ci[1])


def test_auroc_matches_the_closed_form_on_a_perfectly_separable_score():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert _auroc(y, scores) == pytest.approx(1.0)


def test_auroc_averages_ties_rather_than_breaking_them_by_position():
    """All scores identical: every AUROC definition that does not average ties would report
    something other than the 0.5 a truly uninformative signal must score."""
    y = np.array([0, 0, 1, 1])
    scores = np.zeros(4)
    assert _auroc(y, scores) == pytest.approx(0.5)


def test_auroc_returns_none_for_a_degenerate_single_class_cohort():
    y = np.zeros(5, dtype=int)
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert _auroc(y, scores) is None


def test_resolve_patients_reads_the_subject_out_of_each_records_own_image_path():
    pat3 = "p" + f"{10_000_003}"
    pat4 = "p" + f"{10_000_004}"
    records = [
        {"case_id": "c1", "concordant_image_id": f"/x/{pat3}/s1/c1.jpg"},
        {"case_id": "c2", "concordant_image_id": f"/x/{pat3}/s2/c2.jpg"},
        {"case_id": "c3", "concordant_image_id": f"/x/{pat4}/s3/c3.jpg"},
    ]
    patients = _resolve_patients(["c1", "c2", "c3"], records)
    assert list(patients) == [pat3, pat3, pat4]


def test_resolve_patients_refuses_a_case_id_missing_from_the_pairs_file():
    records = [{"case_id": "c1", "concordant_image_id": "/x/p_000003/s1/c1.jpg"}]
    with pytest.raises(SystemExit):
        _resolve_patients(["c1", "c_not_present"], records)

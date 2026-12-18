"""Regression tests for the expanded VQA-RAD clinical-consequence scoring."""

import numpy as np

from scripts.run_vqarad_expanded_gap import _discordant_scores, _identity_metric


def test_discordant_primary_score_uses_original_label_and_keeps_image_truth_diagnostic():
    pred_dis = np.array([0, 1, 0, 1])
    gt = np.array([0, 1, 1, 0])  # yes=0, no=1 in the driver's label order

    retained, image_truth = _discordant_scores(pred_dis, gt)

    # The primary #270 field asks whether the swapped image preserves the original answer.
    np.testing.assert_array_equal(retained, [1.0, 1.0, 0.0, 0.0])
    # The separate diagnostic asks whether it follows the inferred donor-image label.
    np.testing.assert_array_equal(image_truth, [0.0, 0.0, 1.0, 1.0])


def test_mirrored_identity_metric_has_no_independent_interval():
    metric = _identity_metric(0.25, np.array([0, 0, 1, 1]), "one minus concordant")

    assert metric["point"] == 0.25
    assert metric["ci95"] is None
    assert metric["identity"] == "one minus concordant"

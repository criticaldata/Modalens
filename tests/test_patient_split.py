"""Patient-level leakage guard for probe splits (EXP-M32 #87, P0 validity gate).

The single most likely way the headline probe/AURC numbers turn out wrong on a MIMIC
paper: a case-level split leaks the same patient's other studies across train/test, so
the probe keys on patient anatomy instead of the grounding signal. These tests assert the
splitter never lets a patient_id bridge the split.
"""

from __future__ import annotations

import numpy as np
import pytest

from modalens.probe import patient_grouped_split


def test_no_patient_id_appears_in_both_splits():
    # 10 patients, a random number of studies each -> exactly the MIMIC shape that a
    # case-level split would leak.
    rng = np.random.default_rng(0)
    patient_ids = []
    for p in range(10):
        for _ in range(rng.integers(1, 6)):  # 1..5 studies per patient
            patient_ids.append(f"p{p:07d}")

    train_idx, test_idx = patient_grouped_split(patient_ids, test_fraction=0.3, seed=0)

    ids = np.asarray(patient_ids, dtype=object)
    train_patients = {ids[i] for i in train_idx}
    test_patients = {ids[i] for i in test_idx}
    assert train_patients & test_patients == set()  # the guarantee
    assert set(train_idx) | set(test_idx) == set(range(len(patient_ids)))  # covers all
    assert set(train_idx) & set(test_idx) == set()  # disjoint by index too


def test_split_is_deterministic_given_seed():
    ids = [f"p{i % 8}" for i in range(40)]
    a = patient_grouped_split(ids, seed=7)
    b = patient_grouped_split(ids, seed=7)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_different_seed_can_change_the_split():
    ids = [f"p{i % 8}" for i in range(40)]
    _, test0 = patient_grouped_split(ids, seed=0)
    _, test1 = patient_grouped_split(ids, seed=1)
    # not a hard guarantee for every seed pair, but for these it must differ
    assert not np.array_equal(test0, test1)


def test_single_patient_pool_refuses_to_split():
    """A one-patient pool cannot be split without leaking that patient -- must raise,
    not silently return an empty or leaking split."""
    with pytest.raises(ValueError, match="distinct patient"):
        patient_grouped_split(["p1", "p1", "p1"], test_fraction=0.5, seed=0)


def test_every_case_lands_in_exactly_one_split():
    ids = [f"p{i % 6}" for i in range(37)]  # deliberately odd count
    train_idx, test_idx = patient_grouped_split(ids, seed=3)
    assert len(train_idx) + len(test_idx) == len(ids)
    assert len(set(train_idx) & set(test_idx)) == 0

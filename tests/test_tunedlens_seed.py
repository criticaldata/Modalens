"""``--seed`` must actually change something, or say plainly that it does not (#422).

The trap this closes: the flag was accepted, passed to ``torch.manual_seed`` and written into
``run.json``, while the trainer had nothing stochastic for it to act on. #404 spent five real
GPU jobs discovering that on hardware, via bit-identical checkpoints. A flag that records an
intention it cannot carry out is worse than an absent one, because downstream a seed sweep
reads as a stability result.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tuned_lens")

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "train_medgemma_tuned_lens", ROOT / "scripts" / "train_medgemma_tuned_lens.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

ROWS = [f"row-{i}" for i in range(64)]


def test_different_seeds_give_different_training_orders():
    """The property #404's sweep assumed and did not have."""
    a, rec_a = mod.order_train_rows(ROWS, seed=0, legacy=False)
    b, _ = mod.order_train_rows(ROWS, seed=1, legacy=False)
    assert a != b, "two seeds must not produce the same corpus order"
    assert sorted(a) == sorted(ROWS), "a permutation, not a resample"
    assert rec_a["seed_affects_order"] is True


def test_the_same_seed_reproduces_its_order_exactly():
    a, _ = mod.order_train_rows(ROWS, seed=7, legacy=False)
    b, _ = mod.order_train_rows(ROWS, seed=7, legacy=False)
    assert a == b


def test_legacy_order_is_the_untouched_file_order():
    """Already-reported lenses were trained this way and must stay regenerable."""
    rows, rec = mod.order_train_rows(ROWS, seed=3, legacy=True)
    assert rows == ROWS
    assert rec["data_order"] == "legacy-sequential"


def test_legacy_order_declares_that_the_seed_does_nothing():
    """The honest half: under legacy order the flag really is inert, so the record says so."""
    _, rec_a = mod.order_train_rows(ROWS, seed=0, legacy=True)
    _, rec_b = mod.order_train_rows(ROWS, seed=99, legacy=True)
    assert rec_a["seed_affects_order"] is False
    assert rec_a == rec_b, "the record must not vary with a seed that changes nothing"
    assert "seed sweep" in rec_a["note"]


def test_the_order_record_lets_two_runs_be_compared_without_checkpoints():
    """#404 had to diff checkpoint bytes to discover the sweep was vacuous."""
    _, rec_a = mod.order_train_rows(ROWS, seed=0, legacy=False)
    _, rec_b = mod.order_train_rows(ROWS, seed=1, legacy=False)
    assert rec_a["first_row_indices"] != rec_b["first_row_indices"]
    assert len(rec_a["first_row_indices"]) == 16


def test_a_single_row_corpus_does_not_crash_the_permutation():
    rows, rec = mod.order_train_rows(["only"], seed=5, legacy=False)
    assert rows == ["only"]
    assert rec["seed_affects_order"] is True

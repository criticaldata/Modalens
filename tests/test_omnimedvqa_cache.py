from __future__ import annotations

import numpy as np
import pytest

from modalens.cache import ReadoutStore
from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache


def _legacy(path, case_ids=("a", "b")):
    np.savez(
        path,
        case_ids=np.array(case_ids),
        concordant_readout=np.full((len(case_ids), 2, 4), -1.0),
        discordant_readout=np.full((len(case_ids), 2, 4), -2.0),
        concordant_residual=np.full((len(case_ids), 2, 3), -3.0),
        modality=np.array(["CT", "MRI"][: len(case_ids)]),
        gt_con=np.array(["A", "B"][: len(case_ids)]),
        gt_dis=np.array(["C", "D"][: len(case_ids)]),
        gen_con=np.array(["A", "B"][: len(case_ids)]),
        gen_dis=np.array(["C", "D"][: len(case_ids)]),
        blank_readout=np.full((len(case_ids), 2, 4), -4.0),
        model=np.array("legacy-model"),
    )


def _blank(path, case_ids=("a", "b")):
    np.savez(
        path,
        case_ids=np.array(case_ids),
        blank_readout=np.full((len(case_ids), 2, 4), 4.0),
    )


def _store(path, case_ids=("a", "b")):
    ReadoutStore(
        case_ids=list(case_ids),
        concordant=np.ones((len(case_ids), 2, 4)),
        discordant=np.full((len(case_ids), 2, 4), 2.0),
        all_layer_residual=np.full((len(case_ids), 2, 3), 3.0),
        answer_labels=["A", "B", "C", "D"],
        model_name="corrected-model",
        readout_method="logit_lens",
        render_config="modality_order=text_first;system_prompt=yes",
    ).save(path)


def test_corrected_stores_supply_readouts_and_legacy_supplies_metadata(tmp_path):
    legacy = tmp_path / "legacy.npz"
    store = tmp_path / "store.npz"
    blank = tmp_path / "blank.npz"

    _legacy(legacy)
    _store(store)
    _blank(blank)

    cache = load_omnimedvqa_cache(store, legacy, blank)

    assert cache["case_ids"].tolist() == ["a", "b"]
    assert np.all(cache["concordant_readout"] == 1.0)
    assert np.all(cache["discordant_readout"] == 2.0)
    assert np.all(cache["blank_readout"] == 4.0)
    assert np.all(cache["concordant_residual"] == 3.0)

    assert cache["modality"].tolist() == ["CT", "MRI"]
    assert cache["gt_con"].tolist() == ["A", "B"]

    assert str(cache["model"]) == "corrected-model"
    assert bool(cache["as_logits"])

    assert cache.source_readouts == str(store)
    assert cache.source_metadata == str(legacy)


def test_corrected_store_must_be_row_aligned_with_legacy_metadata(tmp_path):
    legacy = tmp_path / "legacy.npz"
    store = tmp_path / "store.npz"
    blank = tmp_path / "blank.npz"

    _legacy(legacy, case_ids=("a", "b"))
    _store(store, case_ids=("b", "a"))
    _blank(blank, case_ids=("b", "a"))

    with pytest.raises(ValueError, match="case_id order"):
        load_omnimedvqa_cache(store, legacy, blank)


def test_corrected_blank_store_must_be_row_aligned(tmp_path):
    legacy = tmp_path / "legacy.npz"
    store = tmp_path / "store.npz"
    blank = tmp_path / "blank.npz"

    _legacy(legacy, case_ids=("a", "b"))
    _store(store, case_ids=("a", "b"))
    _blank(blank, case_ids=("b", "a"))

    with pytest.raises(ValueError, match="corrected blank cache case_id order"):
        load_omnimedvqa_cache(store, legacy, blank)

"""Schema-aware loader for the corrected OmniMedVQA lane cache (#391)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from modalens.cache import ReadoutStore

PROJECT_ROOT = Path(os.environ.get("MODALENS_ROOT", "/data/PROJECTS/modalens"))
CORRECTED_READOUT_STORE = PROJECT_ROOT / "stores/omnimedvqa_27b_lanerender.npz"
LEGACY_CACHE = PROJECT_ROOT / "outputs/omnimedvqa_cache/cache.npz"
CORRECTED_BLANK_STORE = PROJECT_ROOT / "stores/omnimedvqa_27b_blank_corrected.npz"


@dataclass(frozen=True)
class OmniMedVQACache:
    data: dict[str, Any]
    source_readouts: str
    source_metadata: str
    source_blank_readouts: str

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


def load_omnimedvqa_cache(
    readout_store: str | Path = CORRECTED_READOUT_STORE,
    metadata_cache: str | Path = LEGACY_CACHE,
    blank_store: str | Path = CORRECTED_BLANK_STORE,
) -> OmniMedVQACache:
    """Load corrected readouts with row-aligned metadata from the legacy lane cache.

    The replacement store is a normal ``ReadoutStore`` and carries the corrected
    concordant/discordant trajectories. The corrected blank-image store supplies
    ``blank_readout``. The legacy cache is retained only for metadata that was not part of the
    corrected store schema, including modality, ground-truth letters, and generation strings.
    All three sources must have identical case-ID ordering.
    """
    readout_path = Path(readout_store)
    metadata_path = Path(metadata_cache)
    blank_path = Path(blank_store)
    store = ReadoutStore.load(readout_path)
    legacy = np.load(metadata_path, allow_pickle=True)
    blank = np.load(blank_path, allow_pickle=True)

    store_ids = [str(c) for c in store.case_ids]
    legacy_ids = [str(c) for c in legacy["case_ids"]]
    if store_ids != legacy_ids:
        for i, (got, want) in enumerate(zip(store_ids, legacy_ids, strict=False)):
            if got != want:
                detail = f"first mismatch at row {i}: readout={got!r}, metadata={want!r}"
                break
        else:
            detail = f"readout rows={len(store_ids)}, metadata rows={len(legacy_ids)}"
        raise ValueError(f"corrected store and legacy cache case_id order differ; {detail}")

    blank_ids = [str(c) for c in blank["case_ids"]]
    if store_ids != blank_ids:
        for i, (got, want) in enumerate(zip(store_ids, blank_ids, strict=False)):
            if got != want:
                detail = f"first mismatch at row {i}: readout={got!r}, blank={want!r}"
                break
        else:
            detail = f"readout rows={len(store_ids)}, blank rows={len(blank_ids)}"
        raise ValueError(f"corrected store and corrected blank cache case_id order differ; {detail}")

    data = {key: legacy[key] for key in legacy.files}
    data.update(
        case_ids=np.asarray(store.case_ids),
        concordant_readout=store.concordant,
        discordant_readout=store.discordant,
        blank_readout=blank["blank_readout"],
        as_logits=np.array(True),
        source_readouts=np.array(str(readout_path)),
        source_metadata=np.array(str(metadata_path)),
        source_blank_readouts=np.array(str(blank_path)),
    )
    if store.all_layer_residual is not None:
        data["concordant_residual"] = store.all_layer_residual
    if store.model_name is not None:
        data["model"] = np.array(store.model_name)
    if store.answer_labels is not None:
        data["answer_labels"] = np.asarray(store.answer_labels)
    if store.readout_method is not None:
        data["readout_method"] = np.array(store.readout_method)
    if store.render_config is not None:
        data["render_config"] = np.array(store.render_config)

    return OmniMedVQACache(
        data=data,
        source_readouts=str(readout_path),
        source_metadata=str(metadata_path),
        source_blank_readouts=str(blank_path),
    )

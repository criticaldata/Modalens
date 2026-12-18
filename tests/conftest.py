"""Real-data test fixtures. MODALENS is validated on real artifacts only, no synthetic.

Point these environment variables at real files produced on the GPU box to run the
integration tests; without them the tests skip (they never fabricate data):

    MODALENS_MANIFEST   a real .csv/.jsonl case manifest (MIMIC-CXR / ProbMed / VQA-RAD)
    MODALENS_READOUTS   a real .npz with per-case 'concordant'/'discordant' tuned-lens
                        readouts (n_cases, n_layers, n_classes) and 'case_ids'
    MODALENS_ABSTENTION a real .npz with 'confidence' and 'correct' arrays
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def _require(var: str) -> Path:
    v = os.environ.get(var)
    if not v or not Path(v).exists():
        pytest.skip(f"set {var} to a real file to run this test (no synthetic data is used)")
    return Path(v)


@pytest.fixture
def real_manifest() -> Path:
    return _require("MODALENS_MANIFEST")


@pytest.fixture
def real_readouts() -> Path:
    return _require("MODALENS_READOUTS")


@pytest.fixture
def real_abstention() -> Path:
    return _require("MODALENS_ABSTENTION")

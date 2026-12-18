"""One-sample, per-dataset smoke tests. Each owner runs their own; skips without data.

Build a tiny real manifest for your dataset (even 1 row) and point the env var at it, then:

    MODALENS_MIMIC_CXR_MANIFEST=/path/to/mimic_1row.csv  pytest tests/test_dataset_smoke.py -k mimic

Green means your ingest output is pipeline-compatible: it loads into the shared Case schema
and actually produces a concordant/discordant pair. Pairing needs a swap image, so the
manifest must have at least two rows with distinct image ids (a one-row manifest cannot
pair and is not a valid smoke). No synthetic data; the test skips when the manifest is absent.

Env var per dataset:  MODALENS_<NAME>_MANIFEST  (NAME = dataset name upper, - -> _)
Full offline chain (trajectory+probe+eval) on a real readout store:
    MODALENS_SMOKE_READOUTS=/path/to/store.npz
"""

from __future__ import annotations

import os

import pytest

from modalens.data import load_cases
from modalens.datasets import REGISTRY
from modalens.pairing import build_pairs
from modalens.schema import Condition


def _env_for(name: str) -> str:
    return "MODALENS_" + name.upper().replace("-", "_") + "_MANIFEST"


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_dataset_manifest_is_pipeline_compatible(name):
    var = _env_for(name)
    path = os.environ.get(var)
    if not path or not os.path.exists(path):
        pytest.skip(f"set {var} to a real (>=1 row) {name} manifest to run this owner's smoke")
    cases = load_cases(path)
    # pairing needs a swap candidate, so a valid smoke manifest has >=2 distinct images
    distinct_images = {c.image_id for c in cases}
    if len(cases) < 2 or len(distinct_images) < 2:
        pytest.skip(
            f"{var} must point to a manifest with >=2 rows and >=2 distinct image ids to "
            f"exercise pairing (got {len(cases)} rows, {len(distinct_images)} distinct images)"
        )
    pairs, report = build_pairs(cases, seed=0)
    assert report.n_cases == len(cases)
    # the point of the smoke: a real pair must actually be produced, not just parsed
    assert report.n_paired > 0, "no concordant/discordant pair was produced"
    assert len(pairs) == report.n_paired
    for p in pairs:
        assert p.image_for(Condition.CONCORDANT) == p.concordant_image_id
        assert p.discordant_image_id != p.concordant_image_id  # a real swap


def test_offline_chain_trajectory_probe_eval_on_real_readouts():
    """Exercise trajectory -> commitment layer -> probe -> risk-coverage on a real
    ReadoutStore (skips without it). Needs residuals and >=2 cases to fit a probe."""
    path = os.environ.get("MODALENS_SMOKE_READOUTS")
    if not path or not os.path.exists(path):
        pytest.skip("set MODALENS_SMOKE_READOUTS to a real ReadoutStore .npz to run the full chain")
    import numpy as np

    from modalens.cache import ReadoutStore
    from modalens.eval import risk_coverage_curve
    from modalens.probe import fit_layer_probes
    from modalens.trajectory import analyze_case, trajectory_divergence

    store = ReadoutStore.load(path)
    assert store.concordant.ndim == 3  # (N, n_layers, n_answers)
    n = len(store.case_ids)

    # trajectory stage: divergence + commitment layer for every case
    for i in range(n):
        res = analyze_case(store.case_ids[i], store.concordant[i], store.discordant[i])
        assert res.n_layers == store.concordant.shape[1]
        div = trajectory_divergence(store.concordant[i], store.discordant[i])
        assert div.shape == (store.concordant.shape[1],)

    if store.all_layer_residual is None:
        pytest.skip("readout store has no residuals; probe/eval stages need MODALENS_SMOKE_READOUTS "
                    "produced with keep_residuals=True")
    assert store.all_layer_residual.shape[0] == n

    # probe stage (needs >=2 cases with both classes present)
    if n < 2:
        pytest.skip("probe stage needs >=2 cases in the readout store")
    labels = np.array([i % 2 for i in range(n)])
    probes = fit_layer_probes(store.all_layer_residual, labels, epochs=10)
    acc = probes.accuracy_curve(store.all_layer_residual, labels)
    assert acc.shape == (store.all_layer_residual.shape[1],)

    # eval stage: a risk-coverage curve consumes per-case confidences + correctness
    conf = np.linspace(0.0, 1.0, n)
    correct = labels.astype(bool)
    rc = risk_coverage_curve(conf, correct)
    assert 0.0 <= rc.aurc <= 1.0

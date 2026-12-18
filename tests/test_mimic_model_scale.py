"""Model-scale verdict logic (EXP-M56 #410).

The failure this pins is the one #342 actually hit: ``partition_commitment`` maps a
still-apart case to n_layers, so a mostly-still-apart pool pins the median at the ceiling in
ANY model. Two ceiling-pinned medians then "agree" for a structural reason, and reading that
as a shared computational stage is reading the mapping rather than the model.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "mimic_model_scale_commitment",
    Path(__file__).resolve().parents[1] / "scripts" / "mimic_model_scale_commitment.py")
scale = importlib.util.module_from_spec(_SPEC)
sys.modules["mimic_model_scale_commitment"] = scale
_SPEC.loader.exec_module(scale)


def _store(tmp_path: Path, name: str, case_ids: list[str], n_layers: int,
           reconverge_at: list[int | None]) -> str:
    """Store where case i reconverges at ``reconverge_at[i]``; None means still-apart."""
    n = len(case_ids)
    con = np.zeros((n, n_layers, 2), dtype=np.float32)
    dis = np.zeros((n, n_layers, 2), dtype=np.float32)
    for i, layer in enumerate(reconverge_at):
        for lay in range(n_layers):
            con[i, lay] = [0.9, 0.1]
            if lay == 0:
                dis[i, lay] = [0.9, 0.1]          # agree at layer 0, then diverge
            elif layer is not None and lay >= layer:
                dis[i, lay] = [0.9, 0.1]          # reconverged
            else:
                dis[i, lay] = [0.1, 0.9]          # still apart
    path = tmp_path / name
    np.savez(path, case_ids=np.array(case_ids, dtype=object),
             concordant=con, discordant=dis,
             answer_labels=np.array(["yes", "no"], dtype=object),
             model_name=np.array(name.replace(".npz", "")), model_revision=np.array("rev"))
    return str(path if str(path).endswith(".npz") else path.with_suffix(".npz"))


def _run(tmp_path, small, large):
    out = tmp_path / "o.json"
    old = sys.argv
    sys.argv = ["prog", "--small", small, "--large", large, "--out", str(out)]
    try:
        scale.main()
    finally:
        sys.argv = old
    return json.loads(out.read_text())


def test_mismatched_pools_refuse_rather_than_intersect(tmp_path):
    """An intersection would quietly redefine the cohort instead of surfacing the mismatch."""
    small = _store(tmp_path, "s.npz", ["a", "b"], 8, [2, 4])
    large = _store(tmp_path, "l.npz", ["a", "z"], 16, [4, 8])
    try:
        _run(tmp_path, small, large)
    except SystemExit as exc:
        assert "not the same pool" in str(exc)
    else:
        raise AssertionError("must refuse mismatched pools")


def test_saturated_median_is_reported_as_not_testable(tmp_path):
    """All cases still-apart pins both medians at the ceiling; must NOT read as agreement."""
    ids = [f"c{i}" for i in range(20)]
    small = _store(tmp_path, "s.npz", ids, 8, [None] * 20)
    large = _store(tmp_path, "l.npz", ids, 16, [None] * 20)
    result = _run(tmp_path, small, large)
    assert result["median_saturated_at_ceiling"], "saturation must be detected"
    assert "NOT TESTABLE" in result["verdict"]
    assert "CONSISTENT WITH" not in result["verdict"]


def test_saturated_verdict_does_not_claim_most_cases_diverge(tmp_path):
    """Regression for #416: a MINORITY still-apart is enough to saturate the median (it maps
    to n_layers by construction), so the verdict must not claim "most cases diverge and never
    reconverge" when most cases in fact never diverged at all. Built so still-apart cases are
    a clear minority (6 of 20) yet the saturated model's median still pins at the ceiling.
    """
    ids = [f"c{i}" for i in range(20)]
    # 14 never-diverged (reconverge_at=0, i.e. agree from layer 0), 6 still-apart -> median
    # of 20 values sorted: still-apart cases map to n_layers=8, which is >= the 11th value,
    # so the median lands at 8 (saturated) even though never-diverged is the majority.
    reconverge_at = [0] * 14 + [None] * 6
    small = _store(tmp_path, "s.npz", ids, 8, reconverge_at)
    large = _store(tmp_path, "l.npz", ids, 16, reconverge_at)
    result = _run(tmp_path, small, large)
    assert result["median_saturated_at_ceiling"]
    assert "most cases diverge and never reconverge" not in result["verdict"]
    assert "most cases never diverge at all" in result["verdict"]
    assert "14/20 never-diverged" in result["verdict"]
    assert "6 still-apart vs 0 reconverged" in result["verdict"]


def test_matching_unsaturated_depths_decide_nothing(tmp_path):
    """Overlapping MARGINAL intervals are not a test of the difference between them.

    This test previously pinned the opposite: that this branch may read as "CONSISTENT WITH a
    shared stage" and as a "WELL-POWERED non-rejection". @maximinl's #416 review is right that
    neither is supported by what the driver computes, since it produces no paired difference
    interval and no minimum detectable effect. It is the same defect @duckyquang corrected in
    wilson_ci's docstring on #446: two overlapping intervals do not test a difference. The old
    assertions are rewritten to the new contract rather than deleted, so the reason the wording
    changed stays legible here.
    """
    ids = [f"c{i}" for i in range(20)]
    # both reconverge halfway through their own depth -> same relative depth, not saturated
    small = _store(tmp_path, "s.npz", ids, 8, [4] * 20)
    large = _store(tmp_path, "l.npz", ids, 16, [8] * 20)
    result = _run(tmp_path, small, large)
    assert not result["median_saturated_at_ceiling"]
    assert result["cis_overlap"]
    assert "NOT DECIDED" in result["verdict"]
    assert "MARGINAL" in result["verdict"]
    assert "minimum detectable effect" in result["verdict"]
    # the two claims the review struck must not come back
    assert "CONSISTENT WITH" not in result["verdict"]
    assert "WELL-POWERED" not in result["verdict"]

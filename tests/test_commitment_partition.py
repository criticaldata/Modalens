"""Tests for the library-level commitment partition (modalens.trajectory).

These guard the trap that four separate drivers hit independently: `commitment_layer` returns
0 for a case whose trajectories never diverged, meaning "the image never mattered at any
depth", and because 0 is a finite int neither `is not None` nor `np.isfinite` removes it. The
tests below assert on `partition_commitment` and on `commitment_sensitivity`, which is the
library function that carried the same bug.

The intent is that no future driver has to rediscover this: it filters correctly by calling
the helper, and if the helper regresses these fail rather than a headline silently moving.
"""

from __future__ import annotations

import numpy as np

from modalens.eval import commitment_sensitivity, earlier_commitment_test
from modalens.trajectory import analyze_case, commitment_layer, partition_commitment


def _logits(pattern: list[tuple[float, float]]) -> np.ndarray:
    return np.array(pattern, dtype=float)


FLAT = _logits([(2.0, 0.0)] * 5)                                                   # never diverges
RECONVERGED = _logits([(2.0, 0.0), (0.0, 2.0), (0.0, 2.0), (2.0, 0.0), (2.0, 0.0)])  # commits at 3
STILL_APART = _logits([(2.0, 0.0), (2.0, 0.0), (0.0, 2.0), (0.0, 2.0), (0.0, 2.0)])  # never converges


def test_commitment_layer_returns_zero_for_a_never_diverged_case():
    """Pins the sharp edge itself, so the sentinel value cannot change unnoticed."""
    div = np.zeros(5)
    assert commitment_layer(div, threshold=0.05) == 0
    assert commitment_layer(div, threshold=0.05) is not None  # the guard that does NOT work
    assert np.isfinite(commitment_layer(div, threshold=0.05))  # the other guard that does not work


def test_never_diverged_flag_separates_zero_from_a_real_layer_zero():
    never = analyze_case("never", FLAT, FLAT, threshold=0.05)
    real = analyze_case("real", FLAT, RECONVERGED, threshold=0.05)

    assert never.commitment_layer == 0 and never.never_diverged is True
    assert real.commitment_layer == 3 and real.never_diverged is False


def test_partition_splits_three_ways_and_medians_only_real_depths():
    traj = [
        analyze_case("never", FLAT, FLAT, threshold=0.05),
        analyze_case("recon", FLAT, RECONVERGED, threshold=0.05),
        analyze_case("apart", FLAT, STILL_APART, threshold=0.05),
    ]
    part = partition_commitment(traj)

    assert part.never_diverged == ["never"]
    assert part.reconverged == ["recon"]
    assert part.still_apart == ["apart"]
    # reconverged contributes 3, still-apart enters at n_layers=5, never-diverged contributes nothing
    assert sorted(part.layers.tolist()) == [3.0, 5.0]
    assert part.median == 4.0
    assert part.never_diverged_rate == 1 / 3


def test_partition_median_survives_a_never_diverged_majority():
    """The real MIMIC shape: ~62% never diverge. The naive median would collapse to 0."""
    traj = [analyze_case(f"n{i}", FLAT, FLAT, threshold=0.05) for i in range(6)]
    traj.append(analyze_case("recon", FLAT, RECONVERGED, threshold=0.05))
    part = partition_commitment(traj)

    assert part.median == 3.0
    assert part.never_diverged_rate == 6 / 7
    # what the contaminated computation would have produced instead:
    naive = [t.commitment_layer for t in traj if t.commitment_layer is not None]
    assert float(np.median(naive)) == 0.0


def test_partition_of_all_never_diverged_reports_none_rather_than_zero():
    """No case has a real commitment depth, so the honest answer is None, not 0."""
    part = partition_commitment([analyze_case(f"n{i}", FLAT, FLAT) for i in range(3)])

    assert part.median is None
    assert part.never_diverged_rate == 1.0
    assert part.layers.size == 0


def test_partition_counts_each_trajectory_once_when_case_ids_repeat():
    """A repeated case_id must not multiply the still-apart contribution.

    The still-apart mapping used to be collected by testing `case_id in set(apart)` over the
    whole input, so a store with the same id twice (one still-apart, one reconverged) credited
    n_layers once per matching trajectory. Every store checked has unique ids, so this never
    fired on real data, but the helper is now shared by four drivers and must not depend on it.
    """
    traj = [
        analyze_case("dup", FLAT, STILL_APART, threshold=0.05),
        analyze_case("dup", FLAT, RECONVERGED, threshold=0.05),
    ]
    part = partition_commitment(traj)

    assert part.still_apart == ["dup"] and part.reconverged == ["dup"]
    assert sorted(part.layers.tolist()) == [3.0, 5.0]  # one depth per trajectory, not three
    assert part.median == 4.0


def test_commitment_sensitivity_excludes_never_diverged_from_both_medians():
    """The library bug: never-diverged zeros used to enter both group medians.

    One image-ignoring case that genuinely commits at layer 3, one grounded case still apart at
    the output, and four cases that never diverge. The ignoring median must be 3, not 0.
    """
    concordant = [FLAT] * 6
    discordant = [RECONVERGED, STILL_APART] + [FLAT] * 4
    ignoring = [True, False, True, True, True, True]

    cells = commitment_sensitivity(
        concordant, discordant, ignoring, thresholds=(0.05,), metrics=("tv",)
    )

    assert len(cells) == 1
    cell = cells[0]
    assert cell.n_ignoring == 1 and cell.median_ignoring == 3.0
    assert cell.n_grounded == 0 and cell.median_grounded is None


def _run_analyze_commitment(tmp_path, concordant, discordant, ignoring_ids):
    """Run scripts/analyze_commitment.py end to end on a store and return its summary."""
    import json
    import subprocess
    import sys

    from modalens.cache import ReadoutStore

    store = ReadoutStore(
        case_ids=list(ignoring_ids),
        concordant=np.stack(concordant),
        discordant=np.stack(discordant),
        answer_labels=["yes", "no"],
        readout_method="logit_lens",
        model_name="test/model",
        model_revision="deadbeef",
        prompt_version="test-v1",
    )
    store_path = store.save(tmp_path / "store.npz")
    out_dir = tmp_path / "run"
    subprocess.run(
        [sys.executable, "scripts/analyze_commitment.py", "--store", str(store_path),
         "--out-dir", str(out_dir), "--run-id", "test", "--threshold", "0.05"],
        check=True, capture_output=True,
    )
    return json.loads((out_dir / "metrics" / "summary.json").read_text())


def test_analyze_commitment_script_excludes_never_diverged_from_its_medians(tmp_path):
    """The driver-level half of the same trap, on the script that produced the MIMIC runs.

    Six never-diverged cases and three that genuinely commit at layer 3. Every one is
    image-ignoring (a case whose trajectories never separate cannot flip its answer). The
    reported median must be the real depth 3.0, not the sentinel-dragged 0.0.
    """
    concordant = [FLAT] * 9
    discordant = [FLAT] * 6 + [RECONVERGED] * 3
    ids = [f"c{i}" for i in range(9)]

    summary = _run_analyze_commitment(tmp_path, concordant, discordant, ids)

    assert summary["n_never_diverged"] == 6
    assert summary["never_diverged_rate"] == 6 / 9
    assert summary["median_commitment_layer_all"] == 3.0
    assert summary["median_commitment_layer_ignoring"] == 3.0
    assert summary["n_committed_to_text"] == 3
    # the threshold sweep has to make the same split, or the guard contradicts the headline
    assert summary["threshold_sweep_M92"]["0.05"]["median_commitment_layer"] == 3.0
    assert summary["threshold_sweep_M92"]["0.05"]["n_never_diverged"] == 6


def test_analyze_commitment_ev01_is_not_driven_by_never_diverged_sentinels(tmp_path):
    """EV-01 must be tested over real commitment depths only.

    Never-diverged cases are image-ignoring by construction (trajectories that never separate
    cannot produce a flipped final answer), so counting their layer-0 sentinel as a depth
    stuffs the ignoring arm with zeros and manufactures the "commits earlier" direction the
    test is asking about. Six never-diverged, two committing at layer 3, two grounded and still
    apart at the output. The test must see 2 against 2, not 8 against 2, and must report
    exactly the statistic computed on those real depths.
    """
    concordant = [FLAT] * 10
    discordant = [FLAT] * 6 + [RECONVERGED] * 2 + [STILL_APART] * 2
    ids = [f"c{i}" for i in range(10)]

    summary = _run_analyze_commitment(tmp_path, concordant, discordant, ids)

    ev01 = summary["earlier_commitment_test"]
    assert ev01["n_ignoring"] == 2 and ev01["n_grounded"] == 2
    # the six sentinels are excluded, so the statistic is the one over real depths: the two
    # reconverged cases at layer 3 against the two still-apart cases entering at n_layers 5.
    expected = earlier_commitment_test(np.array([3.0, 3.0]), np.array([5.0, 5.0]))
    assert ev01["u"] == expected.u
    assert ev01["p_less"] == expected.p_less


def test_section_ablation_summarizer_excludes_never_diverged_from_its_medians(tmp_path):
    """Same trap, third driver (#241 rollout): the EXP-M24 section-ablation summarizer.

    Six never-diverged, two committing at layer 3, one still apart at the output. The
    median must be over {3, 3, 5(=n_layers)} = 3.0 with the sentinels reported as a rate,
    not the sentinel-dragged 0.0 the bare `is not None` filter produced.
    """
    import json
    import subprocess
    import sys

    from modalens.cache import ReadoutStore

    concordant = [FLAT] * 9
    discordant = [FLAT] * 6 + [RECONVERGED] * 2 + [STILL_APART]
    stores_dir = tmp_path / "stores"
    stores_dir.mkdir()
    for variant in ("findings_only", "impression_only", "both_sections"):
        ReadoutStore(
            case_ids=[f"c{i}" for i in range(9)],
            concordant=np.stack(concordant),
            discordant=np.stack(discordant),
            answer_labels=["yes", "no"],
            readout_method="logit_lens",
            model_name="test/model",
            model_revision="deadbeef",
            prompt_version="test-v1",
        ).save(stores_dir / f"{variant}.npz")

    out = tmp_path / "summary.json"
    subprocess.run(
        [sys.executable, "scripts/summarize_mimic_section_ablation.py",
         "--stores-dir", str(stores_dir), "--out", str(out)],
        check=True, capture_output=True,
    )
    summary = json.loads(out.read_text())

    for variant in ("findings_only", "impression_only", "both_sections"):
        agg = summary["per_variant"][variant]
        assert agg["median_commitment_layer"] == 3.0
        assert agg["n_never_diverged"] == 6
        assert agg["never_diverged_rate"] == 6 / 9

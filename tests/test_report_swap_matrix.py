"""Unit tests for the #265 matrix combiner.

The four cells run as four separate SLURM array tasks, so the driver's own invariant checks never
fire on a real run: each task only ever holds one cell. That makes this combiner the ONLY place
where the matrix is actually checked for being a matrix, which is why its failure modes are pinned
here rather than trusted.

The failure that matters most is the quiet one: a matrix where every invariant passes because no
manipulation was applied at all. That reads as a perfect result and a clean null.

No real report text or dicom ids: PHI. All provenance here is fake hashes.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from combine_report_swap_symmetry import (  # noqa: E402
    CELLS,
    cluster_ci,
    paired_gap_ci,
    patient_of,
)

REPO = Path(__file__).resolve().parent.parent
COMBINER = REPO / "scripts" / "combine_report_swap_symmetry.py"


def _pairs(n_patients: int = 6, per_patient: int = 3) -> list[dict]:
    out = []
    for i in range(n_patients):
        subject = f"p1000{i:03d}"
        for k in range(per_patient):
            out.append({
                "case_id": f"{subject}_c{k}",
                "report": f"report {subject} {k}",
                "concordant_image_id": f"/files/p10/{subject}/s{k}/{subject}_{k}.jpg",
                "discordant_image_id": f"/files/p10/{subject}/s{k}/{subject}_{k}b.jpg",
                "swap_source": "same_patient",
                "question": "Is there a pneumothorax?",
                "answer": "yes" if k % 2 == 0 else "no",
                "discordant_answer": "no" if k % 2 == 0 else "yes",
            })
    return out


def _cell_file(
    tmp_path: Path,
    cell: str,
    pairs: list[dict],
    preds: dict[str, str],
    image_keys: list[str],
    report_keys: list[str],
    seed: int = 0,
) -> Path:
    path = tmp_path / f"{cell}.json"
    path.write_text(json.dumps({
        "issue": "#265",
        "model": "google/medgemma-27b-it",
        "revision": "deadbeef",
        "pairs_sha256": "cohort-hash",
        "seed": seed,
        "per_cell": {
            cell: {
                "cell": cell,
                "image_source": "own" if cell.startswith("own") else "swapped",
                "report_source": "own" if cell.endswith("own") else "swapped",
                "n_cases": len(pairs),
                "predictions": preds,
                "image_key": image_keys,
                "report_key": report_keys,
            }
        },
    }))
    return path


def _matrix(tmp_path: Path, **overrides):
    """A well-formed 2x2: images differ by row, reports differ by column."""
    pairs = _pairs()
    pairs_path = tmp_path / "pairs.json"
    pairs_path.write_text(json.dumps(pairs))
    own_img = [f"img-own-{i}" for i in range(len(pairs))]
    swp_img = [f"img-swp-{i}" for i in range(len(pairs))]
    own_rep = [f"rep-own-{i}" for i in range(len(pairs))]
    swp_rep = [f"rep-swp-{i}" for i in range(len(pairs))]
    keys = {
        "own_own": (own_img, own_rep),
        "own_swapped": (own_img, swp_rep),
        "swapped_own": (swp_img, own_rep),
        "swapped_swapped": (swp_img, swp_rep),
    }
    keys.update(overrides.pop("keys", {}))
    # own_own mostly right; the swapped-report cells lose more than the swapped-image cell, which
    # is the text-dominant shape the experiment is looking for.
    hit_frac = {"own_own": 1.0, "own_swapped": 0.3, "swapped_own": 0.9, "swapped_swapped": 0.25}
    files = []
    for cell in CELLS:
        frac = hit_frac[cell]
        preds = {}
        for j, p in enumerate(pairs):
            right = j < int(frac * len(pairs))
            preds[p["case_id"]] = p["answer"] if right else ("no" if p["answer"] == "yes" else "yes")
        img, rep = keys[cell]
        files.append(_cell_file(tmp_path, cell, pairs, preds, img, rep,
                                seed=overrides.get("seeds", {}).get(cell, 0)))
    return pairs_path, files


def _run(pairs_path: Path, files: list[Path], out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(COMBINER), "--pairs", str(pairs_path), "--out", str(out),
         "--n-boot", "200", "--inputs", *[str(f) for f in files]],
        capture_output=True, text=True, cwd=str(REPO),
    )


def test_patient_comes_from_the_image_path_not_the_case_id():
    """case_id in the real pair files is a dicom id, so grouping on it gives 3199 singleton
    clusters instead of 293 patients and collapses the clustered bootstrap into a case-level one."""
    synth_pat = "p" + f"{10_000_005}"
    synth_stu = "s" + f"{50_000_022}"
    assert patient_of(f"/data/files/p10/{synth_pat}/{synth_stu}/687754ce.jpg", "fb") == synth_pat
    assert patient_of("no-subject-here.jpg", "fallback") == "fallback"


def test_a_well_formed_matrix_produces_an_asymmetry_and_a_floor(tmp_path):
    pairs_path, files = _matrix(tmp_path)
    out = tmp_path / "combined.json"

    proc = _run(pairs_path, files, out)

    assert proc.returncode == 0, proc.stderr
    result = json.loads(out.read_text())
    assert set(result["per_cell"]) == set(CELLS)
    assert all(inv["holds"] for inv in result["invariants"])
    # Report swap cost > image swap cost, so the asymmetry is positive.
    assert result["asymmetry"]["report_cost_minus_image_cost"] > 0
    assert len(result["pairwise_gaps"]) == 6
    assert result["headroom"]["headroom"] > 0


def test_an_incomplete_matrix_is_refused(tmp_path):
    """Three cells cannot give the asymmetry, and a partial matrix quoted as a result would be
    read as if the missing cell had been run."""
    pairs_path, files = _matrix(tmp_path)
    out = tmp_path / "combined.json"

    proc = _run(pairs_path, files[:3], out)

    assert proc.returncode != 0
    assert "incomplete matrix" in proc.stdout + proc.stderr
    assert not out.exists()


def test_a_broken_within_row_image_invariant_is_refused(tmp_path):
    """If the two own-image cells did not see the same images, a difference between them could be
    an image difference rather than the report swap the cell names claim."""
    pairs = _pairs()
    bad = [f"img-tampered-{i}" for i in range(len(pairs))]
    pairs_path, files = _matrix(tmp_path, keys={
        "own_swapped": (bad, [f"rep-swp-{i}" for i in range(len(pairs))]),
    })
    out = tmp_path / "combined.json"

    proc = _run(pairs_path, files, out)

    assert proc.returncode != 0
    assert "INVARIANT VIOLATED" in proc.stdout + proc.stderr
    assert "own-image row" in proc.stdout + proc.stderr
    assert not out.exists()


def test_a_broken_within_column_report_invariant_is_refused(tmp_path):
    pairs = _pairs()
    pairs_path, files = _matrix(tmp_path, keys={
        "swapped_own": ([f"img-swp-{i}" for i in range(len(pairs))],
                        [f"rep-tampered-{i}" for i in range(len(pairs))]),
    })
    out = tmp_path / "combined.json"

    proc = _run(pairs_path, files, out)

    assert proc.returncode != 0
    assert "own-report column" in proc.stdout + proc.stderr


def test_a_matrix_where_no_image_swap_was_applied_is_refused(tmp_path):
    """THE QUIET FAILURE. Every invariant passes, all four cells are present, the accuracies look
    plausible, and yet the two rows carry identical images so every row contrast is a null by
    construction. Without this check that reads as a clean no-image-effect result."""
    pairs = _pairs()
    own_img = [f"img-own-{i}" for i in range(len(pairs))]
    pairs_path, files = _matrix(tmp_path, keys={
        "swapped_own": (own_img, [f"rep-own-{i}" for i in range(len(pairs))]),
        "swapped_swapped": (own_img, [f"rep-swp-{i}" for i in range(len(pairs))]),
    })
    out = tmp_path / "combined.json"

    proc = _run(pairs_path, files, out)

    assert proc.returncode != 0
    assert "no image swap was applied" in proc.stdout + proc.stderr


def test_a_matrix_where_no_report_swap_was_applied_is_refused(tmp_path):
    pairs = _pairs()
    own_rep = [f"rep-own-{i}" for i in range(len(pairs))]
    pairs_path, files = _matrix(tmp_path, keys={
        "own_swapped": ([f"img-own-{i}" for i in range(len(pairs))], own_rep),
        "swapped_swapped": ([f"img-swp-{i}" for i in range(len(pairs))], own_rep),
    })
    out = tmp_path / "combined.json"

    proc = _run(pairs_path, files, out)

    assert proc.returncode != 0
    assert "no report swap was applied" in proc.stdout + proc.stderr


def test_cells_run_under_different_donor_seeds_are_refused(tmp_path):
    """The donor assignment is a function of the seed, so mismatched seeds mean the swapped-report
    column holds different reports cell to cell and the column invariant means nothing."""
    pairs_path, files = _matrix(tmp_path, seeds={"swapped_swapped": 7})
    out = tmp_path / "combined.json"

    proc = _run(pairs_path, files, out)

    assert proc.returncode != 0
    assert "seed" in proc.stdout + proc.stderr


def test_the_same_cell_submitted_twice_is_refused(tmp_path):
    """A rerun left in the input glob would average two decodes of one cell and leave another
    missing, while the file count still looks like four."""
    pairs_path, files = _matrix(tmp_path)
    out = tmp_path / "combined.json"

    proc = _run(pairs_path, [files[0], files[0], files[1], files[2]], out)

    assert proc.returncode != 0
    assert "more than one input file" in proc.stdout + proc.stderr


def test_a_cell_that_scored_a_different_cohort_is_refused(tmp_path):
    pairs_path, files = _matrix(tmp_path)
    blob = json.loads(files[1].read_text())
    cell = next(iter(blob["per_cell"]))
    preds = blob["per_cell"][cell]["predictions"]
    preds.pop(next(iter(preds)))
    files[1].write_text(json.dumps(blob))
    out = tmp_path / "combined.json"

    proc = _run(pairs_path, files, out)

    assert proc.returncode != 0
    assert "different case set" in proc.stdout + proc.stderr


def test_the_paired_gap_resamples_the_same_patients_for_both_cells():
    """A gap on one identical cohort is paired. Bootstrapping the arms independently widens the
    interval and can hide a real difference behind a spuriously wide band."""
    a = {f"p{i}": [1.0, 1.0] for i in range(40)}
    b = {f"p{i}": [0.0, 0.0] for i in range(40)}

    paired = paired_gap_ci(a, b, n_boot=500, seed=0)

    assert paired["gap"] == pytest.approx(1.0)
    # A constant difference of exactly 1.0 has zero bootstrap variance when paired.
    assert paired["gap_ci95"][0] == pytest.approx(1.0)
    assert paired["gap_ci95"][1] == pytest.approx(1.0)
    assert paired["excludes_zero"]


def test_the_cluster_bootstrap_resamples_patients_not_cases():
    """One patient with many cases must be able to leave the resample entirely, which is what
    makes the interval wider than a case-level bootstrap would give."""
    hits = {"p1": [1.0] * 50, "p2": [0.0] * 50}

    point, ci = cluster_ci(hits, n_boot=1000, seed=0)

    assert point == pytest.approx(0.5)
    # If either patient is drawn twice the mean is 1.0 or 0.0, so the interval spans the extremes.
    assert ci[0] == pytest.approx(0.0)
    assert ci[1] == pytest.approx(1.0)


def test_an_empty_hit_table_does_not_crash_the_cluster_bootstrap():
    point, ci = cluster_ci({}, n_boot=10, seed=0)

    assert point is None
    assert all(v != v for v in ci)  # nan

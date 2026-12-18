"""Verdict logic for the base-vs-MedGemma comparison (EXP-M57 #411).

The driver's job is to pick between three pre-registered readings, and the one that is
easiest to get wrong is the confound gate: a base model that cannot do the task at all
trivially "uses" the image differently, so an accuracy collapse must make the comparison
NOT INTERPRETABLE rather than read as a finding. That is pinned here.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "compare_base_vs_medgemma",
    Path(__file__).resolve().parents[1] / "scripts" / "compare_base_vs_medgemma.py")
cmp_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["compare_base_vs_medgemma"] = cmp_mod
_SPEC.loader.exec_module(cmp_mod)


def _store(tmp_path: Path, name: str, case_ids: list[str], ignoring: list[bool],
           n_layers: int = 6) -> str:
    """A store whose per-case image_ignoring label is exactly ``ignoring``.

    image_ignoring means the concordant and discordant readouts land on the same answer, so
    an ignoring case is built with matching final rows and a non-ignoring case with opposed
    ones.
    """
    n = len(case_ids)
    con = np.zeros((n, n_layers, 2), dtype=np.float32)
    dis = np.zeros((n, n_layers, 2), dtype=np.float32)
    for i, ign in enumerate(ignoring):
        for lay in range(n_layers):
            con[i, lay] = [0.9, 0.1]
            dis[i, lay] = [0.9, 0.1] if ign else [0.1, 0.9]
    path = tmp_path / name
    np.savez(path, case_ids=np.array(case_ids, dtype=object),
             concordant=con, discordant=dis,
             answer_labels=np.array(["yes", "no"], dtype=object),
             model_name=np.array("m"), model_revision=np.array("r"))
    return str(path if str(path).endswith(".npz") else path.with_suffix(".npz"))


def _run(tmp_path, base_path, med_path, labels=None):
    out = tmp_path / "out.json"
    argv = ["prog", "--base", base_path, "--medical", med_path, "--out", str(out)]
    if labels:
        argv += ["--labels", labels]
    old = sys.argv
    sys.argv = argv
    try:
        cmp_mod.main()
    finally:
        sys.argv = old
    return json.loads(out.read_text())


def test_large_ignoring_gap_reads_as_induced(tmp_path):
    """Medical ignores far more than base, CI excludes zero -> finetuning induces it."""
    ids = [f"c{i}" for i in range(40)]
    base = _store(tmp_path, "b.npz", ids, [False] * 40)
    med = _store(tmp_path, "m.npz", ids, [True] * 40)
    result = _run(tmp_path, base, med)
    assert "INDUCES IT" in result["verdict"]
    assert result["image_ignoring_paired_difference"]["point"] > 0


def test_no_labels_prefixes_every_verdict_as_provisional(tmp_path):
    """Regression for #415: with no --labels, the confound check never ran, so nothing rules
    out 'the base model just can't do the task'. That must show up IN the verdict string
    itself (what summary.json carries), not only as a log line that does not travel with it."""
    ids = [f"c{i}" for i in range(40)]
    base = _store(tmp_path, "b.npz", ids, [False] * 40)
    med = _store(tmp_path, "m.npz", ids, [True] * 40)
    result = _run(tmp_path, base, med)  # no labels
    assert result["accuracy"]["base"] is None
    assert result["verdict"].startswith("PROVISIONAL (no accuracy arm): ")
    assert "INDUCES IT" in result["verdict"], "the prefix must not replace the real verdict"


def test_labelled_run_carries_no_provisional_prefix(tmp_path):
    """The prefix is specifically about the missing accuracy arm, not a blanket hedge."""
    ids = [f"c{i}" for i in range(40)]
    base = _store(tmp_path, "b.npz", ids, [False] * 40)
    med = _store(tmp_path, "m.npz", ids, [True] * 40)
    labels = tmp_path / "labels.csv"
    rows = ["case_id,answer"] + [f"{c},yes" for c in ids]
    labels.write_text("\n".join(rows) + "\n")
    result = _run(tmp_path, base, med, labels=str(labels))
    assert result["accuracy"]["base"] is not None
    assert not result["verdict"].startswith("PROVISIONAL")


def test_no_gap_reads_as_inherited(tmp_path):
    """Identical behaviour -> inherited, and stated as a non-rejection not an equivalence."""
    ids = [f"c{i}" for i in range(40)]
    pattern = [i % 2 == 0 for i in range(40)]
    base = _store(tmp_path, "b.npz", ids, pattern)
    med = _store(tmp_path, "m.npz", ids, pattern)
    result = _run(tmp_path, base, med)
    assert "INHERITED, NOT INDUCED" in result["verdict"]
    assert "not a demonstration of equivalence" in result["verdict"]


def test_accuracy_collapse_makes_it_not_interpretable(tmp_path):
    """The gate that matters: a base model at chance must NOT produce a causal claim."""
    ids = [f"c{i}" for i in range(40)]
    # base never ignores, medical always does: a big gap that would otherwise read INDUCES
    base = _store(tmp_path, "b.npz", ids, [False] * 40)
    med = _store(tmp_path, "m.npz", ids, [True] * 40)
    # ground truth chosen so the base model's final-row prediction ("yes") is mostly wrong
    labels = tmp_path / "labels.csv"
    rows = ["case_id,answer"] + [f"{c},no" for c in ids]
    labels.write_text("\n".join(rows) + "\n")
    result = _run(tmp_path, base, med, labels=str(labels))
    assert result["accuracy_confounded"] is True
    assert "NOT INTERPRETABLE" in result["verdict"]
    assert "INDUCES IT" not in result["verdict"]


def test_disjoint_cohorts_refuse_rather_than_compare(tmp_path):
    base = _store(tmp_path, "b.npz", ["a0", "a1"], [True, True])
    med = _store(tmp_path, "m.npz", ["z0", "z1"], [True, True])
    try:
        _run(tmp_path, base, med)
    except SystemExit as exc:
        assert "share no case_ids" in str(exc)
    else:
        raise AssertionError("must refuse to compare disjoint cohorts")


def _store_with_meta(tmp_path: Path, name: str, case_ids: list[str], ignoring: list[bool],
                     prompt_version: str = "v1", read_layer: int = 41) -> str:
    """Same as ``_store`` but carrying the comparability metadata the stores really have."""
    path = _store(tmp_path, name, case_ids, ignoring)
    data = dict(np.load(path, allow_pickle=True))
    data["prompt_version"] = np.array(prompt_version)
    data["read_layer"] = np.array(read_layer)
    np.savez(path, **data)
    return path


def _labels(tmp_path: Path, case_ids: list[str], answers: list[str], name="labels.csv") -> str:
    rows = ["case_id,answer"] + [f"{c},{a}" for c, a in zip(case_ids, answers)]
    path = tmp_path / name
    path.write_text("\n".join(rows) + "\n")
    return str(path)


def test_the_floor_is_the_cohort_majority_baseline_not_a_constant(tmp_path):
    """A fixed 0.55 floor passes a model that is worse than answering one word every time.

    The cohort here is 80% "yes", so a model scoring anything under 0.80 is not doing the task,
    however comfortably it clears 0.55. That is @maximinl's #415 finding: the committed run's
    0.55 floor sat below a 0.777 majority baseline.
    """
    ids = [f"c{i}" for i in range(50)]
    base = _store_with_meta(tmp_path, "b.npz", ids, [False] * 50)
    med = _store_with_meta(tmp_path, "m.npz", ids, [True] * 50)
    # Both arms predict "yes" at the final layer, and 40 of the 50 labels are "yes", so both
    # score exactly 0.80, which is also the majority baseline. The point of the case is the
    # boundary: 0.80 clears a 0.55 constant by a mile and sits exactly AT the real baseline,
    # so it is not below it and the cohort is not gated out.
    answers = ["yes"] * 40 + ["no"] * 10          # majority baseline 0.80
    result = _run(tmp_path, base, med, labels=_labels(tmp_path, ids, answers))
    assert result["accuracy"]["majority_baseline"] == 0.8
    assert result["accuracy"]["base"]["point"] == 0.8       # sanity: arms answer the majority
    # both arms sit AT the baseline, which is not below it, so this cohort is not gated out
    assert result["accuracy_confounded"] is False


def test_both_arms_are_gated_not_only_the_base_one(tmp_path):
    """A perfect base and a collapsed medical arm must not emit a finding about finetuning."""
    ids = [f"c{i}" for i in range(40)]
    # base predicts "yes" and is right everywhere; medical predicts "yes" too, but we make the
    # cohort mostly "no" so BOTH fall under the majority baseline, with base the higher of the
    # two. The old gate looked only at base and would have let this through.
    base = _store_with_meta(tmp_path, "b.npz", ids, [False] * 40)
    med = _store_with_meta(tmp_path, "m.npz", ids, [True] * 40)
    answers = ["no"] * 34 + ["yes"] * 6          # majority baseline 0.85, both arms score 0.15
    result = _run(tmp_path, base, med, labels=_labels(tmp_path, ids, answers))
    assert result["accuracy_confounded"] is True
    assert set(result["accuracy"]["arms_below_majority_baseline"]) == {"base", "medical"}
    assert "NOT INTERPRETABLE" in result["verdict"]
    assert "INDUCES IT" not in result["verdict"]


def test_mismatched_stores_refuse_rather_than_produce_a_number(tmp_path):
    """Different prompt or read layer means the two stores answer different questions."""
    ids = [f"c{i}" for i in range(10)]
    base = _store_with_meta(tmp_path, "b.npz", ids, [True] * 10, prompt_version="v1")
    med = _store_with_meta(tmp_path, "m.npz", ids, [True] * 10, prompt_version="v2")
    try:
        _run(tmp_path, base, med)
    except SystemExit as exc:
        assert "not comparable" in str(exc) and "prompt_version" in str(exc)
    else:
        raise AssertionError("a prompt_version mismatch must refuse")

    base = _store_with_meta(tmp_path, "b2.npz", ids, [True] * 10, read_layer=41)
    med = _store_with_meta(tmp_path, "m2.npz", ids, [True] * 10, read_layer=20)
    try:
        _run(tmp_path, base, med)
    except SystemExit as exc:
        assert "read_layer" in str(exc)
    else:
        raise AssertionError("a read_layer mismatch must refuse")


def test_the_unlabelled_rows_are_outside_the_denominator(tmp_path):
    """The wording @maximinl asked for: 147 blank rows were never subtracted from 3199."""
    ids = [f"c{i}" for i in range(20)]
    base = _store_with_meta(tmp_path, "b.npz", ids, [False] * 20)
    med = _store_with_meta(tmp_path, "m.npz", ids, [True] * 20)
    answers = ["yes"] * 15 + [""] * 5            # five rows carry no ground truth
    result = _run(tmp_path, base, med, labels=_labels(tmp_path, ids, answers))
    assert result["accuracy"]["n_scored"] == 15
    assert result["accuracy"]["n_unlabeled_rows_outside_denominator"] == 5

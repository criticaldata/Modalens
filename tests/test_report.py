"""Pins for the results assembly (WR-01 #40, applying ST-01 #56).

Shape tests only, per CONTRIBUTING §3, plus one assertion against the real corpus that the
committed tables are not stale. No matplotlib: the tables and every test here run on numpy
alone, so CI installs no plotting stack.

The cases below are the ones that would silently corrupt a headline table: a p-value of
exactly 0 printed as 0, the same arm counted twice because it is committed in two files,
and a rate whose denominator does not match its numerator.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from modalens import report
from modalens.report import (
    AbstentionVerdict,
    P_UNDERFLOW_FLOOR,
    bh_family,
    dedupe_tests,
    find_primary_tests,
    format_p,
    rate_row,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "build_paper_results", ROOT / "scripts" / "build_paper_results.py")
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)

RUNRECORD_SPEC = importlib.util.spec_from_file_location(
    "runrecord", ROOT / "scripts" / "runrecord.py")
runrecord = importlib.util.module_from_spec(RUNRECORD_SPEC)
RUNRECORD_SPEC.loader.exec_module(runrecord)

SHA = "a" * 64


def signed_off_record() -> dict:
    """A schema-valid record that clears the release gate.

    The gate is exercised on the shape a real run.json has, not on a dict the schema would
    refuse: the `dataset.split` defect (a field the gate demanded and the schema forbade)
    hid behind exactly that gap.
    """
    return {
        "schema_version": 1,
        "run_id": "20260811T105315Z-mimic-nonlinear-direction-4cadae9c-seed0",
        "status": "completed",
        "task": "t",
        "started_at": "2026-08-11T06:53:15-04:00",
        "finished_at": None,
        "git_commit": "4cadae9c8781040e0844556599907f28a4c4b2cf",
        "command": ["python3", "x.py"],
        "model": {"name": "google/medgemma-27b-it", "revision": "2d3e00e"},
        "method": {"readout": "tuned_lens", "lens_checkpoint": None,
                   "lens_checkpoint_sha256": None, "prompt_version": "v1",
                   "answer_labels": ["yes", "no"]},
        "dataset": {"name": "mimic-cxr", "source": "s", "manifest_sha256": SHA,
                    "pairs_sha256": SHA, "n_cases": 1, "seed": 0, "split_policy": "p",
                    "split": "test"},
        "environment": {"hardware": "h", "gpu_ids": [0], "capture_file": "environment.txt",
                        "capture_sha256": SHA},
        "artifacts": [{"name": "a.json", "path": "a.json", "sha256": SHA, "size_bytes": 1,
                       "committed": True}],
        "metrics": {"confirmatory_eligibility": "validated"},
        "limitations": ["single seed"],
    }


def _payload(p, u=1.0, n_ign=10, n_gr=5):
    return {"metrics": {"earlier_commitment_test":
                        {"u": u, "p_less": p, "n_ignoring": n_ign, "n_grounded": n_gr}}}


def test_committed_tables_are_up_to_date():
    files = build.tracked_files()
    records = build.load_current_records(files)
    assert (build.PAPER / "RESULTS.md").read_text() == build.build_tables(records, files), (
        "results/paper/RESULTS.md is stale; run python scripts/build_paper_results.py")


def test_a_test_is_found_wherever_the_records_nest_it():
    """Three shapes in the corpus: under metrics, at a summary's top level, and under
    comparison.<arm>. All three have to be found or an arm silently leaves the family."""
    nested = {"comparison": {"earlier_commitment_test": {
        "logit_lens": {"p_less": 0.01, "n_ignoring": 1, "n_grounded": 1},
        "tuned_lens": {"p_less": 0.02, "n_ignoring": 1, "n_grounded": 1}}}}
    arms = {t.arm for t in find_primary_tests(nested, "d", "r")}
    assert arms == {"logit_lens", "tuned_lens"}
    assert find_primary_tests(_payload(0.01), "d", "r")[0].arm == "primary"


def test_an_undefined_test_is_not_a_result():
    """VQA-RAD has no grounded case at its headline cell, so p_less is null. Reading that
    as a number would put a fabricated row in the confirmatory family."""
    assert find_primary_tests({"p_less": None}, "d", "r") == []
    assert find_primary_tests({"p_less": True}, "d", "r") == []


def test_the_same_arm_committed_twice_is_counted_once():
    """Comparison records write their headline arm both at the top level and under
    comparison, and the model-scale record repeats the lens record's 27B arms. Correcting
    over the duplicates would inflate the family and weaken every adjusted p in it."""
    tests = find_primary_tests(_payload(0.01), "d", "r") * 2
    assert len(dedupe_tests(tests)) == 1


def test_the_named_arm_survives_deduplication():
    """A comparison record writes its headline arm twice: at the top level, where the path
    gives no arm and it reads as `primary`, and under comparison.<arm> where it is named.
    Keeping the first labels a 4B tuned-lens row `primary` and hides that it is a different
    model from the rows around it."""
    payload = {"earlier_commitment_test": {"u": 1.0, "p_less": 0.01,
                                           "n_ignoring": 10, "n_grounded": 5},
               "comparison": {"earlier_commitment_test": {
                   "4b_tuned_lens": {"u": 1.0, "p_less": 0.01,
                                     "n_ignoring": 10, "n_grounded": 5}}}}
    unique = dedupe_tests(find_primary_tests(payload, "d", "r"))
    assert [t.arm for t in unique] == ["4b_tuned_lens"]


def test_a_stored_zero_is_reported_as_a_bound_not_as_zero():
    """Several records store p_less as exactly 0.0, which is the normal approximation
    underflowing. Printing 0 claims certainty the test cannot express."""
    test = find_primary_tests(_payload(0.0), "d", "r")[0]
    assert test.underflowed
    assert test.p_reported == P_UNDERFLOW_FLOOR
    assert format_p(test.p_less, test.underflowed).startswith("<")
    assert format_p(0.03) == "0.0300"


def test_bh_adjusts_upward_and_orders_by_adjusted_p():
    tests = [find_primary_tests(_payload(p, u=float(i)), "d", f"r{i}")[0]
             for i, p in enumerate((0.01, 0.02, 0.5))]
    rows = bh_family(tests)
    assert [r.adjusted_p for r in rows] == sorted(r.adjusted_p for r in rows)
    assert all(row.adjusted_p >= row.test.p_less for row in rows)
    assert rows[-1].rejected is False


def test_an_underflowed_bh_adjusted_p_prints_as_a_bound_too():
    """BH only ever inflates a raw p away from the floor; a family of one leaves it
    exactly there. Printing 1.00e-16 in the p (BH) column claims precision the raw
    column right next to it already disclaims."""
    test = find_primary_tests(_payload(0.0), "d", "r")[0]
    rows = bh_family([test])
    table = build.table_primary(rows, [], set(), [])
    assert "1.00e-16" not in table
    assert table.count("< 1e-16") == 2


def test_bh_on_an_empty_family_is_empty_not_an_error():
    assert bh_family([]) == []


def test_a_rate_that_does_not_land_on_a_whole_case_is_refused():
    """The rate and the denominator come from different fields of the same record. When
    they disagree the honest output is nothing, not an interval around a fabricated count."""
    assert rate_row("d", "r", "flip", 0.5, 100).successes == 50
    assert rate_row("d", "r", "flip", 0.333, 100) is None
    assert rate_row("d", "r", "flip", 0.5, 0) is None


def test_a_wilson_interval_widens_as_n_falls():
    """The reason the column exists: 61.5% of 52 and 1.4% of 976 are not equally precise."""
    small = rate_row("d", "r", "flip", 32 / 52, 52).ci
    large = rate_row("d", "r", "flip", 14 / 976, 976).ci
    assert (small.high - small.low) > (large.high - large.low)


@pytest.mark.parametrize("trigger, holds", [(0.20, True), (0.30, False), (0.25, False)])
def test_the_secondary_hypothesis_needs_the_trigger_below_every_baseline(trigger, holds):
    """AURC is a risk, so lower is better and a tie is not a win."""
    verdict = AbstentionVerdict(dataset="d", trigger_aurc=trigger,
                                baselines={"max_softmax": 0.25, "entropy": 0.40})
    assert verdict.holds is holds
    assert verdict.best_baseline == ("max_softmax", 0.25)


def test_identical_baselines_are_merged_into_one_series():
    """max_softmax and confidence deferral agree to every digit on the MIMIC findings.
    Drawing both hides one line under another and implies two baselines were beaten."""
    curves = {"a": {"coverage": [0.0, 1.0], "risk": [1.0, 0.0], "aurc": 0.5},
              "b": {"coverage": [0.0, 1.0], "risk": [1.0, 0.0], "aurc": 0.5}}
    merged = build._merge_identical(curves)
    assert list(merged) == ["a"] and merged["a"]["aliases"] == ["b"]


def test_never_diverged_cases_are_excluded_from_the_depth_distribution(tmp_path):
    """commitment_layer 0 is the never-diverged sentinel, not a depth (#241). Plotting it
    raw reads as a third of cases committing before layer 1."""
    d = tmp_path / "mimic-cxr" / "run" / "metrics"
    d.mkdir(parents=True)
    (d / "per_case.json").write_text(
        '[{"commitment_layer": 0, "image_ignoring": true, "n_layers": 10},'
        ' {"commitment_layer": 5, "image_ignoring": true, "n_layers": 10},'
        ' {"commitment_layer": null, "image_ignoring": false, "n_layers": 10}]')
    records = [{"dir": d.parent, "dataset": "mimic-cxr", "run_id": "run", "record": {}}]

    out = build.commitment_distributions(records)["mimic-cxr"]
    assert out["never_diverged"] == 1
    assert out["ignoring"] == [0.5]
    assert out["grounded"] == [1.0]      # still apart enters at n_layers, per the partition


def test_a_rate_stored_rounded_is_still_reconciled():
    """Rates are committed to four decimals: 0.9512 is 3043/3199, not a mismatch. An exact
    integrality test silently drops four correctly-recorded rows."""
    row = rate_row("d", "r", "flip", 0.9512, 3199)
    assert row is not None and row.successes == 3043
    assert rate_row("d", "r", "flip", 0.9485, 427).successes == 405


def test_a_genuinely_mismatched_rate_and_denominator_is_still_refused():
    assert rate_row("d", "r", "flip", 0.333, 100) is None
    assert rate_row("d", "r", "flip", 0.5, 0) is None
    assert rate_row("d", "r", "flip", 0.5, True) is None


def test_a_hypothesis_with_no_baseline_is_untested_not_satisfied():
    """all() over an empty set is True, which would report the pre-registered comparison as
    holding on a record that commits no comparison at all."""
    verdict = AbstentionVerdict(dataset="d", trigger_aurc=0.3, baselines={})
    assert verdict.holds is False
    assert verdict.best_baseline is None and verdict.margin is None


def test_disjoint_runs_of_a_lane_are_pooled_and_subsets_are_not(tmp_path):
    """The fullN train/val/test records share no case, so they are one distribution split
    three ways; the n300 records are subsamples of those splits and must not count twice."""
    def write(name, ids):
        d = tmp_path / "mimic-cxr" / name / "metrics"
        d.mkdir(parents=True)
        (d / "per_case.json").write_text(json.dumps(
            [{"case_id": i, "commitment_layer": 5, "image_ignoring": i.endswith("a"),
              "n_layers": 10} for i in ids]))
        return {"dir": d.parent, "dataset": "mimic-cxr", "run_id": name, "record": {}}

    records = [write("big", ["1a", "2b", "3a"]),
               write("other", ["4a", "5b"]),
               write("subset", ["1a", "2b"])]
    out = build.commitment_distributions(records)["mimic-cxr"]
    assert sorted(out["runs"]) == ["big", "other"]
    assert len(out["ignoring"]) + len(out["grounded"]) == 5


def test_a_case_missing_its_causal_label_is_dropped_not_called_grounded(tmp_path):
    """Defaulting a missing label to grounded contaminates the rare group the figure
    compares, which is the small side of the only comparison it makes."""
    d = tmp_path / "mimic-cxr" / "run" / "metrics"
    d.mkdir(parents=True)
    (d / "per_case.json").write_text(json.dumps([
        {"case_id": "1", "commitment_layer": 5, "image_ignoring": True, "n_layers": 10},
        {"case_id": "2", "commitment_layer": 5, "image_ignoring": False, "n_layers": 10},
        {"case_id": "3", "commitment_layer": 5, "n_layers": 10},
    ]))
    records = [{"dir": d.parent, "dataset": "mimic-cxr", "run_id": "run", "record": {}}]
    out = build.commitment_distributions(records)["mimic-cxr"]
    assert len(out["ignoring"]) == 1 and len(out["grounded"]) == 1


def _case(ignoring: bool, layer, n_layers: int = 62, case_id: str = "c"):
    return {"case_id": case_id, "image_ignoring": ignoring,
            "commitment_layer": layer, "n_layers": n_layers}


def test_the_primary_test_is_recomputed_without_the_layer_zero_sentinels():
    """The contamination the whole table turns on. A never-diverged case has no commitment
    depth, and leaving it in the image-ignoring group at depth 0 is what made the MIMIC
    test split read p = 0.0012 where the partitioned cases give 0.051."""
    cases = ([_case(True, 0, case_id=f"n{i}") for i in range(20)]
             + [_case(True, 60, case_id=f"i{i}") for i in range(10)]
             + [_case(False, 55, case_id=f"g{i}") for i in range(10)])
    test = report.primary_test_from_cases("d", "run", "primary", cases)
    assert (test.n_ignoring, test.n_grounded) == (10, 10)
    assert test.p_less > 0.5, "ignoring commits later here; the sentinels reversed that"


def test_a_stored_test_is_only_trusted_when_the_record_shows_it_partitioned():
    """A contaminated test and a correct one are identical inside the test block. The
    post-#241 drivers also write the never-diverged rates, and those reconcile exactly."""
    test = report.PrimaryTest("d", "r", "a", 0.01, 1.0, 686, 14)
    partitioned = {"n_cases": 976, "n_image_ignoring": 962,
                   "never_diverged_rate_ignoring": 276 / 962,
                   "never_diverged_rate_grounded": 0.0}
    assert report.stored_test_excludes_sentinels(partitioned, test)
    assert not report.stored_test_excludes_sentinels({"n_cases": 976}, test)
    assert not report.stored_test_excludes_sentinels(
        dict(partitioned, never_diverged_rate_ignoring=0.0), test)


def test_an_arm_that_cannot_be_corrected_is_excluded_rather_than_reported():
    stored = report.PrimaryTest("d", "r", "a", 0.001, 1.0, 962, 14)
    assert build._corrected(stored, {"n_cases": 976}, []) is None


def test_only_a_declared_cell_is_confirmatory():
    """Selecting the largest per observed cell made the family post hoc, and treated four
    readouts of one 3199-case cohort as four hypotheses."""
    cell = build.CONFIRMATORY[0]
    inside = report.PrimaryTest(cell["dataset"], "r1", "a", 0.01, 1.0, 10, 5,
                                **dict(declared_cell(cell), confirmatory_eligible=True))
    outside = report.PrimaryTest(cell["dataset"], "r2", "a", 0.01, 1.0, 10, 5,
                                 **dict(declared_cell(cell), readout="logit_lens"))
    family, sensitivity = build.select_family([inside, outside])
    assert [row.test.run_id for row in family] == ["r1"]
    assert [t.run_id for t in sensitivity] == ["r2"]


def test_two_arms_on_one_declared_cell_are_corrected_once():
    cell = build.CONFIRMATORY[0]
    declared = declared_cell(cell)
    declared["confirmatory_eligible"] = True
    small = report.PrimaryTest(cell["dataset"], "small", "a", 0.01, 1.0, 10, 5, **declared)
    large = report.PrimaryTest(cell["dataset"], "large", "a", 0.01, 1.0, 100, 50, **declared)
    family, sensitivity = build.select_family([small, large])
    assert [row.test.run_id for row in family] == ["large"]
    assert [t.run_id for t in sensitivity] == ["small"]


def declared_cell(cell: dict) -> dict:
    """The cell fields of a declaration, minus the dataset, which is a constructor arg."""
    return {k: v for k, v in cell.items() if k != "dataset"}


def test_a_split_in_the_run_dataset_is_explicit_not_inferred():
    record = {"dataset": {"split": "test"}}
    assert build._cell_of({}, record, "run-without-split-token")["split"] == "test"
    assert build._cell_of({}, record, "run-without-split-token")["split_inferred"] is False


def test_the_gate_fixture_is_a_schema_valid_record():
    assert runrecord.schema_errors(signed_off_record()) == []


def test_confirmatory_gate_rejects_missing_or_disqualifying_signoff():
    valid = signed_off_record()
    assert build._confirmatory_record_eligible(valid)
    assert not build._confirmatory_record_eligible(
        dict(valid, metrics={"confirmatory_eligibility": "candidate"}))
    assert not build._confirmatory_record_eligible(
        dict(valid, limitations=["DO NOT QUOTE THIS FPA"]))
    assert build.confirmatory_gate_failures(dict(valid, metrics={
        "confirmatory_eligibility": "candidate"})) == [
            "missing validated confirmatory sign-off"]


def test_confirmatory_gate_rejects_uppercase_commit_like_the_schema():
    valid = dict(signed_off_record(), git_commit="A" * 40)
    assert not build._confirmatory_record_eligible(valid)
    assert "git_commit is not a 40-character hexadecimal revision" in \
        build.confirmatory_gate_failures(valid)


def test_empty_confirmatory_family_keeps_global_caveats_and_explains_gate_status():
    candidate = report.PrimaryTest(
        "mimic-cxr", "candidate", "primary", 0.01, 1.0, 10, 2,
        model="google/medgemma-27b-it", readout="tuned_lens", split="test", n_cases=100,
        confirmatory_gate_reason="missing validated confirmatory sign-off")
    sensitivity = [report.FamilyRow(candidate, 0.01, False)]
    text = build._primary_caveats([], sensitivity, set(), [])
    assert "layer-0 never-diverged sentinel is not a depth" in text
    assert "committed candidate, but no candidate passes the release gate" in text
    assert "being described as absent" in text


def test_an_arm_with_no_run_json_is_refused_for_that_reason_not_its_status():
    """The metrics-only directories reach the gate as an empty record. Calling that
    "status is not completed" describes a record that does not exist."""
    assert build.confirmatory_gate_failures({}) == ["no run.json committed"]
    assert build.confirmatory_gate_failures({"status": "running"}) == [
        "status is not completed"]


def test_inferred_split_note_separates_recorded_arms_from_recordless_ones():
    """Six inferred-split arms have a committed run.json that predates `dataset.split`
    and one has no record at all; the note that gave both one cause was false."""
    recorded = report.PrimaryTest(
        "mimic-cxr", "recorded-n300", "primary", 0.01, 1.0, 10, 2,
        model="google/medgemma-27b-it", readout="logit_lens", split="test",
        split_inferred=True, n_cases=300, confirmatory_gate_reason="dataset.split is missing")
    recordless = report.PrimaryTest(
        "mimic-cxr", "recordless-165", "primary", 0.01, 1.0, 10, 2,
        model="google/medgemma-27b-it", readout="logit_lens", split="test",
        split_inferred=True, n_cases=3199, confirmatory_gate_reason="no run.json committed")
    sensitivity = [report.FamilyRow(t, 0.01, False) for t in (recorded, recordless)]
    text = build._primary_caveats([], sensitivity, {"recordless-165"}, [])
    assert "2 arm(s) have their split read off the run id" in text
    assert ("1 with a committed run.json that carries no `dataset.split` field: "
            "`recorded-n300`") in text
    assert "1 from a directory with no run.json at all: `recordless-165`" in text
    assert "confirmatory record(s)" not in text


def test_a_split_is_never_guessed_from_a_free_text_task():
    """The model-scale record says in prose that it reuses the test cohort. Reading that
    would place an arm in the confirmatory family on a guess."""
    cell = build._cell_of({"task": "same test-split pairs as #165"}, {},
                          "20260802T192333Z-mimic-4b-vs-27b-relative-depth-89")
    assert cell["split"] == "unspecified"
    assert build._cell_of({}, {}, "20260723T0130Z-mimic-test-x")["split"] == "test"


def test_a_split_read_off_the_run_id_is_marked_inferred():
    """A record with no run.json has no committed split field, only a run-id token. The
    confirmatory family accepting that arm is a decision, not something to leave silent."""
    from_field = build._cell_of({"split": "test"}, {}, "run-test-x")
    from_id = build._cell_of({}, {}, "20260723T0130Z-mimic-test-x")
    assert from_field["split_inferred"] is False
    assert from_id["split_inferred"] is True


def test_cohort_size_is_read_from_either_payload_shape():
    """A payload is a metrics file read directly (n_cases at its own top level) or a full
    run record (nested under metrics). Both have to resolve to the same cohort size."""
    sidecar = {"n_cases": 3199}
    full_record = {"metrics": {"n_cases": 976}}
    assert build._cohort_size(sidecar, {}) == 3199
    assert build._cohort_size(full_record, full_record) == 976
    assert build._cohort_size({}, {}) is None


def test_two_arms_sharing_a_split_label_from_different_cohorts_is_flagged():
    """The tuned-lens comparison arm draws from a 3199-case pool; the fullN commitment arm
    draws from 976. Both render as mimic-cxr/test with nothing else distinguishing them."""
    big = report.PrimaryTest("mimic-cxr", "big", "a", 0.01, 1.0, 10, 5,
                             split="test", n_cases=3199)
    small = report.PrimaryTest("mimic-cxr", "small", "a", 0.01, 1.0, 10, 5,
                               split="test", n_cases=976)
    mismatched = build._cohort_mismatches([big, small])
    assert mismatched == {("mimic-cxr", "test"): [976, 3199]}


def test_one_known_cohort_size_is_not_a_mismatch():
    only = report.PrimaryTest("mimic-cxr", "r", "a", 0.01, 1.0, 10, 5, split="test", n_cases=976)
    unknown = report.PrimaryTest("mimic-cxr", "r2", "a", 0.01, 1.0, 10, 5, split="test")
    assert build._cohort_mismatches([only, unknown]) == {}


def test_a_question_swap_dataset_is_excluded_from_the_image_swap_rates(tmp_path):
    """ProbMed's manipulation is a question swap on a fixed image (CONTRIBUTING §6), so its
    image_ignoring_rate is answer agreement between two questions, not an image-swap rate.
    Reading it here would place a floor-bound number beside MIMIC's on an axis it was never
    measured on."""
    probmed = {"dir": tmp_path, "dataset": "probmed", "run_id": "r",
              "record": {"metrics": {"image_ignoring_rate": 0.31, "n_cases": 6158}}}
    mimic = {"dir": tmp_path, "dataset": "mimic-cxr", "run_id": "r2",
             "record": {"metrics": {"image_ignoring_rate": 0.95, "n_cases": 976}}}
    rows, skipped = build.rate_rows([probmed, mimic])
    assert skipped == ["probmed"]
    assert {r.dataset for r in rows} == {"mimic-cxr"}


def test_the_figure_manifest_moves_with_the_data_and_not_with_the_renderer():
    """--check compared only RESULTS.md, so a stale PNG stayed valid. The PNGs embed the
    Matplotlib version, so they cannot be compared byte for byte."""
    one = build.figure_manifest({"f": {"a": [1.0, 2.0]}})
    assert one == build.figure_manifest({"f": {"a": [1.0, 2.0]}})
    assert one != build.figure_manifest({"f": {"a": [1.0, 3.0]}})
    assert json.loads(one)["f"]["series"] == ["a"]


def test_an_empty_figure_is_not_listed_in_the_manifest():
    assert json.loads(build.figure_manifest({"f": {}})) == {}

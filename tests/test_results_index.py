"""The check that keeps `results/INDEX.md` honest.

A generated file that nothing verifies is a stale file within a week, and a stale index is
worse than none: it names a superseded record as current. `--check` is the same code path
the test asserts, so the failure a contributor sees locally is the failure CI reports.

Shape tests only, per CONTRIBUTING §3. The resolver and the coverage rule are pure logic,
so those cases are hand-built; the up-to-date assertion runs against the real corpus.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "build_results_index", ROOT / "scripts" / "build_results_index.py")
mod = importlib.util.module_from_spec(SPEC)
# registered before exec: @dataclass resolves annotations through sys.modules, and a
# module loaded by path is not there yet
sys.modules[SPEC.name] = mod
SPEC.loader.exec_module(mod)


def _records(*pairs):
    """Build the (run_id, record) shape the resolver consumes."""
    return [{"dir": ROOT, "dataset": "d", "run_id": run_id, "record": record}
            for run_id, record in pairs]


def test_committed_index_is_up_to_date():
    files = mod.tracked_files(mod.RESULTS)
    rendered = mod.render(mod.load_records(mod.RESULTS, files), mod.RESULTS, files)
    assert mod.INDEX.read_text() == rendered, (
        "results/INDEX.md is stale; run python scripts/build_results_index.py")


def test_the_index_is_built_from_committed_files_only():
    """An untracked .DS_Store must not change the index, or CI fails on a file it cannot
    see while the contributor's checkout looks fine."""
    assert all(not f.name.startswith(".DS_Store") for f in mod.tracked_files(mod.RESULTS))


def test_supersession_follows_a_chain_to_the_current_record():
    """Three re-runs of one experiment leave one current record, not three."""
    sup = mod.resolve_supersession(_records(
        ("a", {}),
        ("b", {"supersedes": "a"}),
        ("c", {"supersedes": "b"}),
    ))
    assert sup.replaced_by == {"a": "c", "b": "c"}
    assert (sup.unresolved, sup.cycles, sup.conflicts) == ({}, [], {})


def test_both_declaration_directions_are_honoured():
    """The corpus writes `supersedes` on the new record and `superseded_by` on the old,
    and neither side is complete, so an edge declared once still resolves."""
    forward = mod.resolve_supersession(_records(("old", {"superseded_by": "new"}),
                                                ("new", {})))
    backward = mod.resolve_supersession(_records(("old", {}),
                                                 ("new", {"supersedes": "old"})))
    assert forward.replaced_by == backward.replaced_by == {"old": "new"}


def test_the_two_directions_agreeing_is_one_edge_not_a_conflict():
    sup = mod.resolve_supersession(_records(("old", {"superseded_by": "new"}),
                                            ("new", {"supersedes": "old"})))
    assert sup.replaced_by == {"old": "new"}
    assert sup.conflicts == {}


def test_a_cycle_leaves_no_member_current():
    """The rendered warning says no member of a cycle is current, so the resolver has to
    agree with it: reporting them current is the wrong answer stated confidently."""
    sup = mod.resolve_supersession(_records(
        ("a", {"supersedes": "b"}), ("b", {"supersedes": "a"})))
    assert sup.replaced_by == {}
    assert sorted(sup.unresolved) == ["a", "b"]
    assert sup.cycles == [["a", "b"]]


def test_a_record_feeding_into_a_cycle_is_not_current():
    """`x -> a -> b -> a`. x is superseded by something, and the chain never reaches a
    record that is current, so x is neither."""
    sup = mod.resolve_supersession(_records(
        ("x", {"superseded_by": "a"}),
        ("a", {"superseded_by": "b"}),
        ("b", {"superseded_by": "a"}),
    ))
    assert sup.replaced_by == {}
    assert sorted(sup.unresolved) == ["a", "b", "x"]
    assert sup.cycles == [["a", "b"]]


def test_a_self_cycle_is_reported_rather_than_read_as_current():
    sup = mod.resolve_supersession(_records(("a", {"supersedes": "a"})))
    assert sup.unresolved and sup.cycles == [["a"]]


def test_one_cycle_is_reported_once_however_it_is_reached():
    """Every member starts a traversal, so a rotation of the same cycle must collapse."""
    sup = mod.resolve_supersession(_records(
        ("a", {"superseded_by": "b"}),
        ("b", {"superseded_by": "c"}),
        ("c", {"superseded_by": "a"}),
    ))
    assert sup.cycles == [["a", "b", "c"]]


def test_two_records_claiming_one_predecessor_is_a_conflict_not_a_coin_flip():
    """Keeping one edge per run ID resolved this by whichever record was read last."""
    sup = mod.resolve_supersession(_records(
        ("old", {}), ("new-1", {"supersedes": "old"}), ("new-2", {"supersedes": "old"})))
    assert sup.conflicts == {"old": ["new-1", "new-2"]}
    assert "old" in sup.unresolved and sup.replaced_by == {}


def test_directions_that_disagree_are_a_conflict():
    """`old` says one record replaced it and another record claims it did."""
    sup = mod.resolve_supersession(_records(
        ("old", {"superseded_by": "new-1"}), ("new-1", {}), ("new-2", {"supersedes": "old"})))
    assert sup.conflicts == {"old": ["new-1", "new-2"]}
    assert "old" in sup.unresolved


def test_a_duplicated_run_id_does_not_identify_a_record():
    """Run IDs are immutable and unique. Two records sharing one make every edge into it
    ambiguous, and collapsing them into a set hid that while rendering both rows."""
    sup = mod.resolve_supersession(_records(
        ("dup", {}), ("dup", {}), ("old", {"superseded_by": "dup"})))
    assert sup.duplicate_ids == ["dup"]
    assert sorted(sup.unresolved) == ["dup", "old"]
    assert sup.replaced_by == {}


def test_dangling_targets_cover_both_edge_directions():
    found = mod.dangling_targets(_records(
        ("new", {"supersedes": "gone"}),
        ("live", {"superseded_by": "never-committed"}),
    ))
    assert found == [("live", "superseded_by", "never-committed"),
                     ("new", "supersedes", "gone")]


def test_a_run_whose_only_child_is_metrics_counts_as_uncovered():
    """The shape the corpus actually has: no run.json, artifacts one level down. Checking
    a single directory for files misses it entirely."""
    results = Path("/results")
    files = [results / "mimic-cxr" / "run-a" / "metrics" / "summary.json"]
    assert mod.uncovered_files(results, files) == {
        "mimic-cxr/run-a": ["mimic-cxr/run-a/metrics/summary.json"]}


def test_files_under_a_recorded_run_are_covered_at_any_depth():
    results = Path("/results")
    files = [results / "d" / "run-a" / "run.json",
             results / "d" / "run-a" / "metrics" / "summary.json"]
    assert mod.uncovered_files(results, files) == {}


def test_a_generated_summary_of_the_corpus_is_not_an_unrecorded_result():
    """results/paper/ is generated from the records and carries no run.json by design."""
    results = Path("/results")
    files = [results / "paper" / "RESULTS.md",
             results / "paper" / "figures" / "a.png"]
    assert mod.uncovered_files(results, files) == {}


def test_loose_files_at_a_dataset_root_group_under_that_dataset():
    results = Path("/results")
    files = [results / "mimic-cxr" / "comparison.json"]
    assert mod.uncovered_files(results, files) == {
        "mimic-cxr": ["mimic-cxr/comparison.json"]}


def test_headline_prefers_the_stated_string_then_a_known_metric():
    assert mod.headline({"headline": "flip rate holds"}) == "flip rate holds"
    assert mod.headline({"metrics": {"final_answer_flip_rate": 0.0143}}) == (
        "final_answer_flip_rate = 0.0143")


def test_headline_survives_a_record_whose_metrics_are_not_an_object():
    """Eleven committed records type a schema object as a bare string; the index still
    has to render them rather than raise."""
    assert mod.headline({"metrics": "cpu"}) == ""
    assert mod.headline({}) == ""


def test_zero_valued_metrics_are_reported_not_skipped():
    """A 0.0 flip rate is the finding on the MIMIC lane, not a missing value."""
    assert mod.headline({"metrics": {"prediction_flip_rate": 0.0}}) == (
        "prediction_flip_rate = 0")


def test_truncation_is_marked_so_a_cut_sentence_cannot_read_as_complete():
    assert mod._clip("x" * 40, 10) == "xxxxxxx..."
    assert mod._clip("short", 10) == "short"


def test_pipes_in_a_task_string_cannot_break_the_table():
    assert mod._cell("a | b") == r"a \| b"

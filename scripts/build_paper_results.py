#!/usr/bin/env python3
"""Assemble the paper's results from committed run records (WR-01 #40).

WR-01 asks for camera-ready tables and figures generated from the real-run artifacts by a
script, with bootstrap CIs and the ST-01 (#56) BH correction. None existed: the repo has no
plotting code, no cross-lane aggregation, and `benjamini_hochberg` has never been called
outside its own unit test, while more than 100 run records accumulated.

    python scripts/build_paper_results.py               # write results/paper/
    python scripts/build_paper_results.py --check       # fail if it is stale
    python scripts/build_paper_results.py --no-figures  # tables only, no matplotlib

Everything is read from committed records under `results/`, superseded records excluded.
Nothing here recomputes a model output; if a number is not in a run record it does not
appear.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modalens.report import (  # noqa: E402
    AbstentionVerdict,
    bh_family,
    commitment_groups,
    dedupe_tests,
    find_primary_tests,
    format_p,
    primary_test_from_cases,
    rate_row,
    stored_test_excludes_sentinels,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAPER = RESULTS / "paper"

# Four names for one quantity across the lanes. Listing only two dropped OmniMedVQA out of
# the rates table entirely, which is the failure mode a table whose contract is "if it is
# in a run record it appears" cannot have.
FLIP_KEYS = ("final_answer_flip_rate", "prediction_flip_rate", "readout_flip_rate",
             "image_swap_flip_rate")
N_KEYS = ("n_cases", "n", "n_pairs")

# The trigger is pre-registered to beat confidence and semantic entropy (CONTRIBUTING §9).
# `random` is the floor, reported for context; requiring the trigger to beat it as well
# would make the verdict stricter than the hypothesis it claims to test.
NOT_A_BASELINE = ("probe_1_minus_p_ignoring", "random")

# CONTRIBUTING §6: every dataset's run.json carries the same field names (Pair is shared),
# but not the same manipulation. ProbMed swaps the question on a fixed image; its
# image_ignoring_rate is answer agreement between two different questions, not "did the
# image swap change the answer". Excluded from the image-swap rates table rather than
# mislabelled there.
NOT_AN_IMAGE_SWAP = ("probmed",)


# --------------------------------------------------------------------------- loading


def tracked_files(root: Path = ROOT) -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z", "--", "results"],
                         cwd=root, capture_output=True, text=True, check=True).stdout
    return sorted(root / name for name in out.split("\0") if name)


def _as_ids(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def load_current_records(files: list[Path]) -> list[dict]:
    """Committed run records that nothing supersedes, tagged with dataset and directory."""
    records = []
    for path in (f for f in files if f.name == "run.json"):
        try:
            record = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        parts = path.parent.relative_to(RESULTS).parts
        records.append({"dir": path.parent, "dataset": parts[0] if parts else "results",
                        "run_id": record.get("run_id") or path.parent.name,
                        "record": record})

    replaced = set()
    by_id = {r["run_id"] for r in records}
    for r in records:
        replaced.update(t for t in _as_ids(r["record"].get("supersedes")) if t in by_id)
        if any(t in by_id for t in _as_ids(r["record"].get("superseded_by"))):
            replaced.add(r["run_id"])
    return [r for r in records if r["run_id"] not in replaced]


def superseded_dirs(files: list[Path], current: list[dict]) -> set[Path]:
    """Directories of run records that something replaced.

    Every reader here filters through this. The tables say superseded records are excluded,
    and a scan that walks raw files instead would put a replaced run's AURC or probe curve
    into the paper beside, or on top of, the record that replaced it.
    """
    live = {r["dir"] for r in current}
    return {f.parent for f in files if f.name == "run.json"} - live


def _current_json(files: list[Path], superseded: set[Path]):
    """Committed .json files that no superseded run record covers."""
    for path in files:
        if path.suffix != ".json":
            continue
        if any(parent in superseded for parent in (path.parent, path.parent.parent)):
            continue
        yield path


def _load(path: Path):
    """Parse a committed JSON file, or return {} rather than aborting the whole build."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def sidecar_metrics(record_dir: Path) -> list[dict]:
    """The metrics/*.json a record writes alongside itself.

    Comparison runs put each arm in its own file and only one arm in run.json, so reading
    run.json alone loses arms that the pre-registered family needs.
    """
    payloads = []
    for path in sorted(record_dir.glob("metrics/*.json")):
        try:
            payloads.append(json.loads(path.read_text()))
        except json.JSONDecodeError:
            continue
    return payloads


# --------------------------------------------------------------------------- tables


SPLITS = ("train", "val", "test")

# The pre-registration (CONTRIBUTING §9) names one hypothesis and the spine datasets. It
# does not name the cells the hypothesis is confirmed on, so selecting them from whatever
# was run makes the family post hoc: it put four readouts of one 3199-case cohort in as
# four separate hypotheses. The family is declared here instead, and this list is the thing
# to ratify before the draft. One candidate cell per pre-registered spine dataset, on the
# held-out test split, at 27B through the tuned lens. A candidate is not a result: the
# record must also carry the explicit release gate below. Everything else, including the
# other readouts and the smaller model, is sensitivity.
CONFIRMATORY = (
    {"dataset": "mimic-cxr", "split": "test", "model": "google/medgemma-27b-it",
     "readout": "tuned_lens"},
    {"dataset": "probmed", "split": "test", "model": "google/medgemma-27b-it",
     "readout": "tuned_lens"},
)


def _cell_of(payload: dict, record: dict, run_id: str) -> dict:
    """The model, readout, split and cohort size one arm was measured on.

    Read from the record wherever it is stated, and left unspecified otherwise. A split is
    never inferred from a free-text task description: the model-scale record says in prose
    that it reuses the test-split cohort, and an arm the corpus does not state a split for
    stays out of the confirmatory family rather than being placed in it on a guess.

    `split_inferred` marks a split read off the run id token rather than a committed field,
    which is weaker provenance and is called out in the caveats rather than left silent.
    """
    model = payload.get("model")
    if not isinstance(model, str):
        model = (record.get("model") or {}).get("name") if isinstance(record, dict) else None
    readout = payload.get("readout_method")
    if not isinstance(readout, str):
        readout = (record.get("method") or {}).get("readout") if isinstance(record, dict) else None
    split = payload.get("split")
    if not isinstance(split, str) and isinstance(record, dict):
        dataset = record.get("dataset")
        if isinstance(dataset, dict):
            split = dataset.get("split")
    inferred = not isinstance(split, str)
    if inferred:
        split = next((s for s in SPLITS if s in run_id.lower().split("-")), None)
    return {
        "model": model,
        "readout": readout,
        "split": split or "unspecified",
        "split_inferred": inferred and split is not None,
        "n_cases": _cohort_size(payload, record),
    }


def confirmatory_gate_failures(record: dict) -> list[str]:
    """Return the release checks a record fails, in stable order.

    A candidate that misses the gate remains visible as sensitivity. Keeping the diagnosis
    alongside the boolean prevents that demotion from becoming an unexplained omission.
    """
    failures = []
    if not isinstance(record, dict) or not record:
        # an arm read from a metrics file in a directory that holds no run.json: there is
        # no status to be incomplete, and saying so would describe a record that does not
        # exist
        failures.append("no run.json committed")
        return failures
    if record.get("status") != "completed":
        failures.append("status is not completed")
        return failures
    metrics = record.get("metrics")
    if not isinstance(metrics, dict) or metrics.get("confirmatory_eligibility") != "validated":
        failures.append("missing validated confirmatory sign-off")
    commit = record.get("git_commit")
    if (not isinstance(commit, str) or len(commit) != 40
            or any(c not in "0123456789abcdef" for c in commit)):
        failures.append("git_commit is not a 40-character hexadecimal revision")
    dataset = record.get("dataset")
    if not isinstance(dataset, dict) or not isinstance(dataset.get("split"), str):
        failures.append("dataset.split is missing")
    method = record.get("method")
    if not isinstance(method, dict) or not isinstance(method.get("readout"), str):
        failures.append("method.readout is missing")
    if isinstance(metrics, dict) and metrics.get("valid_for_claims") is False:
        failures.append("record is marked invalid for claims")
    limitations = record.get("limitations", [])
    if not isinstance(limitations, list):
        failures.append("limitations is not a list")
    else:
        disqualifying = ("do not quote", "unfaithful", "degenerate", "not a confirmation",
                         "not testable", "pending rerun", "invalidated")
        found = {token for note in limitations for token in disqualifying
                 if token in str(note).lower()}
        if any("exploratory" in str(note).lower()
               and "not exploratory" not in str(note).lower() for note in limitations):
            found.add("exploratory")
        found = sorted(found)
        failures.extend(f"limitation contains `{token}`" for token in found)
    return failures


def _confirmatory_record_eligible(record: dict) -> bool:
    """Whether a run has enough committed provenance for a confirmatory table row.

    A run landing in a declared model/readout/split cell is not, by itself, a release
    decision. This gate requires an explicit marker added after the result has been
    checked, a completed run with an immutable code revision, and a committed dataset
    split. It also refuses records whose own limitations disqualify the result. The
    deliberately strict default keeps a stale or exploratory number out of the headline
    table; a rerun can opt in by writing ``confirmatory_eligibility=validated`` only after
    the release checklist is satisfied.
    """
    return not confirmatory_gate_failures(record)


def _cohort_size(payload: dict, record: dict) -> int | None:
    """Total cases in the cohort a test's payload was measured on, not the post-partition n.

    A payload is either a metrics file read directly (`n_cases` at its own top level) or a
    full run record (nested under `metrics`, or under `dataset`), so both shapes are tried.
    Two arms sharing one label can come from different cohorts: the tuned-lens comparison
    reuses a 3199-case pool while the fullN commitment records use 976, and nothing else in
    the row distinguishes them once both render as the same dataset and split.
    """
    for key in N_KEYS:
        if isinstance(payload.get(key), int) and not isinstance(payload[key], bool):
            return payload[key]
    return _case_count(record) if isinstance(record, dict) else None


def collect_primary_tests(records: list[dict], files: list[Path]):
    """Every committed instance of the primary test, corrected for the #241 sentinels.

    A stored `earlier_commitment_test` is only reported when the record shows it excluded
    the never-diverged cases first. Every pre-#241 record ran the test over the raw
    `commitment_layer`, so its layer-0 sentinels entered the image-ignoring group as depth
    0 and pulled the one-sided test toward significance. Where the per-case rows are
    committed the test is recomputed from them; where they are not, and the record cannot
    show it partitioned, the arm is excluded and named rather than reported.

    The arms with the largest grounded groups (the lens comparison and the model-scale
    ablation) live in directories that hold no run.json at all, so walking run records
    alone silently drops the strongest evidence for the pre-registered hypothesis. Those
    directories are read too, and flagged, since a result with no run record is a result
    with no pinned commit, model revision or input hashes.
    """
    tests, excluded, recorded_dirs, unrecorded = [], [], set(), set()

    def take(payload, record, cases: list, dataset: str, run_id: str) -> None:
        cell = _cell_of(payload if isinstance(payload, dict) else {}, record, run_id)
        for stored in find_primary_tests(payload, dataset, run_id):
            corrected = _corrected(stored, payload, cases)
            if corrected is None:
                excluded.append(stored)
            else:
                tests.append(replace(corrected, **cell,
                                     confirmatory_eligible=_confirmatory_record_eligible(record),
                                     confirmatory_gate_reason=(
                                         "; ".join(confirmatory_gate_failures(record)) or None)))

    for r in records:
        recorded_dirs.add(r["dir"])
        cases = per_case_rows(r["dir"])
        for payload in (r["record"], *sidecar_metrics(r["dir"])):
            take(payload, r["record"], cases, r["dataset"], r["run_id"])

    superseded = superseded_dirs(files, records)
    for path in _current_json(files, superseded):
        if path.parent.name != "metrics" or path.parent.parent in recorded_dirs:
            continue
        parts = path.relative_to(RESULTS).parts
        take(_load(path), {}, per_case_rows(path.parent.parent), parts[0], parts[1])
        unrecorded.add(parts[1])

    kept = dedupe_tests(tests)
    # matched on identity, not on the arm label: the same arm is committed both in a
    # comparison block, where the path names it, and in its own metrics file, where the
    # path does not, so a label match would report a reported arm as dropped
    reported = {t.identity for t in kept}
    dropped = {(t.run_id, t.arm) for t in excluded if t.identity not in reported}
    return kept, unrecorded, sorted(dropped)


def per_case_rows(directory: Path) -> list:
    """A record's committed per-case rows, from either place they are written."""
    for path in (directory / "metrics" / "per_case.json", directory / "per_case.json"):
        cases = _load(path) if path.is_file() else None
        if isinstance(cases, list) and cases:
            return cases
    return []


def _corrected(stored, payload, cases: list):
    """The stored test if it is demonstrably partitioned, else the recomputation, else None."""
    if isinstance(payload, dict) and stored_test_excludes_sentinels(payload, stored):
        return stored
    return primary_test_from_cases(stored.dataset, stored.run_id, stored.arm, cases)


def select_family(tests):
    """Split the arms into the declared confirmatory family and the sensitivity set.

    A cell is confirmatory only if `CONFIRMATORY` declares it *and* its run record carries
    the explicit release gate. Two arms landing on one declared cell are one hypothesis
    measured twice, so the larger is corrected and the other joins the sensitivity set;
    correcting over both is the inflation this avoids.
    """
    best: dict[tuple, object] = {}
    for test in tests:
        key = _confirmatory_key(test)
        if key is None:
            continue
        current = best.get(key)
        if current is None or _size(test) > _size(current):
            best[key] = test
    family = list(best.values())
    sensitivity = [t for t in tests if t not in family]
    return bh_family(family), sensitivity


def _confirmatory_key(test) -> tuple | None:
    """The declared cell this arm fills, or None when no cell declares it."""
    if not getattr(test, "confirmatory_eligible", False):
        return None
    return _declared_key(test)


def _declared_key(test) -> tuple | None:
    """The declared confirmatory cell an arm targets, whether or not it passed the gate."""
    for cell in CONFIRMATORY:
        if all(getattr(test, k) == v for k, v in cell.items()):
            return tuple(sorted(cell.items()))
    return None


def unfilled_cells(family) -> list[dict]:
    """Declared confirmatory cells that no gate-passing record fills."""
    filled = {_confirmatory_key(row.test) for row in family if _confirmatory_key(row.test) is not None}
    return [c for c in CONFIRMATORY if tuple(sorted(c.items())) not in filled]


def _size(test) -> int:
    return (test.n_ignoring or 0) + (test.n_grounded or 0)


def table_primary(rows, sensitivity, unrecorded, dropped) -> str:
    lines = [
        "## Primary hypothesis, corrected across the confirmatory family",
        "",
        "Pre-registration (CONTRIBUTING §9): image-ignoring cases commit at an earlier",
        "decoder layer than grounded cases. One-sided Mann-Whitney, Benjamini-Hochberg at",
        "alpha = 0.05 (ST-01, #56). The family is the cells declared in `CONFIRMATORY` in",
        "this script, not the cells that happen to have been run. Every other arm is below",
        "as sensitivity and is not corrected. A row appears here only when its run record",
        "also carries `metrics.confirmatory_eligibility=validated` and passes the release",
        "provenance and limitation checks below.",
        "",
        "| Dataset | Split | n cases | Model | Readout | n ignoring | n grounded | p (raw) "
        "| p (BH) | Holds | Record | Run |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    if not rows:
        lines.append(
            "| _No current record passes the confirmatory release gate._ | n/a | n/a | n/a "
            "| n/a | n/a | n/a | n/a | n/a | **not reported** | n/a | n/a |"
        )
    else:
        for row in rows:
            t = row.test
            lines.append(
                f"| {t.dataset} | {_split_cell(t)} | {t.n_cases if t.n_cases is not None else '?'} "
                f"| {t.model or 'unspecified'} | {t.readout or t.arm} | {t.n_ignoring} "
                f"| {t.n_grounded} | {format_p(t.p_less, t.underflowed)} "
                # BH only inflates a p away from the floor; an underflowed raw p is still a
                # bound after correction, not the precise decimal 1.00e-16 it would print as
                f"| {format_p(row.adjusted_p, t.underflowed)} | {'yes' if row.rejected else '**no**'} "
                f"| {'none' if t.run_id in unrecorded else 'yes'} | `{t.run_id}` |")
    lines += ["", _primary_caveats(rows, sensitivity, unrecorded, dropped)]

    if sensitivity:
        lines += ["", "### Sensitivity: not corrected, not confirmatory", "",
                  "Other readouts, the 4B model, the other splits and their subsamples.",
                  "",
                  "| Dataset | Split | n cases | Model | Readout | n ignoring | n grounded "
                  "| p (raw) | Run |",
                  "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |"]
        for t in sorted(sensitivity, key=lambda t: (t.dataset, t.run_id, t.arm)):
            lines.append(
                f"| {t.dataset} | {_split_cell(t)} | {t.n_cases if t.n_cases is not None else '?'} "
                f"| {t.model or 'unspecified'} | {t.readout or t.arm} | {t.n_ignoring} "
                f"| {t.n_grounded} | {format_p(t.p_less, t.underflowed)} | `{t.run_id}` |")
    return "\n".join(lines)


def _split_cell(t) -> str:
    """The split, marked when it was read off the run id rather than a committed field."""
    return f"{t.split}*" if t.split_inferred else t.split


def _primary_caveats(rows, sensitivity, unrecorded, dropped) -> str:
    """Caveats derived from selected and candidate arms, so they cannot drift from the table."""
    tests = [row.test for row in rows]
    all_tests = tests + [getattr(row, "test", row) for row in sensitivity]
    datasets = sorted({t.dataset for t in tests})
    grounded = [t.n_grounded for t in tests if t.n_grounded is not None]
    notes = [
        "Every depth-based p-value in this build is computed over cases that actually have a "
        "commitment depth. The layer-0 never-diverged sentinel is not a depth (#241), and "
        "every record written before that was understood ran the test with those cases in "
        "the image-ignoring group at depth 0. On the MIMIC test split that is 276 of 962, "
        "and removing them moves the raw p from 0.0012 to 0.051.",
    ]
    if not tests:
        notes.append(
            "No current committed run passes the confirmatory release gate. The gate "
            "requires an explicit validated sign-off, a completed run, an immutable code "
            "revision, an explicit dataset split, a declared readout, and no self-reported "
            "invalidation. The declared hypothesis is therefore not confirmed by this "
            "build; candidate arms remain visible below as sensitivity and are not corrected."
        )
    else:
        notes.append(
            f"Every committed instance of the primary test that passes the release gate comes "
            f"from {', '.join(datasets)}. No other lane has produced one: on VQA-RAD the "
            "headline cell has no grounded case at all, so the test is undefined there rather "
            "than negative."
        )
    mismatched = _cohort_mismatches(all_tests)
    if mismatched:
        notes.append(
            "`*` marks a split read off the run id rather than a committed field. "
            "`n cases` is the cohort a row was drawn from, not the post-partition count, "
            "and it is not the same cohort across every row that shares a dataset and "
            "split: " + "; ".join(
                f"`{d} / {s}` spans {', '.join(str(n) for n in ns)} cases across "
                f"{len(ns)} cohorts" for (d, s), ns in mismatched.items()))
    inferred = sorted({t.run_id for t in all_tests if t.split_inferred})
    if inferred:
        # listed by whether a run.json exists: a committed record that predates
        # `dataset.split` and a directory with no record at all are different provenance
        # states, and one sentence that gave both the same cause was false for the first
        recorded = [r for r in inferred if r not in unrecorded]
        recordless = [r for r in inferred if r in unrecorded]
        sources = []
        if recorded:
            sources.append(
                f"{len(recorded)} with a committed run.json that carries no `dataset.split` "
                "field: " + ", ".join(f"`{r}`" for r in recorded))
        if recordless:
            sources.append(
                f"{len(recordless)} from a directory with no run.json at all: "
                + ", ".join(f"`{r}`" for r in recordless))
        notes.append(
            f"{len(inferred)} arm(s) have their split read off the run id rather than a "
            "committed field, and no such arm can pass the release gate: "
            + "; ".join(sources))
    declared = {_declared_key(t) for t in all_tests}
    missing = unfilled_cells(rows)
    no_record_cells = [c for c in missing if tuple(sorted(c.items())) not in declared]
    gated = [c for c in missing if tuple(sorted(c.items())) in declared]
    if no_record_cells:
        notes.append(
            f"{len(no_record_cells)} declared confirmatory cell(s) have no committed instance, so "
            "the hypothesis is untested there rather than unsupported: "
            + ", ".join(f"`{c['dataset']} / {c['split']} / {c['readout']}`"
                        for c in no_record_cells))
    if gated:
        candidate_notes = []
        for cell in gated:
            key = tuple(sorted(cell.items()))
            reasons = sorted({t.confirmatory_gate_reason for t in all_tests
                              if _declared_key(t) == key and t.confirmatory_gate_reason})
            detail = f" ({'; '.join(reasons)})" if reasons else ""
            candidate_notes.append(
                f"`{cell['dataset']} / {cell['split']} / {cell['readout']}`{detail}")
        notes.append(
            f"{len(gated)} declared confirmatory cell(s) have a committed candidate, but no "
            "candidate passes the release gate; they remain sensitivity rather than being "
            "described as absent: " + ", ".join(candidate_notes))
    if dropped:
        notes.append(
            f"{len(dropped)} arm(s) are not reported at all. Their record stores a primary "
            "test but neither shows that the never-diverged cases were excluded nor "
            "commits the per-case rows to recompute it from: "
            + ", ".join(f"`{run_id}` ({arm})" for run_id, arm in dropped))
    if grounded:
        span = (f"n = {min(grounded)}" if min(grounded) == max(grounded)
                else f"n = {min(grounded)} to n = {max(grounded)}")
        notes.append(
            f"The grounded group is the small side of every arm, {span}. The manipulation "
            "itself is what leaves it rare, so the test is one-sided over a handful of "
            "cases.")
    no_record_runs = sorted({t.run_id for t in all_tests if t.run_id in unrecorded})
    if no_record_runs:
        notes.append(
            f"{len(no_record_runs)} arm(s) come from a directory with no run.json, so they carry "
            "no pinned commit, model revision or input hashes: "
            + ", ".join(f"`{m}`" for m in no_record_runs))
    underflowed = sum(1 for t in all_tests if t.underflowed)
    if underflowed:
        notes.append(
            f"{underflowed} arm(s) stored p_less as exactly 0.0, which is the normal "
            "approximation in eval.mann_whitney_u underflowing rather than a p-value of "
            "zero. Reported as a bound, and corrected as one.")
    return "\n".join(f"- {n}" for n in notes)


def _cohort_mismatches(tests) -> dict[tuple, list]:
    """(dataset, split) groups whose rows do not all share one cohort size.

    The confirmatory tuned-lens arm and the fullN commitment arms both render as
    `mimic-cxr / test` with no other column distinguishing them, and one is drawn from a
    3199-case pool, the other from 976. Presented side by side that reads as a lens
    difference; it is a cohort difference. Only groups with more than one distinct known
    size are reported, so a group missing `n_cases` on every row is silent rather than
    flagged as a false mismatch.
    """
    by_group: dict[tuple, set] = {}
    for t in tests:
        if t.n_cases is not None:
            by_group.setdefault((t.dataset, t.split), set()).add(t.n_cases)
    return {k: sorted(v) for k, v in sorted(by_group.items()) if len(v) > 1}


def _case_count(record: dict) -> int | None:
    """The denominator for a rate, from metrics or from the dataset block.

    The VQA-RAD headline record keeps its case count only under `dataset.n_cases`, so a
    metrics-only lookup silently drops the 61.5% flip rate that the README leads with.
    """
    metrics = record.get("metrics")
    if isinstance(metrics, dict):
        for key in N_KEYS:
            if isinstance(metrics.get(key), int) and not isinstance(metrics[key], bool):
                return metrics[key]
    dataset = record.get("dataset")
    if isinstance(dataset, dict) and isinstance(dataset.get("n_cases"), int):
        return dataset["n_cases"]
    return None


def rate_rows(records: list[dict]):
    """Image-swap flip rate and image-ignoring rate per record, both image-swap quantities.

    Skips any dataset in `NOT_AN_IMAGE_SWAP` (CONTRIBUTING §6) rather than reading these
    keys for it. `Pair` and the shared analysis pipeline are dataset-agnostic, so every
    dataset's `run.json` carries the same field names regardless of what its manipulation
    actually is. ProbMed's is a question swap on a fixed image, so its `image_ignoring_rate`
    is answer agreement between two different questions, not "did swapping the image change
    the answer" -- and it sits within noise of the two-marginal agreement floor those
    questions' base rates imply, so it is not merely mislabelled, it is close to uninformative
    under that label. Reading it here as "image-ignoring rate" would place it beside MIMIC's
    on an axis it was never measured on. `scripts/run_probmed_commitment.py` already writes
    the honestly-named `metrics/probmed_summary.json` for this lane.
    """
    rows, skipped = [], set()
    for r in records:
        if r["dataset"] in NOT_AN_IMAGE_SWAP:
            skipped.add(r["dataset"])
            continue
        metrics = r["record"].get("metrics")
        if not isinstance(metrics, dict):
            continue
        n = _case_count(r["record"])
        if n is None:
            continue
        for key in FLIP_KEYS:
            if isinstance(metrics.get(key), (int, float)):
                row = rate_row(r["dataset"], r["run_id"], "image-swap flip rate",
                               float(metrics[key]), n)
                if row:
                    rows.append(row)
                break
        if isinstance(metrics.get("image_ignoring_rate"), (int, float)):
            row = rate_row(r["dataset"], r["run_id"], "image-ignoring rate",
                           float(metrics["image_ignoring_rate"]), n)
            if row:
                rows.append(row)
    return sorted(rows, key=lambda r: (r.dataset, r.run_id, r.label)), sorted(skipped)


def table_rates(rows, skipped) -> str:
    lines = [
        "## Headline rates with Wilson intervals",
        "",
        "The rates are quoted as bare point estimates throughout the repo. A 61.5% on 52",
        "cases and a 1.4% on 976 are not equally precise, and the interval is what makes",
        "the difference between the lanes readable.",
        "",
        "| Dataset | Quantity | Rate | 95% CI | k / n | Run |",
        "| --- | --- | ---: | --- | ---: | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r.dataset} | {r.label} | {r.ci.point:.3f} "
            f"| [{r.ci.low:.3f}, {r.ci.high:.3f}] | {r.successes} / {r.n} | `{r.run_id}` |")
    if skipped:
        lines += ["", f"- {', '.join(skipped)} not included: manipulation there is not an "
                      "image swap (CONTRIBUTING §6), so `image_ignoring_rate` and the flip "
                      "rate mean something else and are not comparable to the other rows. "
                      "See each dataset's own honestly-named sidecar metrics instead "
                      "(ProbMed's is `metrics/probmed_summary.json`)."]
    return "\n".join(lines)


def abstention_verdicts(files: list[Path], superseded: set[Path]) -> list[AbstentionVerdict]:
    """The secondary confirmatory hypothesis, from any current record carrying pooled AURC."""
    verdicts = []
    for path in _current_json(files, superseded):
        if path.name != "summary.json":
            continue
        payload = _load(path)
        pooled = payload.get("pooled_aurc_case_weighted") if isinstance(payload, dict) else None
        if not isinstance(pooled, dict) or "probe_1_minus_p_ignoring" not in pooled:
            continue
        baselines = {k: float(v) for k, v in pooled.items()
                     if k not in NOT_A_BASELINE and isinstance(v, (int, float))
                     and not isinstance(v, bool)}
        verdicts.append(AbstentionVerdict(
            dataset=path.relative_to(RESULTS).parts[0],
            trigger_aurc=float(pooled["probe_1_minus_p_ignoring"]),
            baselines=baselines))
    return verdicts


def table_abstention(verdicts: list[AbstentionVerdict]) -> str:
    lines = [
        "## Secondary hypothesis: does the trigger beat its baselines on AURC?",
        "",
        "Pre-registration (CONTRIBUTING §9, secondary confirmatory): the grounded-abstention",
        "trigger beats confidence and semantic-entropy baselines on AURC. AURC is a risk",
        "measure, so the trigger has to come in below every baseline.",
        "",
        "| Dataset | Trigger AURC | Best baseline | Margin | Holds |",
        "| --- | ---: | --- | ---: | --- |",
    ]
    for v in verdicts:
        best = v.best_baseline
        baseline = "none committed" if best is None else f"{best[0]} = {best[1]:.4f}"
        margin = "n/a" if v.margin is None else f"{v.margin:+.4f}"
        lines.append(f"| {v.dataset} | {v.trigger_aurc:.4f} | {baseline} "
                     f"| {margin} | {'yes' if v.holds else '**no**'} |")
    if any(not v.holds for v in verdicts):
        lines += ["", "- A positive margin means the trigger is worse than the baseline it "
                      "was pre-registered to beat. This hypothesis does not currently hold, "
                      "and the paper should report it as a null rather than omit it."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- figures


def commitment_distributions(records: list[dict]) -> dict[str, dict]:
    """Per-case commitment depth split by the causal label, one record per dataset.

    Read from the committed `per_case.json`, the only place the per-case values survive:
    the run records keep medians. Depth is normalised by the model's layer count so a
    34-layer and a 62-layer model are on one axis.

    Records of a lane that share no case are pooled; a record whose cases are already
    represented is skipped. The train, val and test full-split records are disjoint, so
    they are one distribution split three ways, while the n300 records are subsamples of
    those same splits and would otherwise count their cases twice.

    The three-way partition is applied through `trajectory.stored_commitment_depth`, the
    same rule the primary test is recomputed with, because `per_case.json` stores the raw
    field and the raw field is not a depth. Plotting it puts a third of the MIMIC cases at
    depth 0 and reads as "a third of cases commit before layer 1", which is the exact
    misreading #241 is about.
    """
    per_record = []
    for r in records:
        cases = per_case_rows(r["dir"])
        if not (cases and isinstance(cases[0], dict)
                and {"commitment_layer", "image_ignoring"} <= set(cases[0])):
            continue
        ignoring, grounded, never_diverged = commitment_groups(cases, relative=True)
        if not (ignoring.size and grounded.size):
            continue
        per_record.append({
            "dataset": r["dataset"], "run_id": r["run_id"], "n_cases": len(cases),
            "case_ids": {str(c.get("case_id", i)) for i, c in enumerate(cases)},
            "never_diverged": never_diverged,
            "ignoring": [float(v) for v in ignoring],
            "grounded": [float(v) for v in grounded]})
    return _pool_disjoint(per_record)


def _pool_disjoint(per_record: list[dict]) -> dict[str, dict]:
    """Pool the records of a lane that share no case, largest first.

    The train, val and test full-split records are disjoint (verified: no shared case_id),
    so they are one distribution split three ways rather than three views of the same
    cases, and taking only the largest would draw the grounded curve from 14 cases where
    32 are committed. The n300 records *are* subsamples of those splits, and a record whose
    cases are already represented is skipped rather than counted twice.
    """
    pooled: dict[str, dict] = {}
    for entry in sorted(per_record, key=lambda e: -e["n_cases"]):
        acc = pooled.setdefault(entry["dataset"], {
            "runs": [], "case_ids": set(), "never_diverged": 0,
            "ignoring": [], "grounded": []})
        if entry["case_ids"] & acc["case_ids"]:
            continue
        acc["runs"].append(entry["run_id"])
        acc["case_ids"] |= entry["case_ids"]
        acc["never_diverged"] += entry["never_diverged"]
        acc["ignoring"] += entry["ignoring"]
        acc["grounded"] += entry["grounded"]
    return {k: v for k, v in pooled.items() if v["ignoring"] and v["grounded"]}


def probe_curves(files: list[Path], superseded: set[Path]) -> dict[str, list[float]]:
    """Per-layer probe AUROC curves, best architecture per current record."""
    curves: dict[str, list[float]] = {}
    for path in _current_json(files, superseded):
        if path.name != "summary.json":
            continue
        payload = _load(path)
        sweep = payload.get("architecture_sweep") if isinstance(payload, dict) else None
        if not isinstance(sweep, dict):
            continue
        best = None
        for entry in sweep.values():
            if isinstance(entry, dict) and isinstance(entry.get("auroc_curve"), list):
                if best is None or entry.get("best_auroc", 0) > best.get("best_auroc", 0):
                    best = entry
        if best:
            label = f"{path.relative_to(RESULTS).parts[0]} ({best['name']})"
            curves[label] = [float(v) for v in best["auroc_curve"]]
    return curves


def risk_coverage(files: list[Path], superseded: set[Path]) -> dict:
    """One risk-coverage curve set with its baselines, from the largest committed run.

    Baselines that are numerically identical are merged into one series. On the MIMIC
    findings, `one_minus_confidence_deferral` and `max_softmax` agree to every digit, so
    drawing both would hide one line exactly under another and imply two baselines were
    beaten where there is one.
    """
    candidates = []
    for path in _current_json(files, superseded):
        if path.parent.name != "metrics" or path.name == "summary.json":
            continue
        payload = _load(path)
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, dict):
            continue
        curves = {}
        for name, entry in results.items():
            if not isinstance(entry, dict):
                continue
            coverage, risk = entry.get("coverage"), entry.get("risk")
            if isinstance(coverage, list) and isinstance(risk, list):
                curves[name] = {"coverage": [float(c) for c in coverage],
                                "risk": [float(v) for v in risk],
                                "aurc": float(entry.get("aurc", float("nan")))}
        # the trigger has to be one of the plotted curves, not merely present in `results`:
        # a record with baselines but no trigger curve is not this figure
        if "probe_1_minus_p_ignoring" in curves:
            candidates.append({"title": path.stem, "n_test": payload.get("n_test"),
                               "curves": _merge_identical(curves),
                               "aurc": curves["probe_1_minus_p_ignoring"]["aurc"]})
    if not candidates:
        return {}
    # The median finding by trigger AURC. Every finding shares the same n, so picking the
    # first alphabetically is arbitrary, and picking the best or worst is cherry-picking.
    candidates.sort(key=lambda c: (c["aurc"], c["title"]))
    return candidates[len(candidates) // 2]


def _merge_identical(curves: dict) -> dict:
    """Collapse series whose risk curve is identical, keeping both names in the label."""
    merged: dict[str, dict] = {}
    for name, curve in curves.items():
        key = (tuple(curve["risk"]), tuple(curve["coverage"]))
        for existing_name, existing in merged.items():
            if (tuple(existing["risk"]), tuple(existing["coverage"])) == key:
                merged[existing_name] = {**existing,
                                         "aliases": existing.get("aliases", []) + [name]}
                break
        else:
            merged[name] = curve
    return merged


def figure_data(records: list[dict], files: list[Path], superseded: set[Path]) -> dict:
    """What each figure is drawn from, keyed by figure name."""
    return {"commitment-distributions": commitment_distributions(records),
            "probe-layer-curve": probe_curves(files, superseded),
            "risk-coverage": risk_coverage(files, superseded)}


def figure_manifest(data: dict) -> str:
    """A digest of the inputs behind each committed figure.

    `--check` compares this rather than the PNGs. A PNG is not reproducible byte for byte:
    it embeds the Matplotlib version, and the `figures` extra permits any release from 3.7,
    so a comparison of the images would fail on a version bump and pass on a figure whose
    inputs have vanished. The digest moves only when the numbers move.
    """
    payload = {name: {"sha256": _digest(block), "series": sorted(_series(block))}
               for name, block in sorted(data.items()) if block}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _digest(block) -> str:
    """A stable hash of one figure's data, with sets rendered in a fixed order."""
    return hashlib.sha256(
        json.dumps(block, sort_keys=True, default=lambda o: sorted(o)
                   if isinstance(o, (set, frozenset)) else repr(o)).encode()
    ).hexdigest()


def _series(block) -> list[str]:
    """The named series a figure draws, so the manifest is readable and not only a hash."""
    if not isinstance(block, dict):
        return []
    curves = block.get("curves")
    if isinstance(curves, dict):
        return [str(k) for k in curves]
    return [str(k) for k in block]


def write_figures(out: Path, data: dict) -> list[str]:
    try:
        import matplotlib
    except ImportError as exc:
        raise SystemExit("figures need matplotlib: pip install -e '.[figures]' "
                         "(or pass --no-figures)") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # loaded by path, not by name: sys.path[0] is scripts/ only when this file is the
    # entry point, and the tests import it as a module
    spec = importlib.util.spec_from_file_location(
        "modalens_figures", Path(__file__).resolve().parent / "figures.py")
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)

    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fn in (("commitment-distributions", figures.figure_commitment),
                     ("probe-layer-curve", figures.figure_probe_curve),
                     ("risk-coverage", figures.figure_risk_coverage)):
        if not data.get(name):
            continue
        fig = fn(plt, data[name])
        path = out / f"{name}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path.name)
    return written


# --------------------------------------------------------------------------- main


def build_tables(records: list[dict], files: list[Path]) -> str:
    superseded = superseded_dirs(files, records)
    header = ("<!-- Generated by scripts/build_paper_results.py. Do not edit by hand. -->\n"
              "\n# Pre-registered results\n\n"
              "Assembled from committed run records, superseded records excluded.\n"
              "Regenerate with `python scripts/build_paper_results.py`.\n")
    tests, unrecorded, dropped = collect_primary_tests(records, files)
    family, sensitivity = select_family(tests)
    rate_data, rate_skipped = rate_rows(records)
    parts = [header,
             table_primary(family, sensitivity, unrecorded, dropped),
             table_rates(rate_data, rate_skipped),
             table_abstention(abstention_verdicts(files, superseded))]
    return "\n\n".join(parts).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if the tables or the figure inputs are stale")
    ap.add_argument("--no-figures", action="store_true", help="skip the matplotlib step")
    ap.add_argument("--out", type=Path, default=PAPER)
    args = ap.parse_args()

    files = tracked_files()
    records = load_current_records(files)
    data = figure_data(records, files, superseded_dirs(files, records))
    targets = {args.out / "RESULTS.md": build_tables(records, files),
               args.out / "figures" / "manifest.json": figure_manifest(data)}

    if args.check:
        stale = [p for p, want in targets.items()
                 if not p.is_file() or p.read_text() != want]
        for path in stale:
            print(f"{path} is stale; run scripts/build_paper_results.py", file=sys.stderr)
        if stale:
            return 1
        print(f"{args.out} is up to date")
        return 0

    # the manifest is only written with the figures it describes; writing it after
    # --no-figures would mark stale PNGs as current
    if args.no_figures:
        del targets[args.out / "figures" / "manifest.json"]
    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    for path, text in targets.items():
        path.write_text(text)
    written = [] if args.no_figures else write_figures(args.out / "figures", data)
    print(f"wrote {args.out / 'RESULTS.md'}"
          + (f" and {len(written)} figures: {', '.join(written)}" if written else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

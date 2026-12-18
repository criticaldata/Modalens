"""The supplement must report the whole corpus, not a selection of it, and read as a paper.

Two failures are guarded. The quiet one: a record whose task string stops matching any theme
would simply vanish from the supplement, and nothing about the output would look wrong. So
the coverage property is asserted against the real committed corpus. The loud one, which a
reviewer actually raised: internal job slugs in the Arm column, `n/r` cells nobody defined,
and captions promising what the columns do not show. Those are pinned here too, on the real
output, so a new record or a caption edit cannot bring them back.

Pure `json` and `pathlib`, no torch, so this runs in the CI environment that #463 measured.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_supplementary_tables as sup  # noqa: E402  (path set above)

# The token shapes a reviewer read as internal notes in the Arm column. `fix`, `guarded`
# and friends are job-slug vocabulary; `gl03`, `sm04`, `exp-s39` are workflow prefixes;
# `fullN` and `n300` are sample-size shorthands from directory names.
INTERNAL_TOKEN = re.compile(r"(fix|guarded|gl0\d|fullN|n\d{3}|sm0\d|exp-[a-z]\d+)")


@pytest.fixture(scope="module")
def entries():
    try:
        return sup.current_entries()
    except SystemExit as exc:  # git unavailable
        pytest.skip(f"corpus not enumerable here: {exc}")


@pytest.fixture(scope="module")
def rendered(entries):
    return sup.build(entries)


def _tables(text: str) -> dict[str, str]:
    """The rendered LaTeX of each table, keyed by theme."""
    out = {}
    for block in re.findall(r"\\begin\{table\}.*?\\end\{table\}", text, flags=re.S):
        key = re.search(r"\\label\{tab:sup-([a-z]+)\}", block).group(1)
        out[key] = block
    return out


def _caption(block: str) -> str:
    return re.search(r"\\caption\{(.*)\}\n\\label", block, flags=re.S).group(1)


def _body_rows(block: str) -> list[list[str]]:
    body = block.split("\\midrule\n", 1)[1].split("\n\\bottomrule", 1)[0]
    return [[c.strip() for c in line[:-2].split(" & ")] for line in body.splitlines()]


def test_every_current_record_is_reported_exactly_once(entries):
    """No record may fall out of the supplement, and none may be double-counted."""
    buckets = sup.classify(entries)
    seen = [e["run_id"] for bucket in buckets.values() for e in bucket]
    assert len(seen) == len(entries), (
        f"{len(entries)} current records but {len(seen)} table rows; "
        "a record matched no theme or matched two"
    )
    assert len(set(seen)) == len(seen), "a record was placed in two tables"
    assert set(seen) == {e["run_id"] for e in entries}


def test_the_last_theme_is_a_catch_all():
    """The completeness property above rests on this, so it is pinned separately."""
    assert sup.TABLES[-1][2] == r".*"


def test_superseded_records_are_excluded(entries):
    """Reporting a run and its replacement side by side is worse than reporting neither."""
    ids = {e["run_id"] for e in entries}
    superseded = set()
    for entry in entries:
        value = entry["record"].get("supersedes")
        if isinstance(value, str):
            superseded.add(value)
        elif isinstance(value, list):
            superseded.update(v for v in value if isinstance(v, str))
    assert not (ids & superseded), sorted(ids & superseded)


def test_a_missing_metric_is_not_rendered_as_zero():
    """`n/r` and `0.000` are different claims and the corpus contains both."""
    assert sup.fmt(None) == sup.MISSING
    assert sup.fmt(0.0) == "0.000"
    assert sup.fmt(0) == "0"
    assert sup._first({"a": None}, ("a",)) is None
    assert sup._first({"a": 0.0}, ("a",)) == 0.0


def test_dotted_keys_reach_nested_metrics_lists_and_encoded_strings():
    """Several lanes nest their headline, some keep it in a list, one encodes it as JSON."""
    nested = {"pooled_flip_rate": {"rate": 0.42}, "buckets": [{"r": 0.1}, {"r": 0.9}],
              "table": '[{"t": 0.0, "v": [0.0]}, {"t": 1.0, "v": [0.2]}]',
              "by_temp": {"1.0": {"floor": 0.4}}}
    assert sup._dig(nested, "pooled_flip_rate.rate") == 0.42
    assert sup._dig(nested, "pooled_flip_rate.missing") is None
    assert sup._dig(nested, "absent.rate") is None
    assert sup._dig(nested, "buckets.0.r") == 0.1
    assert sup._dig(nested, "buckets.-1.r") == 0.9
    assert sup._dig(nested, "buckets.5.r") is None
    assert sup._dig(nested, "table.1.v.0") == 0.2
    assert sup._dig(nested, "by_temp.1.0.floor") == 0.4


def test_latex_special_characters_are_escaped():
    assert sup.tex_escape("text_only") == "text\\_only"
    assert "\\&" in sup.tex_escape("a & b")


def test_the_audit_mode_exits_zero_when_coverage_is_complete(entries):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_supplementary_tables.py"), "--audit"],
        cwd=ROOT, capture_output=True, text=True)
    if "not usable here" in result.stderr:
        pytest.skip("git unavailable")
    expected = 1 if sup.unresolved_entries() or sup.ambiguous_assignments(entries) else 0
    assert result.returncode == expected, result.stdout + result.stderr
    assert "assigned to a table" in result.stdout


def test_no_em_dashes_in_the_generated_output(rendered):
    """House rule, and a generated file is the easiest place for one to slip in."""
    assert "\u2014" not in rendered


def test_malformed_summary_fails_loudly(tmp_path):
    d = tmp_path / "run" / "metrics"
    d.mkdir(parents=True)
    (d / "summary.json").write_text("{not-json")
    entry = {"dir": d.parent, "record": {}, "run_id": "run", "dataset": "slake"}
    with pytest.raises(SystemExit, match="not valid JSON"):
        sup.metrics_for(entry)


def test_overlapping_themes_are_reported_but_first_match_is_deterministic():
    entry = {"record": {"task": "tuned lens training and lens agreement"},
             "run_id": "r", "dataset": "d"}
    matches = sup.matching_themes(entry)
    assert set(matches) == {"lenstrain", "lenseval"}
    assert list(sup.ambiguous_assignments([entry])) == ["r"]
    order = [spec[0] for spec in sup.TABLES]
    first = min(matches, key=order.index)
    assert sup.classify([entry])[first] == [entry]


def test_every_ambiguous_record_is_pinned_with_a_reason(entries):
    """No record's table may be decided by the order the specs happen to be written in."""
    assert sup.ambiguous_assignments(entries) == {}


def test_no_pin_is_vacuous_or_dangling(entries):
    """A pin must name a real record, a real theme, and a record that is actually ambiguous."""
    themes = {spec[0] for spec in sup.TABLES}
    known = {e["run_id"]: e for e in entries}
    for run_id, (theme, reason) in sup.THEME_PINS.items():
        assert run_id in known, f"{run_id} is pinned but is not a current record"
        assert theme in themes, f"{run_id} is pinned to unknown theme {theme}"
        assert reason.strip(), f"{run_id} is pinned with no reason"
        overlaps = sup.matching_themes(known[run_id])
        assert len(overlaps) > 1, (
            f"{run_id} matches only {overlaps}; its pin is vacuous and should be dropped")
        assert theme in overlaps, (
            f"{run_id} is pinned to {theme}, which its task does not match: {overlaps}")


def test_pinning_decides_the_table(entries):
    buckets = sup.classify(entries)
    for run_id, (theme, _reason) in sup.THEME_PINS.items():
        assert any(e["run_id"] == run_id for e in buckets[theme]), (
            f"{run_id} is pinned to {theme} but was not classified there")
        for other, bucket in buckets.items():
            if other != theme:
                assert not any(e["run_id"] == run_id for e in bucket), (
                    f"{run_id} appears in {other} as well as its pinned {theme}")


def _steering_column_sets() -> list[dict[str, tuple]]:
    """The steering theme's own columns and the merged `steer` table that actually prints it."""
    theme = next(spec for spec in sup.TABLES if spec[0] == "steering")[3]
    merged = sup.MERGED["steer"][2]
    return [{col[0]: col[1] for col in cols if isinstance(col, tuple)} for cols in (theme, merged)]


def test_steering_table_reads_the_slake_driver_cells(entries):
    """The SLAKE steering driver writes `flip_rate` per scale where the VQA-RAD driver
    writes `flip_among_ignoring`; the table printed n/r for every SLAKE sweep until it
    read both. Pinned on the committed corrected-readout record (#173), whose ten cells
    are identical for the DOM and random directions, so flip 0.388, selective 0.0 and
    random flip 0.388 are the numbers a reader must find in the supplement."""
    run_id = "20260905T224024Z-slake-steering-l61-relative-hi-829ce975-seed0"
    entry = next((e for e in entries if e["run_id"] == run_id), None)
    if entry is None:
        pytest.skip(f"{run_id} is not in the current corpus")
    metrics = sup.metrics_for(entry)
    for cols in _steering_column_sets():
        assert sup._first(metrics, cols["Flip"]) == pytest.approx(0.3878)
        assert sup._first(metrics, cols["Selective flip"]) == pytest.approx(0.0)
        assert sup._first(metrics, cols["Random flip"]) == pytest.approx(0.3878)


def test_steering_table_prefers_the_vqarad_field_when_both_are_present():
    """`flip_rate` is the last candidate, so a record carrying the older field is unchanged."""
    metrics = {"steering_diff_of_means": [
                   {"scale": 1, "flip_among_ignoring": 0.2, "flip_rate": 0.9, "degradation": 0.1}],
               "null_random_direction": [
                   {"scale": 1, "flip_among_ignoring": 0.05, "flip_rate": 0.8, "degradation": 0.0}]}
    for cols in _steering_column_sets():
        assert sup._first(metrics, cols["Flip"]) == pytest.approx(0.2)
        assert sup._first(metrics, cols["Selective flip"]) == pytest.approx(0.1)
        assert sup._first(metrics, cols["Random flip"]) == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# The coverage rule: rows, then columns, then tables. Pinned on synthetic specs so
# the rule is tested apart from what the corpus happens to contain today.
# ---------------------------------------------------------------------------

def _spec(columns):
    return ("t", "caption", r".*", columns)


def _entry(run_id, metrics):
    return {"run_id": run_id, "dataset": "slake", "dir": Path("/nonexistent") / run_id,
            "record": {"task": "t", "metrics": metrics}}


def _header(block: str) -> list[str]:
    return block.split("\\toprule\n", 1)[1].split(" \\\\", 1)[0].split(" & ")


def _section_prose(text: str, title: str) -> str:
    """The paragraphs of one section: what follows its heading, before its first table."""
    start = text.index(f"\\section{{{title}}}") + len(f"\\section{{{title}}}")
    rest = text[start:]
    cut = min(i for i in (rest.find("\\begin{table}"), rest.find("\\section{"), len(rest))
              if i >= 0)
    return rest[:cut]


def _prose(text: str) -> str:
    return "\n".join(_section_prose(text, title) for title in SECTION_TITLES)


SECTION_TITLES = [title for _key, title, _lead in sup.SECTIONS]


@pytest.fixture(autouse=True)
def _fresh_metrics_cache():
    """Synthetic entries reuse directory names across tests; the cache must not carry over."""
    sup._METRICS_CACHE.clear()
    yield
    sup._METRICS_CACHE.clear()


def test_a_row_with_no_evidence_is_dropped_and_counted(monkeypatch):
    """A row that is nothing but its case count reports that a run exists, not what it found."""
    columns = (sup.N, ("A", ("a",), 3), ("B", ("b",), 3))
    monkeypatch.setattr(sup, "TABLES", (_spec(columns),))
    full = _entry("full", {"n_cases": 10, "a": 0.5, "b": 0.5})
    countonly = _entry("countonly", {"n_cases": 10})
    kept, stats = sup.prune({"t": [full, countonly]})
    assert [e["run_id"] for e in kept["t"]] == ["full"]
    assert stats["empty_rows"] == 1
    assert stats["dropped_tables"] == []


def test_a_measured_zero_is_evidence_and_keeps_its_row(monkeypatch):
    """`0.000` is a measurement. Only `n/r` is an absence, and the rule must not confuse them."""
    columns = (sup.N, ("A", ("a",), 3), ("B", ("b",), 3))
    monkeypatch.setattr(sup, "TABLES", (_spec(columns),))
    kept, stats = sup.prune({"t": [_entry("zero", {"n_cases": 3, "a": 0.0, "b": 0.0})]})
    assert [e["run_id"] for e in kept["t"]] == ["zero"]
    assert stats["empty_rows"] == 0


def test_a_table_with_no_surviving_row_is_dropped_with_a_reason(monkeypatch):
    columns = (sup.N, ("A", ("a",), 3), ("B", ("b",), 3))
    monkeypatch.setattr(sup, "TABLES", (_spec(columns),))
    kept, stats = sup.prune({"t": [_entry("x", {"n_cases": 1}), _entry("y", {"n_cases": 2})]})
    assert kept == {}
    assert stats["empty_rows"] == 2
    assert len(stats["dropped_tables"]) == 1
    key, reason = stats["dropped_tables"][0]
    assert key == "t" and "no row reported a metric" in reason


def test_a_row_emptied_by_the_column_rule_is_dropped_too(monkeypatch):
    """Dropping a column can leave a row with nothing; the row rule runs again."""
    columns = (sup.N, ("A", ("a",), 3), ("B", ("b",), 3), ("C", ("c",), 3))
    monkeypatch.setattr(sup, "TABLES", (_spec(columns),))
    rows = [_entry(f"r{i}", {"n_cases": 5, "a": 0.1, "b": 0.2}) for i in range(3)]
    rows.append(_entry("only_c", {"n_cases": 5, "c": 0.9}))
    kept, stats = sup.prune({"t": rows})
    assert [e["run_id"] for e in kept["t"]] == ["r0", "r1", "r2"]
    assert stats["empty_rows"] == 1
    assert ("t", "C", 3, 4) in stats["dropped_columns"]


def test_a_table_with_fewer_than_two_informative_columns_is_dropped(monkeypatch):
    """One metric column beside the case count is a list, not a table."""
    columns = (sup.N, ("A", ("a",), 3), ("B", ("b",), 3), ("C", ("c",), 3))
    monkeypatch.setattr(sup, "TABLES", (_spec(columns),))
    rows = [_entry(f"thin{i}", {"n_cases": 5, "a": 0.1}) for i in range(4)]
    kept, stats = sup.prune({"t": rows})
    assert kept == {}
    assert stats["rows_in_dropped_tables"] == 4
    assert "only 1 informative column" in stats["dropped_tables"][0][1]


def test_a_count_only_theme_treats_its_counts_as_evidence(monkeypatch):
    """`mining` and `lenstrain` have no case-count column; there every column is the subject."""
    columns = (("Pool", ("n_pool",), 0), ("Usable", ("usable_cases",), 0))
    monkeypatch.setattr(sup, "TABLES", (_spec(columns),))
    kept, _stats = sup.prune({"t": [_entry("m", {"n_pool": 400, "usable_cases": 20})]})
    assert len(kept["t"]) == 1
    assert sup.evidence_positions(columns) == [0, 1]


def test_the_thresholds_are_named_constants():
    assert 0 < sup.MAX_COLUMN_MISSING_FRACTION < 1
    assert sup.MIN_INFORMATIVE_COLUMNS >= 2
    assert sup.SAMPLE_SIZE_HEADINGS == frozenset({"$n$"})


def test_pruning_does_not_weaken_the_coverage_guarantee(entries):
    """Pruning is a rendering decision. Classification still covers the whole corpus."""
    buckets = sup.classify(entries)
    assert sum(len(v) for v in buckets.values()) == len(entries)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_supplementary_tables.py"), "--audit"],
        cwd=ROOT, capture_output=True, text=True)
    if "not usable here" in result.stderr:
        pytest.skip("git unavailable")
    assert f"current records: {len(entries)}   assigned to a table: {len(entries)}" \
        in result.stdout


# ---------------------------------------------------------------------------
# What a reviewer sees. These run on the real rendered output.
# ---------------------------------------------------------------------------

def test_no_arm_cell_carries_an_internal_token(entries, rendered):
    """Every Arm cell is a readable phrase; every label of every current record as well."""
    for entry in entries:
        label = sup.variant_of(entry)
        assert not INTERNAL_TOKEN.search(label), (entry["dir"].name, label)
        assert not re.match(r"^\d{8}T\d{4,6}Z", label), label
        assert label.strip(), entry["run_id"]
    for key, block in _tables(rendered).items():
        for row in _body_rows(block):
            for cell in row[:2]:
                assert not INTERNAL_TOKEN.search(cell), (key, cell)


def test_no_internal_status_or_hardware_string_reaches_an_arm_label(entries):
    banned = ("complete_selective_ceiling_fail", "machine_side_complete",
              "same 2 bytes, float32 range")
    for entry in entries:
        label = sup.variant_of(entry)
        for bad in banned:
            assert bad.lower() not in label.lower(), label
        assert label.strip().upper() not in {"CPU", "GPU", "CUDA"}, label


def test_the_fallback_derivation_reads_as_prose():
    """A record with no entry in ARM_LABELS still gets a label with no slug vocabulary."""
    cpu = {"record": {"task": "commitment analysis on MIMIC-CXR (CPU)"}, "run_id": "r",
           "dataset": "mimic-cxr",
           "dir": Path("/x/20260722T2000Z-mimic-dev-commitment-logitlens-n300")}
    assert sup.variant_of(cpu) == "dev settling logit lens 300-case sample"
    aside = {"record": {"task": "store bfloat16 as uint16 (same 2 bytes, float32 range) and "
                                "re-cache"},
             "run_id": "r", "dataset": "mimic-cxr", "dir": Path("/x/403-residual-overflow-audit")}
    assert sup.variant_of(aside) == "residual overflow audit"
    real = {"record": {"task": "prompt sensitivity on MIMIC-CXR (direct_yesno)"},
            "run_id": "r", "dataset": "mimic-cxr", "dir": Path("/x/whatever")}
    assert sup.variant_of(real) == "direct yesno"
    slug = {"record": {"task": "SLAKE swap-severity dose-response with partitioned commitment"},
            "run_id": "r", "dataset": "slake",
            "dir": Path("/x/20260802T135500Z-slake-exp-s39-dose-partition-seed0")}
    assert sup.variant_of(slug) == "dose partition"
    for label in (sup.variant_of(cpu), sup.variant_of(aside), sup.variant_of(slug)):
        assert not INTERNAL_TOKEN.search(label), label


def test_every_arm_label_names_a_current_record(entries):
    """A stale label is a label nobody checks; the table must not outlive its records."""
    dirs = {e["dir"].name for e in entries}
    stale = sorted(set(sup.ARM_LABELS) - dirs)
    assert not stale, stale


def test_blank_caption_names_the_condition_not_a_text_prior(rendered):
    caption = _caption(_tables(rendered)["blank"])
    assert "blank-image condition (image tokens present, content blank)" in caption.lower()
    assert "pure-text prior" not in caption


def test_the_catch_all_is_inventoried_and_never_printed(entries, rendered):
    """Raw run inventories go to the CSV; the catch-all duplicates it and is not printed."""
    assert sup.TABLES[-1][0] == sup.CATCH_ALL
    assert sup.CATCH_ALL not in _tables(rendered)
    rows = {r["run"]: r for r in sup.inventory_rows(entries)}
    for entry in sup.classify(entries)[sup.CATCH_ALL]:
        assert rows[entry["run_id"]]["printed"] == "no"
        # Two kinds of record land here and the inventory has to tell them apart: a run
        # nothing claimed, and one deliberately withheld because the main text reports it
        # or its readout is known bad.
        expected = "not printed" if entry["run_id"] in sup.NOT_PRINTED else sup.CATCH_ALL
        assert rows[entry["run_id"]]["table"] == expected


def test_every_withheld_record_is_inventoried_with_its_reason(entries):
    """A record kept out of the tables says so in the inventory and carries a reason here."""
    rows = {r["run"]: r for r in sup.inventory_rows(entries)}
    current = {e["run_id"] for e in entries}
    for run_id, reason in sup.NOT_PRINTED.items():
        if run_id not in current:
            continue
        assert rows[run_id]["printed"] == "no"
        assert rows[run_id]["section"] == "not printed"
        assert len(reason.split()) >= 6


def test_no_column_more_than_half_missing_survives_in_the_output(rendered):
    for key, block in _tables(rendered).items():
        rows = _body_rows(block)
        width = len(rows[0])
        for i in range(width):
            missing = sum(1 for r in rows if r[i] == sup.MISSING)
            assert missing / len(rows) <= sup.MAX_COLUMN_MISSING_FRACTION, (key, i)


# ---------------------------------------------------------------------------
# The third review: sections, terminology, caption completeness, the named tables and the
# machine-readable inventory. These run on the real rendered output.
# ---------------------------------------------------------------------------

# Internal workflow vocabulary and the mechanistic terms the main text declines to support.
# Checked over everything the reader sees: preamble, section leads, headers, cells, captions.
BANNED_IN_OUTPUT = re.compile(
    r"\blanes?\b|\bspine\b|replacement bar|committed record|run record|image[- ]ignoring|"
    r"\bgrounded\b|\bcommitment\b|\bcommit\b|decision layer|information (is )?lost",
    re.IGNORECASE)


def _visible(text: str) -> str:
    """The rendered file without TeX comments and labels, which no reader sees."""
    lines = [ln for ln in text.splitlines() if not ln.startswith("%")]
    return re.sub(r"\\label\{[^}]*\}", "", "\n".join(lines))


def test_every_theme_is_assigned_to_exactly_one_section():
    keys = [spec[0] for spec in sup.TABLES]
    assert set(sup.THEME_SECTION) == set(keys), set(sup.THEME_SECTION) ^ set(keys)
    sections = {key for key, _t, _l in sup.SECTIONS}
    assert set(sup.THEME_SECTION.values()) <= sections
    assert sup.THEME_SECTION[sup.CATCH_ALL] == "failed"


def test_no_internal_or_mechanistic_vocabulary_reaches_the_page(rendered):
    hits = sorted({m.group(0).lower() for m in BANNED_IN_OUTPUT.finditer(_visible(rendered))})
    assert not hits, hits


def test_interval_triples_print_as_point_and_interval_and_never_as_missing():
    assert sup.fmt([0.9771, 0.9543, 0.9943]) == "0.977 [0.954, 0.994]"
    assert sup.fmt([1, 0, 2], 0) == "1 [0, 2]"
    assert sup.fmt([0.5, "a", 0.6]) != sup.MISSING
    diff = sup._difference("r.rate", "d.rate")
    assert abs(diff({"r": {"rate": [0.9, 0.8, 1.0]}, "d": {"rate": [0.7, 0.6, 0.8]}}) - 0.2) < 1e-9
    assert diff({"r": {"rate": [0.9, 0.8, 1.0]}}) is None
    assert sup._first({"a": None}, (diff, "a")) is None


def test_the_inventory_lists_every_current_record_once(entries, tmp_path):
    rows = sup.inventory_rows(entries)
    assert len(rows) == len(entries)
    assert {r["run"] for r in rows} == {e["run_id"] for e in entries}
    assert all(set(r) == set(sup.INVENTORY_COLUMNS) for r in rows)
    assert all(r["arm"].strip() and r["dataset"] in set(sup.DATASET_LABELS.values())
               for r in rows)
    assert {r["printed"] for r in rows} == {"yes", "no"}
    kept, _stats = sup.prune(sup.classify(entries))
    printed = {e["run_id"] for key in sup.printed_themes(kept) for e in kept[key]}
    assert {r["run"] for r in rows if r["printed"] == "yes"} == printed
    for r in rows:
        assert not INTERNAL_TOKEN.search(r["arm"]), r
        assert "\u2014" not in r["arm"] and "\u2014" not in str(r["headline_metric"])
    out = tmp_path / "supplementary_tables.tex"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_supplementary_tables.py"),
         "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    csv_path = tmp_path / sup.INVENTORY_NAME
    assert csv_path.is_file()
    import csv
    with csv_path.open() as handle:
        read = list(csv.DictReader(handle))
    assert len(read) == len(entries)
    assert read[0].keys() == set(sup.INVENTORY_COLUMNS)
    assert "listed in the run inventory beside this file" in out.read_text()
    assert sup.INVENTORY_NAME not in out.read_text()


def test_noise_caption_says_greedy_floor_is_zero_by_construction(rendered):
    caption = _caption(_tables(rendered)["noise"])
    assert "greedily" in caption and "zero by construction" in caption


def test_every_caption_states_sample_and_uncertainty_within_budget(rendered):
    """The review's bar for a retained table, checked on every retained table: the caption
    says what the brackets in its cells are, and only when a cell has one; the sample phrase
    prints only where no column carries the sample."""
    assert sup.CAPTION_MAX_WORDS == 50
    for key, block in _tables(rendered).items():
        caption = _caption(block)
        body = block.split("\\midrule\n", 1)[1].split("\n\\bottomrule", 1)[0]
        if "[" in body:
            assert re.search(r"Brackets: .*intervals.*; unbracketed cells have none\.$",
                             caption), key
        else:
            assert caption.endswith("No intervals were computed."), key
        assert ("Per row: " in caption) == ("$n$" not in _header(block)), key
        assert sup.caption_words(caption) <= sup.CAPTION_MAX_WORDS, (
            key, sup.caption_words(caption))
        assert "n/r" not in caption, key


def test_captions_name_the_method_of_the_intervals_they_print(entries, rendered):
    """A caption names the method behind every bracket its table prints, one of the three
    the corpus uses, or says no interval was computed; "method not stated", "method not
    recorded" and a bare "none" never reach the page."""
    visible = _visible(rendered)
    for phrase in ("method not stated", "method not recorded", "Intervals: none."):
        assert phrase not in visible, phrase
    for key, block in _tables(rendered).items():
        caption = _caption(block)
        body = block.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
        if re.search(r"\[-?\d[\d.]*, -?\d[\d.]*\]", body):
            assert re.search(r"Brackets: .*\b(bootstrap|Wilson|normal-approximation)\b",
                             caption), key
            assert "not recorded" not in caption, key
        else:
            assert caption.endswith("No intervals were computed."), key
    # the map names current records only, each of which carries interval keys that name no
    # method (otherwise the entry is dead), with one of the three methods the corpus uses
    current = {e["run_id"]: e for e in entries}
    for run_id, method in sup.INTERVAL_METHODS.items():
        assert run_id in current, run_id
        assert method in (sup.BOOTSTRAP, sup.WILSON, sup.NORMAL), run_id
        assert sup.uncertainty_of(current[run_id]).named, run_id


def test_blank_caption_reports_agreement_only(rendered):
    caption = _caption(_tables(rendered)["blank"])
    assert "Agreement means only that the answer did not change" in caption
    assert not re.search(r"carr(ied|ying) (by|the) (the )?text|text carr", caption), caption
    assert not re.search(r"\bshows?\b", caption), caption
    assert "Agreement" in _tables(rendered)["blank"].split("\\midrule")[0]


def test_noise_caption_is_a_same_input_control_not_a_subtraction(rendered):
    caption = _caption(_tables(rendered)["noise"])
    assert "the temperature-1 floor is a same-input control" in caption
    assert "subtract" not in caption


def _synthetic(run_id, dataset, metrics, method=None, **record):
    return {"run_id": run_id, "dataset": dataset, "dir": Path("/nonexistent") / run_id,
            "record": {"task": "t", "metrics": metrics,
                       **({"method": method} if method else {}), **record}}


def test_caption_tail_reads_the_records_not_a_template(monkeypatch):
    boot = _synthetic("b", "slake", {"n_cases": 5, "prediction_flip_rate": 0.5,
                                     "prediction_flip_rate_ci95": [0.4, 0.6], "n_boot": 10000},
                      method={"prompt_version": "vqa-image-question-v1", "readout": "logit_lens"})
    wilson = _synthetic("w", "mimic-cxr", {"n_cases": 5, "prediction_flip_rate": 0.2,
                                           "flip_rate_ci95_wilson": [0.1, 0.3]},
                        method={"prompt_version": "mimic-perfinding-v1: x"})
    none = _synthetic("n", "vqa-rad", {"n_cases": 5, "prediction_flip_rate": 0.5})
    assert sup.uncertainty_of(boot) == ("95\\%", "bootstrap", 10000, True)
    assert sup.uncertainty_of(wilson) == ("95\\%", "Wilson", None, True)
    assert sup.uncertainty_of(none) == (None, None, None, False)
    # a statement in the record's limitations names a method and level its keys do not
    stated = _synthetic("s", "vqa-rad", {"n_cases": 5, "rate": [0.5, 0.4, 0.6]},
                        limitations=["n=52; every rate carries a bootstrap 95% CI."])
    assert sup.uncertainty_of(stated) == ("95\\%", "bootstrap", None, True)
    # a key that names an interval without its level names neither level nor method
    vague = _synthetic("v", "vqa-rad", {"n_cases": 5, "prediction_flip_rate": 0.5,
                                        "prediction_flip_rate_ci": [0.4, 0.6]})
    assert sup.uncertainty_of(vague) == (None, None, None, True)
    # a bare triple prints its bounds only when the record names an interval somewhere
    columns = (sup.N, ("Flip rate", ("rate",), 3))
    assert sup.row_cells(stated, columns) == ["5", "0.500 [0.400, 0.600]"]
    silent = _synthetic("q", "vqa-rad", {"n_cases": 5, "rate": [0.5, 0.4, 0.6]})
    assert sup.row_cells(silent, columns) == ["5", "0.500"]
    assert sup.row_cells(stated, columns, styled=True) == ["5", "50.00\\% [40.00, 60.00]"]
    assert sup.prompt_of(boot) == "image plus question, no report"
    assert sup.prompt_of(wilson).startswith("image, then the report")
    assert sup.prompt_of(none) == "image plus question, no report"
    assert sup.readout_of(boot) == "logit lens" and sup.readout_of(none) is None
    columns = (sup.N, ("Flip rate", (sup._with_interval("prediction_flip_rate", (
        "prediction_flip_rate_ci95", "flip_rate_ci95_wilson", "prediction_flip_rate_ci")),), 3))
    items = [{"entry": e, "label": e["run_id"], "metrics": e["record"]["metrics"]}
             for e in (boot, wilson, none)]
    tail = sup.caption_tail("mimicarms", items, columns)
    # every prompt is its dataset's default, so the line carries no prompt; the $n$ column
    # carries the sample; the two bracketed rows are named by dataset, the level said once
    assert tail == ("Brackets: 95\\% intervals (SLAKE, bootstrap, 10{,}000 draws; MIMIC-CXR, "
                    "Wilson); unbracketed cells have none.")
    assert sup.caption_tail("mimicarms", []) == ""
    # one method: named in full; a level the record does not state is never assumed
    mixed = sup.caption_tail("mimicarms", items[:1] + items[2:], columns)
    assert mixed == ("Brackets: 95\\% bootstrap intervals, 10{,}000 draws; unbracketed cells "
                     "have none.")
    # an interval whose method neither the record nor INTERVAL_METHODS names stops the build,
    # alone or beside a row that does name one: the caption never says "method not recorded"
    vague_items = [{"entry": vague, "label": "v", "metrics": vague["record"]["metrics"]}]
    with pytest.raises(SystemExit, match="INTERVAL_METHODS"):
        sup.caption_tail("mimicarms", vague_items, columns)
    with pytest.raises(SystemExit, match="INTERVAL_METHODS"):
        sup.caption_tail("mimicarms", vague_items + items[1:2], columns)
    # the map, which names the code that produced the interval, fills the method and level
    monkeypatch.setitem(sup.INTERVAL_METHODS, "v", sup.NORMAL)
    assert sup.uncertainty_of(vague) == ("95\\%", "normal-approximation", None, True)
    assert sup.caption_tail("mimicarms", vague_items, columns) == (
        "Brackets: 95\\% normal-approximation intervals; unbracketed cells have none.")
    assert sup.caption_tail("mimicarms", vague_items + items[1:2], columns) == (
        "Brackets: 95\\% intervals (VQA-RAD, normal-approximation; MIMIC-CXR, Wilson); "
        "unbracketed cells have none.")
    # the map never overrides a method the record states itself, and a record that names no
    # interval at all never consults it
    monkeypatch.setitem(sup.INTERVAL_METHODS, "w", sup.BOOTSTRAP)
    with pytest.raises(SystemExit, match="INTERVAL_METHODS"):
        sup.uncertainty_of(wilson)
    monkeypatch.delitem(sup.INTERVAL_METHODS, "w")
    monkeypatch.setitem(sup.INTERVAL_METHODS, "n", sup.BOOTSTRAP)
    assert sup.uncertainty_of(none) == (None, None, None, False)
    # a MIMIC-CXR record tagged with the family string is the default (the report-section
    # ablation carries the same tag); the same tag on OmniMedVQA is a departure and is named
    tagged = dict(wilson, record={"task": "t", "method": {"prompt_version": "vqa-image-question-v1"},
                                  "metrics": {"n_cases": 5}})
    assert sup.prompt_is_default(tagged)
    omni = {"run_id": "o", "dataset": "omnimedvqa", "dir": Path("/nonexistent/o"),
            "record": {"task": "t", "method": {"prompt_version": "vqa-image-question-v1"},
                       "metrics": {"n_cases": 5, "a": 0.5}}}
    assert not sup.prompt_is_default(omni)
    only = sup.caption_tail("mimicarms", [{"entry": omni, "label": "o", "metrics": {}}])
    assert only == "Prompt: image plus question, no report. No intervals were computed."
    # a table left with counts only says no interval was computed
    counts = sup.caption_tail("mining", items, columns=(("Pool", ("a",), 0),))
    assert counts == "No intervals were computed."
    # the one table without a sample-size column keeps its sample phrase
    kappa = sup.caption_tail("kappa", [{"entry": none, "label": "x", "metrics": {"kappa": 0.5}}])
    assert kappa == "Per row: 3{,}199 pairs per finding. No intervals were computed."


# ---------------------------------------------------------------------------
# The fourth review: no code on the page, word budgets, and the tables it named.
# ---------------------------------------------------------------------------

CODE_ON_THE_PAGE = re.compile(r"\\texttt\{|\d{8}T\d{6}Z|\.py\b|\.csv\b|\.json\b")


def test_no_code_or_run_identifier_reaches_the_page(rendered):
    """Run ids live in the inventory only; no file, script, flag or monospace token prints."""
    hits = sorted({m.group(0) for m in CODE_ON_THE_PAGE.finditer(rendered)})
    assert not hits, hits
    assert "\\texttt" not in sup.PREAMBLE
    for _key, _title, lead in sup.SECTIONS:
        assert not CODE_ON_THE_PAGE.search(lead), lead


def test_every_caption_is_within_the_word_budget(rendered):
    counts = {key: sup.caption_words(_caption(block)) for key, block in _tables(rendered).items()}
    over = {k: v for k, v in counts.items() if v > sup.CAPTION_MAX_WORDS}
    assert not over, over
    assert max(counts.values()) <= sup.CAPTION_MAX_WORDS


def test_every_caption_is_at_most_two_sentences_before_the_generated_line(rendered):
    for key, block in _tables(rendered).items():
        caption = _caption(block)
        cut = min(i for i in (caption.find("Prompt: "), caption.find("Readout: "),
                              caption.find("Per row: "), caption.find("Brackets: "),
                              caption.find("No intervals were computed.")) if i >= 0)
        hand = caption[:cut].strip()
        breaks = re.findall(r"\.\s+(?=[A-Z(\\$])", hand)
        assert len(breaks) <= 1, (key, hand)


def test_the_preamble_is_within_budget_and_states_each_dataset_readout():
    assert sup.PREAMBLE_MAX_WORDS == 120
    assert sup.caption_words(sup.PREAMBLE) <= sup.PREAMBLE_MAX_WORDS
    for phrase in ("MIMIC-CXR, yes/no from the first answer-token logits",
                   "OmniMedVQA, one of four option letters",
                   "VQA-RAD, SLAKE and ProbMed, yes/no from the final-token answer logits"):
        assert phrase in sup.PREAMBLE, phrase
    assert "throughout" not in sup.PREAMBLE


def test_definition_sensitivity_displays_the_median_range(rendered):
    block = _tables(rendered)["defsens"]
    head = block.split("\\toprule\n", 1)[1].split(" \\\\", 1)[0].split(" & ")
    assert "Median, min" in head and "Median, max" in head
    for row in _body_rows(block):
        cells = dict(zip(head, row))
        assert sup.MISSING not in (cells["Median, min"], cells["Median, max"]), row
        assert float(cells["Median, min"]) <= float(cells["Median, max"]), row
    assert "range of the median settling layer" in _caption(block)


def test_knockout_caption_names_the_every_layer_mask(rendered):
    caption = _caption(_tables(rendered)["knockout"])
    assert "masked at every layer" in caption and "most effective layer only" in caption
    assert "bound" not in caption



# ---------------------------------------------------------------------------
# The fifth review: lettered appendix sections, fewer and larger tables, prose where a
# table had one or two rows, short arm labels. These run on the real rendered output.
# ---------------------------------------------------------------------------

def test_the_builder_emits_the_tables_and_sentences_the_pruning_kept(entries, rendered):
    """Every kept unit prints once, as a table or as a sentence; the catch-all never does."""
    kept, stats = sup.prune(sup.classify(entries))
    tables = sup.printed_units(kept, "table")
    sentences = sup.printed_units(kept, "sentence")
    assert set(tables) | set(sentences) == set(kept)
    assert not set(tables) & set(sentences)
    assert sup.printed_themes(kept) == tables + sentences
    assert rendered.count("\\begin{table}") == len(tables)
    assert rendered.count("\\begin{table}") == rendered.count("\\end{table}")
    assert "Do not edit by hand" in rendered
    for key in tables:
        assert f"\\label{{tab:sup-{key}}}" in rendered
        assert stats["form"][key] == "table"
    for key in sentences:
        assert f"\\label{{tab:sup-{key}}}" not in rendered
        assert stats["form"][key] == "sentence"
    assert f"\\label{{tab:sup-{sup.CATCH_ALL}}}" not in rendered


def test_at_most_fourteen_tables_each_with_at_least_three_rows(rendered):
    """The reviewer's shape: fewer, larger tables."""
    assert sup.MAX_TABLES == 14 and sup.MIN_TABLE_ROWS == 3
    tables = _tables(rendered)
    assert 0 < len(tables) <= sup.MAX_TABLES, sorted(tables)
    short = {key: len(_body_rows(block)) for key, block in tables.items()
             if len(_body_rows(block)) < sup.MIN_TABLE_ROWS}
    assert not short, short


def test_a_table_under_the_row_floor_fails_loudly():
    columns = (sup.N, ("A", ("a",), 3), ("B", ("b",), 3))
    items = [{"entry": _entry("x", {"n_cases": 1, "a": 0.1, "b": 0.2}), "label": "x",
              "metrics": {"n_cases": 1, "a": 0.1, "b": 0.2}, "theme": "t", "group": None}]
    with pytest.raises(SystemExit, match="under 3"):
        sup.render_table("t", "caption", columns, items)


def test_the_five_sections_are_lettered_appendix_sections(rendered):
    """`\\section`, so the letters continue the paper's appendix; no protocol heading."""
    assert SECTION_TITLES == [
        "Cohort and labels", "Robustness of the main result", "Other datasets and models",
        "Exploratory mechanistic analyses", "Runs that did not yield an interpretable result"]
    positions = [rendered.index(f"\\section{{{title}}}") for title in SECTION_TITLES]
    assert positions == sorted(positions)
    assert rendered.count("\\section{") == 5
    assert "\\subsection" not in rendered
    for title in SECTION_TITLES:
        assert rendered.count(f"\\section{{{title}}}") == 1
    visible = _visible(rendered)
    assert "Protocol" not in visible and "Reading the tables" not in visible


def test_the_preamble_is_one_paragraph_at_the_top_of_the_first_section(rendered):
    first = _section_prose(rendered, SECTION_TITLES[0])
    paragraphs = [para for para in first.split("\n\n") if para.strip()]
    assert paragraphs[0].strip() == sup.PREAMBLE
    assert rendered.count("n/r: not reported") == 1
    assert rendered.index(sup.PREAMBLE) < rendered.index("\\begin{table}")
    assert not sup.PREAMBLE.startswith("\\")
    for term in ("Flip rate:", "Unchanged-answer rate:", "Settling layer:", "Never diverged:"):
        assert term in sup.PREAMBLE, term
    # the section's own paragraph follows, opening with its lead sentence
    assert paragraphs[1].startswith(sup.SECTIONS[0][2])


def test_every_table_sits_under_its_section(rendered):
    """Each printed table's label appears after its own section header and before the next."""
    order = [(rendered.index(f"\\section{{{title}}}"), title) for title in SECTION_TITLES]
    title_of = {key: title for key, title, _lead in sup.SECTIONS}
    for key in _tables(rendered):
        at = rendered.index(f"\\label{{tab:sup-{key}}}")
        current = max((pos, title) for pos, title in order if pos < at)[1]
        assert current == title_of[sup.unit_section(sup.stats_themes(key))], (key, current)


def test_merged_tables_share_a_section_and_a_column_set():
    for key, (caption, themes, columns, group) in sup.MERGED.items():
        assert len(themes) > 1, key
        assert len({sup.THEME_SECTION[t] for t in themes}) == 1, key
        assert sup.unit_section(themes) == sup.THEME_SECTION[themes[0]]
        assert not set(themes) & set(sup.SENTENCES), key
        assert caption.strip() and columns
        if group:
            heading, labels = group
            assert set(labels) == set(themes), key
    with pytest.raises(SystemExit, match="sections"):
        sup.unit_section(("prompt", "settling"))


def test_mimic_arms_table_merges_four_manipulations(rendered):
    """Prompt, order, resolution and section share one dataset and one column set."""
    block = _tables(rendered)["mimicarms"]
    head = _header(block)
    assert head[:3] == ["Manipulation", "Arm", "$n$"]
    for heading in ("Flip rate", "Flips", "Settling layer", "Never div.", "Still apart"):
        assert heading in head, heading
    rows = _body_rows(block)
    assert len(rows) == 12
    assert {r[0] for r in rows} == {"prompt wording", "modality order", "resolution",
                                    "report section"}
    prompt_rows = [dict(zip(head, r)) for r in rows if r[0] == "prompt wording"]
    assert len(prompt_rows) == 4
    for cells in prompt_rows:
        assert re.match(r"^\d+\.\d{2}\\% \[\d+\.\d{2}, \d+\.\d{2}\]$", cells["Flip rate"]), cells
    for cells in (dict(zip(head, r)) for r in rows if r[0] != "prompt wording"):
        assert re.match(r"^\d+\.\d{2}\\%$", cells["Flip rate"]), cells   # no interval recorded
    caption = _caption(block)
    assert caption.startswith("MIMIC-CXR")
    assert caption.endswith("Brackets: Wilson 95\\% intervals; unbracketed cells have none.")
    assert "Dataset" not in head
    for theme in ("prompt", "order", "resolution", "section"):
        assert f"\\label{{tab:sup-{theme}}}" not in rendered


def test_dataset_cells_are_dataset_names_not_slugs(rendered):
    """A Dataset column prints paper names; a table without one names its dataset in the
    caption."""
    for key, block in _tables(rendered).items():
        head = _header(block)
        rows = _body_rows(block)
        if head[0] == "Dataset":
            assert len({r[0] for r in rows}) > 1, key
            for row in rows:
                assert row[0] in set(sup.DATASET_LABELS.values()), (key, row[0])
        else:
            named = [d for d in sup.DATASET_LABELS.values() if d in _caption(block)]
            assert len(named) >= 1, (key, _caption(block))
        text_columns = len(head) - len(sup.prune(sup.classify(
            sup.current_entries()))[1]["columns"][key])
        assert head[text_columns - 1] in {"Arm", "Finding", "Half"}, (key, head)


def test_small_themes_print_as_sentences_in_their_section(entries, rendered):
    """A theme in SENTENCES has no table; its numbers reach the section's paragraph."""
    kept, stats = sup.prune(sup.classify(entries))
    for theme in sup.SENTENCES:
        assert f"tab:sup-{theme}}}" not in rendered
        assert theme not in {t for _c, themes, _cols, _g in sup.MERGED.values()
                             for t in themes}
    prose = _prose(rendered).replace(sup.PREAMBLE, "")   # the preamble defines n/r
    assert sup.MISSING not in prose
    for key in sup.printed_units(kept, "sentence"):
        section = sup.unit_section(sup.stats_themes(key))
        title = next(t for k, t, _l in sup.SECTIONS if k == section)
        text = _section_prose(rendered, title)
        for it in stats["rows"][key]:
            cells = [c for c in sup.row_cells(it, stats["columns"][key]) if c != sup.MISSING]
            assert cells and any(c in text for c in cells), (key, it["label"])
    # the four cohort themes are prose under the first section, with their headline numbers
    cohort = _section_prose(rendered, SECTION_TITLES[0])
    for number in ("104 of 427", "0.726", "127{,}995"):
        assert number in cohort, number
    # the pairing-tiers split under its older label rule is withheld, see NOT_PRINTED
    assert "8{,}933" not in cohort
    assert "\\begin{table}" not in cohort


def test_fill_drops_an_unreported_clause_and_leaves_tex_groups_alone():
    values = {"Dataset": "SLAKE", "Pool": "186", "Ceiling": sup.MISSING, "n": "5"}
    out = sup._fill("{Dataset}[, pool of {Pool}][, ceiling {Ceiling}] of {n}, "
                    "Table~\\ref{tab:head}, 3{,}199", values)
    assert out == "SLAKE, pool of 186 of 5, Table~\\ref{tab:head}, 3{,}199"


def test_a_restating_row_is_dropped_and_counted(monkeypatch):
    """A row whose reported cells are a strict subset of another row's, same theme, goes."""
    columns = (sup.N, ("A", ("a",), 3), ("B", ("b",), 3))
    monkeypatch.setattr(sup, "TABLES", (_spec(columns),))
    full = _entry("full", {"n_cases": 10, "a": 0.5, "b": 0.5})
    restated = _entry("restated", {"a": 0.5, "b": 0.5})
    twin = _entry("twin", {"n_cases": 10, "a": 0.5, "b": 0.5})
    other = _entry("other", {"n_cases": 10, "a": 0.5, "b": 0.6})
    kept, stats = sup.prune({"t": [full, restated, twin, other]})
    assert [e["run_id"] for e in kept["t"]] == ["full", "other", "twin"]
    assert stats["restated_records"] == 1 and stats["empty_rows"] == 0
    assert [(k, a) for k, a, _b in stats["restated_rows"]] == [("t", "restated")]
    items = sup.table_items("t", [full, restated])
    items[1]["theme"] = "u"        # a different theme is never a restatement
    assert sup.restated_rows(items, columns) == []


def test_a_column_more_than_half_missing_is_dropped_and_half_is_kept(monkeypatch):
    """The column rule: more than half `n/r` goes, exactly half stays."""
    columns = (sup.N, ("A", ("a",), 3), ("B", ("b",), 3), ("C", ("c",), 3))
    monkeypatch.setattr(sup, "TABLES", (_spec(columns),))
    rows = [_entry("r1", {"n_cases": 5, "a": 0.1, "b": 0.2, "c": 0.3}),
            _entry("r2", {"n_cases": 5, "a": 0.4, "b": 0.5}),
            _entry("r3", {"n_cases": 5, "a": 0.6}),
            _entry("r4", {"n_cases": 5, "a": 0.7, "b": 0.8})]
    kept, stats = sup.prune({"t": rows})
    assert len(kept["t"]) == 4
    assert [c[0] for c in stats["columns"]["t"]] == ["$n$", "A", "B"]
    assert stats["dropped_columns"] == [("t", "C", 3, 4)]


def test_nothing_is_dropped_silently(entries):
    """Every drop is counted, and the count reaches stderr on a normal build."""
    buckets = sup.classify(entries)
    kept, stats = sup.prune(buckets)
    assert (stats["kept_rows"] + stats["empty_rows"] + stats["rows_in_dropped_tables"]
            + stats["restated_records"] + stats["catch_all_rows"] == len(entries))
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_supplementary_tables.py")],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "coverage rule: dropped" in result.stderr
    assert str(stats["empty_rows"]) in result.stderr
    for _key, heading, _missing, _rows in stats["dropped_columns"]:
        assert heading in result.stderr
    for _key, label, restated in stats["restated_rows"]:
        assert f"{label} restates {restated}" in result.stderr


def test_arm_labels_are_at_most_five_words(entries, rendered):
    """The arm says which variant a row is; any longer qualifier lives in the caption."""
    assert sup.ARM_LABEL_MAX_WORDS == 5
    long = {d: label for d, label in sup.ARM_LABELS.items()
            if len(label.split()) > sup.ARM_LABEL_MAX_WORDS}
    assert not long, long
    kept, stats = sup.prune(sup.classify(entries))
    for key in sup.printed_themes(kept):
        for it in stats["rows"][key]:
            assert len(it["label"].split()) <= sup.ARM_LABEL_MAX_WORDS, (key, it["label"])
    for key, block in _tables(rendered).items():
        head = _header(block)
        if "Arm" in head:
            for row in _body_rows(block):
                arm = row[head.index("Arm")]
                assert len(arm.split()) <= sup.ARM_LABEL_MAX_WORDS, (key, arm)
    with pytest.raises(SystemExit, match="over 5"):
        sup.check_label("one two three four five six", "t")


def test_every_table_is_full_width_small_booktabs_with_no_group_rows(rendered):
    for key, block in _tables(rendered).items():
        assert "\\adjustbox{max width=\\textwidth}" in block, key
        assert "\\centering\\small" in block, key
        assert "\\toprule" in block and "\\midrule" in block and "\\bottomrule" in block
        assert block.count("\\midrule") == 1, key           # no mid-table group rows
        assert "\\multicolumn" not in block, key
        assert "\\addlinespace" not in block, key


def test_clinical_and_textside_are_prose_with_their_qualifiers(rendered):
    prose = _section_prose(rendered, "Other datasets and models")
    assert "chance 0.25" in prose and "on the original image" in prose
    assert "anatomy identification" in prose and "disease diagnosis" in prose
    assert "question swap with the image unchanged" in prose and "image swap" in prose
    assert "report swap" not in prose and "report is swapped" not in prose
    # a negative drop prints with a math-mode minus, never a hyphen
    assert re.search(r"\$-0\.\d{3}\$ on anatomy identification", prose)


def test_openended_sentence_keeps_mapped_above_answered(rendered):
    prose = _section_prose(rendered, "Other datasets and models")
    found = re.findall(r"(\d[\d{},]*) of (\d[\d{},]*) answers mapped and (\d[\d{},]*) also "
                       r"cleared", prose)
    # one clause per dataset with an open-ended record: OmniMedVQA, SLAKE and VQA-RAD
    assert len(found) == 3, prose
    as_int = lambda t: int(t.replace("{,}", ""))  # noqa: E731
    for mapped, n, answered in found:
        assert as_int(n) >= as_int(mapped) >= as_int(answered), (mapped, n, answered)
    assert "no answer" not in prose


def test_kappa_table_prints_all_fourteen_findings(rendered):
    tables = _tables(rendered)
    if "kappa" not in tables:
        pytest.skip("no current record carries the per-finding kappa summary")
    block = tables["kappa"]
    assert _caption(block).startswith(
        "Cohen's kappa with condition-specific marginals, MIMIC-CXR, 14 findings: Observed")
    assert "Per row: 3{,}199 pairs per finding." in _caption(block)   # no $n$ column carries it
    assert _header(block)[0] == "Finding"
    rows = _body_rows(block)
    assert len(rows) == 14
    assert {r[0] for r in rows} >= {"Pneumothorax", "Support Devices", "No Finding"}
    assert sup.MISSING not in block
    by_finding = {r[0]: r[1:] for r in rows}
    assert by_finding["Pneumothorax"] == ["0.992", "0.919", "0.073", "0.899"]
    assert by_finding["Support Devices"][-1] == "0.370"


def test_terminology_in_column_headers(rendered):
    for key, block in _tables(rendered).items():
        head = block.split("\\toprule\n", 1)[1].split(" \\\\", 1)[0]
        assert "Ignoring" not in head and "Grounded" not in head and "Commit" not in head, key
    assert "Unchanged" in _tables(rendered)["settling"]
    assert "swap-changed" in _section_prose(rendered, "Exploratory mechanistic analyses")


def test_frozen_table_prints_one_row_per_half_with_complements(rendered):
    """One row per half and dataset; unchanged and flip are complements, with intervals."""
    block = _tables(rendered)["frozen"]
    head = _header(block)
    assert head == ["Dataset", "Half", "$n$", "Unchanged", "Flip", "Never div."]
    assert "Replicated" not in block and "Checks" not in block
    assert "complements" in _caption(block)
    rows = _body_rows(block)
    assert len(rows) == 4
    for dataset in {r[0] for r in rows}:
        halves = {r[1] for r in rows if r[0] == dataset}
        assert halves == {"development half", "replication half"}, dataset
    interval = re.compile(r"^\d+\.\d{2}\\% \[\d+\.\d{2}, \d+\.\d{2}\]$")
    for row in rows:
        assert sup.MISSING not in row, row
        cells = dict(zip(head, row))
        assert interval.match(cells["Unchanged"]) and interval.match(cells["Flip"]), row
        point = lambda cell: float(cell.split("\\%")[0])  # noqa: E731
        assert abs(point(cells["Unchanged"]) + point(cells["Flip"]) - 100) < 0.015
    # the replication half's never-diverged interval is recorded beside the half, in the
    # record's replication check, and reaches that row only
    by_half = {(r[0], r[1]): dict(zip(head, r)) for r in rows}
    assert interval.match(by_half[("SLAKE", "replication half")]["Never div."])
    assert re.fullmatch(r"\d+\.\d{2}\\%", by_half[("SLAKE", "development half")]["Never div."])


def test_mimic_ablation_is_prose_and_the_other_ablation_names_its_arms(rendered):
    """The main text's arm includes the question; no header anywhere says "Image only"."""
    robustness = _section_prose(rendered, "Robustness of the main result")
    assert "image plus question" in robustness and "report plus question" in robustness
    assert "Table~\\ref{tab:ablate}" in robustness
    assert re.search(r"the image adds 0\.\d{3}", robustness)
    other = _tables(rendered)["ablationnr"]
    assert all(row[0] != "MIMIC-CXR" for row in _body_rows(other))
    assert "image under a neutral prompt" in _caption(other)
    assert "Image, no question" in other.split("\\midrule")[0]
    assert not re.search(r"image[- ]only", _visible(rendered), re.IGNORECASE)


def test_scale_and_unfaithful_are_prose_naming_their_evaluation(rendered):
    prose = _section_prose(rendered, SECTION_TITLES[-1])
    for phrase in ("atelectasis", "one question per case", "layer 41",
                   "report condition unstated", "report-derived label", "obsolete runs",
                   "not comparable with Table~\\ref{tab:head}", "0.607",
                   "not interpretable"):
        assert phrase in prose, phrase
    assert sup.THEME_SECTION["scale"] == "failed"
    assert sup.THEME_SECTION["unfaithful"] == "failed"
    assert "\\begin{table}" not in prose


def test_mechanistic_tables_and_prose_describe_the_projection(rendered):
    """The section lead carries the hedge once, for every table and sentence under it, and
    nothing under it claims more than the projection shows."""
    lead = next(lead for key, _title, lead in sup.SECTIONS if key == "mechanistic")
    assert "descriptive of the lens projection" in lead and "no mechanistic claim" in lead
    assert "Nothing is localised" in _caption(_tables(rendered)["knockout"])
    section = rendered[rendered.index("\\section{Exploratory mechanistic analyses}"):
                       rendered.index(f"\\section{{{SECTION_TITLES[-1]}}}")]
    for claim in ("shows that", "proves", "causes", "decision layer", "information lost",
                  "localised to", "commitment"):
        assert claim not in _visible(section).lower(), claim


def test_steering_table_merges_controls_and_sweeps(rendered):
    block = _tables(rendered)["steer"]
    head = _header(block)
    for heading in ("Cases steered", "Flip", "Selective flip", "Random flip"):
        assert heading in head, heading
    caption = _caption(block)
    assert "steered readout differs from the unsteered" in caption
    assert "magnitude-matched random direction" in caption
    assert "all cases steered" in caption
    rows = {(r[0], r[1]): dict(zip(head, r)) for r in _body_rows(block)}
    mimic = rows[("MIMIC-CXR", "per-layer efficacy sweep")]
    # the MIMIC-CXR sweep's best cell: raw flip, selective flip and the max random cell
    assert (mimic["Unchanged cases" if "Unchanged cases" in head else "Cases steered"],
            mimic["Flip"], mimic["Selective flip"], mimic["Random flip"]) \
        == ("187", "41.18\\% [34.22, 48.13]", "38.02\\%", "19.79\\% [14.44, 25.67]")
    vqarad = rows[("VQA-RAD", "per-layer efficacy sweep")]
    assert (vqarad["Flip"], vqarad["Selective flip"]) == ("60.00\\% [40.00, 80.00]", "7.37\\%")
    # the VQA-RAD record states its bootstrap in its limitations; the other bracketed rows'
    # records name no method and INTERVAL_METHODS supplies the same one, so it is said once
    assert caption.endswith("Brackets: 95\\% bootstrap intervals; unbracketed cells have none.")
    controls = [cells for (_d, arm), cells in rows.items() if arm.startswith("positive control")]
    assert len(controls) == 3
    for cells in controls:
        assert cells["Cases steered"] == cells["$n$"], cells   # the whole pool, by construction
    assert sup.MERGED["steer"][1] == ("steerctl", "steering")
    assert sup.THEME_SECTION["steerctl"] == sup.THEME_SECTION["steering"] == "mechanistic"


def test_lens_table_drops_restatements_and_excludes_the_unfaithful_lens(rendered):
    tables = _tables(rendered)
    caption = _caption(tables["lenseval"])
    for phrase in ("final decoder layer", "logit lens", "tuned lens", "not the model's output"):
        assert phrase in caption, phrase
    rows = _body_rows(tables["lenseval"])
    assert all(row[0] != "ProbMed" for row in rows)
    assert not any("restated" in row[1] or "audit" in row[1] for row in rows), rows
    assert sup.MISSING not in tables["lenseval"].split("\\midrule", 1)[1]
    head = tables["lenseval"].split("\\toprule\n", 1)[1].split(" \\\\", 1)[0]
    if "Unchanged" not in head:
        assert "unchanged" not in caption.lower()


def test_vqarad_readout_difference_is_labelled(rendered):
    tables = _tables(rendered)
    for key in ("corruption", "ablationnr"):
        caption = _caption(tables[key])
        assert "corrected readout" in caption, key
        assert "0.731" in caption and "0.654" in caption and "supersedes" in caption, key
        vqarad = [r for r in _body_rows(tables[key]) if r[0] == "VQA-RAD"]
        assert vqarad and not any("earlier readout" in r[1] for r in vqarad), key


def test_table_cells_print_rates_as_percentages_and_sign_differences():
    """Two-decimal percentages for a share, three-decimal fractions otherwise, a signed
    difference, a math-mode minus; an interval joins a point only when the record agrees."""
    assert sup.fmt(0.6154, style=sup.PERCENT) == "61.54\\%"
    assert sup.fmt([0.6154, 0.4808, 0.75], style=sup.PERCENT) == "61.54\\% [48.08, 75.00]"
    assert sup.fmt(0.0328, style=sup.SIGNED) == "$+0.033$"
    assert sup.fmt([0.0328, 0.0023, 0.0609], style=sup.SIGNED) == "$+0.033$ [0.002, 0.061]"
    assert sup.fmt(-0.057) == "$-0.057$" and sup.fmt(-0.0001) == "0.000"
    assert sup.fmt(0.0, style=sup.SIGNED) == "0.000" and sup.fmt(0, style=sup.PERCENT) == "0.00\\%"
    assert sup.fmt(59.0, 1) == "59.0" and sup.fmt(10000) == "10{,}000"
    joined = sup._with_interval("x", ("x_ci95", "y_ci95"))
    assert joined({"x": 0.5, "x_ci95": [0.4, 0.6]}) == [0.5, 0.4, 0.6]
    assert joined({"x": 0.5, "y": 0.7, "y_ci95": [0.6, 0.8]}) == 0.5          # sibling disagrees
    assert joined({"x": 0.5, "y_ci95_low": 0.4, "y_ci95_high": 0.6}) == [0.5, 0.4, 0.6]
    assert joined({"x": 0.5, "x_ci95": [0.5, 0.4, 0.6]}) == [0.5, 0.4, 0.6]     # triple, same point
    assert joined({"x": 0.5, "x_ci95": [0.7, 0.4, 0.6]}) == 0.5                # triple, other point
    assert joined({"x": None}) is None
    assert sup.arm_tex("tuned lens, 2,000 steps") == "tuned lens, 2{,}000 steps"


def test_rendered_tables_use_the_percent_convention_and_prose_stays_fractional(rendered):
    """A rate column prints percentages in every table and every other column fractions;
    every thousands separator is grouped; prose carries no percentage and no hyphen minus."""
    text_columns = {"Dataset", "Arm", "Manipulation", "Half", "Finding"}
    for key, block in _tables(rendered).items():
        head = _header(block)
        for row in _body_rows(block):
            for heading, cell in zip(head, row):
                if cell == sup.MISSING or heading in text_columns:
                    continue
                if heading in sup.PERCENT_COLUMNS:
                    assert re.fullmatch(r"(\$-)?\d+\.\d{2}\\%\$?( \[\d+\.\d{2}, \d+\.\d{2}\])?",
                                        cell), (key, heading, cell)
                else:
                    assert "\\%" not in cell, (key, heading, cell)
    visible = _visible(rendered)
    assert not re.search(r"\d,\d{3}\b", visible)
    assert "\\%" not in _prose(rendered)
    assert not re.search(r"[\s(]-\d", visible), "hyphen used as a minus"


def test_no_em_dash_in_the_generator_or_this_file():
    for path in (ROOT / "scripts" / "build_supplementary_tables.py", Path(__file__)):
        assert "\u2014" not in path.read_text(), path

"""Validate a run record against `schemas/run.schema.json`, which is the only authority.

Two callers need this: `make_run_bundle.py`, before it writes a record, and
`check_run_records.py`, over the committed corpus. They disagreed while each had its own
implementation. The hand-written one accepted records the schema rejects, including a
`started_at` of `null`, so the generator could write an invalid record and report that it
had validated it first.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from functools import cache
from pathlib import Path

SCHEMA = Path(__file__).resolve().parents[1] / "schemas" / "run.schema.json"

# The gate needs jsonschema with its format extra and nothing from the model stack, so the
# message names that install: `.[dev]` reads as "install the project", which on a laptop
# sounds like torch. Either command is enough to run check_run_records.py.
_INSTALL_HINT = ("pip install 'jsonschema[format-nongpl]>=4.18' "
                 "(or pip install -e '.[dev]'; neither installs torch)")


@cache
def _validator(schema_path: Path):
    """A validator with date-time checking actually switched on.

    `jsonschema` treats `format` as an annotation unless a `FormatChecker` is passed, and
    even with one it can only check `date-time` when `rfc3339-validator` is installed,
    which the `[format-nongpl]` extra pulls in. Both halves fail open, so a timestamp of
    `"soon"` validates against a missing piece rather than failing. Neither is inferred:
    an absent one stops the gate instead of quietly downgrading it.
    """
    try:
        import jsonschema
    except ImportError as exc:
        raise SystemExit(f"run-record validation needs jsonschema: {_INSTALL_HINT}") from exc
    if not schema_path.is_file():
        raise SystemExit(f"the run-record schema is not here: {schema_path}")
    checker = jsonschema.FormatChecker()
    if "date-time" not in checker.checkers:
        raise SystemExit("date-time checking is unavailable, so every timestamp would "
                         f"pass unchecked: {_INSTALL_HINT}")
    return jsonschema.Draft202012Validator(
        json.loads(schema_path.read_text(encoding="utf-8")), format_checker=checker)


_MISSING_PROPERTY = re.compile(r"^'(.+)' is a required property$")


def _where(error) -> str:
    return ".".join(str(p) for p in error.absolute_path) or "<root>"


def _where_without_array_indices(error) -> str:
    """`_where`, but with array indices dropped.

    Indices come from `absolute_path`, which is typed: an array index is an `int`, an
    object key is always a `str`, even one that reads as digits, like a `metrics` key of
    `"0"`. Matching digits in the joined string instead would drop that key too and merge
    it with every other numbered metric, which isn't the same debt.
    """
    return ".".join(str(p) for p in error.absolute_path if not isinstance(p, int)) or "<root>"


def schema_errors(record, schema_path: Path = SCHEMA) -> list[str]:
    """Every schema violation in one already-parsed record, sorted by path so root-level
    violations come first."""
    errors = _validator(schema_path).iter_errors(record)
    return [f"{_where(e)}: {e.message}" for e in sorted(errors, key=lambda e: list(e.path))]


def _violation_key(error) -> str:
    """Where an error is, and which rule it broke, stable across an unrelated value change.

    `required` is a schema keyword, not a JSON Schema pointer segment: jsonschema reports it
    at the *object's* path, so a record missing `model.name` and one missing both
    `model.name` and `model.revision` both point at `model`. Draft202012Validator still
    emits one error per missing property, each naming it in the message, so the property
    is folded into the key for this rule only; every other rule already has a distinguishing
    path from `absolute_path` alone.
    """
    where = _where_without_array_indices(error)
    if error.validator == "required":
        missing = _MISSING_PROPERTY.match(error.message)
        if missing:
            where = f"{where}.{missing.group(1)}" if where != "<root>" else missing.group(1)
    return f"{where}:{error.validator}"


def violation_keys(record, schema_path: Path = SCHEMA) -> list[str]:
    """One stable key per violation, with a count when the same rule breaks more than once.

    The grandfathering baseline records these rather than the messages. A message quotes
    the offending value, so it would change whenever a metric does, and the baseline would
    churn on records whose debt is unchanged. Array indices are dropped for the same
    reason: `artifacts.0` and `artifacts.1` breaking one rule is one kind of debt, and
    keeping the index would read an inserted artifact as a new violation, or reordering the
    array as one.

    But collapsing straight into a set erased how many times a rule broke: one artifact
    with a bad sha256 and three artifacts with a bad sha256 both fingerprinted as exactly
    `artifacts.sha256:pattern`, so a grandfathered record could pick up more of the same
    violation with the ratchet reporting no change. Counted with `Counter` instead, so
    the key carries a `×N` suffix once N is more than one, and only the count moving
    changes the fingerprint -- not which index broke, which is still dropped.
    """
    counts = Counter(_violation_key(e) for e in _validator(schema_path).iter_errors(record))
    return sorted(f"{key}×{n}" if n > 1 else key for key, n in counts.items())


_COUNT_SUFFIX = re.compile(r"×(\d+)$")


def rule_and_count(key: str) -> tuple[str, int]:
    """A key from `violation_keys()` back into the rule it names and how many times it
    broke, so callers can compare counts instead of treating `foo` and `foo×2` as
    unrelated strings."""
    suffix = _COUNT_SUFFIX.search(key)
    return (key[:suffix.start()], int(suffix.group(1))) if suffix else (key, 1)

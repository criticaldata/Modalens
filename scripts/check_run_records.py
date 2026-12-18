#!/usr/bin/env python3
"""Hold the line on `schemas/run.schema.json` across every committed run record (#242).

CONTRIBUTING §10 states every `run.json` must validate against the schema. Nothing checked
it repo-wide, so the convention drifted to near-zero compliance without a single failing
build: 2 of 114 committed records validate today, against 1 of 24 when #242 was filed.

Backfilling 112 records is not this script's job and would not stop the drift anyway. What
stops it is a ratchet. `tests/run_record_baseline.txt` records each grandfathered record
with the exact set of rules it breaks, and the gate fails when:

  * a record that is not on the list is invalid, which is the drift this exists to stop;
  * a listed record breaks a rule the list does not record, so old debt cannot grow;
  * a listed record now validates, or is gone, so the list can only shrink.

A listed record that breaks fewer rules than before is progress, not a failure: it is
reported so the entry can be refreshed, and the build stays green.

    python scripts/check_run_records.py                    # the gate
    python scripts/check_run_records.py --update-baseline  # after fixing records

Records are enumerated from `git ls-files`, so a record counts from the moment it is
staged, and a local experiment still writing into `results/` does not fail anyone's test
run before it is ready to be committed.

Validation is `jsonschema` against the schema itself, in `scripts/runrecord.py`, shared
with `make_run_bundle.py` so the check before a record is written and the check after it
is committed cannot disagree.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runrecord import rule_and_count, schema_errors, violation_keys

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests" / "run_record_baseline.txt"

BASELINE_HEADER = """\
# Run records that predate the repo-wide schema gate (#242) and are allowed to fail it.
#
# One line per record: the path, then the rules it breaks as `location:keyword`. The gate
# fails if a record breaks a rule that is not listed here, so this debt can shrink but not
# grow. This list may only shrink. Fix a record, then run:
#     python scripts/check_run_records.py --update-baseline
#
# Adding a line to this file to silence a NEW record defeats the gate; fix the record
# instead, or write it with scripts/make_run_bundle.py, which validates before it writes.
# --update-baseline refuses to run while a new or worsened record is failing.
"""


def tracked_records(root: Path = ROOT) -> list[Path]:
    """Every git-tracked run.json under results/, relative to the repo root."""
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--", "results"],
                             cwd=root, capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise SystemExit(f"run records are enumerated with git, which is not usable "
                         f"here: {exc}") from exc
    return sorted(Path(name) for name in out.split("\0")
                  if name and Path(name).name == "run.json")


def _read(path: Path, root: Path):
    """One parsed record, or the reason it could not be read.

    `ValueError` covers `UnicodeDecodeError` as well as `JSONDecodeError`, so a record
    with a stray non-UTF-8 byte is reported rather than crashing the gate with a traceback.
    """
    try:
        return json.loads((root / path).read_text(encoding="utf-8")), None
    except (OSError, ValueError) as exc:
        return None, f"unreadable: {exc}"


def validate(path: Path, root: Path = ROOT) -> list[str]:
    """Schema violations for one record; an unreadable record is itself a violation."""
    record, unreadable = _read(path, root)
    return [unreadable] if unreadable else schema_errors(record)


def broken_rules(path: Path, root: Path = ROOT) -> list[str]:
    """The rules one record breaks, as the baseline records them."""
    record, unreadable = _read(path, root)
    return ["<file>:unreadable"] if unreadable else violation_keys(record)


def read_baseline(path: Path = BASELINE) -> dict[str, set[str]]:
    """The grandfathered records and, for each, the rules it is allowed to break."""
    if not path.is_file():
        return {}
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, rules = line.partition("  ")
        entries[name] = {r for r in rules.strip().split(",") if r}
    return entries


def write_baseline(entries: dict[str, set[str]], path: Path = BASELINE) -> None:
    lines = [f"{name}  {','.join(sorted(rules))}" for name, rules in sorted(entries.items())]
    path.write_text(BASELINE_HEADER + "\n" + "\n".join(lines) + "\n", encoding="utf-8")


def _worse(current: set[str], baseline: set[str]) -> bool:
    """True if some rule in `current` broke more times than the baseline recorded for it,
    including a rule the baseline does not record at all (0 times).

    A plain set difference treated `foo` and `foo×2` as unrelated keys, so a record
    improving from three bad artifacts to two -- still worse than clean, but real
    progress -- swapped one unrecognized string for another and was flagged as worsened.
    Comparing by rule and count instead means only a rule breaking *more* counts as new
    debt.
    """
    current_counts = dict(rule_and_count(k) for k in current)
    baseline_counts = dict(rule_and_count(k) for k in baseline)
    return any(n > baseline_counts.get(rule, 0) for rule, n in current_counts.items())


def audit(root: Path = ROOT, baseline_path: Path = BASELINE) -> dict:
    """Compare the corpus against the baseline.

    Returns the four ways the gate fails, plus the failing set and, under `current`, the
    rules each failing record breaks now:

      `regressions`  invalid and not grandfathered, the drift this exists to stop
      `worsened`     grandfathered but some rule broke more times than the baseline allows
      `now_valid`    grandfathered but passing, so the entry must be deleted
      `stale`        grandfathered but no longer committed
      `improved`     grandfathered, no rule worse, and something changed; not a failure
    """
    grandfathered = read_baseline(baseline_path)
    present, failing = set(), {}
    for path in tracked_records(root):
        name = str(path)
        present.add(name)
        rules = broken_rules(path, root)
        if rules:
            failing[name] = set(rules)

    listed = {n: r for n, r in failing.items() if n in grandfathered}
    return {
        "failing": sorted(failing),
        "current": failing,
        "regressions": sorted(set(failing) - set(grandfathered)),
        "worsened": sorted(n for n, r in listed.items() if _worse(r, grandfathered[n])),
        "improved": sorted(n for n, r in listed.items()
                           if r != grandfathered[n] and not _worse(r, grandfathered[n])),
        "now_valid": sorted(set(grandfathered) & (present - set(failing))),
        "stale": sorted(set(grandfathered) - present),
    }


def _display(path: Path, root: Path) -> str:
    """Relative to the repo when it is inside it, so CI logs stay readable."""
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update-baseline", action="store_true",
                    help="shrink the baseline after fixing or removing a grandfathered "
                         "record; refuses to add a new or worsened record")
    ap.add_argument("--bootstrap", action="store_true",
                    help="write the baseline for the first time; only when none exists")
    ap.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    ap.add_argument("--baseline", type=Path, default=BASELINE, help=argparse.SUPPRESS)
    args = ap.parse_args()

    root, baseline_path = args.root, args.baseline
    result = audit(root=root, baseline_path=baseline_path)
    total = len(tracked_records(root))
    valid = total - len(result["failing"])
    grandfathered = len(result["failing"]) - len(result["regressions"])

    if args.bootstrap:
        if baseline_path.is_file():
            print(f"{_display(baseline_path, root)} already exists; --bootstrap is for "
                  f"adopting the gate, --update-baseline shrinks it afterwards.",
                  file=sys.stderr)
            return 1
        write_baseline(result["current"], baseline_path)
        print(f"baseline created: {len(result['failing'])} grandfathered, "
              f"{valid} of {total} records valid")
        return 0

    if args.update_baseline:
        blocked = result["regressions"] + result["worsened"]
        if blocked:
            print(f"refusing to rewrite the baseline: {len(blocked)} record(s) are new or "
                  f"newly worse, and recording them would grandfather the drift this gate "
                  f"exists to stop.\n", file=sys.stderr)
            for name in blocked:
                print(f"  {name}", file=sys.stderr)
            print("\nFix those records first. Write them with scripts/make_run_bundle.py, "
                  "which validates before it writes.", file=sys.stderr)
            return 1
        write_baseline(result["current"], baseline_path)
        print(f"baseline rewritten: {len(result['failing'])} grandfathered, "
              f"{valid} of {total} records valid")
        return 0

    print(f"{valid} of {total} committed run records validate; "
          f"{grandfathered} grandfathered by {_display(baseline_path, root)}")

    if result["regressions"]:
        print(f"\n{len(result['regressions'])} record(s) are not schema-valid and are not "
              f"grandfathered:", file=sys.stderr)
        for name in result["regressions"]:
            print(f"\n  {name}", file=sys.stderr)
            for error in validate(Path(name), root):
                print(f"    - {error}", file=sys.stderr)
        print("\nFix the record. Writing it with scripts/make_run_bundle.py derives the "
              "mechanical fields and validates before it writes. Do not add it to the "
              "baseline; --update-baseline refuses to.", file=sys.stderr)
    if result["worsened"]:
        print(f"\n{len(result['worsened'])} grandfathered record(s) now break a rule the "
              f"baseline does not record. Grandfathering freezes existing debt; it does "
              f"not license more:", file=sys.stderr)
        for name in result["worsened"]:
            print(f"\n  {name}", file=sys.stderr)
            for error in validate(Path(name), root):
                print(f"    - {error}", file=sys.stderr)
    if result["now_valid"]:
        print(f"\n{len(result['now_valid'])} baseline entr(ies) now validate. Delist them "
              f"so the gate keeps the ground it gained, with "
              f"--update-baseline:", file=sys.stderr)
        for name in result["now_valid"]:
            print(f"  {name}", file=sys.stderr)
    if result["stale"]:
        print(f"\n{len(result['stale'])} baseline entr(ies) name a record that is no longer "
              f"committed. Delist them with --update-baseline:", file=sys.stderr)
        for name in result["stale"]:
            print(f"  {name}", file=sys.stderr)
    if result["improved"]:
        print(f"\n{len(result['improved'])} grandfathered record(s) break fewer rules than "
              f"the baseline records. Not a failure; refresh with --update-baseline:")
        for name in result["improved"]:
            print(f"  {name}")
    return 1 if (result["regressions"] or result["worsened"]
                 or result["now_valid"] or result["stale"]) else 0


if __name__ == "__main__":
    sys.exit(main())

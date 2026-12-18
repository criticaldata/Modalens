"""No OmniMedVQA record may quote a 4-way chance of 0.25 without saying it is wrong (#432).

The lane's bundles were written against "4-way MCQ, chance 0.25". Measured in the #332
answer-order run, 390 of the 427 admissible pairs carry TWO options and 37 carry four, so
per-case chance is 1/k and the pooled figure is 0.478. Every rate already committed is
correct as measured; the baseline they are read against is not, and any chance-adjusted
column derived from 0.25 overstates the model.

Until the cache carries per-case 1/k (the real fix, tracked on #432), the caveat is what
keeps the wrong baseline from being quoted as if it were right. This test is the ratchet:
a new record can state chance 0.25 only if it also carries the correction.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results" / "omnimedvqa"
CAVEAT = "Chance framing (#432)"
# "chance" within ~90 chars of a 0.25 / 4-way claim, which is how the lane phrases it
QUARTER_CHANCE = re.compile(r'[^"]{0,90}chance[^"]{0,90}', re.IGNORECASE)


def _quotes_quarter_chance(record: dict) -> bool:
    blob = json.dumps(record)
    return any("0.25" in m.group(0) or "4-way" in m.group(0).lower()
               for m in QUARTER_CHANCE.finditer(blob))


def _records() -> list[Path]:
    return sorted(RESULTS.glob("*/run.json"))


@pytest.mark.skipif(not RESULTS.is_dir(), reason="OmniMedVQA results are not in this checkout")
def test_quarter_chance_records_carry_the_correction():
    offenders = []
    for path in _records():
        record = json.loads(path.read_text())
        if not _quotes_quarter_chance(record):
            continue
        limitations = record.get("limitations") or []
        if not any(CAVEAT in str(entry) for entry in limitations):
            offenders.append(path.parent.name)
    assert not offenders, (
        "these OmniMedVQA records state a 4-way chance of 0.25 without the #432 correction:\n  "
        + "\n  ".join(offenders)
        + "\n\nPooled chance on this lane is 0.478 (390 two-option, 37 four-option of 427). "
          "Add the caveat to `limitations`, or state the per-case 1/k baseline instead."
    )


@pytest.mark.skipif(not RESULTS.is_dir(), reason="OmniMedVQA results are not in this checkout")
def _find_option_counts(node, into: dict[int, int]) -> None:
    if isinstance(node, dict):
        counts = node.get("option_counts")
        if isinstance(counts, dict) and counts:
            into.update({int(k): int(v) for k, v in counts.items()})
        for key, value in node.items():
            if isinstance(key, str) and key.startswith("option_counts.") and isinstance(value, (int, float)):
                into[int(key.split(".", 1)[1])] = int(value)
            _find_option_counts(value, into)
    elif isinstance(node, list):
        for value in node:
            _find_option_counts(value, into)


def option_counts_from_the_corpus() -> dict[int, int]:
    """The measured option-count histogram, from whichever record committed it.

    Hardcoding 390/37/427 would make this test agree with the caveat by construction while
    both drifted from the lane. The #332 answer-order run is the record that measured them,
    so the numbers are read back from it. That bundle arrives with #431; until it lands there
    is no committed source on this branch and the test says so rather than inventing one.
    """
    for path in sorted(RESULTS.glob("*/run.json")):
        found: dict[int, int] = {}
        _find_option_counts(json.loads(path.read_text()), found)
        if found:
            return found
    return {}


@pytest.mark.skipif(not RESULTS.is_dir(), reason="OmniMedVQA results are not in this checkout")
def test_the_pooled_chance_follows_from_the_committed_option_counts():
    """0.478 has to be derivable from a measured histogram, or the caveat is just a claim."""
    counts = option_counts_from_the_corpus()
    assert counts, (
        "no committed record carries `option_counts`, so the 0.478 the caveats quote cannot be "
        "checked against anything. Skipping here would let the caveat and the measurement drift "
        "apart silently, which is the failure this test exists to prevent (#444 review). The "
        "record that measures them is the #332 answer-order bundle, which arrives with #431 -- "
        "this branch must merge after it."
    )
    n = sum(counts.values())
    pooled = sum(cases * (1 / k) for k, cases in counts.items()) / n
    assert round(pooled, 3) == 0.478, (
        f"the caveat quotes a pooled chance of 0.478, but the committed option counts "
        f"{counts} over n={n} give {pooled:.6f}. One of the two has drifted."
    )
    assert pooled < 0.5  # and nowhere near the 0.25 the bundles were written against

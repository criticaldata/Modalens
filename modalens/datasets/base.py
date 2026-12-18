"""Shared contract for per-dataset ingest adapters.

Each dataset has one owner and one module in this package. The owner implements exactly
one thing, ``build_manifest``: map that dataset's raw files to a list of shared ``Case``
records and write the standard manifest. Everything downstream (pairing, caching,
trajectory, probe, steering, eval) is dataset-agnostic and already built, so the adapter is
the only per-dataset code. See CONTRIBUTING.md §6 for the full contract.

Answer space (GL-02): each adapter also sets ``SPEC.answer_space``, the closed set of
candidate answers the tuned lens reads out for this dataset (or ``None`` for free-text).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..data import write_manifest
from ..schema import Case


@dataclass
class DatasetSpec:
    name: str
    owner: str                       # github handle of the person who owns this dataset
    raw_hint: str                    # where the raw data lives (path or URL)
    answer_space: list[str] | None = None
    notes: str = ""
    # How this dataset's user turn is rendered. Defaults reproduce the original convention
    # (no system message, image before text) so every existing lane is unchanged; a dataset
    # whose published numbers were produced under a different convention states it HERE, so
    # the caching path can reproduce them instead of silently substituting its own (#391).
    system_prompt: str | None = None
    modality_order: str = "image_first"   # matches messages_for's vocabulary
    extra: dict = field(default_factory=dict)


def finalize(cases: list[Case], out_csv: str | Path) -> Path:
    """Validate and write the cases a per-dataset adapter produced."""
    if not cases:
        raise ValueError("adapter produced no cases; check the raw path and mapping")
    ids = [c.case_id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case_id in adapter output; case_id must be unique")
    return write_manifest(cases, out_csv)

"""File plumbing for scoring per-finding trials on the asked finding's label (no model, numpy-free).

The rule lives in one place, ``modalens.datasets.mimic_cxr.substitute_asked_label``. This
module only finds the manifest, loads a per-finding pairs file and applies that function, so
that the drivers do not each repeat the file handling.

Why the drivers need it: in the per-finding pairs files built before 2026-12-09
(``mimic_<split>_<finding>.json``), and in every per-trial output written from them, the
``discordant_answer`` field is the one-question file's value copied unchanged. It is one value
per pair, the same for all findings, so it is a pair-level change flag and not the swapped
study's label for the asked finding. ``SWAP_TARGETS`` names the two labels.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from modalens.datasets.mimic_cxr import (
    CHEXPERT_LABELS,
    load_positives_by_image,
    substitute_asked_label,
)
from modalens.schema import Pair

# "asked-finding": the swapped study's own label for the finding the question asks (default).
# "pair-flag": the discordant_answer value stored in the pairs file, kept only so that numbers
#              and adapters produced before 2026-12-09 stay reproducible.
SWAP_TARGETS = ("asked-finding", "pair-flag")
DEFAULT_SWAP_TARGET = "asked-finding"


def manifest_beside(pairs_dir: Path, split: str = "test") -> Path:
    """The base manifest of ``split`` in the ``manifests`` folder next to ``pairs_dir``."""
    return Path(pairs_dir).parent / "manifests" / f"mimic_{split}.csv"


@lru_cache(maxsize=4)
def _positives(manifest: str) -> dict[str, list[str]]:
    return load_positives_by_image(manifest)


def positives_from(manifest: Path) -> dict[str, list[str]]:
    """``image_id`` to positive set from ``manifest``, read once per process."""
    manifest = Path(manifest)
    if not manifest.is_file():
        raise SystemExit(
            f"manifest not found: {manifest}. The asked-finding label of a swapped image is "
            "read from the manifest's label column; pass --manifest."
        )
    return _positives(str(manifest))


def read_pair_rows(pairs_path: Path) -> list[dict]:
    """The rows of a pairs file, in file order (``pair_index`` is the position in this list)."""
    return json.loads(Path(pairs_path).read_text(encoding="utf-8"))


def load_pairs(
    pairs_path: Path,
    finding: str,
    manifest: Path,
    swap_target: str = DEFAULT_SWAP_TARGET,
) -> list[Pair]:
    """A per-finding pairs file as ``Pair`` objects whose ``discordant_answer`` is ``swap_target``.

    With ``asked-finding`` every pair's ``discordant_answer`` is replaced by
    ``substitute_asked_label``, so code downstream of the load scores, and writes, the asked
    finding's label whether the file on disk was built before or after the pairing fix. With
    ``pair-flag`` the stored value is returned untouched.
    """
    if swap_target not in SWAP_TARGETS:
        raise ValueError(f"swap_target must be one of {SWAP_TARGETS}, got {swap_target!r}")
    pairs = [Pair(**row) for row in read_pair_rows(pairs_path)]
    if swap_target == "pair-flag":
        return pairs
    positives = positives_from(manifest)
    return [
        replace(p, discordant_answer=substitute_asked_label(p, finding, positives))
        if p.question is not None
        else p
        for p in pairs
    ]


_SLUGS = "|".join(name.lower().replace(" ", "_") for name in CHEXPERT_LABELS)
_PER_FINDING_FILE = re.compile(rf"^mimic_(train|val|test)_({_SLUGS})\.json$")


def per_finding_file(pairs_path: Path) -> tuple[str, str] | None:
    """``(split, finding slug)`` when ``pairs_path`` is a per-finding pairs file, else ``None``.

    Only ``mimic_<split>_<finding>.json`` is the per-finding design. The base file
    ``mimic_<split>.json`` and its seed, shard, section and cohort variants ask each case its
    own primary finding, and there the stored ``discordant_answer`` already is the label of
    the asked question.
    """
    m = _PER_FINDING_FILE.match(Path(pairs_path).name)
    return (m.group(1), m.group(2)) if m else None


def load_pairs_auto(pairs_path: Path, manifest: Path | None = None) -> list[Pair]:
    """Load any MIMIC pairs file; relabel it on the asked finding when it is a per-finding file.

    For drivers that take either design through one ``--pairs`` argument. A per-finding file
    goes through ``load_pairs`` (manifest default: the split's base manifest beside the pairs
    folder); every other file is returned as stored.
    """
    pairs_path = Path(pairs_path)
    design = per_finding_file(pairs_path)
    if design is None:
        return [Pair(**row) for row in read_pair_rows(pairs_path)]
    split, slug = design
    return load_pairs(pairs_path, slug, manifest or manifest_beside(pairs_path.parent, split))


def asked_labels(
    rows: list[dict],
    finding: str,
    pairs_path: Path,
    manifest: Path,
) -> list[str]:
    """Asked-finding label of the swapped study for saved per-trial rows of one finding.

    ``rows`` are per-trial output rows carrying ``pair_index`` (their position in the pairs
    file the run read) and ``answer``. Rows written without a ``pair_index`` are aligned by
    position, which is how the all-14 instructed outputs are stored. The stored
    ``discordant_answer`` of a row is never read.
    """
    positives = positives_from(manifest)
    pair_rows = read_pair_rows(pairs_path)
    out = []
    for position, row in enumerate(rows):
        probe = {"pair_index": row.get("pair_index", position), "answer": row.get("answer")}
        out.append(substitute_asked_label(probe, finding, positives, pairs=pair_rows))
    return out


def asked_labels_by_row(
    rows: list[dict],
    pairs_dir: Path,
    manifest: Path | None = None,
    split: str = "test",
) -> list[str]:
    """``asked_labels`` for rows pooled over several findings.

    Each row names its own ``finding`` (slug or name) and ``pair_index``, as the rows written
    by ``eval_pair_set`` in scripts/run_wave5a_mit6_lora.py do. The pairs file of a finding is
    ``mimic_<split>_<finding slug>.json`` in ``pairs_dir``; the manifest defaults to the base
    manifest of ``split`` beside ``pairs_dir``.
    """
    pairs_dir = Path(pairs_dir)
    positives = positives_from(manifest or manifest_beside(pairs_dir, split))
    pair_rows: dict[str, list[dict]] = {}
    out = []
    for row in rows:
        slug = str(row["finding"]).strip().lower().replace(" ", "_")
        if slug not in pair_rows:
            pair_rows[slug] = read_pair_rows(pairs_dir / f"mimic_{split}_{slug}.json")
        probe = {"pair_index": row["pair_index"], "answer": row.get("answer")}
        out.append(substitute_asked_label(probe, slug, positives, pairs=pair_rows[slug]))
    return out

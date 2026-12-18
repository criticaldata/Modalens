"""NLA verbalization orchestration (NL-01, NL-04).

Selects the image-ignoring cases, writes their commitment-layer residuals to the NLA
activation parquet, runs the released AV (activation verbalizer), and optionally the AR
(activation reconstructor) as a round-trip faithfulness check. All heavy lifting is the
reused ``kitft/natural_language_autoencoders`` code; this file only orchestrates it.

Remember the fixed-layer constraint: the Gemma-3-27B NLA reads layer 41. If the empirical
commitment layer differs, verbalize at L41 and report the commitment layer separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .nla import NLA_MODELS, NLAMeta, run_av, write_activation_parquet


@dataclass(frozen=True)
class VerbalizationJob:
    case_ids: list[str]
    parquet_path: Path
    read_layer: int


def prepare_verbalization(
    case_ids: list[str],
    residuals_at_read_layer: np.ndarray,
    image_ignoring: np.ndarray,
    meta: NLAMeta,
    out_parquet: str | Path,
) -> VerbalizationJob:
    """Write the NLA parquet for the image-ignoring cases only.

    ``residuals_at_read_layer`` are the residuals at the NLA's fixed read layer (L41 for
    Gemma-3-27B), one row per case, aligned with ``case_ids``.
    """
    mask = np.asarray(image_ignoring, dtype=bool)
    ids = [c for c, m in zip(case_ids, mask) if m]
    vecs = np.asarray(residuals_at_read_layer)[mask]
    if not ids:
        raise ValueError("no image-ignoring cases to verbalize")
    path = write_activation_parquet(out_parquet, vecs, ids, meta)
    return VerbalizationJob(case_ids=ids, parquet_path=path, read_layer=meta.layer)


def verbalize(
    job: VerbalizationJob,
    base_model: str = "gemma-3-27b",
    sglang_url: str = "http://localhost:30000",
    nla_inference_py: str | Path = "nla_inference.py",
):
    """Run the AV over the prepared parquet. Returns the subprocess result (stdout = readouts)."""
    if base_model not in NLA_MODELS:
        raise ValueError(f"unknown base model {base_model!r}; one of {list(NLA_MODELS)}")
    ckpt = NLA_MODELS[base_model]["av_checkpoint"]
    return run_av(ckpt, job.parquet_path, sglang_url=sglang_url, nla_inference_py=nla_inference_py)

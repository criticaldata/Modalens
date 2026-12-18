"""MEDSYN ingest adapter.  Owner: @duckyquang.

MEDSYN = Chen et al., "Benchmarking Multi-EviDence SYNthesis in Complex Clinical Cases for
Multimodal Large Language Models" (arXiv:2602.21950). 452 real clinical cases (398 English
from the NEJM Case Records, 54 Chinese from the National Medical Journal of China), each with
several visual clinical-evidence (CE) images -- mean 8.42 images and 3.97 distinct CE types
per case across {CT, MRI, X-ray, Ultrasound, Pathology, Clinical Photography, Other} -- plus
a textual presentation (history, exam, per-CE expert summaries). This is MODALENS's
multi-evidence external-validity control: does the commitment layer / probe hold when a case
carries many images rather than one (GE-03 #39).

The readout target is the benchmark's Final-Diagnosis (FDx) task: a 4-option MCQ (issue #114,
answer_space below). The Differential-Diagnosis (DDx) task is open-ended free text scored by an
LLM judge, so it is not a closed single-token lens readout and is out of scope for the trained
lens; only FDx is cached.

Status: the data is NOT released yet. The official repo github.com/jianing-lab/MEDSYN is a
"Coming soon" placeholder (last pushed 2026-04-13; no files, no license); there is no Hugging
Face mirror. The source images are cropped from copyrighted NEJM / NMJC case reports, so
redistribution and reuse terms are an open governance question for the team, not a settled
license. The raw->Case mapping (``_cases_from_records``) is implemented and unit tested; the
one piece that needs the released layout -- reading raw MEDSYN into records inside
``build_manifest`` -- is left as a marked TODO. See CONTRIBUTING.md §7/§8.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from ..schema import Case, Pair, PairingReport
from .base import (
    DatasetSpec,
)

# finalize is called by build_manifest once released

# The seven visual clinical-evidence types MEDSYN labels each image with (paper §3). The mapping
# stores the per-image type in ``Case.label``; the raw reader should emit one of these strings.
CE_TYPES = (
    "CT",
    "MRI",
    "X-ray",
    "Ultrasound",
    "Pathology",
    "Clinical Photography",
    "Other",
)

SPEC = DatasetSpec(
    name="medsyn",
    owner="duckyquang",
    raw_hint="github.com/jianing-lab/MEDSYN (arXiv:2602.21950; unreleased 'Coming soon' as of 2026-04-13)",
    answer_space=["A", "B", "C", "D"],  # FDx 4-option MCQ (#114); DDx free text is out of lens scope
    notes=(
        "Multi-evidence external-validity control (GE-03 #39). Readout target is the FDx MCQ; "
        "Case.label carries the CE modality for like-for-like discordant swaps. Data unreleased "
        "-- build_manifest's raw reader is a TODO pending the real layout."
    ),
    extra={
        "paper": "arXiv:2602.21950",
        "repo": "https://github.com/jianing-lab/MEDSYN",
        "n_cases": 452,
        "source": "NEJM Case Records (EN) + National Medical Journal of China (ZH)",
        "released": False,
    },
)


def _cases_from_records(records: Iterable[dict]) -> list[Case]:
    """Map normalized MEDSYN case records to the shared ``Case`` schema, one per (case, image).

    Each record is one clinical case::

        {
            "case_id":  "nejm-2019-...",         # stable case key, unique across the benchmark
            "report":   "A 54-year-old ...",     # case presentation text, fixed across the case
            "question": "Most likely diagnosis?\nA) ...\nB) ...\nC) ...\nD) ...",  # FDx MCQ
            "answer":   "C",                      # correct option letter, one of answer_space
            "images":   [{"image_id": "/path/ct_01.png", "ce_type": "CT"}, ...],
        }

    The multi-evidence case is exploded into one ``Case`` per image (as DA-06 #62 requires) so
    the single-image render/pairing pipeline applies unchanged. ``patient_id`` = ``case_id`` so
    a case's images group together; ``label`` = the image's CE modality; ``question``/``answer``
    are the case-level FDx MCQ, shared by every image of the case.
    """
    cases: list[Case] = []
    for rec in records:
        case_key = str(rec["case_id"])
        report = str(rec["report"])
        question = str(rec["question"])
        answer = str(rec["answer"])
        images = rec["images"]
        if not images:
            raise ValueError(f"MEDSYN case {case_key!r} has no images")
        for i, img in enumerate(images):
            ce_type = img.get("ce_type")
            cases.append(
                Case(
                    case_id=f"{case_key}#{i}",
                    patient_id=case_key,
                    image_id=str(img["image_id"]),
                    report=report,
                    label=str(ce_type) if ce_type else None,
                    question=question,
                    answer=answer,
                )
            )
    return cases


def build_manifest(raw_root: str | Path, out_csv: str | Path, limit: int | None = None) -> Path:
    """Map raw MEDSYN into the shared manifest.

    TODO(@duckyquang): implement the raw reader once MEDSYN is released. Read the released
    layout under ``raw_root`` into the record dicts documented in :func:`_cases_from_records`
    (one per case: the presentation text, the FDx MCQ + correct letter, and the list of
    ``(image path, CE type)`` evidence images), honour ``limit``, then::

        return finalize(_cases_from_records(records), out_csv)

    The mapping is done and tested; only this raw read is blocked, because the release does not
    exist yet (SPEC.raw_hint) and its file layout is unknown -- so it is left unimplemented
    rather than guessed. DoD (#62): a real 1-row manifest turns
    tests/test_dataset_smoke.py::-k medsyn green.
    """
    raise NotImplementedError(
        "MEDSYN is not released yet (github.com/jianing-lab/MEDSYN is a 'Coming soon' "
        "placeholder); implement the raw->record read here once a real release exists, then "
        "call finalize(_cases_from_records(records), out_csv). See SPEC and issue #62/#126."
    )


# MEDSYN discordance (#113). A case's images all support the same final diagnosis, so a
# WITHIN-case swap is a no-op (nothing the grounded model should react to) -- exactly the
# degenerate pair #68 warned about for ProbMed. The genuine discordant manipulation is
# cross-case: swap in an image of the SAME CE modality from a DIFFERENT case (a different
# clinical picture), report + FDx MCQ held fixed, so a grounded model's answer should change
# while a text-dominant one stays put. Matching modality keeps the swap like-for-like (a
# CT-for-CT change, not "the picture stopped being a CT"), the same like-for-like discipline
# MIMIC's view filter enforces (DA-09 #75).
_SWAP_SOURCE = "cross_case_same_modality"


def build_pairs_for_medsyn(
    cases: Sequence[Case],
    seed: int = 0,
    allow_random_fallback: bool = False,
) -> tuple[list[Pair], PairingReport]:
    """Build cross-case, modality-matched discordant pairs (MEDSYN policy, #113).

    For each case image, the discordant image is a same-``label`` (same CE modality) image
    from a *different* ``patient_id`` (a different clinical case). Within-case images are never
    used -- they support the same diagnosis, so the swap would be a no-op. Random fallback is
    off by default: a cross-modality swap confounds "wrong picture" with "different kind of
    picture", so a case with no same-modality partner elsewhere is skipped rather than paired
    across modalities.

    Returns ``(pairs, report)``, matching ``build_pairs_for_mimic_cxr``. Not exposed on the
    dataset-agnostic ``modalens pair`` CLI; call it directly.
    """
    rng = np.random.default_rng(seed)
    report = PairingReport(n_cases=len(cases))

    by_modality: dict[str | None, list[Case]] = defaultdict(list)
    for c in cases:
        by_modality[c.label].append(c)
    all_image_ids = [c.image_id for c in cases]

    pairs: list[Pair] = []
    for c in cases:
        swap_id, source = _pick_medsyn_swap(c, by_modality, all_image_ids, rng, allow_random_fallback)
        if swap_id is None:
            report.n_skipped += 1
            report.skipped_case_ids.append(c.case_id)
            continue
        pairs.append(
            Pair(
                case_id=c.case_id,
                report=c.report,
                concordant_image_id=c.image_id,
                discordant_image_id=swap_id,
                swap_source=source,
                label=c.label,
                question=c.question,
                answer=c.answer,
            )
        )
        report.n_paired += 1
        if source == _SWAP_SOURCE:
            report.n_different_label += 1  # closest existing bucket: a matched, different-content swap
        else:
            report.n_random += 1

    return pairs, report


def _pick_medsyn_swap(
    case: Case,
    by_modality: dict[str | None, list[Case]],
    all_image_ids: list[str],
    rng: np.random.Generator,
    allow_random_fallback: bool,
) -> tuple[str | None, str]:
    # same modality, different case (the real discordance)
    if case.label is not None:
        candidates = [
            c
            for c in by_modality[case.label]
            if c.patient_id != case.patient_id and c.image_id != case.image_id
        ]
        if candidates:
            return candidates[int(rng.integers(len(candidates)))].image_id, _SWAP_SOURCE

    # ponytail: cross-case is a strong proxy for different-diagnosis across 452 distinct cases,
    # but two cases can share an FDx; if the release exposes the diagnosis string, also exclude
    # same-diagnosis swaps here (Case has no field for it today -- one label slot, spent on
    # modality). Same for random fallback below: a cross-modality swap is a confound, off by default.
    if allow_random_fallback:
        others = [iid for iid in all_image_ids if iid != case.image_id]
        if others:
            return others[int(rng.integers(len(others)))], "random"

    return None, "none"

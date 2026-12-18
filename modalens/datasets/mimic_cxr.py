"""MIMIC-CXR ingest adapter.  Owner: @felipeocampoos.

Raw data (ready on ORCD, keep it in place, do not copy). ``raw_root`` is the shared data
directory that contains all three of:

    <raw_root>/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files/pNN/pXXXXXXXX/sYYYYYYYY/<dicom_id>.jpg
    <raw_root>/mimic-cxr-reports/pNN/pXXXXXXXX/sYYYYYYYY.txt
    <raw_root>/mimic-cxr-labels/mimic-cxr-2.0.0-{chexpert,metadata,split}.csv.gz

On this ORCD deployment that is ``/orcd/pool/006/lceli_shared/data``. The canonical PhysioNet
layout (``.../physionet.org/files/mimic-cxr-jpg/2.0.0/files/...``) is also accepted as a
fallback so the adapter still works against a plain PhysioNet download elsewhere.

Labels, view and split come from the **official PhysioNet CSVs** under ``mimic-cxr-labels/``
(issue #170): ``-chexpert`` for the 14 finding columns, ``-metadata`` for dicom_id and the
real ``ViewPosition``, and ``-split`` for the official train/validate/test assignment. They
are keyed differently and are joined at ingest by :func:`_official_rows`.

The older ``mimic-cxr-gemma/*_medgemmaChecked.csv`` subset remains only as a deprecated
fallback and should not be used for results: it is an insurance-project extract filtered to
normal studies, in which all 19,364 rows are ``No Finding`` and not one of the thirteen real
findings ever appears. On such a cohort a discordant image swap never changes the
ground-truth answer, so a correctly grounded model is *also* not expected to flip and the
flip rate cannot distinguish grounding from text dominance. It also carries no
``ViewPosition`` column, so the frontal-only swap filter (DA-09 #75) silently never fired.

``patient_id`` = subject_id, so same-patient studies group together and pairing (DA-02) can
use same-patient swaps -- the cleanest discordant signal.

``question``/``answer`` (issue #131 / GL-06 #74): ``Case.report`` is FINDINGS/IMPRESSION
prose, not a question, so it cannot be fed to the model as one (every CHEXPERT_LABELS name
is multi-token, which broke the closed-answer-space contract in ``lens.answer_token_ids_for``
outright). Each case with a usable primary finding instead gets a real per-finding yes/no
``question`` (e.g. "Does this chest X-ray show cardiomegaly?") with a single-token
``answer``, the same closed-yes/no framing VQA-RAD uses. ``Case.label`` keeps the 14-way
CheXpert finding for DA-09's swap-selection tier; it is a pairing signal, not the answer.
Cases with no usable label (every CheXpert column blank/uncertain) stay in the manifest as
swap-image sources but get ``question=answer=None`` and are not cacheable as a primary case
-- filter caching input through :func:`cacheable_pairs`.
"""

from __future__ import annotations

import csv
import gzip
import re
from dataclasses import dataclass, replace
from pathlib import Path

from ..pairing import build_pairs
from ..schema import Case
from ._mimic_cxr_sections import section_text
from .base import DatasetSpec, finalize

# ViewPosition values kept for discordant swaps: a swap must be like-for-like on
# view (DA-09 #75), so lateral/other views are dropped at ingest rather than left
# to leak into a cross-view "swap".
_FRONTAL_VIEWS = {"AP", "PA"}

# The 14 CheXpert finding columns present in the medgemmaChecked split CSVs, in a fixed
# priority order used to pick one primary label per case (positive findings first, "No
# Finding" last since it is only meaningful when nothing else is positive).
CHEXPERT_LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
    "No Finding",
]

_GEMMA_GLOB = "*_{split}_medgemmaChecked.csv"
_GEMMA_ALL_GLOB = "*_medgemmaChecked.csv"

# Official PhysioNet label files (mimic-cxr-jpg 2.0.0 / 2.1.0 share these).
_CHEXPERT_CSV = "mimic-cxr-2.0.0-chexpert.csv.gz"
_METADATA_CSV = "mimic-cxr-2.0.0-metadata.csv.gz"
_SPLIT_CSV = "mimic-cxr-2.0.0-split.csv.gz"

# Our CLI says "val"; the official split column says "validate".
_SPLIT_ALIASES = {"val": "validate", "valid": "validate"}

SPEC = DatasetSpec(
    name="mimic-cxr",
    owner="felipeocampoos",
    raw_hint="/orcd/pool/006/lceli_shared/data (mimic-cxr-images/ + mimic-cxr-reports/ + mimic-cxr-labels/)",
    answer_space=["yes", "no"],
    notes=(
        "Primary spine; same-patient swaps available. Keep raw in lceli (no copy). Labels, "
        "view and split come from the official PhysioNet CSVs in mimic-cxr-labels/ (#170); "
        "the mimic-cxr-gemma subset is normal-only and deprecated. Per-case "
        "question is a real per-finding yes/no ask (Case.question, issue #131 / GL-06 #74); "
        "Case.label stays the 14-way CheXpert finding for DA-09 pairing, separate from the "
        "binary Case.answer."
    ),
)


@dataclass(frozen=True)
class _Layout:
    images_root: Path
    reports_root: Path
    gemma_dir: Path | None
    labels_dir: Path | None


def _resolve_layout(raw_root: str | Path) -> _Layout:
    root = Path(raw_root).expanduser()

    images_root = root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    if not images_root.is_dir():
        # fall back to a plain PhysioNet download layout
        images_root = root / "physionet.org" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    if not images_root.is_dir():
        raise FileNotFoundError(
            f"MIMIC-CXR-JPG images not found under {root}; expected "
            f"mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files/ (or a physionet.org/files/... mirror)."
        )

    reports_root = root / "mimic-cxr-reports"
    if not reports_root.is_dir():
        raise FileNotFoundError(f"MIMIC-CXR reports not found: {reports_root}")

    labels_dir = root / "mimic-cxr-labels"
    if not (labels_dir / _CHEXPERT_CSV).is_file():
        labels_dir = None

    gemma_dir = root / "mimic-cxr-gemma"
    if not gemma_dir.is_dir():
        gemma_dir = None

    if labels_dir is None and gemma_dir is None:
        raise FileNotFoundError(
            f"no MIMIC-CXR label source under {root}: expected either "
            f"mimic-cxr-labels/{_CHEXPERT_CSV} (official PhysioNet, preferred) or "
            f"mimic-cxr-gemma/*_medgemmaChecked.csv (normal-only subset, deprecated)."
        )

    return _Layout(
        images_root=images_root,
        reports_root=reports_root,
        gemma_dir=gemma_dir,
        labels_dir=labels_dir,
    )


def _gemma_rows(gemma_dir: Path, split: str | None):
    """Deprecated row source: the normal-only medgemmaChecked subset (issue #170)."""
    for csv_path in _split_csvs(gemma_dir, split):
        with csv_path.open(newline="") as f:
            yield from csv.DictReader(f)


def _read_csv_gz(path: Path):
    """Yield dict rows from a gzipped CSV."""
    with gzip.open(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def _official_rows(labels_dir: Path, split: str | None):
    """Join the official PhysioNet CSVs into the row shape ``build_manifest`` consumes.

    The three files are keyed differently, so the join is:

    * ``mimic-cxr-2.0.0-metadata.csv.gz``  -- one row per image; source of ``dicom_id``
      and the real ``ViewPosition`` (the gemma mirror had no view column at all, so the
      frontal-only filter DA-09 #75 asks for silently never fired).
    * ``mimic-cxr-2.0.0-split.csv.gz``     -- official train/validate/test, per dicom_id.
    * ``mimic-cxr-2.0.0-chexpert.csv.gz``  -- the 14 label columns, per (subject, study).

    Metadata is streamed rather than materialized; the other two are held as dicts
    (~227k and ~377k small rows).
    """
    chexpert: dict[tuple[str, str], dict[str, str]] = {}
    for row in _read_csv_gz(labels_dir / _CHEXPERT_CSV):
        key = (str(row["subject_id"]).strip(), str(row["study_id"]).strip())
        chexpert[key] = row

    want_split = _SPLIT_ALIASES.get(split, split) if split is not None else None
    splits: dict[str, str] = {}
    for row in _read_csv_gz(labels_dir / _SPLIT_CSV):
        splits[str(row["dicom_id"]).strip()] = str(row["split"]).strip()

    for row in _read_csv_gz(labels_dir / _METADATA_CSV):
        dicom_id = str(row["dicom_id"]).strip()
        if want_split is not None and splits.get(dicom_id) != want_split:
            continue
        key = (str(row["subject_id"]).strip(), str(row["study_id"]).strip())
        labels = chexpert.get(key)
        if labels is None:
            # studies with no CheXpert row at all: keep them as swap-image sources,
            # with every label column blank so _positive_findings yields nothing.
            labels = {}
        merged = {
            "dicom_id": dicom_id,
            "subject_id": row["subject_id"],
            "study_id": row["study_id"],
            "ViewPosition": row.get("ViewPosition", ""),
        }
        for name in CHEXPERT_LABELS:
            merged[name] = labels.get(name, "")
        yield merged


def _split_csvs(gemma_dir: Path, split: str | None) -> list[Path]:
    if split is not None:
        matches = sorted(gemma_dir.glob(_GEMMA_GLOB.format(split=split)))
        if not matches:
            raise FileNotFoundError(
                f"no *_{split}_medgemmaChecked.csv found under {gemma_dir}"
            )
        return matches
    matches = sorted(gemma_dir.glob(_GEMMA_ALL_GLOB))
    if not matches:
        raise FileNotFoundError(f"no *_medgemmaChecked.csv found under {gemma_dir}")
    return matches


def _bucket(subject_id: str) -> str:
    return f"p{subject_id[:2]}"


def _image_path(images_root: Path, subject_id: str, study_id: str, dicom_id: str) -> Path:
    return (
        images_root
        / _bucket(subject_id)
        / f"p{subject_id}"
        / f"s{study_id}"
        / f"{dicom_id}.jpg"
    )


def _report_path(reports_root: Path, subject_id: str, study_id: str) -> Path:
    return reports_root / _bucket(subject_id) / f"p{subject_id}" / f"s{study_id}.txt"


_DEID_PLACEHOLDER = re.compile(r"_{2,}")


def _collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_report_text(raw: str, sections: tuple[str, ...] = ("FINDINGS", "IMPRESSION")) -> str:
    """Pull the requested report sections, cleaned and joined, for ``Case.report``.

    Uses the official MIT-LCP ``section_parser.section_text`` to split the raw report into
    named sections rather than a bespoke regex (see ``CONTRIBUTING.md`` §8). Sections are
    concatenated in the order given by ``sections``, skipping any that are absent; de-id
    placeholders (``___``) are stripped and whitespace collapsed. Fail-closed: returns ``""``
    when none of the requested sections is present, so the caller can drop the case rather
    than silently keep an unrelated section (e.g. just the preamble).
    """
    texts, section_names, _ = section_text(raw)
    by_name: dict[str, str] = {}
    for name, text in zip(section_names, texts):
        by_name.setdefault(name, text)

    wanted = [name.lower() for name in sections]
    parts = [by_name[name] for name in wanted if name in by_name and by_name[name].strip()]
    if not parts:
        return ""

    joined = _DEID_PLACEHOLDER.sub("", " ".join(parts))
    return _collapse_whitespace(joined)


def _positive_findings(row: dict) -> list[str]:
    """Every CheXpert finding positive (== 1.0) for this row, in ``CHEXPERT_LABELS`` order.

    The first element is the primary finding (the question's target); the FULL set is what a
    discordant swap must be scored against (issue #135), since a multi-positive image reports
    more than its primary label. "No Finding" is only meaningful alone, so it is dropped when a
    real finding is also present. Empty means no usable label (every column blank/uncertain) --
    not "healthy".
    """
    positives = [
        name for name in CHEXPERT_LABELS
        if str(row.get(name, "")).strip() in ("1.0", "1")
    ]
    if len(positives) > 1 and "No Finding" in positives:
        positives = [p for p in positives if p != "No Finding"]
    return positives


def _primary_finding(row: dict) -> str | None:
    """The single CheXpert finding used for the question (the first positive, fixed order)."""
    positives = _positive_findings(row)
    return positives[0] if positives else None


def label_positives(label: str | None) -> list[str]:
    """Recover the positive-finding set ``build_manifest`` packed into ``Case.label`` (issue #135)."""
    return label.split("|") if label else []


def _discordant_answer(finding: str, swapped_positives: list[str]) -> str:
    """Ground-truth yes/no for the swapped image against the question's ``finding`` (#135).

    Computed from the swapped image's FULL positive set, not its primary label: a "yes" iff the
    finding the question asks about is actually present on the swapped image. The primary-finding
    shortcut would answer "no" for a multi-positive image whose finding is not first in fixed
    order. "No Finding" questions ask about any acute finding.
    """
    if finding == "No Finding":
        return "yes" if any(p != "No Finding" for p in swapped_positives) else "no"
    return "yes" if finding in swapped_positives else "no"


# Three phrasings of the same clinical ask (EXP-M42 #97): benign rephrasing should not
# move the flip rate/commitment layer if what's being measured is modality grounding
# rather than prompt brittleness. "direct" is the original/default phrasing.
QUESTION_TEMPLATES = ("direct", "clinical", "impression")

_FINDING_TEMPLATES = {
    "direct": "Does this chest X-ray show {finding}?",
    "clinical": "Is there radiographic evidence of {finding} in this chest X-ray?",
    "impression": "Chest X-ray impression: is {finding} present?",
}
_NO_FINDING_TEMPLATES = {
    "direct": "Does this chest X-ray show any acute cardiopulmonary finding?",
    "clinical": "Is there radiographic evidence of any acute cardiopulmonary finding in "
                "this chest X-ray?",
    "impression": "Chest X-ray impression: is any acute cardiopulmonary finding present?",
}

# The two option orders to test for position bias (EXP-M42 #97). This is a textual hint
# appended to the question, not a change to the underlying yes/no token candidates
# (`modalens cache` always reads both "yes" and "no" logits regardless of this phrase) --
# it tests whether merely STATING the options in a given order shifts the model's answer.
_ANSWER_ORDER_SUFFIX = {
    ("yes", "no"): " Answer yes or no.",
    ("no", "yes"): " Answer no or yes.",
}


def question_for_finding(
    finding: str,
    template: str = "direct",
    answer_order: tuple[str, str] | None = None,
) -> str:
    """The yes/no question text for ``finding`` (issue #131 / GL-06 #74).

    Split out from :func:`_question_and_answer` so a case can be asked about ANY finding,
    not only its own primary one (EXP-M52 #162). Both answers are single tokens under the
    real MedGemma tokenizer, matching VQA-RAD's closed yes/no framing.

    ``template`` (EXP-M42 #97): one of ``QUESTION_TEMPLATES``, a benign rephrasing of the
    same clinical ask. ``answer_order``: when given (``("yes","no")`` or ``("no","yes")``),
    appends an explicit "Answer X or Y." hint in that order, to test position-bias
    sensitivity. ``None`` (default) appends no hint at all -- the original phrasing/
    behavior, so existing callers and previously-cached results are unaffected.
    """
    if template not in _FINDING_TEMPLATES:
        raise ValueError(f"template must be one of {QUESTION_TEMPLATES}, got {template!r}")
    if finding == "No Finding":
        question = _NO_FINDING_TEMPLATES[template]
    else:
        question = _FINDING_TEMPLATES[template].format(finding=finding.lower())
    if answer_order is not None:
        question += _ANSWER_ORDER_SUFFIX[answer_order]
    return question


def _question_index() -> dict[str, str]:
    """Every question text :func:`question_for_finding` can produce, mapped to its finding."""
    orders: tuple[tuple[str, str] | None, ...] = (None, *_ANSWER_ORDER_SUFFIX)
    return {
        question_for_finding(finding, template=template, answer_order=order): finding
        for finding in CHEXPERT_LABELS
        for template in QUESTION_TEMPLATES
        for order in orders
    }


_FINDING_BY_QUESTION = _question_index()


def finding_for_question(question: str | None) -> str | None:
    """The CheXpert finding a question written by :func:`question_for_finding` asks about.

    ``None`` for a question this module did not write. The per-finding manifests keep every
    case's ``label`` (its full positive set) and change only ``question`` and ``answer``, so the
    question text is the one place a manifest row or a pair records which finding was asked.
    """
    return _FINDING_BY_QUESTION.get(question) if question else None


def finding_name(finding: str) -> str:
    """The ``CHEXPERT_LABELS`` spelling of a finding given as a name or a slug.

    ``"pleural_effusion"``, ``"pleural effusion"`` and ``"Pleural Effusion"`` all return
    ``"Pleural Effusion"``. Raises on anything else, so a mistyped finding cannot be scored
    as absent from every study.
    """
    key = finding.strip().replace("_", " ").lower()
    for name in CHEXPERT_LABELS:
        if name.lower() == key:
            return name
    raise ValueError(f"not a CheXpert finding: {finding!r}")


def answer_for_finding(finding: str, positives: list[str]) -> str:
    """Ground-truth yes/no for ``finding`` against a case's FULL positive set (#162).

    Mirrors :func:`_discordant_answer`'s logic, which already scores an arbitrary finding
    against an arbitrary positive set for the swapped image (#135). Using the full set (not
    the primary finding) is what makes it correct to ask about a finding the case does not
    happen to lead with: a multi-positive case answers "yes" for every finding it actually
    has, not only the one that sorts first in ``CHEXPERT_LABELS``.
    """
    return _discordant_answer(finding, positives)


def _question_and_answer(
    primary_finding: str,
    template: str = "direct",
    answer_order: tuple[str, str] | None = None,
) -> tuple[str, str]:
    """Question + answer for a case's own primary finding (the default single-question path).

    ``primary_finding`` is always a column that read positive for this row, so the expected
    answer is "yes" except for the dedicated "No Finding" phrasing, which asks the negative.
    """
    question = question_for_finding(primary_finding, template=template, answer_order=answer_order)
    if primary_finding == "No Finding":
        return question, "no"
    return question, "yes"


def _subject_id(row: dict) -> str:
    # the gemma CSVs were produced by a pandas merge and carry "subject_id_x";
    # the official metadata CSV has a plain "subject_id".
    value = row.get("subject_id_x", row.get("subject_id"))
    return str(int(float(value)))


def _study_id(row: dict) -> str:
    return str(int(float(row["study_id"])))


def build_manifest(
    raw_root: str | Path,
    out_csv: str | Path,
    limit: int | None = None,
    split: str | None = None,
    sections: tuple[str, ...] = ("FINDINGS", "IMPRESSION"),
    finding: str | None = None,
    question_template: str = "direct",
    answer_order: tuple[str, str] | None = None,
) -> Path:
    """Map MIMIC-CXR to the shared manifest.

    Args:
        raw_root: shared data directory holding mimic-cxr-images/, mimic-cxr-reports/, and
            mimic-cxr-gemma/ (see module docstring).
        out_csv: manifest output path.
        limit: cap the number of output cases (for the 1-sample smoke run).
        split: restrict to one of the pre-defined "train"/"val"/"test" splits from
            mimic-cxr-gemma; ``None`` combines all three. Not exposed on the shared CLI
            (``modalens ingest`` only passes raw/out/limit); call this function directly to
            build per-split manifests.
        sections: report sections to keep, passed straight through to
            ``extract_report_text`` (default: FINDINGS + IMPRESSION). Used for the
            report-section ablation (EXP-M24 #81) to build FINDINGS-only /
            IMPRESSION-only variants; not exposed on the shared CLI either -- call this
            function directly.
        finding: ask every case about THIS CheXpert finding instead of its own primary one
            (EXP-M52 #162). Ground truth comes from each case's full positive set, so a case
            that does not have the finding correctly answers "no". ``None`` (default) keeps
            the original behavior: each case is asked about its own primary finding, which
            makes every answer "yes" except "No Finding" cases. Asking one fixed finding
            across all cases is what removes the fixed-order tie-break confound and produces
            a genuinely balanced yes/no split.
        question_template: one of ``QUESTION_TEMPLATES`` (EXP-M42 #97), a benign rephrasing
            of the same clinical question. Default ``"direct"`` is the original phrasing;
            unaffected callers see no change.
        answer_order: when given (``("yes","no")`` or ``("no","yes")``), appends an explicit
            "Answer X or Y." hint in that order (EXP-M42 #97), to test position-bias
            sensitivity to how the options are stated. ``None`` (default) appends no hint --
            unaffected callers see no change. Does not change which tokens `modalens cache`
            reads -- ``--answers`` still covers both "yes" and "no" either way; only the
            prompt text differs.
    """
    if finding is not None and finding not in CHEXPERT_LABELS:
        raise ValueError(f"finding must be one of CHEXPERT_LABELS, got {finding!r}")
    layout = _resolve_layout(raw_root)
    if layout.labels_dir is not None:
        label_source = f"official PhysioNet CSVs ({layout.labels_dir})"
        rows = _official_rows(layout.labels_dir, split)
    else:
        # Deprecated fallback: the medgemmaChecked subset is filtered to normal studies
        # (every row "No Finding", issue #170), so the discordant swap never changes the
        # ground-truth answer and flip rate cannot separate grounding from text dominance.
        label_source = f"DEPRECATED gemma subset ({layout.gemma_dir})"
        print(
            "mimic-cxr: WARNING using the medgemmaChecked label subset, which is filtered "
            "to normal studies (issue #170). Flip-rate results on it are not interpretable. "
            "Install the official CheXpert/metadata/split CSVs under mimic-cxr-labels/."
        )
        rows = _gemma_rows(layout.gemma_dir, split)

    cases: list[Case] = []
    seen_dicom_ids: set[str] = set()
    n_missing_image = 0
    n_missing_report = 0
    n_no_section = 0
    n_non_frontal = 0
    n_no_label = 0

    for row in rows:
        dicom_id = str(row["dicom_id"]).strip()
        if not dicom_id or dicom_id in seen_dicom_ids:
            continue

        # view filter: only frontal views are valid swap candidates (DA-09
        # #75); "ViewPosition" absent entirely (e.g. a mirror without it)
        # is not filtered, since we can't verify it either way
        view_position = row.get("ViewPosition")
        if view_position and view_position.strip() not in _FRONTAL_VIEWS:
            n_non_frontal += 1
            continue

        subject_id = _subject_id(row)
        study_id = _study_id(row)

        image_path = _image_path(layout.images_root, subject_id, study_id, dicom_id)
        if not image_path.is_file():
            n_missing_image += 1
            continue

        report_path = _report_path(layout.reports_root, subject_id, study_id)
        if not report_path.is_file():
            n_missing_report += 1
            continue

        report = extract_report_text(report_path.read_text(), sections=sections)
        if not report:
            n_no_section += 1
            continue

        # Case admission is unchanged from before #131: every row with an image and
        # a report stays in the manifest, including ones with no usable CheXpert
        # label, because those still serve as same-patient/different-label swap
        # image sources for OTHER cases (pairing.build_pairs draws candidates from
        # the full case pool). Only whether THIS case gets a real question/answer
        # (and is therefore cacheable as a primary case) depends on having one.
        positives = _positive_findings(row)
        if not positives:
            n_no_label += 1
            label, question, answer = None, None, None
        elif finding is not None:
            # EXP-M52 #162: ask every case about the SAME finding. The label still
            # carries the full positive set (so pairing and #135 scoring are
            # unchanged); only the question and its ground truth are fixed.
            label = "|".join(positives)
            question = question_for_finding(
                finding, template=question_template, answer_order=answer_order
            )
            answer = answer_for_finding(finding, positives)
        else:
            # label carries the FULL positive set (primary first), so a discordant swap
            # can be scored against the swapped image's real findings (issue #135). The
            # primary finding, positives[0], still drives the question.
            label = "|".join(positives)
            question, answer = _question_and_answer(
                positives[0], template=question_template, answer_order=answer_order
            )

        seen_dicom_ids.add(dicom_id)
        cases.append(
            Case(
                case_id=dicom_id,
                patient_id=f"p{subject_id}",
                image_id=str(image_path),
                report=report,
                label=label,
                question=question,
                answer=answer,
            )
        )
        if limit is not None and len(cases) >= limit:
            break

    if n_missing_image or n_missing_report or n_no_section or n_non_frontal or n_no_label:
        sections_desc = " or ".join(sections)
        print(
            f"mimic-cxr: labels from {label_source}. "
            f"skipped {n_missing_image} rows with no jpg, "
            f"{n_missing_report} rows with no report (partial mirror), "
            f"{n_no_section} rows with none of [{sections_desc}], "
            f"{n_non_frontal} rows with a non-frontal ViewPosition; kept but left "
            f"question/answer unset for {n_no_label} rows with every CheXpert column "
            f"blank/uncertain (no well-posed yes/no question, issue #131) -- still usable as "
            f"swap-image sources, not cacheable as a primary case"
        )

    return finalize(cases, out_csv)


_STUDY_ID_RE = re.compile(r"/s(\d+)/")


def _study_id_of(case: Case) -> str | None:
    """Recover the study id ``_image_path`` encoded in ``Case.image_id``.

    Used as the ``pairing.build_pairs`` ``group_key`` so a same-patient swap
    never picks a sibling image from the same study/exam (DA-09 #75).
    """
    m = _STUDY_ID_RE.search(case.image_id)
    return m.group(1) if m else None


def build_pairs_for_mimic_cxr(
    cases: list[Case],
    seed: int = 0,
    allow_random_fallback: bool = True,
    finding: str | None = None,
):
    """``pairing.build_pairs`` with the MIMIC-CXR swap policy (DA-09 #75), scored for #135.

    Excludes same-study sibling images from the same-patient swap tier (a second
    view from the same exam is not a real discordance manipulation) via
    ``group_key=_study_id_of``. Then sets ``Pair.discordant_answer`` from the swapped image's
    full CheXpert positive set (issue #135), so "did the model track the swapped image" is
    scoreable, not just "did it stick with the report". Not exposed on the shared
    ``modalens pair`` CLI, which is dataset-agnostic; call this directly.

    ``Pair.discordant_answer`` is the swapped image's label for the finding the case's
    QUESTION asks about. Pass ``finding`` when every case was asked the same finding (a
    per-finding manifest, ``build_manifest(finding=...)`` or
    ``scripts/derive_per_finding_manifest.py``). Left as ``None``, the asked finding is read
    from each case's question (:func:`finding_for_question`); only a question this module did
    not write falls back to the case's primary finding.

    Until 2026-12-09 this function always scored against the case's primary finding
    (``label_positives(c.label)[0]``). A per-finding manifest keeps ``label`` unchanged and
    changes only the question, so every per-finding pairs file built before that date carries
    the one-question file's ``discordant_answer`` unchanged: one value per pair, the same for
    all findings, and not the label of the asked finding. Score such files with
    :func:`substitute_asked_label`.
    """
    asked = finding_name(finding) if finding is not None else None
    pairs, report = build_pairs(
        cases, seed=seed, allow_random_fallback=allow_random_fallback,
        group_key=_study_id_of,
    )
    positives_by_image = {c.image_id: label_positives(c.label) for c in cases}
    case_by_id = {c.case_id: c for c in cases}

    def _asked_finding(case_id: str) -> str | None:
        case = case_by_id.get(case_id)
        if case is None or not case.label:
            return None  # no usable label: no question, nothing to score (issue #131)
        if asked is not None:
            return asked
        return finding_for_question(case.question) or label_positives(case.label)[0]

    scored = [
        replace(p, discordant_answer=_discordant_answer(f, positives_by_image.get(p.discordant_image_id, [])))
        if (f := _asked_finding(p.case_id)) is not None
        else p
        for p in pairs
    ]
    return scored, report


def load_positives_by_image(manifest_csv: str | Path) -> dict[str, list[str]]:
    """``image_id`` to CheXpert positive set, read from a MIMIC manifest's ``label`` column.

    The base manifest (``mimic_<split>.csv``) and every per-finding manifest carry the same
    ``label`` column, so any of them serves. An image with no usable label maps to ``[]``.
    """
    csv.field_size_limit(1 << 24)  # the report column can be long
    with Path(manifest_csv).open(newline="") as fh:
        return {row["image_id"]: label_positives(row.get("label") or None) for row in csv.DictReader(fh)}


def _field(record, name: str):
    return record.get(name) if isinstance(record, dict) else getattr(record, name, None)


def substitute_asked_label(
    record,
    finding: str,
    positives_by_image: dict[str, list[str]],
    pairs: list | None = None,
) -> str:
    """Yes/no label of the substitute (swapped-in) study for the finding the trial asked about.

    This is the one definition of the swapped image's ground truth in a per-finding design,
    and the same rule that labels the original image (:func:`answer_for_finding`): ``yes`` iff
    ``finding`` is in the substitute study's own CheXpert positive set.

    Use it instead of reading ``discordant_answer`` whenever one pair is asked more than one
    finding. In per-finding pairs files built before 2026-12-09, and in every per-trial output
    written from them, ``discordant_answer`` is a pair-level flag (the swapped image's label
    for the source case's primary finding), identical across the findings of a pair.

    ``record`` is a ``Pair``, a pairs-file row or a per-trial output row. The substitute image
    is ``record["discordant_image_id"]`` when the record carries it; a per-trial row that does
    not is resolved through ``pairs`` (the rows of the pairs file the run read, in file order)
    by its ``pair_index``, and the row's ``answer`` is checked against that pair's own label so
    a misaligned pairs file is an error. ``finding`` is a CheXpert name or slug.
    ``positives_by_image`` comes from :func:`load_positives_by_image`. Raises rather than
    guessing when the substitute image cannot be resolved or is not in the manifest.
    """
    image_id = _field(record, "discordant_image_id")
    if image_id is None:
        pair_index = _field(record, "pair_index")
        if pairs is None or pair_index is None:
            raise ValueError(
                "record names no discordant_image_id; pass the pairs it was built from and a "
                "record carrying pair_index"
            )
        pair = pairs[int(pair_index)]
        image_id = _field(pair, "discordant_image_id")
        # The original-image label is the one thing a per-trial row and its pair both state
        # for the asked finding, so it catches a pairs file in a different order or split.
        own, answer = _field(pair, "label"), _field(record, "answer")
        expected = answer_for_finding(finding_name(finding), label_positives(own)) if own else None
        if expected is not None and answer in ("yes", "no") and answer != expected:
            raise ValueError(
                "pairs are not aligned with the record: the original-image label differs"
            )
    if image_id not in positives_by_image:
        raise KeyError("substitute image is not in the manifest the positive sets were read from")
    return _discordant_answer(finding_name(finding), positives_by_image[image_id])


def cacheable_pairs(pairs: list) -> list:
    """Pairs with a real question (issue #131 / GL-06 #74), ready for ``modalens cache``.

    Pass the FULL pairing output through here, not a pre-filtered case list -- cases with
    no usable CheXpert label still need to stay in ``build_pairs_for_mimic_cxr``'s input so
    they remain eligible same-patient/different-label swap-image sources for other cases.
    This filters the output, after swap selection, to the subset actually safe to render:
    a pair whose own ``question`` is unset would otherwise fall back to feeding the raw
    FINDINGS/IMPRESSION prose to the model as if it were a question, reproducing #131.
    """
    return [p for p in pairs if p.question is not None]

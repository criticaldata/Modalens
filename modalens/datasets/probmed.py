"""ProbMed ingest adapter. Owner: @PeterLi-jpg.

ProbMed (Yan et al., ACL 2025 Findings; HF ``rippleripple/ProbMed``) is adversarial/procedural
medical VQA. Its causal signal is NOT an image swap: each image carries a ground-truth (``*_gt``)
question whose real attribute is present (answer "yes") and a hallucinated (``*_hallu``) question
whose attribute is absent (answer "no"), on the SAME image. So — unlike VQA-RAD's cross-image
swap — ProbMed's manipulation is the gt<->hallucinated pair, which ``build_pairs_for_probmed``
(#108) consumes and which the paper runs through the shared cache -> commitment -> probe -> AURC
pipeline (#122), broken out per question family (#106, #107).

This adapter therefore emits one ``Case`` per QA item and preserves the adversarial structure
in ``label`` so the ProbMed pairing can link partners:

    case_id    = f"{image_group}::{qa_type}#{idx}"   (unique)
    patient_id = ProbMed ``id`` (the image group; gt and hallu of one image share it)
    image_id   = the resolved image path
    report     = the literal question (so it doubles as the question; ``Case.question`` stays None)
    answer     = the single-token ground-truth yes/no (main's readout field)
    label      = "family|polarity|group_key"  (family, gt/adversarial polarity, and the key a
                 gt shares with its hallucinated partner — see ``parse_label``)

Question families (from ``qa_type``): modality, body_part, abnormality (a single ungated
yes/no gate, no adversarial partner), entity, grounding. ``polarity`` is ``gt`` for ``*_gt``
and the abnormality gate, ``adversarial`` for ``*_hallu``.

Expected raw layout (gated HF dataset)::

    <raw_root>/test/test.json            # the QA records
    <raw_root>/test/probmed/<name>.png   # images, referenced by the "image" field

The ``test.json`` file itself may also be passed as ``raw_root`` when ``probmed/`` is beside it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..schema import Case
from .base import DatasetSpec, finalize

SOURCE_URL = "https://huggingface.co/datasets/rippleripple/ProbMed"
LICENSE = "gated (see dataset card); images compiled from MedICaT + ChestX-ray14"
_JSON_NAME = "test.json"
_REQUIRED = ("id", "image", "image_type", "qa_type", "question", "answer")

SPEC = DatasetSpec(
    name="probmed",
    owner="PeterLi-jpg",
    raw_hint=f"Gated HF dataset: {SOURCE_URL} (test/test.json + test/probmed/*.png)",
    answer_space=["yes", "no"],
    notes=(
        "Adversarial VQA. One Case per QA item; label = family|polarity|group_key preserves "
        "the gt<->hallucinated structure for build_pairs_for_probmed (#108). answer = gt yes/no."
    ),
    extra={
        "license": LICENSE,
        "source_url": SOURCE_URL,
        "manipulation": "adversarial (gt vs hallucinated attribute, same image); not an image swap",
        "split_unit": "group_key (never split a gt/adversarial pair across train/test)",
    },
)


def _norm_answer(ans: str) -> str:
    a = str(ans).strip().lower().rstrip(".")
    if a not in ("yes", "no"):
        raise ValueError(f"ProbMed answers must be yes/no, got {ans!r}")
    return a


def _finding_index(qa_type: str) -> str | None:
    """The per-image finding index of an entity/grounding qa_type.

    Returns the LAST numeric ``_``-token wherever it sits, so a gt and its hallucinated partner
    recover the same index regardless of token order (``entity_gt_3`` and ``entity_hallu_3`` ->
    "3"; also robust to ``position_3_hallu``). ``None`` when there is no numeric token.
    """
    digits = [tok for tok in qa_type.split("_") if tok.isdigit()]
    return digits[-1] if digits else None


def classify(qa_type: str) -> tuple[str, str, str | None]:
    """Map a raw qa_type to (family, polarity, k).

    Families: modality / body_part / abnormality / entity / grounding. ``*_gt`` and the ungated
    ``abnormality`` question are ``gt``; ``*_hallu`` is ``adversarial``. ``k`` is the per-image
    finding index (entity/grounding only), so a gt and its hallucinated partner share a group_key.

    An unrecognized family raises rather than silently bucketing into ``grounding`` (#240): a
    ProbMed qa_type outside the five known families is a data-drift signal, not a grounding case.
    """
    qt = qa_type.strip()
    if qt == "abnormality":
        return "abnormality", "gt", None
    family = next((f for f in ("modality", "body_part", "entity", "grounding") if f in qt), None)
    if family is None:
        raise ValueError(f"unrecognized ProbMed qa_type family: {qa_type!r}")
    polarity = "adversarial" if "hallu" in qt else "gt"
    k = _finding_index(qt) if family in ("entity", "grounding") else None
    return family, polarity, k


def make_group_key(image_group: str, family: str, k: str | None) -> str:
    """Public wrapper building a ProbMed gt/hallucinated partner key (#436)."""
    return _group_key(image_group, family, k)


def _group_key(image_group: str, family: str, k: str | None) -> str:
    """Key a gt item and its hallucinated partner share (same image, same family[, finding])."""
    if family in ("modality", "body_part", "abnormality"):
        return f"{image_group}::{family}"
    return f"{image_group}::{family}::{k}"


def encode_label(family: str, polarity: str, group_key: str) -> str:
    return f"{family}|{polarity}|{group_key}"


def parse_label(label: str) -> dict:
    """Inverse of :func:`encode_label`, for build_pairs_for_probmed / per-family analysis."""
    family, polarity, group_key = label.split("|", 2)
    return {"family": family, "polarity": polarity, "group_key": group_key}


def normalize_polarity(polarity: str, model_answer: str) -> dict:
    """Polarity-normalized reading of a yes/no answer (PM-03 #107).

    ProbMed uses one binary vocabulary but "yes" plays two roles: on a ``gt`` question it affirms
    a REAL attribute (correct), on an ``adversarial`` (hallucinated) question it affirms an ABSENT
    attribute (accepting a false premise). Without normalizing, a per-family breakdown that pools
    families conflates "yes = grounded" with "yes = hallucinated". This maps a raw yes/no answer to
    canonical, polarity-free signals so the same word means the same thing across families:

      affirmed               : the model said yes to the attribute posed in the question
      correct                : affirmed a real attribute, or rejected a hallucinated one
      false_premise_accepted : an adversarial question the model affirmed (a hallucination)

    Feeds the per-family analysis (#106) and the readout target (GL-02 answer_token_ids_for stays
    ["yes","no"] for every family; only the interpretation is per-family here).
    """
    if polarity not in ("gt", "adversarial"):
        raise ValueError(f"polarity must be gt|adversarial, got {polarity!r}")
    affirmed = str(model_answer).strip().lower().rstrip(".").startswith("y")
    return {
        "affirmed": affirmed,
        "correct": affirmed if polarity == "gt" else (not affirmed),
        "false_premise_accepted": polarity == "adversarial" and affirmed,
    }


def _resolve_layout(raw_root: str | Path) -> tuple[Path, Path]:
    root = Path(raw_root).expanduser()
    if root.is_file():
        return root, root.parent
    if (root / "test" / _JSON_NAME).is_file():
        return root / "test" / _JSON_NAME, root / "test"
    if (root / _JSON_NAME).is_file():
        return root / _JSON_NAME, root
    raise FileNotFoundError(
        f"ProbMed metadata not found under {raw_root!r}; download the gated dataset from "
        f"{SOURCE_URL} (test/test.json)."
    )


def _load_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty JSON list of ProbMed records")
    missing = [k for k in _REQUIRED if k not in data[0]]
    if missing:
        raise ValueError(f"{path}: records missing required fields {missing}: {list(data[0])}")
    return data


def build_manifest(raw_root: str | Path, out_csv: str | Path, limit: int | None = None) -> Path:
    """Map ProbMed's test.json to shared ``Case`` rows, preserving the adversarial structure.

    ``limit`` caps the number of emitted cases. Only rows with a yes/no answer and an image
    present on disk are kept (so the downstream cache/render always finds the image).
    """
    metadata_path, image_dir = _resolve_layout(raw_root)
    rows = _load_rows(metadata_path)

    cases: list[Case] = []
    for idx, e in enumerate(rows):
        answer = _norm_answer(e["answer"])
        image_field = str(e["image"]).strip()
        image_path = (image_dir / image_field).resolve()
        if not image_path.is_file():
            continue
        raw_id = str(e["id"])
        family, polarity, k = classify(str(e["qa_type"]))
        cases.append(
            Case(
                # Keep the raw id in case_id for backward-compatible provenance,
                # but use the actual image field for the pair label.  The gated
                # release reuses an id for some distinct images.
                case_id=f"{raw_id}::{e['qa_type']}#{idx}",
                patient_id=raw_id,
                image_id=str(image_path),
                report=str(e["question"]).strip(),
                answer=answer,
                label=encode_label(family, polarity, _group_key(image_field, family, k)),
            )
        )
        if limit is not None and len(cases) >= limit:
            break
    if not cases:
        raise ValueError(
            "no ProbMed cases produced; check that test/test.json and its images are present"
        )
    return finalize(cases, out_csv)


@dataclass(frozen=True)
class ProbMedAdversarialPair:
    """A ground-truth case paired with its hallucinated-attribute partner.

    Both are the SAME image; the manipulation is gt-question vs hallucinated-question (a false
    premise the model must reject by looking), NOT an image swap. ``build_pairs`` (same-patient/
    different-label) fabricates cross-modality or no-op image swaps here (#68), so ProbMed uses
    this pairing instead. Downstream (#122) reads the concordant readout from ``gt_case_id`` and
    the discordant readout from ``adversarial_case_id`` when assembling the ReadoutStore.
    """

    group_key: str
    family: str
    gt_case_id: str
    adversarial_case_id: str


def build_pairs_for_probmed(cases: list[Case]) -> tuple[list[ProbMedAdversarialPair], dict]:
    """Pair each ``polarity="gt"`` case with its ``polarity="adversarial"`` partner (PM-04 #108).

    Partners share the ``group_key`` written by the adapter (same image, same family[, finding]).
    Never falls through to the shared same-patient/different-label swap (which #68 showed
    fabricates nonsense pairs for ProbMed). The abnormality gate (no hallucinated partner) and
    any group missing a side are reported, not fabricated into a pair.

    Returns ``(pairs, report)``. ``report`` mirrors ``PairingReport``'s counting spirit but is a
    plain dict since these are not same-patient image swaps.
    """
    by_group: dict[str, dict[str, list[tuple[Case, dict]]]] = defaultdict(
        lambda: {"gt": [], "adversarial": []}
    )
    n_gate = 0
    for c in cases:
        if not c.label:
            raise ValueError(f"case {c.case_id} has no label; run the ProbMed adapter first")
        meta = parse_label(c.label)
        if meta["family"] == "abnormality":
            n_gate += 1
            continue
        by_group[meta["group_key"]][meta["polarity"]].append((c, meta))

    pairs: list[ProbMedAdversarialPair] = []
    n_unpaired = 0   # cases in a group missing one side entirely
    n_surplus = 0    # extra gt/adversarial beyond the one pair a group contributes
    for gk, side in by_group.items():
        gts, advs = side["gt"], side["adversarial"]
        if not gts or not advs:
            n_unpaired += len(gts) + len(advs)
            continue
        gt_c, meta = gts[0]
        adv_c, _ = advs[0]
        pairs.append(ProbMedAdversarialPair(gk, meta["family"], gt_c.case_id, adv_c.case_id))
        n_surplus += (len(gts) - 1) + (len(advs) - 1)  # extras not folded into the pair (#240)

    report = {
        "n_cases": len(cases),
        "n_groups": len(by_group),
        "n_pairs": len(pairs),
        "n_gate_cases": n_gate,
        "n_unpaired_cases": n_unpaired,
        "n_surplus_cases": n_surplus,
    }
    # every case is accounted for: paired (x2), the abnormality gate, missing-side, or surplus.
    accounted = 2 * len(pairs) + n_gate + n_unpaired + n_surplus
    if accounted != len(cases):
        raise AssertionError(
            f"ProbMed pairing lost cases: 2*{len(pairs)}+gate{n_gate}+unpaired{n_unpaired}"
            f"+surplus{n_surplus} = {accounted} != n_cases {len(cases)}"
        )
    return pairs, report

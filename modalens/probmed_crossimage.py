"""Pure ProbMed helpers for decisive cross-image experiments.

The model runner is deliberately kept separate from these functions.  This module owns the
parts of the experiment that can be checked without a GPU: selecting an opposite-answer partner,
recording the provenance of that choice, and summarising the clustered commitment diagnostic.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence
from zipfile import ZipFile

import numpy as np

from .datasets.probmed import parse_label
from .schema import Case


KNOWN_CROSSIMAGE_FAMILIES = ("modality", "body_part", "entity", "grounding")


def normalize_question(text: str) -> str:
    """Normalise a question only for matching equivalent partner prompts."""
    return re.sub(r"[^a-z0-9 ]+", " ", str(text).lower()).strip()


def source_group(case_id: str) -> str:
    """Return the image-group prefix used by the ProbMed manifest.

    Cross-image analyses must cluster rows by the source image group rather than treating every
    question as independent.  A malformed id is an input error, not a new singleton cluster.
    """
    if "::" not in str(case_id):
        raise ValueError(f"ProbMed case id lacks an image-group separator: {case_id!r}")
    group, _ = str(case_id).split("::", 1)
    if not group:
        raise ValueError(f"ProbMed case id has an empty image group: {case_id!r}")
    return group


@dataclass(frozen=True)
class DecisivePartner:
    """Auditable description of one fixed-question, opposite-answer image swap."""

    source_case_id: str
    partner_case_id: str
    source_image_id: str
    partner_image_id: str
    source_image_group: str
    partner_image_group: str
    family: str
    group_key: str
    normalized_question: str
    source_polarity: str
    partner_polarity: str
    source_answer: str
    partner_answer: str
    expected_source_answer: str
    expected_partner_answer: str

    def as_dict(self) -> dict:
        """Serialize the evidence fields written beside a run."""
        return {
            "source_case_id": self.source_case_id,
            "partner_case_id": self.partner_case_id,
            "source_image_id": self.source_image_id,
            "partner_image_id": self.partner_image_id,
            "source_image_group": self.source_image_group,
            "partner_image_group": self.partner_image_group,
            "family": self.family,
            "group_key": self.group_key,
            "normalized_question": self.normalized_question,
            "source_polarity": self.source_polarity,
            "partner_polarity": self.partner_polarity,
            "source_answer": self.source_answer,
            "partner_answer": self.partner_answer,
            "expected_source_answer": self.expected_source_answer,
            "expected_partner_answer": self.expected_partner_answer,
            "decisive_partner_verified": True,
        }


def choose_decisive_partners(
    cases: Sequence[Case],
    source_case_ids: Iterable[str],
    seed: int = 0,
) -> tuple[dict[str, DecisivePartner], list[str], dict[str, int | float]]:
    """Select opposite-polarity partners without allowing no-op or self-pairs.

    A source ``gt`` case requires an ``adversarial`` image carrying the same normalised
    question, and vice versa.  The selected image must come from another image group and must
    carry the opposite ground-truth answer (``yes`` versus ``no``).  Cases without such a
    partner are returned in ``excluded`` rather than paired at random.
    """
    requested = [str(case_id) for case_id in source_case_ids]
    by_id: dict[str, Case] = {}
    for case in cases:
        if case.case_id in by_id:
            raise ValueError(f"duplicate ProbMed case id: {case.case_id!r}")
        by_id[case.case_id] = case

    image_to_group: dict[str, str] = {}
    for case in cases:
        prior = image_to_group.setdefault(case.image_id, case.patient_id)
        if prior != case.patient_id:
            raise ValueError(
                f"image {case.image_id!r} is assigned to multiple ProbMed image groups"
            )

    # Keep one representative case per image.  Multiple QA rows can point to the same image;
    # allowing one image to appear several times in the candidate list would change the sampling
    # distribution for no scientific reason.
    candidates: dict[tuple[str, str], dict[str, Case]] = defaultdict(dict)
    for case in cases:
        if not case.label:
            raise ValueError(f"case {case.case_id} has no ProbMed label")
        meta = parse_label(case.label)
        polarity = meta["polarity"]
        candidates[(normalize_question(case.report), polarity)].setdefault(case.image_id, case)

    rng = np.random.default_rng(seed)
    records: dict[str, DecisivePartner] = {}
    excluded: list[str] = []
    for case_id in requested:
        if case_id not in by_id:
            raise ValueError(f"source case id is not in the manifest: {case_id!r}")
        case = by_id[case_id]
        if not case.label:
            raise ValueError(f"case {case.case_id} has no ProbMed label")
        meta = parse_label(case.label)
        source_polarity = meta["polarity"]
        if source_polarity not in ("gt", "adversarial"):
            raise ValueError(f"unexpected ProbMed polarity: {source_polarity!r}")
        partner_polarity = "adversarial" if source_polarity == "gt" else "gt"
        expected_source = "yes" if source_polarity == "gt" else "no"
        expected_partner = "no" if source_polarity == "gt" else "yes"

        if str(case.answer).strip().lower() != expected_source:
            raise ValueError(
                f"source {case.case_id} has polarity {source_polarity!r} but answer "
                f"{case.answer!r}; expected {expected_source!r}"
            )

        pool = [
            candidate
            for candidate in candidates.get(
                (normalize_question(case.report), partner_polarity), {}
            ).values()
            if candidate.patient_id != case.patient_id and candidate.image_id != case.image_id
        ]
        # Stable ordering makes the random seed the only source of partner variation.
        pool.sort(key=lambda candidate: (candidate.image_id, candidate.case_id))
        if not pool:
            excluded.append(case_id)
            continue
        partner = pool[int(rng.integers(0, len(pool)))]
        if str(partner.answer).strip().lower() != expected_partner:
            raise AssertionError(
                f"candidate {partner.case_id} has answer {partner.answer!r}; "
                f"expected {expected_partner!r}"
            )
        partner_meta = parse_label(partner.label or "")
        if partner_meta["polarity"] != partner_polarity:
            raise AssertionError(f"candidate {partner.case_id} has the wrong polarity")
        if partner.patient_id == case.patient_id or partner.image_id == case.image_id:
            raise AssertionError(f"invalid self/same-group partner for {case.case_id}")

        records[case_id] = DecisivePartner(
            source_case_id=case.case_id,
            partner_case_id=partner.case_id,
            source_image_id=case.image_id,
            partner_image_id=partner.image_id,
            source_image_group=case.patient_id,
            partner_image_group=partner.patient_id,
            family=meta["family"],
            group_key=meta["group_key"],
            normalized_question=normalize_question(case.report),
            source_polarity=source_polarity,
            partner_polarity=partner_polarity,
            source_answer=expected_source,
            partner_answer=expected_partner,
            expected_source_answer=expected_source,
            expected_partner_answer=expected_partner,
        )

    total = len(records) + len(excluded)
    stats: dict[str, int | float] = {
        "n_requested": len(requested),
        "n_used": len(records),
        "n_excluded_no_decisive_partner": len(excluded),
        "coverage": len(records) / total if total else 0.0,
        "n_distinct_partner_images": len({record.partner_image_id for record in records.values()}),
        # Counted, not asserted. These were literal zeros while validate_probmed_record.py
        # checked both against 0, so those two checks could never fire: they read a constant
        # the producer always wrote. The per-record loop in the validator does check both
        # properties individually and is what actually protects the result, so this was never
        # a hole in the science, but the artifact published two numbers that looked measured
        # and were not. Deriving them means the summary and the per-record gate can now
        # disagree, which is the whole point of having both. n_distinct_partner_images two
        # lines above already did this and is cross-checked by the validator.
        "n_self_pairs": sum(1 for r in records.values()
                            if r.source_image_id == r.partner_image_id),
        "n_same_group_pairs": sum(1 for r in records.values()
                                  if r.source_image_group == r.partner_image_group),
    }
    return records, excluded, stats


def _npz_member(path: str | Path, name: str) -> np.ndarray:
    """Read one array from a compressed store without inflating its residual tensor."""
    with ZipFile(path) as archive:
        try:
            raw = archive.read(name)
        except KeyError as exc:
            raise ValueError(f"store {path!s} has no {name}") from exc
    return np.load(BytesIO(raw), allow_pickle=False)


def compare_concordant_readouts(
    store: str | Path,
    reference_store: str | Path,
) -> dict[str, object]:
    """Compare a cross-image store with the same cases in a question-swap store.

    This is a CPU-only provenance check. It reads only ``case_ids.npy`` and
    ``concordant.npy`` from each compressed store, so it does not load the large residual
    tensor. ``agreement_rate`` is final-layer argmax agreement; the all-layer rate and
    exact numeric equality are retained to distinguish a final-answer check from a full
    readout identity check.
    """
    store_ids = [str(value) for value in _npz_member(store, "case_ids.npy")]
    reference_ids = [str(value) for value in _npz_member(reference_store, "case_ids.npy")]
    if len(store_ids) != len(set(store_ids)):
        raise ValueError(f"store {store!s} contains duplicate case_ids")
    if len(reference_ids) != len(set(reference_ids)):
        raise ValueError(f"reference store {reference_store!s} contains duplicate case_ids")
    store_readout = _npz_member(store, "concordant.npy")
    reference_readout = _npz_member(reference_store, "concordant.npy")
    if store_readout.ndim != 3 or reference_readout.ndim != 3:
        raise ValueError("concordant readouts must have shape (n_cases, n_layers, n_answers)")
    if store_readout.shape[1:] != reference_readout.shape[1:]:
        raise ValueError(
            "store and reference concordant readouts have incompatible layer/answer shapes: "
            f"{store_readout.shape[1:]} != {reference_readout.shape[1:]}"
        )
    reference_index = {case_id: index for index, case_id in enumerate(reference_ids)}
    common = [case_id for case_id in store_ids if case_id in reference_index]
    if not common:
        raise ValueError("store and reference store have no common case_ids")
    store_index_by_id = {case_id: index for index, case_id in enumerate(store_ids)}
    store_index = np.asarray([store_index_by_id[case_id] for case_id in common], dtype=int)
    reference_order = np.asarray([reference_index[case_id] for case_id in common], dtype=int)
    current = store_readout[store_index]
    reference = reference_readout[reference_order]
    current_labels = np.argmax(current, axis=-1)
    reference_labels = np.argmax(reference, axis=-1)
    final_equal = np.argmax(current[:, -1, :], axis=-1) == np.argmax(reference[:, -1, :], axis=-1)
    all_layer_equal = current_labels == reference_labels
    return {
        "status": "estimated",
        "agreement_definition": "final_layer_argmax",
        "agreement_rate": float(final_equal.mean()),
        "all_layer_argmax_agreement_rate": float(all_layer_equal.mean()),
        "n_compared": int(len(common)),
        "n_store_cases": int(len(store_ids)),
        "n_reference_cases": int(len(reference_ids)),
        "n_final_mismatches": int((~final_equal).sum()),
        "n_all_layer_mismatches": int((~all_layer_equal).sum()),
        "raw_readout_exact": bool(np.array_equal(current, reference)),
        "max_abs_readout_delta": float(np.max(np.abs(current - reference))),
        "reference_store": str(reference_store),
    }


def _depth(row: Mapping) -> float | None:
    """Map a retained row to a depth; a never-diverged sentinel has no depth."""
    if bool(row.get("never_diverged")):
        return None
    n_layers = row.get("n_layers")
    if not isinstance(n_layers, (int, np.integer)) or isinstance(n_layers, bool) or n_layers <= 0:
        raise ValueError(f"invalid n_layers in ProbMed row: {row!r}")
    layer = row.get("commitment_layer")
    if layer is None:
        return float(n_layers)  # still apart at the last layer
    if not isinstance(layer, (int, np.integer)) or isinstance(layer, bool):
        raise ValueError(f"invalid commitment_layer in ProbMed row: {row!r}")
    if layer < 0 or layer > n_layers:
        raise ValueError(f"commitment_layer outside [0, n_layers]: {row!r}")
    return float(layer)


def _describe(values: np.ndarray) -> dict[str, float | int | None]:
    if values.size == 0:
        return {"n": 0, "mean": None, "q25": None, "median": None, "q75": None}
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "q25": float(q25),
        "median": float(median),
        "q75": float(q75),
    }


def _auc_lower(a: np.ndarray, b: np.ndarray) -> float | None:
    """P(a < b) + .5 P(a == b), where smaller depth is the favourable direction."""
    if a.size == 0 or b.size == 0:
        return None
    ordered = np.sort(b)
    left = np.searchsorted(ordered, a, side="left")
    right = np.searchsorted(ordered, a, side="right")
    greater = b.size - right
    ties = right - left
    return float((greater + 0.5 * ties).sum() / (a.size * b.size))


def _percentile_ci(values: list[float]) -> list[float] | None:
    if not values:
        return None
    return [float(x) for x in np.percentile(np.asarray(values), [2.5, 97.5])]


def cluster_bootstrap(
    depths: np.ndarray,
    ignoring: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 3000,
    seed: int = 0,
) -> dict[str, object]:
    """Bootstrap descriptive depth summaries by source image group.

    The output is deliberately descriptive.  It is not substituted for the preregistered
    case-level Mann--Whitney test, and it cannot turn equal medians into an equivalence claim.
    """
    unique_groups = np.array(sorted(set(str(g) for g in groups)), dtype=object)
    by_group: dict[str, np.ndarray] = {
        str(group): np.flatnonzero(groups == group) for group in unique_groups
    }
    rng = np.random.default_rng(seed)
    mean_diffs: list[float] = []
    aucs: list[float] = []
    for _ in range(int(n_boot)):
        selected = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([by_group[str(group)] for group in selected])
        a = depths[indices][ignoring[indices]]
        b = depths[indices][~ignoring[indices]]
        if a.size and b.size:
            mean_diffs.append(float(a.mean() - b.mean()))
            auc = _auc_lower(a, b)
            if auc is not None:
                aucs.append(auc)
    return {
        "unit": "source image group (case_id prefix before ::)",
        "n_groups": int(len(unique_groups)),
        "n_resamples_requested": int(n_boot),
        "n_resamples_valid": len(mean_diffs),
        "seed": int(seed),
        "mean_depth_difference_ignoring_minus_image_sensitive_ci95": _percentile_ci(mean_diffs),
        "auc_ignoring_earlier_ci95": _percentile_ci(aucs),
    }


def analyze_crossimage_rows(
    rows: Sequence[Mapping],
    families: Mapping[str, str] | None = None,
    *,
    n_boot: int = 3000,
    seed: int = 0,
) -> dict[str, object]:
    """Summarise the cross-image commitment rows without calling the result a median null."""
    case_ids = [str(row.get("case_id")) for row in rows]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("ProbMed cross-image per-case rows contain duplicate case_ids")
    if not rows:
        raise ValueError("ProbMed cross-image analysis needs at least one row")
    for row in rows:
        if not isinstance(row.get("image_ignoring"), bool):
            raise ValueError(f"image_ignoring must be boolean: {row!r}")

    depths: list[float] = []
    labels: list[bool] = []
    groups: list[str] = []
    never = 0
    for row in rows:
        depth = _depth(row)
        if depth is None:
            never += 1
            continue
        depths.append(depth)
        labels.append(bool(row["image_ignoring"]))
        groups.append(source_group(str(row["case_id"])))

    depth_array = np.asarray(depths, dtype=float)
    label_array = np.asarray(labels, dtype=bool)
    group_array = np.asarray(groups, dtype=object)
    ignoring = depth_array[label_array]
    image_sensitive = depth_array[~label_array]
    n_layers = [int(row["n_layers"]) for row in rows]
    max_layers = max(n_layers)
    family_counts = {}
    if families is not None:
        extras = set(families) - set(case_ids)
        missing = set(case_ids) - set(families)
        if extras or missing:
            raise ValueError(
                f"family map does not match case rows: extras={extras}, missing={missing}"
            )
        for family in sorted(set(families.values())):
            family_counts[family] = sum(1 for case_id in case_ids if families[case_id] == family)

    groups_after_sentinel = sorted(set(group_array.tolist()))
    both_label_groups = sum(
        bool(np.any(label_array[group_array == group]))
        and bool(np.any(~label_array[group_array == group]))
        for group in groups_after_sentinel
    )
    summary: dict[str, object] = {
        "analysis": "probmed-crossimage-commitment-v1",
        "estimand": {
            "primary": "case-level one-sided Mann-Whitney ordering of commitment depth",
            "smaller_group": "image_ignoring",
            "comparison_group": "image_sensitive (answer changes under decisive image swap)",
            "cluster_unit_for_descriptive_bootstrap": "source image group",
            "interpretation": (
                "A case-level p_less tests stochastic ordering. Equal medians do not establish "
                "a null or equivalence; the terminal-depth mass and lower tail must be reported."
            ),
        },
        "counts": {
            "n_rows": len(rows),
            "n_unique_case_ids": len(case_ids),
            "n_never_diverged": int(never),
            "n_retained_for_depth_analysis": int(depth_array.size),
            "n_source_image_groups": len(set(source_group(case_id) for case_id in case_ids)),
            "n_source_groups_after_sentinel_exclusion": len(groups_after_sentinel),
            "n_source_groups_with_both_labels_after_sentinel_exclusion": int(both_label_groups),
        },
        "families": {
            "counts": family_counts,
            "present": sorted(family_counts),
            "absent_from_this_cell": [
                f for f in KNOWN_CROSSIMAGE_FAMILIES if f not in family_counts
            ],
        },
        "depth_by_group": {
            "image_ignoring": _describe(ignoring),
            "image_sensitive": _describe(image_sensitive),
        },
        "terminal_saturation": {
            "max_n_layers": max_layers,
            "n_depths_at_terminal_layer_image_ignoring": int(np.sum(ignoring >= max_layers)),
            "n_depths_at_terminal_layer_image_sensitive": int(
                np.sum(image_sensitive >= max_layers)
            ),
            "n_depths_before_terminal_layer_image_ignoring": int(np.sum(ignoring < max_layers)),
            "n_depths_before_terminal_layer_image_sensitive": int(
                np.sum(image_sensitive < max_layers)
            ),
            "median_difference_ignoring_minus_image_sensitive": (
                float(np.median(ignoring) - np.median(image_sensitive))
                if ignoring.size and image_sensitive.size else None
            ),
        },
        "descriptive_effects": {
            "mean_difference_ignoring_minus_image_sensitive": (
                float(ignoring.mean() - image_sensitive.mean())
                if ignoring.size and image_sensitive.size else None
            ),
            "auc_ignoring_earlier": _auc_lower(ignoring, image_sensitive),
        },
        "cluster_bootstrap": cluster_bootstrap(
            depth_array, label_array, group_array, n_boot=n_boot, seed=seed
        ) if ignoring.size and image_sensitive.size else None,
        "warnings": [
            "Never-diverged rows are excluded from depth summaries; they are not layer-zero "
            "commitments.",
            "Image-sensitive means the final answer changed under the decisive swap; it does not "
            "certify clinical correctness.",
            "This cell contains only the families listed above; absent families are not "
            "represented by zeroes.",
            "The case-level Mann-Whitney result is retained separately and is not a "
            "median-separation or equivalence test.",
        ],
    }
    return summary

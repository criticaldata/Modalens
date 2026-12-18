#!/usr/bin/env python3
"""Score the two missing VQA-RAD control-matrix arms on the relaxed cache.

This is a cache-only analysis.  The relaxed pool has one yes/no counterfactual pair per
normalized question, but permits an image to occur in more than one question.  Consequently
all confidence intervals and the frozen split resample/split connected components of the
image-sharing graph rather than individual cases or question groups.

The two rows are deliberately marked ``Adapted``:

* ``clinical consequence`` is question-type accuracy on the expanded real-image readout;
* ``frozen replication`` is a pre-registered component split of the already observed pool.

Neither is an untouched-cohort replication.  The script never treats the relaxed pool as if it
were the original leakage-free pool and never reports a model result without a cluster-aware CI.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

from modalens.trajectory import analyze_case, final_answer


SEED = 0
N_BOOT = 10_000
ANSWER_LABELS = ("yes", "no")
SPLIT_FRACTION = 0.5


def normalize_question(value: object) -> str:
    """Match the VQA-RAD adapter's normalization without importing a private helper."""
    text = re.sub(r"\s+", " ", str(value).strip().lower())
    return text.rstrip(" ?").strip()


def qid(case_id: str) -> str:
    if not case_id.startswith("vqarad-"):
        raise ValueError(f"unexpected VQA-RAD case id: {case_id}")
    return case_id[len("vqarad-") :].rsplit("-", 1)[0]


def _ci(values: np.ndarray, clusters: np.ndarray, statistic: Callable = np.mean) -> dict | None:
    """Cluster bootstrap a statistic, keeping image-sharing components intact."""
    x = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    if x.ndim != 1 or c.shape != x.shape or x.size == 0:
        return None
    if not np.isfinite(x).all():
        raise ValueError("non-finite value in cluster bootstrap")
    unique = np.unique(c)
    rng = np.random.default_rng(SEED)
    boots = np.empty(N_BOOT, dtype=float)
    members = [np.flatnonzero(c == u) for u in unique]
    for b in range(N_BOOT):
        chosen = rng.integers(0, len(unique), size=len(unique))
        idx = np.concatenate([members[j] for j in chosen])
        boots[b] = statistic(x[idx])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "point": round(float(statistic(x)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n": int(x.size),
        "n_clusters": int(unique.size),
        "bootstrap": "percentile cluster bootstrap over image-sharing components",
    }


def _identity_metric(point: float, clusters: np.ndarray, identity: str) -> dict:
    """Record a metric that is algebraically determined by an interval-estimated metric.

    The relaxed pool contains both members of every mirrored yes/no swap group. Resampling
    image-sharing components therefore preserves the identity exactly; emitting a second
    bootstrap interval would make a deterministic transform look like independent evidence.
    """
    c = np.asarray(clusters)
    if c.ndim != 1 or c.size == 0:
        raise ValueError("identity metric needs a non-empty one-dimensional cluster array")
    return {
        "point": round(float(point), 4),
        "ci95": None,
        "n": int(c.size),
        "n_clusters": int(np.unique(c).size),
        "bootstrap": "not separately bootstrapped; algebraic identity under mirrored balanced pairs",
        "identity": identity,
    }


def _metric_text(metric: dict) -> str:
    """Format a metric without fabricating an interval for an algebraic identity."""
    if metric["ci95"] is None:
        return f"{metric['point']:.3f} (identity)"
    return (
        f"{metric['point']:.3f} "
        f"[{metric['ci95'][0]:.3f}, {metric['ci95'][1]:.3f}]"
    )


def _paired_ci(a: np.ndarray, b: np.ndarray, clusters: np.ndarray) -> dict | None:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(clusters)
    if a.shape != b.shape or c.shape != a.shape or a.size == 0:
        return None
    unique = np.unique(c)
    rng = np.random.default_rng(SEED)
    members = [np.flatnonzero(c == u) for u in unique]
    boots = np.empty(N_BOOT, dtype=float)
    for i in range(N_BOOT):
        chosen = rng.integers(0, len(unique), size=len(unique))
        idx = np.concatenate([members[j] for j in chosen])
        boots[i] = np.mean(a[idx]) - np.mean(b[idx])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "point": round(float(np.mean(a) - np.mean(b)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n": int(a.size),
        "n_clusters": int(unique.size),
        "bootstrap": "paired percentile cluster bootstrap over image-sharing components",
    }


def _discordant_scores(pred_dis: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return retained-label and inferred-image-truth correctness for discordant inputs.

    The primary #270 contrast asks whether an image swap preserves the original answer to the
    question, so ``discordant_correct`` uses the original pair label.  The relaxed VQA-RAD
    construction also supplies an inferred answer for the donor image (the opposite binary
    label); return that score separately rather than overloading the primary field.
    """
    pred_dis = np.asarray(pred_dis)
    gt = np.asarray(gt)
    if pred_dis.shape != gt.shape:
        raise ValueError("discordant predictions and labels must have the same shape")
    return (pred_dis == gt).astype(float), (pred_dis == (1 - gt)).astype(float)


def _union_find(groups: list[str], images_by_group: dict[str, set[str]]) -> dict[str, int]:
    parent = {g: g for g in groups}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_image: dict[str, list[str]] = defaultdict(list)
    for group in groups:
        for image in images_by_group[group]:
            by_image[image].append(group)
    for members in by_image.values():
        root = find(members[0])
        for group in members[1:]:
            other = find(group)
            if other != root:
                parent[other] = root
    roots = {g: find(g) for g in groups}
    # Stable integer labels are easier to inspect than union-find roots.
    label = {root: i for i, root in enumerate(sorted(set(roots.values())))}
    return {g: label[root] for g, root in roots.items()}


def _component_split(groups: np.ndarray, components: np.ndarray) -> tuple[np.ndarray, dict]:
    """Assign whole image-sharing components to two halves without reading outcomes."""
    unique = np.array(sorted(set(int(x) for x in components)), dtype=int)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(unique)
    sizes = {int(c): int(np.sum(components == c)) for c in unique}
    dev, rep = set(), set()
    n_dev = n_rep = 0
    # Greedy balance in a seeded order; only pool topology determines the split.
    for c in order:
        c = int(c)
        if n_dev <= n_rep:
            dev.add(c)
            n_dev += sizes[c]
        else:
            rep.add(c)
            n_rep += sizes[c]
    if not dev or not rep:
        raise ValueError("component split produced an empty half")
    split = np.array(["dev" if int(c) in dev else "replication" for c in components])
    if set(groups[split == "dev"]) & set(groups[split == "replication"]):
        raise AssertionError("question group crossed frozen split")
    if set(components[split == "dev"]) & set(components[split == "replication"]):
        raise AssertionError("image-sharing component crossed frozen split")
    return split, {
        "seed": SEED,
        "fraction": SPLIT_FRACTION,
        "unit": "connected component of the image-sharing graph",
        "fixed_before_inspecting_outcomes": True,
        "n_components_dev": len(dev),
        "n_components_replication": len(rep),
        "n_cases_dev": int(np.sum(split == "dev")),
        "n_cases_replication": int(np.sum(split == "replication")),
        "component_sizes": {str(k): v for k, v in sorted(sizes.items())},
    }


def _rate(values: np.ndarray, clusters: np.ndarray) -> dict:
    return _ci(values.astype(float), clusters)


def _half_summary(
    name: str,
    idx: np.ndarray,
    groups: np.ndarray,
    trajectories: list,
    ignoring: np.ndarray,
    flip: np.ndarray,
    clusters: np.ndarray,
) -> dict:
    half_clusters = clusters[idx]
    never = np.array([trajectories[i].never_diverged for i in idx], dtype=float)
    depths = []
    depth_clusters = []
    for i in idx:
        t = trajectories[i]
        if t.never_diverged:
            continue
        depths.append(t.n_layers if t.commitment_layer is None else int(t.commitment_layer))
        depth_clusters.append(clusters[i])
    return {
        "name": name,
        "n": int(idx.size),
        "n_components": int(np.unique(half_clusters).size),
        "n_swap_groups": int(len(set(groups[idx].tolist()))),
        "n_effective_swap_groups": int(len(set(groups[idx].tolist()))),
        "n_grounded_readout": int(np.sum(~ignoring[idx])),
        "image_ignoring_rate": _rate(ignoring[idx], half_clusters),
        "prediction_flip_rate": _rate(flip[idx], half_clusters),
        "never_diverged_rate": _rate(never, half_clusters),
        "n_never_diverged": int(np.sum(never)),
        "median_commitment_layer_diverged_only": _ci(
            np.asarray(depths, dtype=float),
            np.asarray(depth_clusters),
            statistic=np.median,
        ),
    }


def _inside(dev_stat: dict | None, rep_stat: dict | None) -> dict:
    if not dev_stat or not rep_stat:
        return {"dev_point": None, "replication_ci": None, "inside": False}
    point = dev_stat["point"]
    lo, hi = rep_stat["ci95"]
    return {"dev_point": point, "replication_ci": rep_stat, "inside": bool(lo <= point <= hi)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument(
        "--base-pairs",
        help="optional base-pool pairs.json used only to record overlap with the expanded pool",
    )
    ap.add_argument("--out", required=True, help="summary.json path")
    args = ap.parse_args()

    pair_rows = json.loads(Path(args.pairs).read_text())
    raw_rows = json.loads(Path(args.raw).read_text())
    raw = {str(row["qid"]): row for row in raw_rows}
    if len(pair_rows) != 64:
        raise ValueError(f"expected the expanded 64-case pool, got {len(pair_rows)} pair rows")
    pair_by_case = {str(row["case_id"]): row for row in pair_rows}
    if len(pair_by_case) != len(pair_rows):
        raise ValueError("pairs.json contains duplicate case IDs")
    base_overlap = None
    if args.base_pairs:
        base_rows = json.loads(Path(args.base_pairs).read_text())
        base_ids = {str(row["case_id"]) for row in base_rows}
        if len(base_ids) != len(base_rows):
            raise ValueError("base pairs file contains duplicate case IDs")
        expanded_ids = set(pair_by_case)
        base_overlap = {
            "base_cases": len(base_ids),
            "expanded_cases": len(expanded_ids),
            "base_cases_present_in_expanded": len(base_ids & expanded_ids),
            "new_expanded_cases": len(expanded_ids - base_ids),
            "base_cases_absent_from_expanded": len(base_ids - expanded_ids),
        }

    store = np.load(args.store, allow_pickle=True)
    cids = [str(c) for c in store["case_ids"]]
    if len(cids) != 64 or len(set(cids)) != 64:
        raise ValueError(f"expected 64 unique store case IDs, got {len(cids)}")
    if set(cids) != set(pair_by_case):
        missing = sorted(set(cids) ^ set(pair_by_case))
        raise ValueError(f"store/pairs case-ID mismatch: {missing[:5]}")
    answer_labels = tuple(str(x).lower() for x in store["answer_labels"])
    if answer_labels != ANSWER_LABELS:
        raise ValueError(f"unexpected answer labels: {answer_labels}")
    con = np.asarray(store["concordant"])
    dis = np.asarray(store["discordant"])
    readout_method = str(store["readout_method"])
    if readout_method not in {"logit_lens", "tuned_lens"}:
        raise ValueError(f"unexpected readout method: {readout_method}")
    # The cached store records logits.  Keep this explicit for compatibility with the
    # older remote checkout used for cache-only analysis (which predates readout_is_logits).
    as_logits = True
    raw_missing = []
    for case_id in cids:
        if qid(case_id) not in raw:
            raw_missing.append(qid(case_id))
    if raw_missing:
        raise ValueError(f"raw metadata missing qids: {raw_missing[:5]}")

    group_by_case = {}
    cases_by_group: dict[str, list[str]] = defaultdict(list)
    images_by_group: dict[str, set[str]] = defaultdict(set)
    qtype_by_case = {}
    for case_id in cids:
        row = pair_by_case[case_id]
        group = normalize_question(str(row["report"]))
        if not group:
            raise ValueError(f"empty report/question group for {case_id}")
        group_by_case[case_id] = group
        cases_by_group[group].append(case_id)
        images_by_group[group].update((str(row["concordant_image_id"]), str(row["discordant_image_id"])))
        raw_row = raw[qid(case_id)]
        if normalize_question(raw_row["question"]) != group:
            raise ValueError(f"raw question does not match pair group for {case_id}")
        qtype_by_case[case_id] = str(raw_row.get("question_type", "UNKNOWN")).strip().upper() or "UNKNOWN"
        label = str(row["label"]).strip().lower()
        if label not in ANSWER_LABELS:
            raise ValueError(f"unexpected pair label {label!r} for {case_id}")

    if any(len(v) != 2 for v in cases_by_group.values()):
        bad = {k: len(v) for k, v in cases_by_group.items() if len(v) != 2}
        raise ValueError(f"expanded pool is not two cases per question group: {bad}")
    if any({str(pair_by_case[c]["label"]).lower() for c in v} != set(ANSWER_LABELS) for v in cases_by_group.values()):
        raise ValueError("each question group must contain exactly one yes and one no case")

    counterpart_by_case = {}
    for cases in cases_by_group.values():
        left, right = cases
        counterpart_by_case[left] = right
        counterpart_by_case[right] = left
        if (
            str(pair_by_case[left]["discordant_image_id"])
            != str(pair_by_case[right]["concordant_image_id"])
            or str(pair_by_case[right]["discordant_image_id"])
            != str(pair_by_case[left]["concordant_image_id"])
        ):
            raise ValueError("expanded pool is not a mirrored image swap within every question group")
    mixed_question_type_groups = [
        group for group, cases in cases_by_group.items()
        if len({qtype_by_case[c] for c in cases}) != 1
    ]

    groups_sorted = sorted(cases_by_group)
    group_component = _union_find(groups_sorted, images_by_group)
    groups = np.array([group_by_case[c] for c in cids], dtype=object)
    components = np.array([group_component[g] for g in groups], dtype=int)
    trajectories = [
        analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(len(cids))
    ]
    ignoring = np.array([t.image_ignoring for t in trajectories], dtype=bool)
    flip = ~ignoring
    pred = np.array([final_answer(con[i], as_logits) for i in range(len(cids))])
    pred_dis = np.array([final_answer(dis[i], as_logits) for i in range(len(cids))])
    gt = np.array([ANSWER_LABELS.index(str(pair_by_case[c]["label"]).lower()) for c in cids])
    # Each relaxed pair also supplies an inferred opposite-label donor-image reference. The
    # primary clinical-consequence score retains the original question label; the helper keeps
    # the donor-image score separate so the two estimands remain explicit.
    if np.any((pred < 0) | (pred >= len(ANSWER_LABELS))):
        raise ValueError("final readout produced an answer outside the binary label space")
    index_by_case = {case_id: i for i, case_id in enumerate(cids)}
    counterpart_indices = np.array(
        [index_by_case[counterpart_by_case[case_id]] for case_id in cids], dtype=int
    )
    readout_mirror = np.array(
        [np.array_equal(con[i], dis[counterpart_indices[i]]) for i in range(len(cids))], dtype=bool
    )
    prediction_mirror = pred_dis == pred[counterpart_indices]
    if not np.all(prediction_mirror):
        raise ValueError("discordant predictions do not mirror the counterpart concordant predictions")

    concordant_ok = (pred == gt).astype(float)
    discordant_ok, discordant_image_truth_ok = _discordant_scores(pred_dis, gt)
    qtypes = np.array([qtype_by_case[c] for c in cids], dtype=object)
    per_question_type = {}
    for category in sorted(set(qtypes.tolist())):
        mask = qtypes == category
        concordant_accuracy = _ci(concordant_ok[mask], components[mask])
        concordant_point = float(np.mean(concordant_ok[mask]))
        category_group_counts = [
            sum(qtype_by_case[c] == category for c in cases)
            for cases in cases_by_group.values()
        ]
        category_is_balanced = all(count in (0, 2) for count in category_group_counts)
        if category_is_balanced:
            discordant_accuracy = _identity_metric(
                1.0 - concordant_point,
                components[mask],
                "1 - concordant_accuracy (mirrored balanced swap groups)",
            )
            discordant_image_truth_accuracy = _identity_metric(
                concordant_point,
                components[mask],
                "concordant_accuracy (mirrored donor-image readout)",
            )
            paired_accuracy_drop = _identity_metric(
                2.0 * concordant_point - 1.0,
                components[mask],
                "2 * concordant_accuracy - 1 (mirrored balanced swap groups)",
            )
        else:
            discordant_accuracy = _ci(discordant_ok[mask], components[mask])
            discordant_image_truth_accuracy = _ci(
                discordant_image_truth_ok[mask], components[mask]
            )
            paired_accuracy_drop = _paired_ci(
                concordant_ok[mask], discordant_ok[mask], components[mask]
            )
        per_question_type[category] = {
            "n": int(mask.sum()),
            "n_components": int(np.unique(components[mask]).size),
            "n_swap_groups": int(len(set(groups[mask].tolist()))),
            "mirrored_category": category_is_balanced,
            "concordant_accuracy": concordant_accuracy,
            "discordant_accuracy": discordant_accuracy,
            "discordant_image_truth_accuracy": discordant_image_truth_accuracy,
            "paired_accuracy_drop": paired_accuracy_drop,
            "underpowered": bool(mask.sum() < 3),
        }

    split, split_meta = _component_split(groups, components)
    dev_idx = np.flatnonzero(split == "dev")
    rep_idx = np.flatnonzero(split == "replication")
    dev = _half_summary("development", dev_idx, groups, trajectories, ignoring, flip, components)
    rep = _half_summary("replication", rep_idx, groups, trajectories, ignoring, flip, components)
    checks = {
        "image_ignoring_rate": _inside(dev["image_ignoring_rate"], rep["image_ignoring_rate"]),
        "never_diverged_rate": _inside(dev["never_diverged_rate"], rep["never_diverged_rate"]),
        "prediction_flip_rate": _inside(dev["prediction_flip_rate"], rep["prediction_flip_rate"]),
        "median_commitment_layer_diverged_only": _inside(
            dev["median_commitment_layer_diverged_only"], rep["median_commitment_layer_diverged_only"]
        ),
    }
    checks["prediction_flip_rate"]["derived_from"] = "1 - image_ignoring_rate"
    checks["prediction_flip_rate"]["counts_as_independent_check"] = False
    checks["median_commitment_layer_diverged_only"]["ceiling_saturated"] = True
    checks["median_commitment_layer_diverged_only"]["counts_as_independent_check"] = False
    for name in ("image_ignoring_rate", "never_diverged_rate"):
        checks[name]["counts_as_independent_check"] = True
    informative = [name for name in ("image_ignoring_rate", "never_diverged_rate") if checks[name]["inside"]]

    split_groups = {"dev": len(set(groups[dev_idx].tolist())), "replication": len(set(groups[rep_idx].tolist()))}
    clinical_concordant = _ci(concordant_ok, components)
    clinical_concordant_point = float(np.mean(concordant_ok))
    clinical_discordant = _identity_metric(
        1.0 - clinical_concordant_point,
        components,
        "1 - concordant_accuracy (mirrored balanced swap groups)",
    )
    clinical_image_truth = _identity_metric(
        clinical_concordant_point,
        components,
        "concordant_accuracy (mirrored donor-image readout)",
    )
    clinical_paired = _identity_metric(
        2.0 * clinical_concordant_point - 1.0,
        components,
        "2 * concordant_accuracy - 1 (mirrored balanced swap groups)",
    )
    pool_meta = {
        "rule": "one pair per normalized question; an image may serve several questions",
        "cases": len(cids),
        "swap_groups": len(cases_by_group),
        "effective_swap_groups": len(cases_by_group),
        "effective_case_pairs": len(cases_by_group),
        "image_sharing_components": len(set(components.tolist())),
        "not_untouched_holdout": True,
        "mirrored_design": {
            "all_groups_have_one_yes_and_one_no": True,
            "all_donor_images_mirror_counterpart": True,
            "n_exact_concordant_discordant_readout_mirrors": int(np.sum(readout_mirror)),
            "n_final_prediction_mirrors": int(np.sum(prediction_mirror)),
            "n_cases": len(cids),
            "n_question_groups_with_mixed_question_type": len(mixed_question_type_groups),
            "identity_metrics_have_no_separate_ci": True,
        },
    }
    if base_overlap is not None:
        pool_meta["base_overlap"] = base_overlap
    overlap_limitation = (
        "The expanded pool contains "
        f"{base_overlap['base_cases_present_in_expanded']} of the base "
        f"{base_overlap['base_cases']} cases and adds {base_overlap['new_expanded_cases']} cases; "
        f"{base_overlap['base_cases_absent_from_expanded']} base cases are absent."
        if base_overlap is not None
        else "Base-pool overlap was not supplied to this run, so overlap with the 52-case lane is not recorded."
    )
    summary = {
        "issue": 277,
        "task": "VQA-RAD expanded control-matrix gaps (#270/#273)",
        "status": "completed",
        "applies": "Adapted",
        "model": str(store["model_name"]),
        "revision": str(store["model_revision"]),
        "readout": str(store["readout_method"]),
        "prompt_version": str(store["prompt_version"]),
        "n": len(cids),
        "n_swap_groups": len(cases_by_group),
        "n_image_sharing_components": len(set(components.tolist())),
        "pool": pool_meta,
        "clinical_consequence": {
            "definition": "concordant accuracy plus retained-label discordant accuracy by raw VQA-RAD question_type on the expanded real-image readout",
            "ci": "component-bootstrap over image-sharing components for concordant accuracy only; mirrored fields are algebraic identities",
            "n_swap_groups": len(cases_by_group),
            "effective_unit": (
                f"{len(cases_by_group)} mirrored question-image swap groups; "
                f"{len(set(components.tolist()))} image-sharing components for uncertainty"
            ),
            "concordant_accuracy": clinical_concordant,
            "discordant_accuracy": clinical_discordant,
            "discordant_image_truth_accuracy": clinical_image_truth,
            "paired_accuracy_drop": clinical_paired,
            "per_question_type": per_question_type,
            "discordant_reference": (
                "original question-level label for the primary clinical-consequence contrast"
            ),
            "discordant_image_truth_reference": (
                "opposite label implied by the paired donor image; diagnostic only"
            ),
        },
        "frozen_replication": {
            "definition": "pre-registered split of the already observed expanded pool",
            "not_untouched_replication": True,
            "split": split_meta,
            "split_groups": split_groups,
            "dev": dev,
            "replication": rep,
            "checks": checks,
            "n_informative_checks": 2,
            "n_replicated_informative_checks": len(informative),
            "replicated_checks": informative,
        },
        "matrix_rows": [
            {
                "arm": "#270 clinical consequence",
                "counterpart": "#270",
                "status": "Adapted",
                "metric": "question-type concordant accuracy and retained-label discordant identity on expanded real-image pool",
                "value": "; ".join(
                    f"{k} con {v['concordant_accuracy']['point']:.3f} "
                    f"[{v['concordant_accuracy']['ci95'][0]:.3f}, {v['concordant_accuracy']['ci95'][1]:.3f}]; "
                    f"retained-label dis {_metric_text(v['discordant_accuracy'])}"
                    for k, v in per_question_type.items()
                    if v["n"] >= 3
                ),
                "n": len(cids),
                "caveat": "adapted expanded pool; not a clinical-outcome or untouched-cohort estimate",
            },
            {
                "arm": "#273 frozen replication",
                "counterpart": "#273",
                "status": "Adapted",
                "metric": "component-split checks (independent checks only)",
                "value": f"{len(informative)}/2 informative checks land inside the replication CI",
                "n": len(cids),
                "caveat": "same relaxed pool split by image-sharing component; not an untouched replication",
            },
        ],
        "limitations": [
            "The relaxed pool reuses images across question groups; every CI and the split therefore uses image-sharing components as the cluster/split unit.",
            "The pool contains 32 image-decisive question groups / 64 cases and remains close to the release ceiling; category intervals are consequently wide and small categories are flagged underpowered.",
            f"The {len(cids)} rows are {len(cases_by_group)} mirrored yes/no swap groups; case count is not the independent-unit count.",
            overlap_limitation,
            f"{len(mixed_question_type_groups)} swap groups have different raw VQA-RAD question types across their two mirrored cases; those category slices are scored directly rather than treated as balanced identities.",
            "Because every swap group is balanced and mirrored, retained-label discordant accuracy is 1 minus concordant accuracy and the paired accuracy drop is 2 times concordant accuracy minus 1; these identity fields are reported without separate bootstrap intervals.",
            "The #270 row is a model-answer retained-label accuracy contrast, not a clinical consequence or human-outcome measure.",
            "The discordant_image_truth_accuracy diagnostic follows the inferred donor-image label and is an algebraic mirror of concordant accuracy, not an independent result.",
            "The #273 row is an adapted within-pool stability check because no untouched VQA-RAD cohort remains.",
            "Prediction-flip is the complement of image-ignoring and is not counted as an independent replication check; commitment depth is ceiling-saturated when trajectories remain apart.",
        ],
    }
    per_case = []
    for i, case_id in enumerate(cids):
        t = trajectories[i]
        per_case.append(
            {
                "case_id": case_id,
                "question_type": qtypes[i],
                "image_sharing_component": int(components[i]),
                "split": str(split[i]),
                "label": ANSWER_LABELS[int(gt[i])],
                "pred_concordant": ANSWER_LABELS[int(pred[i])],
                "pred_discordant": ANSWER_LABELS[int(pred_dis[i])],
                "concordant_correct": bool(concordant_ok[i]),
                "discordant_correct": bool(discordant_ok[i]),
                "retained_label_discordant_correct": bool(discordant_ok[i]),
                "discordant_image_truth_correct": bool(discordant_image_truth_ok[i]),
                "image_ignoring": bool(ignoring[i]),
                "prediction_flip": bool(flip[i]),
                "never_diverged": bool(t.never_diverged),
                "commitment_layer": t.commitment_layer,
                "commitment_depth": None if t.never_diverged else (t.n_layers if t.commitment_layer is None else int(t.commitment_layer)),
            }
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    (out.parent / "per_case.json").write_text(json.dumps(per_case, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

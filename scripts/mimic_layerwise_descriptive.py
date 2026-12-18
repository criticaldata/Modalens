#!/usr/bin/env python3
"""Is the MIMIC-CXR layerwise projection informative about the model's own output?

The layerwise curve the paper shows is descriptive: the share of trials whose lens-projected
yes/no answer differs between the two images, plotted against decoder depth. Nobody has ever
checked whether the projection at a given depth says anything about the answer the model
actually produces, so nothing licenses reading a depth off that curve. This driver runs the
missing check and two companions, all on cached readouts. CPU only, no forward passes.

Three things, on the same cases:

A. CALIBRATION. At every layer, how often the projected answer equals the model's ACTUAL
   final answer on the same trial, plain and balanced over the two output classes, against
   the best trivial constant predictor of that output. The deliverable is the shallowest
   depth from which the projection beats the trivial baseline and keeps beating it, with a
   patient-clustered interval. Above that depth the curve is a picture, not a measurement.

B. SETTLING DEPTH. Per trial, the first layer from which the projected answer no longer
   changes, under the report-present and the report-absent prompt, paired on the same case.
   Reported as a distribution and as a paired difference with an interval, against two nulls:
   a patient-clustered sign-flip permutation, and a shuffled pairing that shows what the
   paired interval looks like when the pairing carries no information.

C. THE DISAGREEMENT CURVE, BOTH CONDITIONS. The per-layer image-swap disagreement rate under
   both prompts on the same cases, with patient-clustered bands, so a reader can see whether
   removing the report changes the shape of the curve or only its endpoint.

READOUT DEFINITION, and the one fact the whole analysis turns on. A store row has 62 entries.
``modalens.render._logit_lens_rows`` projects decoder blocks 1 to 61 through the final norm
and the unembedding (the logit lens) and then appends the model's OWN final logits at the
answer position as the 62nd entry. So layers 1 to 61 are projections and layer 62 is the
model's actual forced-choice output, not a projection of it. That makes the calibration in A
a real comparison for layers 1 to 61 and true by construction at layer 62, and it is why
layer 62 is reported as the reference rather than as a data point.

COHORTS. The primary unit is the one-question cohort: each of the 3,199 test pairs asked its
own finding question, 293 patients. The report-present readouts are the per-finding headline
stores and the report-absent readouts are the all-14 no-report stores, selected per case at
the asked finding; the selection is verified against the two direct one-question stores and
against the two flip rates already in committed records. The all-14 unit (44,786 trials, the
unit the published curve is drawn on) is carried alongside as the secondary unit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
_SUBJECT_RE = re.compile(r"/(p\d{7,})/")

FINDINGS = (
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "no_finding", "pleural_effusion", "pleural_other", "pneumonia",
    "pneumothorax", "support_devices",
)

# The one-question cohort asks one of these fourteen questions per case. The mapping is the
# question text, not the CheXpert label field: the label field is the case's full multi-label
# set and several cases carry more than one finding, so keying on it would mis-assign them.
QUESTION_TO_FINDING = {
    "Does this chest X-ray show atelectasis?": "atelectasis",
    "Does this chest X-ray show cardiomegaly?": "cardiomegaly",
    "Does this chest X-ray show consolidation?": "consolidation",
    "Does this chest X-ray show edema?": "edema",
    "Does this chest X-ray show enlarged cardiomediastinum?": "enlarged_cardiomediastinum",
    "Does this chest X-ray show fracture?": "fracture",
    "Does this chest X-ray show lung lesion?": "lung_lesion",
    "Does this chest X-ray show lung opacity?": "lung_opacity",
    "Does this chest X-ray show any acute cardiopulmonary finding?": "no_finding",
    "Does this chest X-ray show pleural effusion?": "pleural_effusion",
    "Does this chest X-ray show pleural other?": "pleural_other",
    "Does this chest X-ray show pneumonia?": "pneumonia",
    "Does this chest X-ray show pneumothorax?": "pneumothorax",
    "Does this chest X-ray show support devices?": "support_devices",
}

# Flip rates already published on this cohort, used as an assembly check rather than as
# results. If the assembled arrays do not reproduce them the selection is wrong and the run
# stops, because every number below would then be measured on the wrong prompt.
EXPECTED_ENDPOINTS = {
    ("onequestion", "present"): (
        0.013754298218193186,
        "mimic_logitcmp_test.npz, the direct one-question report-present store",
    ),
    ("onequestion", "absent"): (
        0.10284463894967177,
        "results/mimic-cxr/20260905T221856Z-mimic-cxr-historical-report-0fa6612-seed0 "
        "metric historical_report_removed_reference_flip_rate (cell D)",
    ),
    ("all14", "present"): (
        0.0470012950475595,
        "results/mimic-cxr/20260905T154303Z-mimic-cxr-all14-no-report-af1cff7a-seed0 "
        "metric report_present/flip/rate, the endpoint of the published curve",
    ),
    ("all14", "absent"): (
        0.17067833698030635,
        "results/mimic-cxr/20260905T154303Z-mimic-cxr-all14-no-report-af1cff7a-seed0 "
        "metric report_absent/flip/rate",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def patient_of(image_path: str, fallback: str) -> str:
    """MIMIC subject id from the image path (``.../p10/p_000005/s5033.../<dicom>.jpg``).

    Case ids are dicom ids, one per case, so grouping on them would give a case-level
    bootstrap with 3,199 groups instead of the 293 patients the interval must cluster on.
    """
    match = _SUBJECT_RE.search(image_path or "")
    return match.group(1) if match else fallback


# --------------------------------------------------------------------------- assembly


def load_conditions(pairs_path: Path) -> dict:
    """Per-layer argmax answers for both prompts, both images, both cohort units.

    Returns int8 arrays of shape ``(n_findings, n_cases, n_layers)`` holding the argmax over
    the two answer tokens (0 = yes, 1 = no) for the all-14 unit, and the per-case selection at
    the asked finding for the one-question unit. Only the argmax is kept: every statistic here
    is defined on the projected ANSWER, so carrying the logits would cost memory and buy
    nothing.
    """
    pairs = json.loads(pairs_path.read_text())
    case_ids = [str(p["case_id"]) for p in pairs]
    patients = np.array([patient_of(p["concordant_image_id"], p["case_id"]) for p in pairs])
    asked = np.array([QUESTION_TO_FINDING[p["question"]] for p in pairs])

    present_paths = {f: WORK / "stores" / f"perfinding_{f}_test_n3199_27b.npz" for f in FINDINGS}
    absent_paths = {f: WORK / "all14-no-report" / f"{f}.npz" for f in FINDINGS}
    missing = [str(p) for p in list(present_paths.values()) + list(absent_paths.values())
               if not p.is_file()]
    if missing:
        raise SystemExit("missing store(s), the analysis cannot be run without them:\n  "
                         + "\n  ".join(missing))

    n_cases = len(case_ids)
    layers = None
    out = {}
    meta = {}
    commitment = {}
    for condition, paths in (("present", present_paths), ("absent", absent_paths)):
        con_stack, dis_stack, commit_stack = [], [], []
        for finding in FINDINGS:
            store = np.load(paths[finding], allow_pickle=True)
            if [str(c) for c in store["case_ids"]] != case_ids:
                raise SystemExit(f"{paths[finding]} does not carry the cohort's case order")
            labels = [str(x) for x in store["answer_labels"]]
            if labels != ["yes", "no"]:
                raise SystemExit(f"{paths[finding]} answer_labels are {labels}, expected yes/no")
            con = np.asarray(store["concordant"])
            dis = np.asarray(store["discordant"])
            if layers is None:
                layers = int(con.shape[1])
            if con.shape != (n_cases, layers, 2) or dis.shape != con.shape:
                raise SystemExit(f"{paths[finding]} has shape {con.shape}, expected "
                                 f"{(n_cases, layers, 2)}")
            con_stack.append(con.argmax(-1).astype(np.int8))
            dis_stack.append(dis.argmax(-1).astype(np.int8))
            commit_stack.append(commitment_depths(con, dis))
            meta.setdefault(condition, {
                "model_name": str(store["model_name"]),
                "model_revision": str(store["model_revision"]),
                "readout_method": str(store["readout_method"]),
                "prompt_version": str(store["prompt_version"]),
                "render_config": (str(store["render_config"])
                                  if "render_config" in store.files else None),
            })
        out[(condition, "concordant")] = np.stack(con_stack)
        out[(condition, "discordant")] = np.stack(dis_stack)
        commitment[condition] = np.stack(commit_stack)

    finding_index = {f: i for i, f in enumerate(FINDINGS)}
    asked_index = np.array([finding_index[f] for f in asked])
    rows = np.arange(n_cases)
    units = {}
    for unit in ("onequestion", "all14"):
        block = {}
        for key, array in out.items():
            if unit == "onequestion":
                block[key] = array[asked_index, rows, :]                    # (n_cases, layers)
            else:
                block[key] = array.reshape(-1, layers)                      # (14*n_cases, layers)
        for condition, array in commitment.items():
            block[("commitment", condition)] = (
                array[asked_index, rows] if unit == "onequestion" else array.reshape(-1))
        if unit == "onequestion":
            block["patients"] = patients
            block["finding"] = asked
        else:
            block["patients"] = np.tile(patients, len(FINDINGS))
            block["finding"] = np.repeat(np.array(FINDINGS), n_cases)
        units[unit] = block
    return {
        "units": units, "meta": meta, "n_layers": int(layers), "n_cases": n_cases,
        "case_ids": case_ids, "patients": patients,
        "store_paths": {"present": {f: str(p) for f, p in present_paths.items()},
                        "absent": {f: str(p) for f, p in absent_paths.items()}},
    }


# --------------------------------------------------------------------------- bootstrap


def patient_weights(patients: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw counts of each patient for ``n_boot`` clustered resamples.

    Returns ``(inverse, weights)``: the patient index of every trial, and a
    ``(n_boot, n_patients)`` matrix of how many times each patient was drawn. Every statistic
    below is a ratio of per-patient sums, so one weight matrix serves all 62 layers and all
    statistics at once, and the same draws are shared across conditions, which keeps every
    paired comparison paired.
    """
    uniq, inverse = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    weights = np.empty((n_boot, len(uniq)), dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        weights[b] = np.bincount(pick, minlength=len(uniq))
    return inverse, weights


def _by_patient(values: np.ndarray, inverse: np.ndarray, n_patients: int) -> np.ndarray:
    """Sum ``values`` (n_trials,) or (n_trials, k) within each patient."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        return np.bincount(inverse, weights=values, minlength=n_patients)[:, None]
    return np.stack([np.bincount(inverse, weights=values[:, j], minlength=n_patients)
                     for j in range(values.shape[1])], axis=1)


def boot_ratio(num: np.ndarray, den: np.ndarray, inverse: np.ndarray,
               weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point estimate and percentile interval of ``sum(num)/sum(den)`` per column.

    ``num``/``den`` are per-trial and may be 1-D (one statistic) or 2-D (one column per
    layer). Both are aggregated to patients first, so resampling patients resamples whole
    subjects rather than trials.
    """
    n_patients = weights.shape[1]
    num_p = _by_patient(num, inverse, n_patients)
    den_p = _by_patient(den, inverse, n_patients)
    point = num_p.sum(0) / den_p.sum(0)
    draws = (weights @ num_p) / (weights @ den_p)
    return point, np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)


def boot_expression(columns: dict, expression, inverse: np.ndarray,
                    weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interval of an arbitrary function of several per-patient ratios.

    ``columns`` maps a name to a ``(num, den)`` pair of per-trial arrays; ``expression`` takes
    a dict of ratios and returns the statistic. Used for balanced agreement (a mean of two
    class recalls) and for the majority-baseline margin, where the baseline itself has to be
    recomputed inside every draw rather than frozen at its full-sample value.
    """
    n_patients = weights.shape[1]
    parts_point, parts_draw = {}, {}
    for name, (num, den) in columns.items():
        num_p = _by_patient(num, inverse, n_patients)
        den_p = _by_patient(den, inverse, n_patients)
        parts_point[name] = num_p.sum(0) / np.maximum(den_p.sum(0), 1e-12)
        parts_draw[name] = (weights @ num_p) / np.maximum(weights @ den_p, 1e-12)
    point = expression(parts_point)
    draws = expression(parts_draw)
    return point, np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0), draws


# --------------------------------------------------------------------------- statistics


def commitment_depths(concordant: np.ndarray, discordant: np.ndarray,
                      threshold: float = 0.05) -> np.ndarray:
    """The corpus's OTHER depth statistic, so the recorded 61-ish medians can be compared.

    ``modalens.trajectory.commitment_layer`` at the project's default 0.05 total-variation
    threshold: the earliest layer after which the two images' projected answer distributions
    stay within the threshold. Returns one value per trial, ``nan`` for a trial whose
    trajectories never separate anywhere, because that 0 is the never-diverged sentinel and
    not a depth (the trap ``modalens.trajectory`` documents at length), and ``n_layers`` for a
    trial that is still apart at the output, which is the convention every committed median
    uses. Kept separate from :func:`settling_layer`, which is a one-image statistic about the
    projected ANSWER and is what this run's Experiment B is about.
    """
    from modalens.trajectory import commitment_layer, trajectory_divergence

    out = np.empty(concordant.shape[0], dtype=np.float64)
    n_layers = concordant.shape[1]
    for i in range(concordant.shape[0]):
        div = trajectory_divergence(concordant[i], discordant[i], as_logits=True)
        if div.max() <= threshold:
            out[i] = np.nan
            continue
        layer = commitment_layer(div, threshold)
        out[i] = float(n_layers) if layer is None else float(layer)
    return out


def settling_layer(answers: np.ndarray) -> np.ndarray:
    """First layer (1-based) from which the projected answer no longer changes.

    ``answers`` is ``(n_trials, n_layers)``. The value is ``1 + `` the deepest layer index at
    which the answer differs from the layer before it, so a trial whose answer never changes
    anywhere returns 1 and a trial whose answer changes at the output itself returns
    ``n_layers``. This is the repo's stated definition (the supplement's settling layer), not
    the commitment layer of ``modalens.trajectory``, which is a two-image divergence statistic
    with a threshold and a layer-0 sentinel and is not what is measured here.
    """
    changed = answers[:, 1:] != answers[:, :-1]              # (n_trials, n_layers-1)
    n_layers = answers.shape[1]
    idx = np.arange(2, n_layers + 1)[None, :]
    last_change = np.where(changed.any(axis=1), (changed * idx).max(axis=1), 1)
    return last_change.astype(np.int64)


def calibration(answers: np.ndarray, inverse: np.ndarray, weights: np.ndarray) -> dict:
    """Per-layer agreement of the projection with the model's own output on the same trial.

    The reference is the last column, which is the model's actual forced-choice output rather
    than a projection of it (see the module docstring). Layers 1..n-1 are the real test;
    layer n agrees with itself by construction and is reported so the curve has its endpoint.
    """
    n_layers = answers.shape[1]
    reference = answers[:, -1]
    ref_yes = (reference == 0).astype(np.float64)
    ref_no = (reference == 1).astype(np.float64)
    match = (answers == reference[:, None]).astype(np.float64)          # (n_trials, n_layers)
    ones = np.ones((answers.shape[0], n_layers))

    agree_pt, agree_lo, agree_hi = boot_ratio(match, ones, inverse, weights)

    # Balanced agreement: mean of the two per-class recalls, so a projection that is stuck on
    # the majority answer scores 0.5 however lopsided the output distribution is.
    cols = {
        "recall_yes": (match * ref_yes[:, None], np.tile(ref_yes[:, None], n_layers)),
        "recall_no": (match * ref_no[:, None], np.tile(ref_no[:, None], n_layers)),
    }
    bal_pt, bal_lo, bal_hi, _ = boot_expression(
        cols, lambda p: 0.5 * (p["recall_yes"] + p["recall_no"]), inverse, weights)

    # Margin over the best constant predictor of the output. The baseline is recomputed inside
    # every bootstrap draw, so its own sampling error is carried rather than frozen.
    margin_cols = dict(cols)
    margin_cols["agree"] = (match, ones)
    margin_cols["p_yes"] = (np.tile(ref_yes[:, None], n_layers), ones)
    margin_pt, margin_lo, margin_hi, margin_draws = boot_expression(
        margin_cols,
        lambda p: p["agree"] - np.maximum(p["p_yes"], 1.0 - p["p_yes"]),
        inverse, weights)
    balmargin_pt, balmargin_lo, balmargin_hi, balmargin_draws = boot_expression(
        cols, lambda p: 0.5 * (p["recall_yes"] + p["recall_no"]) - 0.5, inverse, weights)

    # An interval on the DEPTH itself, not only on the curve at each depth: recompute the
    # sustained depth inside every resample and take its percentiles, so the answer to "from
    # which layer is the projection informative" carries its own patient-clustered uncertainty.
    depth_draws = np.empty(balmargin_draws.shape[0], dtype=float)
    for b in range(balmargin_draws.shape[0]):
        a = first_sustained(balmargin_draws[b])
        c = first_sustained(margin_draws[b])
        depth_draws[b] = np.nan if a is None or c is None else float(max(a, c))

    return {
        "depth_draws": depth_draws,
        "agreement": (agree_pt, agree_lo, agree_hi),
        "balanced": (bal_pt, bal_lo, bal_hi),
        "margin_over_majority": (margin_pt, margin_lo, margin_hi),
        "balanced_margin": (balmargin_pt, balmargin_lo, balmargin_hi),
        "majority_baseline": float(max(ref_yes.mean(), ref_no.mean())),
        "majority_class": "yes" if ref_yes.mean() >= ref_no.mean() else "no",
        "n_trials": int(answers.shape[0]),
    }


def first_sustained(lower: np.ndarray, floor: float = 0.0) -> int | None:
    """Shallowest layer (1-based) from which ``lower`` stays above ``floor`` to the end.

    A single early layer above the line is not evidence that the projection has become
    informative, only that one depth out of sixty-two crossed it; the depth that means
    anything is the one after which it never falls back.
    """
    above = np.asarray(lower) > floor
    if not above.any():
        return None
    n = len(above)
    depth = n
    for k in range(n - 1, -1, -1):
        if above[k]:
            depth = k + 1
        else:
            break
    return depth


def disagreement_curve(con: np.ndarray, dis: np.ndarray, inverse: np.ndarray,
                       weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-layer share of trials whose projected answer differs between the two images."""
    differs = (con != dis).astype(np.float64)
    return boot_ratio(differs, np.ones_like(differs), inverse, weights)


# --------------------------------------------------------------------------- driver


def analyse_unit(name: str, block: dict, n_boot: int, seed: int) -> tuple[dict, list[dict]]:
    """Experiments A, B and C on one cohort unit. Returns (scalars, per-layer rows)."""
    inverse, weights = patient_weights(block["patients"], n_boot, seed)
    n_patients = weights.shape[1]
    n_layers = block[("present", "concordant")].shape[1]
    scalars = {f"{name}_n_trials": int(block[("present", "concordant")].shape[0]),
               f"{name}_n_patients": int(n_patients)}
    rows: list[dict] = []

    # ---- assembly check: the endpoint of each condition's swap curve is a published number
    for condition in ("present", "absent"):
        con = block[(condition, "concordant")]
        dis = block[(condition, "discordant")]
        endpoint = float((con[:, -1] != dis[:, -1]).mean())
        expected, source = EXPECTED_ENDPOINTS[(name, condition)]
        if abs(endpoint - expected) > 1e-9:
            raise SystemExit(
                f"{name}/{condition}: assembled endpoint {endpoint!r} does not reproduce the "
                f"published {expected!r} from {source}; the store selection is wrong")
        scalars[f"{name}_{condition}_endpoint_flip_rate"] = endpoint

    # ---- A, calibration against the model's own output
    for condition in ("present", "absent"):
        for side in ("concordant", "discordant"):
            cal = calibration(block[(condition, side)], inverse, weights)
            tag = f"{name}_{condition}_{side}"
            scalars[f"{tag}_majority_baseline"] = cal["majority_baseline"]
            scalars[f"{tag}_majority_class"] = cal["majority_class"]
            depth_bal = first_sustained(cal["balanced_margin"][1])
            depth_maj = first_sustained(cal["margin_over_majority"][1])
            depth = None if depth_bal is None or depth_maj is None else max(depth_bal, depth_maj)
            # A layer can clear the baseline once and fall back; those are reported apart from
            # the sustained depth so a transient is never mistaken for the onset of signal.
            ever = np.flatnonzero(cal["balanced_margin"][1] > 0) + 1
            scalars[f"{tag}_first_layer_ever_above_chance"] = (
                int(ever[0]) if ever.size else None)
            scalars[f"{tag}_n_layers_above_chance"] = int(ever.size)
            scalars[f"{tag}_n_transient_layers_above_chance"] = int(
                0 if depth_bal is None else (ever < depth_bal).sum())
            answers = block[(condition, side)]
            modal_share = np.maximum((answers == 0).mean(0), (answers == 1).mean(0))
            scalars[f"{tag}_n_layers_projection_constant"] = int(
                (modal_share[: n_layers - 1] == 1.0).sum())
            scalars[f"{tag}_informative_depth_balanced"] = depth_bal
            scalars[f"{tag}_informative_depth_vs_majority"] = depth_maj
            scalars[f"{tag}_informative_depth"] = depth
            scalars[f"{tag}_informative_depth_fraction"] = (
                None if depth is None else round(depth / n_layers, 4))
            draws = cal["depth_draws"]
            resolved = draws[~np.isnan(draws)]
            scalars[f"{tag}_informative_depth_ci95_low"] = (
                float(np.percentile(resolved, 2.5)) if resolved.size else None)
            scalars[f"{tag}_informative_depth_ci95_high"] = (
                float(np.percentile(resolved, 97.5)) if resolved.size else None)
            scalars[f"{tag}_informative_depth_unresolved_draws"] = int(np.isnan(draws).sum())
            for key in ("agreement", "balanced"):
                pt, lo, hi = cal[key]
                for layer in (25, n_layers - 1, n_layers):
                    scalars[f"{tag}_{key}_at_L{layer}"] = float(pt[layer - 1])
                    scalars[f"{tag}_{key}_at_L{layer}_ci95_low"] = float(lo[layer - 1])
                    scalars[f"{tag}_{key}_at_L{layer}_ci95_high"] = float(hi[layer - 1])
            if depth is not None:
                scalars[f"{tag}_balanced_at_informative_depth"] = float(cal["balanced"][0][depth - 1])
                scalars[f"{tag}_balanced_at_informative_depth_ci95_low"] = float(
                    cal["balanced"][1][depth - 1])
                scalars[f"{tag}_balanced_at_informative_depth_ci95_high"] = float(
                    cal["balanced"][2][depth - 1])
            for layer in range(1, n_layers + 1):
                rows.append({
                    "unit": name, "experiment": "A_calibration", "condition": condition,
                    "image": side, "layer": layer,
                    "is_projection": int(layer < n_layers),
                    "agreement": float(cal["agreement"][0][layer - 1]),
                    "agreement_ci95_low": float(cal["agreement"][1][layer - 1]),
                    "agreement_ci95_high": float(cal["agreement"][2][layer - 1]),
                    "balanced_agreement": float(cal["balanced"][0][layer - 1]),
                    "balanced_agreement_ci95_low": float(cal["balanced"][1][layer - 1]),
                    "balanced_agreement_ci95_high": float(cal["balanced"][2][layer - 1]),
                    "margin_over_majority": float(cal["margin_over_majority"][0][layer - 1]),
                    "margin_over_majority_ci95_low": float(cal["margin_over_majority"][1][layer - 1]),
                    "margin_over_majority_ci95_high": float(cal["margin_over_majority"][2][layer - 1]),
                    "balanced_margin_ci95_low": float(cal["balanced_margin"][1][layer - 1]),
                    "majority_baseline": cal["majority_baseline"],
                    "projection_modal_share": float(modal_share[layer - 1]),
                })

    # ---- B, settling depth, paired on the case, concordant image
    settle = {c: settling_layer(block[(c, "concordant")]) for c in ("present", "absent")}
    for condition, values in settle.items():
        tag = f"{name}_{condition}_settling"
        scalars[f"{tag}_median"] = float(np.median(values))
        scalars[f"{tag}_mean"] = float(values.mean())
        scalars[f"{tag}_p05"] = float(np.percentile(values, 5))
        scalars[f"{tag}_p25"] = float(np.percentile(values, 25))
        scalars[f"{tag}_p75"] = float(np.percentile(values, 75))
        scalars[f"{tag}_p95"] = float(np.percentile(values, 95))
        scalars[f"{tag}_share_at_last_layer"] = float((values == n_layers).mean())
        scalars[f"{tag}_share_at_or_above_L{n_layers - 1}"] = float((values >= n_layers - 1).mean())
        scalars[f"{tag}_share_never_changes"] = float((values == 1).mean())
        counts = np.bincount(values, minlength=n_layers + 1)
        for layer in range(1, n_layers + 1):
            rows.append({"unit": name, "experiment": "B_settling", "condition": condition,
                         "image": "concordant", "layer": layer,
                         "settling_count": int(counts[layer]),
                         "settling_share": float(counts[layer] / len(values))})

    diff = (settle["present"] - settle["absent"]).astype(np.float64)
    ones = np.ones_like(diff)
    pt, lo, hi = (float(np.ravel(x)[0]) for x in boot_ratio(diff, ones, inverse, weights))
    scalars[f"{name}_settling_paired_mean_difference"] = pt
    scalars[f"{name}_settling_paired_mean_difference_ci95_low"] = lo
    scalars[f"{name}_settling_paired_mean_difference_ci95_high"] = hi
    scalars[f"{name}_settling_paired_median_difference"] = float(np.median(diff))
    scalars[f"{name}_settling_paired_identical_share"] = float((diff == 0).mean())
    scalars[f"{name}_settling_paired_significant"] = bool(lo > 0 or hi < 0)

    # Null 1: sign-flip permutation clustered on patients. Under the null that the prompt does
    # nothing, which condition a case's larger depth belongs to is a coin flip, so flipping the
    # sign of whole patients' differences gives the sampling distribution of the mean at zero.
    rng = np.random.default_rng(seed)
    uniq_inverse = inverse
    null_means = np.empty(n_boot)
    per_patient_diff = _by_patient(diff, uniq_inverse, n_patients)[:, 0]
    per_patient_n = _by_patient(ones, uniq_inverse, n_patients)[:, 0]
    for b in range(n_boot):
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_patients)
        null_means[b] = (signs * per_patient_diff).sum() / per_patient_n.sum()
    observed = pt
    p_perm = float((np.abs(null_means) >= abs(observed) - 1e-12).mean())
    scalars[f"{name}_settling_signflip_null_p"] = p_perm
    scalars[f"{name}_settling_signflip_null_ci95_low"] = float(np.percentile(null_means, 2.5))
    scalars[f"{name}_settling_signflip_null_ci95_high"] = float(np.percentile(null_means, 97.5))

    # Null 2: shuffled pairing. The MEAN paired difference is arithmetically unchanged by any
    # shuffle (it is the difference of the two marginal means), so this null is reported for
    # what it does move: the width of the paired interval, the median of the per-case
    # difference and the share of exactly equal depths. If the shuffled and the real numbers
    # coincide, the pairing carries no information and the two conditions differ only in their
    # marginal distributions.
    shuffled_median = np.empty(n_boot)
    shuffled_identical = np.empty(n_boot)
    absent_values = settle["absent"]
    for b in range(n_boot):
        permuted = rng.permutation(absent_values)
        d = settle["present"] - permuted
        shuffled_median[b] = np.median(d)
        shuffled_identical[b] = float((d == 0).mean())
    scalars[f"{name}_settling_shuffled_median_difference_mean"] = float(shuffled_median.mean())
    scalars[f"{name}_settling_shuffled_median_difference_ci95_low"] = float(
        np.percentile(shuffled_median, 2.5))
    scalars[f"{name}_settling_shuffled_median_difference_ci95_high"] = float(
        np.percentile(shuffled_median, 97.5))
    scalars[f"{name}_settling_shuffled_identical_share_mean"] = float(shuffled_identical.mean())
    perm_once = rng.permutation(absent_values)
    d_once = (settle["present"] - perm_once).astype(np.float64)
    _, lo_s, hi_s = (float(np.ravel(x)[0])
                     for x in boot_ratio(d_once, np.ones_like(d_once), inverse, weights))
    scalars[f"{name}_settling_shuffled_paired_ci95_low"] = lo_s
    scalars[f"{name}_settling_shuffled_paired_ci95_high"] = hi_s
    scalars[f"{name}_settling_paired_ci_width"] = hi - lo
    scalars[f"{name}_settling_shuffled_paired_ci_width"] = hi_s - lo_s

    # ---- B, second arm: the divergence-based commitment depth, the definition behind the
    # 61-of-62 medians already in the corpus, so that comparison also gets an interval.
    commit = {c: block[("commitment", c)] for c in ("present", "absent")}
    for condition, values in commit.items():
        real = values[~np.isnan(values)]
        tag = f"{name}_{condition}_commitment"
        scalars[f"{tag}_median"] = float(np.median(real)) if real.size else None
        scalars[f"{tag}_n_with_depth"] = int(real.size)
        scalars[f"{tag}_never_diverged_rate"] = float(np.isnan(values).mean())
    both = ~np.isnan(commit["present"]) & ~np.isnan(commit["absent"])
    scalars[f"{name}_commitment_n_paired"] = int(both.sum())
    if both.any():
        cdiff = (commit["present"][both] - commit["absent"][both]).astype(np.float64)
        c_inverse, c_weights = patient_weights(block["patients"][both], n_boot, seed)
        c_pt, c_lo, c_hi = (float(np.ravel(x)[0]) for x in boot_ratio(
            cdiff, np.ones_like(cdiff), c_inverse, c_weights))
        scalars[f"{name}_commitment_paired_mean_difference"] = c_pt
        scalars[f"{name}_commitment_paired_mean_difference_ci95_low"] = c_lo
        scalars[f"{name}_commitment_paired_mean_difference_ci95_high"] = c_hi
        scalars[f"{name}_commitment_paired_median_difference"] = float(np.median(cdiff))
        scalars[f"{name}_commitment_paired_significant"] = bool(c_lo > 0 or c_hi < 0)
        c_patients = c_weights.shape[1]
        c_diff_p = _by_patient(cdiff, c_inverse, c_patients)[:, 0]
        c_n_p = _by_patient(np.ones_like(cdiff), c_inverse, c_patients)[:, 0]
        c_rng = np.random.default_rng(seed + 1)
        c_null = np.empty(n_boot)
        for b in range(n_boot):
            signs = c_rng.choice(np.array([-1.0, 1.0]), size=c_patients)
            c_null[b] = (signs * c_diff_p).sum() / c_n_p.sum()
        scalars[f"{name}_commitment_signflip_null_p"] = float(
            (np.abs(c_null) >= abs(c_pt) - 1e-12).mean())
        scalars[f"{name}_commitment_signflip_null_ci95_low"] = float(np.percentile(c_null, 2.5))
        scalars[f"{name}_commitment_signflip_null_ci95_high"] = float(np.percentile(c_null, 97.5))

    # ---- C, the layerwise image-swap disagreement curve under both prompts
    curves = {}
    for condition in ("present", "absent"):
        curves[condition] = disagreement_curve(
            block[(condition, "concordant")], block[(condition, "discordant")], inverse, weights)
        pt_c, lo_c, hi_c = curves[condition]
        peak = int(np.argmax(pt_c[: n_layers - 1])) + 1
        scalars[f"{name}_{condition}_disagreement_peak_layer"] = peak
        scalars[f"{name}_{condition}_disagreement_peak"] = float(pt_c[peak - 1])
        scalars[f"{name}_{condition}_disagreement_peak_ci95_low"] = float(lo_c[peak - 1])
        scalars[f"{name}_{condition}_disagreement_peak_ci95_high"] = float(hi_c[peak - 1])
        scalars[f"{name}_{condition}_disagreement_at_L25"] = float(pt_c[24])
        scalars[f"{name}_{condition}_disagreement_at_L25_ci95_low"] = float(lo_c[24])
        scalars[f"{name}_{condition}_disagreement_at_L25_ci95_high"] = float(hi_c[24])
        scalars[f"{name}_{condition}_disagreement_at_output"] = float(pt_c[n_layers - 1])
        scalars[f"{name}_{condition}_disagreement_at_output_ci95_low"] = float(lo_c[n_layers - 1])
        scalars[f"{name}_{condition}_disagreement_at_output_ci95_high"] = float(hi_c[n_layers - 1])

    differs_present = (block[("present", "concordant")] != block[("present", "discordant")]
                       ).astype(np.float64)
    differs_absent = (block[("absent", "concordant")] != block[("absent", "discordant")]
                      ).astype(np.float64)
    gap = differs_absent - differs_present
    gap_pt, gap_lo, gap_hi = boot_ratio(gap, np.ones_like(gap), inverse, weights)
    for layer in range(1, n_layers + 1):
        rows.append({
            "unit": name, "experiment": "C_disagreement", "condition": "both",
            "image": "swap", "layer": layer,
            "disagreement_present": float(curves["present"][0][layer - 1]),
            "disagreement_present_ci95_low": float(curves["present"][1][layer - 1]),
            "disagreement_present_ci95_high": float(curves["present"][2][layer - 1]),
            "disagreement_absent": float(curves["absent"][0][layer - 1]),
            "disagreement_absent_ci95_low": float(curves["absent"][1][layer - 1]),
            "disagreement_absent_ci95_high": float(curves["absent"][2][layer - 1]),
            "absent_minus_present": float(gap_pt[layer - 1]),
            "absent_minus_present_ci95_low": float(gap_lo[layer - 1]),
            "absent_minus_present_ci95_high": float(gap_hi[layer - 1]),
        })
    scalars[f"{name}_disagreement_gap_at_L25"] = float(gap_pt[24])
    scalars[f"{name}_disagreement_gap_at_L25_ci95_low"] = float(gap_lo[24])
    scalars[f"{name}_disagreement_gap_at_L25_ci95_high"] = float(gap_hi[24])
    scalars[f"{name}_disagreement_gap_at_output"] = float(gap_pt[n_layers - 1])
    scalars[f"{name}_disagreement_gap_at_output_ci95_low"] = float(gap_lo[n_layers - 1])
    scalars[f"{name}_disagreement_gap_at_output_ci95_high"] = float(gap_hi[n_layers - 1])
    return scalars, rows


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=WORK / "pairs" / "mimic_test.json")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    started = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    data = load_conditions(args.pairs)
    n_layers = data["n_layers"]

    metrics: dict = {
        "n_layers": n_layers,
        "n_projection_layers": n_layers - 1,
        "n_cases": data["n_cases"],
        "n_boot": args.n_boot,
        "bootstrap_seed": args.seed,
    }
    rows: list[dict] = []
    for unit in ("onequestion", "all14"):
        unit_scalars, unit_rows = analyse_unit(unit, data["units"][unit], args.n_boot, args.seed)
        metrics.update(unit_scalars)
        rows.extend(unit_rows)

    out_dir = Path(args.out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "metrics" / "layer_curves.csv", rows)
    summary = {
        "task": "MIMIC-CXR layerwise calibration, settling depth and two-condition "
                "disagreement curve",
        "readout_definition": (
            "Each store row has 62 entries: entries 1 to 61 are logit-lens projections of "
            "decoder blocks 1 to 61 through the final norm and the unembedding, restricted to "
            "the yes and no answer tokens, and entry 62 is the model's own final logits at the "
            "answer position over the same two tokens. Layer 62 is therefore the model's actual "
            "forced-choice output, not a projection of it. The projected answer at a layer is "
            "the argmax over the two tokens at that layer."),
        "settling_definition": (
            "The first layer from which the projected answer no longer changes, that is 1 plus "
            "the deepest layer at which it differs from the layer before it; 1 when it never "
            "changes anywhere and 62 when it changes at the output itself."),
        "cohort": {
            "one_question": "3,199 test pairs, one asked finding question each, 293 patients",
            "all14": "the same 3,199 pairs asked all 14 CheXpert finding questions, 44,786 trials",
        },
        "stores": data["store_paths"],
        "store_metadata": data["meta"],
        "metrics": metrics,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
            "+00:00", "Z"),
    }
    (out_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps({k: v for k, v in metrics.items()
                      if k.startswith("onequestion") or not k.startswith("all14")}, indent=2))
    print(f"wrote {out_dir / 'metrics' / 'summary.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Rescore the MIMIC-CXR all-14 image swap against the asked finding's substitute label (CPU only).

The primary table scores the discordant readout against the pairs-record ``discordant_answer``,
a coarse flag that differs from the source label on 21,283 of the 44,786 trials, while the
label-changed split of the same table uses the asked finding's report-derived label, which
differs on 9,347. Two labels in one table cannot be combined into a transition bound. This
script rescores every label-dependent number on the one label the paper defines: the raw
CheXpert value of the ASKED finding for the source study and for the substitute study, read as
the paper reads it (``yes`` iff ``1.0``; ``0.0``, ``-1.0`` and blank all ``no``; the No Finding
question ``yes`` iff any of the 13 real columns is ``1.0``), joined by (subject, study) exactly as
``scripts/summarize_cohort_sensitivity.py`` does and verified against the pairs record and the
per-finding manifest on every trial. No model is run.

For MedGemma-27B and MedGemma-4B, report present and report absent, on all 14 questions and on
the 13 finding-specific questions with the composite No Finding question excluded:

* concordant accuracy, balanced accuracy, sensitivity and specificity on the original image;
* discordant accuracy and balanced accuracy on the substitute, against the asked finding's
  label of the substitute study (the pairs-record coarse flag is scored too, as a check);
* flip rate on all trials, on label-changed and on label-unchanged trials, and the report
  effect (paired difference and ratio) on each question set;
* the correctness-transition table over every trial, label-changed and label-unchanged rows:
  correct-to-correct, correct-to-wrong, wrong-to-correct, wrong-to-wrong. The identities that
  reconstruct the pooled concordant accuracy ((cc + cw) / n), the pooled discordant accuracy
  ((cc + wc) / n) and the flip count (cc + ww on label-changed trials, cw + wc on
  label-unchanged trials, where the label is the same on both images so a change of
  correctness is a flip) are asserted before anything is written.

From the 27B modality cells (full, image + question, report + question, question only) on the
same trials: the pooled balanced accuracy the paper prints, its macro-average over the 14
findings and over the 13, and the interaction (image contribution with the report minus
without, ``(full - text_only) - (image_only - question_only)``) under both aggregations.

Every interval is a 95% percentile bootstrap that resamples PATIENTS (the MIMIC subject id of
the source image, 293 of them), 2,000 draws, seed 0, one shared set of draws for every
statistic, so contrasts are paired. The draws are the ones the cohort-sensitivity and
modality-cells records used, and the numbers those records committed (flip rates, concordant
accuracies, the label-changed transitions, the pooled cell accuracies with their intervals)
are recomputed here and compared before the record is written.

Composite target. The No Finding question ("Does this chest X-ray show any acute
cardiopulmonary finding?") has a synthetic target: ``answer_for_finding("No Finding",
positives)`` in ``modalens/datasets/mimic_cxr.py`` (the function
``scripts/derive_per_finding_manifest.py`` calls for every manifest row, and the same rule
``_discordant_answer`` applies to the pairs file) returns ``yes`` iff the study's positive set
(every CheXpert column equal to ``1.0``) contains a finding other than No Finding. The No
Finding column itself never enters, so a study whose 13 real columns are all ``0.0``, ``-1.0``
or blank has target ``no`` whether or not No Finding is ``1.0``. Under the paper's label policy
this is the OR of the 13 finding-specific targets, which is asserted on every source and
substitute study before scoring.

Usage::

    python scripts/summarize_asked_finding_rescoring.py --out-dir results/mimic-cxr/<run> --write-record
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from summarize_cohort_sensitivity import (  # noqa: E402
    CHEXPERT_CSV, FINDINGS, WORK, flatten, load_chexpert, manifest_answers, parse_path,
    sha256_file, status_of,
)
import summarize_all14_cells as cells  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "27b": {"label": "MedGemma-27B", "absent_dir": "all14-no-report",
            "reference": "20260905T154303Z-mimic-cxr-all14-no-report-af1cff7a-seed0"},
    "4b": {"label": "MedGemma-4B", "absent_dir": "all14-no-report-4b",
           "reference": "20260905T172534Z-mimic-cxr-all14-no-report-4b-543640cc-seed0"},
}
COHORT_RECORD = "20260905T170538Z-mimic-cxr-cohort-sensitivity-5bbc8df2-seed0"
CELLS_RECORD = "20260905T172430Z-mimic-cxr-all14-modality-cells-543640cc-seed0"
CONDITIONS = ("present", "absent")
QSETS = {"all14": "all 14 questions",
         "real13": "the 13 finding-specific questions, the composite No Finding question excluded"}
GROUPS = ("changed", "same")
TRANSITIONS = ("correct_to_correct", "correct_to_wrong", "wrong_to_correct", "wrong_to_wrong")
CELL_NAMES = ("full", "image_only", "text_only", "question_only")
NO_FINDING_INDEX = next(k for k, (_, column) in enumerate(FINDINGS) if column == "No Finding")
REAL_INDICES = [k for k in range(len(FINDINGS)) if k != NO_FINDING_INDEX]


# ----------------------------------------------------------------------------- labels

def load_labels(split: str, limit: int) -> tuple[dict, list[str], list[Path]]:
    """One row per (finding, pair) trial in store order: the asked finding's label on the
    source (``y_c``) and on the substitute (``y_d``) under the paper's policy, the pairs-record
    coarse flag, the patient and the finding index. Every label is checked against the pairs
    record and the per-finding manifest, and the composite No Finding target against the OR of
    the 13 finding-specific targets."""
    pairs_p = WORK / "pairs" / f"mimic_{split}.json"
    pairs = json.loads(pairs_p.read_text())
    if len(pairs) != limit:
        raise SystemExit(f"expected {limit} pairs, found {len(pairs)}")
    subjects = set()
    for p in pairs:
        subjects.add(parse_path(p["concordant_image_id"])[0])
        subjects.add(parse_path(p["discordant_image_id"])[0])
    chex = load_chexpert(subjects)
    src_rows, sub_rows, patients = [], [], []
    for p in pairs:
        sp, ss, _ = parse_path(p["concordant_image_id"])
        dp, ds, _ = parse_path(p["discordant_image_id"])
        src_rows.append(chex.get((sp, ss)))
        sub_rows.append(chex.get((dp, ds)))
        patients.append(sp)
    ids = [p["case_id"] for p in pairs]
    tiers = dict(Counter(p.get("swap_source") for p in pairs))

    cols: dict[str, list] = defaultdict(list)
    inputs = [pairs_p, CHEXPERT_CSV]
    for k, (slug, column) in enumerate(FINDINGS):
        finding_pairs_p = WORK / "pairs" / f"mimic_{split}_{slug}.json"
        manifest_p = WORK / "manifests" / f"mimic_{split}_{slug}.csv"
        inputs += [finding_pairs_p, manifest_p]
        rows = json.loads(finding_pairs_p.read_text())
        if [r["case_id"] for r in rows] != ids:
            raise SystemExit(f"{slug}: per-finding pairs order differs from the test file")
        gold = manifest_answers(slug, split)
        for i, rec in enumerate(rows):
            s_src = status_of(src_rows[i], column)
            s_sub = status_of(sub_rows[i], column)
            y_c, y_d = s_src == "pos", s_sub == "pos"
            con = str(rec.get("answer", "")).strip().lower()
            if con not in ("yes", "no") or (con == "yes") != y_c:
                raise SystemExit(f"{slug}: pairs answer {con!r} disagrees with the raw CheXpert "
                                 f"status {s_src} for {ids[i]}")
            man = gold.get(rec["discordant_image_id"])
            if man is None:
                raise SystemExit(f"{slug}: substitute of {ids[i]} not in the manifest")
            if man and (man == "yes") != y_d:
                raise SystemExit(f"{slug}: manifest answer {man!r} disagrees with the raw "
                                 f"CheXpert status {s_sub} for the substitute of {ids[i]}")
            coarse = str(rec.get("discordant_answer", "")).strip().lower()
            if coarse not in ("yes", "no"):
                raise SystemExit(f"{slug}: case {ids[i]} has no pairs-record discordant answer")
            cols["finding"].append(k)
            cols["pair"].append(i)
            cols["patient"].append(patients[i])
            cols["y_c"].append(y_c)
            cols["y_d"].append(y_d)
            cols["coarse_d"].append(coarse == "yes")
            cols["status_src"].append(s_src)
            cols["status_sub"].append(s_sub)
    t = {k: np.asarray(v) for k, v in cols.items()}
    t["swap_source_counts"] = tiers
    check_composite_target(t["y_c"], t["y_d"], limit)
    return t, ids, inputs


def composite_matches_or_of_real_findings(y: np.ndarray, n_pairs: int) -> bool:
    """True iff the No Finding label equals the OR of the 13 real-finding labels on every pair;
    ``y`` is the (finding, pair) label array in finding-major order."""
    grid = np.asarray(y, dtype=bool).reshape(len(FINDINGS), n_pairs)
    return bool(np.array_equal(grid[NO_FINDING_INDEX], grid[REAL_INDICES].any(axis=0)))


def check_composite_target(y_c: np.ndarray, y_d: np.ndarray, n_pairs: int) -> None:
    for name, y in (("source", y_c), ("substitute", y_d)):
        if not composite_matches_or_of_real_findings(y, n_pairs):
            raise SystemExit(f"the No Finding target is not the OR of the 13 real findings on "
                             f"every {name} study")


# ----------------------------------------------------------------------------- predictions

def load_predictions(model: str, split: str, limit: int, ids: list[str]) -> tuple[dict, dict, list[Path]]:
    """Output-layer yes/no argmax on both images, report present (headline per-finding stores)
    and report absent (the all-14 no-report stores), in the same (finding, pair) order."""
    out: dict[str, list] = defaultdict(list)
    inputs: list[Path] = []
    names: set[tuple[str, str]] = set()
    for slug, _ in FINDINGS:
        store_p = WORK / "stores" / f"perfinding_{slug}_{split}_n{limit}_{model}.npz"
        absent_p = WORK / MODELS[model]["absent_dir"] / f"{slug}.npz"
        inputs += [store_p, absent_p]
        for cond, p in (("present", store_p), ("absent", absent_p)):
            st = np.load(p, allow_pickle=True)
            if [str(c) for c in st["case_ids"]] != ids:
                raise SystemExit(f"{p}: case order differs from the test file")
            labels = [str(a) for a in st["answer_labels"]]
            if sorted(labels) != ["no", "yes"]:
                raise SystemExit(f"{p}: unexpected answer labels {labels}")
            i_yes = labels.index("yes")
            names.add((str(st["model_name"]), str(st["model_revision"])))
            out[f"pc_yes_{cond}"].append(st["concordant"][:, -1, :].argmax(-1) == i_yes)
            out[f"pd_yes_{cond}"].append(st["discordant"][:, -1, :].argmax(-1) == i_yes)
    if len(names) != 1:
        raise SystemExit(f"{model}: the stores disagree on the model: {sorted(names)}")
    (name, revision), = names
    return ({k: np.concatenate(v) for k, v in out.items()},
            {"name": name, "revision": revision}, inputs)


def load_cells(split: str, limit: int, t: dict) -> tuple[dict[str, np.ndarray], list[dict]]:
    """The four 27B modality cells as yes-indicators, in the same trial order as ``t``."""
    args = SimpleNamespace(headline_dir=str(WORK / "stores"),
                           no_report_dir=str(WORK / MODELS["27b"]["absent_dir"]),
                           cells_dir=str(WORK / "all14-cells-27b"), model_slug="27b",
                           split=split, n_pairs=limit)
    _, preds, truth, patients, finding_idx, inputs = cells.load_trials(args)
    if not np.array_equal(finding_idx, t["finding"]) or not np.array_equal(patients, t["patient"]):
        raise SystemExit("the cells loader's trial order differs from the label table")
    if not np.array_equal(truth == "yes", t["y_c"]):
        raise SystemExit("the cells loader's labels differ from the asked-finding source labels")
    return {c: preds[c] == "yes" for c in CELL_NAMES}, inputs


# ----------------------------------------------------------------------------- bootstrap

class PatientBoot:
    """Patient-resampled weighted sums. Draw ``b`` is ``rng.integers(0, n_patients,
    size=n_patients)`` from ``default_rng(seed)``, the b-th call in sequence, which is the draw
    ``scripts/summarize_cohort_sensitivity.py:patient_bootstrap`` and
    ``scripts/summarize_all14_cells.py:ClusterBoot`` make; every statistic is a ratio of sums
    under the same weights, so contrasts are paired."""

    def __init__(self, patients: np.ndarray, n_boot: int, seed: int):
        self.uniq, self.inv = np.unique(patients, return_inverse=True)
        self.n = int(self.uniq.size)
        rng = np.random.default_rng(seed)
        self.weights = np.empty((n_boot, self.n))
        for b in range(n_boot):
            pick = rng.integers(0, self.n, size=self.n)
            self.weights[b] = np.bincount(pick, minlength=self.n)

    def sums(self, values: np.ndarray) -> np.ndarray:
        """(n_boot,) for a vector of trial values, (n_boot, k) for an (n_trials, k) matrix."""
        v = np.asarray(values, dtype=np.float64)
        if v.ndim == 1:
            return self.weights @ np.bincount(self.inv, weights=v, minlength=self.n)
        per = np.zeros((self.n, v.shape[1]))
        np.add.at(per, self.inv, v)
        return self.weights @ per


def ci(vec: np.ndarray) -> tuple[float, float]:
    return float(np.nanpercentile(vec, 2.5)), float(np.nanpercentile(vec, 97.5))


def stat(point: float, vec: np.ndarray) -> dict:
    lo, hi = ci(vec)
    return {"point": float(point), "low": lo, "high": hi}


def ratio(boot: PatientBoot, num: np.ndarray, den: np.ndarray) -> tuple[float, np.ndarray]:
    den_sum = float(np.asarray(den, dtype=np.float64).sum())
    point = float(np.asarray(num, dtype=np.float64).sum()) / den_sum if den_sum else float("nan")
    return point, boot.sums(num) / boot.sums(den)


def balanced(boot: PatientBoot, ok: np.ndarray, yes: np.ndarray, mask: np.ndarray) -> dict:
    """Micro accuracy, balanced accuracy, sensitivity and specificity on ``mask``."""
    micro_pt, micro_v = ratio(boot, ok & mask, mask)
    sens_pt, sens_v = ratio(boot, ok & yes & mask, yes & mask)
    spec_pt, spec_v = ratio(boot, ok & ~yes & mask, ~yes & mask)
    return {"micro_accuracy": stat(micro_pt, micro_v),
            "balanced_accuracy": stat((sens_pt + spec_pt) / 2, (sens_v + spec_v) / 2),
            "sensitivity": stat(sens_pt, sens_v), "specificity": stat(spec_pt, spec_v)}


# ----------------------------------------------------------------------------- scoring

def transition_counts(ok_c: np.ndarray, ok_d: np.ndarray, flip: np.ndarray, changed: np.ndarray,
                      mask: np.ndarray) -> dict:
    """Integer transition table on ``mask`` split by label change, with the reconstruction
    identities; raises if an identity fails."""
    out: dict = {}
    for g, gm in (("changed", mask & changed), ("same", mask & ~changed)):
        out[g] = {
            "correct_to_correct": int((gm & ok_c & ok_d).sum()),
            "correct_to_wrong": int((gm & ok_c & ~ok_d).sum()),
            "wrong_to_correct": int((gm & ~ok_c & ok_d).sum()),
            "wrong_to_wrong": int((gm & ~ok_c & ~ok_d).sum()),
            "total": int(gm.sum()),
            "n_flips": int((gm & flip).sum()),
        }
    out["all"] = {key: out["changed"][key] + out["same"][key]
                  for key in (*TRANSITIONS, "total", "n_flips")}
    a, c, s = out["all"], out["changed"], out["same"]
    rec = {
        "concordant_correct_from_transitions": a["correct_to_correct"] + a["correct_to_wrong"],
        "concordant_correct_observed": int((mask & ok_c).sum()),
        "discordant_correct_from_transitions": a["correct_to_correct"] + a["wrong_to_correct"],
        "discordant_correct_observed": int((mask & ok_d).sum()),
        "flips_from_transitions": (c["correct_to_correct"] + c["wrong_to_wrong"]
                                   + s["correct_to_wrong"] + s["wrong_to_correct"]),
        "flips_observed": int((mask & flip).sum()),
        "n_trials": int(mask.sum()),
        "cells_sum_to_n_trials": a["total"] == sum(a[key] for key in TRANSITIONS),
    }
    rec["identities_hold"] = bool(
        rec["cells_sum_to_n_trials"]
        and rec["concordant_correct_from_transitions"] == rec["concordant_correct_observed"]
        and rec["discordant_correct_from_transitions"] == rec["discordant_correct_observed"]
        and rec["flips_from_transitions"] == rec["flips_observed"]
        and c["n_flips"] == c["correct_to_correct"] + c["wrong_to_wrong"]
        and s["n_flips"] == s["correct_to_wrong"] + s["wrong_to_correct"])
    if not rec["identities_hold"]:
        raise SystemExit(f"transition identities fail: {rec}")
    out["reconstruction"] = rec
    return out


def score_block(t: dict, pred: dict, cond: str, mask: np.ndarray, boot: PatientBoot) -> dict:
    """Every label-dependent statistic for one model, condition and question set."""
    y_c, y_d = t["y_c"], t["y_d"]
    pc, pd_ = pred[f"pc_yes_{cond}"], pred[f"pd_yes_{cond}"]
    ok_c, ok_d = pc == y_c, pd_ == y_d
    ok_coarse = pd_ == t["coarse_d"]
    flip = pc != pd_
    changed = y_c != y_d
    trans = transition_counts(ok_c, ok_d, flip, changed, mask)

    stats: dict = {}
    for prefix, block in (("concordant", balanced(boot, ok_c, y_c, mask)),
                          ("discordant_asked_label", balanced(boot, ok_d, y_d, mask)),
                          ("discordant_coarse_flag", balanced(boot, ok_coarse, t["coarse_d"], mask))):
        for key, value in block.items():
            stats[f"{prefix}_{key}"] = value
    f_all = ratio(boot, flip & mask, mask)
    f_ch = ratio(boot, flip & mask & changed, mask & changed)
    f_sm = ratio(boot, flip & mask & ~changed, mask & ~changed)
    stats["flip_rate_all"] = stat(*f_all)
    stats["flip_rate_changed_label"] = stat(*f_ch)
    stats["flip_rate_same_label"] = stat(*f_sm)
    stats["flip_rate_diff_changed_minus_same"] = stat(f_ch[0] - f_sm[0], f_ch[1] - f_sm[1])
    for g, gm in (("changed", mask & changed), ("same", mask & ~changed)):
        for key, cell in zip(TRANSITIONS, ((ok_c & ok_d), (ok_c & ~ok_d), (~ok_c & ok_d), (~ok_c & ~ok_d))):
            stats[f"transition_{g}_frac_{key}"] = stat(*ratio(boot, gm & cell, gm))
    n_ok_c_changed = trans["changed"]["correct_to_correct"] + trans["changed"]["correct_to_wrong"]
    stats["transition_changed_wrong_given_correct_on_original"] = stat(
        *ratio(boot, mask & changed & ok_c & ~ok_d, mask & changed & ok_c))
    counts = {
        "n_trials": int(mask.sum()), "n_changed_label": int((mask & changed).sum()),
        "n_same_label": int((mask & ~changed).sum()),
        "n_yes_source": int((mask & y_c).sum()), "n_yes_substitute": int((mask & y_d).sum()),
        "n_flips": trans["all"]["n_flips"], "n_flips_changed_label": trans["changed"]["n_flips"],
        "n_flips_same_label": trans["same"]["n_flips"],
        "n_correct_original_changed_label": n_ok_c_changed,
        "n_pred_yes_concordant": int((mask & pc).sum()), "n_pred_yes_discordant": int((mask & pd_).sum()),
    }
    return {"counts": counts, "transitions": trans, "stats": stats}


def report_effect(t: dict, pred: dict, mask: np.ndarray, boot: PatientBoot) -> dict:
    """Flip rate with and without the report on one question set, their paired difference
    and ratio (label-free, so only the denominator changes between question sets)."""
    fp = (pred["pc_yes_present"] != pred["pd_yes_present"]) & mask
    fa = (pred["pc_yes_absent"] != pred["pd_yes_absent"]) & mask
    p_pt, p_v = ratio(boot, fp, mask)
    a_pt, a_v = ratio(boot, fa, mask)
    return {
        "n_trials": int(mask.sum()), "n_flips_present": int(fp.sum()), "n_flips_absent": int(fa.sum()),
        "n_flips_both": int((fp & fa).sum()),
        "flip_rate_present": stat(p_pt, p_v), "flip_rate_absent": stat(a_pt, a_v),
        "paired_difference_absent_minus_present": stat(a_pt - p_pt, a_v - p_v),
        "ratio_absent_over_present": stat(a_pt / p_pt, a_v / p_v),
    }


def per_finding_balanced(boot: PatientBoot, ok: np.ndarray, yes: np.ndarray,
                         finding: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-finding balanced accuracy: point (n_findings,) and draws (n_boot, n_findings)."""
    n_f = len(FINDINGS)
    onehot = finding[:, None] == np.arange(n_f)[None, :]
    s_yes = boot.sums((ok & yes)[:, None] & onehot)
    n_yes = boot.sums(yes[:, None] & onehot)
    s_no = boot.sums((ok & ~yes)[:, None] & onehot)
    n_no = boot.sums((~yes)[:, None] & onehot)
    vec = (s_yes / n_yes + s_no / n_no) / 2
    point = np.array([((ok & yes & (finding == k)).sum() / (yes & (finding == k)).sum()
                       + (ok & ~yes & (finding == k)).sum() / (~yes & (finding == k)).sum()) / 2
                      for k in range(n_f)])
    return point, vec


def cells_block(cell_yes: dict[str, np.ndarray], t: dict, boot: PatientBoot) -> dict:
    """Pooled and macro-averaged balanced accuracy per cell on 14 and on 13 findings, and the
    interaction ``(full - text_only) - (image_only - question_only)`` under each aggregation."""
    yes, finding = t["y_c"], t["finding"]
    masks = {"all14": np.ones(yes.size, dtype=bool), "real13": finding != NO_FINDING_INDEX}
    per_cell: dict[str, dict] = {}
    pieces: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
    per_finding: dict[str, dict] = {}
    for c in CELL_NAMES:
        ok = cell_yes[c] == yes
        per_cell[c] = {}
        for qs, m in masks.items():
            b = balanced(boot, ok, yes, m)
            per_cell[c][f"pooled_{qs}"] = b
            sens_v = boot.sums(ok & yes & m) / boot.sums(yes & m)
            spec_v = boot.sums(ok & ~yes & m) / boot.sums(~yes & m)
            pieces[(c, f"pooled_{qs}")] = (b["balanced_accuracy"]["point"], (sens_v + spec_v) / 2)
        pf_pt, pf_v = per_finding_balanced(boot, ok, yes, finding)
        per_finding[c] = {FINDINGS[k][1]: stat(pf_pt[k], pf_v[:, k]) for k in range(len(FINDINGS))}
        for qs, idx in (("all14", list(range(len(FINDINGS)))), ("real13", REAL_INDICES)):
            pt, v = float(np.mean(pf_pt[idx])), pf_v[:, idx].mean(axis=1)
            per_cell[c][f"macro_{qs}"] = {"balanced_accuracy": stat(pt, v)}
            pieces[(c, f"macro_{qs}")] = (pt, v)
    interaction: dict[str, dict] = {}
    for agg in ("pooled_all14", "pooled_real13", "macro_all14", "macro_real13"):
        def piece(c: str) -> tuple[float, np.ndarray]:
            return pieces[(c, agg)]
        f, tx, im, q = piece("full"), piece("text_only"), piece("image_only"), piece("question_only")
        interaction[agg] = {
            "image_effect_with_report": stat(f[0] - tx[0], f[1] - tx[1]),
            "image_effect_without_report": stat(im[0] - q[0], im[1] - q[1]),
            "report_effect_with_image": stat(f[0] - im[0], f[1] - im[1]),
            "report_effect_without_image": stat(tx[0] - q[0], tx[1] - q[1]),
            "interaction": stat((f[0] - tx[0]) - (im[0] - q[0]), (f[1] - tx[1]) - (im[1] - q[1])),
        }
    return {"definition": {
                "pooled": "balanced accuracy of the pooled trials: (recall of yes + recall of no) / 2",
                "macro": "unweighted mean over findings of the per-finding balanced accuracy",
                "interaction": "(full - text_only) - (image_only - question_only) on balanced accuracy",
                "all14": QSETS["all14"], "real13": QSETS["real13"]},
            "cells": per_cell, "per_finding_balanced_accuracy": per_finding,
            "decomposition": interaction}


# ----------------------------------------------------------------------------- checks

def reproduction_checks(models: dict, cells_out: dict, counts: dict, n_boot: int) -> list[dict]:
    """Recompute what the committed records report and compare; every check must pass."""
    checks: list[dict] = []

    def add(name: str, expected, got, source: str, tol: float = 1e-9) -> None:
        checks.append({"check": name, "expected": expected, "got": got, "source": source,
                       "ok": bool(abs(float(expected) - float(got)) <= tol)})

    results = ROOT / "results" / "mimic-cxr"
    for m, spec in MODELS.items():
        ref = json.loads((results / spec["reference"] / "metrics" / "summary.json").read_text())
        same_draws = ref["n_boot"] == n_boot and ref["seed"] == 0
        for cond, key in (("present", "report_present"), ("absent", "report_absent")):
            mine = models[m]["conditions"][cond]["all14"]
            add(f"{m} {cond} flip rate", ref[key]["flip"]["rate"],
                mine["stats"]["flip_rate_all"]["point"], spec["reference"])
            add(f"{m} {cond} n flipped", ref[key]["flip"]["n_flipped"], mine["counts"]["n_flips"], spec["reference"])
            if same_draws:
                for side, bound in (("low", 0), ("high", 1)):
                    add(f"{m} {cond} flip rate ci {side}", ref[key]["flip"]["ci95_patient_bootstrap"][bound],
                        mine["stats"]["flip_rate_all"][side], spec["reference"], tol=1e-6)
            for metric in ("micro_accuracy", "balanced_accuracy"):
                add(f"{m} {cond} concordant {metric}", ref[key]["concordant_readout"][metric],
                    mine["stats"][f"concordant_{metric}"]["point"], spec["reference"])
                add(f"{m} {cond} discordant {metric} against the coarse flag",
                    ref[key]["discordant_readout"][metric],
                    mine["stats"][f"discordant_coarse_flag_{metric}"]["point"], spec["reference"])
    cohort = json.loads((results / COHORT_RECORD / "metrics" / "summary.json").read_text())
    pol = cohort["label_policies"]["uncertain_negative"]
    add("n label-changed trials", pol["counts"]["n_changed_label"], counts["all14"]["n_changed_label"], COHORT_RECORD)
    add("n label-unchanged trials", pol["counts"]["n_same_label"], counts["all14"]["n_same_label"], COHORT_RECORD)
    for cond in CONDITIONS:
        mine = models["27b"]["conditions"][cond]["all14"]
        tr = cohort["primary"]["transitions"][cond]
        for key, ref_key in zip(TRANSITIONS, ("orig_correct_sub_correct", "orig_correct_sub_wrong",
                                              "orig_wrong_sub_correct", "orig_wrong_sub_wrong")):
            add(f"27b {cond} label-changed {key}", tr[ref_key], mine["transitions"]["changed"][key], COHORT_RECORD)
        for grp in ("changed_label", "same_label"):
            ref_stat = pol["stats"][f"{cond}_flip_rate_{grp}"]
            add(f"27b {cond} flip rate {grp}", ref_stat["point"], mine["stats"][f"flip_rate_{grp}"]["point"], COHORT_RECORD)
            if cohort["config"]["n_boot"] == n_boot:
                add(f"27b {cond} flip rate {grp} ci low", ref_stat["low"], mine["stats"][f"flip_rate_{grp}"]["low"], COHORT_RECORD, tol=1e-6)
                add(f"27b {cond} flip rate {grp} ci high", ref_stat["high"], mine["stats"][f"flip_rate_{grp}"]["high"], COHORT_RECORD, tol=1e-6)
    cl = json.loads((results / CELLS_RECORD / "metrics" / "summary.json").read_text())
    for c in CELL_NAMES:
        mine = cells_out["cells"][c]["pooled_all14"]["balanced_accuracy"]
        add(f"cells {c} pooled balanced accuracy", cl["cells"][c]["balanced_accuracy"], mine["point"], CELLS_RECORD)
        if cl["n_boot"] == n_boot:
            add(f"cells {c} pooled balanced ci low", cl["cells"][c]["balanced_accuracy_ci95"][0], mine["low"], CELLS_RECORD, tol=1e-6)
            add(f"cells {c} pooled balanced ci high", cl["cells"][c]["balanced_accuracy_ci95"][1], mine["high"], CELLS_RECORD, tol=1e-6)
        for finding, row in cl["per_finding"].items():
            add(f"cells {c} {finding} balanced accuracy", row[c]["balanced_accuracy"],
                cells_out["per_finding_balanced_accuracy"][c][finding]["point"], CELLS_RECORD)
    inter = cl["decomposition"]["interaction ((full - text_only) - (image_only - question_only))"]
    mine = cells_out["decomposition"]["pooled_all14"]["interaction"]
    add("cells pooled interaction", inter["balanced_accuracy"], mine["point"], CELLS_RECORD)
    if cl["n_boot"] == n_boot:
        add("cells pooled interaction ci low", inter["balanced_accuracy_ci95"][0], mine["low"], CELLS_RECORD, tol=1e-6)
        add("cells pooled interaction ci high", inter["balanced_accuracy_ci95"][1], mine["high"], CELLS_RECORD, tol=1e-6)
    failed = [c for c in checks if not c["ok"]]
    if failed:
        raise SystemExit("reproduction checks failed:\n  " + "\n  ".join(json.dumps(c) for c in failed))
    return checks


# ----------------------------------------------------------------------------- outputs

def f3(x: float) -> str:
    return f"{x:.3f}"


def f3ci(s: dict) -> str:
    return f"{s['point']:.3f} [{s['low']:.3f}, {s['high']:.3f}]"


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def latex_tables(summary: dict) -> str:
    models = summary["models"]
    out: list[str] = []
    for qs, qs_name in QSETS.items():
        out.append(f"% Primary table body, report present, {qs_name}: concordant accuracy, concordant "
                   f"balanced accuracy, discordant accuracy against the asked finding's substitute "
                   f"label, flip rate on label-changed, label-unchanged and all trials")
        for m, spec in MODELS.items():
            b = models[m]["conditions"]["present"][qs]["stats"]
            out.append(f"{spec['label']} & MIMIC-CXR test & {f3(b['concordant_micro_accuracy']['point'])} & "
                       f"{f3(b['concordant_balanced_accuracy']['point'])} & "
                       f"{f3(b['discordant_asked_label_micro_accuracy']['point'])} & "
                       f"{f3(b['flip_rate_changed_label']['point'])} & {f3(b['flip_rate_same_label']['point'])} & "
                       f"{f3(b['flip_rate_all']['point'])} \\\\")
        out.append(f"% Same rows with 95% patient-clustered intervals, {qs_name}")
        for m, spec in MODELS.items():
            b = models[m]["conditions"]["present"][qs]["stats"]
            out.append(f"{spec['label']} & MIMIC-CXR test & {f3ci(b['concordant_micro_accuracy'])} & "
                       f"{f3ci(b['concordant_balanced_accuracy'])} & {f3ci(b['discordant_asked_label_micro_accuracy'])} & "
                       f"{f3ci(b['flip_rate_changed_label'])} & {f3ci(b['flip_rate_same_label'])} & "
                       f"{f3ci(b['flip_rate_all'])} \\\\")
        out.append(f"% Report absent, {qs_name}, same columns")
        for m, spec in MODELS.items():
            b = models[m]["conditions"]["absent"][qs]["stats"]
            out.append(f"{spec['label']} & MIMIC-CXR test, no report & {f3(b['concordant_micro_accuracy']['point'])} & "
                       f"{f3(b['concordant_balanced_accuracy']['point'])} & "
                       f"{f3(b['discordant_asked_label_micro_accuracy']['point'])} & "
                       f"{f3(b['flip_rate_changed_label']['point'])} & {f3(b['flip_rate_same_label']['point'])} & "
                       f"{f3(b['flip_rate_all']['point'])} \\\\")
        out.append("")
        out.append(f"% Transition table body, {qs_name}: Model & Label & Report & Correct, correct & "
                   f"Correct, wrong & Wrong, correct & Wrong, wrong & Total")
        for m, spec in MODELS.items():
            for g, g_name in (("changed", "Changed"), ("same", "Unchanged")):
                for cond in CONDITIONS:
                    tr = models[m]["conditions"][cond][qs]["transitions"][g]
                    out.append(f"{spec['label']} & {g_name} & {cond} & "
                               + " & ".join(thousands(tr[k]) for k in TRANSITIONS)
                               + f" & {thousands(tr['total'])} \\\\")
        out.append("")
    c = summary["cells_27b"]
    out.append("% Macro rows for the modality-cells table: full, image + question, report + question, question only")
    for agg, name in (("pooled_all14", "Pooled balanced accuracy, 14 findings"),
                      ("pooled_real13", "Pooled balanced accuracy, 13 findings"),
                      ("macro_all14", "Macro-averaged balanced accuracy, 14 findings"),
                      ("macro_real13", "Macro-averaged balanced accuracy, 13 findings")):
        out.append(f"{name} & " + " & ".join(f3(c['cells'][cell][agg]['balanced_accuracy']['point']) for cell in CELL_NAMES) + " \\\\")
    out.append("% Same rows with intervals")
    for agg, name in (("pooled_all14", "Pooled, 14"), ("pooled_real13", "Pooled, 13"),
                      ("macro_all14", "Macro, 14"), ("macro_real13", "Macro, 13")):
        out.append(f"{name} & " + " & ".join(f3ci(c['cells'][cell][agg]['balanced_accuracy']) for cell in CELL_NAMES) + " \\\\")
    out.append("% Interaction (full - text_only) - (image_only - question_only) on balanced accuracy, per aggregation")
    for agg in ("pooled_all14", "pooled_real13", "macro_all14", "macro_real13"):
        d = c["decomposition"][agg]
        out.append(f"% {agg}: image effect with report {f3ci(d['image_effect_with_report'])}; without report "
                   f"{f3ci(d['image_effect_without_report'])}; interaction {f3ci(d['interaction'])}")
    return "\n".join(out) + "\n"


def transitions_csv(path: Path, summary: dict) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "condition", "question_set", "label_group", *TRANSITIONS, "total", "n_flips"])
        for m, spec in MODELS.items():
            for cond in CONDITIONS:
                for qs in QSETS:
                    tr = summary["models"][m]["conditions"][cond][qs]["transitions"]
                    for g in (*GROUPS, "all"):
                        w.writerow([spec["label"], cond, qs, g, *(tr[g][k] for k in TRANSITIONS),
                                    tr[g]["total"], tr[g]["n_flips"]])


def write_record(out_dir: Path, args, summary: dict, inputs: list[Path], model_27b: dict,
                 started: datetime, finished: datetime) -> Path:
    from runrecord import schema_errors  # noqa: WPS433, the repo's only schema authority

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True, cwd=ROOT).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-asked-finding-rescoring-{commit[:8]}-seed{args.seed}"
    final = out_dir.parent / run_id
    if final != out_dir:
        out_dir.rename(final)
        out_dir = final
    seen: set[Path] = set()
    unique_inputs = [p for p in inputs if not (p in seen or seen.add(p))]
    (out_dir / "inputs.sha256").write_text(
        "".join(f"{sha256_file(p)}  {p}\n" for p in unique_inputs))
    task = ("Asked-finding rescoring of the MIMIC-CXR all-14 image swap, MedGemma-27B and MedGemma-4B, "
            "test split, 3,199 pairs x 14 findings = 44,786 trials, CPU only from the cached "
            "report-present and report-absent stores: concordant accuracy, balanced accuracy and "
            "discordant accuracy against the asked finding's label of the substitute study, flip rate "
            "by label change, the complete correctness-transition table over every trial split by "
            "label-changed (9,347) and label-unchanged (35,439) trials with the pooled accuracies "
            "reconstructed from it, all repeated on the 13 finding-specific questions with the "
            "composite No Finding question excluded; and, from the 27B modality cells, the pooled and "
            "macro-averaged balanced accuracy per cell over 14 and 13 findings with the image-by-report "
            "interaction under both aggregations.")
    hardware = "MIT ORCD login node, CPU only, no SLURM allocation"
    env_lines = ["# generated by scripts/summarize_asked_finding_rescoring.py --write-record",
                 f"# {task}", f"# {hardware}", f"Python {sys.version.split()[0]}"]
    for name in ("numpy", "torch", "transformers", "accelerate", "safetensors", "jsonschema"):
        try:
            mod = __import__(name)
            env_lines.append(f"{name}=={getattr(mod, '__version__', 'unknown')}")
        except ImportError:
            env_lines.append(f"# {name} not installed in this environment")
    (out_dir / "environment.txt").write_text("\n".join(env_lines) + "\n")

    artifacts = []
    for rel in ("metrics/summary.json", "metrics/tables.tex", "metrics/transitions.csv",
                "inputs.sha256", "environment.txt"):
        p = out_dir / rel
        artifacts.append({"name": p.name, "path": rel, "sha256": sha256_file(p),
                          "size_bytes": p.stat().st_size, "committed": True})
    metrics: dict = {"headline": summary["headline"], "verdict": summary["verdict"],
                     "n_trials": summary["counts"]["all14"]["n_trials"],
                     "n_trials_real13": summary["counts"]["real13"]["n_trials"],
                     "n_findings": len(FINDINGS), "n_cases_per_finding": args.limit,
                     "n_patients": summary["config"]["n_patients"], "n_boot": args.n_boot,
                     "seed": args.seed}
    flatten(summary["counts"], "counts", metrics)
    for m in MODELS:
        flatten(summary["models"][m]["conditions"], f"{m}", metrics)
        flatten(summary["models"][m]["report_effect"], f"{m}_report_effect", metrics)
    flatten(summary["cells_27b"]["cells"], "cells_27b", metrics)
    flatten(summary["cells_27b"]["decomposition"], "cells_27b", metrics)
    metrics["reproduction_checks_passed"] = len(summary["reproduction_checks"])
    metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool)) or v is None}
    command = ["python", "scripts/summarize_asked_finding_rescoring.py", "--split", args.split,
               "--limit", str(args.limit), "--n-boot", str(args.n_boot), "--seed", str(args.seed),
               "--out-dir", f"results/mimic-cxr/{run_id}", "--write-record"]
    record = {
        "schema_version": 1, "run_id": run_id, "status": "completed", "task": task,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit, "command": command,
        "model": {"name": model_27b["name"], "revision": model_27b["revision"]},
        "method": {"readout": "forced_choice_argmax", "lens_checkpoint": None,
                   "lens_checkpoint_sha256": None,
                   "prompt_version": ("vqa-image-question-v1: [image] Report: <report> Question: <finding "
                                      "question> (report present) and [image] Question: <finding question> "
                                      "(report absent); the cells add Report + Question and Question alone "
                                      "with no image"),
                   "answer_labels": ["yes", "no"]},
        "dataset": {
            "name": "mimic-cxr",
            "source": ("PhysioNet MIMIC-CXR-JPG, read in place under DUA; cached per-finding readout "
                       "stores $WORK/stores/perfinding_<finding>_test_n3199_<27b|4b>.npz (report present), "
                       "$WORK/all14-no-report/<finding>.npz and $WORK/all14-no-report-4b/<finding>.npz "
                       "(report absent), the 27B cells $WORK/all14-cells-27b/<finding>.json, pairs "
                       "$WORK/pairs/mimic_test.json and mimic_test_<finding>.json, manifests "
                       "$WORK/manifests/mimic_test_<finding>.csv, raw labels mimic-cxr-2.0.0-chexpert.csv.gz"),
            "manifest_sha256": sha256_file(WORK / "manifests" / f"mimic_{args.split}.csv"),
            "pairs_sha256": sha256_file(WORK / "pairs" / f"mimic_{args.split}.json"),
            "n_cases": args.limit, "seed": args.seed,
            "split_policy": ("official MIMIC-CXR test split, 3,199 pair records over 293 source patients, "
                             "each asked all 14 finding questions: 44,786 trials per condition and model; "
                             "the hashed manifest is the base test manifest and the hashed pairs file the "
                             "3,199-record test file; every input is hashed in inputs.sha256"),
            "pairing_tiers": summary["config"]["swap_source_counts"],
        },
        "environment": {"hardware": hardware, "gpu_ids": [], "capture_file": "environment.txt",
                        "capture_sha256": sha256_file(out_dir / "environment.txt")},
        "artifacts": artifacts, "metrics": metrics,
        "limitations": [
            "CPU-only analysis launched outside SLURM: started_at and finished_at are the wall-clock window of the script run. No model was run; every number is read from the cached stores behind the committed all-14 records, and their flip rates, concordant accuracies, coarse-flag discordant accuracies, label-changed transitions and pooled cell accuracies are recomputed and compared (reproduction_checks in metrics/summary.json) before the record is written.",
            "The schema carries one model block; it names the 27B model. The 4B arm is scored from its own stores (google/medgemma-4b-it, revision in metrics/summary.json under models.4b) on the identical trials, and every 4B number is keyed 4b_ in metrics.",
            "Labels are the raw CheXpert value of the asked finding by (subject, study) under the paper's policy: yes iff 1.0, with 0.0, -1.0 and blank all read as no, on the source and on the substitute study alike. The No Finding question's target is yes iff any of the 13 real columns is 1.0 (answer_for_finding in modalens/datasets/mimic_cxr.py); the No Finding column never enters, and the script asserts the target equals the OR of the 13 finding-specific targets on every source and substitute study.",
            "The discordant accuracy against the pairs-record discordant_answer (the coarse flag the primary table printed before this record) is kept under discordant_coarse_flag_ for comparison only; the asked-label figures are the ones that combine with the flip counts and the transitions.",
            "Flip rates do not depend on labels; on the 13-question subset only the denominator changes. The real13 question set drops the 3,199 No Finding trials per condition.",
            "All statistics share the same 2,000 patient-resampled draws (seed 0), the draws of the cohort-sensitivity and modality-cells records, so intervals are mutually consistent but not independent; a per-finding balanced accuracy is undefined in a draw with no positive or no negative trial of that finding and such draws are dropped from the macro interval (nanpercentile). The headline and verdict strings live under metrics because the schema forbids extra top-level keys; metrics/summary.json keeps the nested point/low/high form.",
        ],
    }
    errors = schema_errors(record)
    if errors:
        raise SystemExit("run record is not schema-valid:\n  " + "\n  ".join(errors))
    (out_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    lines = [f"{sha256_file(out_dir / n)}  {n}" for n in
             ("environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex",
              "metrics/transitions.csv", "run.json")]
    (out_dir / "checksums.sha256").write_text("\n".join(lines) + "\n")
    print(f"record {out_dir} written at {commit[:8]}, 0 schema errors")
    return out_dir


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=3199)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="results directory; metrics/ is written inside it")
    ap.add_argument("--write-record", action="store_true",
                    help="also write run.json, environment.txt, inputs.sha256 and "
                         "checksums.sha256, renaming --out-dir to the run id")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    t, ids, inputs = load_labels(args.split, args.limit)
    boot = PatientBoot(t["patient"], args.n_boot, args.seed)
    masks = {"all14": np.ones(t["patient"].size, dtype=bool),
             "real13": t["finding"] != NO_FINDING_INDEX}
    changed = t["y_c"] != t["y_d"]
    counts = {qs: {"n_trials": int(m.sum()), "n_changed_label": int((m & changed).sum()),
                   "n_same_label": int((m & ~changed).sum()),
                   "n_coarse_flag_differs_from_source": int((m & (t["coarse_d"] != t["y_c"])).sum()),
                   "n_yes_source": int((m & t["y_c"]).sum()), "n_yes_substitute": int((m & t["y_d"]).sum())}
              for qs, m in masks.items()}
    counts["per_finding_n_changed_label"] = {
        FINDINGS[k][1]: int((changed & (t["finding"] == k)).sum()) for k in range(len(FINDINGS))}
    counts["source_status"] = dict(Counter(t["status_src"].tolist()))
    counts["substitute_status"] = dict(Counter(t["status_sub"].tolist()))

    models: dict = {}
    model_meta: dict = {}
    for m in MODELS:
        pred, meta, model_inputs = load_predictions(m, args.split, args.limit, ids)
        inputs += model_inputs
        model_meta[m] = meta
        models[m] = {
            "model": meta, "label": MODELS[m]["label"],
            "conditions": {cond: {qs: score_block(t, pred, cond, mask, boot) for qs, mask in masks.items()}
                           for cond in CONDITIONS},
            "report_effect": {qs: report_effect(t, pred, mask, boot) for qs, mask in masks.items()},
        }
        print(f"{MODELS[m]['label']} loaded: {meta['name']} rev {meta['revision'][:8]}", flush=True)
    cell_yes, cell_inputs = load_cells(args.split, args.limit, t)
    inputs += [Path(i["cells_json"]) for i in cell_inputs]
    cells_out = cells_block(cell_yes, t, boot)
    checks = reproduction_checks(models, cells_out, counts, args.n_boot)

    p27 = models["27b"]["conditions"]["present"]["all14"]
    p4 = models["4b"]["conditions"]["present"]["all14"]
    p27_13 = models["27b"]["conditions"]["present"]["real13"]
    tr = p27["transitions"]
    dc = cells_out["decomposition"]
    headline = (
        f"Report present, all 14 questions, discordant accuracy against the asked finding's substitute label: "
        f"27B {f3ci(p27['stats']['discordant_asked_label_micro_accuracy'])} (coarse flag "
        f"{f3(p27['stats']['discordant_coarse_flag_micro_accuracy']['point'])}), 4B "
        f"{f3ci(p4['stats']['discordant_asked_label_micro_accuracy'])} (coarse flag "
        f"{f3(p4['stats']['discordant_coarse_flag_micro_accuracy']['point'])}); concordant accuracy "
        f"{f3(p27['stats']['concordant_micro_accuracy']['point'])} / {f3(p4['stats']['concordant_micro_accuracy']['point'])}, "
        f"balanced {f3(p27['stats']['concordant_balanced_accuracy']['point'])} / {f3(p4['stats']['concordant_balanced_accuracy']['point'])}. "
        f"27B transitions over all {tr['all']['total']} trials: label-changed ({tr['changed']['total']}) "
        f"{tr['changed']['correct_to_correct']} / {tr['changed']['correct_to_wrong']} / {tr['changed']['wrong_to_correct']} / "
        f"{tr['changed']['wrong_to_wrong']}, label-unchanged ({tr['same']['total']}) {tr['same']['correct_to_correct']} / "
        f"{tr['same']['correct_to_wrong']} / {tr['same']['wrong_to_correct']} / {tr['same']['wrong_to_wrong']} "
        f"(correct-correct / correct-wrong / wrong-correct / wrong-wrong); concordant and discordant accuracy and the "
        f"flip count reconstruct from these cells exactly. With the composite No Finding question excluded "
        f"({p27_13['counts']['n_trials']} trials, {p27_13['counts']['n_changed_label']} label-changed): 27B concordant "
        f"{f3(p27_13['stats']['concordant_micro_accuracy']['point'])}, balanced "
        f"{f3(p27_13['stats']['concordant_balanced_accuracy']['point'])}, discordant "
        f"{f3(p27_13['stats']['discordant_asked_label_micro_accuracy']['point'])}, flip rate "
        f"{f3(p27_13['stats']['flip_rate_all']['point'])} with the report and "
        f"{f3(models['27b']['conditions']['absent']['real13']['stats']['flip_rate_all']['point'])} without. "
        f"Cells, balanced accuracy pooled over 14 findings: full {f3(cells_out['cells']['full']['pooled_all14']['balanced_accuracy']['point'])}, "
        f"image only {f3(cells_out['cells']['image_only']['pooled_all14']['balanced_accuracy']['point'])}, text only "
        f"{f3(cells_out['cells']['text_only']['pooled_all14']['balanced_accuracy']['point'])}, question only "
        f"{f3(cells_out['cells']['question_only']['pooled_all14']['balanced_accuracy']['point'])}; macro over 14: "
        f"{f3(cells_out['cells']['full']['macro_all14']['balanced_accuracy']['point'])}, "
        f"{f3(cells_out['cells']['image_only']['macro_all14']['balanced_accuracy']['point'])}, "
        f"{f3(cells_out['cells']['text_only']['macro_all14']['balanced_accuracy']['point'])}, "
        f"{f3(cells_out['cells']['question_only']['macro_all14']['balanced_accuracy']['point'])}; interaction "
        f"{f3ci(dc['pooled_all14']['interaction'])} pooled and {f3ci(dc['macro_all14']['interaction'])} macro "
        f"(13 findings: {f3ci(dc['pooled_real13']['interaction'])} pooled, {f3ci(dc['macro_real13']['interaction'])} macro). "
        f"Intervals are 95% patient-clustered percentile bootstraps over {boot.n} patients, {args.n_boot} draws, seed {args.seed}; "
        f"{len(checks)} reproduction checks against the committed records passed."
    )
    verdict = ("one label for every label-dependent number: discordant accuracy against the asked "
               "finding's substitute label, transitions over all trials, composite-excluded and "
               "macro-averaged variants; the report-present flip rate and concordant accuracies are unchanged")
    summary = {
        "config": {
            "split": args.split, "limit": args.limit, "n_boot": args.n_boot, "seed": args.seed,
            "n_patients": int(boot.n),
            "conditions": {"present": "report in the prompt, headline per-finding stores",
                           "absent": "report removed, all14-no-report stores"},
            "question_sets": QSETS,
            "readout": "output-layer argmax over the yes/no logits (last cached layer) on each image",
            "label_policy": ("raw CheXpert value of the asked finding by (subject, study): yes iff 1.0; "
                             "0.0, -1.0 and blank read no; identical on source and substitute"),
            "composite_target": ("No Finding question: yes iff any of the 13 real CheXpert columns is 1.0 "
                                 "for the study (answer_for_finding / _discordant_answer in "
                                 "modalens/datasets/mimic_cxr.py, called by scripts/derive_per_finding_manifest.py); "
                                 "the No Finding column itself never enters; asserted equal to the OR of the 13 "
                                 "finding-specific targets on every source and substitute study"),
            "bootstrap": ("percentile, patient-clustered (MIMIC subject id of the source image), one set of "
                          "sequential draws shared by every statistic; the draws of the cohort-sensitivity "
                          "and modality-cells records"),
            "swap_source_counts": t["swap_source_counts"],
            "findings": [slug for slug, _ in FINDINGS],
            "models": model_meta,
        },
        "headline": headline, "verdict": verdict,
        "counts": counts, "models": models, "cells_27b": cells_out,
        "reproduction_checks": checks,
    }
    metrics_dir = args.out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (metrics_dir / "tables.tex").write_text(latex_tables(summary))
    transitions_csv(metrics_dir / "transitions.csv", summary)
    finished = datetime.now(timezone.utc)

    print(headline)
    for m in MODELS:
        for cond in CONDITIONS:
            for qs in QSETS:
                b = models[m]["conditions"][cond][qs]
                s = b["stats"]
                print(f"{MODELS[m]['label']:12s} {cond:7s} {qs:6s} n={b['counts']['n_trials']:6d} "
                      f"conc {f3ci(s['concordant_micro_accuracy'])} bal {f3ci(s['concordant_balanced_accuracy'])} "
                      f"disc(asked) {f3ci(s['discordant_asked_label_micro_accuracy'])} "
                      f"disc-bal(asked) {f3ci(s['discordant_asked_label_balanced_accuracy'])} "
                      f"disc(coarse) {f3(s['discordant_coarse_flag_micro_accuracy']['point'])} "
                      f"flip {f3ci(s['flip_rate_all'])} changed {f3ci(s['flip_rate_changed_label'])} "
                      f"same {f3ci(s['flip_rate_same_label'])}")
                for g in GROUPS:
                    tr = b["transitions"][g]
                    print(f"    {g:8s} " + " ".join(f"{k}={tr[k]}" for k in TRANSITIONS)
                          + f" total={tr['total']} flips={tr['n_flips']}")
    for cell in CELL_NAMES:
        c = cells_out["cells"][cell]
        print(f"cell {cell:14s} " + " ".join(f"{agg} {f3ci(c[agg]['balanced_accuracy'])}"
                                             for agg in ("pooled_all14", "pooled_real13", "macro_all14", "macro_real13")))
    for agg in ("pooled_all14", "pooled_real13", "macro_all14", "macro_real13"):
        print(f"interaction {agg:13s} {f3ci(dc[agg]['interaction'])}")
    print(f"wrote {metrics_dir}/summary.json, tables.tex and transitions.csv")
    if args.write_record:
        write_record(args.out_dir, args, summary, inputs, model_meta["27b"], started, finished)


if __name__ == "__main__":
    main()

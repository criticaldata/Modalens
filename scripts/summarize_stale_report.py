#!/usr/bin/env python3
"""Stale-report analysis of the MIMIC-CXR image-swap pairs (CPU only, no model calls).

In the discordant condition with the report present, MedGemma sees the SOURCE report and
the SUBSTITUTE image. Every same-patient substitute is another study of the same person,
so the pair has a chronology: when the substitute is the LATER study the report is stale
relative to the image; when it is EARLIER the report is from the future. This script asks
whether the model follows the report or the image on the pairs where the two genuinely
disagree on the asked finding, and whether that depends on the time gap and its direction.

Inputs are existing per-case outputs, nothing is re-run:

* report present, image first: ``store_image_first.npz`` from the full-cohort modality-order
  record. ``concordant``/``discordant`` are ``(n_cases, n_layers, 2)`` logit-lens readouts
  over ``answer_labels == [yes, no]``; the answer is the FINAL layer argmax, the same rule
  as ``modalens.trajectory.final_answer``.
* report absent (image + question only): ``arm_image_question_{concordant,discordant}.json``
  from the cell D record, forced-choice argmax per case.
* the substitute's own label for the asked finding comes from the per-finding manifests
  ``mimic_test_<finding>.csv`` (``answer`` column, keyed by ``image_id``), which score the
  finding against the image's FULL positive set. Every manifest asks one question for every
  image, so manifests are matched to pairs by QUESTION TEXT, not by the pair's ``label``
  field (which is the compound positive set, e.g. ``Cardiomegaly|Support Devices``). The
  pair file's ``discordant_answer`` is kept only to report how often the two disagree.
  The ``No Finding`` manifest asks "any acute cardiopulmonary finding?", so for that
  question ``yes`` means some finding is present; change-direction splits are therefore
  also reported with that question excluded.
* study times come from ``mimic-cxr-2.0.0-metadata.csv.gz`` (StudyDate + StudyTime), the
  same file ``modalens.datasets.mimic_cxr`` reads, restricted to the cohort's subjects.

Readouts are matched to pairs by ``case_id`` (never by array position), and the script
refuses to run if any pair is missing from any input.

All CIs are patient-clustered percentile bootstraps (resample patients with replacement),
one shared draw set across every statistic. The logistic regression is fitted by IRLS in
numpy with a patient-clustered sandwich covariance; its bootstrap CIs use the same draws.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
LABELS_DIR = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels")
IMG_RE = re.compile(r"/p(\d+)/s(\d+)/([0-9a-f-]+)\.jpg$")
GAP_BINS = [("lt7d", 0.0, 7.0), ("7to30d", 7.0, 30.0), ("30to365d", 30.0, 365.0), ("gt365d", 365.0, math.inf)]

csv.field_size_limit(1 << 24)


def parse_image(path: str) -> tuple[str, str, str]:
    m = IMG_RE.search(path)
    if not m:
        raise ValueError(f"cannot parse subject/study/dicom from {path!r}")
    return m.group(1), m.group(2), m.group(3)


def study_datetime(row: dict) -> datetime:
    d = row["StudyDate"]
    t = row["StudyTime"].split(".")[0].zfill(6)
    return datetime.strptime(d + t, "%Y%m%d%H%M%S")


def gap_bin(abs_gap: float) -> str:
    for name, lo, hi in GAP_BINS:
        if lo <= abs_gap < hi:
            return name
    raise ValueError(abs_gap)


# ----------------------------------------------------------------------------- loading


def load_pairs(path: Path) -> list[dict]:
    pairs = json.load(open(path))
    ids = [p["case_id"] for p in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError("case_id is not unique in the pair file")
    return pairs


def load_study_times(labels_dir: Path, subjects: set[str]) -> dict[str, datetime]:
    """dicom_id -> study datetime, for the cohort's subjects only (single pass, no walk)."""
    out = {}
    with gzip.open(labels_dir / "mimic-cxr-2.0.0-metadata.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["subject_id"] in subjects:
                out[r["dicom_id"]] = study_datetime(r)
    return out


def load_finding_manifests(manifest_dir: Path, split: str) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """question -> {image_id -> answer} and question -> finding from the per-finding manifests.

    Each ``mimic_<split>_<finding>.csv`` carries one non-empty question (blank on the rows
    that are unlabelled for that finding), so the question text identifies the finding."""
    tables, finding_of = {}, {}
    for path in sorted(manifest_dir.glob(f"mimic_{split}_*.csv")):
        table, questions, findings = {}, set(), set()
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                table[r["image_id"]] = r["answer"]
                if r["question"]:
                    questions.add(r["question"])
        if len(questions) != 1:
            raise ValueError(f"{path.name}: expected exactly one question, found {sorted(questions)}")
        q = questions.pop()
        finding = path.stem[len(f"mimic_{split}_"):]
        if q in tables:
            raise ValueError(f"question {q!r} appears in two manifests")
        tables[q] = table
        finding_of[q] = finding
    return tables, finding_of


def load_store(path: Path) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    labels = [str(x) for x in z["answer_labels"]]
    if labels != ["yes", "no"]:
        raise ValueError(f"unexpected answer_labels {labels}")
    ids = [str(x) for x in z["case_ids"]]
    idx = {cid: i for i, cid in enumerate(ids)}
    if len(idx) != len(ids):
        raise ValueError("duplicate case_ids in store")
    conc = z["concordant"][:, -1, :].argmax(axis=1)  # 0 = yes, 1 = no, FINAL layer
    disc = z["discordant"][:, -1, :].argmax(axis=1)
    return idx, np.where(conc == 0, "yes", "no"), np.where(disc == 0, "yes", "no")


def load_absent(path: Path) -> dict[str, str]:
    d = json.load(open(path))
    out = {r["case_id"]: r["image_only"] for r in d["per_case"]}
    if len(out) != len(d["per_case"]):
        raise ValueError(f"duplicate case_ids in {path}")
    return out


# ----------------------------------------------------------------------------- statistics


def boot_draws(patients: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """Per-draw case weights from resampling patients with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(patients, return_inverse=True)
    n_pat = len(uniq)
    draws = []
    for _ in range(n_boot):
        picks = rng.integers(0, n_pat, size=n_pat)
        counts = np.bincount(picks, minlength=n_pat)
        draws.append(counts[inv].astype(float))
    return draws


def diff_ci(y: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, draws: list[np.ndarray]) -> dict:
    """Rate on mask_a minus rate on mask_b, same patient draws for both terms."""
    if mask_a.sum() == 0 or mask_b.sum() == 0:
        return {"n_a": int(mask_a.sum()), "n_b": int(mask_b.sum()), "difference": None, "ci95": [None, None]}
    est = float(y[mask_a].mean() - y[mask_b].mean())
    vals = []
    for w in draws:
        wa, wb = w * mask_a, w * mask_b
        if wa.sum() > 0 and wb.sum() > 0:
            vals.append(float((wa * y).sum() / wa.sum() - (wb * y).sum() / wb.sum()))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"n_a": int(mask_a.sum()), "n_b": int(mask_b.sum()), "difference": est, "ci95": [float(lo), float(hi)]}


def rate_ci(y: np.ndarray, mask: np.ndarray, draws: list[np.ndarray]) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "rate": None, "ci95": [None, None]}
    rate = float(y[mask].mean())
    vals = []
    for w in draws:
        wm = w * mask
        tot = wm.sum()
        if tot > 0:
            vals.append(float((wm * y).sum() / tot))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"n": n, "rate": rate, "ci95": [float(lo), float(hi)]}


def fit_logit(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, max_iter: int = 100) -> np.ndarray | None:
    n, k = X.shape
    if w is None:
        w = np.ones(n)
    beta = np.zeros(k)
    for _ in range(max_iter):
        eta = X @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        W = w * p * (1 - p)
        H = X.T @ (X * W[:, None])
        g = X.T @ (w * (y - p))
        try:
            step = np.linalg.solve(H + 1e-9 * np.eye(k), g)
        except np.linalg.LinAlgError:
            return None
        beta = beta + step
        if np.max(np.abs(step)) < 1e-9:
            break
    return beta


def cluster_cov(X: np.ndarray, y: np.ndarray, beta: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    p = 1.0 / (1.0 + np.exp(-(X @ beta)))
    H = X.T @ (X * (p * (1 - p))[:, None])
    Hinv = np.linalg.inv(H)
    score = X * (y - p)[:, None]
    uniq, inv = np.unique(clusters, return_inverse=True)
    S = np.zeros((len(uniq), X.shape[1]))
    np.add.at(S, inv, score)
    meat = S.T @ S
    G = len(uniq)
    adj = G / (G - 1)
    return adj * Hinv @ meat @ Hinv


# ----------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=WORK / "pairs" / "mimic_test.json")
    ap.add_argument("--manifest-dir", type=Path, default=WORK / "manifests")
    ap.add_argument("--split", default="test")
    ap.add_argument("--labels-dir", type=Path, default=LABELS_DIR)
    ap.add_argument("--store", type=Path, required=True, help="store_image_first.npz (report present)")
    ap.add_argument("--absent-concordant", type=Path, required=True, help="cell D arm_image_question_concordant.json")
    ap.add_argument("--absent-discordant", type=Path, required=True, help="cell D arm_image_question_discordant.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="writes <out-dir>/metrics/summary.json and per_case.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pairs = load_pairs(args.pairs)
    manifests, finding_of = load_finding_manifests(args.manifest_dir, args.split)
    missing_q = {p["question"] for p in pairs} - set(manifests)
    if missing_q:
        raise KeyError(f"no per-finding manifest asks {sorted(missing_q)}")
    subjects = set()
    for p in pairs:
        subjects.add(parse_image(p["concordant_image_id"])[0])
        subjects.add(parse_image(p["discordant_image_id"])[0])
    times = load_study_times(args.labels_dir, subjects)
    store_idx, present_conc, present_disc = load_store(args.store)
    absent_conc = load_absent(args.absent_concordant)
    absent_disc = load_absent(args.absent_discordant)

    rows = []
    n_missing_time = 0
    for p in pairs:
        cid = p["case_id"]
        for name, table in (("store", store_idx), ("absent_concordant", absent_conc), ("absent_discordant", absent_disc)):
            if cid not in table:
                raise KeyError(f"{cid} missing from {name}")
        s_subj, s_study, s_dicom = parse_image(p["concordant_image_id"])
        d_subj, d_study, d_dicom = parse_image(p["discordant_image_id"])
        same_patient = s_subj == d_subj
        if p["swap_source"] == "same_patient" and not same_patient:
            raise ValueError(f"{cid}: swap_source says same_patient but subjects differ")
        table = manifests[p["question"]]
        # manifests key by full image path
        src_label = table.get(p["concordant_image_id"], "")
        sub_label = table.get(p["discordant_image_id"], "")
        if src_label != p["answer"]:
            raise ValueError(f"{cid}: manifest source label {src_label!r} != pair answer {p['answer']!r}")
        gap = None
        if same_patient:
            if s_dicom in times and d_dicom in times:
                gap = (times[d_dicom] - times[s_dicom]).total_seconds() / 86400.0
            else:
                n_missing_time += 1
        i = store_idx[cid]
        rows.append({
            "case_id": cid,
            "subject_id": s_subj,
            "source_study_id": s_study,
            "substitute_study_id": d_study,
            "finding": finding_of[p["question"]],
            "positive_set_source": p["label"],
            "swap_source": p["swap_source"],
            "same_patient": int(same_patient),
            "report_label": p["answer"],
            "substitute_label_manifest": sub_label,
            "substitute_label_pairfile": p["discordant_answer"],
            "signed_gap_days": gap,
            "readout_present_concordant": str(present_conc[i]),
            "readout_present_discordant": str(present_disc[i]),
            "readout_absent_concordant": absent_conc[cid],
            "readout_absent_discordant": absent_disc[cid],
        })

    # ---- cohort restriction
    n_pairs = len(rows)
    n_same = sum(r["same_patient"] for r in rows)
    n_sub_unlabelled = sum(1 for r in rows if r["same_patient"] and r["substitute_label_manifest"] == "")
    n_manifest_vs_pairfile_differ = sum(
        1 for r in rows if r["substitute_label_manifest"] != r["substitute_label_pairfile"])
    n_manifest_vs_pairfile_differ_labelled = sum(
        1 for r in rows if r["substitute_label_manifest"] and r["substitute_label_manifest"] != r["substitute_label_pairfile"])
    n_same_labelled = sum(1 for r in rows if r["same_patient"] and r["substitute_label_manifest"] != "")
    for r in rows:
        ok = (r["same_patient"] == 1 and r["substitute_label_manifest"] in ("yes", "no")
              and r["substitute_label_manifest"] != r["report_label"] and r["signed_gap_days"] is not None
              and r["signed_gap_days"] != 0.0)
        r["in_analysis"] = int(ok)
        if not ok:
            r.update({"abs_gap_days": None, "gap_bin": "", "substitute_later": None, "change_direction": "",
                      "report_following_present": None, "image_following_present": None,
                      "image_following_absent": None, "report_following_absent": None})
            continue
        g = r["signed_gap_days"]
        r["abs_gap_days"] = abs(g)
        r["gap_bin"] = gap_bin(abs(g))
        r["substitute_later"] = int(g > 0)
        later_label = r["substitute_label_manifest"] if g > 0 else r["report_label"]
        r["change_direction"] = "appears" if later_label == "yes" else "disappears"
        r["report_following_present"] = int(r["readout_present_discordant"] == r["report_label"])
        r["image_following_present"] = int(r["readout_present_discordant"] == r["substitute_label_manifest"])
        r["report_following_absent"] = int(r["readout_absent_discordant"] == r["report_label"])
        r["image_following_absent"] = int(r["readout_absent_discordant"] == r["substitute_label_manifest"])

    A = [r for r in rows if r["in_analysis"]]
    n_analysis = len(A)
    patients = np.array([r["subject_id"] for r in A])
    n_patients_analysis = len(set(patients))
    draws = boot_draws(patients, args.n_boot, args.seed)

    def arr(key):
        return np.array([r[key] for r in A])

    rf_p = arr("report_following_present").astype(float)
    if_p = arr("image_following_present").astype(float)
    rf_a = arr("report_following_absent").astype(float)
    if_a = arr("image_following_absent").astype(float)
    later = arr("substitute_later").astype(bool)
    gbin = arr("gap_bin")
    change = arr("change_direction")
    abs_gap = arr("abs_gap_days").astype(float)
    is_nf = arr("finding") == "no_finding"
    all_mask = np.ones(n_analysis, dtype=bool)

    def strata(y):
        out = {"overall": rate_ci(y, all_mask, draws),
               "substitute_later": rate_ci(y, later, draws),
               "substitute_earlier": rate_ci(y, ~later, draws),
               "later_minus_earlier": diff_ci(y, later, ~later, draws),
               "later_minus_earlier_excl_no_finding": diff_ci(y, later & ~is_nf, ~later & ~is_nf, draws),
               "by_gap_bin": {b: rate_ci(y, gbin == b, draws) for b, _, _ in GAP_BINS},
               "by_gap_bin_later": {b: rate_ci(y, (gbin == b) & later, draws) for b, _, _ in GAP_BINS},
               "by_gap_bin_earlier": {b: rate_ci(y, (gbin == b) & ~later, draws) for b, _, _ in GAP_BINS},
               "by_change_direction": {c: rate_ci(y, change == c, draws) for c in ("appears", "disappears")},
               "by_change_direction_excl_no_finding": {
                   c: rate_ci(y, (change == c) & ~is_nf, draws) for c in ("appears", "disappears")},
               "by_change_direction_x_substitute": {
                   f"{c}_substitute_{'later' if L else 'earlier'}": rate_ci(y, (change == c) & (later == L), draws)
                   for c in ("appears", "disappears") for L in (True, False)}}
        return out

    # paired difference present minus absent in image-following, same draws
    diff = if_p - if_a
    paired = {"overall": rate_ci(diff, all_mask, draws),
              "substitute_later": rate_ci(diff, later, draws),
              "substitute_earlier": rate_ci(diff, ~later, draws),
              "by_change_direction": {c: rate_ci(diff, change == c, draws) for c in ("appears", "disappears")}}

    # ---- logistic regression, stacked: one row per pair per condition
    log_gap = np.log(abs_gap)
    X1 = np.column_stack([np.ones(n_analysis), log_gap, later.astype(float), np.ones(n_analysis)])
    X0 = np.column_stack([np.ones(n_analysis), log_gap, later.astype(float), np.zeros(n_analysis)])
    X = np.vstack([X1, X0])
    y = np.concatenate([if_p, if_a])
    clusters = np.concatenate([patients, patients])
    names = ["intercept", "log_gap_days", "substitute_later", "report_present"]
    beta = fit_logit(X, y)
    cov = cluster_cov(X, y, beta, clusters)
    se = np.sqrt(np.diag(cov))
    boot_betas = []
    for w in draws:
        b = fit_logit(X, y, np.concatenate([w, w]))
        if b is not None and np.all(np.isfinite(b)):
            boot_betas.append(b)
    boot_betas = np.array(boot_betas)
    logit = {"n_rows": int(len(y)), "n_pairs": n_analysis, "n_clusters": n_patients_analysis,
             "outcome": "image_following", "covariates": names, "coef": {}, "n_boot_fits": int(len(boot_betas))}
    for j, nm in enumerate(names):
        lo, hi = np.percentile(boot_betas[:, j], [2.5, 97.5])
        logit["coef"][nm] = {
            "estimate": float(beta[j]), "odds_ratio": float(np.exp(beta[j])),
            "se_cluster_robust": float(se[j]),
            "ci95_wald_cluster": [float(beta[j] - 1.96 * se[j]), float(beta[j] + 1.96 * se[j])],
            "ci95_boot_patient": [float(lo), float(hi)],
            "odds_ratio_ci95_boot": [float(np.exp(lo)), float(np.exp(hi))]}
    # report-present-only model, to read the gap slope where the report can be followed
    beta_p = fit_logit(X1[:, :3], if_p)
    cov_p = cluster_cov(X1[:, :3], if_p, beta_p, patients)
    se_p = np.sqrt(np.diag(cov_p))
    bb = np.array([b for b in (fit_logit(X1[:, :3], if_p, w) for w in draws) if b is not None])
    logit_present_only = {"n_rows": n_analysis, "covariates": names[:3], "coef": {}}
    for j, nm in enumerate(names[:3]):
        lo, hi = np.percentile(bb[:, j], [2.5, 97.5])
        logit_present_only["coef"][nm] = {
            "estimate": float(beta_p[j]), "odds_ratio": float(np.exp(beta_p[j])),
            "se_cluster_robust": float(se_p[j]),
            "ci95_wald_cluster": [float(beta_p[j] - 1.96 * se_p[j]), float(beta_p[j] + 1.96 * se_p[j])],
            "ci95_boot_patient": [float(lo), float(hi)]}

    counts = {
        "n_pairs": n_pairs,
        "n_flips_present_full_cohort": int(sum(r["readout_present_concordant"] != r["readout_present_discordant"] for r in rows)),
        "n_flips_absent_full_cohort": int(sum(r["readout_absent_concordant"] != r["readout_absent_discordant"] for r in rows)),
        "n_same_patient": n_same,
        "n_different_patient": n_pairs - n_same,
        "n_same_patient_substitute_unlabelled_for_finding": n_sub_unlabelled,
        "n_same_patient_substitute_labelled": n_same_labelled,
        "n_same_patient_label_equal": sum(1 for r in rows if r["same_patient"] and r["substitute_label_manifest"] == r["report_label"]),
        "n_same_patient_missing_study_time": n_missing_time,
        "n_analysis": n_analysis,
        "n_patients_analysis": n_patients_analysis,
        "n_patients_cohort": len({r["subject_id"] for r in rows}),
        "n_manifest_vs_pairfile_substitute_label_differ": n_manifest_vs_pairfile_differ,
        "n_manifest_vs_pairfile_substitute_label_differ_excluding_unlabelled": n_manifest_vs_pairfile_differ_labelled,
        "n_substitute_later": int(later.sum()),
        "n_substitute_earlier": int((~later).sum()),
        "by_gap_bin": {b: int((gbin == b).sum()) for b, _, _ in GAP_BINS},
        "by_change_direction": {c: int((change == c).sum()) for c in ("appears", "disappears")},
        "by_change_direction_excl_no_finding": {c: int(((change == c) & ~is_nf).sum()) for c in ("appears", "disappears")},
        "n_no_finding_question": int(is_nf.sum()),
        "by_change_direction_x_substitute": {
            f"{c}_substitute_{'later' if L else 'earlier'}": int(((change == c) & (later == L)).sum())
            for c in ("appears", "disappears") for L in (True, False)},
        "by_finding": dict(sorted(Counter(r["finding"] for r in A).items())),
        "report_label_yes": int(sum(1 for r in A if r["report_label"] == "yes")),
        "report_label_no": int(sum(1 for r in A if r["report_label"] == "no")),
        "abs_gap_days_median": float(np.median(abs_gap)),
    }
    # reference: concordant readouts on the analysis pairs (report and image agree there)
    conc_present = np.array([r["readout_present_concordant"] == r["report_label"] for r in A], dtype=float)
    conc_absent = np.array([r["readout_absent_concordant"] == r["report_label"] for r in A], dtype=float)
    reference = {"concordant_present_agrees_with_source_label": rate_ci(conc_present, all_mask, draws),
                 "concordant_absent_agrees_with_source_label": rate_ci(conc_absent, all_mask, draws),
                 "present_discordant_readout_yes_share": rate_ci(np.array([r["readout_present_discordant"] == "yes" for r in A], dtype=float), all_mask, draws),
                 "absent_discordant_readout_yes_share": rate_ci(np.array([r["readout_absent_discordant"] == "yes" for r in A], dtype=float), all_mask, draws)}

    summary = {
        "analysis": "stale-report: does MedGemma-27B follow a report that is stale (substitute later) or from the future (substitute earlier) relative to the image it sees",
        "restriction": "same-patient pairs whose asked-finding label differs between source and substitute (per-finding manifest label), with a non-zero signed study-time gap",
        "readout_rule": "report present: final-layer argmax over [yes, no] of store_image_first.npz, matched to pairs by case_id; report absent: cell D forced-choice answer, matched by case_id",
        "gap_definition": "signed_gap_days = substitute study datetime minus source study datetime (StudyDate + StudyTime from mimic-cxr-2.0.0-metadata); substitute_later = gap > 0",
        "change_direction": "appears = the finding is absent in the chronologically earlier study and present in the later one; disappears = the reverse",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "counts": counts,
        "report_present": {"report_following": strata(rf_p), "image_following": strata(if_p)},
        "report_absent": {"report_following": strata(rf_a), "image_following": strata(if_a)},
        "paired_difference_image_following_present_minus_absent": paired,
        "logistic_regression_stacked": logit,
        "logistic_regression_present_only": logit_present_only,
        "reference": reference,
    }
    out = args.out_dir / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    fields = ["case_id", "subject_id", "source_study_id", "substitute_study_id", "finding", "positive_set_source", "swap_source", "same_patient",
              "in_analysis", "report_label", "substitute_label_manifest", "substitute_label_pairfile", "signed_gap_days",
              "abs_gap_days", "gap_bin", "substitute_later", "change_direction", "readout_present_concordant",
              "readout_present_discordant", "readout_absent_concordant", "readout_absent_discordant",
              "report_following_present", "image_following_present", "report_following_absent", "image_following_absent"]
    with open(out / "per_case.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    print(json.dumps({"counts": counts,
                      "report_following_present_overall": summary["report_present"]["report_following"]["overall"],
                      "image_following_absent_overall": summary["report_absent"]["image_following"]["overall"]}, indent=1))


if __name__ == "__main__":
    main()

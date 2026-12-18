#!/usr/bin/env python3
"""Re-run the MIMIC-CXR image-swap analysis on classifier-confirmed finding changes.

SURROGATE, NOT A HUMAN READING. The paper's label-changed split rests on report-derived
CheXpert labels: the report describes the study, not necessarily the one image the model was
shown. A human reader study on the exact images is running in parallel; this script stands
in for it with a chest X-ray classifier that never read a MIMIC-CXR report
(``scripts/run_classifier_labels.py``, torchxrayvision DenseNet-121 trained on CheXpert
only). Every number here is a classifier's opinion of the image and must be labelled as such
wherever it is quoted.

Inputs. The per-image scores ``metrics/classifier_probs.csv`` (DICOM id and scores, the
``<pathology>`` columns already re-scaled so the weights' operating point is 0.5), the
cached MedGemma-27B output-layer readouts with the report present
(``$WORK/stores/perfinding_<finding>_test_n3199_27b.npz``) and absent
(``$WORK/all14-no-report/<finding>.npz``), the pairs file and the per-finding manifests.

Mapping, classifier output to the 14 CheXpert findings::

    atelectasis -> Atelectasis        cardiomegaly -> Cardiomegaly
    consolidation -> Consolidation    edema -> Edema
    pleural_effusion -> Effusion      pneumonia -> Pneumonia
    pneumothorax -> Pneumothorax      lung_lesion -> Lung Lesion
    fracture -> Fracture              lung_opacity -> Lung Opacity
    enlarged_cardiomediastinum -> Enlarged Cardiomediastinum
    no_finding -> derived: the question asked is "any acute cardiopulmonary finding?"
                  (yes = at least one finding), so its score is the MAX over the 11
                  outputs above, oriented with that question
    pleural_other, support_devices -> no classifier output, every trial unlabelled

Confident-label rule, fixed before any flip was looked at: a score at or above 0.5 is
"present", below 0.5 "absent"; a score within 0.1 of the operating point (0.4 <= s <= 0.6)
is "uncertain" and the trial is excluded. For the derived any-finding score the same rule
means "some finding" is confidently present when at least one of the 11 outputs is above
0.6 and confidently absent only when every one of them is below 0.4.

Per (pair, finding) trial the two images carry their own classifier label. Trials where
both are confident split into classifier-confirmed CHANGED (labels differ) and
classifier-confirmed UNCHANGED (labels equal). The doubly-confirmed subset further requires
the classifier label to equal the report-derived label on both images (uncertain and
absent CheXpert labels read as negative, the paper's convention).

On each subset, in both conditions (report present, report absent): the hard-argmax flip
rate, the share of substitute-image readouts agreeing with the substitute image's
classifier label, the same for the source image, the changed-minus-unchanged flip
difference, and the paired report-presence difference (absent minus present on the same
trials). Every interval is a percentile bootstrap over SOURCE PATIENTS (the MIMIC subject
directory of the source image, 293 patients), 2,000 draws, seed 0, all statistics of one
population on the same draws (``scripts/summarize_aligned_margin.py``).

Sanity check of the surrogate: AUROC of each classifier output against the report-derived
label on the 3,199 source images, patient-clustered interval, plus sensitivity,
specificity and the uncertain fraction at the fixed rule.

Sensitivity block (``raw_sigmoid_rule``): the same rule applied to the un-scaled sigmoid
(the ``raw_<pathology>`` columns, the model's other native operating point, 0.5 on the
probability scale). It was added after the score distribution of the primary rule was seen
(the CheXpert-fitted operating points call most of these ICU-weighted images present) and
before any flip rate under it was computed; AUROC is identical under both, only the
confirmed subsets move. The op_norm rule remains the primary.

CPU only. Usage::

    python scripts/summarize_classifier_labels.py --out-dir results/mimic-cxr/<staging> --write-record
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
FINDINGS = [
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax",
    "support_devices", "no_finding",
]
MAPPING = {
    "atelectasis": "Atelectasis", "cardiomegaly": "Cardiomegaly",
    "consolidation": "Consolidation", "edema": "Edema",
    "enlarged_cardiomediastinum": "Enlarged Cardiomediastinum", "fracture": "Fracture",
    "lung_lesion": "Lung Lesion", "lung_opacity": "Lung Opacity",
    "pleural_effusion": "Effusion", "pneumonia": "Pneumonia", "pneumothorax": "Pneumothorax",
    "pleural_other": None, "support_devices": None, "no_finding": "derived",
}
DIRECT = [f for f in FINDINGS if MAPPING[f] not in (None, "derived")]
LABELLED = [f for f in FINDINGS if MAPPING[f] is not None]
OPERATING_POINT = 0.5
UNCERTAIN_HALF_WIDTH = 0.1
CONDITIONS = ("present", "absent")
_SUBJECT_RE = re.compile(r"/(p\d{7,})/")

STAT_NAMES = []
for _cond in CONDITIONS:
    STAT_NAMES += [f"flip_rate_changed_{_cond}", f"flip_rate_unchanged_{_cond}",
                   f"flip_diff_changed_minus_unchanged_{_cond}",
                   f"agree_substitute_clf_changed_{_cond}", f"agree_substitute_clf_unchanged_{_cond}",
                   f"agree_source_clf_changed_{_cond}", f"agree_source_clf_unchanged_{_cond}",
                   f"changed_orig_agrees_sub_agrees_{_cond}", f"changed_orig_agrees_sub_disagrees_{_cond}",
                   f"changed_orig_disagrees_sub_agrees_{_cond}", f"changed_orig_disagrees_sub_disagrees_{_cond}"]
STAT_NAMES += ["paired_flip_diff_absent_minus_present_changed",
               "paired_flip_diff_absent_minus_present_unchanged",
               "paired_agree_substitute_diff_absent_minus_present_changed",
               "paired_agree_substitute_diff_absent_minus_present_unchanged"]


# ----------------------------------------------------------------------------- helpers

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _f(x) -> float | None:
    x = float(x)
    return None if not np.isfinite(x) else x


def _patient_of(image_id: str, case_id: str) -> str:
    m = _SUBJECT_RE.search(image_id or "")
    return m.group(1) if m else case_id


def manifest_answers(slug: str, split: str) -> dict[str, str]:
    out: dict[str, str] = {}
    with (WORK / "manifests" / f"mimic_{split}_{slug}.csv").open() as fh:
        for r in csv.DictReader(fh):
            out[r["image_id"]] = (r.get("answer") or "").strip().lower()
    return out


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks with ties, 1-based (what scipy.stats.rankdata returns)."""
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    uniq, inv, counts = np.unique(sx, return_inverse=True, return_counts=True)
    first = np.cumsum(counts) - counts + 1
    avg = first + (counts - 1) / 2.0
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = avg[inv]
    return ranks


def auroc(scores: np.ndarray, positive: np.ndarray) -> float:
    n1 = int(positive.sum())
    n0 = positive.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rankdata(scores)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def patient_bootstrap(patients: np.ndarray, stat_fn, n_boot: int, seed: int,
                      alpha: float = 0.05):
    """Percentile bootstrap resampling patients with replacement, every trial of a drawn
    patient kept (``scripts/summarize_full_pool_cis.py:_patient_bootstrap_ci``)."""
    uniq, inverse = np.unique(patients, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(uniq.size + 1))
    by_patient = [order[bounds[k]:bounds[k + 1]] for k in range(uniq.size)]
    point = np.asarray(stat_fn(np.arange(patients.size)), dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, point.size))
    for b in range(n_boot):
        pick = rng.integers(0, uniq.size, size=uniq.size)
        boots[b] = stat_fn(np.concatenate([by_patient[k] for k in pick]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN column: an empty subset
        lo = np.nanquantile(boots, alpha / 2, axis=0)
        hi = np.nanquantile(boots, 1 - alpha / 2, axis=0)
    return point, lo, hi, int(uniq.size)


def interval(point, lo, hi) -> dict:
    return {"point": _f(point), "low": _f(lo), "high": _f(hi)}


# ----------------------------------------------------------------------------- loading

def load_scores(probs_path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    """(op_norm scores, raw sigmoid scores, column names), each dict keyed by DICOM id."""
    with probs_path.open() as fh:
        reader = csv.DictReader(fh)
        cols = [c for c in reader.fieldnames if c != "dicom_id" and not c.startswith("raw_")]
        missing = [MAPPING[f] for f in DIRECT if MAPPING[f] not in cols]
        if missing:
            raise SystemExit(f"classifier outputs missing for {missing}")
        has_raw = all(f"raw_{c}" in reader.fieldnames for c in cols)
        opn, raw = {}, {}
        for r in reader:
            opn[r["dicom_id"]] = np.asarray([float(r[c]) for c in cols])
            if has_raw:
                raw[r["dicom_id"]] = np.asarray([float(r[f"raw_{c}"]) for c in cols])
    return opn, raw, cols


def finding_score(scores: dict[str, np.ndarray], cols: list[str], slug: str, dicom: str) -> float:
    target = MAPPING[slug]
    if target is None:
        return float("nan")
    s = scores[dicom]
    if target == "derived":  # the no_finding slug asks for ANY acute finding: max output
        return float(max(s[cols.index(MAPPING[f])] for f in DIRECT))
    return float(s[cols.index(target)])


def load_trials(split: str, model: str, limit: int, scores: dict, raw: dict, cols: list[str]):
    pairs_all = json.loads((WORK / "pairs" / f"mimic_{split}.json").read_text())
    if len(pairs_all) != limit:
        raise SystemExit(f"expected {limit} pairs, found {len(pairs_all)}")
    t: dict[str, list] = {k: [] for k in (
        "finding", "pair", "patient", "y_c_rep", "y_d_rep", "blank_sub", "s_c", "s_d",
        "s_c_raw", "s_d_raw", "pc_present", "pd_present", "pc_absent", "pd_absent", "m_c_present", "m_d_present",
        "m_c_absent", "m_d_absent", "dicom_c", "dicom_d")}
    inputs = [WORK / "pairs" / f"mimic_{split}.json"]
    for k, slug in enumerate(FINDINGS):
        store_p = WORK / "stores" / f"perfinding_{slug}_{split}_n{limit}_{model}.npz"
        absent_p = WORK / "all14-no-report" / f"{slug}.npz"
        pairs_p = WORK / "pairs" / f"mimic_{split}_{slug}.json"
        manifest_p = WORK / "manifests" / f"mimic_{split}_{slug}.csv"
        inputs += [store_p, absent_p, pairs_p, manifest_p]
        store = np.load(store_p, allow_pickle=True)
        absent = np.load(absent_p, allow_pickle=True)
        ids = [str(c) for c in store["case_ids"]]
        if ids != [str(c) for c in absent["case_ids"]]:
            raise SystemExit(f"{slug}: report-absent store order differs from the headline store")
        rows = json.loads(pairs_p.read_text())
        if [r["case_id"] for r in rows] != ids or ids != [q["case_id"] for q in pairs_all]:
            raise SystemExit(f"{slug}: pairs order differs from the stores")
        labels = [str(a) for a in store["answer_labels"]]
        if [str(a) for a in absent["answer_labels"]] != labels:
            raise SystemExit(f"{slug}: answer label order differs between stores")
        i_yes, i_no = labels.index("yes"), labels.index("no")
        gold = manifest_answers(slug, split)
        for cond, st in (("present", store), ("absent", absent)):
            oc = st["concordant"][:, -1, :].astype(np.float64)
            od = st["discordant"][:, -1, :].astype(np.float64)
            t[f"pc_{cond}"].append(oc.argmax(-1) == i_yes)
            t[f"pd_{cond}"].append(od.argmax(-1) == i_yes)
            t[f"m_c_{cond}"].append(oc[:, i_yes] - oc[:, i_no])
            t[f"m_d_{cond}"].append(od[:, i_yes] - od[:, i_no])
        for i, rec in enumerate(rows):
            con = str(rec.get("answer", "")).strip().lower()
            if con not in ("yes", "no"):
                raise SystemExit(f"{slug}: case {ids[i]} has no concordant answer")
            if gold.get(rec["concordant_image_id"], con) != con:
                raise SystemExit(f"{slug}: pairs answer disagrees with manifest for {ids[i]}")
            sub = gold.get(rec["discordant_image_id"])
            if sub is None:
                raise SystemExit(f"{slug}: substitute {rec['discordant_image_id']} not in manifest")
            dc, dd = Path(rec["concordant_image_id"]).stem, Path(rec["discordant_image_id"]).stem
            if dc not in scores or dd not in scores:
                raise SystemExit(f"{slug}: classifier scores missing for {dc} or {dd}")
            t["finding"].append(k)
            t["pair"].append(i)
            t["patient"].append(_patient_of(rec["concordant_image_id"], ids[i]))
            t["y_c_rep"].append(con == "yes")
            t["y_d_rep"].append(sub == "yes")
            t["blank_sub"].append(sub == "")
            t["s_c"].append(finding_score(scores, cols, slug, dc))
            t["s_d"].append(finding_score(scores, cols, slug, dd))
            t["s_c_raw"].append(finding_score(raw, cols, slug, dc) if raw else float("nan"))
            t["s_d_raw"].append(finding_score(raw, cols, slug, dd) if raw else float("nan"))
            t["dicom_c"].append(dc)
            t["dicom_d"].append(dd)
    out = {k: (np.concatenate(v) if isinstance(v[0], np.ndarray) else np.asarray(v))
           for k, v in t.items()}
    return out, inputs


def label_and_confidence(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The fixed rule: present at or above the operating point, uncertain within 0.1 of it,
    NaN (no classifier output) never confident."""
    with np.errstate(invalid="ignore"):
        present = s >= OPERATING_POINT
        confident = np.abs(s - OPERATING_POINT) > UNCERTAIN_HALF_WIDTH
    confident &= np.isfinite(s)
    return present, confident


# ----------------------------------------------------------------------------- statistics

def _stats(t: dict, sel: np.ndarray) -> np.ndarray:
    changed = t["changed"][sel]
    same = ~changed
    n_ch, n_same = max(int(changed.sum()), 1), max(int(same.sum()), 1)
    lab_c, lab_d = t["lab_c"][sel], t["lab_d"][sel]
    out = []
    flips, agrees = {}, {}
    for cond in CONDITIONS:
        pc, pd = t[f"pc_{cond}"][sel], t[f"pd_{cond}"][sel]
        flip = pc != pd
        agree_d = pd == lab_d
        agree_c = pc == lab_c
        flips[cond], agrees[cond] = flip, agree_d
        f_ch = flip[changed].mean() if changed.any() else np.nan
        f_same = flip[same].mean() if same.any() else np.nan
        out += [f_ch, f_same, f_ch - f_same,
                agree_d[changed].mean() if changed.any() else np.nan,
                agree_d[same].mean() if same.any() else np.nan,
                agree_c[changed].mean() if changed.any() else np.nan,
                agree_c[same].mean() if same.any() else np.nan,
                (agree_c[changed] & agree_d[changed]).sum() / n_ch,
                (agree_c[changed] & ~agree_d[changed]).sum() / n_ch,
                (~agree_c[changed] & agree_d[changed]).sum() / n_ch,
                (~agree_c[changed] & ~agree_d[changed]).sum() / n_ch]
    for arr in (flips, agrees):
        d = arr["absent"].astype(np.float64) - arr["present"].astype(np.float64)
        out += [d[changed].mean() if changed.any() else np.nan,
                d[same].mean() if same.any() else np.nan]
    return np.asarray(out, dtype=np.float64)


def subset_counts(t: dict, mask: np.ndarray) -> dict:
    changed, lab_c = t["changed"][mask], t["lab_c"][mask]
    rep_changed = t["rep_changed"][mask]
    c = {
        "n_trials": int(mask.sum()),
        "n_pairs": int(np.unique(t["pair"][mask]).size),
        "n_patients": int(np.unique(t["patient"][mask]).size),
        "n_findings": int(np.unique(t["finding"][mask]).size),
        "n_changed": int(changed.sum()),
        "n_unchanged": int((~changed).sum()),
        "n_changed_absent_to_present": int((changed & ~lab_c).sum()),
        "n_changed_present_to_absent": int((changed & lab_c).sum()),
        "n_unchanged_both_present": int((~changed & lab_c).sum()),
        "n_unchanged_both_absent": int((~changed & ~lab_c).sum()),
        "n_changed_and_report_changed": int((changed & rep_changed).sum()),
        "n_changed_and_report_same": int((changed & ~rep_changed).sum()),
        "n_unchanged_and_report_changed": int((~changed & rep_changed).sum()),
        "n_unchanged_and_report_same": int((~changed & ~rep_changed).sum()),
    }
    for cond in CONDITIONS:
        flip = t[f"pc_{cond}"][mask] != t[f"pd_{cond}"][mask]
        c[f"n_flips_changed_{cond}"] = int((flip & changed).sum())
        c[f"n_flips_unchanged_{cond}"] = int((flip & ~changed).sum())
    return c


def analyse_population(t: dict, mask: np.ndarray, n_boot: int, seed: int) -> dict:
    sub = {k: v[mask] for k, v in t.items()}
    point, lo, hi, n_pat = patient_bootstrap(sub["patient"], lambda s: _stats(sub, s), n_boot, seed)
    return {"counts": subset_counts(t, mask),
            "stats": {name: interval(point[k], lo[k], hi[k]) for k, name in enumerate(STAT_NAMES)},
            "n_patients_bootstrapped": n_pat}


def surrogate_check(t: dict, n_boot: int, seed: int, score_key: str = "s_c") -> dict:
    """AUROC and fixed-rule operating characteristics of each classifier output against the
    report-derived label on the 3,199 source images."""
    out = {}
    for k, slug in enumerate(FINDINGS):
        m = t["finding"] == k
        s, y, pat = t[score_key][m], t["y_c_rep"][m], t["patient"][m]
        entry = {"finding": slug, "classifier_output": MAPPING[slug],
                 "n_images": int(m.sum()), "n_report_positive": int(y.sum()),
                 "n_report_negative": int((~y).sum())}
        if MAPPING[slug] is None:
            entry.update({"auroc": None, "labelled": False})
            out[slug] = entry
            continue
        present, conf = label_and_confidence(s)

        def stat(sel):
            ss, yy, pp, cc = s[sel], y[sel], present[sel], conf[sel]
            tp = (pp & yy & cc).sum()
            tn = (~pp & ~yy & cc).sum()
            sens = tp / max((yy & cc).sum(), 1) if (yy & cc).any() else np.nan
            spec = tn / max((~yy & cc).sum(), 1) if (~yy & cc).any() else np.nan
            return [auroc(ss, yy), sens, spec, cc.mean(), pp.mean(), yy.mean(),
                    (pp[cc] == yy[cc]).mean() if cc.any() else np.nan]

        point, lo, hi, _ = patient_bootstrap(pat, stat, n_boot, seed)
        names = ["auroc", "sensitivity_confident", "specificity_confident", "frac_confident",
                 "prevalence_classifier_at_0p5", "prevalence_report", "accuracy_confident"]
        entry.update({n: interval(point[i], lo[i], hi[i]) for i, n in enumerate(names)})
        entry["labelled"] = True
        out[slug] = entry
    return out


def per_finding_block(t: dict, n_boot: int, seed: int) -> list[dict]:
    rows = []
    for k, slug in enumerate(FINDINGS):
        m = t["finding"] == k
        row = {"finding": slug, "classifier_output": MAPPING[slug], "n_trials": int(m.sum()),
               "n_uncertain_or_unlabelled": int((m & ~t["both_confident"]).sum()),
               "n_uncertain_source_only": int((m & t["conf_c"] & ~t["conf_d"]).sum()),
               "n_uncertain_substitute_only": int((m & ~t["conf_c"] & t["conf_d"]).sum()),
               "n_report_changed": int((m & t["rep_changed"]).sum()),
               "n_blank_substitute_label": int((m & t["blank_sub"]).sum())}
        for name, mask in (("confirmed", t["both_confident"]), ("doubly", t["doubly"])):
            mm = m & mask
            row[f"{name}_n"] = int(mm.sum())
            row[f"{name}_n_changed"] = int((mm & t["changed"]).sum())
            row[f"{name}_n_unchanged"] = int((mm & ~t["changed"]).sum())
            if mm.sum() == 0:
                continue
            sub = {kk: v[mm] for kk, v in t.items()}
            point, lo, hi, n_pat = patient_bootstrap(sub["patient"], lambda s: _stats(sub, s), n_boot, seed)
            for i, sname in enumerate(STAT_NAMES):
                if sname.startswith("flip_rate") or sname.startswith("agree_substitute") \
                        or sname.startswith("paired_flip") or sname.startswith("flip_diff"):
                    row[f"{name}_{sname}"] = interval(point[i], lo[i], hi[i])
            row[f"{name}_n_patients"] = n_pat
        rows.append(row)
    return rows


def apply_rule(base: dict, key_c: str, key_d: str) -> dict:
    """The fixed rule on one pair of score columns: labels, confidence and the subsets."""
    t = dict(base)
    lab_c, conf_c = label_and_confidence(t[key_c])
    lab_d, conf_d = label_and_confidence(t[key_d])
    t.update({
        "lab_c": lab_c, "lab_d": lab_d, "conf_c": conf_c, "conf_d": conf_d,
        "both_confident": conf_c & conf_d,
        "changed": lab_c != lab_d,
    })
    t["doubly"] = t["both_confident"] & (lab_c == t["y_c_rep"]) & (lab_d == t["y_d_rep"])
    return t


def rule_counts(t: dict, labelled_mask: np.ndarray) -> dict:
    return {
        "n_trials_both_confident": int(t["both_confident"].sum()),
        "n_trials_uncertain_either": int((labelled_mask & ~t["both_confident"]).sum()),
        "n_classifier_changed": int((t["both_confident"] & t["changed"]).sum()),
        "n_classifier_unchanged": int((t["both_confident"] & ~t["changed"]).sum()),
        "n_doubly_confirmed": int(t["doubly"].sum()),
        "n_doubly_changed": int((t["doubly"] & t["changed"]).sum()),
        "n_doubly_unchanged": int((t["doubly"] & ~t["changed"]).sum()),
    }


def flatten(obj, prefix: str, out: dict) -> None:
    if isinstance(obj, dict):
        if set(obj) == {"point", "low", "high"}:
            for k in ("point", "low", "high"):
                out[f"{prefix}_{k}"] = obj[k]
            return
        for k, v in obj.items():
            flatten(v, f"{prefix}_{k}" if prefix else str(k), out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            flatten(v, f"{prefix}_{i}", out)
    else:
        out[prefix] = obj


def pct(v: dict) -> str:
    if v["point"] is None:
        return "n/a"
    return f"{100 * v['point']:.2f}% [{100 * v['low']:.2f}, {100 * v['high']:.2f}]"


# ----------------------------------------------------------------------------- record

def write_record(out_dir: Path, args, summary: dict, inputs: list[Path], clf_meta: dict,
                 finished: datetime) -> Path:
    from runrecord import schema_errors  # noqa: WPS433, the repo's only schema authority

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    started = datetime.strptime(clf_meta["started_at"], "%Y-%m-%dT%H:%M:%SZ")
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-classifier-labels-{commit[:8]}-seed{args.seed}"
    final = out_dir.parent / run_id
    if final != out_dir:
        if final.exists():
            raise SystemExit(f"record directory already exists: {final}")
        out_dir.rename(final)
        out_dir = final
    weights_file = Path(clf_meta["weights_file"])
    (out_dir / "inputs.sha256").write_text(
        "".join(f"{sha256_file(p)}  {p}\n" for p in inputs + [weights_file]))
    task = ("Classifier surrogate for the MIMIC-CXR reader study: independent image-level labels "
            "for the 3,300 distinct images shown in the 3,199-pair test image swap from a "
            f"torchxrayvision DenseNet-121 ({clf_meta['weights']}, trained on "
            f"{clf_meta['training_data']}), the paper's MedGemma-27B swap analysis re-run on "
            "classifier-confirmed changed and unchanged trials and on the doubly-confirmed subset "
            "where classifier and report labels agree on both images, with the surrogate's AUROC "
            "against the report-derived labels on the 3,199 source images. A classifier surrogate, "
            "not a human reading.")
    job = clf_meta.get("slurm_job_id") or os.environ.get("SLURM_JOB_ID")
    hardware = (f"MIT ORCD SLURM CPU job (classifier job {clf_meta.get('slurm_job_id')} on "
                f"{clf_meta.get('hostname')}, summary job {os.environ.get('SLURM_JOB_ID') or 'login node'} "
                f"on {os.uname().nodename}), partition {os.environ.get('SLURM_JOB_PARTITION', 'mit_normal')}, "
                f"{clf_meta.get('threads')} cores, no GPU")
    env_lines = ["# generated by scripts/summarize_classifier_labels.py --write-record",
                 f"# {task}", f"# {hardware}",
                 f"# classifier weights: {clf_meta['weights']} = {weights_file.name}",
                 f"# classifier weights sha256: {clf_meta['weights_sha256']}",
                 f"# classifier training data: {clf_meta['training_data']}",
                 f"# classifier library: {clf_meta['library']}",
                 f"# classifier preprocessing: {clf_meta['preprocessing']}",
                 f"# classifier run: started {clf_meta['started_at']} finished {clf_meta['finished_at']} "
                 f"elapsed {clf_meta['elapsed_s']}s, {clf_meta['n_images']} images",
                 f"Python {sys.version.split()[0]}"]
    for name in ("numpy", "torch", "torchxrayvision", "skimage", "scipy", "torchvision", "PIL"):
        try:
            mod = __import__(name)
            env_lines.append(f"{name}=={getattr(mod, '__version__', 'unknown')}")
        except ImportError:
            env_lines.append(f"# {name} not importable at summary time")
    (out_dir / "environment.txt").write_text("\n".join(env_lines) + "\n")

    rels = ["metrics/summary.json", "metrics/per_finding.json", "metrics/per_finding.csv",
            "metrics/classifier_probs.csv", "metrics/classifier_run.json",
            "inputs.sha256", "environment.txt"]
    artifacts = []
    for rel in rels:
        p = out_dir / rel
        artifacts.append({"name": p.name, "path": rel, "sha256": sha256_file(p),
                          "size_bytes": p.stat().st_size, "committed": True})
    metrics = {"headline": summary["headline"], "verdict": summary["verdict"],
               "surrogate": "classifier, not a human reading",
               "classifier_weights": clf_meta["weights"],
               "classifier_weights_sha256": clf_meta["weights_sha256"],
               "classifier_training_data": clf_meta["training_data"],
               "classifier_command": ("python scripts/run_classifier_labels.py --weights "
                                      f"{clf_meta['weights']} --out-dir results/mimic-cxr/{run_id}/metrics"),
               "n_images_scored": clf_meta["n_images"],
               "n_boot": args.n_boot, "seed": args.seed}
    for key in ("counts", "surrogate_check", "confirmed", "doubly_confirmed", "report_split_reference"):
        flatten(summary[key], key, metrics)
    if summary.get("raw_sigmoid_rule"):
        for key in ("counts", "confirmed", "doubly_confirmed"):
            flatten(summary["raw_sigmoid_rule"][key], f"raw_sigmoid_rule_{key}", metrics)
    metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool)) or v is None}
    command = ["python", "scripts/summarize_classifier_labels.py", "--split", args.split,
               "--model", args.model, "--limit", str(args.limit), "--n-boot", str(args.n_boot),
               "--seed", str(args.seed), "--out-dir", f"results/mimic-cxr/{run_id}",
               "--write-record"]
    record = {
        "schema_version": 1, "run_id": run_id, "status": "completed", "task": task,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit, "command": command,
        "model": {"name": "google/medgemma-27b-it",
                  "revision": "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"},
        "method": {"readout": "logit_lens", "lens_checkpoint": None,
                   "lens_checkpoint_sha256": None, "prompt_version": "vqa-image-question-v1",
                   "answer_labels": ["yes", "no"]},
        "dataset": {
            "name": "mimic-cxr",
            "source": ("PhysioNet MIMIC-CXR-JPG, read in place under DUA: the 3,300 distinct "
                       "images of the 3,199 test pairs scored by the classifier; cached readout "
                       "stores $WORK/stores/perfinding_<finding>_test_n3199_27b.npz (report "
                       "present) and $WORK/all14-no-report/<finding>.npz (report absent), pairs "
                       "$WORK/pairs/mimic_test.json and mimic_test_<finding>.json, manifests "
                       "$WORK/manifests/mimic_test_<finding>.csv; classifier weights "
                       f"{weights_file.name} under $WORK/clf-weights"),
            "manifest_sha256": sha256_file(WORK / "manifests" / f"mimic_{args.split}.csv"),
            "pairs_sha256": sha256_file(WORK / "pairs" / f"mimic_{args.split}.json"),
            "n_cases": args.limit, "seed": args.seed,
            "split_policy": ("official MIMIC-CXR test split, 3,199 pair records over 293 source "
                             "patients, each asked all 14 finding questions: 44,786 trials per "
                             "condition, of which the 12 findings with a classifier output are "
                             "labelled; the hashed manifest is the base test manifest and the "
                             "hashed pairs file the 3,199-record test file; every input and the "
                             "weights file are hashed in inputs.sha256"),
            "pairing_tiers": summary["counts"]["swap_source"],
        },
        "environment": {"hardware": hardware, "gpu_ids": [], "capture_file": "environment.txt",
                        "capture_sha256": sha256_file(out_dir / "environment.txt")},
        "artifacts": artifacts, "metrics": metrics,
        "limitations": [
            "This is a classifier surrogate for the human reader study, not a human reading: every "
            "image label is the opinion of a torchxrayvision DenseNet-121 "
            f"({clf_meta['weights']}, trained on {clf_meta['training_data']}) at 224 px, and the "
            "classifier-confirmed subsets inherit its errors. The reader study on the same images "
            "replaces these numbers when it lands.",
            "Two findings have no classifier output and are unlabelled on every trial: Pleural Other "
            "and Support Devices. The no_finding slug asks whether ANY acute cardiopulmonary finding "
            "is present (yes = at least one), so its derived score is the maximum of the 11 outputs: "
            "confidently yes when one output is above 0.6, confidently no only when all 11 are below "
            "0.4. It is not the CheXpert labeler's No Finding, which also reads the report's "
            "negations and ignores Support Devices.",
            "The score columns are the library's op_norm re-scaling of the sigmoid so that the "
            "weights' own operating point (fitted on the training data, not on MIMIC-CXR) sits at "
            "0.5; AUROC is invariant to that monotone re-scaling, sensitivity and specificity are "
            "not. The confident-label rule (present at or above 0.5, uncertain within 0.1) was fixed "
            "in the script before any flip was looked at and was not tuned. On this ICU-weighted "
            "test set that operating point calls most images present for most findings, so the "
            "un-scaled sigmoid at 0.5 (raw_sigmoid_rule) is reported as a sensitivity block; it was "
            "added after the primary rule's score distribution was seen and before any flip rate "
            "under it was computed. Neither operating point was tuned on MIMIC-CXR.",
            "Report-derived labels read uncertain and absent CheXpert values as negative, the paper's "
            "convention, including the substitute images with a blank manifest answer; the doubly "
            "confirmed subset therefore treats those as classifier-confirmed absent only when the "
            "classifier also says absent.",
            "The flip rate over all trials is fixed by the two readouts; the classifier moves only "
            "which trials count as changed. The 19 cross-patient pairs are kept and clustered by the "
            "source patient. Intervals are percentile bootstraps over source patients, 2,000 draws, "
            "seed 0; every statistic of one population shares the same draws, and per-finding rows "
            "are bootstrapped over their own patients.",
            "started_at is the classifier job's start, finished_at the end of the summary script; "
            "the classifier command is recorded under metrics because the schema allows one "
            "command list. The headline and verdict strings live under metrics because the schema "
            "forbids extra top-level keys; metrics/summary.json keeps the nested point/low/high form.",
        ],
    }
    errors = schema_errors(record)
    if errors:
        raise SystemExit("run record is not schema-valid:\n  " + "\n  ".join(errors))
    (out_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    lines = [f"{sha256_file(out_dir / n)}  {n}" for n in sorted(rels + ["run.json"])]
    (out_dir / "checksums.sha256").write_text("\n".join(lines) + "\n")
    print(f"record {out_dir} written at {commit[:8]}, 0 schema errors")
    return out_dir


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="27b")
    ap.add_argument("--limit", type=int, default=3199)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probs", type=Path, default=None,
                    help="classifier_probs.csv; default <out-dir>/metrics/classifier_probs.csv")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()

    metrics_dir = args.out_dir / "metrics"
    probs_path = args.probs or metrics_dir / "classifier_probs.csv"
    clf_meta = json.loads((probs_path.parent / "classifier_run.json").read_text())
    scores, raw, cols = load_scores(probs_path)
    base, inputs = load_trials(args.split, args.model, args.limit, scores, raw, cols)
    base["rep_changed"] = base["y_c_rep"] != base["y_d_rep"]
    t = apply_rule(base, "s_c", "s_d")
    lab_c = t["lab_c"]

    n_boot, seed = args.n_boot, args.seed
    confirmed = analyse_population(t, t["both_confident"], n_boot, seed)
    doubly = analyse_population(t, t["doubly"], n_boot, seed)
    check = surrogate_check(t, n_boot, seed)
    per_finding = per_finding_block(t, n_boot, seed)

    # the paper's own report-label split on the same 12 labelled findings, as the reference
    labelled_mask = np.isin(t["finding"], [FINDINGS.index(f) for f in LABELLED])
    ref = {}
    for cond in CONDITIONS:
        flip = t[f"pc_{cond}"] != t[f"pd_{cond}"]
        rc = t["rep_changed"]
        sub = {"patient": t["patient"][labelled_mask], "flip": flip[labelled_mask],
               "rc": rc[labelled_mask]}
        point, lo, hi, _ = patient_bootstrap(
            sub["patient"],
            lambda s: [sub["flip"][s][sub["rc"][s]].mean(), sub["flip"][s][~sub["rc"][s]].mean(),
                       sub["flip"][s].mean()], n_boot, seed)
        ref[f"report_changed_flip_rate_{cond}"] = interval(point[0], lo[0], hi[0])
        ref[f"report_same_flip_rate_{cond}"] = interval(point[1], lo[1], hi[1])
        ref[f"all_labelled_flip_rate_{cond}"] = interval(point[2], lo[2], hi[2])
    ref["n_trials_labelled_findings"] = int(labelled_mask.sum())
    ref["n_report_changed_labelled_findings"] = int((t["rep_changed"] & labelled_mask).sum())

    # sensitivity: the same rule on the un-scaled sigmoid, the model's other operating point
    raw_block = None
    if raw:
        tr = apply_rule(base, "s_c_raw", "s_d_raw")
        raw_conf = analyse_population(tr, tr["both_confident"], n_boot, seed)
        raw_doubly = analyse_population(tr, tr["doubly"], n_boot, seed)
        raw_check = surrogate_check(tr, n_boot, seed, score_key="s_c_raw")
        raw_per_finding = []
        for k, slug in enumerate(FINDINGS):
            m = tr["finding"] == k
            raw_per_finding.append({
                "finding": slug,
                "n_both_confident": int((m & tr["both_confident"]).sum()),
                "n_changed": int((m & tr["both_confident"] & tr["changed"]).sum()),
                "n_unchanged": int((m & tr["both_confident"] & ~tr["changed"]).sum()),
                "n_doubly": int((m & tr["doubly"]).sum()),
                "n_doubly_changed": int((m & tr["doubly"] & tr["changed"]).sum()),
            })
        raw_block = {
            "rule": ("present if raw sigmoid >= 0.5, absent if < 0.5, uncertain if 0.4 <= raw <= 0.6; "
                     "added after the primary rule's score distribution was seen and before any "
                     "flip rate under it was computed; AUROC is unchanged by construction"),
            "counts": rule_counts(tr, labelled_mask),
            "operating_characteristics": {
                slug: {k2: v for k2, v in e.items() if k2 in (
                    "sensitivity_confident", "specificity_confident", "frac_confident",
                    "prevalence_classifier_at_0p5", "accuracy_confident", "labelled")}
                for slug, e in raw_check.items()},
            "confirmed": raw_conf, "doubly_confirmed": raw_doubly,
            "per_finding_counts": raw_per_finding,
        }

    pairs_all = json.loads((WORK / "pairs" / f"mimic_{args.split}.json").read_text())
    counts = {
        "n_trials": int(t["finding"].size),
        "n_pairs": args.limit,
        "n_patients": int(np.unique(t["patient"]).size),
        "n_findings": len(FINDINGS),
        "n_findings_labelled": len(LABELLED),
        "n_findings_unlabelled": len(FINDINGS) - len(LABELLED),
        "unlabelled_findings": ",".join(f for f in FINDINGS if MAPPING[f] is None),
        "n_images_scored": clf_meta["n_images"],
        "n_trials_labelled_findings": int(labelled_mask.sum()),
        "n_trials_unlabelled_findings": int((~labelled_mask).sum()),
        **rule_counts(t, labelled_mask),
        "n_report_changed_all_findings": int(t["rep_changed"].sum()),
        "n_blank_substitute_labels": int(t["blank_sub"].sum()),
        "operating_point": OPERATING_POINT,
        "uncertain_half_width": UNCERTAIN_HALF_WIDTH,
        "swap_source": dict(Counter(p.get("swap_source") for p in pairs_all)),
    }
    cs, ds = confirmed["stats"], doubly["stats"]
    cc, dc = confirmed["counts"], doubly["counts"]
    headline = (
        f"Classifier surrogate ({clf_meta['weights']}, {clf_meta['training_data']}), not a human "
        f"reading. Of {counts['n_trials_labelled_findings']} trials on the 12 labelled findings, "
        f"{counts['n_trials_both_confident']} have confident classifier labels on both images: "
        f"{cc['n_changed']} classifier-confirmed changed, {cc['n_unchanged']} unchanged. "
        f"Flip rate, report present: changed {pct(cs['flip_rate_changed_present'])} vs unchanged "
        f"{pct(cs['flip_rate_unchanged_present'])}; report absent: changed "
        f"{pct(cs['flip_rate_changed_absent'])} vs unchanged {pct(cs['flip_rate_unchanged_absent'])}. "
        f"Substitute readout agrees with the substitute's classifier label on changed trials: "
        f"present {pct(cs['agree_substitute_clf_changed_present'])}, absent "
        f"{pct(cs['agree_substitute_clf_changed_absent'])}. Paired report-presence flip difference on "
        f"changed trials {pct(cs['paired_flip_diff_absent_minus_present_changed'])}. Doubly confirmed "
        f"({dc['n_changed']} changed, {dc['n_unchanged']} unchanged): flip present "
        f"{pct(ds['flip_rate_changed_present'])} vs {pct(ds['flip_rate_unchanged_present'])}, absent "
        f"{pct(ds['flip_rate_changed_absent'])} vs {pct(ds['flip_rate_unchanged_absent'])}. "
        f"Intervals: 95% patient-clustered percentile bootstrap, {counts['n_patients']} patients, "
        f"{n_boot} draws, seed {seed}.")
    verdict = ("classifier surrogate: label-changed trials flip more than unchanged in both "
               "conditions" if (cs["flip_diff_changed_minus_unchanged_present"]["low"] or 0) > 0
               and (cs["flip_diff_changed_minus_unchanged_absent"]["low"] or 0) > 0 else
               "classifier surrogate: the changed-minus-unchanged flip difference is not "
               "separated from zero in at least one condition")
    summary = {
        "config": {
            "surrogate": "classifier, not a human reading",
            "classifier": {k: clf_meta[k] for k in ("weights", "weights_file", "weights_sha256",
                                                    "training_data", "library", "preprocessing",
                                                    "score_columns", "pathologies", "op_threshs")},
            "mapping": MAPPING,
            "confident_rule": ("present if score >= 0.5, absent if < 0.5, uncertain and excluded "
                               "if 0.4 <= score <= 0.6 (within 0.1 of the operating point); fixed "
                               "before any flip was examined"),
            "no_finding_rule": ("the no_finding question asks for any acute cardiopulmonary "
                                "finding (yes = at least one), so score = max of the 11 direct "
                                "outputs, then the same rule"),
            "report_label_convention": "uncertain and absent CheXpert values are negative",
            "readout_layer": "last cached layer (output), logits[:, -1, :], argmax over yes/no",
            "bootstrap": ("percentile, clustered by source patient, all statistics of one "
                          "population on the same draws"),
            "split": args.split, "model": args.model, "limit": args.limit,
            "n_boot": n_boot, "seed": seed, "findings": FINDINGS,
        },
        "headline": headline, "verdict": verdict,
        "counts": counts,
        "surrogate_check": check,
        "confirmed": confirmed,
        "doubly_confirmed": doubly,
        "report_split_reference": ref,
        "raw_sigmoid_rule": raw_block,
    }
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (metrics_dir / "per_finding.json").write_text(json.dumps(per_finding, indent=2) + "\n")
    flat_rows = []
    for row in per_finding:
        flat: dict = {}
        flatten(row, "", flat)
        flat_rows.append(flat)
    fields = sorted({k for r in flat_rows for k in r}, key=lambda k: (k != "finding", k))
    with (metrics_dir / "per_finding.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in flat_rows:
            w.writerow(r)

    print(headline)
    print("verdict:", verdict)
    print("surrogate AUROC on source images:")
    for slug, e in check.items():
        if e.get("labelled"):
            print(f"  {slug:28s} {e['auroc']['point']:.3f} [{e['auroc']['low']:.3f}, "
                  f"{e['auroc']['high']:.3f}] pos={e['n_report_positive']} "
                  f"confident={100 * e['frac_confident']['point']:.1f}%")
        else:
            print(f"  {slug:28s} no classifier output")
    for name in STAT_NAMES:
        print(f"  confirmed {name:58s} {pct(cs[name])}   doubly {pct(ds[name])}")

    if raw_block:
        rc, rs = raw_block["confirmed"]["counts"], raw_block["confirmed"]["stats"]
        print(f"raw sigmoid rule: {rc['n_changed']} changed, {rc['n_unchanged']} unchanged; flip present "
              f"{pct(rs['flip_rate_changed_present'])} vs {pct(rs['flip_rate_unchanged_present'])}, absent "
              f"{pct(rs['flip_rate_changed_absent'])} vs {pct(rs['flip_rate_unchanged_absent'])}")

    finished = datetime.now(timezone.utc)
    if args.write_record:
        write_record(args.out_dir, args, summary, inputs, clf_meta, finished)


if __name__ == "__main__":
    main()

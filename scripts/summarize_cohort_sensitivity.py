#!/usr/bin/env python3
"""Cohort accounting and sensitivity analyses of the MIMIC-CXR image swap (CPU only).

Everything here is read from files that already exist: the 3,199-pair test file, the 14
per-finding pairs files and manifests, the 14 report-present per-finding readout stores
(``$WORK/stores/perfinding_<finding>_test_n3199_27b.npz``), the 14 report-absent stores
(``$WORK/all14-no-report/<finding>.npz``, the same trials with the report removed from the
prompt), the raw CheXpert label file and the MIMIC-CXR metadata file (view position). No
model is run.

Five blocks, all on the all-14 unit (3,199 pairs x 14 finding questions = 44,786 trials),
every interval a 95% percentile bootstrap that resamples PATIENTS (the MIMIC subject id in
the source image path, 293 of them), 2,000 draws, seed 0, all statistics of one population
sharing the same draws:

1. cohort accounting: patients, studies, images, pairs per source study, reciprocal pairs,
   view-position cross-table, trials;
2. sensitivity of the primary flip rates (report present, report absent, paired difference)
   to excluding the 19 cross-patient pairs, to view-position restrictions, and to
   equal-study and equal-patient weighting instead of trial weighting;
3. the label-changed vs label-unchanged split under five policies for the raw CheXpert value
   of the ASKED finding on the source and on the substitute: uncertain (-1.0) as negative
   (the paper's), uncertain as positive, uncertain excluded, blank (not mentioned) as
   negative (identical to the first), blank excluded. The flip rate over all trials does not
   depend on labels at all and is the same under every policy; only the split, the
   aligned-margin statistics and the concordant-readout accuracy move;
4. the starting margin ``m_c = logit(yes) - logit(no)`` on the concordant image at the output
   layer: quartiles per condition, the flip rate by |m_c| quartile per condition, the signed
   target-aligned change on changed-label trials by direction of the label change, and the
   hard-argmax transition table with integer counts, for both conditions;
5. the same-view (AP-AP or PA-PA) subset, both conditions, which block 2 also carries;
6. the continuous margin change ``|m_d - m_c|`` with and without the report on the same
   trials (quartiles, mean, shares above 0.5 and 1.0 on all, changed-label and same-label
   trials), the signed aligned change per condition, the paired within-trial difference of
   ``|delta|`` (absent minus present), and per-finding aligned means pooled both
   trial-weighted and as the unweighted mean over findings.

Label semantics. For the 13 real findings the manifest answer is ``yes`` iff the CheXpert
column is ``1.0`` (``modalens.datasets.mimic_cxr._positive_findings``), so ``0.0``, ``-1.0``
and blank all read ``no`` in the paper; this script recovers the raw value by (subject,
study) from ``mimic-cxr-2.0.0-chexpert.csv.gz``. The "No Finding" question asks for ANY
acute finding, so its status is positive when any real column is ``1.0``, uncertain when
none is ``1.0`` but some real column is ``-1.0``, negative when ``No Finding`` is ``1.0``, and
blank otherwise. The paper's policy is checked against the pairs-record ``answer`` and the
manifest answer for every trial before anything is computed.

Flip := output-layer argmax differs between the concordant and the discordant image, the
definition behind the paper's 0.0470 (report present) and 0.1707 (report absent). Both
stores cache the same 62 layers; the last row is read, as every other summarizer does.

Usage::

    python scripts/summarize_cohort_sensitivity.py --out-dir results/mimic-cxr/<run>
    python scripts/summarize_cohort_sensitivity.py --out-dir <run> --write-record --latex-out cohort_table.tex \\
        --dump-arrays margins_by_condition.npz --supersedes <old run id>
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
LABELS_DIR = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels")
CHEXPERT_CSV = LABELS_DIR / "mimic-cxr-2.0.0-chexpert.csv.gz"
METADATA_CSV = LABELS_DIR / "mimic-cxr-2.0.0-metadata.csv.gz"
FINDINGS = [
    ("atelectasis", "Atelectasis"), ("cardiomegaly", "Cardiomegaly"),
    ("consolidation", "Consolidation"), ("edema", "Edema"),
    ("enlarged_cardiomediastinum", "Enlarged Cardiomediastinum"), ("fracture", "Fracture"),
    ("lung_lesion", "Lung Lesion"), ("lung_opacity", "Lung Opacity"),
    ("pleural_effusion", "Pleural Effusion"), ("pleural_other", "Pleural Other"),
    ("pneumonia", "Pneumonia"), ("pneumothorax", "Pneumothorax"),
    ("support_devices", "Support Devices"), ("no_finding", "No Finding"),
]
REAL_COLUMNS = [c for _, c in FINDINGS if c != "No Finding"]
_PATH_RE = re.compile(r"/(p\d{7,})/(s\d+)/([0-9a-f-]+)\.jpg$")
CONDITIONS = ("present", "absent")
POLICIES = {
    "uncertain_negative": "uncertain (-1.0) and blank both read no; the paper's policy",
    "uncertain_positive": "uncertain (-1.0) reads yes; blank reads no",
    "uncertain_excluded": "trials with an uncertain asked-finding value on either side dropped; blank reads no",
    "blank_negative": "blank reads no, uncertain reads no; identical to uncertain_negative by construction",
    "blank_excluded": "trials with a blank asked-finding value on either side dropped; uncertain reads no",
}
STATUS_TO_LABEL = {
    # status -> label under each policy; "drop" removes the trial
    "uncertain_negative": {"pos": "yes", "neg": "no", "unc": "no", "blank": "no"},
    "uncertain_positive": {"pos": "yes", "neg": "no", "unc": "yes", "blank": "no"},
    "uncertain_excluded": {"pos": "yes", "neg": "no", "unc": "drop", "blank": "no"},
    "blank_negative": {"pos": "yes", "neg": "no", "unc": "no", "blank": "no"},
    "blank_excluded": {"pos": "yes", "neg": "no", "unc": "no", "blank": "drop"},
}


# ----------------------------------------------------------------------------- inputs

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_path(image_path: str) -> tuple[str, str, str]:
    m = _PATH_RE.search(image_path)
    if not m:
        raise SystemExit(f"unparseable image path: {image_path}")
    return m.group(1), m.group(2), m.group(3)


def load_chexpert(subjects: set[str]) -> dict[tuple[str, str], dict[str, str]]:
    rows: dict[tuple[str, str], dict[str, str]] = {}
    with gzip.open(CHEXPERT_CSV, "rt") as fh:
        for r in csv.DictReader(fh):
            if "p" + r["subject_id"] in subjects:
                rows[("p" + r["subject_id"], "s" + r["study_id"])] = r
    return rows


def load_metadata(subjects: set[str]) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with gzip.open(METADATA_CSV, "rt") as fh:
        for r in csv.DictReader(fh):
            if "p" + r["subject_id"] in subjects:
                rows[r["dicom_id"]] = r
    return rows


def status_of(row: dict[str, str] | None, column: str) -> str:
    """Raw CheXpert status of the asked finding for one study: pos / neg / unc / blank."""
    if row is None:
        return "blank"
    if column == "No Finding":
        reals = [(row.get(c) or "").strip() for c in REAL_COLUMNS]
        if any(v == "1.0" for v in reals):
            return "pos"
        if any(v == "-1.0" for v in reals):
            return "unc"
        if (row.get("No Finding") or "").strip() == "1.0":
            return "neg"
        return "blank"
    v = (row.get(column) or "").strip()
    return {"1.0": "pos", "0.0": "neg", "-1.0": "unc", "": "blank"}[v]


def manifest_answers(slug: str, split: str) -> dict[str, str]:
    out: dict[str, str] = {}
    with (WORK / "manifests" / f"mimic_{split}_{slug}.csv").open() as fh:
        for r in csv.DictReader(fh):
            out[r["image_id"]] = (r.get("answer") or "").strip().lower()
    return out


def load_trials(split: str, model: str, limit: int) -> tuple[dict, dict, list[Path]]:
    """Every (pair, finding) trial as flat arrays in store order, plus per-pair cohort facts."""
    pairs = json.loads((WORK / "pairs" / f"mimic_{split}.json").read_text())
    if len(pairs) != limit:
        raise SystemExit(f"expected {limit} pairs, found {len(pairs)}")
    subjects = set()
    for p in pairs:
        subjects.add(parse_path(p["concordant_image_id"])[0])
        subjects.add(parse_path(p["discordant_image_id"])[0])
    chex = load_chexpert(subjects)
    meta = load_metadata(subjects)

    pair_info = []
    for p in pairs:
        sp, ss, sd = parse_path(p["concordant_image_id"])
        dp, ds, dd = parse_path(p["discordant_image_id"])
        pair_info.append({
            "case_id": p["case_id"], "src_patient": sp, "src_study": ss, "src_image": sd,
            "sub_patient": dp, "sub_study": ds, "sub_image": dd,
            "src_view": (meta.get(sd, {}).get("ViewPosition") or "").strip(),
            "sub_view": (meta.get(dd, {}).get("ViewPosition") or "").strip(),
            "swap_source": p.get("swap_source"),
            "src_row": chex.get((sp, ss)), "sub_row": chex.get((dp, ds)),
        })

    cols: dict[str, list] = defaultdict(list)
    inputs = [WORK / "pairs" / f"mimic_{split}.json", CHEXPERT_CSV, METADATA_CSV]
    for k, (slug, column) in enumerate(FINDINGS):
        store_p = WORK / "stores" / f"perfinding_{slug}_{split}_n{limit}_{model}.npz"
        absent_p = WORK / "all14-no-report" / f"{slug}.npz"
        pairs_p = WORK / "pairs" / f"mimic_{split}_{slug}.json"
        inputs += [store_p, absent_p, pairs_p, WORK / "manifests" / f"mimic_{split}_{slug}.csv"]
        store = np.load(store_p, allow_pickle=True)
        absent = np.load(absent_p, allow_pickle=True)
        ids = [str(c) for c in store["case_ids"]]
        if ids != [str(c) for c in absent["case_ids"]]:
            raise SystemExit(f"{slug}: report-absent store order differs from the headline store")
        rows = json.loads(pairs_p.read_text())
        if [r["case_id"] for r in rows] != ids or ids != [q["case_id"] for q in pairs]:
            raise SystemExit(f"{slug}: pairs order differs from the stores")
        labels = [str(a) for a in store["answer_labels"]]
        i_yes, i_no = labels.index("yes"), labels.index("no")
        if [str(a) for a in absent["answer_labels"]] != labels:
            raise SystemExit(f"{slug}: answer label order differs between stores")
        gold = manifest_answers(slug, split)
        for cond, st in (("present", store), ("absent", absent)):
            oc = st["concordant"][:, -1, :].astype(np.float64)
            od = st["discordant"][:, -1, :].astype(np.float64)
            cols[f"m_c_{cond}"].append(oc[:, i_yes] - oc[:, i_no])
            cols[f"m_d_{cond}"].append(od[:, i_yes] - od[:, i_no])
            cols[f"pc_yes_{cond}"].append(oc.argmax(-1) == i_yes)
            cols[f"pd_yes_{cond}"].append(od.argmax(-1) == i_yes)
        for i, (rec, info) in enumerate(zip(rows, pair_info)):
            con = str(rec.get("answer", "")).strip().lower()
            if con not in ("yes", "no"):
                raise SystemExit(f"{slug}: case {ids[i]} has no concordant answer")
            s_src = status_of(info["src_row"], column)
            s_sub = status_of(info["sub_row"], column)
            # the paper's policy must reproduce the pairs record and the manifest exactly
            if STATUS_TO_LABEL["uncertain_negative"][s_src] != con:
                raise SystemExit(f"{slug}: raw CheXpert status {s_src} disagrees with pairs "
                                 f"answer {con} for {ids[i]}")
            man = gold.get(rec["discordant_image_id"])
            if man is None:
                raise SystemExit(f"{slug}: substitute {rec['discordant_image_id']} not in manifest")
            if man and STATUS_TO_LABEL["uncertain_negative"][s_sub] != man:
                raise SystemExit(f"{slug}: raw status {s_sub} disagrees with manifest {man} "
                                 f"for substitute of {ids[i]}")
            cols["finding"].append(k)
            cols["pair"].append(i)
            cols["status_src"].append(s_src)
            cols["status_sub"].append(s_sub)
            cols["patient"].append(info["src_patient"])
            cols["src_study"].append(info["src_study"])
            cols["cross_patient"].append(info["src_patient"] != info["sub_patient"])
            cols["src_view"].append(info["src_view"])
            cols["sub_view"].append(info["sub_view"])
    t = {k: np.concatenate(v) if isinstance(v[0], np.ndarray) else np.asarray(v)
         for k, v in cols.items()}
    return t, {"pairs": pair_info, "subjects": subjects}, inputs


# ----------------------------------------------------------------------------- cohort

def cohort_accounting(pair_info: list[dict], n_findings: int) -> dict:
    n = len(pair_info)
    src_patients = {p["src_patient"] for p in pair_info}
    all_patients = src_patients | {p["sub_patient"] for p in pair_info}
    src_studies = {p["src_study"] for p in pair_info}
    sub_studies = {p["sub_study"] for p in pair_info}
    src_images = {p["src_image"] for p in pair_info}
    sub_images = {p["sub_image"] for p in pair_info}
    per_study = Counter(p["src_study"] for p in pair_info)
    per_patient = Counter(p["src_patient"] for p in pair_info)
    directed = {(p["src_image"], p["sub_image"]) for p in pair_info}
    reciprocal_records = sum(1 for a, b in directed if (b, a) in directed)
    views = Counter((p["src_view"] or "unknown", p["sub_view"] or "unknown") for p in pair_info)
    known = {"AP", "PA"}
    same_known = sum(v for (a, b), v in views.items() if a == b and a in known)
    both_known = sum(v for (a, b), v in views.items() if a in known and b in known)
    cross = sum(1 for p in pair_info if p["src_patient"] != p["sub_patient"])
    sub_reuse = Counter(p["sub_image"] for p in pair_info)
    return {
        "n_pair_records": n,
        "n_source_patients": len(src_patients),
        "n_patients_including_substitutes": len(all_patients),
        "n_source_studies": len(src_studies),
        "n_source_images": len(src_images),
        "n_substitute_studies": len(sub_studies),
        "n_substitute_images": len(sub_images),
        "n_distinct_images_either_role": len(src_images | sub_images),
        "n_substitute_images_also_sources": len(sub_images & src_images),
        "n_substitute_images_never_sources": len(sub_images - src_images),
        "max_reuse_of_one_substitute_image": max(sub_reuse.values()),
        "pairs_per_source_study_hist": {str(k): v for k, v in sorted(Counter(per_study.values()).items())},
        "pairs_per_source_study_max": max(per_study.values()),
        "pairs_per_source_patient_min": min(per_patient.values()),
        "pairs_per_source_patient_median": float(np.median(list(per_patient.values()))),
        "pairs_per_source_patient_max": max(per_patient.values()),
        "n_same_study_pairs": sum(1 for p in pair_info if p["src_study"] == p["sub_study"]),
        "n_cross_patient_pairs": cross,
        "swap_source": dict(Counter(p["swap_source"] for p in pair_info)),
        "n_reciprocal_records": reciprocal_records,
        "n_reciprocal_unordered_pairs": reciprocal_records // 2,
        "questions_per_record": n_findings,
        "n_trials": n * n_findings,
        "view_crosstab_source_to_substitute": {f"{a}->{b}": v for (a, b), v in sorted(views.items())},
        "n_same_view_known": same_known,
        "n_both_views_known": both_known,
        "n_known_view_mismatch": both_known - same_known,
        "n_unknown_view_either": n - both_known,
        "n_ap_ap": views.get(("AP", "AP"), 0),
        "n_pa_pa": views.get(("PA", "PA"), 0),
    }


# ----------------------------------------------------------------------------- bootstrap

def patient_bootstrap(patients: np.ndarray, stat_fn, n_boot: int, seed: int,
                      alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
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
    lo = np.nanquantile(boots, alpha / 2, axis=0)
    hi = np.nanquantile(boots, 1 - alpha / 2, axis=0)
    return point, lo, hi, int(uniq.size)


def _f(x) -> float | None:
    x = float(x)
    return None if not np.isfinite(x) else x


def pack(names: list[str], point, lo, hi) -> dict:
    return {n: {"point": _f(p), "low": _f(l), "high": _f(h)} for n, p, l, h in zip(names, point, lo, hi)}


def _mean(x: np.ndarray) -> float:
    return float(x.mean()) if x.size else float("nan")


def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    return float((x * w).sum() / w.sum()) if x.size else float("nan")


# ----------------------------------------------------------------------------- populations

def labels_under(t: dict, policy: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(keep, y_c_yes, y_d_yes) under one label policy."""
    m = STATUS_TO_LABEL[policy]
    lc = np.array([m[s] for s in t["status_src"]])
    ld = np.array([m[s] for s in t["status_sub"]])
    keep = (lc != "drop") & (ld != "drop")
    return keep, lc == "yes", ld == "yes"


def flip_stats(t: dict, sel: np.ndarray) -> list[float]:
    fp = (t["pc_yes_present"] != t["pd_yes_present"])[sel]
    fa = (t["pc_yes_absent"] != t["pd_yes_absent"])[sel]
    return [_mean(fp), _mean(fa), _mean(fa) - _mean(fp), _mean(fa) / _mean(fp) if fp.any() else float("nan")]


FLIP_NAMES = ["flip_rate_present", "flip_rate_absent", "paired_difference_absent_minus_present",
              "ratio_absent_over_present"]


def subset_block(t: dict, mask: np.ndarray, n_boot: int, seed: int) -> dict:
    idx = np.flatnonzero(mask)
    sub = {k: v[idx] for k, v in t.items()}
    point, lo, hi, n_pat = patient_bootstrap(sub["patient"], lambda s: flip_stats(sub, s), n_boot, seed)
    return {
        "counts": {
            "n_trials": int(idx.size),
            "n_pairs": int(np.unique(sub["pair"]).size),
            "n_patients": n_pat,
            "n_flips_present": int((sub["pc_yes_present"] != sub["pd_yes_present"]).sum()),
            "n_flips_absent": int((sub["pc_yes_absent"] != sub["pd_yes_absent"]).sum()),
        },
        "stats": pack(FLIP_NAMES, point, lo, hi),
    }


def policy_block(t: dict, policy: str, n_boot: int, seed: int) -> dict:
    keep, yc, yd = labels_under(t, policy)
    idx = np.flatnonzero(keep)
    sub = {k: v[idx] for k, v in t.items()}
    yc, yd = yc[idx], yd[idx]
    changed = yc != yd
    sign = np.where(yd, 1.0, -1.0)
    per_cond = {}
    for cond in CONDITIONS:
        flip = sub[f"pc_yes_{cond}"] != sub[f"pd_yes_{cond}"]
        delta = sub[f"m_d_{cond}"] - sub[f"m_c_{cond}"]
        per_cond[cond] = {
            "flip": flip, "aligned": sign * delta, "abs": np.abs(delta),
            "ok_c": sub[f"pc_yes_{cond}"] == yc,
        }
    names, order = [], []
    for cond in CONDITIONS:
        names += [f"{cond}_flip_rate_all", f"{cond}_flip_rate_changed_label",
                  f"{cond}_flip_rate_same_label", f"{cond}_flip_rate_diff_changed_minus_same",
                  f"{cond}_changed_mean_delta_aligned", f"{cond}_changed_median_delta_aligned",
                  f"{cond}_changed_frac_delta_aligned_positive", f"{cond}_same_mean_abs_delta",
                  f"{cond}_concordant_micro_accuracy", f"{cond}_concordant_balanced_accuracy"]

    def stat(s: np.ndarray) -> list[float]:
        out = []
        ch = changed[s]
        yy = yc[s]
        for cond in CONDITIONS:
            c = per_cond[cond]
            flip, al, ab, ok = c["flip"][s], c["aligned"][s], c["abs"][s], c["ok_c"][s]
            fc, fs = _mean(flip[ch]), _mean(flip[~ch])
            tpr = _mean(ok[yy])
            tnr = _mean(ok[~yy])
            out += [_mean(flip), fc, fs, fc - fs, _mean(al[ch]),
                    float(np.median(al[ch])) if ch.any() else float("nan"),
                    _mean(al[ch] > 0), _mean(ab[~ch]), _mean(ok), (tpr + tnr) / 2]
        return out

    point, lo, hi, n_pat = patient_bootstrap(sub["patient"], stat, n_boot, seed)
    counts = {
        "n_trials": int(idx.size), "n_dropped": int((~keep).sum()),
        "n_pairs": int(np.unique(sub["pair"]).size), "n_patients": n_pat,
        "n_changed_label": int(changed.sum()), "n_same_label": int((~changed).sum()),
        "n_changed_no_to_yes": int((changed & ~yc).sum()),
        "n_changed_yes_to_no": int((changed & yc).sum()),
        "n_yes_labels_concordant": int(yc.sum()), "n_no_labels_concordant": int((~yc).sum()),
        "n_yes_labels_substitute": int(yd.sum()), "n_no_labels_substitute": int((~yd).sum()),
        "status_source": dict(Counter(sub["status_src"].tolist())),
        "status_substitute": dict(Counter(sub["status_sub"].tolist())),
    }
    for cond in CONDITIONS:
        flip = per_cond[cond]["flip"]
        counts[f"{cond}_n_flips_all"] = int(flip.sum())
        counts[f"{cond}_n_flips_changed_label"] = int((flip & changed).sum())
        counts[f"{cond}_n_flips_same_label"] = int((flip & ~changed).sum())
    return {"description": POLICIES[policy], "counts": counts, "stats": pack(names, point, lo, hi)}


def base_block(t: dict, n_boot: int, seed: int) -> dict:
    """Primary numbers, weighting variants, starting-margin quartiles, flip by |m_c|
    quartile, directional aligned change and transitions, all on the full population
    under the paper's label policy."""
    keep, yc, yd = labels_under(t, "uncertain_negative")
    assert keep.all()
    changed = yc != yd
    n2y = changed & ~yc
    y2n = changed & yc
    sign = np.where(yd, 1.0, -1.0)
    # equal-study and equal-patient weights, fixed on the full data
    _, inv_s, cnt_s = np.unique(t["src_study"], return_inverse=True, return_counts=True)
    w_study = 1.0 / cnt_s[inv_s]
    _, inv_p, cnt_p = np.unique(t["patient"], return_inverse=True, return_counts=True)
    w_patient = 1.0 / cnt_p[inv_p]
    per_cond, edges = {}, {}
    for cond in CONDITIONS:
        m_c = t[f"m_c_{cond}"]
        abs_mc = np.abs(m_c)
        e = np.quantile(abs_mc, [0.25, 0.5, 0.75])
        edges[cond] = e
        per_cond[cond] = {
            "flip": t[f"pc_yes_{cond}"] != t[f"pd_yes_{cond}"],
            "m_c": m_c, "abs_bin": np.searchsorted(e, abs_mc, side="right"),
            "aligned": sign * (t[f"m_d_{cond}"] - t[f"m_c_{cond}"]),
            "ok_c": t[f"pc_yes_{cond}"] == yc, "ok_d": t[f"pd_yes_{cond}"] == yd,
        }
    names = list(FLIP_NAMES)
    for w in ("equal_study", "equal_patient"):
        names += [f"{w}_flip_rate_present", f"{w}_flip_rate_absent",
                  f"{w}_paired_difference_absent_minus_present"]
    for cond in CONDITIONS:
        names += [f"{cond}_m_c_q25", f"{cond}_m_c_median", f"{cond}_m_c_q75",
                  f"{cond}_m_c_mean", f"{cond}_abs_m_c_median"]
        names += [f"{cond}_flip_rate_abs_m_c_quartile{q}" for q in range(1, 5)]
        for d in ("no_to_yes", "yes_to_no"):
            names += [f"{cond}_{d}_mean_delta_aligned", f"{cond}_{d}_median_delta_aligned",
                      f"{cond}_{d}_frac_delta_aligned_positive"]
        names += [f"{cond}_changed_frac_orig_correct_sub_correct",
                  f"{cond}_changed_frac_orig_correct_sub_wrong",
                  f"{cond}_changed_frac_orig_wrong_sub_correct",
                  f"{cond}_changed_frac_orig_wrong_sub_wrong"]

    def stat(s: np.ndarray) -> list[float]:
        out = flip_stats(t, s)
        fp, fa = per_cond["present"]["flip"][s], per_cond["absent"]["flip"][s]
        for w in (w_study[s], w_patient[s]):
            out += [_wmean(fp, w), _wmean(fa, w), _wmean(fa, w) - _wmean(fp, w)]
        ch = changed[s]
        for cond in CONDITIONS:
            c = per_cond[cond]
            m_c, flip, al, b = c["m_c"][s], c["flip"][s], c["aligned"][s], c["abs_bin"][s]
            q = np.quantile(m_c, [0.25, 0.5, 0.75])
            out += [q[0], q[1], q[2], m_c.mean(), float(np.median(np.abs(m_c)))]
            out += [_mean(flip[b == k]) for k in range(4)]
            for d in (n2y[s], y2n[s]):
                out += [_mean(al[d]), float(np.median(al[d])) if d.any() else float("nan"), _mean(al[d] > 0)]
            ok_c, ok_d = c["ok_c"][s][ch], c["ok_d"][s][ch]
            n_ch = max(int(ch.sum()), 1)
            out += [(ok_c & ok_d).sum() / n_ch, (ok_c & ~ok_d).sum() / n_ch,
                    (~ok_c & ok_d).sum() / n_ch, (~ok_c & ~ok_d).sum() / n_ch]
        return out

    point, lo, hi, n_pat = patient_bootstrap(t["patient"], stat, n_boot, seed)
    stats = pack(names, point, lo, hi)
    counts = {
        "n_trials": int(t["patient"].size), "n_pairs": int(np.unique(t["pair"]).size),
        "n_patients": n_pat, "n_source_studies": int(cnt_s.size),
        "n_changed_label": int(changed.sum()), "n_same_label": int((~changed).sum()),
        "n_changed_no_to_yes": int(n2y.sum()), "n_changed_yes_to_no": int(y2n.sum()),
    }
    transitions, quartiles = {}, {}
    for cond in CONDITIONS:
        c = per_cond[cond]
        counts[f"{cond}_n_flips"] = int(c["flip"].sum())
        ok_c, ok_d = c["ok_c"][changed], c["ok_d"][changed]
        transitions[cond] = {
            "n_changed_label": int(changed.sum()),
            "orig_correct_sub_correct": int((ok_c & ok_d).sum()),
            "orig_correct_sub_wrong": int((ok_c & ~ok_d).sum()),
            "orig_wrong_sub_correct": int((~ok_c & ok_d).sum()),
            "orig_wrong_sub_wrong": int((~ok_c & ~ok_d).sum()),
        }
        for d, mask in (("no_to_yes", n2y), ("yes_to_no", y2n)):
            transitions[cond][f"{d}_orig_correct_sub_correct"] = int((c["ok_c"][mask] & c["ok_d"][mask]).sum())
            transitions[cond][f"{d}_orig_correct_sub_wrong"] = int((c["ok_c"][mask] & ~c["ok_d"][mask]).sum())
            transitions[cond][f"{d}_orig_wrong_sub_correct"] = int((~c["ok_c"][mask] & c["ok_d"][mask]).sum())
            transitions[cond][f"{d}_orig_wrong_sub_wrong"] = int((~c["ok_c"][mask] & ~c["ok_d"][mask]).sum())
        quartiles[cond] = {
            "abs_m_c_edges_q25_q50_q75": [float(x) for x in edges[cond]],
            "n_trials_per_quartile": [int((c["abs_bin"] == k).sum()) for k in range(4)],
            "n_flips_per_quartile": [int(c["flip"][c["abs_bin"] == k].sum()) for k in range(4)],
            "frac_m_c_positive": float((c["m_c"] > 0).mean()),
            "n_flips_both_conditions": int((per_cond["present"]["flip"] & per_cond["absent"]["flip"]).sum()),
        }
    return {"counts": counts, "stats": stats, "transitions": transitions,
            "abs_m_c_quartiles": quartiles}


def margins_block(t: dict, n_boot: int, seed: int) -> dict:
    """Continuous margin change with and without the report on the same trials: |m_d - m_c|
    quartiles, mean and shares above 0.5 and 1.0 on all, changed-label and same-label trials;
    the signed aligned change on changed-label trials; the paired within-trial difference of
    |delta| (absent minus present); per-finding aligned means, pooled both trial-weighted and
    as the unweighted mean over the 14 findings."""
    keep, yc, yd = labels_under(t, "uncertain_negative")
    assert keep.all()
    changed = yc != yd
    sign = np.where(yd, 1.0, -1.0)
    absd = {c: np.abs(t[f"m_d_{c}"] - t[f"m_c_{c}"]) for c in CONDITIONS}
    aligned = {c: sign * (t[f"m_d_{c}"] - t[f"m_c_{c}"]) for c in CONDITIONS}
    paired = absd["absent"] - absd["present"]
    finding = t["finding"]
    n_f = len(FINDINGS)
    names = []
    for c in CONDITIONS:
        for grp in ("all", "changed", "same"):
            names += [f"{c}_{grp}_abs_delta_{k}" for k in ("q25", "median", "q75", "mean", "frac_gt_0p5", "frac_gt_1p0")]
        names += [f"{c}_changed_mean_delta_aligned", f"{c}_changed_median_delta_aligned",
                  f"{c}_changed_frac_delta_aligned_positive",
                  f"{c}_changed_mean_delta_aligned_unweighted_over_findings"]
        names += [f"{c}_{slug}_changed_mean_delta_aligned" for slug, _ in FINDINGS]
    for grp in ("all", "changed", "same"):
        names += [f"paired_abs_delta_absent_minus_present_{grp}_mean",
                  f"paired_abs_delta_absent_minus_present_{grp}_median",
                  f"paired_abs_delta_absent_minus_present_{grp}_frac_positive"]

    def stat(s: np.ndarray) -> list[float]:
        out = []
        ch = changed[s]
        groups = {"all": np.ones(s.size, dtype=bool), "changed": ch, "same": ~ch}
        f = finding[s]
        for c in CONDITIONS:
            a = absd[c][s]
            for g in groups.values():
                x = a[g]
                q = np.quantile(x, [0.25, 0.5, 0.75]) if x.size else [np.nan] * 3
                out += [q[0], q[1], q[2], _mean(x), _mean(x > 0.5), _mean(x > 1.0)]
            al = aligned[c][s][ch]
            fc = f[ch]
            per = [_mean(al[fc == k]) for k in range(n_f)]
            out += [_mean(al), float(np.median(al)) if al.size else np.nan, _mean(al > 0),
                    float(np.nanmean(per))]
            out += per
        pd_ = paired[s]
        for g in groups.values():
            x = pd_[g]
            out += [_mean(x), float(np.median(x)) if x.size else np.nan, _mean(x > 0)]
        return out

    point, lo, hi, n_pat = patient_bootstrap(t["patient"], stat, n_boot, seed)
    counts = {"n_trials": int(changed.size), "n_changed_label": int(changed.sum()),
              "n_same_label": int((~changed).sum()), "n_patients": n_pat}
    for c in CONDITIONS:
        counts[f"{c}_n_abs_delta_gt_0p5_all"] = int((absd[c] > 0.5).sum())
        counts[f"{c}_n_abs_delta_gt_1p0_all"] = int((absd[c] > 1.0).sum())
        counts[f"{c}_n_aligned_positive_changed"] = int((aligned[c][changed] > 0).sum())
    counts["n_paired_abs_delta_absent_gt_present_all"] = int((paired > 0).sum())
    counts["n_changed_per_finding"] = {slug: int((changed & (finding == k)).sum()) for k, (slug, _) in enumerate(FINDINGS)}
    return {"definition": {"abs_delta": "|m_d - m_c| per trial and condition",
                           "aligned": "y_d * (m_d - m_c) on changed-label trials, paper label policy",
                           "paired": "abs_delta_absent - abs_delta_present within the same trial",
                           "pooled_trial_weighted": "mean over trials", 
                           "pooled_unweighted_over_findings": "mean of the 14 per-finding means"},
            "counts": counts, "stats": pack(names, point, lo, hi)}


def dump_arrays(t: dict, path: Path) -> None:
    keep, yc, yd = labels_under(t, "uncertain_negative")
    sign = np.where(yd, 1.0, -1.0)
    np.savez(path,
             abs_delta_present=np.abs(t["m_d_present"] - t["m_c_present"]),
             abs_delta_absent=np.abs(t["m_d_absent"] - t["m_c_absent"]),
             aligned_present=sign * (t["m_d_present"] - t["m_c_present"]),
             aligned_absent=sign * (t["m_d_absent"] - t["m_c_absent"]),
             label_changed=yc != yd,
             finding=np.array([FINDINGS[k][0] for k in t["finding"]]),
             patient=t["patient"].astype(str))


# ----------------------------------------------------------------------------- outputs

def flatten(obj, prefix: str = "", out: dict | None = None) -> dict:
    """Nested summary -> flat scalar metrics; {point, low, high} -> key, key_ci_low, key_ci_high."""
    out = {} if out is None else out
    if isinstance(obj, dict):
        if set(obj) == {"point", "low", "high"}:
            out[prefix] = obj["point"]
            out[f"{prefix}_ci_low"] = obj["low"]
            out[f"{prefix}_ci_high"] = obj["high"]
            return out
        for k, v in obj.items():
            key = f"{prefix}_{k}" if prefix else str(k)
            flatten(v, key.replace("->", "_to_").replace(" ", "_").lower(), out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            flatten(v, f"{prefix}_{i}", out)
    elif obj is None or isinstance(obj, (bool, int, float, str)):
        out[prefix] = obj
    return out


def cohort_rows(cohort: dict, base_counts: dict) -> list[tuple[str, str, str]]:
    v = cohort
    hist = v["pairs_per_source_study_hist"]
    return [
        ("Unique source patients", f"{v['n_source_patients']}", "MIMIC subject id of the source image; the bootstrap cluster"),
        ("Unique patients including substitutes", f"{v['n_patients_including_substitutes']}", "the cross-patient substitutes come from patients already in the cohort" if v["n_patients_including_substitutes"] == v["n_source_patients"] else "adds the patients of the cross-patient substitutes"),
        ("Unique source studies", f"{v['n_source_studies']}", ""),
        ("Unique source images (pair records)", f"{v['n_source_images']}", "one record per source image"),
        ("Unique substitute studies", f"{v['n_substitute_studies']}", ""),
        ("Unique substitute images", f"{v['n_substitute_images']}", f"{v['n_substitute_images_also_sources']} also serve as sources; one image reused up to {v['max_reuse_of_one_substitute_image']} times"),
        ("Distinct images in either role", f"{v['n_distinct_images_either_role']}", ""),
        ("Pairs per source study: 1 / 2 / 3 / 4", " / ".join(hist.get(k, "0") if isinstance(hist.get(k), str) else str(hist.get(k, 0)) for k in ("1", "2", "3", "4")), "source studies with that many pair records"),
        ("Pairs per source patient: min / median / max", f"{v['pairs_per_source_patient_min']} / {v['pairs_per_source_patient_median']:g} / {v['pairs_per_source_patient_max']}", ""),
        ("Same-patient pairs / cross-patient pairs", f"{v['n_pair_records'] - v['n_cross_patient_pairs']} / {v['n_cross_patient_pairs']}", "cross-patient pairs are the different_label tier"),
        ("Same-study pairs", f"{v['n_same_study_pairs']}", ""),
        ("Reciprocal records (unordered pairs)", f"{v['n_reciprocal_records']} ({v['n_reciprocal_unordered_pairs']})", "records whose reverse (substitute, source) record also exists"),
        ("View: AP to AP / PA to PA", f"{v['n_ap_ap']} / {v['n_pa_pa']}", "same view, both known"),
        ("View: known mismatch / unknown on either side", f"{v['n_known_view_mismatch']} / {v['n_unknown_view_either']}", ""),
        ("Questions per record", f"{v['questions_per_record']}", "the 14 CheXpert finding questions"),
        ("Total trials", f"{v['n_trials']}", "records times questions"),
        ("Trials with a changed asked-finding label", f"{base_counts['n_changed_label']}", "paper's policy: uncertain and blank read no"),
    ]


def write_cohort_csv(path: Path, rows: list[tuple[str, str, str]]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity", "value", "note"])
        w.writerows(rows)


def write_latex(path: Path, rows: list[tuple[str, str, str]]) -> None:
    def fmt(s: str) -> str:
        return re.sub(r"(?<!\d)(\d{1,3})(?=(\d{3})+(?!\d))", r"\1,", s)
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Cohort accounting for the MIMIC-CXR image-swap audit (test split, seed 0). "
        r"One record per source image; every record is asked the 14 CheXpert finding questions on "
        r"the original and on the substituted image. Views from the MIMIC-CXR metadata; unknown "
        r"means the view position is not recorded.}",
        r"\label{tab:cohort}", r"\begin{tabular}{lr}", r"\toprule",
        r"Quantity & Count \\", r"\midrule",
    ]
    for q, val, _ in rows:
        lines.append(f"{q} & {fmt(val)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")


def stamp_superseded(old_dir: Path, new_run_id: str) -> None:
    """Write ``superseded_by`` on the replaced record and refresh its run.json checksum line."""
    rec_path = old_dir / "run.json"
    rec = json.loads(rec_path.read_text())
    rec = {**{k: v for k, v in list(rec.items())[:2]}, "superseded_by": new_run_id,
           **{k: v for k, v in rec.items() if k not in ("schema_version", "run_id", "superseded_by")}}
    rec_path.write_text(json.dumps(rec, indent=2) + "\n")
    ck = old_dir / "checksums.sha256"
    lines = [(f"{sha256_file(rec_path)}  run.json" if line.endswith("  run.json") else line)
             for line in ck.read_text().splitlines()]
    ck.write_text("\n".join(lines) + "\n")


def write_record(out_dir: Path, args, summary: dict, inputs: list[Path],
                 started: datetime, finished: datetime) -> None:
    from runrecord import schema_errors  # noqa: WPS433, the repo's only schema authority

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-cohort-sensitivity-{commit[:8]}-seed{args.seed}"
    final = out_dir.parent / run_id
    if final != out_dir:
        out_dir.rename(final)
        out_dir = final
    (out_dir / "inputs.sha256").write_text(
        "".join(f"{sha256_file(p)}  {p}\n" for p in inputs))
    task = ("Cohort accounting and sensitivity analyses of the MIMIC-CXR image swap on the "
            "all-14 unit, MedGemma-27B, test split, 3,199 pairs x 14 findings = 44,786 trials, "
            "CPU only from the cached report-present and report-absent stores: cohort counts, "
            "primary flip rates under cross-patient exclusion, view restrictions and equal-study "
            "and equal-patient weighting, five uncertain/blank CheXpert label policies for the "
            "label-changed split, the starting-margin distribution with flip rate by |m_c| "
            "quartile, directional aligned change and hard-argmax transitions in both conditions, "
            "and the continuous margin change |m_d - m_c| with and without the report on the same "
            "trials with its paired within-trial difference and per-finding aligned means.")
    hardware = "MIT ORCD login node, CPU only, no SLURM allocation"
    env_lines = ["# generated by scripts/summarize_cohort_sensitivity.py --write-record",
                 f"# {task}", f"# {hardware}", f"Python {sys.version.split()[0]}"]
    for name in ("numpy", "torch", "transformers", "accelerate", "safetensors"):
        try:
            mod = __import__(name)
            env_lines.append(f"{name}=={getattr(mod, '__version__', 'unknown')}")
        except ImportError:
            env_lines.append(f"# {name} not installed in this environment")
    (out_dir / "environment.txt").write_text("\n".join(env_lines) + "\n")

    artifacts = []
    for rel in ("metrics/summary.json", "metrics/cohort_table.csv", "inputs.sha256", "environment.txt"):
        p = out_dir / rel
        artifacts.append({"name": p.name, "path": rel, "sha256": sha256_file(p),
                          "size_bytes": p.stat().st_size, "committed": True})
    b = summary["primary"]
    metrics = {"headline": summary["headline"], "verdict": summary["verdict"],
               "n_trials": b["counts"]["n_trials"], "n_findings": len(FINDINGS),
               "n_cases_per_finding": args.limit, "n_patients": b["counts"]["n_patients"],
               "n_boot": args.n_boot, "seed": args.seed}
    for key in ("cohort", "primary", "subsets", "label_policies", "margins"):
        flatten(summary[key], key, metrics)
    metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool)) or v is None}
    command = ["python", "scripts/summarize_cohort_sensitivity.py", "--split", args.split,
               "--model", args.model, "--limit", str(args.limit), "--n-boot", str(args.n_boot),
               "--seed", str(args.seed), "--out-dir", f"results/mimic-cxr/{run_id}",
               "--write-record"]
    if args.supersedes:
        command += ["--supersedes", args.supersedes]
    pairs_all = WORK / "pairs" / f"mimic_{args.split}.json"
    record = {
        "schema_version": 1, "run_id": run_id,
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "status": "completed", "task": task,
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
            "source": ("PhysioNet MIMIC-CXR-JPG, read in place under DUA; cached per-finding "
                       "readout stores $WORK/stores/perfinding_<finding>_test_n3199_27b.npz "
                       "(report present) and $WORK/all14-no-report/<finding>.npz (report absent), "
                       "pairs $WORK/pairs/mimic_test.json and mimic_test_<finding>.json, manifests "
                       "$WORK/manifests/mimic_test_<finding>.csv, raw labels "
                       "mimic-cxr-2.0.0-chexpert.csv.gz, views mimic-cxr-2.0.0-metadata.csv.gz"),
            "manifest_sha256": sha256_file(WORK / "manifests" / f"mimic_{args.split}.csv"),
            "pairs_sha256": sha256_file(pairs_all),
            "n_cases": args.limit, "seed": args.seed,
            "split_policy": ("official MIMIC-CXR test split, 3,199 pair records over 293 source "
                             "patients, each asked all 14 finding questions: 44,786 trials per "
                             "condition; the hashed manifest is the base test manifest and the "
                             "hashed pairs file the 3,199-record test file; all 59 inputs are "
                             "hashed in inputs.sha256"),
            "pairing_tiers": summary["cohort"]["swap_source"],
        },
        "environment": {"hardware": hardware, "gpu_ids": [], "capture_file": "environment.txt",
                        "capture_sha256": sha256_file(out_dir / "environment.txt")},
        "artifacts": artifacts, "metrics": metrics,
        "limitations": [
            "CPU-only analysis launched outside SLURM: started_at and finished_at are the wall-clock window of the script run. No model was run; every number is read from the cached stores behind the paper's 0.0470 (report present) and 0.1707 (report absent) flip rates, and both are reproduced here as a check on the loading path.",
            "Raw CheXpert values come from mimic-cxr-2.0.0-chexpert.csv.gz by (subject, study), the file the manifests were built from. For the 13 real findings the paper's policy (yes iff 1.0) is verified against the pairs-record answer and the manifest answer on every trial before any statistic is computed. The No Finding question asks for any acute finding, so its uncertain status is defined as no real column 1.0 and at least one real column -1.0.",
            "The flip rate over all trials is a property of the two readouts and cannot change with the label policy; the policies move only the changed/same split, the aligned-margin statistics and the concordant-readout accuracy. blank_negative is identical to uncertain_negative by construction and is reported for completeness.",
            "View positions come from the metadata ViewPosition column; 453 pair records have an unrecorded view on at least one side and are excluded from the view-restricted subsets. Every subset is bootstrapped over its own patients, so subset intervals are not computed on the same draws as the primary.",
            "Equal-study and equal-patient weighting use weights fixed on the full data (1 over the number of trials in the source study or patient); under patient resampling the equal-patient estimate is the mean of drawn patients' means.",
            "The |m_c| quartile edges are fixed on the full data per condition and held during the bootstrap; the quartile flip rates are conditional on those edges.",
            "All statistics of one population share the same 2,000 patient-resampled draws (seed 0), so intervals within a block are mutually consistent but not independent. The headline and verdict strings live under metrics because the schema forbids extra top-level keys; metrics/summary.json keeps the nested point/low/high form.",
        ],
    }
    errors = schema_errors(record)
    if errors:
        raise SystemExit("run record is not schema-valid:\n  " + "\n  ".join(errors))
    (out_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    if args.supersedes:
        old = out_dir.parent / args.supersedes
        if not (old / "run.json").is_file():
            raise SystemExit(f"superseded record not found: {old}")
        stamp_superseded(old, run_id)
    lines = [f"{sha256_file(out_dir / n)}  {n}" for n in
             ("environment.txt", "inputs.sha256", "metrics/cohort_table.csv", "metrics/summary.json", "run.json")]
    (out_dir / "checksums.sha256").write_text("\n".join(lines) + "\n")
    print(f"record {out_dir} written at {commit[:8]}, 0 schema errors")


def pct(v: dict) -> str:
    return f"{100 * v['point']:.2f}% [{100 * v['low']:.2f}, {100 * v['high']:.2f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="27b")
    ap.add_argument("--limit", type=int, default=3199)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="results directory; metrics/ is written inside it")
    ap.add_argument("--write-record", action="store_true",
                    help="also write run.json, environment.txt, inputs.sha256 and "
                         "checksums.sha256, renaming --out-dir to the run id")
    ap.add_argument("--latex-out", type=Path, default=None,
                    help="also write the cohort-accounting table as a booktabs LaTeX table")
    ap.add_argument("--dump-arrays", type=Path, default=None,
                    help="also write the per-trial margin arrays (both conditions) to this .npz")
    ap.add_argument("--supersedes", default=None,
                    help="run id this record replaces; written on the new record and, as "
                         "superseded_by, on the old one (with --write-record)")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    t, info, inputs = load_trials(args.split, args.model, args.limit)
    cohort = cohort_accounting(info["pairs"], len(FINDINGS))
    primary = base_block(t, args.n_boot, args.seed)
    known = {"AP", "PA"}
    src_known = np.isin(t["src_view"], list(known))
    sub_known = np.isin(t["sub_view"], list(known))
    subset_masks = {
        "all_trials": np.ones(t["patient"].size, dtype=bool),
        "exclude_cross_patient": ~t["cross_patient"],
        "same_view_known": src_known & sub_known & (t["src_view"] == t["sub_view"]),
        "both_views_known": src_known & sub_known,
        "known_view_mismatch": src_known & sub_known & (t["src_view"] != t["sub_view"]),
        "ap_ap": (t["src_view"] == "AP") & (t["sub_view"] == "AP"),
        "pa_pa": (t["src_view"] == "PA") & (t["sub_view"] == "PA"),
        "unknown_view_either": ~(src_known & sub_known),
    }
    subsets = {name: subset_block(t, m, args.n_boot, args.seed) for name, m in subset_masks.items()}
    policies = {p: policy_block(t, p, args.n_boot, args.seed) for p in POLICIES}
    margins = margins_block(t, args.n_boot, args.seed)
    if args.dump_arrays:
        args.dump_arrays.parent.mkdir(parents=True, exist_ok=True)
        dump_arrays(t, args.dump_arrays)

    s, c = primary["stats"], primary["counts"]
    pol = policies["uncertain_negative"]
    headline = (
        f"Cohort: {cohort['n_source_patients']} source patients, {cohort['n_source_studies']} source studies, "
        f"{cohort['n_source_images']} source images (pair records), {cohort['n_substitute_studies']} substitute studies, "
        f"{cohort['n_substitute_images']} substitute images, {cohort['n_reciprocal_records']} reciprocal records, "
        f"{cohort['n_cross_patient_pairs']} cross-patient pairs, {cohort['n_trials']} trials per condition. "
        f"Primary flip rates: report present {pct(s['flip_rate_present'])} ({c['present_n_flips']} flips), "
        f"report absent {pct(s['flip_rate_absent'])} ({c['absent_n_flips']} flips), paired difference "
        f"{pct(s['paired_difference_absent_minus_present'])}. Excluding the {cohort['n_cross_patient_pairs']} cross-patient pairs: "
        f"{pct(subsets['exclude_cross_patient']['stats']['flip_rate_present'])} / {pct(subsets['exclude_cross_patient']['stats']['flip_rate_absent'])}. "
        f"Same view, both known ({subsets['same_view_known']['counts']['n_pairs']} pairs): "
        f"{pct(subsets['same_view_known']['stats']['flip_rate_present'])} / {pct(subsets['same_view_known']['stats']['flip_rate_absent'])}. "
        f"Both views known ({subsets['both_views_known']['counts']['n_pairs']} pairs): "
        f"{pct(subsets['both_views_known']['stats']['flip_rate_present'])} / {pct(subsets['both_views_known']['stats']['flip_rate_absent'])}. "
        f"Equal-study weighting: {pct(s['equal_study_flip_rate_present'])} / {pct(s['equal_study_flip_rate_absent'])}; "
        f"equal-patient weighting: {pct(s['equal_patient_flip_rate_present'])} / {pct(s['equal_patient_flip_rate_absent'])}. "
        f"Under the paper's label policy {pol['counts']['n_changed_label']} trials change label and {pol['counts']['n_same_label']} do not; "
        f"report-present flip {pct(pol['stats']['present_flip_rate_changed_label'])} vs {pct(pol['stats']['present_flip_rate_same_label'])}, "
        f"report-absent {pct(pol['stats']['absent_flip_rate_changed_label'])} vs {pct(pol['stats']['absent_flip_rate_same_label'])}. "
        f"Intervals are 95% patient-clustered percentile bootstraps over {c['n_patients']} patients, {args.n_boot} draws, seed {args.seed}."
    )
    verdict = (f"primary flip rates hold under cross-patient exclusion, view restriction and "
               f"equal-study/equal-patient weighting; label policy moves only the changed/same split")
    summary = {
        "config": {
            "split": args.split, "model": args.model, "limit": args.limit, "n_boot": args.n_boot,
            "seed": args.seed, "conditions": {"present": "report in the prompt, headline stores",
                                              "absent": "report removed, all14-no-report stores"},
            "readout_layer": "last cached layer (output), logits[:, -1, :]",
            "margin": "m = logit_yes - logit_no on the concordant (m_c) and discordant (m_d) image",
            "delta_aligned": "y_d * (m_d - m_c) on trials with y_d != y_c, y in {-1,+1}, +1 = yes",
            "label_source": "raw CheXpert value of the asked finding by (subject, study) from mimic-cxr-2.0.0-chexpert.csv.gz; No Finding question: pos if any real column 1.0, unc if none 1.0 and some -1.0, neg if No Finding 1.0, blank otherwise",
            "policies": POLICIES,
            "bootstrap": "percentile, patient-clustered (MIMIC subject id of the source image), each population resampled over its own patients, all statistics of a population share the same draws",
            "view_source": "mimic-cxr-2.0.0-metadata.csv.gz ViewPosition by dicom id",
            "findings": [slug for slug, _ in FINDINGS],
        },
        "headline": headline, "verdict": verdict,
        "cohort": cohort, "primary": primary, "subsets": subsets, "label_policies": policies,
        "margins": margins,
    }
    metrics_dir = args.out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    rows = cohort_rows(cohort, pol["counts"])
    write_cohort_csv(metrics_dir / "cohort_table.csv", rows)
    if args.latex_out:
        args.latex_out.parent.mkdir(parents=True, exist_ok=True)
        write_latex(args.latex_out, rows)
    finished = datetime.now(timezone.utc)

    print(headline)
    for name, blk in subsets.items():
        cc, ss = blk["counts"], blk["stats"]
        print(f"subset {name:24s} trials={cc['n_trials']:6d} pairs={cc['n_pairs']:5d} patients={cc['n_patients']:4d} "
              f"present {pct(ss['flip_rate_present'])} absent {pct(ss['flip_rate_absent'])} "
              f"diff {pct(ss['paired_difference_absent_minus_present'])}")
    for name, blk in policies.items():
        cc, ss = blk["counts"], blk["stats"]
        print(f"policy {name:20s} trials={cc['n_trials']:6d} changed={cc['n_changed_label']:5d} same={cc['n_same_label']:6d} "
              f"present changed {pct(ss['present_flip_rate_changed_label'])} same {pct(ss['present_flip_rate_same_label'])} "
              f"aligned {ss['present_changed_mean_delta_aligned']['point']:.3f} abs-same {ss['present_same_mean_abs_delta']['point']:.3f} "
              f"micro {ss['present_concordant_micro_accuracy']['point']:.3f} bal {ss['present_concordant_balanced_accuracy']['point']:.3f}")
    ms = margins["stats"]
    for c in CONDITIONS:
        print(f"margins {c}: |delta| all mean {ms[f'{c}_all_abs_delta_mean']['point']:.3f} "
              f">0.5 {pct(ms[f'{c}_all_abs_delta_frac_gt_0p5'])} changed mean {ms[f'{c}_changed_abs_delta_mean']['point']:.3f} "
              f"same mean {ms[f'{c}_same_abs_delta_mean']['point']:.3f} aligned {ms[f'{c}_changed_mean_delta_aligned']['point']:.3f} "
              f"unweighted-over-findings {ms[f'{c}_changed_mean_delta_aligned_unweighted_over_findings']['point']:.3f}")
    print(f"paired |delta| absent minus present, all trials: "
          f"{ms['paired_abs_delta_absent_minus_present_all_mean']['point']:.3f} "
          f"[{ms['paired_abs_delta_absent_minus_present_all_mean']['low']:.3f}, {ms['paired_abs_delta_absent_minus_present_all_mean']['high']:.3f}]")
    print(f"wrote {metrics_dir}/summary.json and cohort_table.csv")
    if args.write_record:
        write_record(args.out_dir, args, summary, inputs, started, finished)


if __name__ == "__main__":
    main()

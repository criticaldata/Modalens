#!/usr/bin/env python3
"""Composition of the MIMIC-CXR image-swap pairs: who the substitute is, and how far away.

The paper's pairing numbers (swap tiers, time gap between the source and the substitute
study, view-position cross-table, how many CheXpert labels differ, reuse and reciprocity
of substitutes) were first computed in a scratch script and quoted from its output. This
script recomputes them from the pairs file and the MIMIC-CXR release metadata so that
every quoted number has a committed run record behind it. No model is run and no readout
store is read; the analysis is CPU only and finishes in seconds.

Inputs, all read-only:

* ``--pairs``: the 3,199-record test pairs file (``$WORK/pairs/mimic_test.json``). Each
  record carries the source image (``concordant_image_id``), the substitute image
  (``discordant_image_id``), ``swap_source`` (the tier of the pairing that produced the
  substitute), the source ``label`` (pipe-joined positive CheXpert findings) and the
  ``answer`` / ``discordant_answer`` to the asked finding.
* ``--metadata``: the directory holding ``mimic-cxr-2.0.0-metadata.csv.gz`` (subject,
  study, StudyDate, StudyTime, ViewPosition by dicom id) and
  ``mimic-cxr-2.0.0-chexpert.csv.gz`` (the 14 CheXpert columns by subject and study).

Definitions:

* same-patient: the two images' ``subject_id`` in the metadata file agree. This is the
  ``same_patient`` tier of the pairing; the ``different_label`` tier is the cross-patient
  fallback taken only when the source patient has no other study in the pool. The subject
  and study embedded in each image path are checked against the metadata on every record.
* time gap: ``StudyDate`` + ``StudyTime`` of the substitute study minus the source study,
  in days; reported as absolute days over the same-patient pairs only, since MIMIC date
  shifts are per patient and a cross-patient gap means nothing.
* view: the metadata ``ViewPosition`` column; blank is reported as ``unknown`` and kept
  apart from AP and PA rather than folded into either.
* labels differing: the number of the 14 CheXpert columns whose positive status (value
  ``1.0``) differs between the source study and the substitute study, with ``No Finding``
  dropped whenever any other column is positive, which is the label rule the manifests were
  built with (``modalens.datasets.mimic_cxr``). The derived source set is checked against
  the pairs-record ``label`` on every record before anything is counted.
* reuse and reciprocity: how many distinct images and studies serve as substitutes, the
  largest number of records one substitute serves, and how many records have their
  reverse (substitute, source) record also present.

Outputs under ``--out-dir``: ``metrics/summary.json`` (the numbers, nested, with the
histograms) and ``metrics/per_pair.csv`` (one row per pair record: dicom and study ids of
both images, tier, signed and absolute gap in days, both views, number of differing
labels, whether the asked-finding answer changes). No report text and no file path is
written to either.

Usage::

    python scripts/summarize_pairing_composition.py --pairs $WORK/pairs/mimic_test.json \\
        --metadata /path/to/mimic-cxr-labels --out-dir results/mimic-cxr/<run>
    python scripts/summarize_pairing_composition.py ... --write-record \\
        --manifest $WORK/manifests/mimic_test.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import statistics
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

CHEXPERT_LABELS = (
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum",
    "Fracture", "Lung Lesion", "Lung Opacity", "Pleural Effusion", "Pleural Other",
    "Pneumonia", "Pneumothorax", "Support Devices", "No Finding",
)
METADATA_FILE = "mimic-cxr-2.0.0-metadata.csv.gz"
CHEXPERT_FILE = "mimic-cxr-2.0.0-chexpert.csv.gz"
SECONDS_PER_DAY = 86400.0
UNKNOWN_VIEW = "unknown"
# MIMIC-CXR-JPG layout: .../p<subject prefix>/p<subject>/s<study>/<dicom>.jpg
PATH_IDS = re.compile(r"/p(\d+)/s(\d+)/([0-9a-f-]+)\.jpg$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def path_ids(image_id: str) -> tuple[str, str, str]:
    """(subject_id, study_id, dicom_id) as embedded in a MIMIC-CXR-JPG image path."""
    m = PATH_IDS.search(image_id)
    if m is None:
        raise SystemExit(f"image path does not follow the MIMIC-CXR-JPG layout: {image_id}")
    return m.group(1), m.group(2), m.group(3)


# ----------------------------------------------------------------------------- inputs

def load_pairs(path: Path) -> list[dict]:
    pairs = json.loads(path.read_text())
    if not isinstance(pairs, list) or not pairs:
        raise SystemExit(f"{path} is not a non-empty list of pair records")
    needed = ("concordant_image_id", "discordant_image_id", "swap_source", "label",
              "answer", "discordant_answer")
    missing = [k for k in needed if k not in pairs[0]]
    if missing:
        raise SystemExit(f"{path} records lack {missing}")
    return pairs


def load_metadata(path: Path, dicom_ids: set[str]) -> dict[str, dict]:
    """Metadata rows for the dicom ids in play, keyed by dicom id."""
    meta = {}
    with gzip.open(path, "rt", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["dicom_id"] in dicom_ids:
                meta[row["dicom_id"]] = row
    absent = dicom_ids - set(meta)
    if absent:
        raise SystemExit(f"{len(absent)} dicom ids are not in {path.name}: {sorted(absent)[:3]}")
    return meta


def load_chexpert(path: Path, keys: set[tuple[str, str]]) -> dict[tuple[str, str], dict]:
    """CheXpert rows for the (subject, study) keys in play."""
    chex = {}
    with gzip.open(path, "rt", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["subject_id"], row["study_id"])
            if key in keys:
                chex[key] = row
    absent = keys - set(chex)
    if absent:
        raise SystemExit(f"{len(absent)} studies are not in {path.name}: {sorted(absent)[:3]}")
    return chex


def study_datetime(row: dict) -> datetime:
    """StudyDate is YYYYMMDD; StudyTime is HHMMSS with an optional fraction and may drop
    leading zeros, so it is truncated to whole seconds and left-padded."""
    t = row["StudyTime"].split(".")[0].zfill(6)
    return datetime.strptime(row["StudyDate"] + t, "%Y%m%d%H%M%S")


def positive_findings(row: dict) -> frozenset[str]:
    """The manifests' label rule: a column is positive iff it reads 1.0, and No Finding is
    dropped whenever any other column is positive."""
    positive = {f for f in CHEXPERT_LABELS if row.get(f, "") == "1.0"}
    if "No Finding" in positive and len(positive) > 1:
        positive.discard("No Finding")
    return frozenset(positive)


def view_of(row: dict) -> str:
    return row["ViewPosition"] or UNKNOWN_VIEW


# ----------------------------------------------------------------------------- analysis

def quantile_summary(xs: list[float]) -> dict:
    xs = sorted(xs)
    n = len(xs)
    q = statistics.quantiles(xs, n=4)
    return {
        "n": n, "min": xs[0], "q1": q[0], "median": statistics.median(xs), "q3": q[2],
        "mean": statistics.fmean(xs), "max": xs[-1],
        "n_lt_1d": sum(x < 1 for x in xs), "frac_lt_1d": sum(x < 1 for x in xs) / n,
        "n_lt_7d": sum(x < 7 for x in xs), "frac_lt_7d": sum(x < 7 for x in xs) / n,
        "n_lt_30d": sum(x < 30 for x in xs), "frac_lt_30d": sum(x < 30 for x in xs) / n,
        "n_gt_365d": sum(x > 365 for x in xs), "frac_gt_365d": sum(x > 365 for x in xs) / n,
    }


def hist(counter: Counter) -> dict[str, int]:
    return {str(k): counter[k] for k in sorted(counter)}


def analyze(pairs: list[dict], meta: dict[str, dict],
            chex: dict[tuple[str, str], dict]) -> tuple[dict, list[dict]]:
    rows: list[dict] = []
    tiers = Counter(p["swap_source"] for p in pairs)
    n_same_patient = n_same_study = 0
    abs_gaps: list[float] = []
    signed_gaps: list[float] = []
    earlier = later = identical = same_day = 0
    crosstab: Counter = Counter()
    source_views: Counter = Counter()
    ndiff: list[int] = []
    n_unlabelled_substitute = 0
    n_answer_changes = 0
    substitute_images: Counter = Counter()
    substitute_studies: Counter = Counter()
    source_studies: Counter = Counter()
    source_images: set[str] = set()
    source_patients: set[str] = set()
    all_patients: set[str] = set()
    ordered_images: set[tuple[str, str]] = set()
    ordered_studies: set[tuple[str, str]] = set()

    for p in pairs:
        a_sub, a_study, a_dicom = path_ids(p["concordant_image_id"])
        b_sub, b_study, b_dicom = path_ids(p["discordant_image_id"])
        a, b = meta[a_dicom], meta[b_dicom]
        for tag, row, sub, study in (("source", a, a_sub, a_study), ("substitute", b, b_sub, b_study)):
            if (row["subject_id"], row["study_id"]) != (sub, study):
                raise SystemExit(f"{tag} image path and metadata disagree on subject/study "
                                 f"for dicom {row['dicom_id']}")
        src_pos = positive_findings(chex[(a_sub, a_study)])
        sub_pos = positive_findings(chex[(b_sub, b_study)])
        recorded = frozenset(p["label"].split("|")) if p["label"] else frozenset()
        if src_pos != recorded:
            raise SystemExit(f"derived positive set {sorted(src_pos)} differs from the pairs-record "
                             f"label {sorted(recorded)} for dicom {a_dicom}")

        same_patient = a_sub == b_sub
        n_same_patient += same_patient
        n_same_study += a_study == b_study
        source_patients.add(a_sub)
        all_patients.update((a_sub, b_sub))
        source_images.add(a_dicom)
        source_studies[a_study] += 1
        substitute_images[b_dicom] += 1
        substitute_studies[b_study] += 1
        ordered_images.add((a_dicom, b_dicom))
        ordered_studies.add((a_study, b_study))

        gap: float | None = None
        if same_patient:
            gap = (study_datetime(b) - study_datetime(a)).total_seconds() / SECONDS_PER_DAY
            signed_gaps.append(gap)
            abs_gaps.append(abs(gap))
            same_day += a["StudyDate"] == b["StudyDate"]
            if gap < 0:
                earlier += 1
            elif gap > 0:
                later += 1
            else:
                identical += 1

        va, vb = view_of(a), view_of(b)
        crosstab[(va, vb)] += 1
        source_views[va] += 1

        k = sum((f in src_pos) != (f in sub_pos) for f in CHEXPERT_LABELS)
        ndiff.append(k)
        n_unlabelled_substitute += not sub_pos
        changed = p["answer"] != p["discordant_answer"]
        n_answer_changes += changed

        rows.append({
            "source_dicom_id": a_dicom, "source_study_id": a_study,
            "substitute_dicom_id": b_dicom, "substitute_study_id": b_study,
            "swap_source": p["swap_source"], "same_patient": str(same_patient).lower(),
            "gap_days": "" if gap is None else f"{gap:.4f}",
            "abs_gap_days": "" if gap is None else f"{abs(gap):.4f}",
            "source_view": va, "substitute_view": vb,
            "n_labels_differing": k, "answer_changed": str(changed).lower(),
        })

    n = len(pairs)
    known = {(va, vb): c for (va, vb), c in crosstab.items()
             if UNKNOWN_VIEW not in (va, vb)}
    n_known = sum(known.values())
    n_same_view_known = sum(c for (va, vb), c in known.items() if va == vb)
    diff_counts = Counter(ndiff)
    n_reciprocal_records = sum(1 for a_id, b_id in ordered_images if (b_id, a_id) in ordered_images)
    n_reciprocal_studies = sum(1 for a_id, b_id in ordered_studies if (b_id, a_id) in ordered_studies)
    pairs_per_study = Counter(source_studies.values())

    gaps = quantile_summary(abs_gaps) if abs_gaps else {"n": 0}
    summary = {
        "tiers": dict(sorted(tiers.items())),
        "cohort": {
            "n_pairs": n,
            "n_source_patients": len(source_patients),
            "n_patients_including_substitutes": len(all_patients),
            "n_same_patient": n_same_patient,
            "n_cross_patient": n - n_same_patient,
            "n_same_study": n_same_study,
            "n_source_images": len(source_images),
            "n_source_studies": len(source_studies),
            "n_source_studies_with_gt1_pair": sum(1 for c in source_studies.values() if c > 1),
            "pairs_per_source_study_hist": hist(pairs_per_study),
        },
        "time_gap_days": {
            **gaps,
            "substitute_earlier": earlier, "substitute_later": later,
            "identical_timestamp": identical, "same_calendar_day": same_day,
            "signed_min": min(signed_gaps) if signed_gaps else None,
            "signed_median": statistics.median(signed_gaps) if signed_gaps else None,
            "signed_mean": statistics.fmean(signed_gaps) if signed_gaps else None,
            "signed_max": max(signed_gaps) if signed_gaps else None,
        },
        "views": {
            "crosstab": {f"{va}_to_{vb}": c for (va, vb), c in sorted(crosstab.items())},
            "source_views": dict(sorted(source_views.items())),
            "n_known_both": n_known,
            "n_same_view_known": n_same_view_known,
            "frac_same_view_known": n_same_view_known / n_known if n_known else None,
            "n_known_mismatch": n_known - n_same_view_known,
            "n_unknown_either": n - n_known,
        },
        "labels_differing": {
            "n0": diff_counts[0], "n1": diff_counts[1], "n2": diff_counts[2],
            "n3plus": sum(c for k, c in diff_counts.items() if k >= 3),
            "min": min(ndiff), "median": statistics.median(ndiff),
            "mean": statistics.fmean(ndiff), "max": max(ndiff),
            "hist": hist(diff_counts),
            "n_substitute_unlabelled": n_unlabelled_substitute,
            "n_answer_changes": n_answer_changes,
            "frac_answer_changes": n_answer_changes / n,
        },
        "reuse": {
            "n_distinct_substitute_images": len(substitute_images),
            "n_distinct_substitute_studies": len(substitute_studies),
            "max_image_reuse": max(substitute_images.values()),
            "max_study_reuse": max(substitute_studies.values()),
            "image_reuse_hist": hist(Counter(substitute_images.values())),
            "study_reuse_hist": hist(Counter(substitute_studies.values())),
            "n_substitute_images_also_sources": sum(1 for d in substitute_images if d in source_images),
            "n_reciprocal_records": n_reciprocal_records,
            "n_reciprocal_unordered_pairs": n_reciprocal_records // 2,
            "n_reciprocal_study_pairs_unordered": n_reciprocal_studies // 2,
        },
    }
    summary["headline"] = headline(summary)
    summary["verdict"] = verdict(summary)
    return summary, rows


def headline(s: dict) -> str:
    c, t, v, l, r = s["cohort"], s["time_gap_days"], s["views"], s["labels_differing"], s["reuse"]
    ct = v["crosstab"]
    return (
        f"{c['n_pairs']:,} pair records over {c['n_source_patients']} source patients: "
        f"{c['n_same_patient']:,} same-patient and {c['n_cross_patient']} cross-patient substitutes, "
        f"{c['n_same_study']} same-study. Same-patient time gap in days: median {t['median']:.1f} "
        f"(Q1 {t['q1']:.1f}, Q3 {t['q3']:.1f}, mean {t['mean']:.1f}, min {t['min']:.3f}, max {t['max']:,.1f}); "
        f"substitute earlier in {t['substitute_earlier']:,} and later in {t['substitute_later']:,}; "
        f"under 1 day {100 * t['frac_lt_1d']:.1f}%, under 7 days {100 * t['frac_lt_7d']:.1f}%, "
        f"under 30 days {100 * t['frac_lt_30d']:.1f}%, over 365 days {100 * t['frac_gt_365d']:.1f}%. "
        f"Views: AP-AP {ct.get('AP_to_AP', 0):,}, AP-PA {ct.get('AP_to_PA', 0):,}, "
        f"PA-PA {ct.get('PA_to_PA', 0):,}, PA-AP {ct.get('PA_to_AP', 0):,}, "
        f"unknown on either side {v['n_unknown_either']:,}; same view {v['n_same_view_known']:,} of "
        f"{v['n_known_both']:,} with both known. CheXpert positive labels differing: none {l['n0']}, "
        f"one {l['n1']}, two {l['n2']}, three or more {l['n3plus']:,} (median {l['median']:g}, "
        f"mean {l['mean']:.2f}); asked-finding answer changes in {l['n_answer_changes']:,} of {c['n_pairs']:,}. "
        f"Reuse: {r['n_distinct_substitute_images']:,} distinct substitute images and "
        f"{r['n_distinct_substitute_studies']:,} substitute studies, one image serving up to "
        f"{r['max_image_reuse']} records and one study up to {r['max_study_reuse']}, "
        f"{r['n_reciprocal_records']} records with a reciprocal record; {c['n_source_studies']:,} source "
        f"studies, {c['n_source_studies_with_gt1_pair']} with more than one pair record."
    )


def verdict(s: dict) -> str:
    c, t, v, l = s["cohort"], s["time_gap_days"], s["views"], s["labels_differing"]
    return (f"same-patient substitutes in {c['n_same_patient']:,} of {c['n_pairs']:,} records, "
            f"median {t['median']:.0f} days from the source study, same view in "
            f"{100 * v['frac_same_view_known']:.1f}% of known-view pairs, three or more labels "
            f"differing in {100 * l['n3plus'] / c['n_pairs']:.1f}%")


# ----------------------------------------------------------------------------- outputs

PER_PAIR_COLUMNS = ("source_dicom_id", "source_study_id", "substitute_dicom_id",
                    "substitute_study_id", "swap_source", "same_patient", "gap_days",
                    "abs_gap_days", "source_view", "substitute_view", "n_labels_differing",
                    "answer_changed")


def write_per_pair_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PER_PAIR_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def flatten(obj, prefix: str = "", out: dict | None = None) -> dict:
    """Nested summary -> flat scalar metrics, keys lower-cased and joined with underscores."""
    out = {} if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}_{k}" if prefix else str(k)
            flatten(v, key.replace(" ", "_").lower(), out)
    elif obj is None or isinstance(obj, (bool, int, float, str)):
        out[prefix] = obj
    return out


def write_record(out_dir: Path, args, summary: dict, inputs: list[Path],
                 started: datetime, finished: datetime) -> Path:
    from runrecord import schema_errors  # noqa: WPS433, the repo's only schema authority

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-pairing-composition-{commit[:8]}-seed{args.seed}"
    final = out_dir.parent / run_id
    if final != out_dir:
        out_dir.rename(final)
        out_dir = final
    (out_dir / "inputs.sha256").write_text(
        "".join(f"{sha256_file(p)}  {p}\n" for p in inputs))
    c = summary["cohort"]
    task = (f"Composition of the MIMIC-CXR image-swap pairs, test split, {c['n_pairs']:,} pair "
            f"records over {c['n_source_patients']} source patients, CPU only from the pairs file "
            "and the MIMIC-CXR release metadata: swap tiers, time gap between the source and the "
            "substitute study for same-patient pairs, view-position cross-table, number of "
            "CheXpert positive labels differing per pair and asked-finding answer changes, and "
            "reuse and reciprocity of substitute images and studies.")
    env_lines = ["# generated by scripts/summarize_pairing_composition.py --write-record",
                 f"# {task}", f"# {args.hardware}", f"Python {sys.version.split()[0]}"]
    for name in ("numpy", "torch", "transformers", "accelerate", "safetensors"):
        try:
            mod = __import__(name)
            env_lines.append(f"{name}=={getattr(mod, '__version__', 'unknown')}")
        except ImportError:
            env_lines.append(f"# {name} not installed in this environment")
    (out_dir / "environment.txt").write_text("\n".join(env_lines) + "\n")

    artifacts = []
    for rel in ("metrics/summary.json", "metrics/per_pair.csv", "inputs.sha256", "environment.txt"):
        p = out_dir / rel
        artifacts.append({"name": p.name, "path": rel, "sha256": sha256_file(p),
                          "size_bytes": p.stat().st_size, "committed": True})
    metrics = {"headline": summary["headline"], "verdict": summary["verdict"], "seed": args.seed}
    for key in ("tiers", "cohort", "time_gap_days", "views", "labels_differing", "reuse"):
        flatten(summary[key], key, metrics)
    metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool)) or v is None}
    command = ["python", "scripts/summarize_pairing_composition.py",
               "--pairs", str(args.pairs), "--metadata", str(args.metadata),
               "--out-dir", f"results/mimic-cxr/{run_id}", "--seed", str(args.seed),
               "--write-record", "--manifest", str(args.manifest)]
    record = {
        "schema_version": 1, "run_id": run_id,
        "status": "completed", "task": task,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit, "command": command,
        "model": {"name": "n/a (no model run; pairs file and MIMIC-CXR release metadata only)",
                  "revision": "n/a (no model run)"},
        "method": {"readout": "n/a: CPU-only pairs-file audit, no model forward pass",
                   "lens_checkpoint": None, "lens_checkpoint_sha256": None,
                   "prompt_version": "n/a",
                   "answer_labels": ["yes", "no"]},
        "dataset": {
            "name": "mimic-cxr",
            "source": ("PhysioNet MIMIC-CXR-JPG, read in place under DUA; pairs "
                       f"$WORK/pairs/{args.pairs.name}, release metadata {METADATA_FILE} "
                       f"(subject, study, StudyDate, StudyTime, ViewPosition) and labels "
                       f"{CHEXPERT_FILE}; no image and no report is read"),
            "manifest_sha256": sha256_file(args.manifest),
            "pairs_sha256": sha256_file(args.pairs),
            "n_cases": c["n_pairs"], "seed": args.seed,
            "split_policy": (f"official MIMIC-CXR test split, {c['n_pairs']:,} pair records over "
                             f"{c['n_source_patients']} source patients, pairing seed {args.seed} "
                             "(same-patient other-study substitute first, cross-patient "
                             "different-label fallback, no random fallback); the hashed manifest is "
                             "the base test manifest the pairs were built from and the hashed pairs "
                             "file the test file this script read; the three files read are hashed "
                             "in inputs.sha256"),
            "pairing_tiers": summary["tiers"],
        },
        "environment": {"hardware": args.hardware, "gpu_ids": [], "capture_file": "environment.txt",
                        "capture_sha256": sha256_file(out_dir / "environment.txt")},
        "artifacts": artifacts, "metrics": metrics,
        "limitations": [
            "CPU-only analysis launched outside SLURM: started_at and finished_at are the wall-clock window of the script run. No model was run and no readout store was read; every number is a property of the pairs file and the MIMIC-CXR release metadata, so the model and method blocks are n/a placeholders the schema requires.",
            "The pairs file is the 3,199-record test file whose swaps the 14 per-finding files share record for record; the hashed manifest is the base test manifest the pairs were built from, hashed for provenance and not read by this script.",
            "Time gaps use StudyDate and StudyTime from the metadata file. MIMIC-CXR dates are shifted per patient, so a gap is meaningful within a patient only and is reported over the same-patient pairs; the cross-patient pairs have no gap.",
            f"View positions come from the metadata ViewPosition column; {summary['views']['n_unknown_either']} pair records have an unrecorded view on at least one side and are kept apart as unknown. Those images passed the frontal-only filter because it drops only recorded non-frontal views, so the metadata cannot rule out a lateral among them.",
            "Labels differing counts positive status (CheXpert 1.0 against anything else) over the 14 columns with No Finding dropped when another column is positive, the rule the manifests use; uncertain (-1.0) and blank both read as not positive. The derived source set is checked against the pairs-record label on every record.",
            "The headline and verdict strings live under metrics because the schema forbids extra top-level keys; metrics/summary.json keeps the nested form with the histograms.",
        ],
    }
    errors = schema_errors(record)
    if errors:
        raise SystemExit("run record is not schema-valid:\n  " + "\n  ".join(errors))
    (out_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    lines = [f"{sha256_file(out_dir / n)}  {n}" for n in
             ("environment.txt", "inputs.sha256", "metrics/per_pair.csv", "metrics/summary.json", "run.json")]
    (out_dir / "checksums.sha256").write_text("\n".join(lines) + "\n")
    print(f"record {out_dir} written at {commit[:8]}, 0 schema errors")
    return out_dir


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, required=True, help="pairs file, e.g. $WORK/pairs/mimic_test.json")
    ap.add_argument("--metadata", type=Path, required=True,
                    help=f"directory holding {METADATA_FILE} and {CHEXPERT_FILE}")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="writes metrics/summary.json and metrics/per_pair.csv here")
    ap.add_argument("--seed", type=int, default=0,
                    help="the pairing seed the pairs file was built with; part of the run id")
    ap.add_argument("--write-record", action="store_true",
                    help="also write run.json, environment.txt, inputs.sha256 and "
                         "checksums.sha256, renaming --out-dir to the run id")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="with --write-record: the manifest the pairs were built from, hashed "
                         "into dataset.manifest_sha256 and not read")
    ap.add_argument("--hardware", default="MIT ORCD login node, CPU only, no SLURM allocation")
    args = ap.parse_args()
    if args.write_record and args.manifest is None:
        ap.error("--write-record needs --manifest")
    started = datetime.now(timezone.utc)

    metadata_path = args.metadata / METADATA_FILE
    chexpert_path = args.metadata / CHEXPERT_FILE
    for p in (args.pairs, metadata_path, chexpert_path):
        if not p.is_file():
            raise SystemExit(f"input not found: {p}")
    pairs = load_pairs(args.pairs)
    ids = [path_ids(p[k]) for p in pairs for k in ("concordant_image_id", "discordant_image_id")]
    meta = load_metadata(metadata_path, {d for _, _, d in ids})
    chex = load_chexpert(chexpert_path, {(s, st) for s, st, _ in ids})
    summary, rows = analyze(pairs, meta, chex)
    summary = {
        "config": {"pairs_file": args.pairs.name, "metadata_files": [METADATA_FILE, CHEXPERT_FILE],
                   "n_records": len(pairs), "seed": args.seed,
                   "label_rule": "positive iff CheXpert 1.0; No Finding dropped when another column is positive",
                   "gap_rule": "substitute StudyDate+StudyTime minus source, days, same-patient pairs only",
                   "view_rule": f"metadata ViewPosition, blank reported as {UNKNOWN_VIEW}"},
        **summary,
    }
    metrics_dir = args.out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_per_pair_csv(metrics_dir / "per_pair.csv", rows)
    finished = datetime.now(timezone.utc)
    print(summary["headline"])
    print(f"wrote {metrics_dir}/summary.json and per_pair.csv")
    if args.write_record:
        write_record(args.out_dir, args, summary, [args.pairs, metadata_path, chexpert_path],
                     started, finished)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""EXP-M27 #84: view-position robustness (PA vs AP), a split of existing cached results.

The ingest already keeps only frontal PA/AP views (the DA-09 view filter); this asks
whether the two core metrics -- the frozen probe's accuracy and the trajectory-derived
commitment layer -- are stable across that split, or whether pooling PA and AP together
was hiding a view-specific artifact. No new model runs: reuses the frozen probe recipe
(``fit_probe_pool``, imported not re-derived) on the SAME 4-finding pool / patient-grouped
split every other CPU driver in this project uses, and joins each case's real
``ViewPosition`` from the official MIMIC-CXR metadata CSV by ``dicom_id`` (the ingest itself
does not persist ``ViewPosition`` past the frontal-only filter, so this is a fresh join, not
a re-derivation of something already in the cache).

CPU only. Reads cached residual stores + the metadata CSV; no model load, no GPU.
"""

from __future__ import annotations

import argparse
import gzip
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_frozen_protocol_stats import (  # noqa: E402
    PROBE_FINDINGS,
    PROBE_LAYER,
    _auroc,
    _resolve_patients,
    fit_probe_pool,
    patient_cluster_bootstrap,
)

from modalens.probe import patient_grouped_split  # noqa: E402
from modalens.trajectory import analyze_case, partition_commitment  # noqa: E402

_DICOM_RE = re.compile(r"([0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8})")
FRONTAL_VIEWS = ("PA", "AP")


def dicom_id_of(image_path: str) -> str | None:
    match = _DICOM_RE.search(image_path or "")
    return match.group(1) if match else None


def load_view_positions(metadata_gz: Path) -> dict[str, str]:
    views = {}
    with gzip.open(metadata_gz, "rt") as f:
        for row in csv.DictReader(f):
            views[row["dicom_id"]] = row["ViewPosition"]
    return views


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stores-dir", type=Path,
                     default=Path("/orcd/pool/005/sebasmos/modalens-runs/stores"))
    ap.add_argument("--pairs-dir", type=Path,
                     default=Path("/orcd/pool/005/sebasmos/modalens-runs/pairs"))
    ap.add_argument("--metadata", type=Path,
                     default=Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/"
                                  "mimic-cxr-2.0.0-metadata.csv.gz"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--variant", default="27b")
    ap.add_argument("--test-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--commit-threshold", type=float, default=0.05)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    pairs_by_finding: dict[str, list[dict]] = {}
    for finding in PROBE_FINDINGS:
        p = args.pairs_dir / f"mimic_{args.split}_{finding}.json"
        if not p.is_file():
            raise SystemExit(f"missing pairs file for the probe pool: {p}")
        pairs_by_finding[finding] = json.loads(p.read_text())

    resid_stores = [
        args.stores_dir / f"perfinding_{finding}_{args.split}_n3199_{args.variant}_resid.npz"
        for finding in PROBE_FINDINGS
    ]
    for s in resid_stores:
        if not s.is_file():
            raise SystemExit(f"missing residual store: {s}")

    print("loading view positions from the official metadata CSV...", flush=True)
    view_of_dicom = load_view_positions(args.metadata)

    # The EXACT recipe #93/#95/#161/#273 already committed to: pool the 4-finding stores,
    # patient-grouped split (test_fraction, seed), fit ONLY at PROBE_LAYER. Reused via
    # import, not re-derived, so this driver's test fold is the SAME fold every other
    # frozen-probe number in this project is scored on.
    X_test, y_test, patients_test, probe = fit_probe_pool(
        resid_stores, pairs_by_finding, threshold=0.05, seed=args.seed,
        test_fraction=args.test_fraction, layer=PROBE_LAYER,
    )
    scores_test = probe.predict_proba(X_test)
    print(f"probe test fold: {len(y_test)} cases, {len(set(patients_test.tolist()))} patients",
          flush=True)

    # Recover the SAME global test-fold case_ids (fit_probe_pool returns only X/y/patients),
    # so every case here is keyed to a real concordant_image_id -> dicom_id -> ViewPosition,
    # not assumed.
    case_ids_all, patients_all, image_ids_all = [], [], []
    for finding, store_path in zip(PROBE_FINDINGS, resid_stores):
        data = np.load(store_path, allow_pickle=True)
        cids = [str(c) for c in data["case_ids"]]
        case_ids_all.extend(cids)
        patients_all.extend(_resolve_patients(cids, pairs_by_finding[finding]).tolist())
        by_case = {r["case_id"]: r for r in pairs_by_finding[finding]}
        image_ids_all.extend(by_case[c]["concordant_image_id"] for c in cids)
    case_ids_all = np.array(case_ids_all, dtype=object)
    patients_all = np.array(patients_all, dtype=object)
    image_ids_all = np.array(image_ids_all, dtype=object)

    _, test_idx = patient_grouped_split(patients_all, test_fraction=args.test_fraction,
                                         seed=args.seed)
    assert len(test_idx) == len(y_test), "test-fold recompute size mismatch vs fit_probe_pool"
    assert np.array_equal(patients_all[test_idx], patients_test), (
        "recomputed test fold does not match fit_probe_pool's own test fold; the split must "
        "be byte-identical for the view-position join to land on the right cases"
    )
    test_case_ids = case_ids_all[test_idx]
    test_image_ids = image_ids_all[test_idx]

    dicom_ids = np.array([dicom_id_of(img) for img in test_image_ids], dtype=object)
    view_positions = np.array(
        [view_of_dicom.get(d, "UNKNOWN") if d else "UNKNOWN" for d in dicom_ids], dtype=object
    )
    n_unresolved = int((view_positions == "UNKNOWN").sum())
    if n_unresolved:
        print(f"note: {n_unresolved}/{len(view_positions)} test cases had no dicom_id match "
              f"in the metadata CSV (excluded from the per-view breakdown)", flush=True)
    n_non_frontal = int(np.isin(view_positions, FRONTAL_VIEWS, invert=True).sum() - n_unresolved)
    if n_non_frontal:
        print(f"note: {n_non_frontal} test cases resolved to a non-PA/AP view despite the "
              f"ingest's frontal-only filter (excluded)", flush=True)

    # Trajectory-derived commitment layer needs the SAME cases' cached logit-lens readouts
    # (concordant/discordant trajectories), not just the probe's residual-only test fold.
    readout_data = {
        finding: np.load(
            args.stores_dir / f"perfinding_{finding}_{args.split}_n3199_{args.variant}_resid.npz",
            allow_pickle=True,
        )
        for finding in PROBE_FINDINGS
    }
    readout_by_id = {
        finding: {str(c): i for i, c in enumerate(data["case_ids"])}
        for finding, data in readout_data.items()
    }
    case_finding = {}
    for finding in PROBE_FINDINGS:
        for r in pairs_by_finding[finding]:
            case_finding.setdefault(r["case_id"], []).append(finding)
    # A case_id is shared across findings (same dicom study, different question per
    # finding, #162's fixed-question-per-finding design); the probe's own test fold is
    # built by concatenating EACH finding's own store in PROBE_FINDINGS order, so the
    # finding a given test-fold ROW belongs to is positional, not case_id-derived. Recover
    # it the same way ``case_ids_all``/``image_ids_all`` were built above: per-finding
    # blocks, in the same order.
    row_finding = []
    for finding, store_path in zip(PROBE_FINDINGS, resid_stores):
        data = np.load(store_path, allow_pickle=True)
        row_finding.extend([finding] * len(data["case_ids"]))
    row_finding = np.array(row_finding, dtype=object)[test_idx]

    def view_stats(mask: np.ndarray, label: str) -> dict:
        n = int(mask.sum())
        n_patients = len(set(patients_test[mask].tolist()))
        if n == 0:
            return {"view": label, "n_cases": 0, "n_patients": 0}
        point, ci = patient_cluster_bootstrap(
            _auroc, patients_test[mask], args.n_boot, args.seed, y_test[mask], scores_test[mask]
        )
        trajectories = []
        for cid, finding in zip(test_case_ids[mask], row_finding[mask]):
            idx = readout_by_id[finding].get(cid)
            if idx is None:
                continue
            data = readout_data[finding]
            trajectories.append(
                analyze_case(cid, data["concordant"][idx], data["discordant"][idx])
            )
        partition = partition_commitment(trajectories)
        return {
            "view": label,
            "n_cases": n,
            "n_patients": n_patients,
            "probe_auroc": point,
            "probe_auroc_ci95": list(ci),
            "commitment_layer_median": partition.median,
            "never_diverged_rate": partition.never_diverged_rate,
            "n_trajectories": len(trajectories),
        }

    pa_mask = view_positions == "PA"
    ap_mask = view_positions == "AP"
    pa_stats = view_stats(pa_mask, "PA")
    ap_stats = view_stats(ap_mask, "AP")

    print(f"\nPA: n={pa_stats['n_cases']} cases, {pa_stats['n_patients']} patients, "
          f"AUROC={pa_stats.get('probe_auroc')} {pa_stats.get('probe_auroc_ci95')}, "
          f"commitment_median={pa_stats.get('commitment_layer_median')}", flush=True)
    print(f"AP: n={ap_stats['n_cases']} cases, {ap_stats['n_patients']} patients, "
          f"AUROC={ap_stats.get('probe_auroc')} {ap_stats.get('probe_auroc_ci95')}, "
          f"commitment_median={ap_stats.get('commitment_layer_median')}", flush=True)

    auroc_gap = None
    ci_overlap = None
    pooling_justified = None
    if pa_stats.get("probe_auroc") is not None and ap_stats.get("probe_auroc") is not None:
        auroc_gap = float(pa_stats["probe_auroc"] - ap_stats["probe_auroc"])
        pa_lo, pa_hi = pa_stats["probe_auroc_ci95"]
        ap_lo, ap_hi = ap_stats["probe_auroc_ci95"]
        ci_overlap = bool(pa_lo <= ap_hi and ap_lo <= pa_hi)
        pooling_justified = ci_overlap
    print(f"\nAUROC gap (PA - AP) = {auroc_gap}, CIs overlap = {ci_overlap}", flush=True)

    verdict = (
        "PA and AP CIs overlap, no evidence of a view-specific artifact; pooling across "
        "views is justified" if pooling_justified else
        "PA and AP CIs do NOT overlap or one view has too few cases to compare; pooling "
        "across views should be treated as a genuine open question, not assumed safe"
        if pooling_justified is not None else
        "one view had zero usable cases in this test fold; no PA-vs-AP comparison is "
        "possible on this cohort size"
    )
    print(f"VERDICT: {verdict}", flush=True)

    out = {
        "issue": 84,
        "task": "view-position robustness (PA vs AP), split of existing cached results",
        "frozen_layer": PROBE_LAYER,
        "probe_findings": list(PROBE_FINDINGS),
        "test_fraction": args.test_fraction,
        "seed": args.seed,
        "n_test_total": len(y_test),
        "n_unresolved_dicom": n_unresolved,
        "n_non_frontal_in_test_fold": n_non_frontal,
        "pa": pa_stats,
        "ap": ap_stats,
        "auroc_gap_pa_minus_ap": auroc_gap,
        "ci_overlap": ci_overlap,
        "pooling_justified": pooling_justified,
        "verdict": verdict,
        "n_boot": args.n_boot,
        "bootstrap": "patient-clustered percentile bootstrap (resampled by patient, not case)",
        "phi_note": "aggregate statistics only; no report text, dicom id or study id in this "
                     "file (view position is joined in-memory from the metadata CSV, never "
                     "written out per case)",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

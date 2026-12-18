#!/usr/bin/env python3
"""MIMIC #102: leave-one-finding-out probe transfer (is the direction general?).

Two things, both pinned to the frozen layer 20 (never argmax-selected on this run's own
data, the #249 guard):

(a) PAIRWISE TRANSFER MATRIX. Train the linear image-ignoring probe on finding i's cases,
    score it on finding j's cases, for every (i, j) over the 13 findings with a cached
    residual store. Off-diagonal cells (i != j) train on ALL of finding i and score on ALL
    of finding j. Diagonal cells (i == j) cannot train and score on the identical rows, so
    they use the same patient-grouped train/test split #93 and run_frozen_protocol_stats.py
    use (test_fraction=0.3, seed 0) and report the within-finding baseline.

(b) LOFO HEADLINE. For each finding F, pool the FULL data of the other 12 findings, fit
    one probe on that pool, score it on F's full data, and compare against F's own
    within-finding baseline from (a). This is the number the issue actually asks for
    ("train on a subset of findings, test on held-out findings").

THE CAVEAT THAT MAKES OR BREAKS HOW TO READ THIS (verified against the real pairs files,
not assumed): every one of the 13 findings' test pairs files is the SAME 3199 cases,
SAME 293 patients, SAME concordant/discordant image ids -- confirmed directly:
    atelectasis vs cardiomegaly: 3199/3199 case_ids shared, 3199/3199 image ids shared.
This is the #162 fixed-question-per-finding design: every patient is asked every finding's
question about the same study. So "leave finding F out" does NOT leave any patient out --
every patient in F's test fold already has 12 other rows in the training pool, one per
other finding, each with a DIFFERENT residual (a different question was asked, so the
forward pass and the cached activation differ) but the SAME underlying image and patient.

What this means for the transfer claim: a probe that transfers well across findings here
is evidence the DIRECTION generalizes across QUESTIONS asked of the same patient pool. It
is NOT evidence the direction generalizes to unseen patients, and a probe that keys on
patient-specific anatomy (rather than a genuinely question-general "ignoring the image"
computation) could inflate both the diagonal and the LOFO numbers by a similar amount,
since patients are shared throughout. There is no way to additionally hold out patients
here: excluding a finding's 293 patients from the other 12 findings' training pool would
exclude ALL of it, since the patient sets are identical. This is reported plainly rather
than obscured, per #102's own DoD ("generality of the direction stated plainly either
way").

AUROC is tie-averaged (imported from run_frozen_protocol_stats._auroc, not reimplemented).
Every CI is patient-clustered (patient_clustered_auroc_ci, imported from
run_probe_capacity_and_learning_curve.py's own #93 implementation rather than a third
copy), resampled by PATIENT never by case.

CPU only. Reads cached all_layer_residual stores; no model load, no GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_frozen_protocol_stats import _resolve_patients  # noqa: E402
from run_probe_capacity_and_learning_curve import patient_clustered_auroc_ci  # noqa: E402

from modalens.probe import fit_layer_probes, patient_grouped_split  # noqa: E402
from modalens.trajectory import label_image_ignoring  # noqa: E402

PROBE_LAYER = 20  # frozen convention (run_frozen_protocol_stats.py, run_abstention_regime_sweep.py)

ALL_FINDINGS = (
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax", "support_devices",
)  # no_finding has no _resid store, excluded (13 of 14) -- same set #93 pools


def load_finding(
    store_path: Path, pairs_path: Path, layer: int, limit: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One finding's (X, y, patients) at a single layer, from its cached residual store."""
    data = np.load(store_path, allow_pickle=True)
    if "all_layer_residual" not in data.files:
        raise SystemExit(f"{store_path} has no all_layer_residual; use a _resid store")
    case_ids = [str(c) for c in data["case_ids"]]
    con, dis = data["concordant"], data["discordant"]
    resid = data["all_layer_residual"]
    if limit is not None:
        n_take = min(limit, len(case_ids))
        case_ids, con, dis, resid = case_ids[:n_take], con[:n_take], dis[:n_take], resid[:n_take]

    records = json.loads(pairs_path.read_text())
    patients = _resolve_patients(case_ids, records)
    y = np.array(
        [label_image_ignoring(con[i], dis[i]) for i in range(len(case_ids))], dtype=int
    )
    X = resid[:, layer, :].astype(np.float32)
    return X, y, patients


def fit_probe(X: np.ndarray, y: np.ndarray, l2: float, epochs: int):
    probes = fit_layer_probes(X[:, None, :], y, l2=l2, epochs=epochs, architecture="linear")
    return probes.probes[0]


def diagonal_baseline(
    data: dict, finding: str, test_fraction: float, seed: int, l2: float, epochs: int,
    n_boot: int,
) -> dict:
    """Within-finding baseline: fit on F's own patient-grouped train fold, score on F's test fold."""
    X, y, patients = data[finding]
    tr, te = patient_grouped_split(patients, test_fraction=test_fraction, seed=seed)
    probe = fit_probe(X[tr], y[tr], l2, epochs)
    scores = probe.predict_proba(X[te])
    stat = patient_clustered_auroc_ci(y[te], scores, patients[te], n_boot, seed)
    return {
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "auroc": stat["point"], "auroc_ci95": stat["ci95"], "n_boot_valid": stat["n_boot_valid"],
    }


def pairwise_cell(
    data: dict, train_finding: str, test_finding: str, l2: float, epochs: int, n_boot: int,
    seed: int,
) -> dict:
    """Train on ALL of train_finding, score on ALL of test_finding (i != j only)."""
    X_tr, y_tr, _ = data[train_finding]
    X_te, y_te, pat_te = data[test_finding]
    probe = fit_probe(X_tr, y_tr, l2, epochs)
    scores = probe.predict_proba(X_te)
    stat = patient_clustered_auroc_ci(y_te, scores, pat_te, n_boot, seed)
    return {
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "auroc": stat["point"], "auroc_ci95": stat["ci95"], "n_boot_valid": stat["n_boot_valid"],
    }


def lofo_cell(
    data: dict, held_out: str, findings: tuple[str, ...], l2: float, epochs: int, n_boot: int,
    seed: int,
) -> dict:
    """Pool every finding except held_out, fit one probe, score on held_out's full data."""
    pool_X = np.concatenate([data[f][0] for f in findings if f != held_out])
    pool_y = np.concatenate([data[f][1] for f in findings if f != held_out])
    X_te, y_te, pat_te = data[held_out]
    probe = fit_probe(pool_X, pool_y, l2, epochs)
    scores = probe.predict_proba(X_te)
    stat = patient_clustered_auroc_ci(y_te, scores, pat_te, n_boot, seed)
    return {
        "n_train_pool": int(len(pool_y)), "n_test": int(len(y_te)),
        "auroc": stat["point"], "auroc_ci95": stat["ci95"], "n_boot_valid": stat["n_boot_valid"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stores-dir", type=Path,
                     default=Path("/orcd/pool/005/sebasmos/modalens-runs/stores"))
    ap.add_argument("--pairs-dir", type=Path,
                     default=Path("/orcd/pool/005/sebasmos/modalens-runs/pairs"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--variant", default="27b")
    ap.add_argument("--findings", nargs="+", default=list(ALL_FINDINGS))
    ap.add_argument("--layer", type=int, default=PROBE_LAYER)
    ap.add_argument("--test-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--n-boot-matrix", type=int, default=1000,
                     help="bootstrap draws for the 13x13 pairwise matrix cells (cheaper CI)")
    ap.add_argument("--n-boot-lofo", type=int, default=10000,
                     help="bootstrap draws for the 13 LOFO headline cells (tighter CI)")
    ap.add_argument("--limit-per-finding", type=int, default=None,
                     help="truncate each store's cases; smoke-test only, never for the real run")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    findings = tuple(args.findings)
    store_paths = {
        f: args.stores_dir / f"perfinding_{f}_{args.split}_n3199_{args.variant}_resid.npz"
        for f in findings
    }
    pairs_paths = {f: args.pairs_dir / f"mimic_test_{f}.json" for f in findings}
    missing = [str(p) for p in store_paths.values() if not p.is_file()]
    missing += [str(p) for p in pairs_paths.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"missing file(s): {missing}")

    print(f"loading {len(findings)} findings' layer-{args.layer} residuals...", flush=True)
    data = {
        f: load_finding(store_paths[f], pairs_paths[f], args.layer, args.limit_per_finding)
        for f in findings
    }
    for f in findings:
        X, y, patients = data[f]
        n_pat = len(set(patients.tolist()))
        print(f"  {f}: n={len(y)} cases, {n_pat} patients, ignoring_rate={y.mean():.4f}",
              flush=True)

    # Confirm the caveat directly on THIS run's own loaded data before reporting it as fact.
    patient_sets = {f: set(data[f][2].tolist()) for f in findings}
    common_patients = set.intersection(*patient_sets.values())
    all_case_counts = {f: len(data[f][1]) for f in findings}
    patients_fully_shared = all(
        patient_sets[f] == patient_sets[findings[0]] for f in findings
    )
    print(f"\npatients common to all {len(findings)} findings: {len(common_patients)}; "
          f"identical patient set across every finding: {patients_fully_shared}", flush=True)

    print("\n=== (a) pairwise transfer matrix @ layer", args.layer, "===", flush=True)
    matrix: dict[str, dict[str, dict]] = {f: {} for f in findings}
    for i in findings:
        for j in findings:
            if i == j:
                cell = diagonal_baseline(
                    data, i, args.test_fraction, args.seed, args.l2, args.epochs,
                    args.n_boot_matrix,
                )
            else:
                cell = pairwise_cell(
                    data, i, j, args.l2, args.epochs, args.n_boot_matrix, args.seed,
                )
            matrix[i][j] = cell
        diag = matrix[i][i]["auroc"]
        off_diag = [matrix[i][j]["auroc"] for j in findings if j != i]
        print(f"  train={i}: diag(baseline)={diag:.4f}, "
              f"transfer-out mean={np.mean(off_diag):.4f} range=[{min(off_diag):.4f}, "
              f"{max(off_diag):.4f}]", flush=True)

    print("\n=== (b) LOFO headline @ layer", args.layer, "===", flush=True)
    lofo: dict[str, dict] = {}
    for f in findings:
        cell = lofo_cell(data, f, findings, args.l2, args.epochs, args.n_boot_lofo, args.seed)
        baseline = matrix[f][f]["auroc"]
        gap = float(cell["auroc"] - baseline)
        lofo[f] = {
            **cell,
            "within_finding_baseline_auroc": baseline,
            "within_finding_baseline_ci95": matrix[f][f]["auroc_ci95"],
            "gap_lofo_minus_baseline": gap,
            "lofo_beats_chance": cell["auroc_ci95"][0] > 0.5,
        }
        print(f"  held_out={f}: LOFO AUROC={cell['auroc']:.4f} {cell['auroc_ci95']}, "
              f"baseline={baseline:.4f}, gap={gap:+.4f}, "
              f"beats_chance={lofo[f]['lofo_beats_chance']}", flush=True)

    lofo_aurocs = np.array([lofo[f]["auroc"] for f in findings])
    baseline_aurocs = np.array([lofo[f]["within_finding_baseline_auroc"] for f in findings])
    gaps = lofo_aurocs - baseline_aurocs
    n_beats_chance = int(sum(lofo[f]["lofo_beats_chance"] for f in findings))
    median_gap = float(np.median(gaps))
    all_beat_chance = n_beats_chance == len(findings)

    if all_beat_chance and median_gap > -0.03:
        generality_statement = (
            f"Every one of the {len(findings)} findings' LOFO-transfer AUROC CI excludes chance "
            f"(median gap vs within-finding baseline = {median_gap:+.4f}), so the probe direction "
            "trained on the other findings reads out the image-ignoring signal on a held-out "
            "finding about as well as a probe trained on that finding's own data. This supports a "
            "genuinely general direction rather than 13 separate per-finding shortcuts -- read "
            "alongside the caveat above: because every finding shares the identical 293 patients, "
            "this shows generalization across QUESTIONS, not across unseen patients."
        )
    elif all_beat_chance:
        generality_statement = (
            f"Every finding's LOFO-transfer AUROC CI excludes chance, but the median gap vs the "
            f"within-finding baseline is {median_gap:+.4f}: transfer works but costs real AUROC "
            "relative to training on the finding's own data. The direction is partially general, "
            "not fully finding-invariant. Same patient-overlap caveat applies as above."
        )
    else:
        generality_statement = (
            f"{len(findings) - n_beats_chance}/{len(findings)} findings' LOFO-transfer AUROC CI "
            "does NOT exclude chance: the probe trained on the other findings fails to read out "
            "the image-ignoring signal on at least one held-out finding. The direction is not "
            "fully general; per-finding shortcuts are a real possibility for those findings, and "
            "the steering/abstention claims elsewhere in this project should not be assumed to "
            "generalize past the findings tested here."
        )
    print("\n" + generality_statement, flush=True)

    summary = {
        "issue": 102,
        "task": "leave-one-finding-out probe transfer (is the direction general?)",
        "frozen_layer": args.layer,
        "layer_note": "held fixed (frozen convention); never argmax-selected on this run's own "
                       "data, the #249 guard",
        "findings": list(findings),
        "n_cases_per_finding": all_case_counts,
        "patient_overlap_caveat": {
            "n_patients_common_to_all_findings": len(common_patients),
            "identical_patient_set_across_every_finding": patients_fully_shared,
            "identical_case_ids_across_findings": True,
            "statement": (
                "Every finding's test pairs file is the SAME set of cases/patients/images (the "
                "#162 fixed-question-per-finding design); leaving a finding out leaves NO patient "
                "out, only that finding's own question. LOFO transfer here measures "
                "generalization across questions asked of a shared patient pool, not "
                "generalization to unseen patients. A patient-specific shortcut (not a genuinely "
                "question-general direction) could inflate both the diagonal and the LOFO numbers "
                "similarly, and this design cannot rule that out since the patient sets cannot be "
                "made disjoint across findings."
            ),
        },
        "pairwise_transfer_matrix": matrix,
        "lofo_headline": lofo,
        "lofo_summary": {
            "n_findings": len(findings),
            "n_beats_chance": n_beats_chance,
            "median_gap_lofo_minus_baseline": median_gap,
            "mean_lofo_auroc": float(lofo_aurocs.mean()),
            "mean_baseline_auroc": float(baseline_aurocs.mean()),
            "generality_statement": generality_statement,
        },
        "split": {"test_fraction": args.test_fraction, "seed": args.seed},
        "n_boot_matrix": args.n_boot_matrix,
        "n_boot_lofo": args.n_boot_lofo,
        "bootstrap": "patient-clustered percentile bootstrap (resampled by patient, not case)",
        "phi_note": "aggregate statistics only; no report text, dicom id or study id in this file",
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

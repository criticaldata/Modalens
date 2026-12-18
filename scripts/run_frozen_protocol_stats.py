#!/usr/bin/env python3
"""EXP-M67 #273 stage 3: compute every pre-registered statistic and diff against the test
baseline. CPU only, reads cached stores, no model load.

This is the analysis half of the frozen protocol (``configs/frozen_protocol_273.json``). It
reads the new cohort's cached stores (readout-only for all 13 findings, residuals for the 4
findings the probe needs), computes the five statistics the protocol pre-registered, and diffs
each against the EXISTING test-split value that same file already names -- never recomputed as
a fresh "baseline" from scratch, since re-deriving it here would let this run's own choices
creep into both sides of the comparison.

THE FIVE STATISTICS, exactly as pre-registered:

1. image_ignoring_rate            -- trajectory.label_image_ignoring rate.
2. never_diverged_rate            -- trajectory.CaseTrajectory.never_diverged rate.
3. commitment_layer_median        -- eval.partition_commitment median, diverged cases only.
4. probe_auroc_at_layer20         -- the frozen-recipe probe (see below), never re-tuned here.
5. aurc_probe_vs_max_softmax      -- risk-coverage AURC, probe confidence vs max-softmax.

THE FROZEN PROBE, and why it is refit rather than loaded. No trained probe artifact exists
anywhere in this project (grepped for .joblib/.pkl/.npz weight files; none). Every probe number
here, on both sides of the comparison, comes from ``modalens.probe.fit_layer_probes`` run at
layer 20 ONLY (never argmax-selected, the #249 defect this project has already been burned by).
Before touching the new cohort, this script REFITS the identical recipe on the existing
test-split stores and asserts it reproduces the protocol file's recorded value
(0.7922 at seed 0); a mismatch means the recipe has drifted from the one the baseline was
computed under, and the run refuses to proceed rather than compare two different procedures
under one name.

BASELINE PROVENANCE, verified against real files, not invented:
  - image_ignoring_rate / never_diverged_rate / commitment_layer_median:
    results/commitment-stability/summary.json -> pooled.<metric>.case_weighted_mean
    (13 findings, case-weighted; produced by scripts/summarize_commitment_stability.py).
  - probe_auroc_at_layer20:
    results/probe-null-bands/nullbands_paper_27b_test_L20-30-34-41-61_seed0.json
    -> auroc_curve[layer_index.index(20)] = 0.7922 (the 4-finding "paper" set, seed 0).
  - aurc_probe_vs_max_softmax:
    results/aurc/aurc_<finding>_test_n600_seed0.json for the same 4 findings, results[...]
    ['aurc'], pooled case-weighted by n_test (reproduces the pooling
    scripts/summarize_mimic_aurc.py performs, restricted to the 4 residual-cached findings).

EVERY CI IS PATIENT-CLUSTERED, resampling the new cohort's patients, not its cases, mirroring
``run_report_swap_symmetry.py``/``run_attention_knockout_sweep.py``/
``run_abstention_regime_sweep.py``. The comparison to the fixed baseline scalar is a one-sample
bootstrap: the new cohort's statistic is resampled by patient and the baseline is treated as a
fixed point (it already carries its own uncertainty elsewhere in this project), so the reported
interval is "where does the new cohort's own value plausibly sit", and whether it excludes the
baseline is the replication call.

PHI: no report text, dicom id or study id in the output; case ids (dicom ids) never appear.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from modalens.eval import risk_coverage_curve
from modalens.probe import fit_layer_probes, patient_grouped_split
from modalens.trajectory import analyze_case, label_image_ignoring, softmax

PROBE_FINDINGS = ("atelectasis", "cardiomegaly", "pleural_effusion", "support_devices")
PROBE_LAYER = 20
_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def subject_of(image_id: str) -> str | None:
    match = _SUBJECT_RE.search(image_id or "")
    return match.group(1) if match else None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest(path: Path) -> dict[str, str] | None:
    if not path.is_file():
        return None
    with path.open() as f:
        return {row["case_id"]: row["patient_id"] for row in csv.DictReader(f)}


def _resolve_patients(case_ids: list[str], pairs_records: list[dict]) -> np.ndarray:
    """Patient id per case_id, read off the pairs file's own concordant_image_id.

    Every pairs file in this project carries ``concordant_image_id`` with the MIMIC subject
    embedded in the path (``p<digits>``), so no external manifest join is needed here -- unlike
    the cohort sampler, which has to resolve EXISTING stores that may predate the current pairs
    layout.
    """
    by_case = {r["case_id"]: r for r in pairs_records}
    missing = [c for c in case_ids if c not in by_case]
    if missing:
        raise SystemExit(
            f"{len(missing)} store case_ids are not in the supplied pairs file, e.g. "
            f"{missing[:3]}"
        )
    patients = []
    for cid in case_ids:
        subject = subject_of(by_case[cid]["concordant_image_id"])
        if subject is None:
            raise SystemExit(f"case {cid} has no resolvable patient id in its image path")
        patients.append(subject)
    return np.array(patients, dtype=object)


def commitment_stats(store_paths: list[Path], threshold: float = 0.05) -> dict:
    """Pool image_ignoring_rate / never_diverged_rate / commitment median across findings.

    Case-weighted across the given per-finding readout stores, matching
    ``scripts/summarize_commitment_stability.py``'s pooling. Returns the pooled point
    estimates plus every per-case array needed for a patient-clustered bootstrap.
    """
    all_ignoring: list[np.ndarray] = []
    all_never_diverged: list[np.ndarray] = []
    all_commit: list[np.ndarray] = []  # commitment depth for diverged cases only (NaN otherwise)
    per_finding = []

    for store_path in store_paths:
        data = np.load(store_path, allow_pickle=True)
        case_ids = [str(c) for c in data["case_ids"]]
        con, dis = data["concordant"], data["discordant"]
        trajectories = [
            analyze_case(case_ids[i], con[i], dis[i], threshold=threshold)
            for i in range(len(case_ids))
        ]
        ignoring = np.array([t.image_ignoring for t in trajectories], dtype=bool)
        never_div = np.array([t.never_diverged for t in trajectories], dtype=bool)
        n_layers = int(con.shape[1])
        commit = np.full(len(trajectories), np.nan)
        for i, t in enumerate(trajectories):
            if t.never_diverged:
                continue
            commit[i] = float(n_layers) if t.commitment_layer is None else float(t.commitment_layer)

        all_ignoring.append(ignoring)
        all_never_diverged.append(never_div)
        all_commit.append(commit)
        per_finding.append({
            "store": str(store_path),
            "n_cases": len(case_ids),
            "image_ignoring_rate": float(ignoring.mean()),
            "never_diverged_rate": float(never_div.mean()),
        })

    return {
        "ignoring": np.concatenate(all_ignoring),
        "never_diverged": np.concatenate(all_never_diverged),
        "commit": np.concatenate(all_commit),
        "per_finding": per_finding,
    }


def patient_cluster_bootstrap(
    fn, patients: np.ndarray, n_boot: int, seed: int, *arrays
) -> tuple[float, list[float]]:
    """Percentile bootstrap CI resampling PATIENTS, not cases, for any per-case statistic.

    ``fn`` must return a finite float or ``None``; ``None`` resamples are dropped rather than
    propagated as NaN, since a resample can by chance contain zero diverged cases when the
    statistic needs one.
    """
    point = fn(*arrays)
    groups = np.array(sorted(set(patients.tolist())), dtype=object)
    index = {g: np.flatnonzero(patients == g) for g in groups}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        picked = rng.choice(groups, size=len(groups), replace=True)
        idx = np.concatenate([index[g] for g in picked])
        value = fn(*[a[idx] for a in arrays])
        if value is not None and np.isfinite(value):
            stats.append(float(value))
    if not stats:
        return point, [float("nan"), float("nan")]
    return point, [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true).astype(int)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_probe_pool(store_paths: list[Path], pairs_by_finding: dict[str, list[dict]],
                    threshold: float, seed: int, test_fraction: float, layer: int):
    """The frozen recipe: pool residual stores, patient-grouped split, fit ONLY at ``layer``.

    Returns ``(X_test, y_test, patients_test, probe)`` so the caller can score, bootstrap, and
    also reuse the fitted probe for the AURC statistic without refitting twice.
    """
    Xs, ys, pids = [], [], []
    for store_path in store_paths:
        data = np.load(store_path, allow_pickle=True)
        if "all_layer_residual" not in data.files:
            raise SystemExit(f"{store_path} has no all_layer_residual; use a _resid store")
        case_ids = [str(c) for c in data["case_ids"]]
        con, dis = data["concordant"], data["discordant"]
        resid = data["all_layer_residual"]
        finding = _finding_of_resid_store(store_path)
        records = pairs_by_finding[finding]
        patients = _resolve_patients(case_ids, records)
        y = np.array([
            label_image_ignoring(con[i], dis[i]) for i in range(len(case_ids))
        ], dtype=int)
        Xs.append(resid[:, layer : layer + 1, :].astype(np.float32))
        ys.append(y)
        pids.append(patients)

    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    patients = np.concatenate(pids)

    train_idx, test_idx = patient_grouped_split(patients, test_fraction=test_fraction, seed=seed)
    probes = fit_layer_probes(X[train_idx], y[train_idx])
    probe = probes.probes[0]
    return X[test_idx, 0, :], y[test_idx], patients[test_idx], probe


def _finding_of_resid_store(path: Path) -> str:
    name = path.stem
    for finding in PROBE_FINDINGS:
        if finding in name:
            return finding
    raise SystemExit(f"cannot determine finding for residual store {path}")


def _final_layer_maxsoftmax_and_correct(store_path: Path, records: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-case (max_softmax_confidence, correct, patient) from a readout+residual store."""
    data = np.load(store_path, allow_pickle=True)
    case_ids = [str(c) for c in data["case_ids"]]
    con = data["concordant"]
    answer_labels = [str(a) for a in data["answer_labels"]]
    by_case = {r["case_id"]: r for r in records}
    final = con[:, -1, :]
    probs = np.array([softmax(row[None, :])[0] for row in final])
    pred = np.array([answer_labels[int(np.argmax(row))] for row in probs], dtype=object)
    labels = np.array([by_case[c].get("answer") for c in case_ids], dtype=object)
    correct = np.array([
        bool(p == lab) if lab is not None else False for p, lab in zip(pred, labels)
    ])
    patients = _resolve_patients(case_ids, records)
    return probs.max(axis=1), correct, patients


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--cohort-summary", type=Path, required=True,
                     help="the sample_frozen_protocol_cohort.py summary JSON")
    ap.add_argument("--cohort-pairs-dir", type=Path, required=True,
                     help="directory with mimic_frozen273_<finding>.json")
    ap.add_argument("--baseline-stores-dir", type=Path, required=True,
                     help="$WORK/stores, holding the EXISTING test-split stores this diffs "
                          "against, for the probe consistency check")
    ap.add_argument("--baseline-manifests-dir", type=Path, required=True,
                     help="$WORK/manifests, for the baseline probe consistency check")
    ap.add_argument("--new-readout-stores", type=Path, nargs="+", required=True,
                     help="the new cohort's readout-only stores, one per finding (13)")
    ap.add_argument("--new-resid-stores", type=Path, nargs="+", required=True,
                     help="the new cohort's residual stores, one per probe finding (4)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    protocol_hash = _sha256_file(args.protocol)
    protocol = json.loads(args.protocol.read_text())
    stats_by_name = {s["name"]: s for s in protocol["statistics"]}
    threshold = 0.05
    seed = args.seed

    cohort_summary = json.loads(args.cohort_summary.read_text())
    if cohort_summary.get("protocol_sha256") != protocol_hash:
        raise SystemExit(
            "the cohort summary's protocol_sha256 does not match the protocol file passed here; "
            "the cohort may have been sampled under a different protocol revision. Refusing to "
            "score a cohort against a protocol it was not sampled under."
        )
    if cohort_summary.get("disjointness", {}).get("test_overlap", 1) != 0 or \
            cohort_summary.get("disjointness", {}).get("touched_overlap", 1) != 0:
        raise SystemExit(
            "the cohort summary does not record a clean disjointness check (test_overlap=0, "
            "touched_overlap=0). Refusing to compute frozen-protocol statistics on a cohort "
            "whose disjointness was not verified."
        )
    print(f"cohort summary OK: {cohort_summary['n_patients_sampled']} patients, "
          f"protocol hash {protocol_hash[:12]}", flush=True)

    pairs_by_finding: dict[str, list[dict]] = {}
    for finding_path in sorted(args.cohort_pairs_dir.glob("mimic_frozen273_*.json")):
        finding = finding_path.stem.replace("mimic_frozen273_", "")
        pairs_by_finding[finding] = json.loads(finding_path.read_text())

    results: dict = {}

    # STATISTIC 1-3: commitment partition, pooled over all 13 readout stores.
    commit = commitment_stats(args.new_readout_stores, threshold=threshold)
    ignoring, never_diverged, commit_depths = (
        commit["ignoring"], commit["never_diverged"], commit["commit"]
    )
    # Patient labels for the pooled commitment arrays: rebuild in the same store order
    # commitment_stats iterated, using each store's own finding's pairs file.
    commit_patients = []
    for store_path in args.new_readout_stores:
        data = np.load(store_path, allow_pickle=True)
        case_ids = [str(c) for c in data["case_ids"]]
        finding = None
        for f in pairs_by_finding:
            if f in store_path.stem:
                finding = f
                break
        if finding is None:
            raise SystemExit(f"cannot match {store_path} to a cohort pairs file")
        commit_patients.append(_resolve_patients(case_ids, pairs_by_finding[finding]))
    commit_patients = np.concatenate(commit_patients)

    def ignoring_rate_fn(ign):
        return float(np.mean(ign)) if ign.size else None

    def never_diverged_fn(nd):
        return float(np.mean(nd)) if nd.size else None

    def commitment_median_fn(cd):
        vals = cd[~np.isnan(cd)]
        return float(np.median(vals)) if vals.size else None

    for name, fn, arr in (
        ("image_ignoring_rate", ignoring_rate_fn, ignoring),
        ("never_diverged_rate", never_diverged_fn, never_diverged),
        ("commitment_layer_median_diverged_only", commitment_median_fn, commit_depths),
    ):
        point, ci = patient_cluster_bootstrap(fn, commit_patients, args.n_boot, seed, arr)
        baseline = stats_by_name[name]["baseline_value"]
        diff_point = point - baseline
        # CI on the difference: shift the one-sample bootstrap distribution by the fixed
        # baseline. Valid because the baseline is treated as a constant (its own uncertainty is
        # reported elsewhere in this project, not re-derived here).
        diff_ci = [ci[0] - baseline, ci[1] - baseline]
        replicated = diff_ci[0] <= 0 <= diff_ci[1]
        results[name] = {
            "new_cohort_value": point,
            "new_cohort_ci95": ci,
            "baseline_value": baseline,
            "baseline_source": stats_by_name[name]["baseline_source"],
            "diff": diff_point,
            "diff_ci95": diff_ci,
            "replicated": bool(replicated),
            "sentence": (
                f"{name}: new cohort {point:.4f} {ci}, baseline {baseline:.4f}, difference "
                f"{diff_point:+.4f} {diff_ci}; "
                + ("this REPLICATES (the CI on the difference includes zero)."
                   if replicated else
                   "this DOES NOT REPLICATE (the CI on the difference excludes zero).")
            ),
        }
        print(results[name]["sentence"], flush=True)

    # STATISTIC 4 + consistency check: the frozen-recipe probe, refit first on baseline stores.
    probe_stat = stats_by_name["probe_auroc_at_layer20"]
    baseline_pairs_by_finding = {}
    for finding in PROBE_FINDINGS:
        p = args.baseline_manifests_dir.parent / "pairs" / f"mimic_test_{finding}.json"
        if not p.is_file():
            raise SystemExit(f"missing baseline pairs file for the probe consistency check: {p}")
        baseline_pairs_by_finding[finding] = json.loads(p.read_text())
    baseline_stores = [
        args.baseline_stores_dir / f"perfinding_{finding}_test_n3199_27b_resid.npz"
        for finding in PROBE_FINDINGS
    ]
    for s in baseline_stores:
        if not s.is_file():
            raise SystemExit(f"missing baseline residual store: {s}")

    X_base_test, y_base_test, _pat_base_test, base_probe = fit_probe_pool(
        baseline_stores, baseline_pairs_by_finding, threshold, seed, 0.3, PROBE_LAYER
    )
    base_scores = base_probe.predict_proba(X_base_test)
    base_auroc = _auroc(y_base_test, base_scores)

    frozen_source = protocol["frozen_probe_source"]
    expected_auroc = frozen_source["expected_test_auroc_at_layer20_seed0"]
    if base_auroc is None or abs(base_auroc - expected_auroc) > 1e-3:
        raise SystemExit(
            f"probe consistency check FAILED: refitting the frozen recipe on the baseline "
            f"stores gives AUROC {base_auroc}, but the protocol records {expected_auroc}. The "
            f"recipe has drifted from the one the baseline was computed under. Refusing to "
            f"apply it to the new cohort."
        )
    print(f"probe consistency check OK: refit baseline AUROC {base_auroc:.4f} matches protocol's "
          f"{expected_auroc:.4f}", flush=True)

    probe_resid_pairs = {f: pairs_by_finding[f] for f in PROBE_FINDINGS if f in pairs_by_finding}
    missing_probe_findings = [f for f in PROBE_FINDINGS if f not in probe_resid_pairs]
    if missing_probe_findings:
        raise SystemExit(f"missing cohort pairs for probe findings {missing_probe_findings}")

    X_new_test, y_new_test, pat_new_test, new_probe = fit_probe_pool(
        args.new_resid_stores, probe_resid_pairs, threshold, seed, 0.3, PROBE_LAYER
    )
    new_scores = new_probe.predict_proba(X_new_test)

    def auroc_fn(y_arr, sc_arr):
        return _auroc(y_arr, sc_arr)

    point, ci = patient_cluster_bootstrap(auroc_fn, pat_new_test, args.n_boot, seed, y_new_test, new_scores)
    baseline = probe_stat["baseline_value"]
    diff_point = point - baseline
    diff_ci = [ci[0] - baseline, ci[1] - baseline]
    replicated = diff_ci[0] <= 0 <= diff_ci[1]
    results["probe_auroc_at_layer20"] = {
        "new_cohort_value": point,
        "new_cohort_ci95": ci,
        "baseline_value": baseline,
        "baseline_source": probe_stat["baseline_source"],
        "probe_consistency_check_baseline_refit_auroc": base_auroc,
        "diff": diff_point,
        "diff_ci95": diff_ci,
        "replicated": bool(replicated),
        "sentence": (
            f"probe_auroc_at_layer20: new cohort {point:.4f} {ci}, baseline {baseline:.4f}, "
            f"difference {diff_point:+.4f} {diff_ci}; "
            + ("this REPLICATES (the CI on the difference includes zero)."
               if replicated else
               "this DOES NOT REPLICATE (the CI on the difference excludes zero).")
        ),
    }
    print(results["probe_auroc_at_layer20"]["sentence"], flush=True)

    # STATISTIC 5: AURC, probe confidence vs max-softmax, pooled over the same 4 findings.
    aurc_stat = stats_by_name["aurc_probe_vs_max_softmax"]
    all_probe_conf, all_maxsoft_conf, all_correct, all_pat = [], [], [], []
    for finding, store_path in zip(PROBE_FINDINGS, args.new_resid_stores):
        maxsoft, correct, patients = _final_layer_maxsoftmax_and_correct(
            store_path, probe_resid_pairs[finding]
        )
        all_maxsoft_conf.append(maxsoft)
        all_correct.append(correct)
        all_pat.append(patients)
    maxsoft_conf = np.concatenate(all_maxsoft_conf)
    correct = np.concatenate(all_correct)
    pat_all = np.concatenate(all_pat)

    # Probe confidence (1 - P(ignoring)) must line up with the SAME case order as maxsoft/correct
    # above (concatenated store-by-store in PROBE_FINDINGS order over the FULL cohort, not the
    # probe's own held-out test split, since AURC needs every case to have a confidence score).
    all_probe_conf = []
    for finding, store_path in zip(PROBE_FINDINGS, args.new_resid_stores):
        data = np.load(store_path, allow_pickle=True)
        resid = data["all_layer_residual"][:, PROBE_LAYER, :].astype(np.float32)
        p_ignoring = new_probe.predict_proba(resid)
        all_probe_conf.append(1.0 - p_ignoring)
    probe_conf = np.concatenate(all_probe_conf)

    def aurc_of(conf, corr):
        return float(risk_coverage_curve(conf, corr).aurc)

    probe_point, probe_ci = patient_cluster_bootstrap(
        aurc_of, pat_all, args.n_boot, seed, probe_conf, correct
    )
    maxsoft_point, maxsoft_ci = patient_cluster_bootstrap(
        aurc_of, pat_all, args.n_boot, seed, maxsoft_conf, correct
    )
    probe_baseline = aurc_stat["baseline_value_probe"]
    maxsoft_baseline = aurc_stat["baseline_value_max_softmax"]
    probe_diff = probe_point - probe_baseline
    maxsoft_diff = maxsoft_point - maxsoft_baseline
    probe_diff_ci = [probe_ci[0] - probe_baseline, probe_ci[1] - probe_baseline]
    maxsoft_diff_ci = [maxsoft_ci[0] - maxsoft_baseline, maxsoft_ci[1] - maxsoft_baseline]
    probe_replicated = probe_diff_ci[0] <= 0 <= probe_diff_ci[1]
    maxsoft_replicated = maxsoft_diff_ci[0] <= 0 <= maxsoft_diff_ci[1]
    results["aurc_probe_vs_max_softmax"] = {
        "probe": {
            "new_cohort_value": probe_point, "new_cohort_ci95": probe_ci,
            "baseline_value": probe_baseline, "diff": probe_diff, "diff_ci95": probe_diff_ci,
            "replicated": bool(probe_replicated),
        },
        "max_softmax": {
            "new_cohort_value": maxsoft_point, "new_cohort_ci95": maxsoft_ci,
            "baseline_value": maxsoft_baseline, "diff": maxsoft_diff, "diff_ci95": maxsoft_diff_ci,
            "replicated": bool(maxsoft_replicated),
        },
        "baseline_source": aurc_stat["baseline_source"],
        "sentence": (
            f"aurc_probe_vs_max_softmax: probe AURC new cohort {probe_point:.4f} {probe_ci}, "
            f"baseline {probe_baseline:.4f}, difference {probe_diff:+.4f} {probe_diff_ci} "
            f"({'REPLICATES' if probe_replicated else 'DOES NOT REPLICATE'}); max-softmax AURC "
            f"new cohort {maxsoft_point:.4f} {maxsoft_ci}, baseline {maxsoft_baseline:.4f}, "
            f"difference {maxsoft_diff:+.4f} {maxsoft_diff_ci} "
            f"({'REPLICATES' if maxsoft_replicated else 'DOES NOT REPLICATE'})."
        ),
    }
    print(results["aurc_probe_vs_max_softmax"]["sentence"], flush=True)

    non_replicating = [
        name for name in ("image_ignoring_rate", "never_diverged_rate",
                           "commitment_layer_median_diverged_only", "probe_auroc_at_layer20")
        if not results[name]["replicated"]
    ]
    if not results["aurc_probe_vs_max_softmax"]["probe"]["replicated"]:
        non_replicating.append("aurc_probe_vs_max_softmax.probe")
    if not results["aurc_probe_vs_max_softmax"]["max_softmax"]["replicated"]:
        non_replicating.append("aurc_probe_vs_max_softmax.max_softmax")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "issue": "#273",
        "experiment": "EXP-M67 frozen-protocol replication, stage 3: statistics vs baseline",
        "protocol_path": str(args.protocol),
        "protocol_sha256": protocol_hash,
        "cohort_summary_path": str(args.cohort_summary),
        "cohort_n_patients": cohort_summary["n_patients_sampled"],
        "probe_layer": PROBE_LAYER,
        "probe_layer_note": "fixed in advance; never selected on this run's own data (#249 guard)",
        "seed": seed,
        "n_boot": args.n_boot,
        "bootstrap": "patient-clustered percentile bootstrap on the new cohort; baseline treated "
                      "as a fixed constant",
        "results": results,
        "non_replicating_statistics_first": non_replicating,
        "verdict": (
            "every pre-registered statistic replicated (CI on the difference includes zero)"
            if not non_replicating else
            f"{len(non_replicating)} of 6 statistics did NOT replicate: {non_replicating}"
        ),
        "phi_note": "aggregate statistics only; no report text, dicom id or study id in this file",
    }, indent=2))
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

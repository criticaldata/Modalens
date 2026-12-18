#!/usr/bin/env python3
"""EXP-M67 #273 stage 1: sample the frozen-protocol replication cohort. CPU only.

The 293-patient test split is exhausted: every case in it has been read repeatedly across the
flip rate, the commitment test, the probe, steering, AURC, the blank-image floor and the
per-layer sweeps, with selection choices made in full view of those results. The only fix is a
cohort nobody has looked at, sampled once under a protocol frozen in advance
(``configs/frozen_protocol_273.json``, committed before this script's output is ever cached).

WHAT "DISJOINT" MEANS HERE, and why it is stricter than #268's. #268 only needed disjointness
from the 293 test patients. This cohort additionally must not touch a single patient that
appears in ANY existing cached store under ``$WORK/stores/`` -- train, val, or test -- because
every one of those patients has already contributed to a number this project has looked at
(a commitment-stability seed, a probe fit, an AURC run, an ablation arm). Re-using one would
quietly let a "fresh" replication share a subject with an experiment that already shaped this
project's expectations.

HOW STORES ARE RESOLVED TO PATIENTS. A store's ``case_ids`` are dicom ids with no patient id of
their own, so each store is joined against the manifest CSV that produced its pairs (mirroring
``scripts/fit_probe.py``'s ``pmap = {case_id: patient_id}`` join). Two manifest generations
exist on this repo's $WORK (the current official-CheXpert manifests from #170, and the
deprecated pre-#170 gemma-subset manifests some early stores were cached against), so both
directories are tried. A store whose case_ids cannot be FULLY resolved by either is a hard
failure, not a skip: silently ignoring an unresolvable store would let its patients slip back
into the "untouched" pool.

STRATIFICATION. All 13 real-finding pair files in ``$WORK/pairs`` (``mimic_train_<finding>.json``,
the #162 fixed-question-per-finding files) share one identical underlying case/patient pool --
confirmed here, not assumed -- differing only in which yes/no question is asked. Patients are
therefore stratified by their PRIMARY CheXpert finding (read off ``pairs/mimic_train.json``,
where each case is asked about its own primary finding), so the sampled cohort spans the same
disease mix the existing per-finding baselines were computed over, not an accidental
Atelectasis-heavy or No-Finding-heavy draw. Quota per stratum is proportional to that stratum's
share of the AVAILABLE (disjoint) pool, largest-remainder rounding for a deterministic exact sum,
with a floor of 1 patient for any non-empty stratum so a rare finding (Pleural Other) is never
zeroed by rounding.

SIZING. The issue budgets ~30,000 pairs (~6.3 GPU-hours at the measured 0.75s/pair) for the
no-residuals readout pass across all 13 findings. At ~3.57 cases/patient in the disjoint
fixed-question pool, 30,000 / 13 findings / 3.57 cases-per-patient is close to 600 patients;
650 is used as a defensible round default with headroom, and is a CLI flag, not a hardcoded
constant, so the frozen protocol's actual N is whatever gets passed to ``--n-patients`` and
that value is recorded in the summary.

Writes one pairs JSON per finding under ``--out-dir`` plus one summary JSON. No report text,
dicom id or study id ever appears in the summary; the pairs files (which do carry ids, like
every pairs file in this project) stay in $WORK, never the repo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FINDINGS = [
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax",
    "support_devices",
]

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


def _split_of(store_name: str) -> str | None:
    for sp in ("train", "val", "test"):
        if f"_{sp}_" in store_name or store_name.endswith(f"_{sp}") \
                or f"-{sp}-" in store_name or store_name.endswith(f"-{sp}"):
            return sp
    return None


def _finding_of(store_name: str) -> str | None:
    if not store_name.startswith("perfinding_"):
        return None
    rest = store_name[len("perfinding_"):]
    for finding in FINDINGS + ["no_finding"]:
        if rest.startswith(finding + "_"):
            return finding
    return None


def _load_manifest(path: Path) -> dict[str, str] | None:
    if not path.is_file():
        return None
    import csv
    with path.open() as f:
        return {row["case_id"]: row["patient_id"] for row in csv.DictReader(f)}


def touched_patients(stores_dir: Path, manifest_dirs: list[Path]) -> set[str]:
    """Every patient appearing in ANY cached store, resolved via manifest CSVs.

    Fails loudly (raises ``SystemExit``) if a store's case_ids cannot be fully resolved by any
    of ``manifest_dirs``: a partially-resolved store must not be treated as "resolved enough",
    since the unresolved case_ids' patients could turn out to be inside the sampled cohort.
    """
    manifest_cache: dict[Path, dict[str, str] | None] = {}

    def manifest(path: Path) -> dict[str, str] | None:
        if path not in manifest_cache:
            manifest_cache[path] = _load_manifest(path)
        return manifest_cache[path]

    touched: set[str] = set()
    unresolved: list[tuple[str, int, int]] = []
    for store_path in sorted(stores_dir.glob("*.npz")):
        name = store_path.stem
        split = _split_of(name)
        if split is None:
            raise SystemExit(
                f"cannot determine split (train/val/test) for store {store_path.name}; "
                f"refusing to guess which patients it touches"
            )
        finding = _finding_of(name)
        data = np.load(store_path, allow_pickle=True)
        if "case_ids" not in data.files:
            continue
        case_ids = [str(c) for c in data["case_ids"]]
        remaining = set(case_ids)
        candidates = []
        for manifest_dir in manifest_dirs:
            if finding:
                candidates.append(manifest_dir / f"mimic_{split}_{finding}.csv")
            candidates.append(manifest_dir / f"mimic_{split}.csv")
        for candidate in candidates:
            m = manifest(candidate)
            if not m:
                continue
            hits = [c for c in remaining if c in m]
            for c in hits:
                touched.add(m[c])
            remaining -= set(hits)
            if not remaining:
                break
        if remaining:
            unresolved.append((store_path.name, len(remaining), len(case_ids)))

    if unresolved:
        detail = "; ".join(f"{n} ({miss}/{tot} unresolved)" for n, miss, tot in unresolved)
        raise SystemExit(
            f"{len(unresolved)} store(s) have case_ids no manifest could resolve to a patient: "
            f"{detail}. Refusing to compute a 'touched patients' set that might be incomplete."
        )
    return touched


def _largest_remainder_quota(shares: dict[str, int], total: int) -> dict[str, int]:
    """Proportional integer quota per stratum, largest-remainder rounded to sum exactly `total`.

    Every non-empty stratum gets at least 1, so a rare stratum (Pleural Other primary, 320
    available patients) is never rounded to zero by a small proportional share.
    """
    strata = [k for k, v in shares.items() if v > 0]
    if not strata:
        raise SystemExit("no non-empty strata to allocate a quota over")
    pool = sum(shares[k] for k in strata)
    raw = {k: total * shares[k] / pool for k in strata}
    quota = {k: max(1, int(np.floor(raw[k]))) for k in strata}
    # Largest-remainder: hand out the leftover one at a time to the strata with the largest
    # fractional remainder, until the quotas sum to `total` exactly.
    remainder = total - sum(quota.values())
    order = sorted(strata, key=lambda k: raw[k] - np.floor(raw[k]), reverse=True)
    i = 0
    while remainder > 0 and strata:
        k = order[i % len(order)]
        if quota[k] < shares[k]:
            quota[k] += 1
            remainder -= 1
        i += 1
        if i > 10 * len(order) + total:
            break  # cannot happen unless every stratum is already at its cap
    return quota


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, required=True,
                     help="configs/frozen_protocol_273.json")
    ap.add_argument("--pairs-dir", type=Path, required=True,
                     help="$WORK/pairs, holding mimic_train.json and mimic_train_<finding>.json")
    ap.add_argument("--stores-dir", type=Path, required=True, help="$WORK/stores")
    ap.add_argument("--manifest-dirs", type=Path, nargs="+", required=True,
                     help="one or more $WORK/manifests-style directories to resolve store "
                          "case_ids to patients (current + any deprecated generation)")
    ap.add_argument("--test-pairs", type=Path, required=True, help="pairs/mimic_test.json")
    ap.add_argument("--out-dir", type=Path, required=True,
                     help="directory for the per-finding cohort pair files")
    ap.add_argument("--out-summary", type=Path, required=True)
    ap.add_argument("--n-patients", type=int, default=650)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.n_patients < 1:
        raise SystemExit("--n-patients must be >= 1")

    protocol_hash = _sha256_file(args.protocol)
    protocol = json.loads(args.protocol.read_text())
    seed = args.seed if args.seed is not None else int(protocol.get("seed", 0))

    test_subjects = {
        subject_of(d["concordant_image_id"])
        for d in json.loads(args.test_pairs.read_text())
    } - {None}
    print(f"test subjects: {len(test_subjects)}", flush=True)

    touched = touched_patients(args.stores_dir, args.manifest_dirs)
    print(f"patients touched by any existing store: {len(touched)}", flush=True)

    forbidden = test_subjects | touched
    print(f"forbidden (test | touched) patients: {len(forbidden)}", flush=True)

    # Load every per-finding fixed-question pair file and confirm, rather than assume, that all
    # 13 share one identical case_id set -- the stratification and per-finding write-out below
    # both depend on that being true.
    finding_pairs: dict[str, list[dict]] = {}
    for finding in FINDINGS:
        path = args.pairs_dir / f"mimic_train_{finding}.json"
        if not path.is_file():
            raise SystemExit(f"missing per-finding train pairs: {path}")
        finding_pairs[finding] = json.loads(path.read_text())

    case_id_sets = {f: {r["case_id"] for r in recs} for f, recs in finding_pairs.items()}
    base_finding = FINDINGS[0]
    for finding in FINDINGS[1:]:
        if case_id_sets[finding] != case_id_sets[base_finding]:
            raise SystemExit(
                f"mimic_train_{finding}.json's case_id set differs from "
                f"mimic_train_{base_finding}.json's; the shared-pool assumption this sampler "
                f"relies on for stratification does not hold. Refusing to sample."
            )
    shared_records = finding_pairs[base_finding]
    shared_subjects = {subject_of(r["concordant_image_id"]) for r in shared_records} - {None}
    print(f"shared fixed-question train pool: {len(shared_records)} cases, "
          f"{len(shared_subjects)} patients", flush=True)

    available = shared_subjects - forbidden
    if len(available) < args.n_patients:
        raise SystemExit(
            f"only {len(available)} disjoint patients available in the shared fixed-question "
            f"train pool, less than the requested --n-patients {args.n_patients}. Refusing to "
            f"sample a cohort smaller than requested or one that would need to relax "
            f"disjointness."
        )
    print(f"available disjoint patients: {len(available)}", flush=True)

    # Primary-finding stratum per patient, read off the full mimic_train.json (each case asked
    # about its own primary CheXpert finding). A patient's stratum is the primary finding of
    # their lexicographically-first case_id, which is deterministic and needs no extra RNG draw.
    train_all_path = args.pairs_dir / "mimic_train.json"
    if not train_all_path.is_file():
        raise SystemExit(f"missing {train_all_path}, needed for primary-finding stratification")
    train_all = json.loads(train_all_path.read_text())
    by_patient_cases: dict[str, list[dict]] = defaultdict(list)
    for r in train_all:
        subject = subject_of(r["concordant_image_id"])
        if subject in available:
            by_patient_cases[subject].append(r)

    def primary_finding_of(record: dict) -> str:
        label = record.get("label") or ""
        return label.split("|")[0] if label else "No Finding"

    patient_stratum: dict[str, str] = {}
    unresolved_patients = []
    for patient in available:
        cases = by_patient_cases.get(patient)
        if not cases:
            unresolved_patients.append(patient)
            continue
        first = min(cases, key=lambda r: r["case_id"])
        patient_stratum[patient] = primary_finding_of(first)
    if unresolved_patients:
        raise SystemExit(
            f"{len(unresolved_patients)} available patients have no case in mimic_train.json "
            f"(e.g. {sorted(unresolved_patients)[:3]}), so they cannot be stratified. The "
            f"fixed-question pool is supposed to be a subset of the full train pool; this "
            f"means that assumption is violated."
        )

    stratum_pool = Counter(patient_stratum.values())
    print(f"available patients by primary-finding stratum: {dict(stratum_pool)}", flush=True)

    quota = _largest_remainder_quota(dict(stratum_pool), args.n_patients)
    print(f"sampling quota by stratum: {quota}", flush=True)

    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for patient, stratum in patient_stratum.items():
        by_stratum[stratum].append(patient)

    sampled: set[str] = set()
    for stratum, k in quota.items():
        pool = sorted(by_stratum[stratum])
        picked_idx = rng.choice(len(pool), size=k, replace=False)
        for i in sorted(picked_idx):
            sampled.add(pool[i])

    # THE HARD CHECK. Not a comment: a sampled patient touching test or any existing store means
    # this cohort is not the "untouched" replication the issue exists to produce.
    leak_test = sampled & test_subjects
    leak_touched = sampled & touched
    if leak_test or leak_touched:
        raise SystemExit(
            f"disjointness violated after sampling: {len(leak_test)} sampled patients overlap "
            f"the test split, {len(leak_touched)} overlap an existing store. This must be zero. "
            f"Refusing to write a leaking cohort."
        )
    print(f"sampled {len(sampled)} patients, disjointness confirmed "
          f"(test overlap=0, touched overlap=0)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_finding_counts = {}
    total_pairs = 0
    for finding, records in finding_pairs.items():
        cohort = [r for r in records if subject_of(r["concordant_image_id"]) in sampled]
        out_path = args.out_dir / f"mimic_frozen273_{finding}.json"
        out_path.write_text(json.dumps(cohort))
        per_finding_counts[finding] = len(cohort)
        total_pairs += len(cohort)
        print(f"  {finding:28s} {len(cohort):5d} pairs -> {out_path}", flush=True)

    # The probe-AUROC statistic applies the FROZEN layer-20 probe (fit once on the existing test
    # residual stores, see configs/frozen_protocol_273.json.frozen_probe_source) to this cohort,
    # so only the findings that probe was fit on need residuals cached here; every other finding
    # is a readout-only (--no-residuals) run.
    probe_findings = [
        f.lower().replace(" ", "_")
        for f in protocol.get("frozen_probe_source", {}).get("findings", [])
    ]
    residual_pairs = sum(per_finding_counts.get(f, 0) for f in probe_findings)

    # sizing estimate: two forward passes per pair (concordant + discordant), 0.75s/pair measured
    # elsewhere in this project (#267's docstring).
    est_gpu_hours_no_resid = total_pairs * 0.75 / 3600
    est_gpu_hours_resid_subset = residual_pairs * 0.75 / 3600

    summary = {
        "issue": "#273",
        "experiment": "EXP-M67 frozen-protocol replication, stage 1: cohort sampling (CPU only)",
        "protocol_path": str(args.protocol),
        "protocol_sha256": protocol_hash,
        "seed": seed,
        "n_patients_requested": args.n_patients,
        "n_patients_sampled": len(sampled),
        "test_subjects": len(test_subjects),
        "touched_subjects": len(touched),
        "forbidden_subjects": len(forbidden),
        "available_disjoint_subjects": len(available),
        "disjointness": {
            "test_overlap": len(leak_test),
            "touched_overlap": len(leak_touched),
        },
        "stratum_pool": dict(stratum_pool),
        "stratum_quota": quota,
        "per_finding_pair_counts": per_finding_counts,
        "total_pairs": total_pairs,
        "probe_findings": probe_findings,
        "residual_subset_pairs": residual_pairs,
        "estimated_gpu_hours_no_residuals_pass": est_gpu_hours_no_resid,
        "estimated_gpu_hours_residual_subset_pass": est_gpu_hours_resid_subset,
        "out_dir": str(args.out_dir),
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2))
    print(f"DONE, wrote {args.out_summary}", flush=True)


if __name__ == "__main__":
    main()

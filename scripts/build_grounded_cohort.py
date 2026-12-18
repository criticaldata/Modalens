#!/usr/bin/env python3
"""EXP-M62 #268 stage 1: harvest the grounded train cohort from the ALREADY-CACHED stores.

The issue budgeted about 8.3 GPU-hours to screen a fresh 40,000-pair sample for an expected 340
to 550 grounded cases. That screen turns out to be redundant: fourteen
``perfinding_*_train_n12000_27b.npz`` readout stores already exist, covering 168,000 train pairs,
and they carry exactly the concordant/discordant readouts the screen would have produced. Mining
them yields 9,809 grounded observations over 6,029 distinct cases and 2,426 patients at ZERO GPU
cost, roughly 20x the issue's target, with zero overlap against the 293 test patients.

This driver does stage 1 on CPU: read every train store, label each case with
``label_image_ignoring``, emit the grounded cohort plus a patient-disjoint matched sample of
image-ignoring controls as a pair file that stage 2 can cache WITH residuals.

Two things it refuses to get wrong:

* **Patient disjointness against test.** Asserted, not assumed. The grounded cohort exists to
  train probes that are then evaluated on the test split, so a single shared subject would leak.
* **Matching by patient, not by case.** The ignoring controls are drawn from patients who
  contribute no grounded case at all. Drawing them case-wise would put the same patient's
  anatomy on both sides of the contrast, and a probe would then key on the patient rather than
  on grounding, which is the #87 leakage failure in a new place.

Writes aggregate structure only. No report text, and case ids are dicom ids, so the summary
counts patients and cases without listing either; only the pair file (which stays in $WORK,
never the repo) carries ids.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from modalens.trajectory import label_image_ignoring

_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def subject_of(image_id: str) -> str | None:
    match = _SUBJECT_RE.search(image_id or "")
    return match.group(1) if match else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stores", nargs="+", required=True, help="cached train readout .npz stores")
    ap.add_argument("--pairs-dir", type=Path, required=True,
                    help="directory holding mimic_train_<finding>.json")
    ap.add_argument("--test-pairs", type=Path, required=True,
                    help="test pair file, for the leakage assertion")
    ap.add_argument("--out-pairs", type=Path, required=True, help="stage-2 cohort pair file")
    ap.add_argument("--out-summary", type=Path, required=True, help="aggregate run.json")
    ap.add_argument("--match-ratio", type=float, default=1.0,
                    help="ignoring controls per grounded case")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    test_subjects = {
        subject_of(d["concordant_image_id"])
        for d in json.loads(args.test_pairs.read_text())
    } - {None}
    print(f"test subjects: {len(test_subjects)}", flush=True)

    grounded: dict[str, dict] = {}
    ignoring: dict[str, dict] = {}
    grounded_findings: dict[str, set[str]] = defaultdict(set)
    per_finding = []

    for store_path in args.stores:
        name = Path(store_path).name
        finding = name.replace("perfinding_", "").split("_train_")[0]
        pair_file = args.pairs_dir / f"mimic_train_{finding}.json"
        if not pair_file.is_file():
            raise FileNotFoundError(f"no pair file for {finding} at {pair_file}")
        by_id = {d["case_id"]: d for d in json.loads(pair_file.read_text())}

        store = np.load(store_path, allow_pickle=True)
        case_ids = [str(c) for c in store["case_ids"]]
        concordant, discordant = store["concordant"], store["discordant"]
        n_g = n_i = 0
        g_subjects = set()
        for i, cid in enumerate(case_ids):
            record = by_id.get(cid)
            if record is None:
                continue
            is_ignoring = label_image_ignoring(concordant[i], discordant[i])
            target = ignoring if is_ignoring else grounded
            target.setdefault(cid, record)
            if is_ignoring:
                n_i += 1
            else:
                n_g += 1
                grounded_findings[finding].add(cid)
                subject = subject_of(record["concordant_image_id"])
                if subject:
                    g_subjects.add(subject)
        per_finding.append({
            "finding": finding,
            "n_cases": len(case_ids),
            "n_grounded": n_g,
            "grounded_rate": n_g / len(case_ids) if case_ids else 0.0,
            "n_grounded_patients": len(g_subjects),
        })
        print(f"{finding:32s} n={len(case_ids):6d} grounded={n_g:5d} "
              f"({100 * n_g / max(1, len(case_ids)):5.2f}%) patients={len(g_subjects):4d}",
              flush=True)

    # A case_id can appear in several per-finding stores under different questions. If ANY store
    # labelled it grounded it belongs in the grounded arm, so drop it from the ignoring pool
    # rather than letting it sit in both.
    for cid in grounded:
        ignoring.pop(cid, None)

    grounded_subjects = {subject_of(r["concordant_image_id"]) for r in grounded.values()} - {None}
    leak = grounded_subjects & test_subjects
    if leak:
        raise SystemExit(
            f"LEAKAGE: {len(leak)} subjects appear in both the grounded train cohort and the "
            "test split. The cohort exists to train probes evaluated on test, so this must be "
            "zero. Refusing to write a leaking cohort."
        )
    print(f"\ngrounded: {len(grounded)} cases / {len(grounded_subjects)} patients, "
          f"test overlap 0 (asserted)", flush=True)

    # Controls come from patients with NO grounded case anywhere, so no subject straddles the
    # contrast. This is stricter than a case-level match and is the point of the exercise.
    clean_ignoring = {
        cid: rec for cid, rec in ignoring.items()
        if subject_of(rec["concordant_image_id"]) not in grounded_subjects
        and subject_of(rec["concordant_image_id"]) not in test_subjects
    }
    rng = np.random.default_rng(args.seed)
    n_controls = min(len(clean_ignoring), int(round(args.match_ratio * len(grounded))))
    control_ids = list(clean_ignoring)
    control_ids.sort()
    picked = rng.choice(len(control_ids), size=n_controls, replace=False)
    controls = {control_ids[i]: clean_ignoring[control_ids[i]] for i in sorted(picked)}
    control_subjects = {subject_of(r["concordant_image_id"]) for r in controls.values()} - {None}
    print(f"ignoring controls: {len(controls)} cases / {len(control_subjects)} patients "
          f"(pool of {len(clean_ignoring)} from grounded-free, test-free patients)", flush=True)
    assert not (control_subjects & grounded_subjects), "control/grounded patient overlap"
    assert not (control_subjects & test_subjects), "control/test patient overlap"

    cohort = [{**rec, "_arm": "grounded"} for rec in grounded.values()]
    cohort += [{**rec, "_arm": "ignoring"} for rec in controls.values()]
    # _arm is metadata for stage 2's analysis, not a Pair field, so strip it into a sidecar map
    # rather than writing a pair file that Pair(**record) would reject.
    arms = {rec["case_id"]: rec.pop("_arm") for rec in cohort}
    args.out_pairs.parent.mkdir(parents=True, exist_ok=True)
    args.out_pairs.write_text(json.dumps(cohort))
    args.out_pairs.with_suffix(".arms.json").write_text(json.dumps(arms))
    print(f"wrote {len(cohort)} pairs to {args.out_pairs}", flush=True)

    est_gb = len(cohort) * 1.3 / 1024
    print(f"stage-2 residual estimate: {len(cohort)} cases x ~1.3 MB = ~{est_gb:.2f} GB", flush=True)

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps({
        "issue": "#268",
        "experiment": "EXP-M62 stage 1, mined from already-cached train stores (0 GPU hours)",
        "n_stores": len(args.stores),
        "n_train_pairs_screened": sum(r["n_cases"] for r in per_finding),
        "n_grounded_observations": sum(r["n_grounded"] for r in per_finding),
        "n_grounded_cases": len(grounded),
        "n_grounded_patients": len(grounded_subjects),
        "n_control_cases": len(controls),
        "n_control_patients": len(control_subjects),
        "test_patient_overlap": 0,
        "match_ratio": args.match_ratio,
        "seed": args.seed,
        "per_finding": per_finding,
        "grounded_cases_per_finding": {k: len(v) for k, v in sorted(grounded_findings.items())},
        "stage2_residual_estimate_gb": est_gb,
        "cohort_pairs_file": str(args.out_pairs),
    }, indent=2))
    print(f"DONE, wrote {args.out_summary}", flush=True)
    print("finding overlap histogram (cases grounded under N findings): "
          f"{dict(Counter(sum(cid in v for v in grounded_findings.values()) for cid in grounded))}",
          flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""EXP-M41 #96: equity, does grounding failure fall unevenly across patient subgroups.

Joins the already-cached readout stores against the demographic data this project actually has
access to: ``mimic-cxr-gemma/insurance_dataset_8_1_1_PMMthree_{train,val,test}_medgemmaChecked.csv``
(gender, anchor_age, new_insurance_type, race), keyed on dicom_id. No MIMIC-IV patients/admissions
table exists anywhere under the shared data path this project reads from, so age/sex/race here
come from this file, not a separate demographics join; that is the honest scope, not a shortcut.

THE BINDING CONSTRAINT, stated up front rather than discovered by reading a small n column. This
demographic file is a stratified ~19k-dicom subsample of the full MIMIC-CXR-JPG release, not full
coverage, and it was built for a different partition than this project's own official-PhysioNet
test split. Joining it against the 3,199-pair test cohort used everywhere else in this project
yields a SMALL overlap (double digits, not thousands). That is reported explicitly, and every
subgroup cell below a preregistered minimum n is flagged as underpowered and NOT read as a claim,
per this issue's own DoD.

CPU only, reads already-cached readout stores, no model load.

MULTIPLE COMPARISONS. Every subgroup contrast (5 insurance pairs, 1 sex pair, up to 10 race pairs,
1 age-median-split pair) gets a two-proportion z-test on the flip rate, then a Bonferroni
correction across the total number of contrasts actually run (not a fixed assumed count, since
race categories vary by which ones clear the minimum n).

PREREGISTERED MINIMUM N: 20 cases per subgroup cell (matching #79's own underpowered threshold),
set here before any result is read.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from modalens.trajectory import analyze_case, softmax

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
GEMMA_DIR = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-gemma")
MIN_N = 20

FINDINGS = [
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax",
    "support_devices", "no_finding",
]


def _dicom_of(image_id: str) -> str:
    return image_id.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def _load_demographics() -> dict[str, dict]:
    import csv

    table: dict[str, dict] = {}
    for split in ("train", "val", "test"):
        path = GEMMA_DIR / f"insurance_dataset_8_1_1_PMMthree_{split}_medgemmaChecked.csv"
        if not path.is_file():
            continue
        with path.open() as f:
            for row in csv.DictReader(f):
                table[row["dicom_id"]] = {
                    "gender": row.get("gender"),
                    "age": float(row["anchor_age"]) if row.get("anchor_age") else None,
                    "insurance": row.get("new_insurance_type"),
                    "race": row.get("race"),
                }
    return table


def _two_proportion_z(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float] | None:
    """Two-sided z-test on the difference of two proportions. None if either n is 0."""
    if n1 == 0 or n2 == 0:
        return None
    p1, p2 = x1 / n1, x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return (0.0, 1.0)
    z = (p1 - p2) / se
    p = 2 * (1 - _norm_cdf(abs(z)))
    return (float(z), float(p))


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    demo = _load_demographics()
    print(f"demographic table: {len(demo)} dicoms across train/val/test gemma CSVs", flush=True)

    rows = []
    for finding in FINDINGS:
        store_path = WORK / "stores" / f"perfinding_{finding}_{args.split}_n3199_27b.npz"
        pairs_path = WORK / "pairs" / f"mimic_{args.split}_{finding}.json"
        if not store_path.is_file() or not pairs_path.is_file():
            continue
        data = np.load(store_path, allow_pickle=True)
        case_ids = [str(c) for c in data["case_ids"]]
        con, dis = data["concordant"], data["discordant"]
        answer_labels = [str(a) for a in data["answer_labels"]]
        by_case = {r["case_id"]: r for r in json.loads(pairs_path.read_text())}

        pred_con = [answer_labels[int(softmax(con[i, -1]).argmax())] for i in range(len(case_ids))]
        pred_dis = [answer_labels[int(softmax(dis[i, -1]).argmax())] for i in range(len(case_ids))]

        for i, cid in enumerate(case_ids):
            pair = by_case.get(cid)
            if pair is None:
                continue
            dicom = _dicom_of(pair["concordant_image_id"])
            d = demo.get(dicom)
            if d is None:
                continue
            traj = analyze_case(cid, con[i], dis[i], threshold=args.threshold)
            rows.append({
                "flip": pred_con[i] != pred_dis[i],
                "never_diverged": bool(traj.never_diverged),
                "gender": d["gender"], "age": d["age"],
                "insurance": d["insurance"], "race": d["race"],
            })

    n_total = len(rows)
    print(f"matched cases with demographics: {n_total} of the full test cohort's "
          f"case-question rows", flush=True)

    def cell(mask: list[bool]) -> dict:
        n = sum(mask)
        flips = sum(r["flip"] for r, m in zip(rows, mask) if m)
        never_div = sum(r["never_diverged"] for r, m in zip(rows, mask) if m)
        return {
            "n": n,
            "underpowered": n < MIN_N,
            "flip_rate": flips / n if n else None,
            "n_flips": flips,
            "never_diverged_rate": never_div / n if n else None,
        }

    subgroups: dict[str, dict] = {}

    genders = sorted({r["gender"] for r in rows if r["gender"]})
    subgroups["gender"] = {
        g: cell([r["gender"] == g for r in rows]) for g in genders
    }

    insurances = sorted({r["insurance"] for r in rows if r["insurance"]})
    subgroups["insurance"] = {
        ins: cell([r["insurance"] == ins for r in rows]) for ins in insurances
    }

    races = sorted({r["race"] for r in rows if r["race"]})
    race_cells = {race: cell([r["race"] == race for r in rows]) for race in races}
    subgroups["race"] = {r: c for r, c in race_cells.items() if not c["underpowered"]}
    subgroups["race_underpowered_dropped"] = [r for r, c in race_cells.items() if c["underpowered"]]

    ages = [r["age"] for r in rows if r["age"] is not None]
    if ages:
        median_age = float(np.median(ages))
        subgroups["age_median_split"] = {
            "median_age": median_age,
            "below_or_at_median": cell(
                [r["age"] is not None and r["age"] <= median_age for r in rows]
            ),
            "above_median": cell(
                [r["age"] is not None and r["age"] > median_age for r in rows]
            ),
        }

    # Pairwise contrasts within each demographic axis, powered cells only.
    contrasts = []
    for axis_name, cells in (
        ("gender", subgroups["gender"]),
        ("insurance", subgroups["insurance"]),
        ("race", subgroups["race"]),
        ("age_median_split", {
            k: v for k, v in subgroups.get("age_median_split", {}).items()
            if isinstance(v, dict)
        }),
    ):
        keys = [k for k, v in cells.items() if not v.get("underpowered", True)]
        for a, b in itertools.combinations(keys, 2):
            ca, cb = cells[a], cells[b]
            z_p = _two_proportion_z(ca["n_flips"], ca["n"], cb["n_flips"], cb["n"])
            if z_p is None:
                continue
            z, p = z_p
            contrasts.append({
                "axis": axis_name, "group_a": a, "group_b": b,
                "flip_rate_a": ca["flip_rate"], "flip_rate_b": cb["flip_rate"],
                "n_a": ca["n"], "n_b": cb["n"], "z": z, "p_uncorrected": p,
            })

    n_contrasts = len(contrasts)
    for c in contrasts:
        c["p_bonferroni"] = min(1.0, c["p_uncorrected"] * n_contrasts) if n_contrasts else None
        c["significant_bonferroni_0_05"] = (
            c["p_bonferroni"] is not None and c["p_bonferroni"] < 0.05
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "issue": "#96",
        "experiment": "EXP-M41 equity: grounding failure across insurance/demographic subgroups",
        "data_source": (
            "mimic-cxr-gemma/insurance_dataset_8_1_1_PMMthree_{train,val,test}_medgemmaChecked.csv, "
            "joined on dicom_id; no MIMIC-IV patients/admissions table found under the shared "
            "data path, so age/sex/race come from this file only"
        ),
        "n_full_test_cohort_case_questions": 44786,
        "n_matched_with_demographics": n_total,
        "coverage_note": (
            "the demographic file is a stratified ~19k-dicom subsample of the full release, not "
            "full coverage, and was built for a different partition than this project's own "
            "official test split; the resulting overlap is small and every cell below "
            f"n={MIN_N} is flagged underpowered and not read as a claim, per this issue's own DoD"
        ),
        "min_n_preregistered": MIN_N,
        "subgroups": subgroups,
        "n_contrasts_bonferroni_denominator": n_contrasts,
        "contrasts": contrasts,
    }, indent=2))
    print(f"wrote {out}", flush=True)
    print(f"{n_contrasts} pairwise contrasts run, Bonferroni-corrected", flush=True)
    for c in contrasts:
        flag = "SIG" if c["significant_bonferroni_0_05"] else "ns"
        print(f"  [{flag}] {c['axis']:16s} {c['group_a']:14s} vs {c['group_b']:14s} "
              f"({c['n_a']}/{c['n_b']}) p_bonf={c['p_bonferroni']:.4f}", flush=True)


if __name__ == "__main__":
    main()

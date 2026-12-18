#!/usr/bin/env python3
"""Wave 6 G9: Clinical Subgroup, Projection-View, and Acute neg->pos Stratification.

Pure-CPU stratification of already-saved MODALENS predictions joined against institutional
MIMIC-CXR metadata (ViewPosition: portable AP vs upright PA + same-view vs cross-view
transitions) and MIMIC-IV v3.1 aggregate demographics (sex, age brackets), plus exact
per-finding neg->pos newly positive sensitivity and Tier 1 acute vs Tier 2 chronic
breakdowns across:
  1. Primary 13-question cohort (41,587 trials, 293 patients): +R, -R, MIT-2, MIT-3b.
  2. Held-out 6-finding MIT-6 cohort (3,618 trials, 62 patients):
     +R, -R, MIT-2, MIT-3b, MIT-6 (MedGemma-4B), MIT-6 (MedGemma-27B).

The swapped image's label is the asked finding's label of the swapped study: both cohorts
come from the loaders of run_wave6_cpu_dca.py, which call
modalens.datasets.mimic_cxr.substitute_asked_label and do not read the stored
``discordant_answer`` field.

Strictly aggregate statistics only (zero raw MIMIC identifiers ever emitted on disk).
All CIs are 2,000-draw patient-clustered 95% percentile bootstraps (seed 0).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK_RUNS = Path("/orcd/pool/005/sebasmos/modalens-runs")
MIMIC_META_GZ = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz")
MIMIC_PATIENTS_GZ = Path(
    "/orcd/pool/006/lceli_shared/mimic-iv-clinical-dua/physionet.org/files/mimiciv/3.1/hosp/patients.csv.gz"
)
sys.path.insert(0, str(ROOT / "scripts"))
from run_wave6_cpu_dca import (  # noqa: E402
    FINDINGS_6,
    FINDINGS_13,
    REF_RUN_JSON,
    boot_ratio,
    load_cohort_heldout_6q,
    load_cohort_primary_13q,
    make_boot_weights,
    sanitize_json,
    sha256_file,
    summarize_boot,
)
from runrecord import schema_errors  # noqa: E402

PATH_RE = re.compile(r"/(p\d+)/(s\d+)/([0-9a-f-]+)\.jpg$")

TIER1_ACUTE = {
    "pneumothorax",
    "edema",
    "pneumonia",
    "consolidation",
    "pleural_effusion",
}
TIER2_SUBACUTE_CHRONIC = set(FINDINGS_13) - TIER1_ACUTE


def age_bracket(age: int | None) -> str:
    if age is None or age < 0:
        return "unknown"
    if age < 50:
        return "<50"
    if age < 65:
        return "50-64"
    if age < 80:
        return "65-79"
    return ">=80"


def view_transition_group(view_c: str, view_d: str) -> str:
    if view_c == "AP" and view_d == "AP":
        return "AP->AP"
    if view_c == "PA" and view_d == "PA":
        return "PA->PA"
    if {view_c, view_d} == {"AP", "PA"}:
        return "cross_view_AP_PA"
    return "other_or_unspecified"


def load_pair_metadata() -> dict[int, dict[str, str]]:
    """Join pair_index -> ViewPosition and aggregate sex/age bracket (no raw IDs stored)."""
    pairs = json.loads((WORK_RUNS / "pairs" / "mimic_test.json").read_text())
    dicom_view: dict[str, str] = {}
    with gzip.open(MIMIC_META_GZ, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            dicom_view[row["dicom_id"]] = row["ViewPosition"].strip().upper() or "UNSPECIFIED"

    pat_demo: dict[str, tuple[str, int]] = {}
    if MIMIC_PATIENTS_GZ.is_file():
        with gzip.open(MIMIC_PATIENTS_GZ, "rt", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pat_demo["p" + row["subject_id"].strip()] = (
                    row["gender"].strip().upper(),
                    int(row["anchor_age"]),
                )

    out: dict[int, dict[str, str]] = {}
    for i, p in enumerate(pairs):
        mc = PATH_RE.search(p["concordant_image_id"])
        md = PATH_RE.search(p["discordant_image_id"])
        pat = mc.group(1) if mc else ""
        vc = dicom_view.get(mc.group(3), "UNSPECIFIED") if mc else "UNSPECIFIED"
        vd = dicom_view.get(md.group(3), "UNSPECIFIED") if md else "UNSPECIFIED"
        sex, age = pat_demo.get(pat, ("unknown", -1))
        out[i] = {
            "view_conc": vc if vc in ("AP", "PA") else "other_or_unspecified",
            "view_disc": vd if vd in ("AP", "PA") else "other_or_unspecified",
            "view_transition": view_transition_group(vc, vd),
            "sex": sex if sex in ("F", "M") else "unknown",
            "age_group": age_bracket(age),
        }
    return out


def subgroup_metrics_for_mask(
    data: dict,
    arm_order: list[str],
    mask: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {"n_trials": 0, "n_patients": 0, "arms": {}}

    pats = data["patient"][idx]
    yc = data["yc"][idx]
    yd = data["yd"][idx]
    w, inv, n_pat = make_boot_weights(pats, n_boot, seed)

    all_m = np.ones(idx.size, dtype=bool)
    pos_c = yc == 1
    neg_c = yc == 0
    chg = yc != yd
    np_m = (yc == 0) & (yd == 1)
    pn_m = (yc == 1) & (yd == 0)

    arms_out = {}
    for arm in arm_order:
        pc = data["arms_c"][arm][idx]
        pd = data["arms_d"][arm][idx]

        flip_pt, flip_b, flip_num, flip_n = boot_ratio(w, inv, n_pat, pc != pd, all_m)
        dec_pt, dec_b, dec_num, dec_n = boot_ratio(w, inv, n_pat, pc != pd, chg)
        acc_c_pt, acc_c_b, acc_c_num, acc_c_n = boot_ratio(w, inv, n_pat, pc == yc, all_m)
        sens_c_pt, sens_c_b, _, _ = boot_ratio(w, inv, n_pat, pc == 1, pos_c)
        spec_c_pt, spec_c_b, _, _ = boot_ratio(w, inv, n_pat, pc == 0, neg_c)
        bal_c_pt = 0.5 * (sens_c_pt + spec_c_pt) if (pos_c.any() and neg_c.any()) else float("nan")
        bal_c_b = 0.5 * (sens_c_b + spec_c_b)

        chg_pt, chg_b, chg_num, chg_n = boot_ratio(w, inv, n_pat, pd == yd, chg)
        np_pt, np_b, np_num, np_n = boot_ratio(w, inv, n_pat, pd == 1, np_m)
        pn_pt, pn_b, pn_num, pn_n = boot_ratio(w, inv, n_pat, pd == 0, pn_m)

        arms_out[arm] = {
            "flip_rate": summarize_boot(flip_pt, flip_b, flip_n, flip_num),
            "decisive_flip_rate": summarize_boot(dec_pt, dec_b, dec_n, dec_num),
            "conc_acc": summarize_boot(acc_c_pt, acc_c_b, acc_c_n, acc_c_num),
            "conc_bal_acc": summarize_boot(bal_c_pt, bal_c_b, acc_c_n),
            "chg_disc_acc": summarize_boot(chg_pt, chg_b, chg_n, chg_num),
            "neg_to_pos_sens": summarize_boot(np_pt, np_b, np_n, np_num),
            "pos_to_neg_sens": summarize_boot(pn_pt, pn_b, pn_n, pn_num),
        }

    return {
        "n_trials": int(idx.size),
        "n_patients": int(n_pat),
        "n_changed": int(chg.sum()),
        "n_neg_to_pos": int(np_m.sum()),
        "n_pos_to_neg": int(pn_m.sum()),
        "arms": arms_out,
    }


def stratify_cohort(
    data: dict,
    pair_meta: dict[int, dict[str, str]],
    arm_order: list[str],
    finding_list: list[str],
    n_boot: int,
    seed: int,
) -> dict:
    pis = data["pair_index"]
    view_disc = np.array([pair_meta[int(pi)]["view_disc"] for pi in pis])
    view_trans = np.array([pair_meta[int(pi)]["view_transition"] for pi in pis])
    sex = np.array([pair_meta[int(pi)]["sex"] for pi in pis])
    age_grp = np.array([pair_meta[int(pi)]["age_group"] for pi in pis])
    findings = data["finding"]
    tier = np.array(["tier1_acute" if str(f) in TIER1_ACUTE else "tier2_subacute_chronic" for f in findings])

    def _run_axis(arr: np.ndarray, values: list[str]) -> dict:
        return {
            v: subgroup_metrics_for_mask(data, arm_order, arr == v, n_boot, seed)
            for v in values
            if bool((arr == v).any())
        }

    return {
        "pooled": subgroup_metrics_for_mask(
            data, arm_order, np.ones(len(pis), dtype=bool), n_boot, seed
        ),
        "by_substitute_view": _run_axis(view_disc, ["AP", "PA", "other_or_unspecified"]),
        "by_view_transition": _run_axis(
            view_trans, ["AP->AP", "PA->PA", "cross_view_AP_PA", "other_or_unspecified"]
        ),
        "by_sex": _run_axis(sex, ["F", "M", "unknown"]),
        "by_age_group": _run_axis(age_grp, ["<50", "50-64", "65-79", ">=80", "unknown"]),
        "by_clinical_severity_tier": _run_axis(tier, ["tier1_acute", "tier2_subacute_chronic"]),
        "by_finding": _run_axis(findings, finding_list),
    }


def render_latex_table(summary: dict) -> str:
    c6 = summary["cohorts"]["heldout_6q_mit6"]
    lines = [
        "% Auto-generated by scripts/run_wave6_cpu_subgroups.py",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Finding & $n_{\\text{neg}\\to\\text{pos}}$ & +R & -R & MIT-2 & MIT-3b & MIT-6 (4B) & MIT-6 (27B) \\\\",
        "\\midrule",
    ]
    for f in FINDINGS_6:
        blk = c6["by_finding"][f]
        n_np = blk["n_neg_to_pos"]
        vals = [
            f"{100.0 * blk['arms'][a]['neg_to_pos_sens']['point']:.2f}\\%"
            for a in ("full", "no_report", "mit2_fallback", "mit3b", "mit6_4b", "mit6_27b")
        ]
        fname = f.replace("_", " ").title()
        lines.append(f"{fname} & {n_np} & " + " & ".join(vals) + " \\\\")
    blk = c6["pooled"]
    vals = [
        f"{100.0 * blk['arms'][a]['neg_to_pos_sens']['point']:.2f}\\%"
        for a in ("full", "no_report", "mit2_fallback", "mit3b", "mit6_4b", "mit6_27b")
    ]
    lines.append("\\midrule")
    lines.append(f"Pooled (6q) & {blk['n_neg_to_pos']} & " + " & ".join(vals) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-record", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=WORK_RUNS / "wave6" / "g9_subgroups",
                    help="where summary.json is written")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    primary, inputs_13 = load_cohort_primary_13q()
    heldout, inputs_6 = load_cohort_heldout_6q(primary)
    pair_meta = load_pair_metadata()

    res_13 = stratify_cohort(
        primary,
        pair_meta,
        arm_order=["full", "no_report", "mit2_fallback", "mit3b"],
        finding_list=FINDINGS_13,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    res_6 = stratify_cohort(
        heldout,
        pair_meta,
        arm_order=["full", "no_report", "mit2_fallback", "mit3b", "mit6_4b", "mit6_27b"],
        finding_list=FINDINGS_6,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    summary = sanitize_json(
        {
            "experiment": "Wave 6 G9: Clinical Subgroup, Projection-View, and Acute neg->pos Stratification",
            "n_boot": args.n_boot,
            "seed": args.seed,
            "tier1_acute_findings": sorted(TIER1_ACUTE),
            "tier2_subacute_chronic_findings": sorted(TIER2_SUBACUTE_CHRONIC),
            "cohorts": {
                "primary_13q": res_13,
                "heldout_6q_mit6": res_6,
            },
            "limitations": [
                "MIMIC-IV v3.1 demographic linkage covers 3,036 of 3,199 test pairs (94.9%); the remaining 163 pairs are aggregated in the unknown stratum.",
                "Strictly aggregate statistics are reported; zero patient, study, or DICOM identifiers are written to disk.",
            ],
        }
    )
    summary_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"

    work_out = args.out_dir
    work_out.mkdir(parents=True, exist_ok=True)
    (work_out / "summary.json").write_text(summary_text, encoding="utf-8")

    # Print concise summary
    print("=== G9 Primary 13q: ViewPosition (AP vs PA) & Transitions ===")
    for axis in ("by_substitute_view", "by_view_transition", "by_sex", "by_age_group", "by_clinical_severity_tier"):
        print(f"  [{axis}]")
        for k, blk in summary["cohorts"]["primary_13q"][axis].items():
            if k in ("other_or_unspecified", "unknown"):
                continue
            f_m = blk["arms"]["full"]
            m3_m = blk["arms"]["mit3b"]
            print(
                f"    {k:24s} (n={blk['n_trials']:5d}, pat={blk['n_patients']:3d}): "
                f"+R flip={100*f_m['flip_rate']['point']:4.2f}% n2p={100*f_m['neg_to_pos_sens']['point']:5.2f}% | "
                f"MIT-3b flip={100*m3_m['flip_rate']['point']:5.2f}% n2p={100*m3_m['neg_to_pos_sens']['point']:5.2f}%"
            )

    print("=== G9 Held-out 6q: Per-finding neg->pos sensitivity (+R vs MIT-3b vs MIT-6 4B/27B) ===")
    for f in FINDINGS_6:
        blk = summary["cohorts"]["heldout_6q_mit6"]["by_finding"][f]
        print(
            f"  {f:18s} (n_np={blk['n_neg_to_pos']:3d}): "
            f"+R={100*blk['arms']['full']['neg_to_pos_sens']['point']:5.2f}%, "
            f"-R={100*blk['arms']['no_report']['neg_to_pos_sens']['point']:5.2f}%, "
            f"MIT-2={100*blk['arms']['mit2_fallback']['neg_to_pos_sens']['point']:5.2f}%, "
            f"MIT-3b={100*blk['arms']['mit3b']['neg_to_pos_sens']['point']:5.2f}%, "
            f"MIT-6(4B)={100*blk['arms']['mit6_4b']['neg_to_pos_sens']['point']:5.2f}%, "
            f"MIT-6(27B)={100*blk['arms']['mit6_27b']['neg_to_pos_sens']['point']:5.2f}%"
        )
    p6 = summary["cohorts"]["heldout_6q_mit6"]["pooled"]
    print(
        f"  POOLED 6q          (n_np={p6['n_neg_to_pos']:3d}): "
        f"+R={100*p6['arms']['full']['neg_to_pos_sens']['point']:5.2f}%, "
        f"-R={100*p6['arms']['no_report']['neg_to_pos_sens']['point']:5.2f}%, "
        f"MIT-2={100*p6['arms']['mit2_fallback']['neg_to_pos_sens']['point']:5.2f}%, "
        f"MIT-3b={100*p6['arms']['mit3b']['neg_to_pos_sens']['point']:5.2f}%, "
        f"MIT-6(4B)={100*p6['arms']['mit6_4b']['neg_to_pos_sens']['point']:5.2f}%, "
        f"MIT-6(27B)={100*p6['arms']['mit6_27b']['neg_to_pos_sens']['point']:5.2f}%"
    )

    if args.write_record:
        finished = datetime.now(timezone.utc)
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        ts = started.strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{ts}-mimic-cxr-w6-g9-subgroups-{git_commit[:8]}-seed{args.seed}"
        rec_dir = ROOT / "results" / "mimic-cxr" / run_id
        (rec_dir / "metrics").mkdir(parents=True, exist_ok=True)

        art_summary = rec_dir / "metrics" / "summary.json"
        art_summary.write_text(summary_text, encoding="utf-8")
        art_tex = rec_dir / "metrics" / "tables.tex"
        art_tex.write_text(render_latex_table(summary), encoding="utf-8")

        env_lines = [
            f"python={sys.version.split()[0]}",
            f"numpy={np.__version__}",
            f"git_commit={git_commit}",
        ]
        (rec_dir / "environment.txt").write_text("\n".join(env_lines) + "\n", encoding="utf-8")

        in_lines = [f"{sha256_file(p)}  {p.relative_to(WORK_RUNS)}" for p in sorted(set(inputs_13 + inputs_6))]
        in_lines.append(f"{sha256_file(MIMIC_META_GZ)}  mimic-cxr-2.0.0-metadata.csv.gz")
        if MIMIC_PATIENTS_GZ.is_file():
            in_lines.append(f"{sha256_file(MIMIC_PATIENTS_GZ)}  mimiciv-3.1-patients.csv.gz")
        (rec_dir / "inputs.sha256").write_text("\n".join(in_lines) + "\n", encoding="utf-8")

        src_run = json.loads(REF_RUN_JSON.read_text())
        artifacts = [
            {
                "name": "metrics/summary.json",
                "path": str(art_summary.relative_to(ROOT)),
                "sha256": sha256_file(art_summary),
                "size_bytes": art_summary.stat().st_size,
                "committed": True,
            },
            {
                "name": "metrics/tables.tex",
                "path": str(art_tex.relative_to(ROOT)),
                "sha256": sha256_file(art_tex),
                "size_bytes": art_tex.stat().st_size,
                "committed": True,
            },
            {
                "name": "inputs.sha256",
                "path": str((rec_dir / "inputs.sha256").relative_to(ROOT)),
                "sha256": sha256_file(rec_dir / "inputs.sha256"),
                "size_bytes": (rec_dir / "inputs.sha256").stat().st_size,
                "committed": True,
            },
        ]

        c13 = summary["cohorts"]["primary_13q"]
        c6 = summary["cohorts"]["heldout_6q_mit6"]
        record = sanitize_json(
            {
                "schema_version": 1,
                "run_id": run_id,
                "status": "completed",
                "task": "Wave 6 G9: Clinical subgroup (ViewPosition AP/PA, sex, age) and acute neg->pos sensitivity stratification",
                "started_at": started.isoformat(),
                "finished_at": finished.isoformat(),
                "git_commit": git_commit,
                "command": ["python3", "scripts/run_wave6_cpu_subgroups.py", "--write-record"],
                "model": src_run["model"],
                "method": {
                    "readout": "generated",
                    "lens_checkpoint": None,
                    "lens_checkpoint_sha256": None,
                    "prompt_version": "wave6-g9-subgroups-v1",
                    "answer_labels": ["yes", "no"],
                },
                "dataset": src_run["dataset"],
                "environment": {
                    "hardware": "ORCD CPU",
                    "gpu_ids": [],
                    "capture_file": "environment.txt",
                    "capture_sha256": sha256_file(rec_dir / "environment.txt"),
                },
                "artifacts": artifacts,
                "metrics": {
                    "p13_ap_full_flip": c13["by_substitute_view"]["AP"]["arms"]["full"]["flip_rate"]["point"],
                    "p13_pa_full_flip": c13["by_substitute_view"]["PA"]["arms"]["full"]["flip_rate"]["point"],
                    "p13_ap_to_ap_full_flip": c13["by_view_transition"]["AP->AP"]["arms"]["full"]["flip_rate"]["point"],
                    "p13_pa_to_pa_full_flip": c13["by_view_transition"]["PA->PA"]["arms"]["full"]["flip_rate"]["point"],
                    "h6_pooled_n2p_full": c6["pooled"]["arms"]["full"]["neg_to_pos_sens"]["point"],
                    "h6_pooled_n2p_mit3b": c6["pooled"]["arms"]["mit3b"]["neg_to_pos_sens"]["point"],
                    "h6_pooled_n2p_mit6_4b": c6["pooled"]["arms"]["mit6_4b"]["neg_to_pos_sens"]["point"],
                    "h6_pooled_n2p_mit6_27b": c6["pooled"]["arms"]["mit6_27b"]["neg_to_pos_sens"]["point"],
                },
                "limitations": summary["limitations"],
            }
        )
        errs = schema_errors(record)
        assert not errs, f"Schema errors: {errs}"
        (rec_dir / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        chk_targets = ["run.json", "environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex"]
        chk_lines = [f"{sha256_file(rec_dir / rel)}  {rel}" for rel in chk_targets]
        (rec_dir / "checksums.sha256").write_text("\n".join(chk_lines) + "\n", encoding="utf-8")
        print(f"Wrote schema-valid record: {rec_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

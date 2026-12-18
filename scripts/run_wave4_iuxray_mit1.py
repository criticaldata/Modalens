#!/usr/bin/env python3
"""Wave 4 P0: External-cohort MIT-1 two-pass image-first disagreement gating on IU X-Ray.

Joins the four existing MedGemma-27B report-ablation trial files in
work/modalens-runs/iuxray-ablation/ (300 Open-i reports x 13 finding questions = 3,900 trials):
  - full_concordant.json       (+R, original image)
  - full_discordant.json       (+R, swapped image)
  - image_only_concordant.json (-R, original image)
  - image_only_discordant.json (-R, swapped image)

Flags a trial whenever pred(I, Q) != pred(I, R, Q), evaluated across all three readouts
(primary generated answer under "Answer with exactly Yes or No.", token-family argmax,
and lowercase first-token logit readout) with 2,000-rep report-clustered 95% CIs (seed 0).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from run_second_family import assert_no_raw_mimic_ids  # noqa: E402
from runrecord import schema_errors  # noqa: E402
from summarize_asked_finding_rescoring import PatientBoot, ratio, stat  # noqa: E402

READOUTS = (
    ("generated", "generated answer"),
    ("family", "token family"),
    ("readout", "lowercase first token"),
)
CELLS = {
    "full_concordant": ("full", "concordant"),
    "full_discordant": ("full", "discordant"),
    "image_only_concordant": ("image_only", "concordant"),
    "image_only_discordant": ("image_only", "discordant"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_safe_text(path: Path, text: str, *, context: str) -> None:
    assert_no_raw_mimic_ids(text, context=context)
    if "\u2014" in text:
        raise SystemExit(f"Em dash found in {context}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def write_safe_json(path: Path, payload: dict, *, context: str) -> None:
    write_safe_text(path, json.dumps(payload, indent=2) + "\n", context=context)


def load_iuxray_trials(ablation_dir: Path) -> tuple[dict, list[str], np.ndarray, np.ndarray, list[Path]]:
    rows: dict[str, dict] = {}
    ids: list[str] | None = None
    inputs: list[Path] = []
    for cell, (arm, _) in CELLS.items():
        p = ablation_dir / f"{cell}.json"
        inputs.append(p)
        payload = json.loads(p.read_text())
        per = payload["per_case"]
        cids = [r["case_id"] for r in per]
        if ids is None:
            ids = cids
        elif cids != ids:
            raise SystemExit(f"{p}: case_id order differs")
        rows[cell] = {
            "readout": np.array([r[arm] for r in per], dtype=object),
            "family": np.array(
                [
                    "yes" if r[f"{arm}_gen"]["p_yes_family"] >= r[f"{arm}_gen"]["p_no_family"] else "no"
                    for r in per
                ],
                dtype=object,
            ),
            "generated": np.array(
                [r[f"{arm}_gen"]["gen_answer"] or "unscoreable" for r in per],
                dtype=object,
            ),
            "meta": {
                "model": payload.get("model"),
                "revision": payload.get("revision"),
                "answer_instruction": payload.get("answer_instruction"),
                "n": len(per),
            },
        }
    assert ids is not None
    uid = np.array([c.split("__")[0] for c in ids])
    finding = np.array([c.split("__")[1] for c in ids])
    return rows, ids, uid, finding, inputs


def _safe_ratio(boot: PatientBoot, num: np.ndarray, den: np.ndarray) -> dict:
    if int(den.sum()) == 0:
        return {"point": float("nan"), "low": float("nan"), "high": float("nan")}
    with np.errstate(divide="ignore", invalid="ignore"):
        p, b = ratio(boot, num, den)
    return stat(p, b)


def score_slice(
    boot: PatientBoot,
    fc: np.ndarray,
    fd: np.ndarray,
    ic: np.ndarray,
    id_: np.ndarray,
    mask: np.ndarray,
) -> dict:
    valid_c = mask & (fc != "unscoreable") & (ic != "unscoreable")
    valid_d = mask & (fd != "unscoreable") & (id_ != "unscoreable")
    valid_all = valid_c & valid_d

    flip_full = fc != fd
    flip_img = ic != id_
    flag_d = fd != id_
    flag_c = fc != ic
    suppressed_flip = valid_all & flip_img & (~flip_full)
    nonflip_full = valid_all & (~flip_full)
    unflagged_sup = suppressed_flip & (~flag_d)

    with np.errstate(divide="ignore", invalid="ignore"):
        p_flag_d, b_flag_d = ratio(boot, flag_d & valid_d, valid_d)
        p_flag_c, b_flag_c = ratio(boot, flag_c & valid_c, valid_c)
        p_sup_base, b_sup_base = ratio(boot, suppressed_flip, valid_all)
        p_sup_post, b_sup_post = ratio(boot, unflagged_sup, valid_all)
        rel_red_point = (
            float((p_sup_base - p_sup_post) / p_sup_base) if p_sup_base > 0 else float("nan")
        )
        b_rel_red = np.where(b_sup_base > 0, (b_sup_base - b_sup_post) / b_sup_base, np.nan)

    return {
        "n_trials": int(mask.sum()),
        "n_valid_all4": int(valid_all.sum()),
        "n_suppressed_flips": int(suppressed_flip.sum()),
        "full_flip": _safe_ratio(boot, flip_full & valid_all, valid_all),
        "no_report_flip": _safe_ratio(boot, flip_img & valid_all, valid_all),
        "flag_rate_discordant": stat(p_flag_d, b_flag_d),
        "flag_rate_concordant_false_alarm": stat(p_flag_c, b_flag_c),
        "paired_flag_lift": stat(p_flag_d - p_flag_c, b_flag_d - b_flag_c),
        "suppressed_flip_capture": _safe_ratio(boot, flag_d & suppressed_flip, suppressed_flip),
        "nonflip_flag_rate": _safe_ratio(boot, flag_d & nonflip_full, nonflip_full),
        "suppressed_flip_rate_baseline": stat(p_sup_base, b_sup_base),
        "suppressed_flip_rate_unflagged": stat(p_sup_post, b_sup_post),
        "suppressed_flip_relative_reduction": {
            "point": rel_red_point,
            "low": float(np.nanpercentile(b_rel_red, 2.5)),
            "high": float(np.nanpercentile(b_rel_red, 97.5)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ablation-dir", type=Path, default=ROOT / "work" / "modalens-runs" / "iuxray-ablation")
    ap.add_argument("--pairs", type=Path, default=ROOT / "work" / "modalens-runs" / "iu-xray" / "pairs" / "iuxray.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()

    started = datetime.now(timezone.utc)
    rows, ids, uid, finding, inputs = load_iuxray_trials(args.ablation_dir)
    inputs.append(args.pairs)
    boot = PatientBoot(uid, args.n_boot, args.seed)
    n_total = len(ids)
    all_mask = np.ones(n_total, dtype=bool)
    uniq_findings = sorted(set(finding.tolist()))

    readout_results: dict[str, dict] = {}
    per_finding_results: dict[str, dict] = {}
    unscoreable_counts: dict[str, dict[str, int]] = {}

    for key, label in READOUTS:
        fc = rows["full_concordant"][key]
        fd = rows["full_discordant"][key]
        ic = rows["image_only_concordant"][key]
        id_ = rows["image_only_discordant"][key]
        unscoreable_counts[key] = {
            c: int((rows[c][key] == "unscoreable").sum()) for c in CELLS
        }
        res = score_slice(boot, fc, fd, ic, id_, all_mask)
        res["label"] = label
        readout_results[key] = res
        per_finding_results[key] = {}
        for f in uniq_findings:
            fm = finding == f
            per_finding_results[key][f] = score_slice(boot, fc, fd, ic, id_, fm)

    g = readout_results["generated"]
    headline = (
        f"IU X-Ray MIT-1 two-pass image-first disagreement gating on MedGemma-27B "
        f"({n_total:,} trials across {int(len(np.unique(uid)))} Open-i reports, 13 questions): "
        f"flags {100 * g['flag_rate_discordant']['point']:.2f}% "
        f"[{100 * g['flag_rate_discordant']['low']:.2f}, {100 * g['flag_rate_discordant']['high']:.2f}] "
        f"of discordant trials vs {100 * g['flag_rate_concordant_false_alarm']['point']:.2f}% "
        f"[{100 * g['flag_rate_concordant_false_alarm']['low']:.2f}, {100 * g['flag_rate_concordant_false_alarm']['high']:.2f}] "
        f"concordant false alarms (paired lift {100 * g['paired_flag_lift']['point']:+.2f} pp "
        f"[{100 * g['paired_flag_lift']['low']:+.2f}, {100 * g['paired_flag_lift']['high']:+.2f}]), "
        f"capturing {100 * g['suppressed_flip_capture']['point']:.2f}% "
        f"[{100 * g['suppressed_flip_capture']['low']:.2f}, {100 * g['suppressed_flip_capture']['high']:.2f}] "
        f"of report-suppressed image flips ({g['n_suppressed_flips']} trials where -R flips while +R stays anchored)."
    )

    summary = {
        "experiment": "Wave 4 P0: External-cohort MIT-1 two-pass image-first disagreement gating on IU X-Ray",
        "config": {
            "n_trials": n_total,
            "n_reports": int(len(np.unique(uid))),
            "n_findings": len(uniq_findings),
            "n_boot": args.n_boot,
            "seed": args.seed,
            "cluster_unit": "Open-i report uid",
            "units": {c: rows[c]["meta"] for c in CELLS},
        },
        "unscoreable": unscoreable_counts,
        "readouts": readout_results,
        "per_finding": per_finding_results,
        "headline": headline,
    }

    work_dir = ROOT / "work" / "modalens-runs" / "wave4" / "iuxray-mit1"
    write_safe_json(work_dir / "summary.json", summary, context="wave4 iuxray mit1 work summary")
    print(headline)

    if not args.write_record:
        return

    finished = datetime.now(timezone.utc)
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    short_sha = git_commit[:8]
    ts = started.strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{ts}-iuxray-mit1-disagreement-{short_sha}-seed{args.seed}"
    rec_dir = ROOT / "results" / "iu-xray" / run_id
    (rec_dir / "metrics").mkdir(parents=True, exist_ok=True)

    write_safe_json(rec_dir / "metrics" / "summary.json", summary, context="iuxray mit1 summary.json")

    tex_lines = [
        "% IU X-Ray MIT-1 two-pass disagreement gating (3,900 trials, 300 Open-i reports)",
        "% Readout & Discordant flag & Concordant FA & Paired lift & Suppressed-flip capture",
    ]
    for key, label in READOUTS:
        r = readout_results[key]
        fd_s = (
            f"{100 * r['flag_rate_discordant']['point']:.2f}\\% "
            f"[{100 * r['flag_rate_discordant']['low']:.2f}, {100 * r['flag_rate_discordant']['high']:.2f}]"
        )
        fc_s = (
            f"{100 * r['flag_rate_concordant_false_alarm']['point']:.2f}\\% "
            f"[{100 * r['flag_rate_concordant_false_alarm']['low']:.2f}, "
            f"{100 * r['flag_rate_concordant_false_alarm']['high']:.2f}]"
        )
        lift_s = (
            f"{100 * r['paired_flag_lift']['point']:+.2f}~pp "
            f"[{100 * r['paired_flag_lift']['low']:+.2f}, {100 * r['paired_flag_lift']['high']:+.2f}]"
        )
        cap_s = (
            f"{100 * r['suppressed_flip_capture']['point']:.2f}\\% "
            f"[{100 * r['suppressed_flip_capture']['low']:.2f}, {100 * r['suppressed_flip_capture']['high']:.2f}]"
        )
        tex_lines.append(f"{label} & {fd_s} & {fc_s} & {lift_s} & {cap_s} \\\\")
    write_safe_text(rec_dir / "metrics" / "tables.tex", "\n".join(tex_lines) + "\n", context="iuxray mit1 tables.tex")

    inp_lines = [f"{sha256_file(p)}  {p.relative_to(ROOT)}" for p in inputs]
    write_safe_text(rec_dir / "inputs.sha256", "\n".join(inp_lines) + "\n", context="iuxray mit1 inputs.sha256")

    env_txt = (
        f"python={sys.version.split()[0]}\n"
        f"numpy={np.__version__}\n"
        f"platform={platform.platform()}\n"
        f"git_commit={git_commit}\n"
    )
    write_safe_text(rec_dir / "environment.txt", env_txt, context="iuxray mit1 environment.txt")
    pairs_sha = sha256_file(args.pairs)
    env_sha = sha256_file(rec_dir / "environment.txt")

    artifacts = []
    for rel in ("metrics/summary.json", "metrics/tables.tex", "inputs.sha256", "environment.txt"):
        p = rec_dir / rel
        artifacts.append(
            {
                "name": Path(rel).name,
                "path": rel,
                "sha256": sha256_file(p),
                "size_bytes": p.stat().st_size,
                "committed": True,
            }
        )

    record = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": (
            "External-cohort MIT-1 two-pass image-first disagreement gating on IU X-Ray "
            "(300 Open-i reports x 13 finding questions = 3,900 trials): MedGemma-27B report-conditioned "
            "(+R) vs report-absent (-R) disagreement flag rate on swapped vs concordant images and "
            "report-suppressed image-flip capture with 2,000-rep report-clustered bootstrap 95% CIs."
        ),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "command": [
            "python",
            "scripts/run_wave4_iuxray_mit1.py",
            "--write-record",
            "--n-boot",
            str(args.n_boot),
            "--seed",
            str(args.seed),
        ],
        "model": {
            "name": str(rows["full_concordant"]["meta"]["model"]),
            "revision": str(rows["full_concordant"]["meta"]["revision"]),
        },
        "method": {
            "readout": "forced_choice_argmax",
            "prompt_version": (
                "IU X-Ray 13-question two-pass MIT-1 disagreement gate under 'Answer with exactly Yes or No.' "
                "greedy 8 tokens: flag when pred(I, Q) != pred(I, R, Q)"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "iu-xray",
            "source": "Indiana University chest X-ray collection via NLM Open-i (work/modalens-runs/iu-xray/pairs/iuxray.json)",
            "manifest_sha256": pairs_sha,
            "pairs_sha256": pairs_sha,
            "n_cases": int(len(np.unique(uid))),
            "seed": args.seed,
            "split_policy": "300 Open-i reports x 13 finding questions = 3,900 paired frontal swap trials",
        },
        "environment": {
            "hardware": "MIT ORCD CPU join over GPU-cached MedGemma-27B IU X-Ray report-ablation outputs",
            "gpu_ids": [],
            "capture_file": "environment.txt",
            "capture_sha256": env_sha,
        },
        "artifacts": artifacts,
        "metrics": {
            "n_reports": int(len(np.unique(uid))),
            "n_trials": n_total,
            "n_boot": args.n_boot,
            "seed": args.seed,
            "full_flip": g["full_flip"]["point"],
            "no_report_flip": g["no_report_flip"]["point"],
            "flag_rate_discordant": g["flag_rate_discordant"]["point"],
            "flag_rate_discordant_ci95_low": g["flag_rate_discordant"]["low"],
            "flag_rate_discordant_ci95_high": g["flag_rate_discordant"]["high"],
            "flag_rate_concordant_false_alarm": g["flag_rate_concordant_false_alarm"]["point"],
            "flag_rate_concordant_false_alarm_ci95_low": g["flag_rate_concordant_false_alarm"]["low"],
            "flag_rate_concordant_false_alarm_ci95_high": g["flag_rate_concordant_false_alarm"]["high"],
            "paired_flag_lift": g["paired_flag_lift"]["point"],
            "paired_flag_lift_ci95_low": g["paired_flag_lift"]["low"],
            "paired_flag_lift_ci95_high": g["paired_flag_lift"]["high"],
            "n_suppressed_flips": g["n_suppressed_flips"],
            "suppressed_flip_capture": g["suppressed_flip_capture"]["point"],
            "suppressed_flip_capture_ci95_low": g["suppressed_flip_capture"]["low"],
            "suppressed_flip_capture_ci95_high": g["suppressed_flip_capture"]["high"],
        },
        "limitations": [
            "IU X-Ray carries no CheXpert ground-truth labels, so MIT-1 capture is evaluated behaviorally on report-suppressed image flips (trials where -R flips across the swapped image while +R remains anchored) rather than against CheXpert labels.",
            "MIT-1 is a two-pass disagreement flag for human review rather than an autonomous answer replacement.",
        ],
    }
    errs = schema_errors(record)
    if errs:
        raise SystemExit(f"Schema errors: {errs}")
    write_safe_json(rec_dir / "run.json", record, context="iuxray mit1 run.json")

    chk_lines = [
        f"{sha256_file(rec_dir / rel)}  {rel}"
        for rel in ("run.json", "environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex")
    ]
    write_safe_text(rec_dir / "checksums.sha256", "\n".join(chk_lines) + "\n", context="iuxray mit1 checksums.sha256")
    print(f"Wrote schema-valid record: {rec_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P1.1 (MIT-1): Two-Pass Image-First Disagreement Flag on MedGemma-27B (41,587 13q trials).

Joins report-present (full) and report-absent (image_only) arms from
work/modalens-runs/all14-instructed/ using the R11 primary readout (generated answer).
Flags a trial whenever pred(I, Q) != pred(I, R, Q).

Reports:
- Overall flag rate (concordant & discordant)
- Label-changed sensitivity (flag rate on label-changed discordant trials)
- Anchored-error sensitivity (flag rate on label-changed trials where full != discordant_answer)
- Unchanged false-alarm rate (concordant trials & label-unchanged discordant trials)
- Silent-error reduction (unflagged error rate vs baseline error rate on label-changed trials)
- Per-finding operating table with 2,000-draw patient-clustered 95% CIs (seed 0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from asked_label import asked_labels  # noqa: E402
from runrecord import schema_errors  # noqa: E402

INSTRUCTED_DIR = ROOT / "work" / "modalens-runs" / "all14-instructed"
PRESPEC_COMMIT = "3a198ec3b6927c234f89003a434daa659227d27f"
PAIRS_FILE_REF = ROOT / "results" / "mimic-cxr" / "20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0" / "run.json"

FINDINGS_14 = [
    ("atelectasis", "Atelectasis"),
    ("cardiomegaly", "Cardiomegaly"),
    ("consolidation", "Consolidation"),
    ("edema", "Edema"),
    ("enlarged_cardiomediastinum", "Enlarged Cardiomediastinum"),
    ("fracture", "Fracture"),
    ("lung_lesion", "Lung Lesion"),
    ("lung_opacity", "Lung Opacity"),
    ("no_finding", "No Finding"),
    ("pleural_effusion", "Pleural Effusion"),
    ("pleural_other", "Pleural Other"),
    ("pneumonia", "Pneumonia"),
    ("pneumothorax", "Pneumothorax"),
    ("support_devices", "Support Devices"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def boot_rate(W: np.ndarray, inv: np.ndarray, n_pat: int, num_mask: np.ndarray, den_mask: np.ndarray) -> dict:
    den_sum = int(den_mask.sum())
    if den_sum == 0:
        return {"n": 0, "num": 0, "point": float("nan"), "low": float("nan"), "high": float("nan")}
    num_sum = int((num_mask & den_mask).sum())
    point = float(num_sum / den_sum)
    num_pat = np.bincount(inv, weights=(num_mask & den_mask).astype(float), minlength=n_pat)
    den_pat = np.bincount(inv, weights=den_mask.astype(float), minlength=n_pat)
    b_num = W @ num_pat
    b_den = W @ den_pat
    with np.errstate(divide="ignore", invalid="ignore"):
        b_rate = b_num / b_den
    return {
        "n": den_sum,
        "num": num_sum,
        "point": point,
        "low": float(np.nanpercentile(b_rate, 2.5)),
        "high": float(np.nanpercentile(b_rate, 97.5)),
    }


def load_trials() -> tuple[dict[str, np.ndarray], list[Path]]:
    patients, findings, ans_c, ans_d = [], [], [], []
    fc_pred, fd_pred, ic_pred, id_pred = [], [], [], []
    inputs = []
    for slug, label in FINDINGS_14:
        p_fc = INSTRUCTED_DIR / f"{slug}_full_concordant.json"
        p_fd = INSTRUCTED_DIR / f"{slug}_full_discordant.json"
        p_ic = INSTRUCTED_DIR / f"{slug}_image_only_concordant.json"
        p_id = INSTRUCTED_DIR / f"{slug}_image_only_discordant.json"
        inputs.extend([p_fc, p_fd, p_ic, p_id])

        d_fc = json.loads(p_fc.read_text())["per_case"]
        d_fd = json.loads(p_fd.read_text())["per_case"]
        d_ic = json.loads(p_ic.read_text())["per_case"]
        d_id = json.loads(p_id.read_text())["per_case"]

        assert len(d_fc) == len(d_fd) == len(d_ic) == len(d_id) == 3199
        # Label of the swapped image: the asked finding's label of the swapped study, from the
        # pairs file and the manifest. The stored discordant_answer is one value per pair for
        # all 14 questions and is not read. Rows are in pairs-file order.
        p_pairs = INSTRUCTED_DIR.parent / "pairs" / f"mimic_test_{slug}.json"
        p_manifest = INSTRUCTED_DIR.parent / "manifests" / "mimic_test.csv"
        inputs.extend([p_pairs] if p_manifest in inputs else [p_pairs, p_manifest])
        swapped = asked_labels(d_fc, slug, p_pairs, p_manifest)
        for r_fc, r_fd, r_ic, r_id, swapped_label in zip(d_fc, d_fd, d_ic, d_id, swapped, strict=True):
            assert r_fc["case_id"] == r_fd["case_id"] == r_ic["case_id"] == r_id["case_id"]
            patients.append(r_fc["patient"])
            findings.append(label)
            ans_c.append(r_fc["answer"])
            ans_d.append(swapped_label)
            fc_pred.append(r_fc["full_gen"]["gen_answer"] or "unscoreable")
            fd_pred.append(r_fd["full_gen"]["gen_answer"] or "unscoreable")
            ic_pred.append(r_ic["image_only_gen"]["gen_answer"] or "unscoreable")
            id_pred.append(r_id["image_only_gen"]["gen_answer"] or "unscoreable")

    return {
        "patient": np.array(patients),
        "finding": np.array(findings),
        "ans_c": np.array(ans_c),
        "ans_d": np.array(ans_d),
        "fc": np.array(fc_pred),
        "fd": np.array(fd_pred),
        "ic": np.array(ic_pred),
        "id": np.array(id_pred),
    }, inputs


def compute_metrics(t: dict[str, np.ndarray], mask: np.ndarray, W: np.ndarray, inv: np.ndarray, n_pat: int) -> dict:
    flag_d = (t["fd"] != t["id"])
    flag_c = (t["fc"] != t["ic"])
    changed = (t["ans_c"] != t["ans_d"])
    unchanged = ~changed
    # Silent error under full on label-changed discordant trials: full prediction != discordant_answer
    err_full_changed = changed & (t["fd"] != t["ans_d"])
    # Unflagged silent error after MIT-1 gating: full != discordant_answer AND NOT flagged
    err_after_mit1_changed = err_full_changed & (~flag_d)

    # Anchored-error sensitivity: among label-changed trials where full == ans_c != ans_d, how many flagged?
    anchored_err = changed & (t["fd"] == t["ans_c"])

    res = {
        "n_trials": int(mask.sum()),
        "n_label_changed": int((mask & changed).sum()),
        "n_label_unchanged": int((mask & unchanged).sum()),
        "flag_rate_discordant": boot_rate(W, inv, n_pat, flag_d, mask),
        "flag_rate_concordant_false_alarm": boot_rate(W, inv, n_pat, flag_c, mask),
        "flag_rate_changed_sensitivity": boot_rate(W, inv, n_pat, flag_d, mask & changed),
        "flag_rate_unchanged_discordant_fa": boot_rate(W, inv, n_pat, flag_d, mask & unchanged),
        "anchored_error_capture_sensitivity": boot_rate(W, inv, n_pat, flag_d, mask & anchored_err),
        "all_full_error_capture_sensitivity": boot_rate(W, inv, n_pat, flag_d, mask & err_full_changed),
        "silent_error_rate_baseline_changed": boot_rate(W, inv, n_pat, err_full_changed, mask & changed),
        "silent_error_rate_after_mit1_changed": boot_rate(W, inv, n_pat, err_after_mit1_changed, mask & changed),
        "concordant_accuracy_full": boot_rate(W, inv, n_pat, t["fc"] == t["ans_c"], mask),
        "concordant_accuracy_image_only": boot_rate(W, inv, n_pat, t["ic"] == t["ans_c"], mask),
        "discordant_accuracy_full_changed": boot_rate(W, inv, n_pat, t["fd"] == t["ans_d"], mask & changed),
        "discordant_accuracy_image_only_changed": boot_rate(W, inv, n_pat, t["id"] == t["ans_d"], mask & changed),
    }
    base_err = res["silent_error_rate_baseline_changed"]["point"]
    post_err = res["silent_error_rate_after_mit1_changed"]["point"]
    # Bootstrap relative reduction
    num_base = np.bincount(inv, weights=(err_full_changed & mask & changed).astype(float), minlength=n_pat)
    num_post = np.bincount(inv, weights=(err_after_mit1_changed & mask & changed).astype(float), minlength=n_pat)
    b_base = W @ num_base
    b_post = W @ num_post
    with np.errstate(divide="ignore", invalid="ignore"):
        b_rel = (b_base - b_post) / b_base
    res["silent_error_relative_reduction"] = {
        "point": float((base_err - post_err) / base_err) if base_err > 0 else float("nan"),
        "low": float(np.nanpercentile(b_rel, 2.5)),
        "high": float(np.nanpercentile(b_rel, 97.5)),
    }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    t, inputs = load_trials()
    uniq_pat, inv = np.unique(t["patient"], return_inverse=True)
    n_pat = len(uniq_pat)
    rng = np.random.default_rng(args.seed)
    W = np.empty((args.n_boot, n_pat), dtype=float)
    for b in range(args.n_boot):
        W[b] = np.bincount(rng.integers(0, n_pat, size=n_pat), minlength=n_pat)

    mask_13q = t["finding"] != "No Finding"
    mask_14q = np.ones(len(t["finding"]), dtype=bool)

    summary = {
        "experiment": "P1.1 MIT-1 Two-Pass Image-First Disagreement Flag",
        "prespec_commit": PRESPEC_COMMIT,
        "readout": "generated",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "n_patients": int(n_pat),
        "primary_13q": compute_metrics(t, mask_13q, W, inv, n_pat),
        "sensitivity_all14": compute_metrics(t, mask_14q, W, inv, n_pat),
        "per_finding": {},
    }
    for _, label in FINDINGS_14:
        m = t["finding"] == label
        summary["per_finding"][label] = compute_metrics(t, m, W, inv, n_pat)

    work_out = ROOT / "work" / "modalens-runs" / "mitigation-cpu" / "mit1"
    work_out.mkdir(parents=True, exist_ok=True)
    (work_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    p13 = summary["primary_13q"]
    print(f"MIT-1 13q (n={p13['n_trials']}): flag_disc={100*p13['flag_rate_discordant']['point']:.2f}% "
          f"[{100*p13['flag_rate_discordant']['low']:.2f}, {100*p13['flag_rate_discordant']['high']:.2f}], "
          f"changed_sens={100*p13['flag_rate_changed_sensitivity']['point']:.2f}%, "
          f"anchored_err_capture={100*p13['anchored_error_capture_sensitivity']['point']:.2f}%, "
          f"concordant_FA={100*p13['flag_rate_concordant_false_alarm']['point']:.2f}%, "
          f"silent_err_rel_red={100*p13['silent_error_relative_reduction']['point']:.2f}%")

    if args.write_record:
        finished = datetime.now(timezone.utc)
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        ts = started.strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{ts}-mimic-cxr-mit1-disagreement-{git_commit[:8]}-seed{args.seed}"
        rec_dir = ROOT / "results" / "mimic-cxr" / run_id
        (rec_dir / "metrics").mkdir(parents=True, exist_ok=True)
        (rec_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

        # environment.txt
        env_lines = [
            f"python={sys.version.split()[0]}",
            f"numpy={np.__version__}",
            f"prespec_commit={PRESPEC_COMMIT}",
        ]
        (rec_dir / "environment.txt").write_text("\n".join(env_lines) + "\n")

        # inputs.sha256
        in_lines = [f"{sha256_file(p)}  {p.relative_to(ROOT)}" for p in sorted(inputs)]
        (rec_dir / "inputs.sha256").write_text("\n".join(in_lines) + "\n")

        src_run = json.loads(PAIRS_FILE_REF.read_text())
        art_path = rec_dir / "metrics" / "summary.json"
        artifacts = [{
            "name": "metrics/summary.json",
            "path": str(art_path.relative_to(ROOT)),
            "sha256": sha256_file(art_path),
            "size_bytes": art_path.stat().st_size,
            "committed": True,
        }, {
            "name": "inputs.sha256",
            "path": str((rec_dir / "inputs.sha256").relative_to(ROOT)),
            "sha256": sha256_file(rec_dir / "inputs.sha256"),
            "size_bytes": (rec_dir / "inputs.sha256").stat().st_size,
            "committed": True,
        }]
        record = {
            "schema_version": 1,
            "run_id": run_id,
            "status": "completed",
            "task": "P1.1 MIT-1: Two-pass image-first disagreement flag on 41,587 paired MedGemma-27B 13q trials",
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "git_commit": git_commit,
            "command": ["python3", "scripts/run_mit1_disagreement.py", "--write-record"],
            "model": src_run["model"],
            "method": {
                "readout": "generated_answer",
                "lens_checkpoint": None,
                "lens_checkpoint_sha256": None,
                "prompt_version": "all14-instructed-v1",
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
                "n_trials_13q": float(p13["n_trials"]),
                "flag_rate_discordant_13q": p13["flag_rate_discordant"]["point"],
                "flag_rate_concordant_fa_13q": p13["flag_rate_concordant_false_alarm"]["point"],
                "flag_rate_changed_sensitivity_13q": p13["flag_rate_changed_sensitivity"]["point"],
                "anchored_error_capture_13q": p13["anchored_error_capture_sensitivity"]["point"],
                "silent_error_rel_reduction_13q": p13["silent_error_relative_reduction"]["point"],
            },
            "limitations": [
                "Evaluated on report-derived CheXpert labels; clinical ground-truth validation awaits reader study."
            ],
        }
        errs = schema_errors(record)
        assert not errs, f"Schema errors: {errs}"
        (rec_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        chk_lines = [f"{sha256_file(rec_dir / n)}  {n}" for n in ("run.json", "environment.txt", "inputs.sha256")]
        chk_lines.append(f"{sha256_file(art_path)}  metrics/summary.json")
        (rec_dir / "checksums.sha256").write_text("\n".join(chk_lines) + "\n")
        print(f"Wrote schema-valid record: {rec_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

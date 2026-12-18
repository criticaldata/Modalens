#!/usr/bin/env python3
"""P1.7 Step 1: Continuous Layer-Drift Margin Trajectory Delta_m(L) (L=1..62).

Computes Delta_m_L = E[ |m_L(I_orig) - m_L(I_swap)| ] where m_L = logit_L(yes) - logit_L(no)
across layers L=1..62 (0-indexed 0..61) with 2,000-draw patient-clustered 95% CIs (seed 0) for:
- +Report Logit Lens (13q pooled from perfinding_*_test_n3199_27b.npz + 1q mimic_logitcmp_test.npz)
- -Report Logit Lens (13q pooled from all14-no-report/*.npz)
- +Report Tuned Lens (1q mimic_tunedlens_test_seed0.npz + available per-finding tuned-lens stores)
Overlays cumulative report-token attention knockout (report:cumulative:text, L <= 22 -> L >= 28)
from 20260906T125323Z-mimic-report-knockout-6d151be2-seed0 and saves a vector PDF figure to
work/figures/layer_drift_delta_m/layer_drift_delta_m.pdf.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from runrecord import schema_errors  # noqa: E402
from summarize_asked_finding_rescoring import FINDINGS, NO_FINDING_INDEX, load_labels  # noqa: E402

STORES_DIR = ROOT / "work" / "modalens-runs" / "stores"
NR_DIR = ROOT / "work" / "modalens-runs" / "all14-no-report"
KO_DIR = ROOT / "results" / "mimic-cxr" / "20260906T125323Z-mimic-report-knockout-6d151be2-seed0"
SRC_RUN_JSON = ROOT / "results" / "mimic-cxr" / "404-tuned-lens-seed-stability" / "run.json"
PRESPEC_COMMIT = "3a198ec3b6927c234f89003a434daa659227d27f"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def delta_m_curve(npz_paths: list[Path], patients_3199: np.ndarray, W: np.ndarray, inv: np.ndarray, n_pat: int) -> dict:
    # Average |m_L(I_orig) - m_L(I_swap)| across all listed stores per case, then patient-bootstrap
    n_layers = 62
    dm_sum = np.zeros((len(patients_3199), n_layers), dtype=float)
    for p in npz_paths:
        z = np.load(p, allow_pickle=True)
        mc = z["concordant"][:, :, 0].astype(float) - z["concordant"][:, :, 1].astype(float)
        md = z["discordant"][:, :, 0].astype(float) - z["discordant"][:, :, 1].astype(float)
        dm_sum += np.abs(mc - md)
    dm = dm_sum / len(npz_paths)  # (3199, 62)

    # Patient sums and counts
    pat_sum = np.zeros((n_pat, n_layers), dtype=float)
    np.add.at(pat_sum, inv, dm)
    pat_cnt = np.bincount(inv, minlength=n_pat).astype(float)
    b_means = (W @ pat_sum) / (W @ pat_cnt)[:, None]  # (n_boot, 62)

    point = dm.mean(axis=0)
    low = np.percentile(b_means, 2.5, axis=0)
    high = np.percentile(b_means, 97.5, axis=0)
    return {
        "n_stores": len(npz_paths),
        "layers": list(range(1, n_layers + 1)),
        "point": [float(x) for x in point],
        "low": [float(x) for x in low],
        "high": [float(x) for x in high],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    t, ids, inputs = load_labels("test", 3199)
    # Extract 3199-length patient array aligned to ids
    patients_3199 = t["patient"][:3199]
    uniq_pat, inv = np.unique(patients_3199, return_inverse=True)
    n_pat = len(uniq_pat)
    rng = np.random.default_rng(args.seed)
    W = np.empty((args.n_boot, n_pat), dtype=float)
    for b in range(args.n_boot):
        W[b] = np.bincount(rng.integers(0, n_pat, size=n_pat), minlength=n_pat)

    slugs_13q = [slug for k, (slug, _) in enumerate(FINDINGS) if k != NO_FINDING_INDEX]
    pf_13q = [STORES_DIR / f"perfinding_{s}_test_n3199_27b.npz" for s in slugs_13q]
    nr_13q = [NR_DIR / f"{s}.npz" for s in slugs_13q]
    tl_1q = [STORES_DIR / "mimic_tunedlens_test_seed0.npz"]
    ll_1q = [STORES_DIR / "mimic_logitcmp_test.npz"]
    tl_pf = [STORES_DIR / f"mimic_tunedlens_test_{s}.npz" for s in slugs_13q if (STORES_DIR / f"mimic_tunedlens_test_{s}.npz").exists()]
    inputs.extend(pf_13q + nr_13q + tl_1q + ll_1q + tl_pf)

    curves = {
        "plus_report_logit_13q": delta_m_curve(pf_13q, patients_3199, W, inv, n_pat),
        "minus_report_logit_13q": delta_m_curve(nr_13q, patients_3199, W, inv, n_pat),
        "plus_report_logit_1q": delta_m_curve(ll_1q, patients_3199, W, inv, n_pat),
        "plus_report_tuned_1q": delta_m_curve(tl_1q, patients_3199, W, inv, n_pat),
        "plus_report_tuned_12findings": delta_m_curve(tl_pf, patients_3199, W, inv, n_pat),
    }

    # Load cumulative knockout curve
    ko_pts = []
    with (KO_DIR / "knockout_curve.csv").open() as fh:
        for row in csv.DictReader(fh):
            if row["arm"] == "report" and row["variant"] == "cumulative" and row["query_scope"] == "text":
                ko_pts.append((int(row["layer"]) + 1, float(row["flip_rate"]) * 100.0))
    ko_pts.sort()
    inputs.append(KO_DIR / "knockout_curve.csv")

    # Plot twin-axis figure
    fig_dir = ROOT / "work" / "figures" / "layer_drift_delta_m"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(6.8, 4.2))

    L = np.array(curves["minus_report_logit_13q"]["layers"])
    for key, label, col, ls in [
        ("minus_report_logit_13q", "-Report Logit Lens (13q)", "#d95f02", "-"),
        ("plus_report_logit_13q", "+Report Logit Lens (13q)", "#1b9e77", "-"),
        ("plus_report_tuned_12findings", "+Report Tuned Lens (12 findings)", "#7570b3", "--"),
    ]:
        pt = np.array(curves[key]["point"])
        lo = np.array(curves[key]["low"])
        hi = np.array(curves[key]["high"])
        ax1.plot(L, pt, color=col, ls=ls, lw=1.8, label=label)
        ax1.fill_between(L, lo, hi, color=col, alpha=0.15)

    ax1.axvspan(1, 23, color="#e0e0e0", alpha=0.35, label="Early buffering window (L <= 22)")
    ax1.axvline(23, color="#444444", ls=":", lw=1.0)
    ax1.axvline(29, color="#444444", ls=":", lw=1.0)
    ax1.set_xlabel("Layer Depth L (1..62)")
    ax1.set_ylabel("Continuous Margin Drift Delta_m(L) = E[|m_L(I_orig) - m_L(I_swap)|]")
    ax1.set_xlim(1, 62)
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    kx, ky = zip(*ko_pts)
    ax2.plot(kx, ky, color="#e7298a", marker="o", ms=3.5, lw=1.5, label="Cumulative Knockout Flip Rate (%)")
    ax2.set_ylabel("Cumulative Knockout Flip Rate (%)", color="#e7298a")
    ax2.tick_params(axis="y", labelcolor="#e7298a")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=7.2, loc="upper left")
    ax1.set_title("Continuous Layer-Drift Trajectory Delta_m(L) vs. Cumulative Knockout")
    fig.tight_layout()
    pdf_path = fig_dir / "layer_drift_delta_m.pdf"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)

    summary = {
        "experiment": "P1.7 Step 1 Continuous Layer-Drift Margin Trajectory Delta_m(L)",
        "prespec_commit": PRESPEC_COMMIT,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "n_patients": int(n_pat),
        "curves": curves,
        "cumulative_knockout_overlay_percent": [{"layer_1idx": x, "flip_rate_pct": y} for x, y in ko_pts],
    }

    work_out = ROOT / "work" / "modalens-runs" / "mitigation-cpu" / "layer_drift_delta_m"
    work_out.mkdir(parents=True, exist_ok=True)
    (work_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    for k in ("minus_report_logit_13q", "plus_report_logit_13q", "plus_report_tuned_12findings"):
        pts = curves[k]["point"]
        print(f"{k}: L1={pts[0]:.3f}, L23={pts[22]:.3f}, L29={pts[28]:.3f}, L42={pts[41]:.3f}, L62={pts[61]:.3f}")

    if args.write_record:
        finished = datetime.now(timezone.utc)
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        ts = started.strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{ts}-mimic-cxr-layer-drift-delta-m-{git_commit[:8]}-seed{args.seed}"
        rec_dir = ROOT / "results" / "mimic-cxr" / run_id
        (rec_dir / "metrics").mkdir(parents=True, exist_ok=True)
        art_path = rec_dir / "metrics" / "summary.json"
        art_path.write_text(json.dumps(summary, indent=2) + "\n")

        env_lines = [f"python={sys.version.split()[0]}", f"numpy={np.__version__}", f"prespec_commit={PRESPEC_COMMIT}"]
        (rec_dir / "environment.txt").write_text("\n".join(env_lines) + "\n")
        in_lines = [f"{sha256_file(p)}  {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.name}" for p in sorted(set(inputs)) if p.exists()]
        (rec_dir / "inputs.sha256").write_text("\n".join(in_lines) + "\n")

        src_run = json.loads(SRC_RUN_JSON.read_text())
        artifacts = [
            {"name": "metrics/summary.json", "path": str(art_path.relative_to(ROOT)), "sha256": sha256_file(art_path), "size_bytes": art_path.stat().st_size, "committed": True},
            {"name": "inputs.sha256", "path": str((rec_dir / "inputs.sha256").relative_to(ROOT)), "sha256": sha256_file(rec_dir / "inputs.sha256"), "size_bytes": (rec_dir / "inputs.sha256").stat().st_size, "committed": True},
        ]
        record = {
            "schema_version": 1,
            "run_id": run_id,
            "status": "completed",
            "task": "P1.7 Step 1: Continuous Tuned-Lens and Logit-Lens margin drift Delta_m(L) across L=1..62",
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "git_commit": git_commit,
            "command": ["python3", "scripts/run_layer_drift_delta_m.py", "--write-record"],
            "model": src_run["model"],
            "method": {"readout": "tuned_lens_and_logit_lens", "lens_checkpoint": None, "lens_checkpoint_sha256": None, "prompt_version": "perfinding-v1", "answer_labels": ["yes", "no"]},
            "dataset": src_run["dataset"],
            "environment": {"hardware": "ORCD CPU", "gpu_ids": [], "capture_file": "environment.txt", "capture_sha256": sha256_file(rec_dir / "environment.txt")},
            "artifacts": artifacts,
            "metrics": {
                "minus_report_logit_13q_L62": curves["minus_report_logit_13q"]["point"][61],
                "plus_report_logit_13q_L62": curves["plus_report_logit_13q"]["point"][61],
                "plus_report_tuned_12f_L62": curves["plus_report_tuned_12findings"]["point"][61],
                "plus_report_tuned_1q_L62": curves["plus_report_tuned_1q"]["point"][61],
            },
            "limitations": [
                "Tuned-lens per-finding stores cover 12 of 13 findings (atelectasis uses 1q seed0 store); -Report uses Logit Lens."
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

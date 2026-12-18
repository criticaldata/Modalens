#!/usr/bin/env python3
"""P1.5 (MIT-4): Attention-Block Sensitivity-vs-Accuracy Pareto Curve from knockout shards.

Re-aggregates results/mimic-cxr/20260906T125323Z-mimic-report-knockout-6d151be2-seed0
(400 cases, 282 patients, 300 decisive, 100 unchanged) across L_start in {0..60}.
Computes flip_rate, decisive_flip_rate, unnecessary_flip_rate (on the 100 unchanged cases),
with 2,000-draw patient-clustered 95% CIs, alongside concordant accuracy and substituted
report-label agreement, and plots a vector PDF Pareto frontier under work/figures/mit4_pareto/.
"""
from __future__ import annotations

import argparse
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

KO_DIR = ROOT / "results" / "mimic-cxr" / "20260906T125323Z-mimic-report-knockout-6d151be2-seed0"
PRESPEC_COMMIT = "3a198ec3b6927c234f89003a434daa659227d27f"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def boot_rate(W: np.ndarray, inv: np.ndarray, n_pat: int, num_mask: np.ndarray, den_mask: np.ndarray) -> dict:
    den_sum = int(den_mask.sum())
    num_sum = int((num_mask & den_mask).sum())
    point = float(num_sum / den_sum) if den_sum > 0 else float("nan")
    num_pat = np.bincount(inv, weights=(num_mask & den_mask).astype(float), minlength=n_pat)
    den_pat = np.bincount(inv, weights=den_mask.astype(float), minlength=n_pat)
    with np.errstate(divide="ignore", invalid="ignore"):
        b_rate = (W @ num_pat) / (W @ den_pat)
    return {
        "n": den_sum,
        "num": num_sum,
        "point": point,
        "low": float(np.nanpercentile(b_rate, 2.5)),
        "high": float(np.nanpercentile(b_rate, 97.5)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    shards = sorted(KO_DIR.glob("knockout_coarse_t*of8_n400.json")) + sorted(KO_DIR.glob("knockout_refine_t*of2_n400.json"))
    assert len(shards) == 10, f"Expected 10 shards, found {len(shards)}"

    ko_sum = json.loads((KO_DIR / "knockout_summary.json").read_text())
    base_present = ko_sum["baselines"]["report_present"]
    base_absent = ko_sum["baselines"]["report_absent"]

    patients = None
    decisive = None
    sweep_rows = {}
    flip_bits = {}

    for sp in shards:
        d = json.loads(sp.read_text())
        if patients is None:
            patients = np.array(d["patients_hashed"])
            decisive = np.array([c == "1" for c in d["decisive_bits"]], dtype=bool)
        for row in d["sweep"]:
            key = f"{row['arm']}:{row['variant']}:{row['query_scope']}:{row['layer']}"
            sweep_rows[key] = row
        for k, bits in d["per_case_flip_bits"].items():
            flip_bits[k] = np.array([c == "1" for c in bits], dtype=bool)

    uniq_pat, inv = np.unique(patients, return_inverse=True)
    n_pat = len(uniq_pat)
    rng = np.random.default_rng(args.seed)
    W = np.empty((args.n_boot, n_pat), dtype=float)
    for b in range(args.n_boot):
        W[b] = np.bincount(rng.integers(0, n_pat, size=n_pat), minlength=n_pat)

    all_mask = np.ones(len(decisive), dtype=bool)
    unchanged = ~decisive

    # Extract cumulative report:cumulative:text and report:cumulative:answer across all swept layers
    layers = sorted({row["layer"] for row in sweep_rows.values()})
    curves = {}
    for cond in ("report:cumulative:text", "report:cumulative:answer", "image_matched:cumulative:text", "report_matched:cumulative:text"):
        pts = []
        for L in layers:
            k = f"{cond}:{L}"
            if k not in sweep_rows or k not in flip_bits:
                continue
            r = sweep_rows[k]
            fb = flip_bits[k]
            pts.append({
                "layer": int(L),
                "layer_type": r["layer_type"],
                "flip_rate": boot_rate(W, inv, n_pat, fb, all_mask),
                "decisive_flip_rate": boot_rate(W, inv, n_pat, fb, decisive),
                "unnecessary_flip_rate": boot_rate(W, inv, n_pat, fb, unchanged),
                "concordant_accuracy": float(r["agreement_report_label_concordant"]),
                "substituted_agreement": float(r["agreement_report_label_substituted"]),
                "concordant_acc_delta_vs_present": float(r["agreement_report_label_concordant"] - base_present["agreement_report_label_concordant"]),
                "restoration_fraction": float(r["restoration_fraction"]),
            })
        curves[cond] = pts

    # Compute Pareto frontier on report:cumulative:text (maximize flip_rate and concordant_accuracy)
    rct = curves["report:cumulative:text"]
    pareto = []
    for p in rct:
        dominated = any(
            (q["flip_rate"]["point"] >= p["flip_rate"]["point"] and q["concordant_accuracy"] >= p["concordant_accuracy"])
            and (q["flip_rate"]["point"] > p["flip_rate"]["point"] or q["concordant_accuracy"] > p["concordant_accuracy"])
            for q in rct
        )
        p["pareto_optimal"] = not dominated
        if not dominated:
            pareto.append(p["layer"])

    # Plot Pareto figure
    fig_dir = ROOT / "work" / "figures" / "mit4_pareto"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    xs = [100 * p["flip_rate"]["point"] for p in rct]
    ys = [100 * p["concordant_accuracy"] for p in rct]
    ax.plot(xs, ys, color="#999999", lw=1.0, zorder=1, label="Cumulative report knockout (L=0..60)")
    for p in rct:
        col = "#1b9e77" if p["pareto_optimal"] else "#7570b3"
        sz = 55 if p["pareto_optimal"] else 28
        ax.scatter(100 * p["flip_rate"]["point"], 100 * p["concordant_accuracy"], color=col, s=sz, zorder=3)
        if p["layer"] in (0, 12, 16, 20, 22, 23, 24, 28, 40, 60):
            ax.annotate(f"L{p['layer']}", (100 * p["flip_rate"]["point"], 100 * p["concordant_accuracy"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=7.5)
    ax.axhline(100 * base_present["agreement_report_label_concordant"], ls="--", color="#333333", lw=0.9, label=f"Report-present baseline ({100*base_present['agreement_report_label_concordant']:.1f}%)")
    ax.axhline(100 * base_absent["agreement_report_label_concordant"], ls=":", color="#d95f02", lw=1.1, label=f"Report-absent baseline ({100*base_absent['agreement_report_label_concordant']:.1f}%)")
    ax.set_xlabel("Image-Swap Flip Rate (%)")
    ax.set_ylabel("Concordant Accuracy (%)")
    ax.set_title("MIT-4: Early-Layer Report Knockout Pareto Frontier (n=400)")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    pdf_path = fig_dir / "mit4_pareto.pdf"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)

    summary = {
        "experiment": "P1.5 MIT-4 Attention-Block Sensitivity-vs-Accuracy Pareto Curve",
        "prespec_commit": PRESPEC_COMMIT,
        "source_record": KO_DIR.name,
        "n_cases": len(decisive),
        "n_decisive": int(decisive.sum()),
        "n_unchanged": int(unchanged.sum()),
        "n_patients": int(n_pat),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "baselines": {"report_present": base_present, "report_absent": base_absent},
        "pareto_optimal_layers_report_cumulative_text": pareto,
        "curves": curves,
        "limitations": [
            "Shards store overall concordant agreement (agreement_report_label_concordant) and per-case flip bits, not per-case pred_c/pred_d; balanced accuracy and specificity await GPU MIT-5a beta=0.0 pass."
        ],
    }

    work_out = ROOT / "work" / "modalens-runs" / "mitigation-cpu" / "mit4"
    work_out.mkdir(parents=True, exist_ok=True)
    (work_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    l22 = [p for p in rct if p["layer"] == 22][0]
    l0 = [p for p in rct if p["layer"] == 0][0]
    l28 = [p for p in rct if p["layer"] == 28][0]
    print(f"MIT-4 L0: flip={100*l0['flip_rate']['point']:.2f}%, dec={100*l0['decisive_flip_rate']['point']:.2f}%, unnec={100*l0['unnecessary_flip_rate']['point']:.2f}%, conc_acc={100*l0['concordant_accuracy']:.2f}%")
    print(f"MIT-4 L22: flip={100*l22['flip_rate']['point']:.2f}%, dec={100*l22['decisive_flip_rate']['point']:.2f}%, unnec={100*l22['unnecessary_flip_rate']['point']:.2f}%, conc_acc={100*l22['concordant_accuracy']:.2f}%")
    print(f"MIT-4 L28: flip={100*l28['flip_rate']['point']:.2f}%, dec={100*l28['decisive_flip_rate']['point']:.2f}%, unnec={100*l28['unnecessary_flip_rate']['point']:.2f}%, conc_acc={100*l28['concordant_accuracy']:.2f}%")
    print(f"Pareto-optimal layers: {pareto}")

    if args.write_record:
        finished = datetime.now(timezone.utc)
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        ts = started.strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{ts}-mimic-cxr-mit4-pareto-{git_commit[:8]}-seed{args.seed}"
        rec_dir = ROOT / "results" / "mimic-cxr" / run_id
        (rec_dir / "metrics").mkdir(parents=True, exist_ok=True)
        art_path = rec_dir / "metrics" / "summary.json"
        art_path.write_text(json.dumps(summary, indent=2) + "\n")

        env_lines = [f"python={sys.version.split()[0]}", f"numpy={np.__version__}", f"prespec_commit={PRESPEC_COMMIT}"]
        (rec_dir / "environment.txt").write_text("\n".join(env_lines) + "\n")
        in_lines = [f"{sha256_file(p)}  {p.relative_to(ROOT)}" for p in sorted(shards)]
        (rec_dir / "inputs.sha256").write_text("\n".join(in_lines) + "\n")

        src_run = json.loads((KO_DIR / "run.json").read_text())
        artifacts = [
            {"name": "metrics/summary.json", "path": str(art_path.relative_to(ROOT)), "sha256": sha256_file(art_path), "size_bytes": art_path.stat().st_size, "committed": True},
            {"name": "inputs.sha256", "path": str((rec_dir / "inputs.sha256").relative_to(ROOT)), "sha256": sha256_file(rec_dir / "inputs.sha256"), "size_bytes": (rec_dir / "inputs.sha256").stat().st_size, "committed": True},
        ]
        record = {
            "schema_version": 1,
            "run_id": run_id,
            "status": "completed",
            "task": "P1.5 MIT-4: Attention-block sensitivity vs concordant accuracy Pareto curve across L_start in {0..60}",
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "git_commit": git_commit,
            "command": ["python3", "scripts/run_mit4_pareto.py", "--write-record"],
            "model": src_run["model"],
            "method": {"readout": "logits", "lens_checkpoint": None, "lens_checkpoint_sha256": None, "prompt_version": "one-question-knockout-v1", "answer_labels": ["yes", "no"]},
            "dataset": src_run["dataset"],
            "environment": {"hardware": "ORCD CPU", "gpu_ids": [], "capture_file": "environment.txt", "capture_sha256": sha256_file(rec_dir / "environment.txt")},
            "artifacts": artifacts,
            "metrics": {
                "l0_flip_rate": l0["flip_rate"]["point"],
                "l0_concordant_acc": l0["concordant_accuracy"],
                "l22_flip_rate": l22["flip_rate"]["point"],
                "l22_decisive_flip_rate": l22["decisive_flip_rate"]["point"],
                "l22_unnecessary_flip_rate": l22["unnecessary_flip_rate"]["point"],
                "l22_concordant_acc": l22["concordant_accuracy"],
                "l28_flip_rate": l28["flip_rate"]["point"],
            },
            "limitations": summary["limitations"],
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

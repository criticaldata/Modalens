#!/usr/bin/env python3
"""P1.6b (MIT-5b): Report-Contrastive Decoding (RCD) on MedGemma-27B saved logits (CPU only).

Computes:
    margin_RCD = (1 + alpha) * margin(I, R, Q) - alpha * margin_text_only(R, Q)
across alpha in {0.0, 0.25, 0.5, 1.0, 1.5, 2.0} using prompt-matched uninstructed
per-finding final-layer logits (work/modalens-runs/stores/perfinding_*_test_n3199_27b.npz)
and text-only logits (work/modalens-runs/all14-cells-27b/*.json) across all 41,587 13q
trials (plus 44,786 all-14 sensitivity), with 2,000-draw patient-clustered 95% CIs.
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
from runrecord import schema_errors  # noqa: E402
from summarize_asked_finding_rescoring import (  # noqa: E402
    FINDINGS,
    NO_FINDING_INDEX,
    load_labels,
)

STORES_DIR = ROOT / "work" / "modalens-runs" / "stores"
CELLS_DIR = ROOT / "work" / "modalens-runs" / "all14-cells-27b"
SRC_RUN_JSON = ROOT / "results" / "mimic-cxr" / "20260905T172430Z-mimic-cxr-all14-modality-cells-543640cc-seed0" / "run.json"
PRESPEC_COMMIT = "3a198ec3b6927c234f89003a434daa659227d27f"
ALPHAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]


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
    with np.errstate(divide="ignore", invalid="ignore"):
        b_rate = (W @ num_pat) / (W @ den_pat)
    return {
        "n": den_sum,
        "num": num_sum,
        "point": point,
        "low": float(np.nanpercentile(b_rate, 2.5)),
        "high": float(np.nanpercentile(b_rate, 97.5)),
    }


def boot_bal_acc(W: np.ndarray, inv: np.ndarray, n_pat: int, pred: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    pos = mask & y
    neg = mask & (~y)
    tp = pred & pos
    tn = (~pred) & neg
    tpr = boot_rate(W, inv, n_pat, tp, pos)
    tnr = boot_rate(W, inv, n_pat, tn, neg)
    point = 0.5 * (tpr["point"] + tnr["point"])

    tp_pat = np.bincount(inv, weights=tp.astype(float), minlength=n_pat)
    pos_pat = np.bincount(inv, weights=pos.astype(float), minlength=n_pat)
    tn_pat = np.bincount(inv, weights=tn.astype(float), minlength=n_pat)
    neg_pat = np.bincount(inv, weights=neg.astype(float), minlength=n_pat)
    with np.errstate(divide="ignore", invalid="ignore"):
        b_bal = 0.5 * ((W @ tp_pat) / (W @ pos_pat) + (W @ tn_pat) / (W @ neg_pat))
    return {
        "point": float(point),
        "low": float(np.nanpercentile(b_bal, 2.5)),
        "high": float(np.nanpercentile(b_bal, 97.5)),
        "tpr": tpr["point"],
        "tnr": tnr["point"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    t, ids, inputs = load_labels("test", 3199)
    n = t["finding"].size
    m_full_c = np.zeros(n, dtype=float)
    m_full_d = np.zeros(n, dtype=float)
    m_text = np.zeros(n, dtype=float)

    for k, (slug, _label) in enumerate(FINDINGS):
        npz_p = STORES_DIR / f"perfinding_{slug}_test_n3199_27b.npz"
        cell_p = CELLS_DIR / f"{slug}.json"
        inputs.extend([npz_p, cell_p])

        z = np.load(npz_p, allow_pickle=True)
        z_ids = list(z["case_ids"])
        assert z_ids == ids, f"case_id mismatch in {npz_p}"
        # concordant/discordant shape: (3199, 62, 2) where [:, -1, 0]=yes, [:, -1, 1]=no
        mc = z["concordant"][:, -1, 0].astype(float) - z["concordant"][:, -1, 1].astype(float)
        md = z["discordant"][:, -1, 0].astype(float) - z["discordant"][:, -1, 1].astype(float)

        cell = json.loads(cell_p.read_text())["per_case"]
        assert [r["case_id"] for r in cell] == ids, f"case_id mismatch in {cell_p}"
        mt = np.array([float(r["text_only_logits"][0]) - float(r["text_only_logits"][1]) for r in cell], dtype=float)

        idxs = np.where(t["finding"] == k)[0]
        p_idx = t["pair"][idxs]
        m_full_c[idxs] = mc[p_idx]
        m_full_d[idxs] = md[p_idx]
        m_text[idxs] = mt[p_idx]

    uniq_pat, inv = np.unique(t["patient"], return_inverse=True)
    n_pat = len(uniq_pat)
    rng = np.random.default_rng(args.seed)
    W = np.empty((args.n_boot, n_pat), dtype=float)
    for b in range(args.n_boot):
        W[b] = np.bincount(rng.integers(0, n_pat, size=n_pat), minlength=n_pat)

    qm_13q = t["finding"] != NO_FINDING_INDEX
    qm_14q = np.ones(n, dtype=bool)
    changed = (t["y_c"] != t["y_d"])
    unchanged = ~changed

    results = {"real13": [], "all14": []}
    for alpha in ALPHAS:
        rcd_c = (1.0 + alpha) * m_full_c - alpha * m_text
        rcd_d = (1.0 + alpha) * m_full_d - alpha * m_text
        pred_c = rcd_c > 0.0
        pred_d = rcd_d > 0.0
        flip = (pred_c != pred_d)
        target_aligned = flip & (pred_d == t["y_d"])

        for qname, qm in (("real13", qm_13q), ("all14", qm_14q)):
            results[qname].append({
                "alpha": alpha,
                "flip_rate": boot_rate(W, inv, n_pat, flip, qm),
                "decisive_flip_rate": boot_rate(W, inv, n_pat, flip, qm & changed),
                "unnecessary_flip_rate": boot_rate(W, inv, n_pat, flip, qm & unchanged),
                "target_aligned_change_rate": boot_rate(W, inv, n_pat, target_aligned, qm & changed),
                "concordant_accuracy": boot_rate(W, inv, n_pat, pred_c == t["y_c"], qm),
                "concordant_balanced_accuracy": boot_bal_acc(W, inv, n_pat, pred_c, t["y_c"], qm),
                "discordant_accuracy_changed": boot_rate(W, inv, n_pat, pred_d == t["y_d"], qm & changed),
            })

    summary = {
        "experiment": "P1.6b (MIT-5b) Report-Contrastive Decoding (RCD) on MedGemma-27B",
        "prespec_commit": PRESPEC_COMMIT,
        "prompt_regime": "uninstructed_perfinding_logit_lens_final_layer_matched_to_text_only",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "n_patients": int(n_pat),
        "alphas": ALPHAS,
        "results": results,
    }

    work_out = ROOT / "work" / "modalens-runs" / "mitigation-cpu" / "mit5b_rcd"
    work_out.mkdir(parents=True, exist_ok=True)
    (work_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    for row in results["real13"]:
        print(f"MIT-5b RCD 13q alpha={row['alpha']:.2f}: flip={100*row['flip_rate']['point']:.2f}%, "
              f"dec_flip={100*row['decisive_flip_rate']['point']:.2f}%, "
              f"unnec_flip={100*row['unnecessary_flip_rate']['point']:.2f}%, "
              f"conc_acc={100*row['concordant_accuracy']['point']:.2f}%, "
              f"conc_bal_acc={100*row['concordant_balanced_accuracy']['point']:.2f}%, "
              f"disc_acc_chg={100*row['discordant_accuracy_changed']['point']:.2f}%")

    if args.write_record:
        finished = datetime.now(timezone.utc)
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        ts = started.strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{ts}-mimic-cxr-mit5b-rcd-{git_commit[:8]}-seed{args.seed}"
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
        a0 = results["real13"][0]
        a05 = [r for r in results["real13"] if r["alpha"] == 0.5][0]
        a20 = [r for r in results["real13"] if r["alpha"] == 2.0][0]
        record = {
            "schema_version": 1,
            "run_id": run_id,
            "status": "completed",
            "task": "P1.6b MIT-5b: Report-Contrastive Decoding (RCD) across alpha in {0.0..2.0} on 41,587 13q trials",
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "git_commit": git_commit,
            "command": ["python3", "scripts/run_mit5b_rcd.py", "--write-record"],
            "model": src_run["model"],
            "method": {"readout": "logits", "lens_checkpoint": None, "lens_checkpoint_sha256": None, "prompt_version": "uninstructed-perfinding-v1", "answer_labels": ["yes", "no"]},
            "dataset": src_run["dataset"],
            "environment": {"hardware": "ORCD CPU", "gpu_ids": [], "capture_file": "environment.txt", "capture_sha256": sha256_file(rec_dir / "environment.txt")},
            "artifacts": artifacts,
            "metrics": {
                "alpha0_flip_13q": a0["flip_rate"]["point"],
                "alpha0_conc_bal_acc_13q": a0["concordant_balanced_accuracy"]["point"],
                "alpha05_flip_13q": a05["flip_rate"]["point"],
                "alpha05_conc_bal_acc_13q": a05["concordant_balanced_accuracy"]["point"],
                "alpha20_flip_13q": a20["flip_rate"]["point"],
                "alpha20_conc_bal_acc_13q": a20["concordant_balanced_accuracy"]["point"],
            },
            "limitations": [
                "Computed on prompt-matched uninstructed per-finding logits (final layer); instructed text_only logits do not yet exist."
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

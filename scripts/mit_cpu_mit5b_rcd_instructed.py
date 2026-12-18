#!/usr/bin/env python3
"""P1.6b (MIT-5b Instructed): Prompt-matched Report-Contrastive Decoding on 41,587 13q trials.

Computes:
    margin_RCD = (1 + alpha) * margin(I, R, Q) - alpha * margin_text_only(R, Q)
across alpha in {0.0, 0.25, 0.5, 1.0, 1.5, 2.0} using explicit-Yes/No instructed
MedGemma-27B full-report logits/family-logprobs (work/modalens-runs/all14-instructed/)
and prompt-matched instructed text_only logits/family-logprobs
(work/modalens-runs/mitigation-gpu/mit5b_text_only_instructed/), with 2,000-draw
patient-clustered 95% CIs (seed 0).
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
from summarize_asked_finding_rescoring import (  # noqa: E402
    FINDINGS,
    NO_FINDING_INDEX,
    load_labels,
)

INSTRUCTED_DIR = ROOT / "work" / "modalens-runs" / "all14-instructed"
TEXT_ONLY_DIR = ROOT / "work" / "modalens-runs" / "mitigation-gpu" / "mit5b_text_only_instructed"
SRC_RUN_JSON = ROOT / "results" / "mimic-cxr" / "20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0" / "run.json"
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


def sweep_margins(
    m_fc: np.ndarray,
    m_fd: np.ndarray,
    m_tx: np.ndarray,
    y_c: np.ndarray,
    y_d: np.ndarray,
    W: np.ndarray,
    inv: np.ndarray,
    n_pat: int,
) -> list[dict]:
    changed = (y_c != y_d)
    unchanged = ~changed
    all_m = np.ones(len(y_c), dtype=bool)
    out = []
    for alpha in ALPHAS:
        rcd_c = (1.0 + alpha) * m_fc - alpha * m_tx
        rcd_d = (1.0 + alpha) * m_fd - alpha * m_tx
        pred_c = rcd_c > 0.0
        pred_d = rcd_d > 0.0
        flip = (pred_c != pred_d)
        target_aligned = flip & (pred_d == y_d)
        out.append({
            "alpha": alpha,
            "flip_rate": boot_rate(W, inv, n_pat, flip, all_m),
            "decisive_flip_rate": boot_rate(W, inv, n_pat, flip, changed),
            "unnecessary_flip_rate": boot_rate(W, inv, n_pat, flip, unchanged),
            "target_aligned_change_rate": boot_rate(W, inv, n_pat, target_aligned, changed),
            "concordant_accuracy": boot_rate(W, inv, n_pat, pred_c == y_c, all_m),
            "concordant_balanced_accuracy": boot_bal_acc(W, inv, n_pat, pred_c, y_c, all_m),
            "discordant_accuracy_changed": boot_rate(W, inv, n_pat, pred_d == y_d, changed),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    t, ids, inputs = load_labels("test", 3199)
    slugs_13q = [(k, slug) for k, (slug, _) in enumerate(FINDINGS) if k != NO_FINDING_INDEX]

    m_logit_fc, m_logit_fd, m_logit_tx = [], [], []
    m_fam_fc, m_fam_fd, m_fam_tx = [], [], []
    y_c_all, y_d_all, pat_all = [], [], []

    for k, slug in slugs_13q:
        p_fc = INSTRUCTED_DIR / f"{slug}_full_concordant.json"
        p_fd = INSTRUCTED_DIR / f"{slug}_full_discordant.json"
        p_tx = TEXT_ONLY_DIR / f"{slug}.json"
        inputs.extend([p_fc, p_fd, p_tx])

        d_fc = json.loads(p_fc.read_text())["per_case"]
        d_fd = json.loads(p_fd.read_text())["per_case"]
        d_tx = json.loads(p_tx.read_text())["per_case"]
        assert len(d_fc) == len(d_fd) == len(d_tx) == 3199
        # Label of the swapped image: the asked finding's label of the swapped study, from the
        # pairs file and the manifest. The stored discordant_answer is one value per pair for
        # all 13 questions and is not read. Rows are in pairs-file order.
        p_pairs = INSTRUCTED_DIR.parent / "pairs" / f"mimic_test_{slug}.json"
        p_manifest = INSTRUCTED_DIR.parent / "manifests" / "mimic_test.csv"
        inputs.extend([p_pairs] if p_manifest in inputs else [p_pairs, p_manifest])
        swapped = asked_labels(d_fc, slug, p_pairs, p_manifest)

        for i in range(3199):
            rc, rd, rx = d_fc[i], d_fd[i], d_tx[i]
            assert rc["case_id"] == rd["case_id"] == ids[i]
            assert rx["pair_index"] == i

            m_logit_fc.append(float(rc["full_logits"]["yes"]) - float(rc["full_logits"]["no"]))
            m_logit_fd.append(float(rd["full_logits"]["yes"]) - float(rd["full_logits"]["no"]))
            m_logit_tx.append(float(rx["text_only"]["margin_logit"]))

            py_c = max(float(rc["full_gen"]["p_yes_family"]), 1e-30)
            pn_c = max(float(rc["full_gen"]["p_no_family"]), 1e-30)
            py_d = max(float(rd["full_gen"]["p_yes_family"]), 1e-30)
            pn_d = max(float(rd["full_gen"]["p_no_family"]), 1e-30)
            m_fam_fc.append(float(np.log(py_c) - np.log(pn_c)))
            m_fam_fd.append(float(np.log(py_d) - np.log(pn_d)))
            m_fam_tx.append(float(rx["text_only"]["margin_family_logprob"]))

            y_c_all.append(rc["answer"] == "yes")
            y_d_all.append(swapped[i] == "yes")
            pat_all.append(rc["patient"])

    y_c_arr = np.array(y_c_all, dtype=bool)
    y_d_arr = np.array(y_d_all, dtype=bool)
    pat_arr = np.array(pat_all)

    uniq_pat, inv = np.unique(pat_arr, return_inverse=True)
    n_pat = len(uniq_pat)
    rng = np.random.default_rng(args.seed)
    W = np.empty((args.n_boot, n_pat), dtype=float)
    for b in range(args.n_boot):
        W[b] = np.bincount(rng.integers(0, n_pat, size=n_pat), minlength=n_pat)

    res_logit = sweep_margins(
        np.array(m_logit_fc), np.array(m_logit_fd), np.array(m_logit_tx),
        y_c_arr, y_d_arr, W, inv, n_pat,
    )
    res_fam = sweep_margins(
        np.array(m_fam_fc), np.array(m_fam_fd), np.array(m_fam_tx),
        y_c_arr, y_d_arr, W, inv, n_pat,
    )

    summary = {
        "experiment": "P1.6b (MIT-5b Instructed) Prompt-matched Report-Contrastive Decoding on 41,587 13q trials",
        "prespec_commit": PRESPEC_COMMIT,
        "n_trials": int(len(y_c_arr)),
        "n_patients": int(n_pat),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "alphas": ALPHAS,
        "family_logprob_margin": res_fam,
        "lowercase_logit_margin": res_logit,
    }

    work_out = ROOT / "work" / "modalens-runs" / "mitigation-cpu" / "mit5b_rcd_instructed"
    work_out.mkdir(parents=True, exist_ok=True)
    (work_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("=== MIT-5b Instructed RCD (13q, 41,587 trials, family_logprob_margin) ===")
    for row in res_fam:
        print(f"  alpha={row['alpha']:.2f}: flip={100*row['flip_rate']['point']:.2f}% [{100*row['flip_rate']['low']:.2f},{100*row['flip_rate']['high']:.2f}], "
              f"dec_flip={100*row['decisive_flip_rate']['point']:.2f}%, unnec_flip={100*row['unnecessary_flip_rate']['point']:.2f}%, "
              f"conc_acc={100*row['concordant_accuracy']['point']:.2f}%, conc_bal_acc={100*row['concordant_balanced_accuracy']['point']:.2f}%, "
              f"disc_acc_chg={100*row['discordant_accuracy_changed']['point']:.2f}%")

    if args.write_record:
        finished = datetime.now(timezone.utc)
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        ts = started.strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{ts}-mimic-cxr-mit5b-rcd-instructed-{git_commit[:8]}-seed{args.seed}"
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
        a0 = res_fam[0]
        a05 = [r for r in res_fam if r["alpha"] == 0.5][0]
        a20 = [r for r in res_fam if r["alpha"] == 2.0][0]
        record = {
            "schema_version": 1,
            "run_id": run_id,
            "status": "completed",
            "task": "P1.6b MIT-5b Instructed: Prompt-matched Report-Contrastive Decoding on 41,587 13q trials",
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "git_commit": git_commit,
            "command": ["python3", "scripts/mit_cpu_mit5b_rcd_instructed.py", "--write-record"],
            "model": src_run["model"],
            "method": {"readout": "family_logprob_and_logits", "lens_checkpoint": None, "lens_checkpoint_sha256": None, "prompt_version": "all14-instructed-v1", "answer_labels": ["yes", "no"]},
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
                "Evaluated on report-derived CheXpert labels under the prompt-matched explicit Yes/No 13q setup."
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

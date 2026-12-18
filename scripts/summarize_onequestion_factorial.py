#!/usr/bin/env python3
"""Report-present vs report-absent flip rates on the one-question design (MIMIC-CXR).

``scripts/run_modality_ablation.py`` run twice on the 3,199-pair cohort of
``$WORK/pairs/mimic_test.json`` (one finding question per case), once with
``--image-side concordant`` and once with ``--image-side discordant``, gives each arm's answer
on the original and on the substituted image. For every arm present on both sides:

    flip rate       argmax differs between the two images (patient-clustered CI)
    accuracy        micro and balanced, on each side, against the case's own CheXpert label
                    (and, for the substituted image, also against the substituted image's label)

and, for the ``full`` (report present) against ``image_only`` (report absent) pair, the paired
per-case difference and the ratio of the two flip rates, each with a patient-clustered CI from
one shared set of draws (293 MIMIC subjects). Inputs may be split across several driver files
per side (one arm each, as slurm/28 writes them); they are merged by case id.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_side(paths: list[Path]) -> tuple[dict[str, dict], dict]:
    """case_id -> {arm: pred, ...} merged over driver files; plus the shared metadata."""
    merged: dict[str, dict] = {}
    meta = {"files": [], "arms": [], "model": None, "revision": None}
    for path in paths:
        rec = json.load(open(path))
        arms = list(rec["arms"].keys())
        meta["files"].append({"path": str(path), "sha256": sha256(path), "arms": arms,
                              "image_side": rec.get("image_side", "concordant"),
                              "model": rec["model"], "revision": rec["revision"]})
        if meta["model"] is None:
            meta["model"], meta["revision"] = rec["model"], rec["revision"]
        elif (meta["model"], meta["revision"]) != (rec["model"], rec["revision"]):
            raise SystemExit(f"{path}: model/revision differs from the other files on this side")
        meta["arms"] += [a for a in arms if a not in meta["arms"]]
        for row in rec["per_case"]:
            slot = merged.setdefault(row["case_id"], {"answer": row["answer"]})
            for a in arms:
                if a in slot and slot[a] != row[a]:
                    raise SystemExit(f"{path}: {row['case_id']} arm {a} disagrees with an earlier file")
                slot[a] = row[a]
    return merged, meta


class ClusterBoot:
    def __init__(self, patients: np.ndarray, n_boot: int, seed: int):
        self.uniq, self.inv = np.unique(patients, return_inverse=True)
        self.n = len(self.uniq)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, self.n, size=(n_boot, self.n))
        self.weights = np.stack([np.bincount(d, minlength=self.n) for d in draws]).astype(float)

    def sums(self, values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        v = values.astype(float)
        if mask is not None:
            v = v * mask
        return self.weights @ np.bincount(self.inv, weights=v, minlength=self.n)


def ci(x: np.ndarray) -> list[float]:
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def acc_block(pred: np.ndarray, truth: np.ndarray, boot: ClusterBoot) -> dict:
    correct = (pred == truth).astype(float)
    yes, no = truth == "yes", truth == "no"
    n_all = boot.sums(np.ones(len(truth)))
    sens_b = boot.sums(correct, yes) / boot.sums(yes)
    spec_b = boot.sums(correct, no) / boot.sums(no)
    sens, spec = float(correct[yes].mean()), float(correct[no].mean())
    return {
        "micro_accuracy": float(correct.mean()), "micro_accuracy_ci95": ci(boot.sums(correct) / n_all),
        "balanced_accuracy": (sens + spec) / 2, "balanced_accuracy_ci95": ci((sens_b + spec_b) / 2),
        "sensitivity": sens, "specificity": spec,
        "prediction_counts": {"yes": int((pred == "yes").sum()), "no": int((pred == "no").sum())},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--concordant", nargs="+", type=Path, required=True, help="driver files, --image-side concordant")
    ap.add_argument("--discordant", nargs="+", type=Path, required=True, help="driver files, --image-side discordant")
    ap.add_argument("--pairs", type=Path, required=True, help="the pair file both runs read")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True, help="run-record directory; writes <out-dir>/metrics/summary.json")
    args = ap.parse_args(argv)

    conc, meta_c = merge_side(args.concordant)
    disc, meta_d = merge_side(args.discordant)
    pairs = json.load(open(args.pairs))
    ids = [p["case_id"] for p in pairs]
    for side, table in (("concordant", conc), ("discordant", disc)):
        missing = [i for i in ids if i not in table]
        if missing:
            raise SystemExit(f"{side}: {len(missing)} pairs have no prediction, e.g. {missing[0]}")
    arms = [a for a in meta_c["arms"] if a in meta_d["arms"]]
    if not arms:
        raise SystemExit("no arm is present on both sides")
    if (meta_c["model"], meta_c["revision"]) != (meta_d["model"], meta_d["revision"]):
        raise SystemExit("the two sides were run with different models")

    truth = np.array([p["answer"] for p in pairs])
    truth_d = np.array([p.get("discordant_answer") for p in pairs], dtype=object)
    patients = np.array([(_SUBJECT_RE.search(p["concordant_image_id"] or "") or [None, p["case_id"]])[1]
                         for p in pairs])
    boot = ClusterBoot(patients, args.n_boot, args.seed)
    n = len(ids)
    print(f"pairs={n} patients={boot.n} arms={arms} draws={args.n_boot} seed={args.seed}", flush=True)

    per_arm, flips_b, flips = {}, {}, {}
    for arm in arms:
        pc = np.array([conc[i][arm] for i in ids]); pd = np.array([disc[i][arm] for i in ids])
        flip = (pc != pd).astype(float)
        flips[arm] = flip
        flips_b[arm] = boot.sums(flip) / boot.sums(np.ones(n))
        scorable_d = truth_d != None  # noqa: E711
        per_arm[arm] = {
            "flip_rate": float(flip.mean()), "flip_rate_ci95": ci(flips_b[arm]), "n_flipped": int(flip.sum()),
            "concordant": acc_block(pc, truth, boot),
            "discordant_vs_own_label": acc_block(pd, truth, boot),
            "discordant_vs_substituted_label": (
                acc_block(pd[scorable_d], truth_d[scorable_d].astype(str), ClusterBoot(patients[scorable_d], args.n_boot, args.seed))
                if scorable_d.any() else None),
        }
        a = per_arm[arm]
        print(f"{arm:12s} flip={a['flip_rate']:.4f} {a['flip_rate_ci95']} n={a['n_flipped']} | "
              f"conc micro={a['concordant']['micro_accuracy']:.4f} bal={a['concordant']['balanced_accuracy']:.4f} | "
              f"disc(own label) micro={a['discordant_vs_own_label']['micro_accuracy']:.4f} "
              f"bal={a['discordant_vs_own_label']['balanced_accuracy']:.4f}", flush=True)

    paired = None
    if "full" in arms and "image_only" in arms:
        diff = flips["image_only"] - flips["full"]
        diff_b = flips_b["image_only"] - flips_b["full"]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_b = flips_b["image_only"] / flips_b["full"]
        both = flips["image_only"].astype(bool) & flips["full"].astype(bool)
        paired = {
            "difference_absent_minus_present": float(diff.mean()),
            "difference_ci95": ci(diff_b),
            "ratio_absent_over_present": (float(flips["image_only"].mean() / flips["full"].mean())
                                          if flips["full"].mean() else None),
            "ratio_ci95": ci(ratio_b) if flips["full"].mean() else None,
            "n_flipped_both": int(both.sum()),
            "n_flipped_absent_only": int((flips["image_only"].astype(bool) & ~flips["full"].astype(bool)).sum()),
            "n_flipped_present_only": int((~flips["image_only"].astype(bool) & flips["full"].astype(bool)).sum()),
        }
        print(f"paired difference (image_only - full) = {paired['difference_absent_minus_present']:+.4f} "
              f"{paired['difference_ci95']}; ratio = {paired['ratio_absent_over_present']} {paired['ratio_ci95']}")

    summary = {
        "experiment": "MIMIC-CXR one-question design, report-present (full) vs report-absent (image_only) "
                      "answer-flip under image substitution, plus accuracies on both images",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": meta_c["model"], "revision": meta_c["revision"],
        "n_pairs": n, "n_patients": int(boot.n), "n_boot": args.n_boot, "seed": args.seed,
        "bootstrap": "percentile CI resampling patients (MIMIC subject id) with replacement; the "
                     "same draws serve both arms, so the difference and ratio are paired",
        "pairs": str(args.pairs), "pairs_sha256": sha256(args.pairs),
        "arms": per_arm,
        "paired_full_vs_image_only": paired,
        "inputs": {"concordant": meta_c["files"], "discordant": meta_d["files"]},
    }
    out = Path(args.out_dir) / "metrics" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

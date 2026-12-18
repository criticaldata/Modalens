#!/usr/bin/env python3
"""Modality order on the all-14 headline unit: the 2x2 of order by report condition. CPU only.

Reviews 1 (MUST-DO 2) and 2 (kill shot 2) both asked for the text-block-order ablation on the
same unit as the headline, 44,786 trials over 3,199 cases and 293 patients. The committed order
record is the 3,199-case ONE-QUESTION design, where text first roughly doubled the flip rate
(1.41% to 2.84%). This scores the same manipulation on the all-14 unit.

Four cells, all on identical case ids so every comparison is paired trial by trial:

  image_first / report present   $WORK/stores/perfinding_<slug>_test_n3199_27b.npz
  image_first / report absent    $WORK/all14-no-report/<slug>.npz
  text_first  / report present   $WORK/all14-modality-order/text_first/<slug>_present.npz
  text_first  / report absent    $WORK/all14-modality-order/text_first/<slug>_absent.npz

The statistic is the image-swap flip rate: the final-layer argmax over the closed answer set
differs between the concordant and the discordant render. Intervals resample PATIENTS, not
trials, matching every other interval in the paper; a trial-level bootstrap would give 44,786
groups instead of 293 and understate the width.

    python scripts/analyze_all14_modality_order.py --out order_all14.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
FINDINGS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
            "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
            "Pleural Effusion", "Pleural Other", "Pneumonia", "Pneumothorax",
            "Support Devices", "No Finding"]
SUBJECT_RE = re.compile(r"/(p\d{7,8})/")


def slug_of(finding: str) -> str:
    return finding.replace(" ", "_").lower()


def flips_of(path: Path) -> tuple[np.ndarray, list[str]]:
    """Per-case image-swap flip indicator and the store's case ids."""
    d = np.load(path, allow_pickle=True)
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    labels = [str(a) for a in d["answer_labels"]]
    if labels != ["yes", "no"]:
        raise SystemExit(f"{path.name}: answer labels {labels}, expected ['yes', 'no']")
    c = con[:, -1, :].argmax(-1)
    s = dis[:, -1, :].argmax(-1)
    return (c != s).astype(float), [str(x) for x in d["case_ids"]]


def patient_map(pairs_path: Path) -> dict[str, str]:
    rows = json.loads(pairs_path.read_text())
    out = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        cid = str(r.get("case_id", r.get("id")))
        m = SUBJECT_RE.search(str(r.get("concordant_image_id", "")))
        out[cid] = m.group(1) if m else cid
    return out


def boot_rate(values: np.ndarray, patients: np.ndarray, n_boot: int, seed: int) -> list[float]:
    """Percentile CI of the mean, resampling patients with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(patients, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        out[b] = sums[pick].sum() / counts[pick].sum()
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def boot_diff(a: np.ndarray, b: np.ndarray, patients: np.ndarray,
              n_boot: int, seed: int) -> list[float]:
    """Percentile CI of mean(a) - mean(b), resampling the SAME patients for both arms.

    The two arms are the same trials under two prompts, so the difference has to be paired: a
    draw picks patients once and scores both arms on that draw. Bootstrapping the arms
    independently would inflate the width by ignoring the pairing.
    """
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(patients, return_inverse=True)
    sa = np.bincount(inv, weights=a, minlength=len(uniq))
    sb = np.bincount(inv, weights=b, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        n = counts[pick].sum()
        out[i] = sa[pick].sum() / n - sb[pick].sum() / n
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order-dir", type=Path,
                    default=WORK / "all14-modality-order" / "text_first")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cells = {k: [] for k in ("if_present", "if_absent", "tf_present", "tf_absent")}
    patients, findings = [], []
    for finding in FINDINGS:
        slug = slug_of(finding)
        paths = {
            "if_present": WORK / "stores" / f"perfinding_{slug}_test_n3199_27b.npz",
            "if_absent": WORK / "all14-no-report" / f"{slug}.npz",
            "tf_present": args.order_dir / f"{slug}_present.npz",
            "tf_absent": args.order_dir / f"{slug}_absent.npz",
        }
        missing = [str(p) for p in paths.values() if not p.is_file()]
        if missing:
            raise SystemExit("missing stores, the sweep is not finished:\n  "
                             + "\n  ".join(missing))
        pm = patient_map(WORK / "pairs" / f"mimic_test_{slug}.json")
        ids_ref = None
        for key, path in paths.items():
            f, ids = flips_of(path)
            if ids_ref is None:
                ids_ref = ids
            elif ids != ids_ref:
                raise SystemExit(f"{finding}: case ids differ between cells, not a paired unit")
            cells[key].append(f)
        patients.append(np.array([pm.get(c, c) for c in ids_ref]))
        findings.append(np.full(len(ids_ref), finding))

    for k in cells:
        cells[k] = np.concatenate(cells[k])
    pat = np.concatenate(patients)
    fnd = np.concatenate(findings)
    n = len(pat)

    def rate(k):
        return {"flip_rate": float(cells[k].mean()),
                "ci95": boot_rate(cells[k], pat, args.n_boot, args.seed),
                "n_flipped": int(cells[k].sum())}

    result = {
        "task": ("modality order on the all-14 headline unit: image-swap flip rate under both "
                 "text-block orders and both report conditions, same trials throughout"),
        "n_trials": n, "n_patients": int(len(np.unique(pat))), "n_findings": len(FINDINGS),
        "n_boot": args.n_boot, "seed": args.seed,
        "cells": {k: rate(k) for k in cells},
        "order_effect_text_first_minus_image_first": {
            "report_present": {
                "difference": float(cells["tf_present"].mean() - cells["if_present"].mean()),
                "ci95": boot_diff(cells["tf_present"], cells["if_present"], pat,
                                  args.n_boot, args.seed)},
            "report_absent": {
                "difference": float(cells["tf_absent"].mean() - cells["if_absent"].mean()),
                "ci95": boot_diff(cells["tf_absent"], cells["if_absent"], pat,
                                  args.n_boot, args.seed)},
        },
        "report_effect_absent_minus_present": {
            "image_first": {
                "difference": float(cells["if_absent"].mean() - cells["if_present"].mean()),
                "ci95": boot_diff(cells["if_absent"], cells["if_present"], pat,
                                  args.n_boot, args.seed)},
            "text_first": {
                "difference": float(cells["tf_absent"].mean() - cells["tf_present"].mean()),
                "ci95": boot_diff(cells["tf_absent"], cells["tf_present"], pat,
                                  args.n_boot, args.seed)},
        },
        "per_finding": {},
    }
    for finding in FINDINGS:
        m = fnd == finding
        result["per_finding"][finding] = {
            k: float(cells[k][m].mean()) for k in cells} | {"n": int(m.sum())}

    args.out.write_text(json.dumps(result, indent=2) + "\n")
    c = result["cells"]
    print(f"n={n} trials, {result['n_patients']} patients")
    for k in ("if_present", "if_absent", "tf_present", "tf_absent"):
        lo, hi = c[k]["ci95"]
        print(f"  {k:11s} {c[k]['flip_rate']*100:6.2f}% [{lo*100:.2f}, {hi*100:.2f}]")
    o = result["order_effect_text_first_minus_image_first"]
    for cond in ("report_present", "report_absent"):
        d, (lo, hi) = o[cond]["difference"], o[cond]["ci95"]
        print(f"  order effect, {cond:14s} {d*100:+.2f} points [{lo*100:+.2f}, {hi*100:+.2f}]")
    r = result["report_effect_absent_minus_present"]
    for order in ("image_first", "text_first"):
        d, (lo, hi) = r[order]["difference"], r[order]["ci95"]
        print(f"  report effect, {order:11s} {d*100:+.2f} points [{lo*100:+.2f}, {hi*100:+.2f}]")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

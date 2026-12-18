#!/usr/bin/env python3
"""EXP-M23 #86: binary vs multi-label (CheXpert-14) readout comparison.

The "multi-label" framing does not need a new GPU run: #269's open-ended generation
(EXP-M63, both halves, full 3199-case test cohort, already run for real) already scores
EVERY generation against all 14 CheXpert finding terms (``per_finding_flip_counts``, from
the pre-registered rule list in ``run_open_ended_grounding.py``), not just the one finding
the case was literally asked about -- that IS a genuine multi-label readout of the same
cases, just not previously compared against the binary framing's own per-finding numbers.
This driver pools #269's two half-cohort result files and joins them against each finding's
existing cached BINARY closed single-token image_ignoring rate.

Both quantities are on the SAME axis: the fraction of cases where a finding's assertion
(binary: the forced yes/no answer; multi-label: whether the finding's term appears,
asserted vs.\\ denied, in a free generation) changes when the image is swapped.

CPU only. Reads #269's existing result JSON + cached readout stores; no model load, no GPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.trajectory import label_image_ignoring

ALL_FINDINGS = (
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "no_finding", "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax",
    "support_devices",
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """95% Wilson score interval for a binomial proportion; no per-case patient tag survives
    in #269's pooled per-finding counts, so this is a case-level (not patient-clustered)
    interval, reported as such rather than silently upgraded to match this project's usual
    patient-clustered convention.
    """
    if n == 0:
        return [float("nan"), float("nan")]
    phat = k / n
    denom = 1 + z**2 / n
    center = phat + z**2 / (2 * n)
    margin = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))
    return [float((center - margin) / denom), float((center + margin) / denom)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--openend-results", nargs="+", type=Path,
                     default=[
                         Path("/orcd/pool/005/sebasmos/modalens-runs/results/openend/"
                              "openend_test_half0of2.json"),
                         Path("/orcd/pool/005/sebasmos/modalens-runs/results/openend/"
                              "openend_test_half1of2.json"),
                     ])
    ap.add_argument("--stores-dir", type=Path,
                     default=Path("/orcd/pool/005/sebasmos/modalens-runs/stores"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--variant", default="27b")
    ap.add_argument("--disagree-threshold", type=float, default=0.05,
                     help="absolute flip-rate gap beyond which a finding is flagged as "
                          "disagreeing between the two framings")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    halves = [json.loads(p.read_text()) for p in args.openend_results]
    n_multilabel_total = sum(h["n_scorable"] for h in halves)
    multilabel_flips = {f: 0 for f in ALL_FINDINGS}
    for h in halves:
        for f, c in h["per_finding_flip_counts"].items():
            multilabel_flips[f] += c
    print(f"#269 pooled: {n_multilabel_total} scorable cases across "
          f"{len(halves)} half-cohort files", flush=True)

    rows = []
    for finding in ALL_FINDINGS:
        slug = finding
        store_path = args.stores_dir / f"perfinding_{slug}_{args.split}_n3199_{args.variant}.npz"
        binary_flip_rate = binary_ci = n_binary = None
        if store_path.is_file():
            data = np.load(store_path, allow_pickle=True)
            con, dis = data["concordant"], data["discordant"]
            ignoring = np.array(
                [label_image_ignoring(con[i], dis[i]) for i in range(len(con))], dtype=bool
            )
            n_binary = int(len(ignoring))
            k_binary_flip = int((~ignoring).sum())
            binary_flip_rate = k_binary_flip / n_binary
            binary_ci = wilson_ci(k_binary_flip, n_binary)
        else:
            print(f"note: no binary readout store for {finding} ({store_path}), "
                  f"skipping the binary side for this finding", flush=True)

        k_ml = multilabel_flips[finding]
        multilabel_flip_rate = k_ml / n_multilabel_total if n_multilabel_total else None
        multilabel_ci = wilson_ci(k_ml, n_multilabel_total) if n_multilabel_total else None

        gap = (
            float(binary_flip_rate - multilabel_flip_rate)
            if binary_flip_rate is not None and multilabel_flip_rate is not None else None
        )
        disagrees = bool(gap is not None and abs(gap) > args.disagree_threshold)

        rows.append({
            "finding": finding,
            "binary_flip_rate": binary_flip_rate,
            "binary_flip_rate_ci95": binary_ci,
            "n_binary": n_binary,
            "multilabel_flip_rate": multilabel_flip_rate,
            "multilabel_flip_rate_ci95": multilabel_ci,
            "n_multilabel": n_multilabel_total,
            "gap_binary_minus_multilabel": gap,
            "disagrees": disagrees,
        })
        print(f"  {finding:28s} binary={binary_flip_rate} multilabel={multilabel_flip_rate} "
              f"gap={gap} disagrees={disagrees}", flush=True)

    paired = [r for r in rows if r["binary_flip_rate"] is not None]
    if len(paired) >= 2:
        b = np.array([r["binary_flip_rate"] for r in paired])
        m = np.array([r["multilabel_flip_rate"] for r in paired])
        pearson_r = float(np.corrcoef(b, m)[0, 1]) if b.std() > 0 and m.std() > 0 else None
    else:
        pearson_r = None
    n_disagree = sum(1 for r in rows if r["disagrees"])

    print(f"\nPearson r (binary vs multi-label per-finding flip rate) = {pearson_r}", flush=True)
    print(f"{n_disagree}/{len(paired)} findings disagree by more than "
          f"{args.disagree_threshold}", flush=True)

    verdict = (
        f"{n_disagree} of {len(paired)} findings show a binary-vs-multi-label flip-rate gap "
        f"larger than {args.disagree_threshold}"
        + (f" ({', '.join(r['finding'] for r in rows if r['disagrees'])})" if n_disagree else "")
        + f"; per-finding correlation r={pearson_r}. "
        + ("The two framings broadly agree; the grounding result is not an artifact of the "
           "binary yes/no question format." if pearson_r is not None and pearson_r > 0.6
           and n_disagree <= 2 else
           "Read per-finding, not as a single pooled claim: some findings' grounding "
           "behavior is framing-dependent and should be flagged as such wherever the "
           "binary number is cited alone.")
    )
    print(f"\nVERDICT: {verdict}", flush=True)

    out = {
        "issue": 86,
        "task": "binary vs multi-label (CheXpert-14) readout comparison",
        "openend_source": [str(p) for p in args.openend_results],
        "n_multilabel_total": n_multilabel_total,
        "disagree_threshold": args.disagree_threshold,
        "per_finding": rows,
        "pearson_r": pearson_r,
        "n_disagree": n_disagree,
        "verdict": verdict,
        "note": "binary_flip_rate/CI is case-level (not patient-clustered, cached store has "
                "no simple patient tag reused here); multilabel numbers are pooled from "
                "#269's own already-run generation (no new GPU work), same caveat applies "
                "there since #269's own per-finding breakdown was case-level too",
        "phi_note": "aggregate statistics only; no report text, dicom id or study id in "
                     "this file",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

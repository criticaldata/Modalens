#!/usr/bin/env python3
"""Pool the arbitration set across findings (EXP-M50 #405).

``select_lens_arbitration_cases.py`` runs one finding and returned 36 usable cases on
atelectasis, too few for a paired flip-rate contrast. This runs the same selection over every
finding that has BOTH a logit-lens and a tuned-lens store and pools the results.

Pooling across findings is legitimate here, and the reason is worth stating because it is not
obvious. The unit of this experiment is a (case, finding) QUESTION, not an image: the same
chest radiograph asked about atelectasis and asked about cardiomegaly produces different
readouts, different commitment layers, and an independent injection target. What would NOT be
legitimate is pairing one finding's tuned lens against another's logit lens, since those are
different questions; each finding is therefore matched strictly against its own counterpart.

The pooled key is ``<finding>::<case_id>`` so the same image contributing under several
findings stays distinguishable, and so a downstream steering run can recover which question to
ask for each entry.

CPU only.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
import sys  # noqa: E402

sys.path.insert(0, str(_HERE))
from select_lens_arbitration_cases import commitment_by_case  # noqa: E402


def select_for_finding(logit_path: Path, tuned_path: Path) -> tuple[list[dict], dict]:
    """The arbitration cases for one finding, plus that finding's funnel counts."""
    logit, n_layers_logit = commitment_by_case(str(logit_path))
    tuned, n_layers_tuned = commitment_by_case(str(tuned_path))
    if n_layers_logit != n_layers_tuned:
        raise ValueError(
            f"layer counts differ for {logit_path.name} ({n_layers_logit}) and "
            f"{tuned_path.name} ({n_layers_tuned}); the lenses must describe the same decoder")
    n_layers = n_layers_logit

    shared = sorted(set(logit) & set(tuned))
    both_real = [c for c in shared if logit[c] is not None and tuned[c] is not None]
    in_range = [c for c in both_real
                if 0 < logit[c] < n_layers - 1 and 0 < tuned[c] < n_layers - 1]
    differing = [c for c in in_range if logit[c] != tuned[c]]

    cases = [{"case_id": c,
              "logit_lens_layer": logit[c],
              "tuned_lens_layer": tuned[c],
              "layer_gap": abs(logit[c] - tuned[c])}
             for c in differing]
    funnel = {"n_shared": len(shared), "n_real_depth_both": len(both_real),
              "n_in_range": len(in_range), "n_selected": len(differing),
              "n_layers": n_layers}
    return cases, funnel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stores-dir", required=True)
    ap.add_argument("--logit-pattern", default="perfinding_{finding}_test_n3199_27b.npz")
    ap.add_argument("--tuned-pattern", default="mimic_tunedlens_test_{finding}.npz")
    ap.add_argument("--atelectasis-tuned", default="mimic_tunedlens_test.npz",
                    help="atelectasis' tuned store predates the per-finding naming")
    ap.add_argument("--findings", nargs="+", required=True)
    ap.add_argument("--min-cases", type=int, default=100,
                    help="pooled size below which a paired contrast is not worth GPU time")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stores = Path(args.stores_dir)
    pooled: list[dict] = []
    per_finding: dict[str, dict] = {}
    skipped: dict[str, str] = {}

    for finding in args.findings:
        logit_path = stores / args.logit_pattern.format(finding=finding)
        tuned_name = (args.atelectasis_tuned if finding == "atelectasis"
                      else args.tuned_pattern.format(finding=finding))
        tuned_path = stores / tuned_name
        if not logit_path.is_file() or not tuned_path.is_file():
            missing = [p.name for p in (logit_path, tuned_path) if not p.is_file()]
            skipped[finding] = f"missing store(s): {', '.join(missing)}"
            print(f"  SKIP {finding}: {skipped[finding]}")
            continue
        cases, funnel = select_for_finding(logit_path, tuned_path)
        per_finding[finding] = funnel
        for case in cases:
            pooled.append({**case, "finding": finding,
                           "key": f"{finding}::{case['case_id']}"})
        print(f"  {finding:<28} shared={funnel['n_shared']:>5} "
              f"both_real={funnel['n_real_depth_both']:>5} "
              f"in_range={funnel['n_in_range']:>4} selected={funnel['n_selected']:>4}")

    gaps = [c["layer_gap"] for c in pooled]
    n_images = len({c["case_id"] for c in pooled})
    enough = len(pooled) >= args.min_cases

    if not pooled:
        verdict = "EMPTY: no finding produced a usable arbitration case."
    elif enough:
        verdict = (
            f"POOL IS VIABLE: {len(pooled)} arbitration questions across "
            f"{len(per_finding)} findings ({n_images} distinct images), against the "
            f"{args.min_cases} bar and the 36 that atelectasis alone supplied. A paired "
            f"flip-rate contrast at this n can separate the arms, so the four-arm steering run "
            f"is worth GPU time.")
    else:
        verdict = (
            f"STILL UNDERPOWERED: {len(pooled)} pooled questions across "
            f"{len(per_finding)} findings, below the {args.min_cases} bar. Widening across "
            f"findings did not fix it, which says the shortage is structural rather than a "
            f"sampling accident: most cases simply do not reconverge under both lenses. Report "
            f"that as the finding and do NOT spend GPU time manufacturing a contrast that "
            f"cannot separate the arms.")

    out = {
        "task": "EXP-M50 pooled lens arbitration case selection (#405)",
        "unit": "a (finding, case) question, not an image; the same image under two findings "
                "is two independent injection targets",
        "findings_requested": args.findings,
        "findings_used": sorted(per_finding),
        "findings_skipped": skipped,
        "per_finding_funnel": per_finding,
        "n_pooled_questions": len(pooled),
        "n_distinct_images": n_images,
        "min_cases_bar": args.min_cases,
        "pool_is_viable": bool(enough),
        "layer_gap_median": float(np.median(gaps)) if gaps else None,
        "layer_gap_max": int(max(gaps)) if gaps else None,
        "contribution_by_finding": dict(Counter(c["finding"] for c in pooled)),
        "cases": pooled,
        "verdict": verdict,
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\npooled: {len(pooled)} questions over {n_images} distinct images")
    print("\n" + verdict)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()

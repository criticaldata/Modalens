#!/usr/bin/env python3
"""Per-family breakdown of the ProbMed commitment run (PM-02 #106 / PM-03 #107).

Splits the pooled false-premise-acceptance rate and commitment-layer numbers by question
family (modality / body_part / entity / grounding) so the headline isn't an average over
axes that behave differently. Pure post-processing of the shared analyze_commitment output:

  per_case.json         : {case_id (=gt_case_id), image_ignoring, commitment_layer, never_diverged}
  probmed_families.json : {gt_case_id: family}

WARNING -- the rate this script reports is answer AGREEMENT, not false-premise acceptance.
`image_ignoring` means the gt and hallucinated questions ended on the SAME answer, which counts
gt-miss + correct-rejection (no/no) as a hallucination and misses gt-miss + acceptance (no/yes).
Measured on the 27B full run it reads 0.3113 where the true FPA is 0.2848, and the gap grows as
gt-side accuracy falls (grounding: 0.5706 vs a true 0.4411). Use
``scripts/summarize_probmed_fpa.py`` for any hallucination-rate claim; the rate here is retained
only as the agreement statistic that pairs with the commitment-layer numbers below.

Commitment medians follow ``partition_commitment``: never_diverged cases are excluded (their
commitment_layer 0 is not a depth) and still-apart cases (diverged, never reconverged, so
commitment_layer is None) enter at n_layers rather than being dropped -- dropping them biases a
family's median earlier than the pooled headline, since those are exactly the discriminating cases.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main(results_dir: str) -> None:
    d = Path(results_dir)
    per_case = json.loads((d / "metrics" / "per_case.json").read_text())
    fam = json.loads((d / "probmed_families.json").read_text())

    by_fam: dict[str, list[dict]] = defaultdict(list)
    missing = 0
    for c in per_case:
        f = fam.get(c["case_id"])
        if f is None:
            missing += 1
            continue
        by_fam[f].append(c)

    rows = {}
    for f, cs in sorted(by_fam.items()):
        n = len(cs)
        n_fpa = sum(c["image_ignoring"] for c in cs)
        # mirror partition_commitment: exclude never_diverged, enter still-apart at n_layers
        depths = [(c["commitment_layer"] if c["commitment_layer"] is not None else c["n_layers"])
                  for c in cs if not c["never_diverged"]]
        n_still_apart = sum(1 for c in cs
                            if not c["never_diverged"] and c["commitment_layer"] is None)
        n_never = sum(c["never_diverged"] for c in cs)
        rows[f] = {
            "n_pairs": n,
            "answer_agreement_rate_NOT_fpa": round(n_fpa / n, 4) if n else None,
            "n_answer_agreement": n_fpa,
            "n_still_apart_entered_at_n_layers": n_still_apart,
            "median_commitment_layer": (statistics.median(depths) if depths else None),
            "n_committed": len(depths),
            "never_diverged_rate": round(n_never / n, 4) if n else None,
        }

    total = len(per_case)
    tot_fpa = sum(c["image_ignoring"] for c in per_case)
    out = {
        "results_dir": str(d),
        "n_pairs_total": total,
        "pooled_answer_agreement_rate_NOT_fpa": round(tot_fpa / total, 4) if total else None,
        "WARNING": ("These are answer-AGREEMENT rates, not false-premise acceptance. "
                    "For hallucination rates use metrics/probmed_fpa_corrected.json "
                    "(scripts/summarize_probmed_fpa.py)."),
        "cases_without_family_map": missing,
        "per_family": rows,
    }
    dest = d / "metrics" / "probmed_per_family.json"
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nwrote {dest}", file=sys.stderr)

if __name__ == "__main__":
    main(sys.argv[1])

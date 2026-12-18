#!/usr/bin/env python3
"""EXP-M36 #91: does the readout instrument (logit lens vs tuned lens) change the conclusion?

Both readout paths already have real cached MIMIC-CXR test-split runs (logit lens:
``perfinding_atelectasis_test_n3199_27b.npz``, the project's default readout everywhere
else; tuned lens: ``mimic_tunedlens_test.npz``, GL-03 #50), on the SAME 3199 cases, same
model/revision -- confirmed directly (3199/3199 case_id overlap, identical
``model_revision``) before writing this driver. The comparison harness itself was the only
missing piece (per the issue's own "Code status"), so this is a CPU-only join, no new model
run.

For each shared case: image_ignoring label (``trajectory.label_image_ignoring``) and
commitment layer (``trajectory.analyze_case`` -> ``commitment_layer``) computed under BOTH
lenses, then:
  * image-ignoring LABEL agreement rate (does the causal ground-truth label flip depending
    on which lens reads it out).
  * commitment-layer agreement: Pearson correlation + Bland-Altman-style mean difference and
    95% limits of agreement, over cases where BOTH lenses give a real depth (excludes each
    lens's own never-diverged / still-apart sentinel cases via ``partition_commitment``,
    the same guard every other commitment-layer statistic in this project uses).

CPU only. Reads the two cached stores; no model load, no GPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.trajectory import analyze_case, label_image_ignoring, partition_commitment


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logit-lens-store", type=Path,
                     default=Path("/orcd/pool/005/sebasmos/modalens-runs/stores/"
                                  "perfinding_atelectasis_test_n3199_27b.npz"))
    ap.add_argument("--tuned-lens-store", type=Path,
                     default=Path("/orcd/pool/005/sebasmos/modalens-runs/stores/"
                                  "mimic_tunedlens_test.npz"))
    ap.add_argument("--commit-threshold", type=float, default=0.05)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ll = np.load(args.logit_lens_store, allow_pickle=True)
    tl = np.load(args.tuned_lens_store, allow_pickle=True)

    if str(ll["model_revision"]) != str(tl["model_revision"]):
        raise SystemExit(
            f"model_revision mismatch: logit-lens={ll['model_revision']!r} vs "
            f"tuned-lens={tl['model_revision']!r}; the two stores are not comparable"
        )

    ll_ids = [str(c) for c in ll["case_ids"]]
    tl_ids = [str(c) for c in tl["case_ids"]]
    ll_by_id = {cid: i for i, cid in enumerate(ll_ids)}
    tl_by_id = {cid: i for i, cid in enumerate(tl_ids)}
    shared = sorted(set(ll_ids) & set(tl_ids))
    if len(shared) != len(ll_ids) or len(shared) != len(tl_ids):
        print(f"note: {len(ll_ids)} logit-lens / {len(tl_ids)} tuned-lens cases, "
              f"{len(shared)} shared -- comparison restricted to the shared set", flush=True)
    print(f"comparing {len(shared)} shared cases", flush=True)

    ll_ignoring, tl_ignoring = [], []
    ll_trajectories, tl_trajectories = [], []
    for cid in shared:
        i_ll, i_tl = ll_by_id[cid], tl_by_id[cid]
        con_ll, dis_ll = ll["concordant"][i_ll], ll["discordant"][i_ll]
        con_tl, dis_tl = tl["concordant"][i_tl], tl["discordant"][i_tl]
        ll_ignoring.append(label_image_ignoring(con_ll, dis_ll))
        tl_ignoring.append(label_image_ignoring(con_tl, dis_tl))
        ll_trajectories.append(
            analyze_case(cid, con_ll, dis_ll, threshold=args.commit_threshold)
        )
        tl_trajectories.append(
            analyze_case(cid, con_tl, dis_tl, threshold=args.commit_threshold)
        )
    ll_ignoring = np.array(ll_ignoring, dtype=bool)
    tl_ignoring = np.array(tl_ignoring, dtype=bool)

    label_agreement_rate = float((ll_ignoring == tl_ignoring).mean())
    n_disagree = int((ll_ignoring != tl_ignoring).sum())
    print(f"image-ignoring label agreement: {label_agreement_rate:.4f} "
          f"({n_disagree}/{len(shared)} disagree)", flush=True)

    ll_partition = partition_commitment(ll_trajectories)
    tl_partition = partition_commitment(tl_trajectories)
    print(f"logit-lens: median commitment {ll_partition.median}, "
          f"never_diverged_rate {ll_partition.never_diverged_rate:.4f}", flush=True)
    print(f"tuned-lens: median commitment {tl_partition.median}, "
          f"never_diverged_rate {tl_partition.never_diverged_rate:.4f}", flush=True)

    # Per-case commitment-layer pairing: only cases where BOTH lenses give a real depth
    # (reconverged or still_apart, mapped to n_layers by partition_commitment; excludes
    # each lens's own never_diverged sentinel, the #249-class trap this project has
    # already been burned by, applied here on BOTH sides independently).
    ll_real = {t.case_id: t.commitment_layer if t.commitment_layer is not None else t.n_layers
               for t in ll_trajectories if not t.never_diverged}
    tl_real = {t.case_id: t.commitment_layer if t.commitment_layer is not None else t.n_layers
               for t in tl_trajectories if not t.never_diverged}
    paired_ids = sorted(set(ll_real) & set(tl_real))
    ll_depths = np.array([ll_real[c] for c in paired_ids], dtype=float)
    tl_depths = np.array([tl_real[c] for c in paired_ids], dtype=float)

    if len(paired_ids) >= 2 and ll_depths.std() > 0 and tl_depths.std() > 0:
        pearson_r = float(np.corrcoef(ll_depths, tl_depths)[0, 1])
    else:
        pearson_r = None
    diffs = ll_depths - tl_depths
    mean_diff = float(diffs.mean()) if len(diffs) else None
    sd_diff = float(diffs.std(ddof=1)) if len(diffs) > 1 else None
    loa = (
        [mean_diff - 1.96 * sd_diff, mean_diff + 1.96 * sd_diff]
        if mean_diff is not None and sd_diff is not None else None
    )
    print(f"\ncommitment-layer pairing: {len(paired_ids)}/{len(shared)} cases have a real "
          f"depth under BOTH lenses", flush=True)
    print(f"Pearson r (logit-lens vs tuned-lens commitment layer) = {pearson_r}", flush=True)
    print(f"Bland-Altman: mean diff (logit - tuned) = {mean_diff}, "
          f"95% limits of agreement = {loa}", flush=True)

    instrument_dependent = label_agreement_rate < 0.95 or (
        pearson_r is not None and pearson_r < 0.5
    )
    verdict = (
        "the two lenses substantially DISAGREE on at least one core claim (label agreement "
        f"{label_agreement_rate:.4f} and/or commitment-layer correlation {pearson_r}); "
        "any result computed under only one lens should be flagged as instrument-dependent "
        "until confirmed under the other" if instrument_dependent else
        "the two lenses AGREE closely on both the image-ignoring label and the commitment "
        "layer; results reported under the logit-lens default are corroborated by the "
        "tuned lens, not merely assumed robust to the readout choice"
    )
    print(f"\nVERDICT: {verdict}", flush=True)

    out = {
        "issue": 91,
        "task": "logit-lens vs tuned-lens readout agreement",
        "logit_lens_store": str(args.logit_lens_store),
        "tuned_lens_store": str(args.tuned_lens_store),
        "n_shared_cases": len(shared),
        "commit_threshold": args.commit_threshold,
        "label_agreement": {
            "rate": label_agreement_rate,
            "n_disagree": n_disagree,
        },
        "commitment_layer": {
            "logit_lens_median": ll_partition.median,
            "logit_lens_never_diverged_rate": ll_partition.never_diverged_rate,
            "tuned_lens_median": tl_partition.median,
            "tuned_lens_never_diverged_rate": tl_partition.never_diverged_rate,
            "n_paired_real_depth": len(paired_ids),
            "pearson_r": pearson_r,
            "bland_altman_mean_diff_logit_minus_tuned": mean_diff,
            "bland_altman_95_limits_of_agreement": loa,
        },
        "instrument_dependent": instrument_dependent,
        "verdict": verdict,
        "phi_note": "aggregate statistics only; no report text, dicom id or study id in "
                     "this file",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

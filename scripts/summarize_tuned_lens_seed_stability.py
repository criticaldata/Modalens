#!/usr/bin/env python3
"""Tuned-lens seed stability: does the instrument agree with itself? (EXP-M51 #404)

#91 found Pearson r = -0.09 between logit-lens and tuned-lens commitment layers on the same
3199 MIMIC cases. Before that can be read as "the two instruments disagree", the tuned lens
has to be shown to agree with ITSELF. A tuned lens is trained, so it carries seed variance
that the logit lens (parameter-free) does not have by construction.

This scores N tuned-lens readout stores that differ ONLY in training seed, over the same
cases, and reports how much of #91's disagreement is attributable to training noise.

Pre-registered reading, fixed before the numbers were seen:
  * mean pairwise seed-to-seed r well above |−0.09| (> 0.5): the lens is stable, #91 measured
    a genuine instrument difference, and the causal arbitration (#405) is worth GPU time.
  * seed-to-seed r comparable to −0.09: #91 measured tuned-lens training noise. #405 is not
    worth running, and the fix is an ensembled lens or dropping the tuned lens from
    commitment-layer claims entirely.

Either outcome is publishable. This must not be re-run until it produces the preferred one.

CPU only: it reads already-cached readout stores and computes no forward passes.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from modalens.trajectory import analyze_case, partition_commitment


def _seed_level_r_ci(loaded, usable, seeds, seed=0, n_boot=10000, alpha=0.05):
    """Percentile bootstrap CI for mean pairwise r, resampled at the SEED level (#414).

    The 10 pairwise r's from 5 seeds are not independent draws: each seed sits in 4 of
    them, so resampling the r's directly (``bootstrap_ci`` over ``rs``) understates the
    real uncertainty. Resample seeds with replacement instead, and recompute the pairwise
    r's on each resampled seed set; a seed drawn twice contributes no self-pair, since
    comparing a seed's readout to itself is trivially r=1.0 and not a measurement.
    """
    rng = np.random.default_rng(seed)
    seeds = list(seeds)
    n = len(seeds)
    boots = []
    for _ in range(n_boot):
        resampled = [seeds[i] for i in rng.integers(0, n, size=n)]
        rs_b = []
        for a, b in itertools.combinations(resampled, 2):
            if a == b:
                continue
            xs = np.array([loaded[a]["depth"][c] for c in usable], dtype=float)
            ys = np.array([loaded[b]["depth"][c] for c in usable], dtype=float)
            if xs.size < 2 or xs.std() == 0 or ys.std() == 0:
                continue
            rs_b.append(float(np.corrcoef(xs, ys)[0, 1]))
        if rs_b:
            boots.append(float(np.mean(rs_b)))
    if len(boots) < 2:
        return None
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return [round(float(lo), 4), round(float(hi), 4)]


def load_commitment(store_path: str) -> tuple[list[str], dict[str, float | None], dict[str, bool]]:
    """(case_ids, commitment layer per case, image-ignoring label per case) for one store.

    ``partition_commitment`` is the project's own convention (#241) and is used rather than a
    fresh reimplementation: never-diverged cases carry commitment_layer 0, which is a sentinel
    and not a depth, and still-apart cases enter at n_layers. Scoring those wrong is exactly
    the layer-0 sentinel trap this project has already been bitten by once.
    """
    data = np.load(store_path, allow_pickle=True)
    case_ids = [str(c) for c in data["case_ids"]]
    con, dis = np.asarray(data["concordant"]), np.asarray(data["discordant"])
    # decide logits-vs-probabilities from EVERY row, not one sampled row (#389)
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    traj = [analyze_case(case_ids[i], con[i], dis[i], as_logits=as_logits)
            for i in range(len(case_ids))]
    part = partition_commitment(traj)

    # CommitmentPartition.layers is ordered `reconverged + still_apart`, NOT case order, and
    # omits never-diverged cases entirely, so it is shorter than case_ids. Zipping the two
    # pairs the wrong case with the wrong layer and silently truncates the tail.
    # Only `reconverged` cases carry a real measured depth; `still_apart` cases are mapped to
    # n_layers by construction, so including them would compare a placeholder across seeds
    # and manufacture agreement that says nothing about the lens.
    depth: dict[str, float | None] = {c: None for c in case_ids}
    layers = np.asarray(part.layers)
    for index, case_id in enumerate(part.reconverged):
        depth[case_id] = float(layers[index])
    ignoring = {t.case_id: bool(t.image_ignoring) for t in traj}
    return case_ids, depth, ignoring


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stores", nargs="+", required=True,
                    help="one readout store per training seed, same cases")
    ap.add_argument("--seeds", nargs="+", type=int, required=True,
                    help="the training seed matching each --stores entry, same order")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if len(args.stores) != len(args.seeds):
        raise SystemExit("--stores and --seeds must have the same length")
    if len(args.seeds) < 2:
        raise SystemExit("seed stability needs at least 2 seeds")

    loaded = {}
    store_hashes = {}
    for seed, store in zip(args.seeds, args.stores, strict=True):
        case_ids, depth, ignoring = load_commitment(store)
        loaded[seed] = {"store": store, "case_ids": case_ids,
                        "depth": depth, "ignoring": ignoring}
        raw = np.load(store, allow_pickle=True)
        # Hash concordant + discordant + case_ids, not concordant alone: two stores that
        # differ only in discordant (or in which cases they cover) would otherwise hash
        # identical and get declared bit-identical when they are not (#414).
        hasher = hashlib.sha256()
        hasher.update(np.asarray(raw["concordant"]).tobytes())
        hasher.update(np.asarray(raw["discordant"]).tobytes())
        hasher.update("\x00".join(case_ids).encode("utf-8"))
        store_hashes[seed] = hasher.hexdigest()
        print(f"seed {seed}: {len(case_ids)} cases from {Path(store).name} "
              f"[readout sha256 {store_hashes[seed][:12]}]")

    # A seed-stability run is only measuring anything if the seeds actually produced
    # different readouts. Bit-identical stores mean the knob did not turn, and reporting the
    # resulting r = 1.0 as "the lens is stable" would be reporting a tautology as a result.
    distinct = len(set(store_hashes.values()))
    if distinct == 1:
        print("\n" + "=" * 78)
        print("VACUOUS: all seed stores are BIT-IDENTICAL. The seed changed nothing, so this")
        print("run cannot measure seed stability, and any correlation it reports is 1.0 by")
        print("construction rather than by evidence.")
        print("=" * 78)

    # The comparison is only meaningful on the identical case set, so intersect rather than
    # assume: a seed whose run dropped cases would otherwise silently shift the correlation.
    shared = set.intersection(*(set(v["case_ids"]) for v in loaded.values()))
    shared_sorted = sorted(shared)
    print(f"cases shared across all {len(loaded)} seeds: {len(shared_sorted)}")

    # A case only contributes to the depth correlation if it HAS a real depth under every
    # seed. Mixing in None would either drop pairs asymmetrically or coerce a sentinel into
    # a number, which is the same error #91's own harness had to avoid.
    usable = [c for c in shared_sorted
              if all(loaded[s]["depth"].get(c) is not None for s in loaded)]
    print(f"cases with a real commitment depth under EVERY seed: {len(usable)}")

    pairwise = []
    for a, b in itertools.combinations(sorted(loaded), 2):
        xs = np.array([loaded[a]["depth"][c] for c in usable], dtype=float)
        ys = np.array([loaded[b]["depth"][c] for c in usable], dtype=float)
        if xs.size < 2 or xs.std() == 0 or ys.std() == 0:
            r = None
        else:
            r = float(np.corrcoef(xs, ys)[0, 1])
        agree = float(np.mean([loaded[a]["ignoring"][c] == loaded[b]["ignoring"][c]
                               for c in shared_sorted])) if shared_sorted else None
        pairwise.append({"seed_a": a, "seed_b": b,
                         "commitment_depth_pearson_r": r,
                         "image_ignoring_label_agreement": agree})
        print(f"  seeds {a} vs {b}: r={r if r is None else round(r, 4)}  "
              f"label agreement={None if agree is None else round(agree, 4)}")

    rs = [p["commitment_depth_pearson_r"] for p in pairwise
          if p["commitment_depth_pearson_r"] is not None]
    mean_r = float(np.mean(rs)) if rs else None
    r_ci = _seed_level_r_ci(loaded, usable, sorted(loaded), seed=0) if len(rs) >= 2 else None

    # Per-case spread across seeds: the correlation can look healthy while any individual
    # case still moves a lot, and a per-case steering experiment (#405) injects per case.
    spreads = []
    for c in usable:
        vals = np.array([loaded[s]["depth"][c] for s in loaded], dtype=float)
        spreads.append(float(np.median(np.abs(vals - np.median(vals)))))
    median_mad = float(np.median(spreads)) if spreads else None

    all_same_label = None
    if shared_sorted:
        all_same_label = float(np.mean([
            len({loaded[s]["ignoring"][c] for s in loaded}) == 1 for c in shared_sorted]))

    LOGIT_LENS_VS_TUNED_R = -0.09  # #91's measured cross-instrument correlation
    verdict = "INCONCLUSIVE: not enough usable cases to correlate."
    if distinct == 1:
        verdict = (
            f"VACUOUS, NOT STABLE. All {len(loaded)} seed stores are bit-identical, so the "
            f"seed changed nothing and r = 1.0 is a tautology rather than a measurement. "
            f"Root cause: this tuned-lens training is fully DETERMINISTIC. The translators "
            f"initialize to zero (not randomly), the batch order is a fixed modular sweep "
            f"with no shuffling, and there are no stochastic ops in the fit, so "
            f"torch.manual_seed has nothing to act on. `--seed` is accepted and recorded but "
            f"cannot change the result.\n\n"
            f"What this DOES establish, and it is stronger than what the experiment set out "
            f"to measure: the tuned lens has ZERO training variance, so #91's r = "
            f"{LOGIT_LENS_VS_TUNED_R} cannot be training noise at all. The instrument "
            f"disagreement is real, and #405 is worth running on that basis. But it was "
            f"established by reading the training code, not by this seed sweep, and the "
            f"sweep itself should not be reported as evidence of stability.")
    elif mean_r is not None:
        if mean_r > 0.5:
            verdict = (
                f"STABLE: mean seed-to-seed commitment-depth r = {mean_r:.4f}, far above the "
                f"cross-instrument r = {LOGIT_LENS_VS_TUNED_R} that #91 measured. The tuned "
                f"lens agrees with itself, so #91's disagreement is a genuine instrument "
                f"difference and the causal arbitration in #405 is worth running.")
        elif mean_r <= abs(LOGIT_LENS_VS_TUNED_R) * 2:
            verdict = (
                f"UNSTABLE: mean seed-to-seed r = {mean_r:.4f} is comparable to the "
                f"cross-instrument r = {LOGIT_LENS_VS_TUNED_R}. The tuned lens does not agree "
                f"with ITSELF, so #91 largely measured tuned-lens training noise rather than a "
                f"property of the model. #405 is not worth GPU time as specified; the fix is an "
                f"ensembled lens or dropping the tuned lens from commitment-layer claims.")
        else:
            verdict = (
                f"INTERMEDIATE: mean seed-to-seed r = {mean_r:.4f}, above the cross-instrument "
                f"r = {LOGIT_LENS_VS_TUNED_R} but below the 0.5 pre-registered stability bar. "
                f"Part of #91's disagreement is training noise and part is not; report the "
                f"tuned-lens commitment layer only as a seed-ensembled quantity.")

    out = {
        "task": "EXP-M51 tuned-lens seed stability (#404)",
        "n_seeds": len(loaded),
        "seeds": sorted(loaded),
        "stores": {s: loaded[s]["store"] for s in sorted(loaded)},
        "n_cases_shared": len(shared_sorted),
        "n_cases_with_depth_every_seed": len(usable),
        "pairwise": pairwise,
        "mean_pairwise_commitment_depth_r": mean_r,
        "mean_pairwise_r_ci95": r_ci,
        "median_per_case_mad_layers": median_mad,
        "fraction_cases_same_ignoring_label_all_seeds": all_same_label,
        "logit_lens_is_deterministic": True,
        "n_distinct_seed_stores": distinct,
        "seed_sweep_is_vacuous": bool(distinct == 1),
        "store_sha256": {s: h[:16] for s, h in store_hashes.items()},
        "reference_cross_instrument_r_from_91": LOGIT_LENS_VS_TUNED_R,
        "verdict": verdict,
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print("\n" + verdict)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()

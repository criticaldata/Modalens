# SLAKE DOM steering at partitioned L61, absolute grid (#173)

> **INVALIDATED and SUPERSEDED. Not citable.** Legacy double-norm readout (#388) and a
> scale grid below the flip threshold. Supersedes
> `20260728T142300Z-slake-steering-a7bf6aca-seed0`; superseded by
> `20260803T095200Z-slake-steering-l61-relative-hi-496893fb-seed0`.

Driver `scripts/run_slake_steering.py` at commit `7c9d6d29`. Steer layer from
`partition_commitment` over the 96 image-ignoring cases: 22 never-diverged excluded, median
over the remaining 74 is 62 (right-censored, still-apart cases enter at n_layers), clamped
to residual index 61. `||DOM||` = 16.3 at L61 against 1682.6 at L35, so the unchanged
absolute grid 0.25 to 4 probed perturbations of 4.1 to 65.1, far below anything that had
ever moved an answer in this experiment. DOM and random both flipped 0% at every scale.

That is a below-threshold grid, not a clean negative (review of 2026-08-02). The
norm-relative grid that followed is the superseding record. Both carry the legacy readout:
at this commit the fresh-forward decoder applied `inner.norm` to the already post-norm
`hidden_states[-1]` (#388), so even a non-zero flip here would not have been citable.

## Historical output (run 2026-08-01T21:00Z, CUDA_VISIBLE_DEVICES=1)

| Scale (x DOM raw) | Abs. norm | DOM flip | Random flip |
|---|---|---|---|
| 0.25 | 4.1 | 0.000 | 0.000 |
| 0.5 | 8.1 | 0.000 | 0.000 |
| 1.0 | 16.3 | 0.000 | 0.000 |
| 2.0 | 32.5 | 0.000 | 0.000 |
| 4.0 | 65.1 | 0.000 | 0.000 |

Steered set 96 of 186; unsteered agrees with the cached argmax on 76.0%; partition counts
never-diverged 22, with-depth 74 (still-apart and reconverged were not serialized by this
driver version; the superseding record records 38 and 36).

## Files

- `metrics/summary.json`: the driver output as written at run time, unchanged
- `environment.txt`: backfilled provenance note; no live capture was taken at run time
- `run.json`: provenance backfilled to `schemas/run.schema.json` on 2026-09-05 (PR #213),
  `metrics.valid_for_claims = false`

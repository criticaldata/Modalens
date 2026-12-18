# SLAKE difference-of-means steering (#173), L35 exploratory run

> **INVALIDATED and SUPERSEDED. Not citable.** Legacy double-norm readout (#388) and a
> layer-0 contaminated commitment median (#241). Superseded by
> `20260801T210000Z-slake-steering-l61-partition-fix-7c9d6d29-seed0`; the chain ends at
> `20260803T095200Z-slake-steering-l61-relative-hi-496893fb-seed0`, itself invalidated and
> pending a corrected-readout rerun.

Forward-hook intervention on MedGemma-27B, driver `scripts/run_slake_steering.py` at
commit `a7bf6aca`. Direction estimated from cached residuals at L35, the naive median
commitment layer among image-ignoring cases, which counted never-diverged cases at layer 0
and so sits too early (#241). Answers were re-read from hooked forwards. A magnitude-matched
random direction ran alongside.

## Why the numbers below are not evidence

- The answer readout at this commit applied `inner.norm` to `hidden_states[-1]`, which
  Gemma3 already returns post-final-norm, so every flip, toward-gold and degradation figure
  was decoded through a double norm (#388). The merged driver reads `out.logits` directly.
- The steer layer is wrong for the reason above (#241); the partitioned selection lands at
  L61, see the superseding record.

## Historical output (run 2026-07-28T14:23Z, CUDA_VISIBLE_DEVICES=3)

Steered set: 96 image-ignoring cases of 186. Unsteered agrees with the cached logit-lens
argmax on 76.0%. `||DOM||` = 1682.6; the scale multiplies the raw vector.

### Diff-of-means

| Scale | Flip rate | Toward gold | Degradation |
|---|---|---|---|
| 0.25 | 0.000 | 0.000 | 0.000 |
| 0.5 | 0.000 | 0.000 | 0.000 |
| 1.0 | 0.000 | 0.000 | 0.000 |
| 2.0 | 0.083 | 0.030 | 0.111 |
| 4.0 | 0.260 | 0.182 | 0.302 |

### Random null (magnitude-matched)

| Scale | Flip rate | Toward gold | Degradation |
|---|---|---|---|
| 0.25 | 0.000 | 0.000 | 0.000 |
| 0.5 | 0.000 | 0.000 | 0.000 |
| 1.0 | 0.000 | 0.000 | 0.000 |
| 2.0 | 0.010 | 0.030 | 0.000 |
| 4.0 | 0.031 | 0.030 | 0.032 |

As run, the driver selected the best cell by raw flip rate and wrote
`beats_random_null = true` (26.0% against 3.1% at scale 4), with degradation 30.2% at the
same scale. The readout defect above means that reading is not citable.

## Files

- `metrics/summary.json`: the driver output as written at run time, unchanged
- `environment.txt`: backfilled provenance note; no live capture was taken at run time
- `run.json`: provenance backfilled to `schemas/run.schema.json` on 2026-09-05 (PR #213),
  `metrics.valid_for_claims = false`

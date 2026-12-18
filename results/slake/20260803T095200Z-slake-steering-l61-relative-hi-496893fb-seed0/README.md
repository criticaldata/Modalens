# SLAKE DOM steering, L61 norm-relative grid (#173 / #213)

> **INVALIDATED. Not citable.** The answer readout applied the final norm twice (#388).
> Kept for provenance; the #173 steering claim is pending a rerun of the corrected driver.
> Supersedes `20260801T210000Z-slake-steering-l61-partition-fix-7c9d6d29-seed0`.
> Superseded by `20260905T224024Z-slake-steering-l61-relative-hi-829ce975-seed0`: the corrected-readout rerun on ORCD
> (job 22062418, 2026-09-05), which is where the #173 numbers now live.

Driver `scripts/run_slake_steering.py` at commit `496893fb` with
`--layer 61 --scales 5,10,20,40,80 --scales-relative`, run 2026-08-03T09:52Z on the
author's GPU box
(`/data/PROJECTS/modalens/runs/20260803T095200Z-slake-steering-followups/L61-relative-hi/`).

## Status

The fresh-forward decoder at that commit re-applied `inner.norm` to `hidden_states[-1]`,
which Gemma3 already returns post-final-norm. The double normalization can change near-tie
answers, so no flip, toward-gold or degradation number here is evidence for or against
steering. The merged driver reads `out.logits` directly. A fresh on-model run of that
driver is required before any #173 steering claim. The corrected-readout S31 bundle
(`20260807T120500Z-slake-exp-s31-steering-positive-logits`) is the closest evidence: its
probe-direction arm flips 0.5% at 80x where this readout claimed 25% for DOM, so the
corrected number may not reproduce.

The rerun needs the SLAKE residual store, `pairs_full.json` and the SLAKE images. As of
2026-09-05 those exist on the author's GPU box and not on the MIT ORCD cluster. The clean
bf16 store from #400 (`20260904T233748Z-slake-full-logit-bf16store-seed0`) is the input to
use, since the original store is non-finite from layer 50.

## Historical output (not a result)

Partition median among image-ignoring cases is right-censored (raw 62, 38 of 74 still
apart), so L61 was pinned on the command line. Mean residual norm at L61 is 121.7 and
`||DOM_raw||` is 16.3; relative scales at or below 2x (absolute 243) had been a no-op.

| Rel. scale | Abs. norm | DOM flip | toward-gold | degradation | random flip |
|---|---|---|---|---|---|
| 5x | 608 | 0.0% | 0.0% | 0.0% | 0.0% |
| 10x | 1217 | 0.0% | 0.0% | 0.0% | 0.0% |
| 20x | 2434 | 0.0% | 0.0% | 0.0% | 0.0% |
| 40x | 4868 | 11.5% | 6.1% | 14.3% | 0.0% |
| 80x | 9735 | 25.0% | 15.2% | 30.2% | 0.0% |

Partition counts: never-diverged 22, still-apart 38, reconverged 36 (reconverged-only
median 59). Steered set 96 of 186; unsteered agrees with the cached argmax on 76.0%.

## Two summaries of the same cells

- `metrics/summary.json` is the driver output as written at run time, unchanged. Its
  selection block picked the best cell by net utility, which returns an inert cell whenever
  every active scale is net-negative, so it reports `beats_random_null: false` and
  `verdict: null_or_negative` (review of 2026-08-26).
- `metrics/resummarized.json` re-derives the selection from the same cells on CPU with the
  merged driver (`scripts/run_slake_steering.py --resummarize`): selection by toward-gold
  with lower degradation as the tie-break, `control_gap` and `passes_null_control` at
  margin 0.05. On these cells it selects the 80x scale, `beats_random_null: true`,
  `verdict: dom_beats_random_null_net_negative` (toward-gold gap 0.152, net gap -0.150).
  That is what the corrected selection says about invalidated cells, not a rerun; it
  changes no measured number and is not citable either.

## Files

- `metrics/summary.json`, `metrics/resummarized.json`
- `environment.txt`: backfilled provenance note; no live capture was taken at run time
- `run.json`: provenance backfilled to `schemas/run.schema.json` on 2026-09-05 (PR #213),
  `metrics.valid_for_claims = false`

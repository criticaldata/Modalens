# SLAKE DOM steering, L61 norm-relative grid, corrected readout (#173 / #213)

> Corrected-readout rerun of the invalidated `20260803T095200Z-slake-steering-l61-relative-hi-496893fb-seed0` on MIT ORCD,
> SLURM job 22062418 (H100, 2026-09-05). Supersedes that record. Answers come from
> `out.logits` directly (#388); the unsteered fresh forward agrees with the cached final
> argmax on 98 of 98 steered cases (the invalidated readout agreed on 76%).

Driver `scripts/run_slake_steering.py` at commit `829ce975` (the tree the job ran from; the
driver, `modalens/cache.py`, `modalens/residual_dtype.py` and `modalens/steer.py` are
byte-identical to the bundling commit's parent on main) with
`--layer 61 --scales 5,10,20,40,80 --scales-relative --seed 0`, plus a second arm with
`--layer -1 --layer-policy reconverged_median` on the same grid. Submitted as
`slurm/70-slake-fetch-ingest-pair-173.sh` (job 22062417, fetch, ingest, pair) and
`slurm/71-slake-cache-and-steer-173.sh` (job 22062418, residual cache then both arms); the
scripts ran under the names `47-` and `48-` from the `fix213` worktree and are committed
under the next free numbers.

## Result

Every one of the ten cells (five scales, two directions) is the same: 38 of 98 steered cases
flip, 19 of the 49 initially wrong go to gold, 19 of the 49 initially right break. The DOM
direction has no advantage over a magnitude-matched random direction at any scale
(toward-gold gap 0.0, net gap 0.0, `beats_random_null: false`, `verdict: null_or_negative`).

| Rel. scale | Abs. norm | DOM flip | toward-gold | degradation | random flip | random toward-gold | random degradation |
|---|---|---|---|---|---|---|---|
| 5x | 1.32e7 | 38.8% | 38.8% | 38.8% | 38.8% | 38.8% | 38.8% |
| 10x | 2.65e7 | 38.8% | 38.8% | 38.8% | 38.8% | 38.8% | 38.8% |
| 20x | 5.30e7 | 38.8% | 38.8% | 38.8% | 38.8% | 38.8% | 38.8% |
| 40x | 1.06e8 | 38.8% | 38.8% | 38.8% | 38.8% | 38.8% | 38.8% |
| 80x | 2.12e8 | 38.8% | 38.8% | 38.8% | 38.8% | 38.8% | 38.8% |

Second arm, reconverged-only median (index 59, mean residual norm 2.73e6): identical cells,
identical verdict (`metrics/summary_reconverged_median_l59.json`).

Partition among the 98 image-ignoring cases: never-diverged 20, still-apart 40,
reconverged 38 (raw median 62, reconverged-only median 59). Grounded 88 of 186.

## What the grid measured

The relative grid was carried over from the invalidated record for comparability, but the
row it is relative to is not the same row. On this store, index 61 is the layer-61 output:
mean norm 2,648,688 (index 60: 2,730,467; largest value 50,688, the massive-activation
dimensions of Gemma3). On the legacy store the index-61 row had mean norm 121.7, a
post-final-norm row, so the same nominal 5x to 80x injected 608 to 9,735 there and injects
1.32e7 to 2.12e8 here, five to eighty times the residual it is added to. An injection that
large pins the answer to one label whatever its direction, which is what ten identical
cells with 19 flips each way look like. So:

- the invalidated reading (DOM 25% against random 0% at 80x) does not reproduce on the
  corrected readout at any scale of the same nominal grid, and DOM has no direction-specific
  effect at 5x to 80x;
- this is a saturation ceiling, not a clean null: the sub-saturation regime (relative scales
  below 1, roughly 0.01 to 2, absolute 3e4 to 5e6) was not probed. A "steering does nothing
  at L61" claim needs that grid first.

## Files

- `metrics/summary.json`: L61 arm, driver output as written
- `metrics/summary_reconverged_median_l59.json`: reconverged-only median arm, as written
- `environment.txt`: live package capture plus the job's GPU and sacct lines
- `run.json`: provenance to `schemas/run.schema.json`; `supersedes` the invalidated record

Inputs on ORCD, not committed: store `/orcd/pool/005/sebasmos/modalens-runs/stores/slake_full_27b.npz` (sha256 `b873ef7f4731`, 37786723 bytes),
manifest `/orcd/pool/005/sebasmos/modalens-runs/manifests/slake_full.csv`, pairs `/orcd/pool/005/sebasmos/modalens-runs/pairs/slake_full.json`, logs `/orcd/pool/005/sebasmos/modalens-runs/logs/slake_steer_22062418.out` and
`.err` (empty), per-arm logs under `/orcd/pool/005/sebasmos/modalens-runs/results/slake-steering/22062418/`.

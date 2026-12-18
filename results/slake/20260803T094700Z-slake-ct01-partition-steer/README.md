# SLAKE CT-01 null controls, partitioned steer layer (#176 / #210)

Credibility nulls on real SLAKE residuals. Driver: `scripts/run_slake_ct01_nulls.py`.
Steer layer uses `partition_commitment` (same helper as #213 / #241).

## Verdict

**Scoped PASS.** The shuffled-label probe null and the CPU linear-decode steering
proxy pass their respective checks. This record is not evidence that the model's own forward
pass responds to the steering direction, and no on-model steering number is currently
citable (see "On-model control" below).

| Control | Result | Detail |
|---|---|---|
| Shuffled-label probe | **PASS** | real AUROC **0.906** vs folded null **0.538** at L14 (gap +0.367) |
| Random-direction steering (CPU proxy) | **PASS** | DOM best flip **19.1%** vs random **8.5%** at **L61** |

## Probe null

Unchanged science vs the folded-null fix: study-grouped split, folded
`max(x,1-x)` null AUROC, best layer L14.

The L50 to L60 plateau (real and folded null both 0.5128, balanced accuracy 0.5 for eleven
layers) matches the #400 float16 overflow in the `20260724T094047Z` residual store, which
was measured in this store from layer 50 (#213 discussion, 2026-09-04). It is a property of
the store, not of the model. The headline layer L14 and the L61 steering layer (finite,
real probe AUROC 0.7985) are outside the affected band.

## Steering null (CPU linear decode)

The decoder is a train-only logistic readout from residuals to the final answer,
shared by the DOM and random directions. The result therefore tests directional
specificity of the residual-space proxy, not model-side steering.

Difference-of-means vs magnitude-matched `random_unit_direction` at the
**partitioned** commitment median among image-ignoring cases:

- n_ignoring=96, never_diverged=22, still_apart=38, reconverged=36
- raw median=62.0, clamped residual **L61**
- DOM best flip 0.191 @ scale 26.619; random 0.085
- This residual-RMS scale grid (maximum 26.6, residual_rms 1.664 at L61, about 122 in L2
  norm) is roughly two orders of magnitude below the absolute injected norms (608 to 9735)
  of the #213 on-model relative grid; the two records answer different questions.

Prior L35 / n=58 artifact (`20260728T121500Z-slake-ct01-nulls-seed0`) used a hand-rolled
filter that dropped still-apart cases and is superseded. It was never merged and is not
committed anywhere; it survives at commit `42d80a96` of this branch's history.

## On-model control

Not tested in this run. The reference this record used to give,
`20260803T095200Z-slake-steering-L61-relative-hi` (#213), was invalidated at `38c8a1d`
(double-norm readout, #388); its corrected-readout rerun is pending, so no on-model
steering number is citable today. The nearest corrected-readout on-model record on
`main`, `20260807T120500Z-slake-exp-s31-steering-positive-logits` (#282), failed its
selective ceiling (best excess over degradation 0.062) and is not a positive control for
this hook.

## Provenance

`run.json` was rewritten to `schemas/run.schema.json` on 2026-09-05 without a rerun (the
residual store is not on ORCD). Every number is unchanged from the artifact committed at
`2b2c7f84`; the only change to `metrics/summary.json` is the two on-model reference
strings. The run id gained the git-sha segment the naming convention requires
(`20260803T094700Z-slake-ct01-partition-steer-2b2c7f84-seed0`); the directory keeps its
original name. Fields the run never captured (finish time, exact command, environment)
are stated as reconstructed or unknown in `run.json` limitations and `environment.txt`.

## Artifacts

- Cluster: `/data/PROJECTS/modalens/runs/20260803T094700Z-slake-ct01-partition-steer/`
- `metrics/summary.json`
- `run.json`, `environment.txt`, `checksums.sha256`

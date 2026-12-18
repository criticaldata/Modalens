# EXP-S31 — SLAKE steering positive control (#282)

MIMIC counterpart: #264 / EXP-M58. Three real forward-hook arms on MedGemma-27B at
partitioned steer layer **L61**, norm-relative to **median** residual L2
(122.0).

Driver: `scripts/run_slake_exp_s31_steering_positive_control.py` (`brev exec`).

**Readout:** `out.logits[0, -1]` (fixed #388 double-norm). Supersedes
`20260804T125500Z-slake-exp-s31-steering-positive/`.

## Pre-registration vs reported grid

- **Pre-registered ceiling** (#264/#282): ≥20% answer-axis flip at **≤8×** median-norm.
- **Protocol result (≤8×):** best raw flip **5.4%** @ 8×
  (excess over degradation **+0.001**) — **FAIL**.
- **Post-hoc extension:** after that FAIL, the grid was extended to **20 / 40 / 80×** (same
  escalation pattern as #213). Those points are exploratory, not the pre-registered test.

## Ceiling criterion (corrected)

A positive control must move the answer **without** the model falling over. Raw flip that
tracks degradation is collapse, not steering. The reported ceiling is therefore on

`excess_over_degradation = flip_rate − degradation_rate ≥ 0.20`

not on raw flip alone.

**Selective ceiling: FAIL.** Best excess is only **+0.062**
(@ 80×; flip 57.0% / degrad 50.8%).
`injection_path`: **broken_or_collapse**.

## Headline

| Arm | Best flip | Best degrad | Best excess | Best rel × |
|---|---|---|---|---|
| Answer-axis DOM (anti-pred) | **57.0%** [50.0%, 64.0%] | 50.8% | **+0.062** | 80× |
| Probe direction (±) | **0.5%** [0.0%, 1.6%] | 0.8% | — | 80× |
| Directional ablation (answer-axis) | **67.7%** [60.8%, 74.2%] | **72.0%** | -0.042 | 40× |

**Cleanest result:** probe direction stays flat (**0.5%** flip through 80×) under the fixed
readout — a much cleaner null than the pre-#388 grid. Answer-axis and ablation both show the
collapse signature (flip ≈ degradation) once the scale is large enough to move anything.

## Answer-axis grid

| Rel × | Abs ‖Δ‖ | Flip | Degrad | Excess |
|---|---|---|---|---|
| 0 | 0.0 | 0.000 | 0.000 | +0.000 |
| 0.25 | 30.5 | 0.005 | 0.008 | -0.002 |
| 0.5 | 61.0 | 0.005 | 0.008 | -0.002 |
| 1 | 122.0 | 0.011 | 0.015 | -0.004 |
| 2 | 244.0 | 0.016 | 0.023 | -0.007 |
| 4 | 487.9 | 0.038 | 0.030 | +0.007 |
| 8 | 975.9 | 0.054 | 0.053 | +0.001 |
| 20 | 2439.7 | 0.156 | 0.152 | +0.004 |
| 40 | 4879.5 | 0.312 | 0.250 | +0.062 |
| 80 | 9759.0 | 0.570 | 0.508 | +0.062 |

## Commitment partition (image-ignoring)

| Bucket | n | rate |
|---|---|---|
| Never-diverged | 22 | 0.229 |
| Still-apart | 38 | 0.396 |
| Steered pool | 186 / 186 | |

Layer source: `partition_median_clamped`. Unsteered agrees with cache: 1.000.

## Artifacts

- `metrics/summary.json`
- `run.json`

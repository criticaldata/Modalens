# EXP-S35 — SLAKE grounded-case inventory (Adapted, #286)

MIMIC counterpart: #268 (mine train for rare grounded cases). **SLAKE does not
need mining**: the cross-image pool is already **90/186 = 48.4%
grounded** [95% CI 41.4%–55.4%].

## Matrix row (side-by-side with MIMIC)

| Field | SLAKE (this arm) | MIMIC (#268 context) |
|---|---|---|
| Pool | 186 image-decisive pairs | ~3199 test / large train mine |
| Grounded n | **90** | ~44 (1.38% of test) |
| Grounded rate | **0.4839** [0.4140, 0.5538] | ~0.0138 |
| Status | **Adapted — mining not required** | Mining required |

## Ignoring arm (`partition_commitment`)

| | n |
|---|---|
| Image-ignoring | 96 |
| Never-diverged | 22 (rate 0.229) |
| Still-apart | 38 |
| Reconverged | 36 |
| Median commitment (depth pop.) | L62 |

Grounded never-diverged rate is **0** by definition (a flip requires divergence).

## Spare budget — region-mask cohort

From `20260724T190220Z-slake-region-mask-bilateral-fix` (n=191):

| Slice | n | Grounded rate (flip) |
|---|---|---|
| Overall | 191 | **3.1%** [1.0%, 5.8%] |
| Singleton organs | 143 | 4.2% |
| Bilateralish (lung/brain) | 48 | 0.0% |

Organ-patch masking is a much weaker intervention than full image swap (3% vs 48% flip).

## Artifacts

- `metrics/summary.json` — counts, CIs, matrix_row, region-mask spare budget
- `run.json`

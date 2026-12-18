# SLAKE swap-severity dose-response — partitioned commitment (#180 / #232)

Re-run of `20260801T161500Z-slake-dose-response-seed0` after the layer-0
commitment trap fix (`partition_commitment` / never-diverged excluded). Same
store, same severity axes. Driver: `scripts/run_slake_dose_response.py`.

## Verdict

| Severity axis | Metric | Result | Notes |
|---|---|---|---|
| Pixel MSE (224²) | vs flip | ρ=0.115, p=0.115 | Still **weak / non-monotone** across quartiles |
| Meta location+modality mismatch | vs flip | ρ=0.186, p=0.0103 | **Positive, significant** (unchanged) |
| Pixel MSE | vs **P(diverged)\|ignoring** | ρ=**0.388**, p=**4.4e-5** | Strong: severity predicts *whether* trajectories diverge |
| Pixel MSE | vs **commitment depth \| diverged** | ρ=0.054, p=0.644, n=74 | **Null** once never-diverged are excluded |

Honest read: pixel distance is a noisy proxy for question-relevant visual
conflict on flip rate, but it **does** track divergence among image-ignoring
cases. Given divergence, commitment depth is late (~L59–62) and uncorrelated
with severity. Metadata mismatch still tracks flip better than raw MSE.

## Pixel-MSE quartiles (partitioned medians)

| Bucket | n | MSE range | Flip [95% CI] | Med. commit L (ignoring, diverged) | Never-div / ignoring |
|---|---|---|---|---|---|
| Q1 | 46 | 0.013–0.041 | 0.478 [0.33–0.63] | **62** | 14/24 |
| Q2 | 46 | 0.041–0.054 | 0.435 [0.28–0.59] | **59** | 2/26 |
| Q3 | 46 | 0.054–0.159 | 0.391 [0.26–0.54] | **62** | 4/28 |
| Q4 | 48 | 0.159–0.394 | 0.625 [0.48–0.75] | **62** | 2/18 |

Prior contaminated medians were 0 / 52.5 / 36 / 47.5 (layer-0 trap).

## Meta-conflict (location / modality mismatches)

| Bucket | n | Flip [95% CI] | Conc. acc | Med. commit L (ignoring, diverged) |
|---|---|---|---|---|
| meta_0 | 64 | 0.406 [0.30–0.53] | 0.641 | 62 |
| meta_1 | 70 | 0.429 [0.31–0.54] | 0.686 | 61 |
| meta_2 | 52 | 0.654 [0.52–0.79] | 0.827 | 62 |

## Artifacts

- Cluster run: `/data/PROJECTS/modalens/runs/20260802T135500Z-slake-dose-partition-fix/`
- `metrics/summary.json`

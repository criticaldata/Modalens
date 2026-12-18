# EXP-S37 — SLAKE condition_accuracy (Adapted, #288)

MIMIC counterpart: #270. Full-pool `condition_accuracy` from cached final-token logits
(`slake_full.npz`, n=186). Discordant arm scored against the SLAKE answer on the
**swapped** image (looked up from train/val/test JSON), not the concordant label.

Driver: `scripts/run_slake_exp_s37_condition_accuracy.py` (CPU-only via `brev exec`).

## Full pool (n=186)

| Arm | Accuracy [95% CI] |
|---|---|
| Concordant (vs gold) | **71.0%** [64.5%, 77.4%] |
| Discordant (vs discordant gold) | **71.0%** [64.5%, 77.4%] |

Image-ignoring rate: **51.6%** (90 grounded / 186 pool).

## Grounded vs ignoring

| Subset | n | Conc. acc | Disc. acc |
|---|---|---|---|
| Grounded (flip) | 90 | 0.933 | 0.933 |
| Image-ignoring | 96 | 0.500 | 0.500 |

On grounded flips both arms stay high (~93%); pool-level accuracy drops to ~71% because
ignoring cases sit at chance (0.50) against their respective labels.

## By content_type

| Category | n | Conc. | Disc. | Ign. rate |
|---|---|---|---|---|
| KG | 54 | 0.593 | 0.593 | 0.741 |
| Abnormality | 50 | 0.640 | 0.640 | 0.640 |
| Organ | 42 | 0.857 | 0.857 | 0.190 |
| Modality | 20 | 0.900 | 0.900 | 0.200 |
| Position | 10 | 0.700 | 0.700 | 0.600 |
| Plane | 8 | 0.750 | 0.750 | 0.500 |
| Color | 2 | 0.500 | 0.500 | 1.000 |

## By modality

| Modality | n | Conc. | Disc. | Ign. rate |
|---|---|---|---|---|
| CT | 105 | 0.705 | 0.686 | 0.533 |
| X-Ray | 50 | 0.660 | 0.720 | 0.540 |
| MRI | 31 | 0.806 | 0.774 | 0.419 |

## By body_part_location (top groups)

| Location | n | Conc. | Disc. | Ign. rate |
|---|---|---|---|---|
| Lung | 60 | 0.700 | 0.750 | 0.483 |
| Abdomen | 46 | 0.717 | 0.630 | 0.565 |
| Brain_Tissue | 27 | 0.815 | 0.704 | 0.407 |
| Neck | 16 | 0.500 | 0.875 | 0.625 |
| Brain_Face | 16 | 0.750 | 0.562 | 0.562 |
| Pelvic Cavity | 10 | 0.700 | 0.900 | 0.400 |

## Notes

- Adapted from MIMIC CheXpert actionability tiers → SLAKE content_type / location / modality.
- Partial grounded-only package kept at `results/slake/20260804T110000Z-slake-exp-s37-condition-accuracy-grounded/` (superseded).
- Cluster run: `/data/PROJECTS/modalens/runs/20260804T110500Z-slake-exp-s37-condition-accuracy/`.

## Artifacts

- `metrics/summary.json`
- `run.json`

> **Superseded** by `results/slake/20260804T110500Z-slake-exp-s37-condition-accuracy/` (full pool via `brev exec`).

# EXP-S37 — SLAKE condition_accuracy (Adapted, grounded subset, #288)

MIMIC counterpart: #270. **Partial package:** full-pool run needs the logit store
(brev logged out). This reports `condition_accuracy` on the **90 grounded (flip)
cases**, where concordant and discordant ground truths differ — the arm where the
metric is identified.

## Grounded subset (n=90)

| Arm | Accuracy [95% CI] |
|---|---|
| Concordant (vs gold) | **93.3%** [87.8%, 97.8%] |
| Discordant (vs discordant gold) | **93.3%** [87.8%, 97.8%] |

On this subset the model tracks the image: both conditions are usually correct
against their own labels (flip_tracks_gold in the audit).

## By flip-audit category

| Category | n | Conc. acc | Disc. acc |
|---|---|---|---|
| organ_presence | 26 | 0.923 | 0.923 |
| modality_plane | 20 | 1.000 | 1.000 |
| body_region | 12 | 1.000 | 1.000 |
| organ_function_paraphrase | 12 | 0.833 | 0.833 |
| pathology_finding | 10 | 0.800 | 0.800 |
| health_normality | 8 | 1.000 | 1.000 |
| system_membership | 2 | 1.000 | 1.000 |

## Full pool

Deferred until `brev login` + store access. Driver:
`scripts/run_slake_exp_s37_condition_accuracy.py`.

## Artifacts

- `metrics/summary.json`
- `run.json`

# EXP-S40 — SLAKE frozen-protocol replication (#291)

MIMIC counterpart: #273 / EXP-M67. **Adapted:** the committed store is the full
English image-decisive yield (186 / 93 groups), so there is no untouched
group-disjoint cohort. Same ceiling pattern as OmniMed #301: pre-registered
50/50 swap-group split (seed 0) of the already-cached pool; replication =
dev point inside the replication half’s bootstrap 95% CI.

| Statistic | Dev point | Replication CI | Role |
|---|---|---|---|
| Never-diverged rate | 0.130 | [0.053, 0.170] | **Informative** — replicates |
| Image-ignoring rate | 0.500 | [0.436, 0.628] | Independent but **at chance** (cannot fail) |
| Prediction flip rate | 0.500 | [0.372, 0.564] | **Derived** (= 1 − ignoring); not counted |
| Median commitment (diverged only) | 62 | [62, 62] | **Ceiling-saturated** / not-testable (#410) |

**Score: 1/1 informative check**, not 4/4. Split 92/94 cases (46/47 groups).

## Read

- Pool is exhausted: Adapted labeling is required.
- Flip is the complement of image-ignoring under logit-lens (no generation cache,
  unlike OmniMed #301); counting both double-counts one statistic.
- Commitment median of **62** (= `n_layers`) is pinned by the still-apart majority —
  same saturation MIMIC hit in #410; report as not-testable, not replicated.
- The one off-chance independent signal is never-diverged rate, and it replicates.

Driver: `scripts/run_slake_exp_s40_frozen_replication.py` (cache-only, no GPU).

## Artifacts

- `metrics/summary.json`
- `metrics/per_case.json`
- `run.json`

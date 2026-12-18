# EXP-M50 #161: real MIMIC abstention / AURC, 13 findings

Real forward-pass generation (`scripts/run_mimic_aurc.py`), not a cached-readout proxy: greedy
yes/no answers scored for correctness against `Case.answer`, K=8 temperature samples per case
for the semantic-entropy baseline, probe layer fixed to 20 (the paper's commitment layer, not
best-train-AUROC, which #214 showed lands on the embedding layer via leakage).

All 13 non-null CheXpert findings, 600 MIMIC-CXR test cases each, patient-grouped 70/30 probe
split, `google/medgemma-27b-it`. Pleural Other was previously run at n=150 only; this run
brings it to n=600 for parity with the other 12 (job 19505332, `mit_preemptable`, 1 h100).

## Headline (pooled, test-set-size-weighted across 13 findings)

| Method | AURC |
|---|---|
| max-softmax confidence | 0.2774 |
| 1 - confidence_deferral | 0.2774 |
| **probe (1 - P(image-ignoring))** | **0.3392** |
| random floor | 0.3673 |
| neg semantic entropy | 0.3604 |

**The probe does not beat the baselines pooled.** Max-softmax confidence wins outright, and
the probe is closer to the random floor than to max-softmax. This does not replicate the SLAKE
result (#214, PR merged): probe 0.123 vs random 0.169, max-softmax 0.269, where the probe wins
clearly.

## Per-finding breakdown: the probe wins on 2 of 13

| Finding | probe_beats_baselines |
|---|---|
| lung_lesion | **true** |
| pneumonia | **true** |
| all other 11 findings | false |

This is the number the pooled AURC hides. Averaging across findings makes a 2/13 win rate look
like a moderate loss instead of what it actually is: the probe loses on the large majority of
findings and wins on two.

## Why this is plausible, not just a negative result

MIMIC's image-ignoring rate runs 92 to 99.7% per finding (pooled ~95%), so the abstention task
is extremely imbalanced almost everywhere. Under that imbalance, max-softmax confidence and the
probe end up predicting nearly the same ranking on many findings, since both are dominated by
the same ~95% majority class; the probe's advantage on SLAKE (48% image-ignoring, much closer
to balanced) does not obviously transfer to a regime this skewed. `lung_lesion` (92.8%
image-ignoring) and `pneumonia` (94.8%) are not the least imbalanced findings in this set,
so imbalance alone does not explain which two findings the probe wins on; that is worth a
closer look before writing this up as "less imbalance helps the probe."

## Files

- `metrics/<finding>.json`, one per finding, raw driver output (all 13, all at n=600)
- `metrics/summary.json`, pooled via `scripts/summarize_mimic_aurc.py`, case-weighted by
  each finding's held-out probe-test count (`n_test`), plus the full per-finding table

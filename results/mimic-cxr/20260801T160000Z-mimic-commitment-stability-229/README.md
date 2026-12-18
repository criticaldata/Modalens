# EXP-M50 #229: MIMIC commitment-layer seed + subsample stability (clean pass)

The last of the four cross-dataset parity checks. SLAKE (#182), OmniMedVQA (#195), and
ProbMed (#223) each already had a stability run; MIMIC-CXR, the paper's primary spine, did
not, so its headline commitment layer was the only one quoted without a band.

13 CheXpert findings (No Finding excluded, it is the null class) x 3 bootstrap seeds = 39
runs, 3,199 MIMIC-CXR test cases each, MedGemma-27B logit-lens readouts, TV divergence,
convergence threshold 0.05, 200 resamples per run. CPU only: the commitment layer is computed
from the cached per-layer answer distributions, so no residuals, no GPU, no model load.

## Headline

| Quantity | Case-weighted | Range over findings | Worst subsample band | Worst across-seed spread |
|---|---|---|---|---|
| Median commitment layer (diverged cases) | 60.8 of 62 | 56 to 62 | 3.0 layers | 0 |
| Never-diverged fraction | 0.623 | 0.372 to 0.777 | 0.036 | 0.0025 |
| Image-ignoring rate | 0.952 | 0.914 to 0.992 | 0.019 | 0.0017 |

The paper's claim survives. It quotes a median commitment layer of 62 of 62 and a 61%
never-diverged fraction for the 27B model; the 13-finding case-weighted values are 60.8 and
62.3%, and the worst per-finding band on the commitment layer is 3 layers wide. Reseeding
moves the estimates about 11x less than resampling the cases does
(`worst_seed_spread_over_band_width` = 0.091), so the reported band is the dominant
uncertainty. No headline is sign-unstable.

The spread that matters is across findings, not across seeds. The never-diverged fraction
runs from 0.372 (Pleural Other) to 0.777 (Support Devices), so the commitment layer must
always be read next to it: 62 of 62 computed over 39% of cases and over 63% of cases are not
the same claim, even though both round to the same layer.

## The bug this run found, in the driver itself

`trajectory.commitment_layer` returns `0` for a case whose trajectories never diverge above
threshold. That `0` means "the image never mattered at any depth", not "the model committed
at layer 0 after considering it". The first version of the driver pooled those cases into the
median, and because ~62% of real MIMIC cases never diverge, the atelectasis headline came out
as **layer 0 instead of layer 62**, the exact reverse of the paper's late-commitment finding.

`scripts/summarize_per_finding.py` already documented this trap and partitions the population
three ways; the driver now matches that convention (never-diverged excluded and reported as
its own rate, diverged-but-still-apart mapped to `n_layers`, diverged-and-reconverged
contributing the median). `tests/test_commitment_stability.py` pins it, including the
minority-diverged asymmetry that makes the pooled and diverged-only medians disagree.

Second, smaller fix: the pooled verdict first tested `across-seed spread == 0`, which flagged
0.0025 of ordinary bootstrap Monte Carlo noise as irreproducibility. The meaningful test is
the spread relative to the sampling band already being reported, so the summarizer reports
that ratio and keeps the exact-zero check only for the full-sample observed value, which has
no RNG in it and therefore must not move at all.

## Files

- `metrics/commitstab_<finding>_test_tv_thr0.05_seed<0|1|2>.json`, 39 raw driver outputs
- `metrics/summary.json`, pooled per-finding and case-weighted, with both stability axes
- Driver: `scripts/commitment_stability.py`, pooling: `scripts/summarize_commitment_stability.py`
- Launcher: `slurm/20-commitment-stability.sh` (CPU partition, no `--gres`)

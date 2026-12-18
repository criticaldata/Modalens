# EXP-M54 #164: MIMIC shuffled-label probe null, banded across seeds (control 1)

The control itself is not new: `scripts/fit_probe.py` has run it since PR-01 and the paper
reports it. What the paper also reports is that the *balanced* null, the correction that makes
the control meaningful under a 94%-positive label, looks unstable. It "peaks at 0.56 on 27B
test, 0.69 on 27B validation, and 0.77 on the 4B model", so the supervised margin over it
"ranges from +0.34 down to +0.12". Those three readings differ in two ways at once (split and
model) and each is a single seed, so the spread could not be attributed to anything.

This run varies only the seed within a finding set, so the across-seed spread is a clean band,
and it runs two finding sets so widening can be separated from reseeding. 5 seeds x 2 sets = 10
runs, MedGemma-27B, MIMIC-CXR test, patient-grouped split (#87), threshold 0.05. CPU only, no
`--gres`: logistic probes on cached residuals, no model load.

## Headline

| Quantity | `paper` (4 findings, N=12,796) | `wide` (12 findings, N=38,388) |
|---|---|---|
| Real best-layer AUROC | 0.900 [0.892, 0.903] | 0.902 [0.902, 0.909] |
| Balanced null, raw | 0.306 [0.257, 0.721] | 0.577 [0.287, 0.756] |
| Balanced null, folded | 0.712 [0.694, 0.743] | 0.713 [0.577, 0.756] |
| Margin over balanced null | **+0.188** [0.160, 0.206] | **+0.192** [0.146, 0.332] |
| Passes at every seed | yes, 5/5 | yes, 5/5 |

The control passes, and it passes the strict way: every seed clears the 0.05 threshold, not just
the mean. But the headline result is a reframe of the paper's own explanation.

**The paper's 0.56/0.69/0.77 spread is largely a sign artifact, not instability of strength.**
The raw balanced null per seed on the `paper` set is 0.257, 0.721, 0.306, 0.702, 0.289: values
clustering at either ~0.29 or ~0.72, which are mirror images about 0.5. Folded, the same five
seeds read 0.743, 0.721, 0.694, 0.702, 0.712, a spread of 0.049 instead of 0.464. The seeds
agree almost exactly on how much a label-free probe can do; they disagree only on which
direction it does it in, and a permutation has no meaningful direction.

**Widening the finding set is not what moves the null.** Going from 4 findings to 12 shifts the
folded balanced null by 0.002, against a worst across-seed spread of 0.179
(`widening_dominated_by_seed_noise` = true). So the paper's spread should be attributed to seed
and split, not to how many findings were pooled.

Two caveats that belong next to those numbers. The best layer is *not* stable across seeds: it
alternates between 41 and 61 within both sets, so the "best layer" is really a plateau over the
late decoder rather than a single identified layer. And the elevated folded null (~0.71, well
above chance) is a real finding in its own right and unchanged by this run: the image-ignoring
label is partly written into the residual geometry, so even a shuffled-label probe ranks test
cases through the feature structure. The margin is what passes, not the null being at chance.

## The bug this run found, in the metric

`fit_probe.py` originally subtracted the raw balanced null AUROC from the real one. A permuted
probe scoring 0.287 was therefore credited as a 0.618 margin, better evidence than a null
sitting exactly at chance would have given. That is backwards: an anti-correlated null and a
0.713 null separate the classes equally well, and only the fold makes the metric monotone in
"how much can a label-free probe do". On the first real `wide` run the unfolded margin printed
+0.618 where the honest figure is +0.192, a 3x overstatement in our own favor.

`fit_probe.py` now folds with `np.maximum(x, 1-x)` before taking the margin, keeps the raw value
alongside so a below-chance null stays visible (`any_seed_null_below_chance` is true in both
sets), and `summarize_probe_null_bands.py` recomputes the fold from the raw value rather than
reading the field, so the two pre-fix runs summarize under the same single definition.

## The cost lesson

A first attempt at this run was cancelled after 25 minutes. One layer's probe fit is
memory-bandwidth-bound, not compute-bound: `LogisticProbe` standardizes into float64, so 500
epochs over an (18800, 5376) train matrix streams ~800 GB, measured at ~4 GB/s and ~190s per
layer. All 62 layers x 3 fits is ~10 hours per task, and extra cores do not help a
bandwidth-bound loop, so 10 tasks would have held two 180G nodes for days of shared-cluster time
to answer a question about three layers.

`--layers` was added instead, and the run fits only {20, 30, 34, 41, 61}: the layers the paper
quotes plus the null's spikes. That is a real scope limit, stated rather than hidden. The
per-layer curves here cover only those five layers and the best layer is picked among them, so
if some seed's true best layer lies outside the set this run understates the real AUROC, never
the null, which is the conservative direction for a control. `LAYERS=all` runs the full sweep.

## Files

- `metrics/nullbands_<set>_27b_test_L20-30-34-41-61_seed<0-4>.json`, 10 raw driver outputs
- `metrics/summary.json`, seed bands per finding set plus the widening-vs-reseeding comparison
- Driver: `scripts/fit_probe.py`, pooling: `scripts/summarize_probe_null_bands.py`
- Launcher: `slurm/21-probe-null-bands.sh` (CPU partition, no `--gres`)

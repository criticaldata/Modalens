# MIMIC commitment depth across GL-03 lens convergence (#243 / #91)

Does the MIMIC commitment depth depend on how long the tuned lens trained, and which
checkpoint do the lane's existing numbers actually use?

## Which lens the lane uses, which nothing recorded

`mimic_tunedlens_test.npz` carries no lens checkpoint field. Re-caching under `steps_16000`
reproduces it **bitwise** across all 3199 x 62 x 2 values, four weeks later. A two-case probe
under `steps_4000` and `steps_16000` gives different logits (mean 1.23, max 4.09), so the match
identifies the checkpoint rather than showing the lens is inert.

**The lane is already on the converged end of the ladder.** That was not known before this run.

## The convergence comparison

| lens | val KL | median depth | cases resolving a depth | r vs logit lens |
|---|---|---|---|---|
| `steps_4000` | 176.4 | 61.0 | 738 / 3199 | -0.0420 |
| `steps_16000` (= incumbent) | 141.7 | 61.0 | **1000 / 3199** | **-0.1549** |

Depth agreement between the two rungs, on the 527 cases both resolve: **r = 0.5316**, mean shift
**1.911 layers**, only **69.1%** identical.

## Read

Two questions, and they have different answers. The pre-registered rule collapsed them into one,
which would have called this "stable"; the split is stated in the driver rather than decided after
seeing the numbers.

**#91's conclusion survives.** The two readouts disagree at every rung (r is negative and near
zero under both), so the instrument disagreement is a property of the readouts, not of training
length. The spread in r is 0.1129 against the 0.15 line fixed in advance.

**The depths themselves are not stable.** The converged lens resolves a depth for 262 more cases,
a 35% increase, and among cases both resolve, 31% land on a different layer with a mean shift of
1.9 layers. So the same cohort yields materially different commitment layers depending on the
checkpoint, even where the conclusion drawn from them holds.

**Consequence:** any number quoting a commitment depth has to name its lens checkpoint. No store
currently does, which is why identifying this one took a bitwise re-cache rather than a field read.

## Not established here

Val KL was still falling at 16k, so no rung meets criterion (1) of #50, a visible plateau.
Criterion (2), VQA-RAD non-inferiority, is a different lane and is out of scope. `steps_8000` was
cancelled mid-run to cut filesystem contention, so the ladder is 4k and 16k rather than all three.

Drivers: `scripts/compare_lens_convergence_243.py`, launched by
`slurm/64-analyze-lens-convergence-243.sh`. Caching: `slurm/63-cache-mimic-converged-lens-243.sh`.
Sensitivity probe: `slurm/65-lens-sensitivity-probe-243.sh`.

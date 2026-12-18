# EXP-M50 #160: real MIMIC steering intervention (clean negative)

Real forward-hook intervention (`scripts/run_mimic_steering.py`), not a cached-residual
reprojection: the difference-of-means "look at the image" direction is injected into a live
MedGemma-27B forward pass via `register_forward_hook`, so the measured flip is on the model's
actual output logits.

4 findings (Atelectasis, Cardiomegaly, Pleural Effusion, Support Devices), 150 MIMIC-CXR test
cases each (572 image-ignoring cases pooled, 347 already-correct cases for degradation), layer
20 (the probe's commitment layer), scales 0/500/1500/3000/6000 (calibrated against the real
residual norm at that layer, ~12,300; a naive unit-magnitude scale of a few units is three
orders of magnitude too small to move the decision at all).

## Headline (pooled, scale 6000)

| Condition | Flip rate | Degradation rate |
|---|---|---|
| Targeted (layer 20 only) | 0.458 (baseline 0.463) | 0.421 |
| Global (every layer) | 0.481 (baseline 0.463) | 0.576 |
| Random direction (CT-01 null) | 0.449 (baseline 0.463) | 0.334 |

Neither targeted nor global steering raises the flip rate above baseline at any scale tested.
Both raise the degradation rate (breaking previously-correct answers), and both do so more than
the magnitude-matched random-direction null, so the effect is direction-specific but the
specific effect is damage, not repair. Support Devices shows zero effect from targeted steering
at any scale tested; Pleural Effusion and Cardiomegaly degrade sharply by scale 6000. This is a
pre-registered acceptable outcome (`CONTRIBUTING.md` SS9): a null result on steering is reported
as a null.

## Two real bugs found and fixed while building this driver

1. `sbatch --export=...,SCALES="0,2,4,6,8"` gets comma-split by SLURM's own `--export` parser
   (not bash's), so only `SCALES=0` ever reached the job. Switched the delimiter to `:`.
2. The answer-token position (last valid token in the prompt) was computed once from the first
   case and reused for every case; sequence length varies per case and per condition, causing
   an `IndexError` for shorter sequences. Fixed to recompute per forward call.

## Files

- `metrics/atelectasis.json`, `metrics/cardiomegaly.json`, `metrics/pleural_effusion.json`,
  `metrics/support_devices.json`: per-finding raw results (targeted/global/random_null x scale).
- `metrics/summary.json`: pooled across all 4 findings.

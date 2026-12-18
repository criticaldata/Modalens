# EXP-M50 #160: real MIMIC steering intervention, 12 findings (clean negative)

Real forward-hook intervention (`scripts/run_mimic_steering.py`), not a cached-residual
reprojection: the difference-of-means "look at the image" direction is injected into a live
MedGemma-27B forward pass via `register_forward_hook`, so the measured flip is on the model's
actual output logits.

Supersedes `20260728T173100Z-mimic-steering-L20-4findings`, which covered 4 findings. This run
covers 12 of the 13 CheXpert findings (all but Pleural Other, whose residual cache is still in
progress; No Finding is excluded because it is the null class): 150 MIMIC-CXR test cases each,
1,721 image-ignoring cases pooled, 1,209 already-correct cases for degradation, layer 20 (the
probe's commitment layer), scales 0/500/1500/3000/6000 (calibrated against the real residual
norm at that layer, ~12,300).

## Headline (pooled over 12 findings, case-weighted, scale 6000)

| Condition | Flip rate | Degradation rate |
|---|---|---|
| Targeted (layer 20 only) | 0.486 (baseline 0.485) | 0.167 |
| Global (every layer) | 0.475 (baseline 0.485) | 0.614 |
| Random direction (CT-01 null) | 0.477 (baseline 0.485) | 0.328 |

The negative holds and is stronger than on 4 findings: no condition moves the flip rate more
than 1 point off the 0.485 baseline at any scale tested, and global steering and the random null
both move it slightly *down*. Adding the direction at the commitment layer does not convert
image-ignoring answers into grounded ones.

## Correction: widening to 12 findings reverses a 4-finding claim

The 4-finding record concluded that targeted steering degraded *more* than the magnitude-matched
random direction (0.421 vs 0.334), and read that as evidence the damage was direction-specific
rather than generic perturbation. **Pooled over 12 findings that ordering reverses**: targeted
degradation is 0.167, roughly half the random null's 0.328. The real direction is therefore
gentler than a random vector of the same norm, which is consistent with the difference-of-means
direction lying in a subspace the model is comparatively insensitive to.

The earlier ordering was an artifact of which findings landed in the first batch. Targeted
degradation at scale 6000 is extremely heterogeneous, from 0.000 (Lung Opacity, Support Devices)
to 0.658 (Pleural Effusion), and three of the original four sit at the high end. Effect
*orderings* read off a handful of findings should not be trusted without the full label set.

## Two real bugs found and fixed while building this driver

Carried over from the 4-finding record, both still relevant to anyone reusing the driver:

1. `sbatch --export=...,SCALES="0,2,4,6,8"` gets comma-split by SLURM's own `--export` parser
   (not bash's), so only `SCALES=0` ever reached the job. Switched the delimiter to `:`.
2. The answer-token position (last valid token in the prompt) was computed once from the first
   case and reused for every case; sequence length varies per case and per condition, causing
   an `IndexError` for shorter sequences. Fixed to recompute per forward call.

## Two more found on this pass (both needed for the #94 per-layer sweep)

3. Scales were interpreted in absolute units only. The mean residual norm runs from ~799 at
   layer 0 to ~65,715 at layer 41, an 82x spread, so one fixed absolute sweep is a large
   perturbation early and a negligible one late. Comparing intervention layers under it would
   confound layer with perturbation strength. Added `--scales-relative`, which treats the
   scales as fractions of the measured mean residual norm at the intervention layer.
4. Computing that norm on the cached store overflows. The store is float16 and the sum of 5,376
   squared late-layer components exceeds fp16's ~65k ceiling, so `np.linalg.norm` returns
   `inf` and every relative scale would silently have become `inf`. Fixed with a float32 cast.

## Files

- `metrics/<finding>.json`, one per finding, raw driver output (all 12)
- `metrics/summary.json`, pooled case-weighted curves across all three conditions and scales

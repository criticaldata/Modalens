# SLAKE region-mask bilateral fix — real cache (#132 / PR #205)

Re-cache of the full English `contain <organ>?` yes region-mask pool after
union-all masking, plus a pixel-level old-vs-new demo on images that actually
have both left and right organ labels.

## Model cache (191 pairs, logit lens)

| Slice | n | Flip rate (95% CI) | Conc. acc |
|---|---|---|---|
| Overall | 191 | **3.1%** [1.0, 5.8] | 95.8% |
| Singleton organs | 143 | 4.2% [1.4, 7.7] | 94.4% |
| Lung / brain (“bilateralish” questions) | 48 | 0% | 100% |
| Liver only | 108 | 4.6% [0.9, 9.3] | 97.2% |

Region-mask flips are rare vs the cross-image SLAKE pool (48% flip) — expected:
masking a small organ patch is a weaker intervention than swapping the whole image.

## Does the bilateral code change move these headline numbers?

**Not on this pool.** Of 18 `contain lung?` pairs, **all 18** only have
`Lung Cancer` in `mask.png` — none have both `Left Lung` and `Right Lung`.
So break-on-first vs union-all is a no-op for the current analysis set’s lung
cases. No kidney `contain` pairs entered the yes-pool at all.

The fix still matters for causal correctness whenever L+R labels co-occur
(214 images have both lungs; 218 both kidneys in the raw SLAKE imgs/).

## Pixel evidence (real images with both sides)

Old = break on first matching label. New = union all matching labels.

| Image | Region | Old mean (in-mask) | New mean |
|---|---|---|---|
| xmlab120 | Left Lung | ~4 (masked) | ~0.7 |
| xmlab120 | Right Lung | **~223 (still visible)** | **~0.6** |
| xmlab0 | Left Kidney | ~1 (masked) | ~0.3 |
| xmlab0 | Right Kidney | **~118 (still visible)** | **~0.4** |

Old code left the contralateral organ lit; new code blacks both.

## Artifacts (cluster)

- Pairs + npz: `/data/PROJECTS/modalens/runs/20260724T190220Z-slake-region-mask-bilateral-fix/`
- `slake_region_mask.npz` sha256 `f872d6d8e531e0b0b391a55688949436c87a1e987ff2845ed8cb6690ad1f1c23`

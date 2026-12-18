# SLAKE blank-image ablation (#181)

Shared sentinel with MIMIC EXP-M25: for each of the 186 SLAKE pairs, compare the
final answer on the real concordant image vs a fixed grey blank (question unchanged).
Agreement ⇒ answer available from text alone (pure text-prior rate).

## Headline

| Metric | Point | 95% CI (10k boot) |
|---|---|---|
| Pure text-prior rate (agree) | **55.4%** (103/186) | 48.4–62.4% |
| Disagree (image needed) | **44.6%** (83/186) | — |

## Read

On about half of this pool, blanking the image does not change MedGemma’s yes/no
answer — a non-trivial text prior. The other half disagrees, so the image is doing
work somewhere. Complementary to the cross-image swap (#179): swap tests *which*
image; blank tests *whether any* real image is present.

## Artifacts (cluster)

- Full per-case JSON: `.../20260728T083140Z-slake-blank-image-seed0/summary.json`  
  (sha256 `2d4f32ebfb3903ce658cdf936c374296e8179e084cad8c0a24511341853d2680`)

# EXP-S34 — SLAKE attention knockout to image tokens (#285)

MIMIC counterpart: #267 / EXP-M61. Text→image attention knockout (eager mask,
`out.logits` readout).

## Primary result — all-layer knockout

| Control / metric | Value |
|---|---|
| No-op identical-logit rate | **100%** (instrument OK) |
| **All-layer image flip** | **36.6%** [29.6%, 43.5%] |
| Accuracy under all-layer knockout | **50.0%** (chance; from 70.4% unsteered) |
| Cache agreement (baseline) | 98.4% (3/186 disagree) |

Masking text→image attention at every layer moves answers on ~37% of cases and
collapses accuracy to chance. The noop path is bit-identical. That is the arm.

## Per-layer sweep — scoped, not a depth claim

Stride-4 from 0 (`0:62:4`) landed **only on `sliding_attention` layers**. Gemma-3
full-attention sits at 5 mod 6 (including NLA anchor **L41**); none were tested.
The non-image “random” arm also cannot count-match: image tokens are ~92% of the
sequence, so it masks ~16–26 text keys against 256 image keys. Under that
asymmetry, `peak_minus_random` is withdrawn as evidence of image-specificity.
Mid-depth, the text knockout out-flips the image arm (L32 random 7.5% vs L0
image peak 4.3%).

Single-layer “distributed / not concentrated” language is dropped pending a
full-attention grid (e.g. `5:62:6`) and a matched control (shuffled image-token
keys).

Driver: `scripts/run_slake_exp_s34_attention_knockout.py`.

## Artifacts

- `metrics/summary.json`
- `metrics/per_case.json`
- `run.json`

# EXP-S31 — SLAKE steering positive control (#282)

> **SUPERSEDED.** Readout used `head(norm(hidden_states[-1]))` (Gemma3 double-norm, #388/#390).
> Superseded by `results/slake/20260807T120500Z-slake-exp-s31-steering-positive-logits/`.

MIMIC counterpart: #264 / EXP-M58. Three real forward-hook arms on MedGemma-27B at
partitioned steer layer **L61**, norm-relative to **median** residual L2
(122.0). Protocol grid: `[0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]`.

Driver: `scripts/run_slake_exp_s31_steering_positive_control.py` (`brev exec`).

## Headline

| Arm | Best flip | Best degrad | Best rel × |
|---|---|---|---|
| Answer-axis DOM (anti-pred) | **5.9%** [2.7%, 9.7%] | 7.8% | 8× |
| Probe direction (±) | **0.0%** | 0.0% | 0× |
| Directional ablation (answer-axis) | **89.8%** [85.5%, 94.1%] | **89.1%** | 8× |

**Ceiling (≥20% answer-axis flip): FAIL at ≤8×.** Same underpowered regime #213 hit before
escalating to 40–80×. Ablation moves answers hard but degradation tracks flip (~89%) —
collapse, not a selective effect.

`injection_path`: `broken_or_underpowered` until a hi-scale (20–80×) answer-axis follow-up
fires, or we close as injection-path broken and retract prior steering nulls.

## Commitment partition (image-ignoring)

| Bucket | n | rate |
|---|---|---|
| Never-diverged | 22 | 0.229 |
| Still-apart | 38 | 0.396 |
| Steered pool | 186 / 186 | |

Layer source: `partition_median_clamped` (L61 is the only finite late-layer residual row in the fp16 store).

## Answer-axis grid

| Rel × | Abs ‖Δ‖ | Flip | Degrad |
|---|---|---|---|
| 0 | 0.0 | 0.000 | 0.000 |
| 0.25 | 30.5 | 0.000 | 0.000 |
| 0.5 | 61.0 | 0.000 | 0.000 |
| 1 | 122.0 | 0.005 | 0.008 |
| 2 | 244.0 | 0.011 | 0.016 |
| 4 | 487.9 | 0.043 | 0.055 |
| 8 | 975.9 | 0.059 | 0.078 |

## Notes

- Unsteered agrees with cached argmax: 0.753.
- Probe ± both flat at ≤8×.
- Hi-scale escalation queued when a GPU frees.

## Artifacts

- `metrics/summary.json`
- `run.json`

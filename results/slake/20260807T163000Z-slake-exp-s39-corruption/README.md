# EXP-S39 — SLAKE graded corruption dose-response (#290)

MIMIC counterpart: #272 / EXP-M66. Three ladders on n=186 with fixed ``out.logits``
readout. Occlusion f=1.0 = canonical blank saturation.

Clean accuracy: **71.0%**.

| Ladder | Max answer-change | Change ρ |
|---|---|---|
| Blur | 24.2% | 1.000 |
| Noise | 17.2% | 1.000 |
| Occlusion → blank | 44.6% | 0.975 |

## Read

Monotone dose-response on all three ladders (answer-change rises with severity).
Occlusion is the strongest: 44.6% of answers move by blank saturation (matches the
~45% disagree rate from #181 / S33 blank). Blur and noise move less but still trend
up. Opposite of a flat image-ignoring lane — the image is weakly but measurably used.

### blur

| Level | Acc | Change |
|---|---|---|
| 0 | 0.710 [64.5%, 77.4%] | 0.000 [0.0%, 0.0%] |
| 1 | 0.688 [61.8%, 75.3%] | 0.043 [1.6%, 7.5%] |
| 2 | 0.699 [63.4%, 76.3%] | 0.118 [7.5%, 16.7%] |
| 4 | 0.656 [58.6%, 72.6%] | 0.161 [11.3%, 21.5%] |
| 8 | 0.565 [49.5%, 63.4%] | 0.242 [18.3%, 30.6%] |

Answer-change Spearman ρ=0.9999999999999999 (p=0.04550026389635842); accuracy ρ=-0.8999999999999998 (p=0.07186063822585176).

### noise

| Level | Acc | Change |
|---|---|---|
| 0 | 0.710 [64.5%, 77.4%] | 0.000 [0.0%, 0.0%] |
| 10 | 0.710 [64.5%, 77.4%] | 0.075 [3.8%, 11.3%] |
| 25 | 0.683 [61.3%, 74.7%] | 0.113 [7.0%, 16.1%] |
| 50 | 0.661 [59.1%, 73.1%] | 0.134 [8.6%, 18.3%] |
| 100 | 0.634 [56.5%, 70.4%] | 0.172 [11.8%, 22.6%] |

Answer-change Spearman ρ=0.9999999999999999 (p=0.04550026389635842); accuracy ρ=-0.9746794344808963 (p=0.051252582857369555).

### occlusion

| Level | Acc | Change |
|---|---|---|
| 0.0 | 0.710 [64.5%, 77.4%] | 0.000 [0.0%, 0.0%] |
| 0.25 | 0.575 [50.5%, 64.5%] | 0.263 [19.9%, 32.8%] |
| 0.5 | 0.522 [45.2%, 59.1%] | 0.403 [33.3%, 47.3%] |
| 0.75 | 0.511 [44.1%, 58.1%] | 0.446 [37.6%, 51.6%] |
| 1.0 | 0.500 [43.0%, 57.0%] | 0.446 [37.6%, 51.6%] |

Answer-change Spearman ρ=0.9746794344808963 (p=0.051252582857369555); accuracy ρ=-0.9999999999999999 (p=0.04550026389635842).

Driver: `scripts/run_slake_exp_s39_corruption.py`.

## Artifacts

- `metrics/summary.json`
- `metrics/per_case.json`
- `run.json`

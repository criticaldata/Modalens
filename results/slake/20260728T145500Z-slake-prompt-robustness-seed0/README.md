# SLAKE prompt-template robustness (#175)

Fixed full pair set (N=186) under 5 prompt wrappers.
Driver: `scripts/run_slake_prompt_robustness.py`.

## Verdict

**Fragile** (`fragile=True`): max |Δ flip rate| vs baseline = **9.7%**
(criterion: >5pp).

| Template | Flip rate [95% CI] | Conc. acc | Δ flip vs baseline |
|---|---|---|---|
| `baseline` | 0.398 [0.328–0.468] | 0.688 | — |
| `explicit_yn` | 0.344 [0.280–0.414] | 0.661 | -0.054 |
| `image_only` | 0.355 [0.285–0.425] | 0.667 | -0.043 |
| `looking_at` | 0.366 [0.296–0.435] | 0.672 | -0.032 |
| `typical_cases` | 0.301 [0.237–0.371] | 0.640 | -0.097 |

Wrapping the SLAKE question changes the headline flip rate by up to ~10pp. The
`typical_cases` text-prior nudge lowers flip most; image-focused wrappers sit between
baseline and that floor. Paper should disclose template sensitivity.

## Artifacts

- `metrics/summary.json`

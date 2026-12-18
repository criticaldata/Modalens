# SLAKE stability re-run under the #241 sentinel fix

Same store, same args, same seed as `20260728T122000Z-slake-stability-seed0`; the only change
is the commitment convention: never-diverged layer-0 sentinels leave both arms of every
commitment statistic, still-apart cases enter at n_layers, mirroring `analyze_commitment`.

| metric | contaminated | corrected |
|---|---|---|
| median commitment layer (ignoring) | 35.0 | 62.0 |
| median gap ignoring - grounded | -27.0 | 0.0 [-1.0, 0.0] |
| EV-01 Mann-Whitney z | -8.68 | -7.42 [-8.60, -6.26] |
| EV-01 p_less | ~0 | 7.1e-14 |
| flip rate | unchanged | unchanged |
| best-layer probe AUROC | unchanged band | 0.864 [0.721, 0.966] |

## Read

The median-gap headline was the sentinels. With the zeros out of the ignoring arm the median
gap is 0 and both medians sit at the still-apart ceiling, so any earlier-commitment claim on
SLAKE now rests on the EV-01 rank test alone, which does survive with a stable sign. The flip
rate and probe results never depended on the commitment convention and are unchanged.

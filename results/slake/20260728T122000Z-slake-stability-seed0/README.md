# SLAKE commitment / probe stability (#182)

Seed + subsample variance bands via `modalens.stats.resample_stability` on the
full-pool logit store (`20260724T094047Z-slake-full-logit-seed0`, N=186).
Driver: `scripts/run_slake_stability.py`.

## Verdict

**No sign-unstable headlines** (`any_sign_unstable=false`). Flip rate, EV-01
direction, and probe AUROC keep their sign across resamples.

| Headline | Median | 95% band | Sign-stable |
|---|---|---|---|
| Flip rate | 0.489 | 0.409–0.549 | yes |
| Median commitment (ignoring) | 35.0 | 9.8–59.0 | yes |
| Median gap ignoring−grounded | -27.0 | -42.5–-9.3 | yes |
| EV-01 Mann–Whitney z | -8.688 | -9.796–-7.763 | yes |
| Best-layer probe AUROC | 0.864 | 0.721–0.966 | yes |

## Full-pool point estimates

- Flip rate: **48.4%**
- Median commitment (ignoring, n=58): **35.0**
- Median gap ignoring−grounded: **-27.0** (negative = ignoring earlier)
- EV-01: z=-8.676, p_less=0.00e+00

## Notes

- Commitment gap uses `n_layers` as the sentinel for never-committed grounded cases
  (image still matters at the last layer), matching `analyze_commitment.py`.
- Probe band: 50 bootstrap resamples × study-grouped split ×
  100-epoch layer probes (AUROC on held-out studies).
- Commitment median among ignoring has a **wide** band ([9.8, 59]) — the point estimate
  is unstable even though the sign is not; do not over-read a single commitment-layer number.

## Artifacts

- `metrics/summary.json`
- Source NPZ sha256 in `run.json`

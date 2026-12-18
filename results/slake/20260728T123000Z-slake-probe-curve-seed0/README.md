# SLAKE probe architecture + learning curve (#183)

Apples-to-apples with MIMIC EXP-M38 (#93). Source: full-pool logit residuals
`20260724T094047Z-slake-full-logit-seed0` (N=186). Driver:
`scripts/run_slake_probe_curve.py` (+ `MLPProbe` in `modalens.probe`).

## Verdict

1. **Linear ≈ MLP** (gap +0.006 AUROC) → image-ignoring signal is
   largely **linearly decodable**; difference-of-means steering remains a plausible lever.
2. **Still data-hungry** — best-layer AUROC climbs from ~0.65 at 15% of train studies to
   **0.906** at full train (gain mid→full +0.130).

Linear matches MLP within 0.03 AUROC: signal is largely linearly decodable; difference-of-means steering is a plausible intervention.

## Architecture sweep (fixed study-held-out test, n=56)

| Config | Best layer | AUROC | Balanced acc |
|---|---|---|---|
| linear_l2_1e-4 | L14 | 0.906 | 0.893 |
| linear_l2_1e-3 | L14 | 0.906 | 0.893 |
| linear_l2_1e-2 | L14 | 0.907 | 0.893 |
| linear_l2_1e-1 | L14 | 0.899 | 0.893 |
| mlp_h64_l2_1e-3 | L10 | 0.912 | 0.893 |
| mlp_h128_l2_1e-3 | L14 | 0.911 | 0.893 |

## Learning curve (linear L2=1e-3 @ L14, 10 seeds)

| Train fraction | Median n_train | AUROC median [5–95%] |
|---|---|---|
| 0.15 | 20 | 0.653 [0.565–0.723] |
| 0.25 | 32 | 0.677 [0.579–0.721] |
| 0.40 | 52 | 0.710 [0.653–0.752] |
| 0.60 | 78 | 0.776 [0.696–0.821] |
| 0.80 | 104 | 0.812 [0.772–0.881] |
| 1.00 | 130 | 0.906 [0.906–0.906] |

## Artifacts

- `metrics/summary.json` — full per-layer curves per architecture + learning-curve points
- Source NPZ sha256 in `run.json`

# VQA-RAD steering positive control (#264, corrected readout): answer-axis DOM ceiling, probe-direction arm, random null at layer 40

Supersedes `20260804T184715Z-vqarad-steering-poscontrol-264-seed0`, which ran on the double-normed final readout (#382/#388). Driver: `scripts/vqarad_steering_poscontrol.py` at `dba9de0a` (fixed in this commit; byte-identical to the executed copy). Model `google/medgemma-27b-it @ 2d3e00ea`, greedy, seed 0, full 52-pair pool, GPU 5 on `mit-critical-data-1`.

| direction | max flip (old) | max flip (corrected) |
|---|---|---|
| answer-axis DOM | 0.5000 | 0.5000 |
| probe direction | 0.3269 | 0.1923 |
| random (null)   | 0.3462 | 0.1154 |

The ceiling survives: the answer axis still flips half the pool at scale 2x+. What changes is the null — the old record's random direction 'flipping' a third of answers was largely readout noise; corrected, random moves 0.1154 at the top scale and the probe direction sits at 0.1923, only ~8pp above its null. The old 'probe direction comparable to random' verdict stands, now on a null that actually behaves like one.

Per-case detail is recorded for one steered cell by the driver (its committed form); the full grid lives in summary.json.

CIs are seed-0 percentile bootstrap (`modalens.stats.bootstrap_ci`) over the committed `per_case.json`; every headline scalar in `run.json` carries its bounds as `*_ci95_low/high`.

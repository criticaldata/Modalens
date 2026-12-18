# VQA-RAD graded corruption dose-response (#272, corrected readout): blur / noise / occlusion ladders

Supersedes `20260804T184546Z-vqarad-corruption-272-seed0`, which ran on the double-normed final readout (#382/#388). Driver: `scripts/vqarad_corruption.py` at `dba9de0a` (fixed in this commit; byte-identical to the executed copy). Model `google/medgemma-27b-it @ 2d3e00ea`, greedy, seed 0, full 52-pair pool, GPU 5 on `mit-critical-data-1`.

| ladder | saturated change (old) | saturated change (corrected) |
|---|---|---|
| blur@8 | 0.1346 | 0.2885 |
| noise@100 | 0.1154 | 0.3462 |
| occlusion@1.0 | 0.1538 | 0.3846 [0.25, 0.5192] |

Clean accuracy 0.6538 -> 0.7308. The corrected ladders show a real dose-response — fully occluding the image now moves ~38% of answers, in line with the lane's 0.6154 image-swap flip rate, where the superseded record read ~15% and looked closer to the OmniMedVQA flat curve than this lane actually is.

CIs are seed-0 percentile bootstrap (`modalens.stats.bootstrap_ci`) over the committed `per_case.json`; every headline scalar in `run.json` carries its bounds as `*_ci95_low/high`.

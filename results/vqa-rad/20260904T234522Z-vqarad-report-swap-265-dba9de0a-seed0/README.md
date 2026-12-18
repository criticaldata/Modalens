# VQA-RAD text-side perturbation symmetry (#265, adapted as question-swap, corrected readout)

Supersedes `20260804T184406Z-vqarad-report-swap-265-seed0`, which ran on the double-normed final readout (#382/#388). Driver: `scripts/vqarad_report_swap.py` at `dba9de0a` (fixed in this commit; byte-identical to the executed copy). Model `google/medgemma-27b-it @ 2d3e00ea`, greedy, seed 0, full 52-pair pool, GPU 5 on `mit-critical-data-1`.

Question-swap moves 0.2692 [0.1538, 0.3846] of answers against an image-swap flip of 0.6154 on the same 52 cases — the image side moves ~2.3x more, so this lane reads image-anchored, not symmetric.

The superseded record compared 0.1731 against an image-swap anchor of 0.3077 that the double-norm had halved (the verified cache value is 0.6154), which made the two sides look comparable. Both numbers move under the corrected readout and the asymmetry direction is now clear.

CIs are seed-0 percentile bootstrap (`modalens.stats.bootstrap_ci`) over the committed `per_case.json`; every headline scalar in `run.json` carries its bounds as `*_ci95_low/high`.

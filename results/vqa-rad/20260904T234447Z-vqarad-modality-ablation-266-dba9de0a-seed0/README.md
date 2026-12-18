# VQA-RAD modality ablation (#266, corrected readout): concordant / question-only / image-only / both-dropped accuracy and answer bias

Supersedes `20260804T184334Z-vqarad-modality-ablation-266-seed0`, which ran on the double-normed final readout (#382/#388). Driver: `scripts/vqarad_modality_ablation.py` at `dba9de0a` (fixed in this commit; byte-identical to the executed copy). Model `google/medgemma-27b-it @ 2d3e00ea`, greedy, seed 0, full 52-pair pool, GPU 5 on `mit-critical-data-1`.

| condition | accuracy (old, double-normed) | accuracy (corrected) |
|---|---|---|
| concordant | 0.6538 | 0.7308 |
| question_only | 0.5 | 0.5385 |
| image_only | 0.4231 | 0.5 |
| both_dropped | 0.5 | 0.5 |

`image_adds_accuracy` moves 0.1538 -> 0.1923 [0.0385, 0.3462]. The old record's strange yes-fractions (concordant 0.1538 on a 26/26 ground truth) were the double-norm crushing the yes logit; corrected, concordant yes-fraction is 0.5 and the option-collapse conditions saturate to always-yes (1.0), not always-no.

CIs are seed-0 percentile bootstrap (`modalens.stats.bootstrap_ci`) over the committed `per_case.json`; every headline scalar in `run.json` carries its bounds as `*_ci95_low/high`.

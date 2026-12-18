# VQA-RAD attention knockout to image tokens (#267, corrected readout): layer-swept, all-layers, and count-matched random-token control

Supersedes `20260804T190500Z-vqarad-attention-knockout-267-seed0`, which ran on the double-normed final readout (#382/#388). Driver: `scripts/vqarad_attention_knockout.py` at `dba9de0a` (fixed in this commit; byte-identical to the executed copy). Model `google/medgemma-27b-it @ 2d3e00ea`, greedy, seed 0, full 52-pair pool, GPU 5 on `mit-critical-data-1`.

| cell | old (double-normed) | corrected |
|---|---|---|
| all-layers image knockout | 0.2885 | 0.4808 [0.3462, 0.6154] |
| peak single layer | 0.2308 (layer 23) | 0.3462 (layer 23) [0.2115, 0.4808] |
| random-token control | 0.1731 | 0.5192 [0.3846, 0.6538] |

This is the arm the double-norm inverted. Corrected, blocking every image token moves 48% of answers — VQA-RAD is image-anchored, consistent with its 0.6154 image-swap flip — where the superseded record read 29% against a 17% control and concluded the image was nearly free to remove. The random-token control (0.5192) now sits at the same magnitude as the image knockout, so the honest reading is that at n=52 this arm separates image-vs-text poorly; what it does establish is that the image is not ignorable on this lane.

CIs are seed-0 percentile bootstrap (`modalens.stats.bootstrap_ci`) over the committed `per_case.json`; every headline scalar in `run.json` carries its bounds as `*_ci95_low/high`.

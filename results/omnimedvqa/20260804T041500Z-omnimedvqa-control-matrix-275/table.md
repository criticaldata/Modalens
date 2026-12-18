# OmniMedVQA control matrix (#275) — n=427 (hard ceiling: the whole admissible release, #296)

MedGemma-27B-it @ 2d3e00ea, logit-lens over the 4-way MCQ letters, seed 0. Chance is 0.25, so rates carry a chance-adjusted reading rather than being compared to zero. Every run cell carries a bootstrap 95% CI. Rows map to the MIMIC control arms #264-#273.

| Arm | MIMIC | Metric | Value [95% CI] | n | Status |
|---|---|---|---|---|---|
| base: concordant accuracy | - | vs own ground truth (chance 0.25) | 0.578 [0.532, 0.625] | 427 | run |
| base: image-ignoring rate | - | readout image-ignoring | 0.9227 | 427 | run (text-dominant regime) |
| #264 steering positive control | #264 | answer-axis flip @scale4.0/L45 (magnitude-matched random null 0.83) | 0.185 [0.150, 0.222] | 427 | run — CONTROL FAILS: the random null flips MORE than the answer axis, i.e. disruption not steering, so no ceiling is established |
| #265 text-side symmetry | #265 | question-swap / option-swap answer-change vs image-swap flip 0.0773; paired text-minus-image 0.1546 [0.1124, 0.1991] | 0.232 [0.192, 0.272] / 0.044 [0.026, 0.066] | 427 | adapted (no report exists; question + option-set swap) — text moves answers 3x more than the image |
| #266 modality ablation | #266 | image adds accuracy (concordant - text-only), paired | 0.042 [0.012, 0.073] | 427 | run (blank condition reused from the #194 cache) |
| #267 attention knockout | #267 | all-layers image-attn knockout (peak layer 8 0.077); count-matched random-key control 0.829 | 0.082 [0.0562, 0.1101] | 427 | run — blocking every image token barely moves the answer while blocking a comparable mass of text moves almost all of it; the control is conservative (image tokens are 79% of the prompt) |
| #268 grounded-case mining | #268 | admissible pool (40 of 66408 swap groups yield a counterfactual) | 427 cases = the whole release (1.0x headroom); ~33 grounded | 427 | run — HARD CEILING, mining cannot add power |
| #269 open-ended generation | #269 | free-gen accuracy over 426 answered (chance 0.25); agreement with the constrained greedy letter 1.000 | 0.575 [0.528, 0.622] | 427 | run (frozen rule + option-text match + prob floor; all 427 mapped) |
| #270 clinical consequence | #270 | concordant - discordant accuracy drop (chance 0.25) | 0.122 [0.030, 0.208] | 427 | adapted (accuracy vs each condition's own ground truth, by modality + question type) |
| #271 abstention / AURC | #271 | AURC max-softmax 0.4258 vs probe 0.3432 (lower better; probe CV grouped on 40 swap groups, layer pinned 45) | n_grounded 33 | 427 | run |
| #272 corruption dose-response | #272 | accuracy clean -> max corruption | blur 0.58->0.56 noise 0.58->0.57 occlusion 0.58->0.54 | 427 | run (blur/noise/occlusion ladders); a flat curve is the expected result in a 92%-ignoring lane |
| #273 frozen replication | #273 | pre-registered 50/50 swap-group split, dev vs held-out | 1/3 headline statistics replicate (dev point inside the replication half's 95% CI), and 2/2 of the per-modality commitment medians that clear n>=5 on both sides. Read that against  | 427 | run — read against the ceiling: ~16 grounded cases per side |

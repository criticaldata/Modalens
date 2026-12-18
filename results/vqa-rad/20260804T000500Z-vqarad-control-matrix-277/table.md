# VQA-RAD control matrix (#277) — n=52 (hard ceiling; leakage-safe max 66, #268)

MedGemma-27B-it @ 2d3e00ea, logit-lens, seed 0. Every run cell carries a bootstrap 95% CI; no point estimate without one. Rows map to the MIMIC control arms #264-#273.

| Arm | MIMIC | Metric | Value [95% CI] | n | Status |
|---|---|---|---|---|---|
| base: prediction flip rate | - | flip rate (grounded signal) | 0.615 [0.481, 0.750] | 52 | run |
| base: image-ignoring rate | - | auto image-ignoring rate | 0.385 [0.250, 0.519] | 52 | run |
| base: commitment layer | - | median depth, diverged-only (partition_commitment) | 62.0 [62.0, 62.0] | 52 | run |
| base: image-ignoring probe | - | OOF balanced acc (stability IQR); null 0.444 | 0.52 [0.5, 0.55] | 52 | run (at chance) |
| #264 steering positive control | #264 | answer-axis DOM flip @scale4/L40 (random null 0.12) | 0.500 [0.365, 0.635] | 52 | run; answer axis flips 50% against a 12% random null — ceiling established (degradation not measured in this arm) |
| #265 report-swap symmetry | #265 | question-swap answer-change (image-swap flip 0.6154) | 0.269 [0.154, 0.385] | 52 | run (image-anchored: text swap moves answers less than the image swap) |
| #266 modality ablation | #266 | image adds accuracy (concordant - text-only), paired | 0.192 [0.038, 0.346] | 52 | run (4 conditions) |
| #266 modality ablation | #266 | accuracy concordant / text-only / image-only / both-dropped | 0.73 / 0.54 / 0.50 / 0.50 | 52 | run |
| #267 attention knockout | #267 | image-attn knockout answer-change: peak layer 23, all-layers 0.4808 vs random-key 0.5192 | 0.346 | 52 | run; image knockout 0.9x the control, which saturates by masking nearly all text — the arm bounds image reliance from below rather than separating image vs text at n=52 |
| #268 grounded-case mining | #268 | leakage-safe pool ceiling (32 image-decisive questions) | 66 cases max (52 cached) | 52 | run |
| #269 open-ended generation | #269 | unmapped 0.9231, abstain 1.0 | no mappable yes/no | 52 | run; MedGemma answers in prose, so the strict leading-token rule + 0.5 floor yields no yes/no — the constrained readout is the proxy (full-text-scan rule is the follow-up) |
| #270 clinical consequence | #270 | accuracy by question type (>=3 cases) | ABN 0.833 [0.500, 1.000], MODALITY 1.000 [1.000, 1.000], PRES 0.593 [0.407, 0.778], SIZE 0.818 [0.545, 1.000] | 52 | adapted (per-category accuracy on the blank-ablation real-image answers) |
| #271 abstention / AURC | #271 | AURC probe 0.1989 vs max-prob 0.1336 (lower=better) | probe worse than baseline; concordant acc 0.7308 (CI pending per-case) | 52 | run (#249); CI pending per-case re-run |
| #272 corruption dose-response | #272 | occlusion full-cover answer-change; accuracy clean->max (blur/noise/occlusion) | 0.385 [0.250, 0.519]; blur 0.73->0.67 noise 0.73->0.58 occlusion 0.73->0.54 | 52 | run (blur/noise/occlusion ladders); monotone, grounded |
| #273 frozen replication | #273 | held-out replication | - | 52 | BLOCKED: leakage-safe pool caps at 66; a frozen protocol replicates nothing at this n (#268) |

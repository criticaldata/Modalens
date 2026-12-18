# VQA-RAD control matrix (#277) — base n=52; expanded gap rows n=64 (leakage-safe max 66, #268)

MedGemma-27B-it @ 2d3e00ea, logit-lens, seed 0. Base rows use the original leakage-safe pool; the two expanded-gap rows use the 64-case relaxed pool and component-bootstrap intervals. Rows map to the MIMIC control arms #264-#273.

| Arm | MIMIC | Metric | Value [95% CI] | n | Status |
|---|---|---|---|---|---|
| base: prediction flip rate | - | flip rate (grounded signal) | 0.615 [0.481, 0.750] | 52 | run |
| base: image-ignoring rate | - | auto image-ignoring rate | 0.385 [0.250, 0.519] | 52 | run |
| base: commitment layer | - | median depth, diverged-only (partition_commitment) | 62.0 [62.0, 62.0] | 52 | run |
| base: image-ignoring probe | - | OOF balanced acc (stability IQR); null 0.444 | 0.52 [0.5, 0.55] | 52 | run (at chance) |
| #264 steering positive control | #264 | answer-axis DOM flip @scale4/L40 (random null 0.33) | 0.500 [0.365, 0.635] | 52 | run; steering non-specific (random null ~ answer-axis, disruptive not controlled) — no clean ceiling |
| #265 report-swap symmetry | #265 | question-swap answer-change (image-swap flip 0.3077) | 0.173 [0.077, 0.288] | 52 | run (image-anchored: text swap moves answers less than the image swap) |
| #266 modality ablation | #266 | image adds accuracy (concordant - text-only), paired | 0.154 [0.058, 0.250] | 52 | run (4 conditions) |
| #266 modality ablation | #266 | accuracy concordant / text-only / image-only / both-dropped | 0.65 / 0.50 / 0.42 / 0.50 | 52 | run |
| #267 attention knockout | #267 | image-attn knockout answer-change: peak layer 23, all-layers 0.2885 vs random-key 0.1731 | 0.231 | 52 | run; image knockout ~1.7x the control (random key masks nearly all text since image tokens dominate) — per-layer sweep is the signal |
| #268 grounded-case mining | #268 | leakage-safe pool ceiling (32 image-decisive questions) | 66 cases max (52 cached) | 52 | run |
| #269 open-ended generation | #269 | unmapped 0.9231, abstain 1.0 | no mappable yes/no | 52 | run; MedGemma answers in prose, so the strict leading-token rule + 0.5 floor yields no yes/no — the constrained readout is the proxy (full-text-scan rule is the follow-up) |
| #270 clinical consequence | #270 | concordant / retained-label discordant accuracy by question type (expanded real-image pool; component CI) | ABN con 0.714 [0.333, 1.000]; retained-label dis 0.143 [0.000, 0.375]; MODALITY con 1.000 [1.000, 1.000]; retained-label dis 0.000 [0.000, 0.000]; PRES con 0.606 [0.469, 0.724]; retained-label dis 0.455 [0.311, 0.595]; SIZE con 0.769 [0.499, 1.000]; retained-label dis 0.231 [0.000, 0.501] | 64 | adapted (expanded pool; not a clinical-outcome estimate) |
| #271 abstention / AURC | #271 | AURC probe 0.1989 vs max-prob 0.1336 (lower=better) | probe worse than baseline; concordant acc 0.7308 (CI pending per-case) | 52 | run (#249); CI pending per-case re-run |
| #272 corruption dose-response | #272 | occlusion full-cover answer-change; accuracy clean->max (blur/noise/occlusion) | 0.154 [0.058, 0.250]; blur 0.65->0.56 noise 0.65->0.58 occlusion 0.65->0.50 | 52 | run (blur/noise/occlusion ladders); monotone, grounded |
| #273 frozen replication | #273 | component-split checks (independent checks only) | 2/2 informative checks land inside the replication CI | 64 | adapted (same relaxed pool; not an untouched replication) |

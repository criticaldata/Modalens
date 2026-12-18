# VQA-RAD MedGemma logit-lens baseline

This is the first complete real-data MODALENS pilot after PRs #61, #67, #70, and #71 were
merged. It ran `google/medgemma-27b-it` at immutable revision
`2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f` over 52 binary VQA-RAD cases. Each case was
evaluated with its concordant image and a paired discordant image, for 104 forward passes.

## Findings

- Concordant accuracy: **73.1%** (38/52)
- Discordant accuracy against the paired image's expected answer: **73.1%** (38/52)
- Top-1 answer flip rate after the image swap: **61.5%** (32/52)
- Correct under both image conditions with a flip: **28/52**
- Wrong under both image conditions with a flip: **4/52**
- No top-1 flip: **20/52**
- Mean final-layer total-variation divergence: **0.524**
- Mean layer of peak divergence: **50/62**
- No-flip cases with a converged tail: **4/20**; median commitment layer: **17.5**

The central result is that changing only the image changed MedGemma's binary answer in 32 of
52 cases, and 28 of those changes tracked the expected answer under both images. This is
evidence that the image causally affects the model's answer on a majority of this selected
subset. The 20 no-flip cases are image-ignoring candidates, not proof of image ignoring:
sub-threshold logit changes can occur without changing the top-1 answer.

Layer-wise divergence peaked late on average. Only four no-flip trajectories satisfied the
current tail-convergence criterion, so the commitment-layer estimate is exploratory and too
sparse for a general claim.

## Scope

This is a **logit-lens baseline**, not the trained tuned lens required by GL-03. Intermediate
states are projected through MedGemma's final normalization and unembedding, so intermediate
layer probabilities are not calibrated. The cases are a deliberately selected image-decisive
yes/no subset and are not representative of the full VQA-RAD benchmark.

The captured environment reports an editable install from an older checkout. The run script
explicitly set `PYTHONPATH=/home/nvidia/MODALENS-main-415acbf`, so Python executed the merged
source recorded in `run.json`; the editable checkout supplied only the virtual environment.

Next, train the tuned lens on an independent corpus/split, select checkpoints without using
these 52 evaluation pairs, and compare held-out calibration and trajectory stability against
this baseline.

See [`run.json`](run.json) for exact provenance, artifact hashes, and commands.

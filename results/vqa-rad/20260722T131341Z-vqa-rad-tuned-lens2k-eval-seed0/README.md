# VQA-RAD eval with WikiText-103 tuned lens (2000 steps, best@1700)

Same 52 VQA-RAD pairs as the logit-lens baseline and prior tuned-lens evals.
This set **is** the full image-decisive adapter yield (26 opposite-answer question
pairs × 2 images); there is no larger yes/no counterfactual subset under the
current VQA-RAD adapter.

## Comparison

| Metric | Logit lens | Tuned 100-step | Tuned 1000-step | Tuned 2000-step (this) |
|---|---|---|---|---|
| Concordant accuracy | 73.1% | 57.7% | 65.4% | **67.3%** |
| Discordant accuracy | 73.1% | 57.7% | 65.4% | **67.3%** |
| Image-swap flip rate | 61.5% | 15.4% | 30.8% | **34.6%** (18/52) |
| Mean final TV | 0.524 | 0.173 | 0.304 | **0.279** |
| Flipped correct both | 28 | 8 | 16 | **18** (0 wrong-both) |

## Read

Extending to 2000 steps (best checkpoint at step 1700, val KL **195**) continues the
trend: flip 31% → 35%, acc 65% → 67%. Still below the logit-lens baseline on this
pilot. Use for GL-03 progress tracking; do not promote as the scientific readout yet.

Lens: `.../20260722T133300Z-gl03-wikitext103-tuned-lens-2k-seed0/checkpoints/best`  
Readouts: `.../20260722T131341Z-vqa-rad-tuned-lens2k-eval-seed0/vqarad_tuned.npz`  
(sha256 `861ecccd4354a295f78a9f6bc6042ca5daa7d3dd96ba506bf3746294ff547110`)

## Full-yield extras (#124)

See [`metrics/full_chain.json`](metrics/full_chain.json):

- **Yield funnel:** 2248 raw QA → 1297 closed → 1192 yes/no with image → 32 questions with both answers → **26 pairs / 52 cases** kept (full adapter yield; 26 distinct question templates).
- **SLAKE overlap:** disjoint (VQA-RAD `synpic*` stems vs SLAKE `xmlab*` parents).
- **Commitment / probe / AURC:** AURC ≈ 0.253 on concordant confidence. Commitment-layer and in-sample probe curves are exploratory only (few converged tails on flip cases; probe fit is not held out).

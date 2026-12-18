# Interim: VQA-RAD eval with 100-step tuned lens

Applies the first GL-03 WikiText checkpoint to the same 52 VQA-RAD pairs as the
logit-lens baseline. **Interim only** — the short lens underperforms the baseline.

## Comparison

| Metric | Logit lens baseline | Tuned lens (100-step) |
|---|---|---|
| Concordant accuracy | 73.1% | 57.7% |
| Discordant accuracy | 73.1% | 57.7% |
| Image-swap flip rate | 61.5% | 15.4% (8/52) |
| Mean final TV | 0.524 | 0.173 |
| Mean peak layer | 50 | 52.3 |

Interpretation: plumbing works (`readout_method=tuned_lens`, shapes `52×62×2`). The
100-step WikiText lens is not ready to replace the logit-lens baseline. Next: longer
train, then re-eval on these same pairs.

Lens checkpoint:  
`/data/PROJECTS/modalens/runs/20260722T114500Z-gl03-wikitext-tuned-lens-seed0/checkpoints/best`

Readouts (cluster):  
`/data/PROJECTS/modalens/runs/20260722T115100Z-vqa-rad-tuned-lens-eval-seed0/vqarad_tuned.npz`  
(sha256 `5dd5219c5c3bbb091031599a19aa2e6b50c81bd99043cefb99d862973e29758f`)

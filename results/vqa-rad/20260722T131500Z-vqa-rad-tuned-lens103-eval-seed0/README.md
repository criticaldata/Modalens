# VQA-RAD eval with WikiText-103 tuned lens (1000 steps)

Same 52 VQA-RAD pairs as the logit-lens baseline and the 100-step smoke lens.

## Comparison

| Metric | Logit lens | Tuned 100-step | Tuned 1000-step (this) |
|---|---|---|---|
| Concordant accuracy | 73.1% | 57.7% | **65.4%** |
| Discordant accuracy | 73.1% | 57.7% | **65.4%** |
| Image-swap flip rate | 61.5% | 15.4% | **30.8%** (16/52) |
| Mean final TV | 0.524 | 0.173 | **0.304** |
| Flipped correct both | 28 | 8 | **16** (0 wrong-both) |

## Read

Longer training clearly helps vs the smoke lens (flip 15% → 31%, acc 58% → 65%).
Still below the logit-lens baseline on this pilot. Treat as improved interim GL-03,
not yet the scientific readout.

Lens: `.../20260722T120300Z-gl03-wikitext103-tuned-lens-seed0/checkpoints/best`  
Readouts: `.../20260722T131500Z-vqa-rad-tuned-lens103-eval-seed0/vqarad_tuned.npz`  
(sha256 `c1c93ad91611b0b145f5d9dc3ab431e9ef97b294bc4dfaaae0928898ec0c89dc`)

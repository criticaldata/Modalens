# Interim GL-03: first MedGemma tuned-lens train

Bounded first training run on **public WikiText** (not a MODALENS evaluation dataset).
VQA-RAD remains evaluation-only. Large checkpoints stay on cluster storage.

## Setup

- Model: `google/medgemma-27b-it` @ `2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f`
- Corpus: `Salesforce/wikitext` / `wikitext-2-raw-v1` (2k train / 64 val rows)
- Steps: 100 · seq_len 256 · batch 1 · GPU 7 (H100)
- Wall time: ~208 s
- Best val KL: **829.1** at step 100 (step-25 val KL was ~4612)

## Caveats

- This is an interim plumbing + smoke train, not a production lens.
- WikiText is infrastructure for next-token KL fitting only.
- Do not report these translators as the scientific MODALENS readout until a longer
  train beats the logit-lens baseline on held-out text and on VQA-RAD trajectories.

Checkpoint (cluster, not committed):  
`/data/PROJECTS/modalens/runs/20260722T114500Z-gl03-wikitext-tuned-lens-seed0/checkpoints/best`  
(`params.pt` sha256 `c8685b0ee0179333be5c37f08ffe923637251b9a78ef8ecdb8e9dda09411082c`)

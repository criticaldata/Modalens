# Interim GL-03 MedGemma tuned lens (100-step smoke train)

First trained MedGemma tuned-lens checkpoint after the VQA-RAD logit-lens baseline.
This is **plumbing + interim**, not a paper-ready lens.

## What was trained

- Frozen multimodal model: `google/medgemma-27b-it` @ `2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f`
- Corpus: `Salesforce/wikitext` / `wikitext-2-raw-v1` (public text; **not** a MODALENS eval dataset)
- 100 steps, seq_len 256, batch 1, lr 1e-3, seed 0, GPU 7 (H100)
- Best held-out WikiText KL: **829.1** (down from ~4612 at step 25)
- Wall time: ~208 s

VQA-RAD pairs were **not** used for training or checkpoint selection.

## Why WikiText

Lens fitting needs next-token text independent of the VQA-RAD evaluation pairs. WikiText is
infrastructure for GL-03, not Max taking a new dataset ownership slot (VQA-RAD remains the
assigned eval dataset).

## Caveat

100 steps on WikiText-2 is intentionally short. The follow-up VQA-RAD eval (sibling result
folder) shows this checkpoint is still weaker than the logit-lens baseline. A longer train
is the next step.

# GL-03: WikiText-103 tuned-lens train (2000 steps)

Continuation of the 1000-step WikiText-103 run. Same public-text fitting corpus —
not a MODALENS evaluation dataset. VQA-RAD remains eval-only.

## Setup

- Model: `google/medgemma-27b-it` @ `2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f`
- Corpus: `Salesforce/wikitext` / `wikitext-103-raw-v1` (20k train / 256 val)
- Steps: 2000 · seq_len 256 · batch 1 · GPU 7
- Wall time: ~2492 s
- Best val KL: **195.4** at step 1700 (1000-step best was 233.4 @ 900)

Checkpoint (cluster):  
`/data/PROJECTS/modalens/runs/20260722T133300Z-gl03-wikitext103-tuned-lens-2k-seed0/checkpoints/best`  
(`params.pt` sha256 `669caae28be66573f293b2844f38e65ac96a130fe39d908e9be8e8aa21104edc`)

# GL-03: WikiText-103 tuned-lens train (1000 steps)

Longer interim train after the 100-step WikiText-2 smoke. Still a public-text
fitting corpus — not a MODALENS evaluation dataset. VQA-RAD remains eval-only.

## Setup

- Model: `google/medgemma-27b-it` @ `2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f`
- Corpus: `Salesforce/wikitext` / `wikitext-103-raw-v1` (20k train / 256 val)
- Steps: 1000 · seq_len 256 · batch 1 · GPU 7
- Wall time: ~1270 s
- Best val KL: **233.4** at step 900 (100-step smoke was 829)

Checkpoint (cluster):  
`/data/PROJECTS/modalens/runs/20260722T120300Z-gl03-wikitext103-tuned-lens-seed0/checkpoints/best`  
(`params.pt` sha256 `d03b88ff73f9e748867a760061709791a31d376838877a940ef04c08802ec938`)

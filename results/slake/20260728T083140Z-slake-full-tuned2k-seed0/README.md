# SLAKE full pool under GL-03 tuned lens (#177)

Same 186 English yes/no pairs as the logit-lens full-pool run (#179), re-cached
with the WikiText-103 2000-step MedGemma tuned lens (best @ step 1700).

## Headline vs logit baseline

| Metric | Logit lens (#179) | Tuned lens (this) |
|---|---|---|
| Flip rate | **48.4%** [41.4, 55.9] | **34.4%** [28.0, 41.4] |
| Concordant acc | **71.0%** [64.5, 77.4] | **66.1%** [59.1, 73.1] |
| n flips | 90/186 | 64/186 |
| Mean final TV | 0.428 | 0.330 |

## Read

Same pattern as VQA-RAD: the WikiText-trained tuned lens is **directionally
consistent** (substantial flip rate, CI excludes near-zero) but **weaker** than
the logit-lens baseline on this pool. Do not promote as the scientific readout
until GL-03 acceptance; useful as the apples-to-apples MIMIC EXP-M55 parallel.

## Artifacts (cluster)

- Lens: `.../20260722T133300Z-gl03-wikitext103-tuned-lens-2k-seed0/checkpoints/best`
- Readouts: `.../20260728T083140Z-slake-full-tuned2k-seed0/slake_tuned.npz`  
  (sha256 `1467988bc3e02080fb21e9214bb86ae6d11699183ecff25873a616f8dd482996`)
- Pairs: `/data/PROJECTS/modalens/data/slake/pairs_full.json`

# SLAKE full yes/no pool — MedGemma logit-lens (#179)

Full English image-decisive adapter yield (186 cases / 93 question swap-groups),
not a subsample. Logit-lens baseline on MedGemma-27B; bootstrap CIs over cases.

## Headline

| Metric | Point | 95% CI (10k bootstrap) |
|---|---|---|
| Concordant accuracy | **71.0%** | 64.5–77.4% |
| Discordant accuracy | **71.0%** | 64.5–77.4% |
| Image-swap flip rate | **48.4%** (90/186) | 41.4–55.9% |
| Mean final-layer TV | **0.428** | 0.370–0.487 |

## Read

Changing only the image flips MedGemma’s yes/no answer in about half of this
SLAKE pool, with a CI that excludes both “rare” and “near-always.” Comparable
order of magnitude to the VQA-RAD logit pilot (52-case flip ~62%), on a larger
set. This is still a **logit-lens** plumbing readout; tuned-lens re-run is #177.

## Artifacts (cluster)

- Manifest: `/data/PROJECTS/modalens/data/slake/manifest_full.csv`
- Pairs: `/data/PROJECTS/modalens/data/slake/pairs_full.json` (186 `same_patient` swaps)
- Readouts: `.../20260724T094047Z-slake-full-logit-seed0/slake_full.npz`  
  (sha256 `4fbdedef4cd64a7ec56b14da33bbb4da801973fd932b70f07fc45c6793b22c4e`)

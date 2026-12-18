> **Superseded; the replacement chain ends at** `20260904T212652Z-vqarad-expanded-gap-591859e-seed0`.
> Do not use the
> clinical-consequence discordant accuracy or paired drop from this record; its
> `discordant_correct` field used the inferred donor-image label rather than the original
> question-level label. The current replacement preserves that donor-image score as an explicit
> diagnostic and reports the retained-label contrast separately.

# VQA-RAD expanded control-matrix gaps (#277)

This cache-only run fills the two previously unresolved VQA-RAD control-matrix rows:

- **#270 clinical consequence (adapted):** concordant and discordant model-answer accuracy
  broken out by the raw VQA-RAD `question_type` on the expanded 64-case real-image pool.
- **#273 frozen replication (adapted):** a seeded split of the already observed pool, with
  whole image-sharing components assigned to one half. It is not an untouched-cohort
  replication.

The expanded pool contains 32 normalized-question swap groups / 64 cases and 22 connected
components in its image-sharing graph. The relaxation permits an image to serve more than one
question, so case-level bootstrap would understate dependence. All intervals in `summary.json`
use a percentile cluster bootstrap over those components, and the frozen split uses the same
components as its split unit. The split was fixed from pool topology and seed 0 before reading
any model outcomes.

Headline results:

- #270 concordant accuracy: **0.703** [0.597, 0.821] (component bootstrap); the per-type
  breakdown is in `summary.json`.
- #273: **2/2** pre-specified informative stability checks fall inside the replication-half CI.
  This is a within-pool stability check, not evidence from a new held-out cohort.

The source readout cache is external and is recorded as an uncommitted artifact in `run.json`;
the public pair and manifest files used to join and validate the cache are committed here.

Driver: `scripts/run_vqarad_expanded_gap.py`.

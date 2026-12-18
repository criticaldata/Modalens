> **Superseded by** `20260904T211309Z-vqarad-expanded-gap-9631bd5-seed0`. Use the newer
> record for mirror-identity accounting, base-pool overlap, and the corrected median statistic.

# VQA-RAD expanded control-matrix gaps (#277), corrected scoring

This is the corrected cache-only analysis for the two adapted VQA-RAD control-matrix rows:

- **#270 clinical consequence (adapted):** concordant and discordant accuracy by raw
  `question_type`, where the discordant primary score asks whether the image swap preserves the
  original question-level answer.
- **#273 frozen replication (adapted):** a seeded split of the already observed pool, with whole
  image-sharing components assigned to one half. It is not an untouched-cohort replication.

The preceding record, `20260904T120114Z-vqarad-expanded-gap-b37439df-seed0`, used the inferred
opposite label for its `discordant_correct` field. That was the donor-image truth diagnostic, not
the primary retained-label contrast, and it has been superseded by this record. The corrected
record keeps that quantity explicitly as `discordant_image_truth_correct` so the image-tracking
interpretation remains available without conflating the two estimands.

The expanded pool contains 32 normalized-question swap groups / 64 cases and 22 connected
components in its image-sharing graph. The relaxation permits an image to serve more than one
question, so all intervals use a percentile cluster bootstrap over those components, and the
frozen split uses the same components as its split unit. The split was fixed from pool topology
and seed 0 before reading model outcomes.

Corrected headline results:

- #270 concordant accuracy: **0.7031** [0.5968, 0.8214].
- #270 retained-label discordant accuracy: **0.2969** [0.1786, 0.4032].
- #270 paired accuracy drop: **0.4062** [0.1935, 0.6429].
- Diagnostic accuracy against the inferred swapped-image label: **0.7031** [0.5968, 0.8214].
- #273: **2/2** pre-specified informative stability checks fall inside the replication-half CI;
  this remains a within-pool stability check, not evidence from a new held-out cohort.

The source readout cache is external. Its hash and remote path are recorded in the associated
run record; raw images and the model cache are not committed here.

Driver: `scripts/run_vqarad_expanded_gap.py`.

# VQA-RAD expanded control-matrix gaps (#270/#273), corrected mirror accounting (superseded)

This immutable record is superseded by
`20260904T212652Z-vqarad-expanded-gap-591859e-seed0`, which adds the explicit
retained-label field and finalizes the corrected provenance record. Use the newer record
for the current results; this directory is retained only for audit history.

This cache-only run supersedes the earlier expanded-gap record after two independent reviews
identified an ambiguous discordant-label convention and a mislabeled commitment statistic.

For #270, `discordant_correct` is the primary retained-label contrast: it asks whether the
model keeps the original question-level answer after the paired image is swapped. The separate
`discordant_image_truth_correct` field scores the swapped image against its inferred opposite
label. Both fields are explicit in `per_case.json`; the latter is diagnostic only.

The 64 rows form 32 mirrored yes/no swap groups. Every donor image is the other member's
concordant image, and all 64 cached readouts and final predictions mirror their counterparts.
Consequently, at the pooled level retained-label discordant accuracy is exactly
`1 - concordant_accuracy`, donor-image accuracy is exactly `concordant_accuracy`, and the
paired accuracy drop is exactly `2 * concordant_accuracy - 1`. These derived fields are
reported without separate bootstrap intervals. Question-type slices with mixed raw types are
scored directly rather than treated as balanced identities.

The expanded pool contains 49 of the base lane's 52 cases, adds 15 cases, and omits 3 base
cases. Image-sharing components (22) remain the uncertainty and split unit, so the #273 row is
an adapted within-pool stability check, not an untouched replication. The corrected frozen
commitment statistic is a median and is 62.0 in both split halves.

The external logit cache is not committed; its hash and source path are recorded in `run.json`.
No GPU was used.

# VQA-RAD expanded control-matrix gaps (#270/#273), final mirror-aware accounting

This cache-only run supersedes the earlier expanded-gap records. It makes the discordant
estimand explicit in the per-case data: `discordant_correct` and the unambiguous
`retained_label_discordant_correct` field ask whether the model preserves the original
question-level answer after the paired image is swapped. The separate
`discordant_image_truth_correct` field scores the swapped image against its inferred opposite
label and is diagnostic only.

The 64 rows form 32 mirrored yes/no swap groups. Every donor image, cached readout, and final
prediction mirrors its counterpart. At the pooled level, retained-label discordant accuracy is
`1 - concordant_accuracy`, donor-image accuracy is `concordant_accuracy`, and paired accuracy
drop is `2 * concordant_accuracy - 1`; these derived fields have no separate bootstrap
intervals. Three groups have mixed raw question types, so those category slices are scored
directly rather than treated as balanced identities.

The expanded pool contains 49 of the base lane's 52 cases, adds 15 cases, and omits 3 base
cases. Its 22 image-sharing components are the uncertainty and split unit. The #273 row is an
adapted within-pool stability check, not an untouched replication. The frozen commitment
statistic is a true median: 62.0 in both split halves. No GPU was used.

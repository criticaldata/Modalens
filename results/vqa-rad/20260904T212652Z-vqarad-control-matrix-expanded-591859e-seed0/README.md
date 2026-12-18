# VQA-RAD control matrix (#277), final mirror-accounted expanded-gap view

This record supersedes the earlier expanded-gap matrices. The original leakage-safe base lane
remains `n=52`; the #270 and #273 rows use the relaxed 64-case pool and remain explicitly
`adapted`.

The #270 row reports concordant accuracy with a component-bootstrap interval. Its retained-label
discordant value is an explicitly named identity of the mirrored design, not an independent
interval estimate: the 64 rows are 32 yes/no swap groups, and every donor image, cached readout,
and final prediction mirrors its counterpart. Three groups have mixed raw question types, so
those category slices are scored directly rather than treated as balanced identities.

The expanded pool contains 49 of the base lane's 52 cases, adds 15 cases, and omits 3 base
cases. Its 22 image-sharing components remain the uncertainty and split unit. The #273 row is
an adapted within-pool stability check, not an untouched replication. The frozen commitment
statistic is a true median and is 62.0 in both split halves.

Driver: `scripts/vqarad_control_matrix.py --out-dir <this-directory>`. No GPU was used.

# VQA-RAD control matrix (#277), mirror-accounted expanded-gap view (superseded)

This immutable record is superseded by
`20260904T212652Z-vqarad-control-matrix-expanded-591859e-seed0`, which is the final
matrix record for the corrected run. Use the newer record for the current table; this
directory is retained only for audit history.

This record supersedes the earlier expanded-gap matrix after the scoring convention and
replication statistic were made explicit. The original leakage-safe base lane remains `n=52`;
the #270 and #273 rows use the relaxed 64-case pool and remain explicitly `adapted`.

The #270 row reports concordant accuracy with a component-bootstrap interval and retained-label
discordant accuracy as an identity of the mirrored design. The 64 rows are 32 yes/no swap
groups; all donor images and final predictions mirror their counterparts. The companion gap
record therefore does not assign a second bootstrap interval to the algebraically determined
discordant and paired-drop fields. Three question groups have mixed raw question types, so
their category slices are scored directly rather than treated as balanced identities.

The expanded pool contains 49 of the base lane's 52 cases, adds 15 cases, and omits 3 base
cases. Its 22 image-sharing components remain the uncertainty and split unit. The #273 row is
an adapted within-pool stability check, not an untouched replication. The frozen commitment
statistic is a median and is 62.0 in both split halves.

Driver: `scripts/vqarad_control_matrix.py --out-dir <this-directory>`. No GPU was used.

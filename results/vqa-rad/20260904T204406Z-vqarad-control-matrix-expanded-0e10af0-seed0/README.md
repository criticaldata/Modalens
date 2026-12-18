> **Superseded by** `20260904T211309Z-vqarad-control-matrix-expanded-9631bd5-seed0`. Use the
> replacement for the matrix assembled from the mirror-accounted expanded-gap record.

# VQA-RAD control matrix (#277), corrected expanded-gap view

This record assembles the VQA-RAD control matrix after correcting the expanded-gap scoring
used for arms #270 and #273. The original leakage-safe base lane remains `n=52`; the two gap
rows use the relaxed 64-case pool and are explicitly marked `adapted`.

The #270 row now reports concordant accuracy and retained-label discordant accuracy separately.
The latter asks whether the model preserves the original question-level label after the image
swap. The companion expanded-gap record also retains the inferred donor-image score as a
diagnostic; it is not the primary #270 estimand. The #273 row is a component split of this
already observed pool, not an untouched replication.

Images are reused across some question groups, so the gap record uses image-sharing connected
components for both bootstrap intervals and the frozen split. This matrix therefore does not
turn the relaxed pool into strict 10/10 coverage or a clinical-outcome estimate.

Driver: `scripts/vqarad_control_matrix.py --out-dir <this-directory>`.

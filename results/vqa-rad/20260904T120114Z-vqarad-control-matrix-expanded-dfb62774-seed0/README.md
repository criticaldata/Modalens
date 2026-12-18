> **Superseded; the replacement chain ends at** `20260904T212652Z-vqarad-control-matrix-expanded-591859e-seed0`. Use the
> replacement for the corrected retained-label discordant row and its expanded-gap provenance.

# VQA-RAD control matrix (#277), expanded gap view

This is the regenerated ten-arm matrix after the two previously unresolved VQA-RAD rows were
run on the expanded cache. The original leakage-safe base lane remains `n=52`; only the two gap
rows (#270 and #273) use the relaxed 64-case pool, so their cells are marked `adapted` and carry
their own `n`.

The relaxed pool reuses some images across question groups. The companion gap record therefore
uses connected components of the image-sharing graph for its bootstrap intervals and its seeded
split. The #273 entry is a within-pool stability check, not an untouched-cohort replication. The
#270 entry is question-type accuracy, not a clinical-outcome estimate.

Driver: `scripts/vqarad_control_matrix.py --out-dir <this-directory>`.

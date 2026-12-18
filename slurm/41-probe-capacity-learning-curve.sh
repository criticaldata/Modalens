#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --job-name=mdl-probecap
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/probecap_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/probecap_%j.err
#SBATCH --requeue

# #93: probe architecture (capacity) sweep + training-size learning curve, pooled MIMIC test cohort.
#
# NO --gres ON PURPOSE. No decode, no model load: everything comes from the 13 already-cached
# all_layer_residual test stores (perfinding_<finding>_test_n3199_27b_resid.npz), pooling ~41.5k
# cases across findings. This is CPU-only numpy work (fitting linear/MLP probes on cached
# activations), exactly the kind of arm that should not be occupying a GPU slot.
#
# ONE job, not an array: both sweeps in the issue are pooled across all 13 findings at ONE frozen
# layer (20, the project's pinned-probe convention -- see run_frozen_protocol_stats.py /
# run_abstention_regime_sweep.py), so there is nothing to split by finding here; splitting by
# finding would also change what "pooled" means for the architecture-vs-capacity comparison.
#
# The layer is held FIXED at 20 across BOTH the architecture sweep and the learning curve on
# purpose: #93 is about probe CAPACITY (linear vs MLP) and DATA EFFICIENCY (AUROC vs training n),
# not about layer selection, and picking the best layer on the same data it is scored on is the
# #249 defect (a selection bonus, not a measurement). Letting the layer float here would confound
# capacity/data-size with a layer choice that also changed.
#
# AUROC is tie-averaged (imported from run_frozen_protocol_stats._auroc, the same verified
# implementation every other CPU driver in this project reuses), not a raw argsort, which breaks
# ties by array position (the #214 defect class).
#
# Every CI is patient-clustered: resampled by PATIENT, never by case, matching every other driver
# in this project. The pooled cohort's patient count is bounded (~293 unique MIMIC subjects across
# all 13 findings' test pairs files), so a case-level bootstrap would report intervals far tighter
# than the data actually supports.
#
# Runtime: pooling 13 stores at ~1.7-2GB each and fitting ~10 probe cells (4 architecture cells +
# a several-point learning curve x a few seeds each) on ~40k x 5376-dim vectors is
# memory-bandwidth-bound, not core-bound (LogisticProbe/MLPProbe standardize into float64), hence
# 8 cores and 96G rather than a wider ask. 12h of wall clock is a generous ceiling, not a
# measured runtime.
#
# PHI: writes AUROC/CI numbers only, no report text, no dicom or study id.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
require_scripts scripts/run_probe_capacity_and_learning_curve.py

STORES_DIR="$WORK/stores"
PAIRS_DIR="$WORK/pairs"
SPLIT="${SPLIT:-test}"
VARIANT="${VARIANT:-27b}"
SEED="${SEED:-0}"
N_BOOT="${N_BOOT:-10000}"
CURVE_SEEDS="${CURVE_SEEDS:-10}"
TAG="probecap_L20_${SPLIT}_${VARIANT}_seed${SEED}"
OUT="$WORK/results/probe-capacity/${TAG}.json"

mkdir -p "$WORK/results/probe-capacity"

if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

echo "=== #93 probe capacity + learning curve: split=$SPLIT variant=$VARIANT seed=$SEED ==="
date

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_probe_capacity_and_learning_curve.py \
    --stores-dir "$STORES_DIR" \
    --pairs-dir "$PAIRS_DIR" \
    --split "$SPLIT" \
    --variant "$VARIANT" \
    --layer 20 \
    --seed "$SEED" \
    --n-boot "$N_BOOT" \
    --curve-seeds "$CURVE_SEEDS" \
    --curve-sizes 300 600 1200 2500 5000 10000 20000 \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

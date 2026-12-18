#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdl-lofo
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/lofo_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/lofo_%j.err
#SBATCH --requeue

# #102: leave-one-finding-out probe transfer (is the direction general?).
#
# NO --gres ON PURPOSE. No decode, no model load: everything comes from the 13 already-cached
# all_layer_residual test stores (perfinding_<finding>_test_n3199_27b_resid.npz), the same 13
# #93 pools. CPU-only numpy work fitting linear probes on cached activations.
#
# 160G because this loads all 13 stores' all_layer_residual arrays (~1.6-1.7GB compressed
# each, ~21.7GB total on disk, several times that decompressed in memory) SIMULTANEOUSLY and
# keeps them resident for the whole 13x13 pairwise matrix plus 13 LOFO pool fits, unlike #93
# which only needs one layer slice per finding at a time before discarding the rest -- here
# every off-diagonal and every LOFO pool re-uses the SAME loaded arrays, so they all stay in
# memory for the run's duration rather than being reloaded per cell.
#
# The layer is held FIXED at 20 (frozen convention, #249 guard) across the whole matrix and
# the LOFO headline: this issue is about whether the DIRECTION generalizes across findings,
# not about layer selection, and letting the layer float would confound transfer with a layer
# choice that also changed per cell.
#
# AUROC is tie-averaged (run_frozen_protocol_stats._auroc, via patient_clustered_auroc_ci from
# #93's own driver, reused not reimplemented). Every CI is patient-clustered, resampled by
# PATIENT never by case.
#
# CAVEAT BAKED INTO THE DRIVER, not just this comment: every one of the 13 findings' test
# pairs files is the exact same 3199 cases / 293 patients / images (the #162
# fixed-question-per-finding design, verified directly against the real pairs files before
# this job was written). Leaving a finding out leaves no PATIENT out, only that finding's own
# question. The driver states this in its own summary.json rather than only here, and the
# generality statement it prints is conditioned on that caveat.
#
# Runtime: dominated by loading+decompressing 13 x ~1.7GB npz files (each took several
# minutes just to load in a limit=200 smoke test locally) plus 169 pairwise-matrix probe fits
# and 13 LOFO pool fits (each pool fit is on ~12x a single finding's row count). 8h is a
# generous ceiling given the smoke test's load-dominated cost, not a measured full-scale
# runtime.
#
# PHI: writes AUROC/CI numbers only, no report text, no dicom or study id.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
require_scripts scripts/run_lofo_probe_transfer.py scripts/run_frozen_protocol_stats.py \
  scripts/run_probe_capacity_and_learning_curve.py

STORES_DIR="$WORK/stores"
PAIRS_DIR="$WORK/pairs"
SPLIT="${SPLIT:-test}"
VARIANT="${VARIANT:-27b}"
SEED="${SEED:-0}"
N_BOOT_MATRIX="${N_BOOT_MATRIX:-1000}"
N_BOOT_LOFO="${N_BOOT_LOFO:-10000}"
TAG="lofo_L20_${SPLIT}_${VARIANT}_seed${SEED}"
OUT="$WORK/results/lofo-transfer/${TAG}.json"

mkdir -p "$WORK/results/lofo-transfer"

if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

echo "=== #102 LOFO probe transfer: split=$SPLIT variant=$VARIANT seed=$SEED ==="
date

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_lofo_probe_transfer.py \
    --stores-dir "$STORES_DIR" \
    --pairs-dir "$PAIRS_DIR" \
    --split "$SPLIT" \
    --variant "$VARIANT" \
    --layer 20 \
    --seed "$SEED" \
    --n-boot-matrix "$N_BOOT_MATRIX" \
    --n-boot-lofo "$N_BOOT_LOFO" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

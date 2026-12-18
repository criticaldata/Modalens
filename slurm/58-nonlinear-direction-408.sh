#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=mdl-408-dir
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-408/slurm/logs/dir408_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-408/slurm/logs/dir408_%j.err

# EXP-M54 #408 stage 1: fit the three steering directions. CPU only.
#
# No GPU on purpose. Fitting a 5376-dim MLP probe is numpy work and would hold a scarce GPU
# slot idle; the GPU is only needed for stage 2, the injection arms.
#
# LogisticProbe standardizes into float64, so this is memory-bandwidth-bound rather than
# compute-bound and more cores past a point do not help (Table 0's benchmark note).

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS-408
WORK=/orcd/pool/005/sebasmos/modalens-runs

module load miniforge/24.3.0-0
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
source activate modalens
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
mkdir -p "$REPO/slurm/logs" "$REPO/results/mimic-cxr/408-nonlinear-direction"

TRAIN_STORE="$WORK/stores/mimic_train_atelectasis_resid_bf16.npz"
[ -f "$TRAIN_STORE" ] || { echo "FATAL: train store missing"; exit 1; }

echo "=== #408 direction fitting ==="
date
python3 scripts/nonlinear_steering_direction.py \
    --train-store "$TRAIN_STORE" \
    --pairs "$WORK/pairs/mimic_test_atelectasis.json" \
    --manifest "$WORK/manifests/mimic_train_atelectasis.csv" \
    --layer 20 \
    --out "$REPO/results/mimic-cxr/408-nonlinear-direction/directions.json"
echo "DONE $(date)"

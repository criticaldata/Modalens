#!/bin/bash
# Classifier surrogate labels for the MIMIC-CXR image swap (issue: reader-study surrogate).
# CPU only: the user's GPU caps were full when this was written and DenseNet-121 at 224 px on
# 3,300 images needs minutes, not a GPU. Runs from the exp/mimic-classifier-labels worktree,
# not the shared $REPO tree, so the branch it needs is always the one it runs.
#
#   STAGE=classifier sbatch slurm/67-mimic-classifier-labels.sh   # scores the 3,300 images
#   STAGE=summarize  sbatch slurm/67-mimic-classifier-labels.sh   # swap analysis + run record
#   STAGE=all        sbatch slurm/67-mimic-classifier-labels.sh   # both, in order (default)
#
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=node3401-c1
#SBATCH --job-name=mdl-clf-labels
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/clf_labels_%j.log
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/clf_labels_%j.log
set -euo pipefail

TREE="${TREE:-/home/sebasmos/orcd/scratch/modalens-wt/clf}"   # the worktree, never $0
WORK=/orcd/pool/005/sebasmos/modalens-runs
STAGE="${STAGE:-all}"
OUT="${OUT:-$TREE/results/mimic-cxr/_staging-mimic-cxr-classifier-labels-seed0}"
WEIGHTS="${WEIGHTS:-densenet121-res224-chex}"

module load miniforge/24.3.0-0
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
source activate modalens
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$TREE:$WORK/clf-weights/site:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
cd "$TREE"
echo "[$(date -u +%FT%TZ)] job ${SLURM_JOB_ID:-none} on $(hostname), HEAD $(git rev-parse --short HEAD), stage $STAGE"

if [ "$STAGE" = classifier ] || [ "$STAGE" = all ]; then
  python scripts/run_classifier_labels.py \
    --weights "$WEIGHTS" \
    --preprocessed /home/sebasmos/orcd/scratch/modalens-clf/preprocessed_224.npz \
    --workers "${SLURM_CPUS_PER_TASK:-8}" --threads "${SLURM_CPUS_PER_TASK:-8}" \
    --out-dir "$OUT/metrics"
fi

if [ "$STAGE" = summarize ] || [ "$STAGE" = all ]; then
  python scripts/summarize_classifier_labels.py \
    --split test --model 27b --limit 3199 --n-boot 2000 --seed 0 \
    --out-dir "$OUT" --write-record
fi
echo "[$(date -u +%FT%TZ)] done"

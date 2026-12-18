#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=mdl-imgdist
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/imgdist_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/imgdist_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3401-c1

# Image distance for the MIMIC-CXR image-swap audit: SSIM, RMS pixel distance and SigLIP
# vision-tower cosine distance between the concordant and substituted image of every test pair,
# then the CPU join with the two flip records. Only the vision tower is loaded (read straight
# from the checkpoint shard), so this needs a fraction of one GPU and finishes well inside the
# 90 minute window; the analyze stage is CPU-only and can be rerun without the GPU.
#
# Runs from the WORKTREE, not the shared tree, because the driver lives on the
# exp/mimic-image-distance branch and the shared tree stays on main. The worktree is on
# scratch, and node3401-c1 does not mount /orcd/scratch/orcd/011/sebasmos (job 22037111 died
# there in two seconds on the cd), hence the exclude; every other node we have landed on
# sees it. Submitted to mit_preemptable when mit_normal_gpu is backed up:
#   sbatch --partition=mit_preemptable --gres=gpu:h100:1 slurm/40-image-distance.sh
# The requeue trap restarts the distances stage from the top on preemption; it is short.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

WORKTREE="${WORKTREE:-/home/sebasmos/orcd/scratch/modalens-wt/imgdist}"
cd "$WORKTREE" || { echo "worktree $WORKTREE is not visible on $(hostname); scratch is not mounted here" >&2; exit 1; }
echo "[40-image-distance] worktree HEAD: $(git rev-parse HEAD) branch: $(git rev-parse --abbrev-ref HEAD)"
[ -f scripts/summarize_image_distance.py ] || { echo "driver missing in $WORKTREE" >&2; exit 1; }

PAIRS="$WORK/pairs/mimic_test.json"
OUT="$WORK/imgdist"
STORE="$WORKTREE/results/mimic-cxr/20260904T221815Z-mimic-cxr-modality-order-full-6d99c213-seed0/metrics/store_image_first.npz"
CELL_D="$WORKTREE/results/mimic-cxr/20260904T211933Z-mimic-cxr-modality-ablation-cell-d-78ed7fbf-seed0"
META="$SHARED/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz"
RECORD="${RECORD:-$OUT/record}"
LIMIT="${LIMIT:-0}"
mkdir -p "$OUT"

echo "=== image distance: pairs=$PAIRS limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

LIMIT_ARG=()
if [ "$LIMIT" != "0" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

python scripts/summarize_image_distance.py distances \
    --pairs "$PAIRS" --out-dir "$OUT" --device cuda --batch-size 8 --workers 6 "${LIMIT_ARG[@]}" \
    2>&1 | tee -a "$WORK/logs/imgdist_${SLURM_JOB_ID}.log"

if [ "$LIMIT" = "0" ]; then
  python scripts/summarize_image_distance.py analyze \
      --pairs "$PAIRS" --distances "$OUT/distances.csv" --store "$STORE" --cell-d "$CELL_D" \
      --metadata "$META" --manifest-dir "$WORK/manifests" --out-dir "$RECORD" --seed 0 --n-boot 2000 \
      2>&1 | tee -a "$WORK/logs/imgdist_${SLURM_JOB_ID}.log"
fi
echo "DONE $(date)"

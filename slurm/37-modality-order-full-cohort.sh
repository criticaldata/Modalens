#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=05:00:00
#SBATCH --job-name=mdl-modorder
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/modorder_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/modorder_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h200:1

# EXP-M43 #98 modality-order ablation, on the FULL 3,199-pair test cohort.
#
# The committed record is n=200, which is the smallest cohort behind any arm the paper leans on
# and too small to separate an order effect from noise. This re-runs both orders on the same
# 3,199 pairs every other MIMIC arm uses, so the order result is comparable to the rest.
#
# --no-residuals is not optional here. Two full-cohort residual stores would be about 1 GB each
# and POOL sits at 93.7%; the modality-order summary only needs the readouts, so residuals would
# be paid for and never read. One order per array task so they serialise onto the GPU quota
# rather than competing for it.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/summarize_mimic_modality_order.py modalens/render.py

read -r -a ORDER_LIST <<< "${ORDER_LIST:-image_first text_first}"
ORDER="${ORDER_LIST[$SLURM_ARRAY_TASK_ID]:-}"
if [ -z "$ORDER" ]; then
  echo "ERROR: array index $SLURM_ARRAY_TASK_ID past the end of ORDER_LIST" >&2
  exit 1
fi

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-0}"
TAG="modorder_${ORDER}_${SPLIT}"
if [ "$LIMIT" != "0" ]; then TAG="${TAG}_n${LIMIT}"; fi
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
[ -f "$PAIRS" ] || { echo "missing $PAIRS" >&2; exit 1; }
OUT="$WORK/stores/${TAG}.npz"

echo "=== #98 modality order: order=$ORDER split=$SPLIT limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

LIMIT_ARG=()
if [ "$LIMIT" != "0" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

modalens cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --out "$OUT" \
    --answers yes no \
    --read-layer 41 \
    --device-map auto \
    --modality-order "$ORDER" \
    --no-residuals \
    "${LIMIT_ARG[@]}" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "DONE $(date)"

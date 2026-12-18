#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdl-modabl
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/modabl_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/modabl_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-3
#SBATCH --gres=gpu:h100:1

# h100 on mit_preemptable (h200 is contended there and pends). Never a bare gpu:1: l40s is 48GB
# and OOMs the 27B.

# EXP-M60 #266: modality-ablation positive control. The blank-image ablation (#228) gives one
# floor. These four arms give the two hard bounds around it, on the identical 3199-pair cohort:
#   0  full           report + image + question, the anchor
#   1  text_only      image DROPPED (not blanked, no image tokens at all)
#   2  image_only     report dropped, image + question kept. Never run on MIMIC before.
#   3  question_only  the pure question prior. The arm that can invalidate every other number.
#
# text_only and question_only are NOT blank_image: a blank image still sends 256 image tokens of
# uniform gray that the model can attend to. Separating those two is the whole point of the
# issue, so the driver builds its own image-free message lists rather than routing through
# Condition.BLANK_IMAGE, and asserts the processor emits no pixel_values on those arms.
#
# One arm per array task so SLURM backfills across the free GPUs instead of us hand-scheduling.
# 4 tasks is 4 of the 6 concurrent GPUs available (mit_normal_gpu cap 2, mit_preemptable cap 4).
# Submit with --array=0-3%2 to trickle if the other GPUs are wanted elsewhere.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/run_modality_ablation.py modalens/render.py

read -r -a ARM_LIST <<< "${ARM_LIST:-full text_only image_only question_only}"
ARM="${ARM_LIST[$SLURM_ARRAY_TASK_ID]:-}"
if [ -z "$ARM" ]; then
  echo "ERROR: array index $SLURM_ARRAY_TASK_ID past the end of ARM_LIST (${#ARM_LIST[@]})" >&2
  exit 1
fi

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-0}"          # 0 means the full split
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"

IMAGE_SIDE="${IMAGE_SIDE:-concordant}"   # `discordant` runs cell D on the substituted image
TAG="modabl_${ARM}_${SPLIT}"
if [ "$IMAGE_SIDE" != "concordant" ]; then TAG="${TAG}_${IMAGE_SIDE}"; fi
if [ "$LIMIT" != "0" ]; then TAG="${TAG}_n${LIMIT}"; fi
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
OUT="$WORK/results/modabl/${TAG}.json"

if [ ! -f "$PAIRS" ]; then
  echo "ERROR: no pairs at $PAIRS" >&2
  exit 1
fi
mkdir -p "$WORK/results/modabl"

echo "=== #266 modality ablation: arm=$ARM split=$SPLIT limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

LIMIT_ARG=()
if [ "$LIMIT" != "0" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_modality_ablation.py \
    --pairs "$PAIRS" \
    --arms "$ARM" \
    --image-side "$IMAGE_SIDE" \
    --answers yes no \
    --model "$MODEL" \
    --revision "$REVISION" \
    "${LIMIT_ARG[@]}" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

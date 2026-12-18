#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --job-name=mdl-cells4b
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cells4b_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cells4b_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3401-c1

# MedGemma-4B on the one-question factorial (the 3,199-pair cohort of $WORK/pairs/mimic_test.json,
# one finding question per case): the four cells of the report-presence x image-substitution
# design, so the 4B report-present and report-absent flip rates and their paired difference come
# from the same cases, mirroring the 27B pair (cell A/B: full arm; cell C/D: image_only arm).
#
#   task 0  --image-side concordant   arms full + image_only on the case's own image
#   task 1  --image-side discordant   the same two arms on the substituted image
#
# The 4B model fits an L40S (48 GB) comfortably, so this runs on mit_normal_gpu where those
# nodes are idle while the H200 queue is not starting; node3401-c1 is excluded because scratch
# is not mounted there. Runs the driver from the worktree (WT) that carries --image-side and
# the per-case logits.
#
#   sbatch slurm/39-modabl-cells-4b.sh
#   LIMIT=8 sbatch --array=0 slurm/39-modabl-cells-4b.sh     # smoke

set -euo pipefail
WT="${WT:-/home/sebasmos/orcd/scratch/modalens-wt/cells}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_modality_ablation.py modalens/render.py
trap 'echo "[$(date)] preemption/time-limit signal, requeueing $SLURM_JOB_ID"; \
      scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1

SIDES=(concordant discordant)
IMAGE_SIDE="${IMAGE_SIDE:-${SIDES[${SLURM_ARRAY_TASK_ID:-0}]}}"
ARMS="${ARMS:-full image_only}"
SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-0}"
MODEL="${MODEL:-google/medgemma-4b-it}"
REVISION="${REVISION:-290cda5eeccbee130f987c4ad74a59ae6f196408}"
MODEL_SLUG="${MODEL_SLUG:-4b}"
N_BOOT="${N_BOOT:-2000}"

TAG="modabl_cells_${MODEL_SLUG}_${SPLIT}_${IMAGE_SIDE}"
if [ "$LIMIT" != "0" ]; then TAG="${TAG}_n${LIMIT}"; fi
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
[ -f "$PAIRS" ] || { echo "ERROR: no pairs at $PAIRS" >&2; exit 1; }
OUTDIR="$WORK/results/modabl_${MODEL_SLUG}"
mkdir -p "$OUTDIR"
OUT="$OUTDIR/${TAG}.json"
LIMIT_ARG=(); if [ "$LIMIT" != "0" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

echo "=== 4B one-question factorial: side=$IMAGE_SIDE arms=$ARMS model=$MODEL limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import modalens; print('[39] modalens from', modalens.__file__)"

# shellcheck disable=SC2086
python "$WT/scripts/run_modality_ablation.py" \
    --pairs "$PAIRS" \
    --arms $ARMS \
    --image-side "$IMAGE_SIDE" \
    --answers yes no \
    --model "$MODEL" \
    --revision "$REVISION" \
    --n-boot "$N_BOOT" --seed 0 \
    "${LIMIT_ARG[@]}" \
    --out "$OUT" \
    > >(tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
wait $!

mark_done "$TAG"
echo "DONE $(date)"

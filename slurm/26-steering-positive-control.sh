#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=mdl-steerpos
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/steerpos_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/steerpos_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-2
#SBATCH --gres=gpu:h200:1

# h200 because this is the mit_normal_gpu partition, where h200 is the type actually available;
# h100 is the type on mit_preemptable. Never widen to a bare gpu:1: l40s is 48GB and OOMs the
# 27B. A gpu:X:1 request has been seen allocating 2 physical GPUs, so read
# `scontrol show job <id> | grep AllocTRES` before calling a GPU free.
#
# 04:00:00, not the 06:00:00 partition ceiling: a TIMEOUT on mit_normal_gpu loses in-flight work
# because the is_done flag only protects against preemption, so the margin is deliberate.

# EXP-M58 #264: steering positive control. The MIMIC steering result is a clean null (targeted
# flip 0.486 vs unsteered 0.485, global 0.475, random 0.477), and a null from an intervention
# never shown capable of moving anything is unfalsifiable. Three array tasks:
#   0  answer_axis  DOM between the two ANSWER classes. Informative by construction. If this
#                   does not fire, the injection path is broken and every steering null is void.
#   1  probe        the fitted LogisticProbe weight vector, mapped out of z-space into residual
#                   space, decoded on patient-disjoint held-out cases only.
#   2  ablate       directional ablation of the grounding direction, r - s*(r.u)u.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/run_steering_positive_control.py modalens/steer.py modalens/probe.py

read -r -a ARMS <<< "${ARMS:-answer_axis probe ablate}"
ARM="${ARMS[$SLURM_ARRAY_TASK_ID]:-}"
if [ -z "$ARM" ]; then
  echo "ERROR: array index $SLURM_ARRAY_TASK_ID past the end of ARMS (${#ARMS[@]} entries)" >&2
  exit 1
fi

FINDING="${FINDING:-support_devices}"
SPLIT="${SPLIT:-test}"
LAYER="${LAYER:-41}"
LIMIT="${LIMIT:-500}"
# Colon-separated, not comma: sbatch --export splits variable values on commas, which would
# silently truncate the grid to its first element.
SCALES="${SCALES:-0:0.001:0.004:0.016:0.0625:0.25:1}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"

TAG="steerpos_${ARM}_${FINDING}_${SPLIT}_L${LAYER}_n${LIMIT}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

STORE="$WORK/stores/perfinding_${FINDING}_${SPLIT}_n3199_27b_resid.npz"
PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
OUT="$WORK/results/steerpos/${TAG}.json"

for f in "$STORE" "$PAIRS"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: missing $f. The *_resid store carries all_layer_residual; the readout-only" >&2
    echo "       store does not, and this experiment needs the residuals." >&2
    exit 1
  fi
done
mkdir -p "$WORK/results/steerpos"

echo "=== #264 steering positive control: arm=$ARM finding=$FINDING layer=$LAYER limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_steering_positive_control.py \
    --store "$STORE" \
    --pairs "$PAIRS" \
    --arm "$ARM" \
    --layer "$LAYER" \
    --scales "$SCALES" \
    --limit "$LIMIT" \
    --model "$MODEL" \
    --revision "$REVISION" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

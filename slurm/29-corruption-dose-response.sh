#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdl-dose
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/dose_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/dose_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-15
#SBATCH --gres=gpu:h100:1

# h100 on mit_preemptable (h200 is contended there and pends). Never a bare gpu:1: l40s is 48GB
# and OOMs the 27B.

# EXP-M66 #272: graded image-corruption dose-response.
#
# The #228 blank-image ablation is binary and found the answer barely moves. That is consistent
# with "the image contributes nothing" AND with "the image contributes a little and one
# all-or-nothing perturbation cannot resolve it". A graded dose separates them, and a monotone
# trend across five severities is much harder to explain away than a single ablation point.
#
# One level per array task, 16 tasks:
#   0      native (the anchor, one forward pass per case)
#   1-5    blur sigma 1/2/4/8/16
#   6-10   noise SNR 20/10/5/2/1 dB
#   11-14  occlusion 10/25/50/75% of area
#   15     sentinel, which must reproduce the #228 rate on this cohort
#
# Every non-native level runs BOTH the native and the corrupted forward pass per case, so the
# answer-change rate is paired within case rather than differenced across two cohorts. That is
# ~0.75 s/case at the measured h100 throughput, so ~40 min per level on the full 3199 split.
#
# Throttled to %4 by default: mit_preemptable allows 4 concurrent GPUs and mit_normal_gpu's 2 are
# held for the h200 work. Resubmit with --array=0-15%6 only when the h200 slots are free, since
# the cap is on ALLOCATED GPUs and not on jobs.
#
# Corruption is applied to an in-memory copy. MIMIC images are read in place from the shared
# read-only tree under the PhysioNet DUA and a corrupted image is never written to disk.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/run_image_corruption_dose.py modalens/eval.py modalens/trajectory.py

read -r -a LEVEL_LIST <<< "${LEVEL_LIST:-native blur_s1 blur_s2 blur_s4 blur_s8 blur_s16 noise_snr20 noise_snr10 noise_snr5 noise_snr2 noise_snr1 occl_10 occl_25 occl_50 occl_75 sentinel}"
LEVEL="${LEVEL_LIST[$SLURM_ARRAY_TASK_ID]:-}"
if [ -z "$LEVEL" ]; then
  echo "ERROR: array index $SLURM_ARRAY_TASK_ID past the end of LEVEL_LIST (${#LEVEL_LIST[@]})" >&2
  exit 1
fi

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-0}"          # 0 means the full split
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
THRESHOLD="${THRESHOLD:-0.05}"

TAG="dose_${LEVEL}_${SPLIT}"
if [ "$LIMIT" != "0" ]; then TAG="${TAG}_n${LIMIT}"; fi
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
OUT="$WORK/results/dose/${TAG}.json"

if [ ! -f "$PAIRS" ]; then
  echo "ERROR: no pairs at $PAIRS" >&2
  exit 1
fi
mkdir -p "$WORK/results/dose"

echo "=== #272 corruption dose: level=$LEVEL split=$SPLIT limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

LIMIT_ARG=()
if [ "$LIMIT" != "0" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_image_corruption_dose.py \
    --pairs "$PAIRS" \
    --level "$LEVEL" \
    --answers yes no \
    --model "$MODEL" \
    --revision "$REVISION" \
    --threshold "$THRESHOLD" \
    "${LIMIT_ARG[@]}" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

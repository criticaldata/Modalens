#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdl-repswap
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/repswap_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/repswap_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-3
#SBATCH --gres=gpu:h100:1

# h100 on mit_preemptable (h200 is contended there and pends). Never a bare gpu:1: l40s is 48GB
# and OOMs the 27B.

# EXP-M59 #265: the 2x2 evidence-swap matrix. Swap the REPORT, not just the image.
#
# Every MIMIC number in this project swaps the image and holds the report fixed, so text dominance
# is inferred from the ABSENCE of an image effect rather than measured. This runs the symmetric
# manipulation. One cell per array task:
#   0  own_own            own image, own report (the anchor)
#   1  own_swapped        own image, DONOR report (never run before)
#   2  swapped_own        donor image, own report (the existing discordant condition)
#   3  swapped_swapped    both replaced, so only the question and the prior remain (the floor)
#
# The asymmetry between tasks 1 and 2 is the quantity the text-dominance claim rests on.
#
# Report donors are patient-disjoint by construction and asserted per case. A same-patient report
# describes the same anatomy, chronic findings and support devices, so a same-patient swap would
# read as a null and be indistinguishable from real text dominance. Verified on the real test
# cohort: 3199 cases, 293 patients, largest block 80, zero same-patient donations, bijective.
#
# All four tasks must use the SAME --seed or the donor assignment differs between cells and the
# within-column report invariant fails, which the driver detects and refuses to write through.
#
# PHI: no report text, dicom id or study id reaches the output. Reports and image ids are hashed.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/run_report_swap_symmetry.py modalens/render.py

read -r -a CELL_LIST <<< "${CELL_LIST:-own_own own_swapped swapped_own swapped_swapped}"
CELL="${CELL_LIST[$SLURM_ARRAY_TASK_ID]:-}"
if [ -z "$CELL" ]; then
  echo "ERROR: array index $SLURM_ARRAY_TASK_ID past the end of CELL_LIST (${#CELL_LIST[@]})" >&2
  exit 1
fi

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-0}"          # 0 means the full split
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
# Shared across all four cells on purpose: the donor assignment must be identical cell to cell.
SEED="${SEED:-0}"

TAG="repswap_${CELL}_${SPLIT}"
if [ "$LIMIT" != "0" ]; then TAG="${TAG}_n${LIMIT}"; fi
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
OUT="$WORK/results/repswap/${TAG}.json"

if [ ! -f "$PAIRS" ]; then
  echo "ERROR: no pairs at $PAIRS" >&2
  exit 1
fi
mkdir -p "$WORK/results/repswap"

echo "=== #265 report-swap symmetry: cell=$CELL split=$SPLIT limit=$LIMIT seed=$SEED ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

LIMIT_ARG=()
if [ "$LIMIT" != "0" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_report_swap_symmetry.py \
    --pairs "$PAIRS" \
    --cell "$CELL" \
    --answers yes no \
    --model "$MODEL" \
    --revision "$REVISION" \
    --seed "$SEED" \
    "${LIMIT_ARG[@]}" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

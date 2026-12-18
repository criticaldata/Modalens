#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-blank
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/blank_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/blank_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-2
#SBATCH --gres=gpu:h100:1

# h100, not h200: h200 is the scarcest type on this cluster and these jobs sat in Resources
# pending behind it. MedGemma-27B fits an H100 80GB (verified: jobs 18592788/18592809 both
# COMPLETED). Do not widen to a bare gpu:1, l40s is 48GB and OOMs the 27B.

# MIMIC-CXR #228: blank-image ablation, the shared sentinel condition SLAKE (#181),
# OmniMedVQA (#194) and ProbMed (#222) all have and MIMIC was missing. Replaces a real
# gray sentinel for the image, leaves report and question untouched, and compares the
# final answer: agreement means the model answered from text alone.
#
# An earlier run of this ablation exists (results/mimic-cxr/20260723T032228Z-...,
# pure_text_prior_rate 0.975) but it predates #171 and was measured on the 200-case
# normal-only cohort, the same confound that put @felipeocampoos's #172/#204 in
# REQUEST_CHANGES. It cannot be cited. This re-runs on the official-label per-finding
# pairs, one array task per finding, so the floor is comparable to the flip rates the
# paper actually reports.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

# Defaults to the three findings with a cached 27B residual store, so this floor is measured
# on exactly the cases the steering and AURC numbers come from rather than a differently-drawn
# pool. Override with FINDINGS="a b c" to cover the rest of the label set; keep --array in
# range of the list you pass (sbatch cannot see this variable when sizing the array).
read -r -a FINDINGS <<< "${FINDINGS:-atelectasis cardiomegaly pleural_effusion}"
FINDING="${FINDINGS[$SLURM_ARRAY_TASK_ID]}"
if [ -z "$FINDING" ]; then
  echo "ERROR: array index $SLURM_ARRAY_TASK_ID past the end of FINDINGS (${#FINDINGS[@]} entries)" >&2
  exit 1
fi

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-300}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"

TAG="blank_${FINDING}_${SPLIT}_n${LIMIT}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}_${FINDING}.json"
OUT="$WORK/results/blank/${TAG}.json"

if [ ! -f "$PAIRS" ]; then
  echo "ERROR: no pairs at $PAIRS; run 14-per-finding-cache.sh for $FINDING first" >&2
  exit 1
fi
mkdir -p "$WORK/results/blank"

echo "=== #228 blank-image ablation: finding=$FINDING split=$SPLIT limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/blank_image_ablation.py \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --answers yes no \
    --model "$MODEL" \
    --revision "$REVISION" \
    --limit "$LIMIT" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

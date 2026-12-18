#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-405-conf2
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-405/slurm/logs/conf405rerun_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-405/slurm/logs/conf405rerun_%j.err
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1

# EXP-M50 #405 CONFIRMATORY RUN. Everything below is fixed before the run and must not be
# changed after seeing the result.
#
# HYPOTHESIS, from the 299-case exploratory sweep: arm B (tuned-lens commitment layer) yields
# a higher selective flip than arm A (logit-lens commitment layer) in the UNSATURATED regime.
#
# WINDOW: 0.125x, 0.25x, 0.5x. Chosen because the exploratory sweep showed arm B plateaus by
# 0.25x and arm A by roughly 1x, so 1x and above compares two saturated arms and cannot
# separate them. 0.0625x is dropped: both arms are barely moving there.
#
# n = 2000, drawn from the pool AFTER holding out every case the exploratory run used. That
# makes this genuinely out-of-sample rather than a re-test of the data that generated the
# hypothesis, which is the difference between confirmation and circularity.
#
# PRE-REGISTERED DECISION RULE:
#   * B leads with a CI excluding zero at 2 or more of the 3 scales -> the tuned lens marks the
#     more causally load-bearing depth. #91 resolves in favour of the instrument the paper does
#     NOT currently use, and that has to be reported.
#   * B leads at 1 of 3, or the sign is consistent but no interval excludes zero -> remains
#     suggestive. Report as an open question, do not upgrade it.
#   * No consistent lead -> the exploratory result was multiplicity. Report the null; the
#     project keeps the logit lens.
#
# A null here is publishable and must not be followed by widening the window until something
# separates.

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS-405
WORK=/orcd/pool/005/sebasmos/modalens-runs

module load miniforge/24.3.0-0
module load cuda/12.9.1
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
export HF_HOME=/home/sebasmos/orcd/pool/.huggingface
export TRANSFORMERS_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
source activate modalens
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
RESULTS="$REPO/results/mimic-cxr/405-lens-arbitration"
mkdir -p "$REPO/slurm/logs" "$RESULTS"

echo "commit: $(git -C "$REPO" rev-parse HEAD)"
trap 'echo "[$(date)] preempted, requeueing"; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1

TRAIN_STORE="$WORK/stores/mimic_train_atelectasis_resid_bf16.npz"
[ -f "$RESULTS/saturation_check.json" ] || { echo "FATAL: exploratory run missing, nothing to hold out"; exit 1; }

# The first confirmatory run claimed out-of-sample while excluding nothing, so verify the
# hold-out is real BEFORE burning the GPU rather than discovering it in review afterwards.
python3 -c "
import json,sys
sat=json.load(open('$RESULTS/saturation_check.json'))
used=sat.get('cases_used')
if not used: sys.exit('FATAL: saturation_check.json has no cases_used; hold-out would be a no-op')
print(f'hold-out is real: {len(used)} exploratory cases will be excluded')
" || exit 1

echo "=== #405 CONFIRMATORY RE-RUN: window 0.125-0.5x, n=2000, genuinely out-of-sample ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python3 scripts/run_lens_arbitration_steering.py \
    --selection "$RESULTS/pooled_selection.json" \
    --exclude "$RESULTS/saturation_check.json" \
    --pairs-dir "$WORK/pairs" \
    --manifest-dir "$WORK/manifests" \
    --train-store "$TRAIN_STORE" \
    --direction-layer 41 \
    --scales 0.125 0.25 0.5 \
    --sample 2000 \
    --seed 1 \
    --out "$RESULTS/confirmatory.json" \
    2>&1 | tee -a "$WORK/logs/confirmatory405rerun_${SLURM_JOB_ID}.log"

echo "DONE $(date)"

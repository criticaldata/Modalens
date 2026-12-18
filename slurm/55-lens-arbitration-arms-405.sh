#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-405-arms
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-405/slurm/logs/arms405_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-405/slurm/logs/arms405_%j.err
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1

# EXP-M50 #405: the four-arm causal arbitration between the two lenses' commitment layers.
#
# Sample size is pre-registered here rather than chosen after seeing results: 1000 questions,
# stratified proportionally by finding, seed 0, drawn from the 3333-question pool. A paired
# binary contrast is powered by its DISCORDANT pairs rather than by n, so a few hundred is
# enough to detect any asymmetry large enough to change which lens the project reports. The
# remaining 2333 buy precision on differences too small to act on, at 3x the cost on a shared
# cluster.
#
# Scales stay moderate (1x, 2x, 4x) on purpose. #392 showed that pushing to 40-80x produces
# flip rates that track degradation almost exactly, which is the model falling over rather
# than being steered. The degradation measurement here marks where that starts rather than
# assuming a scale is safe.
#
# ~1000 cases x 3 scales x 4 arms + 1 baseline each = roughly 13k forward passes.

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
python3 -c "from modalens.residual_dtype import STORAGE_KIND; print('storage:', STORAGE_KIND)" \
  || { echo "FATAL: #403 fix absent"; exit 1; }

trap 'echo "[$(date)] preempted, requeueing"; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1

TRAIN_STORE="$WORK/stores/mimic_train_atelectasis_resid_bf16.npz"
SELECTION="$RESULTS/pooled_selection.json"

[ -f "$TRAIN_STORE" ] || { echo "FATAL: train store missing: $TRAIN_STORE"; exit 1; }
[ -f "$SELECTION" ]   || { echo "FATAL: pooled selection missing: $SELECTION"; exit 1; }

# The direction is fitted on this store, so refuse to proceed if it is not #403-clean: a
# legacy float16 store holds inf above layer 50 and would yield a silently meaningless vector
# at exactly the depths this experiment injects at.
python3 scripts/audit_residual_stores.py "$TRAIN_STORE" --json "$RESULTS/train_store_audit.json" \
  || { echo "FATAL: train residual store is not clean, refusing to fit a direction on it"; exit 1; }

echo "=== #405 four-arm arbitration ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python3 scripts/run_lens_arbitration_steering.py \
    --selection "$SELECTION" \
    --pairs-dir "$WORK/pairs" \
    --manifest-dir "$WORK/manifests" \
    --train-store "$TRAIN_STORE" \
    --direction-layer 41 \
    --scales 1.0 2.0 4.0 \
    --sample 1000 \
    --seed 0 \
    --out "$RESULTS/arbitration_summary.json" \
    2>&1 | tee -a "$WORK/logs/arbitration405_${SLURM_JOB_ID}.log"

echo "DONE $(date)"

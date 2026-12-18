#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-408-sub
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-408/slurm/logs/sub408_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-408/slurm/logs/sub408_%j.err
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1

# EXP-M54 #408: does a nonlinear direction steer better than difference-of-means?
#
# UNBLOCKED. The gate was probe generalisation, and it passed on a patient-grouped held-out
# split: linear AUROC 0.665, MLP 0.704, both clear of the 0.60 bar, with MLP > linear as #93
# predicted. So D2/D3 carry real signal and the striking result that difference-of-means is
# nearly orthogonal to both (-0.019, -0.016) is not an artefact of memorising probes.
#
# Four arms at one layer: D1 difference-of-means, D2 linear-probe weights, D3 MLP gradient,
# plus a magnitude-matched random null. Primary endpoint is SELECTIVE flip (flip minus
# degradation), never raw flip, for the reason #392 made concrete.
#
# ~500 cases x 4 scales x 4 arms + baselines = roughly 9k forward passes.

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS-408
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
mkdir -p "$REPO/slurm/logs" "$REPO/results/mimic-cxr/408-nonlinear-direction"

echo "commit: $(git -C "$REPO" rev-parse HEAD)"
trap 'echo "[$(date)] preempted, requeueing"; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python3 scripts/nonlinear_steering_direction.py \
    --train-store "$WORK/stores/mimic_train_atelectasis_resid_bf16.npz" \
    --manifest "$WORK/manifests/mimic_train_atelectasis.csv" \
    --pairs "$WORK/pairs/mimic_test_atelectasis.json" \
    --test-manifest "$WORK/manifests/mimic_test_atelectasis.csv" \
    --layer 20 \
    --scales 0.03125 0.0625 0.125 0.25 0.5 \
    --sample 500 \
    --seed 0 \
    --out "$REPO/results/mimic-cxr/408-nonlinear-direction/summary_subsaturation.json" \
    2>&1 | tee -a "$WORK/logs/sub408_${SLURM_JOB_ID}.log"

echo "DONE $(date)"

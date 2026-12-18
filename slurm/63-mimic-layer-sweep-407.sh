#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=05:00:00
#SBATCH --job-name=mdl-407-sweep
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-407/slurm/logs/sweep407_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-407/slurm/logs/sweep407_%j.err
#SBATCH --gres=gpu:h200:1

# EXP-M53 #407: is the commitment layer the best injection point on MIMIC?
#
# mit_normal_gpu, not mit_preemptable: #405's confirmatory was preempted 30 minutes in and
# requeued from scratch, and a multi-hour sweep does not belong on the preemptable partition.
#
# Cost: ~23 swept layers x 3 sub-saturation scales x 2 arms x 200 cases, plus one baseline
# forward per case. Roughly 28k forwards.

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS-407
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
RESULTS="$REPO/results/mimic-cxr/407-layer-efficacy"
mkdir -p "$REPO/slurm/logs" "$RESULTS"

echo "commit: $(git -C "$REPO" rev-parse HEAD)"
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

TRAIN_STORE="$WORK/stores/mimic_train_atelectasis_resid_bf16.npz"
TEST_STORE="$WORK/stores/perfinding_atelectasis_test_n3199_27b_resid_bf16.npz"
python3 scripts/audit_residual_stores.py "$TRAIN_STORE" --json "$RESULTS/train_store_audit.json" \
  || { echo "FATAL: train store not #403-clean, refusing to fit directions on it"; exit 1; }

python3 scripts/mimic_steering_layer_sweep.py \
    --train-store "$TRAIN_STORE" \
    --test-store "$TEST_STORE" \
    --pairs "$WORK/pairs/mimic_test_atelectasis.json" \
    --manifest "$WORK/manifests/mimic_test_atelectasis.csv" \
    --scales 0.03 0.125 0.25 \
    --layer-stride 3 \
    --pinned 20 41 \
    --sample 200 \
    --seed 0 \
    --out "$RESULTS/summary.json" \
    2>&1 | tee -a "$WORK/logs/sweep407_${SLURM_JOB_ID}.log"

echo "DONE $(date)"

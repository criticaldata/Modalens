#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --job-name=mdl-412-shard
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-412/slurm/logs/ml412shard_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-412/slurm/logs/ml412shard_%A_%a.err
#SBATCH --requeue

# #412 / #440: the 600-case multi-label commitment run, split across the whole GPU quota.
#
# The unsharded version (slurm/65-...) took 52:48 on one h200 for 600 cases, and it is the run a
# reviewer question sends back to the cluster. Six shards of 100 put the same cohort on all six
# GPUs the project can hold at once (mit_normal_gpu caps at 2, mit_preemptable at 4), so the
# turnaround is model-load plus about ten minutes rather than an hour.
#
# PARTITION AND GRES ARE SET AT SUBMIT TIME, not here, because the GPU type is per partition:
#   sbatch --partition=mit_normal_gpu  --gres=gpu:h200:1 --time=02:00:00 --array=0-1 slurm/66-...
#   sbatch --partition=mit_preemptable --gres=gpu:h100:1 --time=04:00:00 --array=2-5 slurm/66-...
# Never a bare gpu:1: l40s is 48GB and the 27B does not fit.
#
# The array index IS the shard index, so the two submissions cover 0-5 exactly once between
# them. Each shard writes only its own per-case records and a meta file; the aggregate is
# computed once, on CPU, by --from-per-case. A per-shard summary would be a statistic over a
# sixth of the cohort that reads like the real one.

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS-412
WORK=/orcd/pool/005/sebasmos/modalens-runs
NUM_SHARDS="${NUM_SHARDS:-6}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"

# mit_preemptable sends USR1 before SIGTERM: requeue rather than lose the shard.
trap 'echo "[$(date)] preemption signal, requeueing $SLURM_JOB_ID"; \
      scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1

module load miniforge/24.3.0-0
module load cuda/12.9.1
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
export HF_HOME=/home/sebasmos/orcd/pool/.huggingface
export TRANSFORMERS_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
source activate modalens
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
RESULTS="$REPO/results/mimic-cxr/412-multilabel-commitment-sharded"
mkdir -p "$REPO/slurm/logs" "$RESULTS"
OUT="$RESULTS/summary.json"
DONE="$RESULTS/summary_shard${SHARD}of${NUM_SHARDS}_per_case.json"

# A requeued shard that already finished must not spend a second GPU hour redoing itself.
if [ -s "$DONE" ]; then
  echo "shard $SHARD already complete at $DONE, nothing to do"
  exit 0
fi

echo "commit: $(git -C "$REPO" rev-parse HEAD)"
echo "shard $SHARD of $NUM_SHARDS, partition ${SLURM_JOB_PARTITION:-unknown}"
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python3 scripts/mimic_multilabel_commitment_412.py \
    --pairs "$WORK/pairs/mimic_test.json" \
    --stores-dir "$WORK/stores" \
    --split test \
    --variant 27b \
    --sample 600 \
    --seed 0 \
    --max-new-tokens 96 \
    --shard "$SHARD" \
    --num-shards "$NUM_SHARDS" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/ml412shard_${SLURM_JOB_ID}.log"

echo "DONE $(date)"

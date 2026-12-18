#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-405-trres
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-405/slurm/logs/trres405_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-405/slurm/logs/trres405_%j.err
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1

# EXP-M50 #405: re-cache TRAIN-split residuals under the #403 bfloat16 fix, so the
# difference-of-means steering direction can be fitted at the layers this experiment injects at.
#
# Why this is on the critical path rather than optional: the existing train residual store
# (ablation_27b-train-resid_train_n976.npz) is a legacy float16 store and carries inf from
# layer 51 up. The pooled arbitration set injects at a median layer of 47 with a max of 60,
# and 2512 of 3333 cases (75.4%) have at least one arm at layer >= 51. Fitting a direction
# there on the legacy store would standardize inf to nan and produce a silently meaningless
# vector, which is the exact #403 failure mode.
#
# Train split, so it is disjoint from the test cohort the arbitration cases come from
# (verified: zero case_id overlap). Fitting the direction on the cases being steered would
# leak.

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
mkdir -p "$WORK"/{stores,logs,flags} "$REPO/slurm/logs"

echo "commit: $(git -C "$REPO" rev-parse HEAD)"
python3 -c "from modalens.residual_dtype import STORAGE_KIND; print('storage:', STORAGE_KIND)" \
  || { echo "FATAL: #403 fix absent from this tree"; exit 1; }

trap 'echo "[$(date)] preempted, requeueing"; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1

TAG="mimic_train_atelectasis_resid_bf16"
FLAG="$WORK/flags/.done_$TAG"
[ -f "$FLAG" ] && { echo "$TAG already cached"; exit 0; }

PAIRS="$WORK/pairs/mimic_train_atelectasis.json"
OUT="$WORK/stores/${TAG}.npz"
[ -f "$PAIRS" ] || { echo "FATAL: pairs missing: $PAIRS"; exit 1; }

echo "=== #405 train residual re-cache (bfloat16) ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

modalens cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --out "$OUT" \
    --answers yes no \
    --model google/medgemma-27b-it \
    --revision 2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f \
    --read-layer 41 \
    --device-map auto \
    --limit 976 \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

# Refuse to flag this done unless the store is actually clean at every layer: the whole point
# is to have a direction fittable at layers 51-60, so a store still corrupt there is useless.
python3 scripts/audit_residual_stores.py "$OUT" --json "$WORK/logs/${TAG}_audit.json"

touch "$FLAG"
echo "DONE $(date)"

#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-404-seed
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-404/slurm/logs/seed404_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-404/slurm/logs/seed404_%A_%a.err
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1
#SBATCH --array=0-4

# EXP-M51 #404: train one tuned lens per seed, then emit readouts for that seed over the
# SAME frozen MIMIC test cohort, so commitment layers are comparable across seeds.
#
# Only the training seed varies. Data, hyperparameters, corpus and evaluation cohort are
# held fixed, because the question is precisely how much of #91's r = -0.09 is attributable
# to the one thing that differs between two trainings of the same lens.
#
# Array 0-4 = seeds 0..4. Each task takes one h100.
#
# REPO is pinned to this worktree on purpose: lib-common.sh hardcodes REPO to the shared
# tree and cd's into it, and that tree sits on another branch. Sourcing it would train
# against different code than this branch's, while still reporting success.

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS-404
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
mkdir -p "$WORK"/{stores,lens,logs,flags} "$REPO/slurm/logs"

SEED="${SLURM_ARRAY_TASK_ID:-0}"
MODEL="google/medgemma-27b-it"
REVISION="2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
READ_LAYER=41

echo "=== provenance ==="
echo "commit: $(git -C "$REPO" rev-parse HEAD)"
echo "branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
python3 -c "import modalens; print('modalens from:', modalens.__file__)"
# this branch inherits #403's storage fix; refuse to run if it is somehow absent, since a
# lens trained against float16-corrupted residuals is not the experiment being asked for
python3 -c "from modalens.residual_dtype import STORAGE_KIND; print('storage:', STORAGE_KIND)" \
  || { echo "FATAL: #403 fix missing from this tree"; exit 1; }

trap 'echo "[$(date)] preempted, requeueing $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1

TAG="tunedlens_seed${SEED}"
LENS_OUT="$WORK/lens/mimic_tunedlens_seed${SEED}"
STORE_OUT="$WORK/stores/mimic_tunedlens_test_seed${SEED}.npz"
PAIRS="$WORK/pairs/mimic_test_atelectasis.json"

[ -f "$PAIRS" ] || { echo "FATAL: pairs missing: $PAIRS"; exit 1; }

# ---- stage 1: train this seed's lens (skip if already trained) ----
if [ -f "$WORK/flags/.done_${TAG}_train" ]; then
  echo "seed $SEED lens already trained, skipping training"
else
  echo "=== training tuned lens, seed $SEED ==="
  date
  python3 scripts/train_medgemma_tuned_lens.py \
      --model "$MODEL" \
      --revision "$REVISION" \
      --seed "$SEED" \
      --out "$LENS_OUT" \
      2>&1 | tee -a "$WORK/logs/${TAG}_train_${SLURM_JOB_ID}.log"
  touch "$WORK/flags/.done_${TAG}_train"
fi

# The readout stage points at checkpoints/best, so a training run that finished without
# producing it would otherwise fail deep inside the cache stage with a confusing error.
[ -d "$LENS_OUT/checkpoints/best" ] || {
  echo "FATAL: no checkpoints/best under $LENS_OUT after training seed $SEED"; exit 1; }

# ---- stage 2: readouts for this seed over the shared frozen cohort ----
if [ -f "$WORK/flags/.done_${TAG}_cache" ]; then
  echo "seed $SEED readouts already cached, skipping"
else
  echo "=== caching tuned-lens readouts, seed $SEED ==="
  date
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  modalens cache \
      --dataset mimic-cxr \
      --pairs "$PAIRS" \
      --out "$STORE_OUT" \
      --answers yes no \
      --model "$MODEL" \
      --revision "$REVISION" \
      --read-layer "$READ_LAYER" \
      --device-map auto \
      --limit 3199 \
      --lens "$LENS_OUT/checkpoints/best" \
      --no-residuals \
      2>&1 | tee -a "$WORK/logs/${TAG}_cache_${SLURM_JOB_ID}.log"
  touch "$WORK/flags/.done_${TAG}_cache"
fi

echo "DONE seed $SEED $(date)"

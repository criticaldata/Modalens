#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-411-base
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-411/slurm/logs/base411_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-411/slurm/logs/base411_%A_%a.err
#SBATCH --gres=gpu:h200:1
#SBATCH --array=0-1

# EXP-M57 #411: cache the MIMIC test cohort under BASE Gemma-3-27B, to compare against the
# existing MedGemma-27B store and ask whether medical finetuning causes the image-ignoring
# rate or merely inherits it.
#
# Sharded 2 ways because this runs on mit_normal_gpu, which caps at 6h wall time and can
# lose in-flight work on TIMEOUT (the completion flag only protects against preemption). Two
# ~1600-case shards each finish well inside the window; the alternative, one 3199-case job,
# is exactly the shape that gets killed at the 6h boundary with nothing to resume from.
# h200 is the right GPU type here: mit_normal_gpu has 104 h200 against 4 h100.
#
# Base Gemma-3-27B has the same 62-layer architecture as MedGemma-27B, so read layer 41
# matches and the two stores are directly comparable layer for layer.
#
# REPO is pinned to this worktree: lib-common.sh hardcodes REPO to the shared tree and cd's
# into it, and that tree is on another branch.

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS-411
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

SHARD="${SLURM_ARRAY_TASK_ID:-0}"
N_SHARDS=2
MODEL="google/gemma-3-27b-it"
# base Gemma-3-27B, no medical finetuning; pinned revision from 14-per-finding-cache.sh
REVISION="005ad3404e59d6023443cb575daa05336842228a"
READ_LAYER=41

echo "=== provenance ==="
echo "commit: $(git -C "$REPO" rev-parse HEAD)"
echo "branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
python3 -c "import modalens; print('modalens from:', modalens.__file__)"

TAG="mimic_basegemma27b_test_shard${SHARD}of${N_SHARDS}"
FLAG="$WORK/flags/.done_$TAG"
[ -f "$FLAG" ] && { echo "$TAG already cached, skipping"; exit 0; }

PAIRS="$WORK/pairs/mimic_test_atelectasis_shard${SHARD}of${N_SHARDS}.json"
OUT="$WORK/stores/${TAG}.npz"
[ -f "$PAIRS" ] || { echo "FATAL: shard pairs missing: $PAIRS"; exit 1; }

echo "=== #411 base-Gemma cache: shard $SHARD of $N_SHARDS, model=$MODEL ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --no-residuals: this experiment compares readouts (image-ignoring rate, commitment depth),
# and the residual stream would add ~1.3 MB/case against a quota already past half. The
# readouts carry everything the comparison needs.
modalens cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --out "$OUT" \
    --answers yes no \
    --model "$MODEL" \
    --revision "$REVISION" \
    --read-layer "$READ_LAYER" \
    --device-map auto \
    --no-residuals \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

touch "$FLAG"
echo "DONE shard $SHARD $(date)"

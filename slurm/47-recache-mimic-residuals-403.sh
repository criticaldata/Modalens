#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-403-recache
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-403/slurm/logs/recache403_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-403/slurm/logs/recache403_%A_%a.err
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1
#SBATCH --array=0-1

# #403: re-cache the MIMIC residual stores under the bfloat16 storage fix.
#
# The committed float16 stores carry inf at 27B layers 50-60 and 4B layers 28-32 (measured,
# see results/mimic-cxr/403-residual-overflow-audit/pre_fix_audit.json). This re-runs the
# same cases through the same model to produce stores whose deep layers are usable.
#
# Task 0 = 27B, task 1 = 4B. One h100 each, so this occupies 2 of the 4 mit_preemptable
# slots and leaves room for the #404/#411 runs alongside.
#
# IMPORTANT: this job deliberately does NOT source the shared lib-common.sh REPO. That file
# hardcodes REPO to the shared working tree and cd's into it, and the shared tree sits on a
# different branch. A job launched from here would then run main's code, silently re-caching
# with the very float16 cast this is meant to fix, and the output would look successful. The
# worktree path is pinned explicitly instead.

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS-403
WORK=/orcd/pool/005/sebasmos/modalens-runs
SHARED=/orcd/pool/006/lceli_shared/data

module load miniforge/24.3.0-0
module load cuda/12.9.1
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
export HF_HOME=/home/sebasmos/orcd/pool/.huggingface
export TRANSFORMERS_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
source activate modalens
cd "$REPO"
# the worktree's own package must win over the editable install pointing at the shared tree
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
mkdir -p "$WORK"/{stores,logs,flags} "$REPO/slurm/logs"

# Prove which code is actually running before spending a GPU-hour on it.
echo "=== provenance ==="
echo "commit: $(git -C "$REPO" rev-parse HEAD)"
echo "branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
python3 -c "import modalens, sys; print('modalens from:', modalens.__file__)"
python3 -c "
from modalens.residual_dtype import STORAGE_KIND
print('storage kind:', STORAGE_KIND)
" || { echo "FATAL: residual_dtype missing, this is not the #403 tree"; exit 1; }

trap 'echo "[$(date)] preempted, requeueing $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1

case "${SLURM_ARRAY_TASK_ID:-0}" in
  0) MODEL="google/medgemma-27b-it"
     REVISION="2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
     READ_LAYER=41; SLUG=27b ;;
  1) MODEL="google/medgemma-4b-it"
     REVISION="290cda5eeccbee130f987c4ad74a59ae6f196408"
     READ_LAYER=22; SLUG=4b ;;
  *) echo "unknown array task"; exit 1 ;;
esac

FINDING=atelectasis
SPLIT=test
LIMIT=3199
# New name, not an overwrite: the legacy float16 store is the "before" half of this issue's
# before/after evidence and must survive. Same convention #398 used for superseded records.
TAG="perfinding_${FINDING}_${SPLIT}_n${LIMIT}_${SLUG}_resid_bf16"
FLAG="$WORK/flags/.done_$TAG"
[ -f "$FLAG" ] && { echo "$TAG already cached, skipping"; exit 0; }

MANIFEST="$WORK/manifests/mimic_${SPLIT}_${FINDING}.csv"
PAIRS="$WORK/pairs/mimic_${SPLIT}_${FINDING}.json"
OUT="$WORK/stores/${TAG}.npz"

# The manifest and pairs are (split, finding)-dependent only, so the existing ones are the
# correct inputs: reusing them is what makes this a re-cache of the SAME cases rather than a
# different experiment wearing the same name.
[ -f "$MANIFEST" ] || { echo "FATAL: manifest missing: $MANIFEST"; exit 1; }
[ -f "$PAIRS" ]    || { echo "FATAL: pairs missing: $PAIRS"; exit 1; }

echo "=== #403 re-cache: model=$MODEL layer=$READ_LAYER out=$OUT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

modalens cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --out "$OUT" \
    --answers yes no \
    --model "$MODEL" \
    --revision "$REVISION" \
    --read-layer "$READ_LAYER" \
    --device-map auto \
    --limit "$LIMIT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

# The point of the whole exercise: verify the new store is actually clean before flagging
# it done. A re-cache that silently reproduced the corruption would otherwise be recorded
# as a success and read as trustworthy.
python3 scripts/audit_residual_stores.py "$OUT" \
    --json "$WORK/logs/${TAG}_audit.json"

touch "$FLAG"
echo "DONE $(date)"

#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --job-name=mdl-cache-tr01
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cache-tr01_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cache-tr01_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-2

# EXP-M02 / TR-01 #16: cache MedGemma-27B decoder residuals at all 62 layers for BOTH
# the concordant and discordant condition. The heavy fan-out and the artifact everything
# downstream reads (trajectory, probes, NLA, steering).
#
# Sharded as a job array over the three splits so it fills up to 3 preemptable slots:
#   array task 0 -> train, 1 -> val, 2 -> test
# Each shard is independently resumable: if preempted it requeues and skips finished splits.
#
# LANE SPLIT: @sebasmos runs this array. @felipeocampoos runs 20-* / 21-* concurrently.
#
# Set LENS_RESOURCE to the GL-03 checkpoint once 11-lens-train-gl03.sh finishes. Until
# then this runs the LOGIT-lens path (the proven PR #72 route), which is a valid sanity
# pass but NOT the paper number.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

SPLITS=(train val test)
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}
LIMIT="${LIMIT:-}"                      # set e.g. LIMIT=200 for a fast first pass
TAG="cache_${SPLIT}${LIMIT:+_n$LIMIT}"

if is_done "$TAG"; then echo "$TAG already cached, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
[ -f "$PAIRS" ] || { echo "missing $PAIRS; run 10-mimic-manifest-and-pairs.sh first"; exit 1; }

OUT="$WORK/stores/mimic_${SPLIT}${LIMIT:+_n$LIMIT}.npz"
echo "=== caching residuals: split=$SPLIT pairs=$PAIRS -> $OUT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

modalens cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --out "$OUT" \
    --answers yes no \
    --read-layer 41 \
    --device-map auto \
    ${LIMIT:+--limit $LIMIT} \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

echo "=== disk check (residuals are the big artifact) ==="
du -sh "$WORK/stores" 2>/dev/null || true
df -h /orcd/pool/005 | tail -1

mark_done "$TAG"
echo "DONE $(date)"

#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-cache-tunedlens
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cache-tunedlens_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cache-tunedlens_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# #165: re-cache the MIMIC test split under the GL-03 tuned lens (best checkpoint from the
# escalation run, #243), so scripts/analyze_commitment.py can report the headline commitment
# layer, flip rate, and image-ignoring rate under the calibrated readout, side by side with
# the committed logit-lens numbers. Test split only and --no-residuals first: the commitment
# layer only needs the per-layer readout, not the residual stream (the residual is what
# steering/probing need, neither of which #165 asks for).

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts modalens/cli.py modalens/lens.py scripts/analyze_commitment.py

LENS="${LENS:?set LENS to the tuned-lens checkpoint dir, e.g. .../checkpoints/best}"
SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-}"
TAG="cache_tunedlens_${SPLIT}${LIMIT:+_n$LIMIT}"

if is_done "$TAG"; then echo "$TAG already cached, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
[ -f "$PAIRS" ] || { echo "missing $PAIRS"; exit 1; }

OUT="$WORK/stores/mimic_tunedlens_${SPLIT}${LIMIT:+_n$LIMIT}.npz"
echo "=== #165: caching MIMIC $SPLIT under tuned lens $LENS -> $OUT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

modalens cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --out "$OUT" \
    --answers yes no \
    --lens "$LENS" \
    --read-layer 41 \
    --device-map auto \
    --no-residuals \
    ${LIMIT:+--limit $LIMIT} \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

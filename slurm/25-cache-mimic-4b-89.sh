#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-cache-4b-89
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cache-4b-89_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cache-4b-89_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# #89: MedGemma-4B commitment headline under logit lens AND the #24-trained tuned lens, on the
# same MIMIC test pairs as the 27B run (#165), so the relative-depth comparison in #89 is
# tuned-lens on both scales, not tuned-27B vs logit-4B.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts modalens/cli.py scripts/analyze_commitment.py

READOUT="${READOUT:?set READOUT to 'logit' or 'tuned'}"
LENS="${LENS:-}"
SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-}"
TAG="cache_4b_${READOUT}_${SPLIT}${LIMIT:+_n$LIMIT}"

if is_done "$TAG"; then echo "$TAG already cached, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
[ -f "$PAIRS" ] || { echo "missing $PAIRS"; exit 1; }

OUT="$WORK/stores/mimic_4b_${READOUT}_${SPLIT}${LIMIT:+_n$LIMIT}.npz"
echo "=== #89: caching MIMIC $SPLIT under 4B $READOUT lens -> $OUT ==="
date

LENS_ARGS=()
if [ "$READOUT" = "tuned" ]; then
  [ -n "$LENS" ] || { echo "READOUT=tuned requires LENS"; exit 1; }
  LENS_ARGS=(--lens "$LENS")
fi

modalens cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --out "$OUT" \
    --answers yes no \
    --model google/medgemma-4b-it \
    --revision 290cda5eeccbee130f987c4ad74a59ae6f196408 \
    --read-layer 41 \
    --device-map cuda:0 \
    --no-residuals \
    "${LENS_ARGS[@]}" \
    ${LIMIT:+--limit $LIMIT} \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

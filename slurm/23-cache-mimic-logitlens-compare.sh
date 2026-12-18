#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-cache-logitcmp
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cache-logitcmp_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cache-logitcmp_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# #165: logit-lens companion to 22-cache-mimic-tuned-lens.sh, same pairs file, same code path,
# no --lens, so the two stores differ only in readout method and can be compared directly.
# The committed paper headline (59/62) was measured on a different 976-case cohort
# (ablation_medgemma27b-testfull2_test_n976.npz), not this 3199-case pairs file, so a fair
# side-by-side with the tuned-lens run needs this run too, not the old committed number.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts modalens/cli.py scripts/analyze_commitment.py

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-}"
TAG="cache_logitcmp_${SPLIT}${LIMIT:+_n$LIMIT}"

if is_done "$TAG"; then echo "$TAG already cached, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
[ -f "$PAIRS" ] || { echo "missing $PAIRS"; exit 1; }

OUT="$WORK/stores/mimic_logitcmp_${SPLIT}${LIMIT:+_n$LIMIT}.npz"
echo "=== #165: caching MIMIC $SPLIT under logit lens (comparison arm) -> $OUT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

modalens cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --out "$OUT" \
    --answers yes no \
    --read-layer 41 \
    --device-map auto \
    --no-residuals \
    ${LIMIT:+--limit $LIMIT} \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

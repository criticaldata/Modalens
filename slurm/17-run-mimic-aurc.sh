#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-aurc
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/aurc_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/aurc_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1

# h100, not h200: h200 is the scarcest type on this cluster and these jobs sat in Resources
# pending behind it. MedGemma-27B fits an H100 80GB (verified: jobs 18592788/18592809 both
# COMPLETED). Do not widen to a bare gpu:1, l40s is 48GB and OOMs the 27B.

# EXP-M50 #161: MIMIC abstention/AURC on real generations. Same recipe as SLAKE #174
# (PR #214), probe layer fixed to 20 (the paper's commitment layer) instead of picking
# by best train AUROC, which is what silently landed #214 on the embedding layer.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

FINDING="${FINDING:-atelectasis}"
SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-150}"
PROBE_LAYER="${PROBE_LAYER:-20}"
SEED="${SEED:-0}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"

TAG="aurc_${FINDING}_${SPLIT}_n${LIMIT}_seed${SEED}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

STORE="$WORK/stores/perfinding_${FINDING}_${SPLIT}_n3199_27b_resid.npz"
PAIRS="$WORK/pairs/mimic_${SPLIT}_${FINDING}.json"
OUT="$WORK/results/aurc/${TAG}.json"

echo "=== EXP-M50 #161: finding=$FINDING split=$SPLIT limit=$LIMIT seed=$SEED ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_mimic_aurc.py \
    --store "$STORE" \
    --pairs "$PAIRS" \
    --model "$MODEL" \
    --revision "$REVISION" \
    --probe-layer "$PROBE_LAYER" \
    --seed "$SEED" \
    --limit "$LIMIT" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

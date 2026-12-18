#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-steer
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/steer_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/steer_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1

# h100, not h200: h200 is the scarcest type on this cluster and these jobs sat in Resources
# pending behind it. MedGemma-27B fits an H100 80GB (verified: jobs 18592788/18592809 both
# COMPLETED). Do not widen to a bare gpu:1, l40s is 48GB and OOMs the 27B.

# EXP-M50 #160: real MIMIC steering intervention. Real forward-pass hook, not a cached-residual
# reprojection: IV-01 direction from the cached readout store, IV-02/03 scale sweep targeted vs
# global, IV-04 degradation on already-correct cases, CT-01 random-direction null alongside.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

FINDING="${FINDING:-atelectasis}"
SPLIT="${SPLIT:-test}"
LAYER="${LAYER:-20}"
LIMIT="${LIMIT:-150}"
# Layer-20 residual norm on real MIMIC cases is ~12,300 (mean over 150 atelectasis cases);
# scale must be a real fraction of that or the added vector is noise. Default sweep spans
# ~0% to ~50% of the mean residual norm.
SCALES="${SCALES:-0:500:1500:3000:6000}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"

TAG="steer_${FINDING}_${SPLIT}_L${LAYER}_n${LIMIT}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

STORE="$WORK/stores/perfinding_${FINDING}_${SPLIT}_n3199_27b_resid.npz"
PAIRS="$WORK/pairs/mimic_${SPLIT}_${FINDING}.json"
OUT="$WORK/results/steering/${TAG}.json"

echo "=== EXP-M50 #160: finding=$FINDING split=$SPLIT layer=$LAYER limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_mimic_steering.py \
    --store "$STORE" \
    --pairs "$PAIRS" \
    --model "$MODEL" \
    --revision "$REVISION" \
    --layer "$LAYER" \
    --scales "$SCALES" \
    --limit "$LIMIT" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

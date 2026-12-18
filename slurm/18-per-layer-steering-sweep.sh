#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-layersweep
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/layersweep_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/layersweep_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-8
#SBATCH --gres=gpu:h100:1

# h100, not h200: h200 is the scarcest type on this cluster and these jobs sat in Resources
# pending behind it. MedGemma-27B fits an H100 80GB (verified: jobs 18592788/18592809 both
# COMPLETED). Do not widen to a bare gpu:1, l40s is 48GB and OOMs the 27B.

# EXP-M39 #94: per-layer steering efficacy sweep. Is layer 20 actually the best place to
# intervene, or did we guess a plausible layer? Applies the same difference-of-means
# direction at EACH of several intervention layers independently and reports flip rate and
# degradation as a function of layer, with the commitment layer (20) marked.
#
# Reuses run_mimic_steering.py unchanged: it already takes --layer, computes the direction
# from that layer's cached residuals, and runs the CT-01 random-direction null alongside.
# One array task per layer, so SLURM backfills the next layer the instant one finishes.
#
# MedGemma-27B has 62 decoder blocks. Sweeping all 62 at ~13 min/layer/finding is more GPU
# than the M1 deadline allows, so this samples the depth at 9 points spanning embedding to
# late-decoder, bracketing layer 20 tightly (16/20/24) since that is the claim under test.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

LAYERS=(0 4 8 12 16 20 24 32 41)
LAYER="${LAYERS[$SLURM_ARRAY_TASK_ID]}"

FINDING="${FINDING:-atelectasis}"
SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-150}"
# Residual norm grows with depth, so a scale sweep fixed in ABSOLUTE units is a large
# perturbation early and a negligible one late, confounding intervention layer with
# perturbation strength. These are therefore FRACTIONS of each layer's own mean residual
# norm (--scales-relative), which is what makes the layers comparable. The fractions match
# the absolute layer-20 sweep in 16-run-mimic-steering.sh, where the norm is ~12,300.
SCALES="${SCALES:-0:0.04:0.12:0.24:0.49}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"

# "rel" in the tag: these are norm-relative sweeps and must NOT collide with the absolute-scale
# per-finding results 16-run-mimic-steering.sh already wrote as steer_<finding>_<split>_L20_n150.
TAG="steerrel_${FINDING}_${SPLIT}_L${LAYER}_n${LIMIT}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

STORE="$WORK/stores/perfinding_${FINDING}_${SPLIT}_n3199_27b_resid.npz"
PAIRS="$WORK/pairs/mimic_${SPLIT}_${FINDING}.json"
OUT="$WORK/results/steering/${TAG}.json"

if [ ! -f "$STORE" ]; then
  echo "ERROR: no residual store at $STORE; run 14-per-finding-cache.sh with NO_RESIDUALS=0 first" >&2
  exit 1
fi

echo "=== EXP-M39 #94: finding=$FINDING split=$SPLIT LAYER=$LAYER limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_mimic_steering.py \
    --store "$STORE" \
    --pairs "$PAIRS" \
    --model "$MODEL" \
    --revision "$REVISION" \
    --layer "$LAYER" \
    --scales "$SCALES" \
    --scales-relative \
    --limit "$LIMIT" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

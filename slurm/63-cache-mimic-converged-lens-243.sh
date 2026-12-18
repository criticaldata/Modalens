#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-243-lenscache
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-243/slurm/logs/lenscache243_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-243/slurm/logs/lenscache243_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# #243 / #91 / #165: re-cache the MIMIC test split under a CONVERGED GL-03 tuned lens.
#
# WHY THIS EXISTS. slurm/22-cache-mimic-tuned-lens.sh was written for exactly this and its
# header already says "best checkpoint from the escalation run, #243". It was never run with
# an escalated LENS. The committed MIMIC tuned-lens store, mimic_tunedlens_test.npz, was
# cached 2026-08-02 13:49 from a checkpoint it does not record, necessarily the 2k (val KL
# 195) or the 4k (176) since nothing later existed yet. The lenses behind #404's seed
# stability, mimic_tunedlens_seed{0..4}, are worse still: 100 steps, val KL 822, 139 seconds
# each, and their own run.json says "Bounded first training run; scale steps/corpus after
# validation." The scaling was done on 2026-08-02 and never applied here.
#
# Available on ORCD, from job 19505854:
#   steps_4000  best val KL 176.4 @ step 3000
#   steps_8000  best val KL 159.2 @ step 5000
#   steps_16000 best val KL 141.7 @ step 15000     <- the converged end of the ladder
#
# Val KL is still falling at 16k, so this is "the best lens we have", not "a converged lens".
# That is stated in the record rather than glossed.
#
# This script caches ONE checkpoint, chosen by STEPS, to its own store so the incumbent is
# left intact for comparison. Run it once per rung; the analysis is CPU and comes after.
#
# NOT a claim that the escalated lens is better for MIMIC. That is the question, and the
# pre-registered reading is below.
#
# PRE-REGISTERED READING, fixed before any output is inspected:
#   * Commitment depths move materially and #91's logit-vs-tuned r moves away from ~0 ->
#     the instrument disagreement in #91 was substantially a training artifact, and every
#     tuned-lens number in the project needs regenerating on the converged lens.
#   * Depths barely move and r stays near 0 -> the disagreement is real and survives
#     convergence, which STRENGTHENS #91 and #405 rather than weakening them.
#   * Either way #404's "zero training variance" is reinterpreted: five 100-step lenses being
#     bit-identical is a statement about a deterministic trainer at 100 steps, not about the
#     instrument.
# A null here is publishable and must not be followed by trying further checkpoints until
# something moves.

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS-243
WORK=/orcd/pool/005/sebasmos/modalens-runs
LENSROOT=$WORK/lens/medgemma-27b-wikitext103

STEPS="${STEPS:?set STEPS to 4000, 8000 or 16000}"
LENS="$LENSROOT/steps_${STEPS}/checkpoints/best"
[ -d "$LENS" ] || { echo "FATAL: no checkpoint at $LENS"; exit 1; }
[ -f "$LENS/params.pt" ] || { echo "FATAL: $LENS has no params.pt"; exit 1; }

module load miniforge/24.3.0-0
module load cuda/12.9.1
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
export HF_HOME=/home/sebasmos/orcd/pool/.huggingface
export TRANSFORMERS_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
source activate modalens
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
mkdir -p "$REPO/slurm/logs" "$WORK/logs"

echo "commit: $(git -C "$REPO" rev-parse HEAD)"
echo "branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
trap 'echo "[$(date)] preempted, requeueing"; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1

PAIRS="$WORK/pairs/mimic_test.json"
OUT="$WORK/stores/mimic_tunedlens_test_gl03_${STEPS}.npz"
[ -f "$PAIRS" ] || { echo "FATAL: missing $PAIRS"; exit 1; }

echo "=== #243: MIMIC test under GL-03 steps_${STEPS} -> $OUT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "
import json; d=json.load(open('$LENSROOT/steps_${STEPS}/run.json'))
m=d['metrics']; print(f\"lens: {m['num_steps']} steps, best val KL {m['best_val_kl']:.2f} at step {m['best_step']}\")"

# --no-residuals: commitment depth needs the per-layer readout only, and residuals are
# ~1.3MB/case against a POOL quota already at 85%.
python3 -m modalens.cli cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --out "$OUT" \
    --answers yes no \
    --lens "$LENS" \
    --read-layer 41 \
    --device-map auto \
    --no-residuals \
    2>&1 | tee -a "$WORK/logs/lenscache243_${STEPS}_${SLURM_JOB_ID}.log"

echo "DONE $(date)"
ls -la "$OUT"

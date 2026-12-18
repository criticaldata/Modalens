#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --job-name=mdl-405-tl
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-405/slurm/logs/tl405_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-405/slurm/logs/tl405_%A_%a.err
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1
#SBATCH --array=0-12

# EXP-M50 #405: widen the arbitration pool by caching TUNED-LENS readouts for the other 13
# findings, so the logit-vs-tuned commitment comparison can run on more than atelectasis.
#
# Why this is needed at all: the arbitration set came out at 36 cases, far below the 429 the
# issue assumed, because only cases that RECONVERGE under both lenses carry a real depth.
# Atelectasis alone does not supply enough of them.
#
# Why it costs GPU time, contrary to a first guess: every finding shares the same 3199 images,
# but each asks a DIFFERENT question, so the readouts genuinely differ (measured: the existing
# tuned-lens store agrees 77.5% with atelectasis and only 59.3% with cardiomegaly, which is
# what identifies it as the atelectasis store). Pairing one finding's tuned lens against
# another's logit lens would compare two different questions.
#
# What it does NOT need is retraining: the tuned lens is fitted on a text corpus, not per
# finding, so the SAME checkpoint is reused and only the readout pass is repeated.

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS-405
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

FINDINGS=(cardiomegaly consolidation edema enlarged_cardiomediastinum fracture lung_lesion \
          lung_opacity no_finding pleural_effusion pleural_other pneumonia pneumothorax \
          support_devices)
FINDING="${FINDINGS[${SLURM_ARRAY_TASK_ID:-0}]}"

MODEL="google/medgemma-27b-it"
REVISION="2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
READ_LAYER=41
LENS="$WORK/lens/mimic_tunedlens_seed0/checkpoints/best"

TAG="mimic_tunedlens_test_${FINDING}"
FLAG="$WORK/flags/.done_$TAG"
[ -f "$FLAG" ] && { echo "$TAG already cached, skipping"; exit 0; }

PAIRS="$WORK/pairs/mimic_test_${FINDING}.json"
OUT="$WORK/stores/${TAG}.npz"
[ -f "$PAIRS" ] || { echo "FATAL: pairs missing: $PAIRS"; exit 1; }
[ -d "$LENS" ]  || { echo "FATAL: lens checkpoint missing: $LENS"; exit 1; }

echo "=== #405 tuned-lens cache: finding=$FINDING ==="
echo "commit: $(git -C "$REPO" rev-parse HEAD)"
python3 -c "import modalens; print('modalens from:', modalens.__file__)"
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --no-residuals: the arbitration selector reads commitment layers off the readouts only.
# Residuals would add ~1.3 MB/case against a quota already past half, for nothing.
modalens cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --out "$OUT" \
    --answers yes no \
    --model "$MODEL" \
    --revision "$REVISION" \
    --read-layer "$READ_LAYER" \
    --device-map auto \
    --lens "$LENS" \
    --no-residuals \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

touch "$FLAG"
echo "DONE $FINDING $(date)"

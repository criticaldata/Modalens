#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-cache-abl
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cache-abl_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cache-abl_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# Model-ablation caching: same MIMIC pairs + same #131-correct prompt, different model.
# One script, two experiments (set MODEL + TAG on submit):
#   EXP-M33 #88: base Gemma-3-27B vs MedGemma-27B (does medical finetuning cause text dominance?)
#   EXP-M34 #89: MedGemma-4B vs 27B (model-scale commitment depth)
#
# Runs on the STANDARD partition (mit_normal_gpu, 6h guaranteed) so these 3 machines are
# separate from the 3 preemptable TR-01 caching slots -> 6 GPUs busy at once.
# Uses LIMIT (default 200) so a run finishes inside the 6h guaranteed window.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

MODEL="${MODEL:?set MODEL, e.g. google/gemma-3-27b-it or google/medgemma-4b-it}"
REVISION="${REVISION:-main}"
TAG="${TAG:?set TAG, e.g. base-gemma27b or medgemma4b}"
SPLIT="${SPLIT:-test}"                 # test split first: smallest, fastest signal
LIMIT="${LIMIT:-200}"
# read_layer is MODEL-SPECIFIC: it indexes the single NLA-snapshot layer, so it must be in
# bounds for THIS model's depth. MedGemma-27B/base Gemma-3-27B have 62 layers (NLA L41);
# MedGemma-4B has 34 layers, so 41 is out of bounds -- use ~2/3 depth (22). Caller can
# override with READ_LAYER. The all-layer residual is cached regardless of this value.
READ_LAYER="${READ_LAYER:-41}"
# NO_RESIDUALS=1 caches readouts only (concordant/discordant per layer) and skips the
# all-layer residual tensor. Readouts are ~KB per case; residuals are 62 x 5376 x fp16 x 2
# conditions, i.e. ~1.3 MB per case, so a full-pool run with residuals would blow the 1 TB
# pool quota (EXP-M57 #167). Use this for flip-rate / commitment-layer statistics at large N;
# keep residuals only for the subsample the probe and steering actually need.
NO_RESIDUALS="${NO_RESIDUALS:-0}"
RESID_FLAG=""
[ "$NO_RESIDUALS" = "1" ] && RESID_FLAG="--no-residuals"

FLAG="cache_abl_${TAG}_${SPLIT}_n${LIMIT}"
if is_done "$FLAG"; then echo "$FLAG already cached, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
[ -f "$PAIRS" ] || { echo "missing $PAIRS; run 10-mimic-manifest-and-pairs.sh first"; exit 1; }

OUT="$WORK/stores/ablation_${TAG}_${SPLIT}_n${LIMIT}.npz"
echo "=== ablation cache: model=$MODEL tag=$TAG split=$SPLIT limit=$LIMIT -> $OUT ==="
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
    ${RESID_FLAG} \
    2>&1 | tee -a "$WORK/logs/${FLAG}_${SLURM_JOB_ID}.log"

python -c "
import numpy as np
d = np.load('$OUT', allow_pickle=True)
print('$TAG cached:', {k: getattr(d[k], 'shape', None) for k in d.files if hasattr(d[k],'shape')})
"

mark_done "$FLAG"
echo "DONE $(date)"

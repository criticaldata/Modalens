#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-lens-4b-89
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/lens-4b-89_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/lens-4b-89_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# #89: MedGemma-4B tuned lens, needed so the relative-depth scale-stability comparison against
# the 27B lens (#243/#165) is tuned-lens on both arms, not tuned-27B vs logit-4B. #89 explicitly
# calls 4B "small" and budgets mit_normal_gpu 6h, so this trains one 4000-step run rather than
# the 27B's three-stage escalation; the same WikiText-103 corpus, never MIMIC/VQA-RAD eval pairs.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

OUT_DIR="$WORK/lens/medgemma-4b-wikitext103"
mkdir -p "$OUT_DIR"

TAG="lens_4b_wikitext103_4000"
if is_done "$TAG"; then echo "$TAG already trained, skipping"; exit 0; fi

STAGE_OUT="$OUT_DIR/steps_4000"
mkdir -p "$STAGE_OUT"
echo "=== #89: MedGemma-4B tuned lens, WikiText-103, 4000 steps -> $STAGE_OUT ==="
date

python scripts/train_medgemma_tuned_lens.py \
    --model google/medgemma-4b-it \
    --revision 290cda5eeccbee130f987c4ad74a59ae6f196408 \
    --dataset Salesforce/wikitext \
    --dataset-config wikitext-103-raw-v1 \
    --seq-len 256 \
    --batch-size 1 \
    --num-steps 4000 \
    --lr 1e-3 \
    --weight-decay 1e-3 \
    --seed 0 \
    --train-limit 20000 \
    --val-limit 256 \
    --checkpoint-every 500 \
    --out "$STAGE_OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "=== DONE $(date) ==="

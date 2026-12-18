#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --job-name=mdl-lens-gl03
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/lens-gl03_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/lens-gl03_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# EXP-M01 / GL-03 #50: continue training the MedGemma-27B tuned lens toward the
# convergence + non-inferiority criterion posted on #50 (2026-07-22):
#   (1) val KL improving <2% over the last 500 steps (plateau)
#   (2) non-inferior to the logit lens on VQA-RAD concordant accuracy (currently 73%)
#
# PR #125 (merged) already reached 2000 steps / val KL 195 / VQA-RAD acc 67%, still
# below the logit lens and not yet plateaued. This is a continuation, using the SAME
# working script #125 built (scripts/train_medgemma_tuned_lens.py), which fixes the
# Gemma3TextModel unembed gap. The ORIGINAL version of this slurm script called
# `tuned_lens.scripts.main train` directly, which does not attach to MedGemma's
# decoder at all -- that path is broken and is deliberately not used here.
#
# REUSE POLICY (CONTRIBUTING.md S8): train with the RELEASED tuned_lens library
# machinery via modalens.lens's Unembed adapter, not a hand-rolled head. Trains on
# WikiText (generic corpus), NEVER the MIMIC or VQA-RAD eval pairs (leakage guard).

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

OUT_DIR="$WORK/lens/medgemma-27b-wikitext103"
mkdir -p "$OUT_DIR"

# Escalating step counts on a fresh optimizer each stage (the released train script has
# no checkpoint-resume yet); each stage is still a real, independently useful checkpoint,
# not wasted compute, and lets us report a KL-vs-steps curve toward the #50 plateau test.
STAGES="4000 8000 16000"

for STEPS in $STAGES; do
  TAG="lens_gl03_wikitext103_${STEPS}"
  if is_done "$TAG"; then echo "$TAG already trained, skipping"; continue; fi

  STAGE_OUT="$OUT_DIR/steps_${STEPS}"
  mkdir -p "$STAGE_OUT"
  echo "=== GL-03 tuned lens: WikiText-103, ${STEPS} steps -> $STAGE_OUT ==="
  date

  python scripts/train_medgemma_tuned_lens.py \
      --model google/medgemma-27b-it \
      --revision 2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f \
      --dataset Salesforce/wikitext \
      --dataset-config wikitext-103-raw-v1 \
      --seq-len 256 \
      --batch-size 1 \
      --num-steps "$STEPS" \
      --lr 1e-3 \
      --weight-decay 1e-3 \
      --seed 0 \
      --train-limit 20000 \
      --val-limit 256 \
      --checkpoint-every 500 \
      --out "$STAGE_OUT" \
      2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

  mark_done "$TAG"
  echo "=== stage ${STEPS} done $(date) ==="
done

echo "=== ALL STAGES DONE $(date) ==="
echo "Next: run scripts/summarize_vqarad_readouts.py against $OUT_DIR/steps_16000 and post"
echo "  the val-KL plateau + VQA-RAD acc/flip numbers on issue #50 against the criterion."
mark_done "lens_gl03_wikitext103_full"

#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdl-readout
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/readout_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/readout_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# Validation of the yes/no logit readout (third external review, item 2).
#
# The paper reads every answer as the argmax over the `yes` and `no` token logits at the first
# generated position, with no answer-format instruction in the prompt. This runs the matched
# design on the 3,199-pair test cohort: arm `full` (report present) and arm `image_only`
# (report absent), each on the concordant and the substituted image, each WITHOUT and WITH
# "Answer with exactly Yes or No." appended to the question. Every pass also greedily generates
# 8 tokens per case (scripts/run_modality_ablation.py --generate 8) so the generated answer can
# be scored against the logit readout, and records the first-position probability mass on the
# yes and no token families.
#
# Eight (arm, side, instruction) units in priority order; both workers walk the list forward
# and claim the next unclaimed unit through an atomic mkdir lock (same pattern as
# slurm/39-text-controls.sh). The four WITH-instruction units come first because they give
# the validated central comparison; the four without revalidate the existing readout against
# generated text. A preempted or timed-out worker drops its lock in the USR1 trap and requeues;
# done flags mean nothing finished is repeated.
#
# Each worker first runs a 5-case smoke of both arms (task 0: concordant, with instruction;
# task 1: discordant, without) and exits if it fails, so a broken driver costs minutes, not a
# slot for hours. The smoke prints one rendered prompt and generation per arm to the log.
#
# Outputs: $WORK/readout-validation/<arm>_<side>_<instr|noinstr>.json, per case the readout,
# the yes/no logits, the generated text and its parse, the family masses and the top-1 token.
# Generated text can echo the (de-identified) report, so it stays under $WORK. No residuals.
#
#   sbatch slurm/40-readout-validation.sh                                # 2 h100 workers
#   SMOKE_ONLY=1 sbatch --array=0 slurm/40-readout-validation.sh         # smoke and stop

set -euo pipefail
WT="${WT:-/home/sebasmos/orcd/scratch/modalens-wt/readout}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_modality_ablation.py scripts/summarize_readout_validation.py modalens/render.py
python -c "import modalens, sys; print('[40] modalens from', modalens.__file__)"

# arm:side:instr, priority order
UNITS_DEFAULT=(
  "full:concordant:instr" "full:discordant:instr"
  "image_only:concordant:instr" "image_only:discordant:instr"
  "full:concordant:noinstr" "full:discordant:noinstr"
  "image_only:concordant:noinstr" "image_only:discordant:noinstr"
)
if [ -n "${UNIT_LIST:-}" ]; then IFS=',' read -r -a UNITS <<< "$UNIT_LIST"; else UNITS=("${UNITS_DEFAULT[@]}"); fi

MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
N_BOOT="${N_BOOT:-2000}"
GEN="${GEN:-8}"
SMOKE_LIMIT="${SMOKE_LIMIT:-5}"
PAIRS="$WORK/pairs/mimic_test.json"
OUTDIR="$WORK/readout-validation"
mkdir -p "$OUTDIR" "$OUTDIR/smoke_n${SMOKE_LIMIT}" "$WORK/logs"
[ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] preemption/time-limit signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

TASK="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== readout-validation worker task=$TASK model=$MODEL gen=$GEN ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_driver() {  # ARM SIDE INSTR JSON LOGTAG [extra args...]
  local ARM="$1" SIDE="$2" INSTR="$3" JSON="$4" LOGTAG="$5"; shift 5
  local INSTR_ARG=(); if [ "$INSTR" = "instr" ]; then INSTR_ARG=(--answer-instruction); fi
  python scripts/run_modality_ablation.py \
      --pairs "$PAIRS" \
      --out "$JSON" \
      --arms $ARM \
      --image-side "$SIDE" \
      --generate "$GEN" \
      --model "$MODEL" \
      --revision "$REVISION" \
      --device-map auto \
      --n-boot "$N_BOOT" \
      --seed 0 \
      "${INSTR_ARG[@]}" "$@" \
      > >(tee -a "$WORK/logs/${LOGTAG}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
  # background + wait, not a foreground pipeline: bash only runs a signal trap once the
  # foreground command returns, so a foreground driver would swallow the USR1 that arrives
  # 120 s before preemption and the lock would never be released. `wait` is interruptible.
  local DRIVER_PID=$!
  wait "$DRIVER_PID"
  [ -f "$JSON" ] || { echo "ERROR: driver exited without writing $JSON" >&2; exit 1; }
}

# Smoke: both arms, 5 cases, one (side, instruction) per worker so the two together cover all
# four combinations the production units use.
if [ "$TASK" = "0" ]; then S_SIDE=concordant; S_INSTR=instr; else S_SIDE=discordant; S_INSTR=noinstr; fi
S_TAG="readout_smoke_${S_SIDE}_${S_INSTR}_n${SMOKE_LIMIT}"
if is_done "$S_TAG" && [ -z "${SMOKE_ONLY:-}" ]; then
  echo "[$(date)] $S_TAG done, skipping smoke"
else
  S_JSON="$OUTDIR/smoke_n${SMOKE_LIMIT}/full+image_only_${S_SIDE}_${S_INSTR}.json"
  echo "=== [$(date)] SMOKE side=$S_SIDE instr=$S_INSTR limit=$SMOKE_LIMIT -> $S_JSON ==="
  run_driver "full image_only" "$S_SIDE" "$S_INSTR" "$S_JSON" "$S_TAG" --limit "$SMOKE_LIMIT"
  mark_done "$S_TAG"
  echo "=== [$(date)] $S_TAG DONE ==="
  if [ -n "${SMOKE_ONLY:-}" ]; then echo "SMOKE_ONLY set, stopping"; exit 0; fi
fi

for UNIT in "${UNITS[@]}"; do
  IFS=':' read -r ARM SIDE INSTR <<< "$UNIT"
  TAG="readout_${ARM}_${SIDE}_${INSTR}"
  if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; continue; fi
  LOCK="$WORK/flags/.lock_$TAG"
  if [ -d "$LOCK" ]; then
    OWNER=$(cat "$LOCK/owner" 2>/dev/null || echo "")
    if [ -n "$OWNER" ] && [ -n "$(squeue -h -j "$OWNER" 2>/dev/null)" ]; then
      echo "[$(date)] $TAG claimed by running job $OWNER, skipping"; continue
    fi
    echo "[$(date)] $TAG has a stale lock (owner '$OWNER' not in queue), reclaiming"; rm -rf "$LOCK"
  fi
  if ! mkdir "$LOCK" 2>/dev/null; then echo "[$(date)] $TAG lost the claim race, skipping"; continue; fi
  echo "${SLURM_JOB_ID:-nojob}" > "$LOCK/owner"
  CURRENT_LOCK="$LOCK"

  JSON="$OUTDIR/${ARM}_${SIDE}_${INSTR}.json"
  echo "=== [$(date)] unit arm=$ARM side=$SIDE instr=$INSTR -> $JSON ==="
  run_driver "$ARM" "$SIDE" "$INSTR" "$JSON" "$TAG"
  mark_done "$TAG"
  release_lock
  echo "=== [$(date)] $TAG DONE ==="
done

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "WORKER DONE $(date)"

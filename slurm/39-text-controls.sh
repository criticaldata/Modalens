#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdl-textctl
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/textctl_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/textctl_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h100:1

# Text-control hierarchy for the MIMIC image-swap audit.
#
# The factorial so far has two text conditions on the 3,199-pair test cohort: the full correct
# report (answer flips on 1.41% of image swaps) and no report at all (10.28%). That gap could be
# "answer-bearing content suppresses image sensitivity" or just "any text in the prompt does".
# Each condition below rewrites the concordant case's report (scripts/run_modality_ablation.py
# --report-transform) and scores the `full` arm on the concordant AND the substituted image, so
# a flip rate is defined per condition:
#
#   target_masked            report minus every sentence naming the asked finding
#   target_wrong             those sentences replaced by one asserting the opposite label
#   neutral_length_matched   public-domain prose, same token count
#   target_only              one template sentence stating the case's own label
#   clinical_uninformative   technique/comparison boilerplate, same token count
#   impression_only          IMPRESSION section only (fail-closed cases skipped)
#   findings_only            FINDINGS section only (same)
#   none                     the plain full report, same code path, as the in-run reference
#
# Listed in priority order; both workers walk the list forward and claim the next unclaimed
# (condition, side) through an atomic mkdir lock, so if time runs short the top of the list is
# what finishes. A preempted or timed-out worker drops its lock in the USR1 trap and requeues;
# done flags mean nothing finished is repeated. A lock whose owner is not in the queue is stale.
#
# Outputs: $WORK/text-controls/<condition>_<side>.json, per case the prediction, the yes/no
# logits, the truth and the patient. No residuals are written by this driver at all (POOL is at
# 93.7%). Logs go under $WORK, not the repo, because the driver prints one rendered report.
#
# Runs from the exp/mimic-text-controls worktree (WT); PYTHONPATH puts its package first.
#
#   sbatch slurm/39-text-controls.sh                                    # 2 h100 workers
#   LIMIT=5 SIDE_LIST=concordant COND_LIST=target_masked,findings_only \
#       sbatch --array=0 slurm/39-text-controls.sh                       # smoke

set -euo pipefail
WT="${WT:-/home/sebasmos/orcd/scratch/modalens-wt/textctl}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_modality_ablation.py scripts/summarize_text_controls.py modalens/render.py
python -c "import modalens, sys; print('[39] modalens from', modalens.__file__)"

CONDS_DEFAULT=(
  "target_masked" "target_wrong" "neutral_length_matched" "target_only"
  "clinical_uninformative" "impression_only" "findings_only" "none"
)
SIDES_DEFAULT=("concordant" "discordant")
if [ -n "${COND_LIST:-}" ]; then IFS=',' read -r -a CONDS <<< "$COND_LIST"; else CONDS=("${CONDS_DEFAULT[@]}"); fi
if [ -n "${SIDE_LIST:-}" ]; then IFS=',' read -r -a SIDES <<< "$SIDE_LIST"; else SIDES=("${SIDES_DEFAULT[@]}"); fi

LIMIT="${LIMIT:-0}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
N_BOOT="${N_BOOT:-2000}"
PAIRS="$WORK/pairs/mimic_test.json"
OUTDIR="$WORK/text-controls"
SUFFIX=""
if [ "$LIMIT" != "0" ]; then SUFFIX="_n${LIMIT}"; OUTDIR="$OUTDIR/smoke${SUFFIX}"; fi
mkdir -p "$OUTDIR" "$WORK/logs"
[ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] preemption/time-limit signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

echo "=== text-controls worker task=${SLURM_ARRAY_TASK_ID:-0} limit=$LIMIT model=$MODEL ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for COND in "${CONDS[@]}"; do
  for SIDE in "${SIDES[@]}"; do
    TAG="textctl_${COND}_${SIDE}${SUFFIX}"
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

    JSON="$OUTDIR/${COND}_${SIDE}.json"
    LIMIT_ARG=(); if [ "$LIMIT" != "0" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

    echo "=== [$(date)] condition=$COND side=$SIDE -> $JSON ==="
    python scripts/run_modality_ablation.py \
        --pairs "$PAIRS" \
        --out "$JSON" \
        --arms full \
        --image-side "$SIDE" \
        --report-transform "$COND" \
        --model "$MODEL" \
        --revision "$REVISION" \
        --device-map auto \
        --n-boot "$N_BOOT" \
        --seed 0 \
        "${LIMIT_ARG[@]}" \
        > >(tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
    # background + wait, not a foreground pipeline: bash only runs a signal trap once the
    # foreground command returns, so a foreground driver would swallow the USR1 that arrives
    # 120 s before preemption and the lock would never be released. `wait` is interruptible.
    DRIVER_PID=$!
    wait "$DRIVER_PID"
    [ -f "$JSON" ] || { echo "ERROR: driver exited without writing $JSON" >&2; exit 1; }

    mark_done "$TAG"
    release_lock
    echo "=== [$(date)] $TAG DONE ==="
  done
done

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "WORKER DONE $(date)"

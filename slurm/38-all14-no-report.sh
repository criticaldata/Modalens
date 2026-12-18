#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdl-all14nr
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/all14nr_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/all14nr_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# Report-absent side of the report-present vs report-absent factorial on the all-14 unit.
#
# The headline per-finding stores ($WORK/stores/perfinding_<finding>_test_n3199_27b.npz) ask
# every one of the 3,199 test pairs each of the 14 CheXpert finding questions, on the original
# and on the substituted image, with the report in the prompt: 44,786 trials. This re-runs the
# identical trials with the report removed, i.e. `Question: <finding question>` plus the image,
# the exact image_only prompt of scripts/run_modality_ablation.py (cell D), so the two flip
# rates are a paired comparison on the same trials rather than on the one-question-per-case
# cohort only.
#
# Worker model, not one-finding-per-task: every array task is a worker that claims the next
# unclaimed finding through an atomic mkdir lock, runs it, marks it done, and moves on. That
# way the same script can be submitted to both GPU partitions (the h100 default here and an
# h200 on mit_normal_gpu, see below) and the workers share the 14 findings without ever
# running one twice, while the total stays at 2 GPUs. A preempted or timed-out worker drops
# its lock in the USR1 trap and requeues; the per-finding done flags mean nothing finished is
# repeated. A lock whose owner job is no longer in the queue is stale and gets reclaimed.
#
# --no-residuals is not optional: POOL is at 93.7% and the readouts (1.4 MB per finding) are
# all the summarizer needs.
#
# Runs from the exp/mimic-all14-no-report worktree (WT), not the shared tree, because the
# --drop-report flag lives on that branch; PYTHONPATH puts the worktree's package first.
#
#   sbatch slurm/38-all14-no-report.sh                                          # 2 h100 workers
#   sbatch --partition=mit_normal_gpu --gres=gpu:h200:1 --time=05:50:00 --array=0 \
#          slurm/38-all14-no-report.sh                                          # 1 h200 worker
#   MODEL=google/medgemma-4b-it sbatch --partition=mit_normal_gpu --gres=gpu:l40s:1 --time=05:50:00 \
#          slurm/38-all14-no-report.sh                             # 4B, 2 l40s workers
#   LIMIT=5 FINDING_LIST="Atelectasis" sbatch --array=0 ... slurm/38-all14-no-report.sh  # smoke

set -euo pipefail
WT="${WT:-/home/sebasmos/orcd/scratch/modalens-wt/cells}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/summarize_all14_no_report.py modalens/render.py
python -c "import modalens, sys; print('[38] modalens from', modalens.__file__)"

FINDINGS_DEFAULT=(
  "Atelectasis" "Cardiomegaly" "Consolidation" "Edema"
  "Enlarged Cardiomediastinum" "Fracture" "Lung Lesion" "Lung Opacity"
  "Pleural Effusion" "Pleural Other" "Pneumonia" "Pneumothorax"
  "Support Devices" "No Finding"
)
if [ -n "${FINDING_LIST:-}" ]; then
  IFS=',' read -r -a FINDINGS <<< "$FINDING_LIST"
else
  FINDINGS=("${FINDINGS_DEFAULT[@]}")
fi
# odd workers walk the list backwards so two workers start at opposite ends
if [ $(( ${SLURM_ARRAY_TASK_ID:-0} % 2 )) -eq 1 ]; then
  REV=(); for (( i=${#FINDINGS[@]}-1; i>=0; i-- )); do REV+=("${FINDINGS[$i]}"); done
  FINDINGS=("${REV[@]}")
fi

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-0}"
N_HEADLINE=3199
MODEL="${MODEL:-google/medgemma-27b-it}"
# revision, read layer and slug are model-specific (slurm/14 has the same table); the 4B model
# is 34 layers deep so 27B's layer 41 is out of range there. Overriding MODEL alone is safe.
case "$MODEL" in
  google/medgemma-27b-it)
    DEFAULT_REVISION=2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f; DEFAULT_READ_LAYER=41; MODEL_SLUG=27b ;;
  google/medgemma-4b-it)
    DEFAULT_REVISION=290cda5eeccbee130f987c4ad74a59ae6f196408; DEFAULT_READ_LAYER=22; MODEL_SLUG=4b ;;
  *) echo "ERROR: no pinned revision/read layer for $MODEL" >&2; exit 1 ;;
esac
REVISION="${REVISION:-$DEFAULT_REVISION}"
READ_LAYER="${READ_LAYER:-$DEFAULT_READ_LAYER}"
# the 27B output directory keeps its original name; other models get a suffixed one
OUTDIR="$WORK/all14-no-report"
if [ "$MODEL_SLUG" != "27b" ]; then OUTDIR="$WORK/all14-no-report-${MODEL_SLUG}"; fi
SUFFIX=""
if [ "$LIMIT" != "0" ]; then SUFFIX="_n${LIMIT}"; OUTDIR="$OUTDIR/smoke${SUFFIX}"; fi
mkdir -p "$OUTDIR"

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] preemption/time-limit signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

echo "=== all14 no-report worker task=${SLURM_ARRAY_TASK_ID:-0} split=$SPLIT limit=$LIMIT model=$MODEL ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for FINDING in "${FINDINGS[@]}"; do
  SLUG=$(echo "$FINDING" | tr ' ' '_' | tr '[:upper:]' '[:lower:]')
  TAG="all14nr_${SLUG}_${SPLIT}_${MODEL_SLUG}${SUFFIX}"
  if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; continue; fi
  LOCK="$WORK/flags/.lock_$TAG"
  if [ -d "$LOCK" ]; then
    OWNER=$(cat "$LOCK/owner" 2>/dev/null || echo "")
    # a lock is stale only when squeue POSITIVELY reports its owner gone: an squeue that fails
    # or times out (slurmctld busy) must not read as "not in queue", or a live finding gets
    # reclaimed and run twice (seen on 2026-09-05: two workers on the same 4B finding)
    OWNER_STATE=$(squeue -h -j "$OWNER" -o %t 2>/dev/null); SQ_RC=$?
    if [ -n "$OWNER" ] && { [ "$SQ_RC" -ne 0 ] || [ -n "$OWNER_STATE" ]; }; then
      echo "[$(date)] $TAG claimed by job $OWNER (state '${OWNER_STATE:-unknown, squeue rc=$SQ_RC}'), skipping"; continue
    fi
    echo "[$(date)] $TAG has a stale lock (owner '$OWNER' not in queue), reclaiming"; rm -rf "$LOCK"
  fi
  if ! mkdir "$LOCK" 2>/dev/null; then echo "[$(date)] $TAG lost the claim race, skipping"; continue; fi
  echo "${SLURM_JOB_ID:-nojob}" > "$LOCK/owner"
  CURRENT_LOCK="$LOCK"

  PAIRS="$WORK/pairs/mimic_${SPLIT}_${SLUG}.json"
  [ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS (the headline per-finding pair file)" >&2; exit 1; }
  HEADLINE="$WORK/stores/perfinding_${SLUG}_${SPLIT}_n${N_HEADLINE}_${MODEL_SLUG}.npz"
  [ -f "$HEADLINE" ] || { echo "ERROR: missing headline store $HEADLINE" >&2; exit 1; }
  STORE="$OUTDIR/${SLUG}.npz"
  JSON="$OUTDIR/${SLUG}.json"
  LIMIT_ARG=(); if [ "$LIMIT" != "0" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

  echo "=== [$(date)] finding='$FINDING' -> $STORE ==="
  modalens cache \
      --dataset mimic-cxr \
      --pairs "$PAIRS" \
      --out "$STORE" \
      --answers yes no \
      --model "$MODEL" \
      --revision "$REVISION" \
      --read-layer "$READ_LAYER" \
      --device-map auto \
      --modality-order image_first \
      --drop-report \
      --no-residuals \
      "${LIMIT_ARG[@]}" \
      > >(tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
  # background + wait, not a foreground pipeline: bash only runs a signal trap once the
  # foreground command returns, so a foreground cache would swallow the USR1 that arrives 120 s
  # before preemption or the time limit and the lock would never be released. `wait` is
  # interruptible, so the trap fires at once; set -e still aborts the worker on a failed cache.
  CACHE_PID=$!
  wait "$CACHE_PID"

  # per-case predictions and yes/no readouts for both images, next to the store
  python scripts/summarize_all14_no_report.py export \
      --finding "$FINDING" --store "$STORE" --pairs "$PAIRS" --headline "$HEADLINE" --out "$JSON"

  mark_done "$TAG"
  release_lock
  echo "=== [$(date)] $TAG DONE ==="
done

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "WORKER DONE $(date)"

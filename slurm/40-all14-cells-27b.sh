#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-all14cells
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/all14cells_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/all14cells_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# The two image-free cells of the modality factorial on the all-14 unit (MedGemma-27B):
#
#   question_only   `Question: <finding question>`, no image, no report
#   text_only       `Report: <report>\n\nQuestion: <finding question>`, no image
#
# for every one of the 3,199 test pairs and each of the 14 CheXpert finding questions, i.e.
# the same 44,786 trials as the headline stores (cell full = report + concordant image) and
# the all-14 no-report run (cell image_only = concordant image, no report). Neither arm sees an
# image, so there is no discordant side and one pass per trial suffices. The per-finding pair
# files give every case the same finding question, so the ablation driver run per finding on
# $WORK/pairs/mimic_test_<slug>.json with --arms question_only text_only is exactly those
# trials; it writes per-case predictions and yes/no logits for both arms.
#
# Same worker model as slurm/38: each array task claims the next unclaimed finding through an
# atomic mkdir lock, so extra workers on any partition share the 14 findings. A preempted or
# timed-out worker releases its lock in the USR1 trap and requeues; done flags skip finished
# findings. Needs an H100/H200 (the 27B does not fit an L40S); node3401-c1 has no scratch.
#
#   sbatch slurm/40-all14-cells-27b.sh                          # 1 h100 worker
#   LIMIT=5 FINDING_LIST="Atelectasis" sbatch slurm/40-all14-cells-27b.sh   # smoke

set -euo pipefail
WT="${WT:-/home/sebasmos/orcd/scratch/modalens-wt/cells}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_modality_ablation.py modalens/render.py
python -c "import modalens; print('[40] modalens from', modalens.__file__)"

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
if [ $(( ${SLURM_ARRAY_TASK_ID:-0} % 2 )) -eq 1 ]; then
  REV=(); for (( i=${#FINDINGS[@]}-1; i>=0; i-- )); do REV+=("${FINDINGS[$i]}"); done
  FINDINGS=("${REV[@]}")
fi

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-0}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
MODEL_SLUG="${MODEL_SLUG:-27b}"
ARMS="${ARMS:-question_only text_only}"
N_BOOT="${N_BOOT:-2000}"
OUTDIR="$WORK/all14-cells-${MODEL_SLUG}"
SUFFIX=""
if [ "$LIMIT" != "0" ]; then SUFFIX="_n${LIMIT}"; OUTDIR="$OUTDIR/smoke${SUFFIX}"; fi
mkdir -p "$OUTDIR"

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] preemption/time-limit signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

echo "=== all14 image-free cells worker task=${SLURM_ARRAY_TASK_ID:-0} split=$SPLIT limit=$LIMIT model=$MODEL arms=$ARMS ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for FINDING in "${FINDINGS[@]}"; do
  SLUG=$(echo "$FINDING" | tr ' ' '_' | tr '[:upper:]' '[:lower:]')
  TAG="all14cells_${SLUG}_${SPLIT}_${MODEL_SLUG}${SUFFIX}"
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
  OUT="$OUTDIR/${SLUG}.json"
  LIMIT_ARG=(); if [ "$LIMIT" != "0" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

  echo "=== [$(date)] finding='$FINDING' -> $OUT ==="
  # shellcheck disable=SC2086
  python "$WT/scripts/run_modality_ablation.py" \
      --pairs "$PAIRS" \
      --arms $ARMS \
      --answers yes no \
      --model "$MODEL" \
      --revision "$REVISION" \
      --n-boot "$N_BOOT" --seed 0 \
      "${LIMIT_ARG[@]}" \
      --out "$OUT" \
      > >(tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
  # background + wait so the USR1 trap can fire mid-finding (see slurm/38)
  wait $!

  mark_done "$TAG"
  release_lock
  echo "=== [$(date)] $TAG DONE ==="
done

echo "WORKER DONE $(date)"

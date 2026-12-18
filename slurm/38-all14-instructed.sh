#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-all14instr
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/all14instr_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/all14instr_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-13%4
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# The all-14 primary design under the answer instruction (fifth external review).
#
# The headline report-presence effect (report present 4.70% against report absent 17.07%,
# lowercase first-token readout) is measured on the all-14 unit: every one of the 3,199 test
# pairs asked each of the 14 CheXpert finding questions on the original and on the substituted
# image, 44,786 trials. The readout validation (slurm/40-readout-validation.sh) showed the
# generated answer only becomes scoreable once the prompt says "Answer with exactly Yes or No.",
# but it ran on the one-question design. This reruns the all-14 design with that instruction
# and greedy generation of 8 tokens, so the primary effect can be reported under the paper's
# readout, the token-family readout and the generated answer on the same 44,786 trials.
#
# Per finding there are four units: arm full (report present) and arm image_only (report
# absent), each on the concordant and on the discordant image; each unit is one driver call
# (scripts/run_modality_ablation.py --answer-instruction --generate 8) on the per-finding pair
# file $WORK/pairs/mimic_test_<finding>.json, and writes $WORK/all14-instructed/<finding>_<arm>_<side>.json.
#
# Sharded over the 14 findings, worker style: array task i starts at finding i (plus OFFSET) and
# walks the list circularly, claiming each finding through an atomic mkdir lock, so the same
# script can run on mit_preemptable (h100, user cap 4) and mit_normal_gpu (h200, user cap 2) at
# once and the workers share the 14 findings without running one twice. A finding whose lock
# owner is no longer in the queue is stale and gets reclaimed; a squeue failure counts as
# claimed, not stale (the old check double-ran six findings of the 4B all-14 run). Done flags
# per (finding, arm, side) mean a preempted or timed-out worker requeues and resumes at the next
# unit, never repeating a finished one.
#
# Every worker first runs a 5-pair smoke of both arms on one side (even tasks concordant, odd
# discordant) and checks the model sits on the GPU (the driver prints its device; an earlier run
# silently loaded on CPU under device_map auto, so this run pins --device-map cuda). SMOKE_ONLY=1
# stops after the smoke.
#
#   sbatch slurm/38-all14-instructed.sh                                            # 4 h100 workers
#   OFFSET=7 sbatch --partition=mit_normal_gpu --gres=gpu:h200:1 --time=05:55:00 \
#          --array=0-13%2 slurm/38-all14-instructed.sh                             # 2 h200 workers
#   SMOKE_ONLY=1 sbatch --array=0 --time=00:30:00 slurm/38-all14-instructed.sh     # smoke and stop

set -euo pipefail
WT="${WT:-/orcd/scratch/orcd/011/sebasmos/modalens-wt/all14instr}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_modality_ablation.py modalens/render.py
python -c "import modalens, sys; print('[38i] modalens from', modalens.__file__)"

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
TASK="${SLURM_ARRAY_TASK_ID:-0}"
OFFSET="${OFFSET:-0}"
N=${#FINDINGS[@]}
ORDER=(); for (( k=0; k<N; k++ )); do ORDER+=("${FINDINGS[$(( (TASK + OFFSET + k) % N ))]}"); done

# arm:side, in the order the units are run within a finding
UNITS=("full:concordant" "full:discordant" "image_only:concordant" "image_only:discordant")

MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
DEVICE_MAP="${DEVICE_MAP:-cuda}"
N_BOOT="${N_BOOT:-2000}"
GEN="${GEN:-8}"
SMOKE_LIMIT="${SMOKE_LIMIT:-5}"
PREFIX="all14instr"
OUTDIR="$WORK/all14-instructed"
mkdir -p "$OUTDIR" "$OUTDIR/smoke_n${SMOKE_LIMIT}" "$WORK/logs" "$WORK/flags"

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] preemption/time-limit signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

echo "=== $PREFIX worker task=$TASK offset=$OFFSET model=$MODEL gen=$GEN device_map=$DEVICE_MAP ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_driver() {  # PAIRS ARM SIDE JSON LOGTAG [extra args...]
  local PAIRS="$1" ARM="$2" SIDE="$3" JSON="$4" LOGTAG="$5"; shift 5
  local LOG="$WORK/logs/${LOGTAG}_${SLURM_JOB_ID:-nojob}.log"
  python scripts/run_modality_ablation.py \
      --pairs "$PAIRS" \
      --out "$JSON" \
      --arms $ARM \
      --image-side "$SIDE" \
      --generate "$GEN" \
      --answer-instruction \
      --model "$MODEL" \
      --revision "$REVISION" \
      --device-map "$DEVICE_MAP" \
      --n-boot "$N_BOOT" \
      --seed 0 \
      "$@" \
      > >(tee -a "$LOG") 2>&1 &
  # background + wait, not a foreground pipeline: bash only runs a signal trap once the
  # foreground command returns, so a foreground driver would swallow the USR1 that arrives
  # 120 s before preemption and the lock would never be released. `wait` is interruptible.
  local DRIVER_PID=$!
  wait "$DRIVER_PID"
  [ -f "$JSON" ] || { echo "ERROR: driver exited without writing $JSON" >&2; exit 1; }
  if ! grep -q "model device: cuda" "$LOG"; then
    echo "ERROR: the driver did not report the model on cuda (see $LOG); refusing to continue" >&2
    exit 1
  fi
}

# Smoke: 5 pairs of this worker's first finding, both arms, one side.
FIRST_SLUG=$(echo "${ORDER[0]}" | tr ' ' '_' | tr '[:upper:]' '[:lower:]')
if [ $(( TASK % 2 )) -eq 0 ]; then S_SIDE=concordant; else S_SIDE=discordant; fi
S_TAG="${PREFIX}_smoke_${FIRST_SLUG}_${S_SIDE}_n${SMOKE_LIMIT}"
if is_done "$S_TAG" && [ -z "${SMOKE_ONLY:-}" ]; then
  echo "[$(date)] $S_TAG done, skipping smoke"
else
  S_PAIRS="$WORK/pairs/mimic_test_${FIRST_SLUG}.json"
  S_JSON="$OUTDIR/smoke_n${SMOKE_LIMIT}/${FIRST_SLUG}_full+image_only_${S_SIDE}.json"
  echo "=== [$(date)] SMOKE finding='${ORDER[0]}' side=$S_SIDE limit=$SMOKE_LIMIT -> $S_JSON ==="
  run_driver "$S_PAIRS" "full image_only" "$S_SIDE" "$S_JSON" "$S_TAG" --limit "$SMOKE_LIMIT"
  mark_done "$S_TAG"
  echo "=== [$(date)] $S_TAG DONE ==="
  if [ -n "${SMOKE_ONLY:-}" ]; then echo "SMOKE_ONLY set, stopping"; exit 0; fi
fi

for FINDING in "${ORDER[@]}"; do
  SLUG=$(echo "$FINDING" | tr ' ' '_' | tr '[:upper:]' '[:lower:]')
  FTAG="${PREFIX}_${SLUG}"
  if is_done "$FTAG"; then echo "[$(date)] $FTAG done, skipping"; continue; fi
  LOCK="$WORK/flags/.lock_$FTAG"
  if [ -d "$LOCK" ]; then
    OWNER=$(cat "$LOCK/owner" 2>/dev/null || echo "")
    if [ -n "$OWNER" ]; then
      set +e; OWNER_STATE=$(squeue -h -j "$OWNER" -o "%T" 2>/dev/null); SQ_RC=$?; set -e
      if [ "$SQ_RC" -ne 0 ] || [ -n "$OWNER_STATE" ]; then
        echo "[$(date)] $FTAG claimed by job $OWNER (state '${OWNER_STATE:-unknown, squeue rc=$SQ_RC}'), skipping"; continue
      fi
    fi
    echo "[$(date)] $FTAG has a stale lock (owner '$OWNER' not in queue), reclaiming"; rm -rf "$LOCK"
  fi
  if ! mkdir "$LOCK" 2>/dev/null; then echo "[$(date)] $FTAG lost the claim race, skipping"; continue; fi
  echo "${SLURM_JOB_ID:-nojob}" > "$LOCK/owner"
  CURRENT_LOCK="$LOCK"

  PAIRS="$WORK/pairs/mimic_test_${SLUG}.json"
  [ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS (the headline per-finding pair file)" >&2; exit 1; }

  for UNIT in "${UNITS[@]}"; do
    IFS=':' read -r ARM SIDE <<< "$UNIT"
    TAG="${PREFIX}_${SLUG}_${ARM}_${SIDE}"
    if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; continue; fi
    JSON="$OUTDIR/${SLUG}_${ARM}_${SIDE}.json"
    echo "=== [$(date)] finding='$FINDING' arm=$ARM side=$SIDE -> $JSON ==="
    run_driver "$PAIRS" "$ARM" "$SIDE" "$JSON" "$TAG"
    mark_done "$TAG"
    echo "=== [$(date)] $TAG DONE ==="
  done

  mark_done "$FTAG"
  release_lock
  echo "=== [$(date)] $FTAG DONE (all four units) ==="
done

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "WORKER DONE $(date)"

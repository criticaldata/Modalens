#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-all14order
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/all14order_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/all14order_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-3
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# EXP-M43 #98 modality order, on the ALL-14 HEADLINE UNIT (44,786 trials).
#
# Why this exists. The order ablation is currently reported only on the 3,199-case one-question
# design (record 20260904T221815Z-mimic-cxr-modality-order-full). Two separate reviews asked for
# it on the same unit as the headline, and the paper concedes "the headline is reported for one".
# slurm/38-all14-no-report.sh hardcodes `--modality-order image_first`, so the headline unit has
# never been run text first. This script does exactly that and nothing else.
#
# Why TWO cache passes per finding, where 38 does one. 38 reuses the pre-existing report-present
# stores (perfinding_<slug>_test_n3199_27b.npz) as its baseline, and those were cached
# image_first. A text-first flip rate has to be paired against a text-first report-present run,
# so both arms are recached here. 28 passes, not 14. Comparing a text-first absent arm against
# the image-first present store would confound order with condition, which is the whole point of
# the ablation.
#
# --no-residuals is not optional. POOL is at 95.19% (974.8 of 1024 GB). The readout-only stores
# are about 1.4 MB each, so all 28 come to roughly 40 MB; the residual stores are 1.7 GB each and
# nothing here reads them.
#
# --device-map cuda, not auto: a previous all-14 run silently loaded the 27B model on CPU under
# `auto` and burned a GPU-hour at 0% utilisation. Pinning cuda is what prevents that, and the
# check below refuses to start if someone overrides DEVICE_MAP back to auto. There is no
# log-based guard here on purpose: `modalens cache` prints nothing about the device it loaded
# on, unlike scripts/run_modality_ablation.py, so grepping its log for "device: cuda" fails
# every run regardless of where the model actually sat.
#
# Worker model, same as 38: every array task claims the next unclaimed finding through an atomic
# mkdir lock, so workers can be added on either partition without ever running a finding twice.
#
#   sbatch slurm/42-all14-modality-order.sh                                  # 4 h100 workers
#   sbatch --partition=mit_normal_gpu --gres=gpu:h200:1 --array=0-1 \
#          slurm/42-all14-modality-order.sh                                  # 2 h200 workers
#   LIMIT=5 SMOKE_ONLY=1 sbatch --array=0 --time=00:40:00 \
#          slurm/42-all14-modality-order.sh                                  # smoke and stop

set -euo pipefail
WT="${WT:-/orcd/pool/005/sebasmos/code/modalens-wt-order}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/summarize_all14_no_report.py modalens/render.py
python -c "import modalens; print('[42] modalens from', modalens.__file__)"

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
N=${#FINDINGS[@]}
ROT=(); for (( k=0; k<N; k++ )); do ROT+=("${FINDINGS[$(( (TASK + k) % N ))]}"); done
FINDINGS=("${ROT[@]}")

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-0}"
ORDER="${ORDER:-text_first}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
READ_LAYER="${READ_LAYER:-41}"
DEVICE_MAP="${DEVICE_MAP:-cuda}"
MODEL_SLUG=27b
PREFIX="all14order_${ORDER}"
OUTDIR="$WORK/all14-modality-order/${ORDER}"
if [ "$LIMIT" != "0" ]; then OUTDIR="$OUTDIR/smoke_n${LIMIT}"; fi
mkdir -p "$OUTDIR" "$WORK/logs" "$WORK/flags"

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

if [ "$DEVICE_MAP" != "cuda" ]; then
  echo "ERROR: DEVICE_MAP is '$DEVICE_MAP'. Only 'cuda' is allowed here: under 'auto' the 27B" >&2
  echo "       model has silently loaded on CPU and burned a GPU-hour at 0% utilisation." >&2
  exit 1
fi

echo "=== $PREFIX worker task=$TASK order=$ORDER model=$MODEL device_map=$DEVICE_MAP ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# One cache pass. CONDITION is "present" or "absent"; only the absent pass drops the report.
cache_arm() {  # PAIRS CONDITION STORE LOGTAG
  local PAIRS="$1" CONDITION="$2" STORE="$3" LOGTAG="$4"
  local LOG="$WORK/logs/${LOGTAG}_${SLURM_JOB_ID:-nojob}.log"
  local DROP=(); [ "$CONDITION" = "absent" ] && DROP=(--drop-report)
  local LIMIT_ARG=(); [ "$LIMIT" != "0" ] && LIMIT_ARG=(--limit "$LIMIT")
  modalens cache \
      --dataset mimic-cxr \
      --pairs "$PAIRS" \
      --out "$STORE" \
      --answers yes no \
      --model "$MODEL" \
      --revision "$REVISION" \
      --read-layer "$READ_LAYER" \
      --device-map "$DEVICE_MAP" \
      --modality-order "$ORDER" \
      --no-residuals \
      "${DROP[@]}" "${LIMIT_ARG[@]}" \
      > >(tee -a "$LOG") 2>&1 &
  # background + wait so the USR1 trap can fire; a foreground pipeline would swallow it and the
  # lock would never be released.
  local PID=$!
  wait "$PID"
  [ -f "$STORE" ] || { echo "ERROR: cache exited without writing $STORE" >&2; exit 1; }
}

for FINDING in "${FINDINGS[@]}"; do
  SLUG=$(echo "$FINDING" | tr ' ' '_' | tr '[:upper:]' '[:lower:]')
  TAG="${PREFIX}_${SLUG}"
  if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; continue; fi
  LOCK="$WORK/flags/.lock_$TAG"
  if [ -d "$LOCK" ]; then
    OWNER=$(cat "$LOCK/owner" 2>/dev/null || echo "")
    set +e; OWNER_STATE=$(squeue -h -j "$OWNER" -o "%T" 2>/dev/null); SQ_RC=$?; set -e
    if [ -n "$OWNER" ] && { [ "$SQ_RC" -ne 0 ] || [ -n "$OWNER_STATE" ]; }; then
      echo "[$(date)] $TAG claimed by job $OWNER, skipping"; continue
    fi
    echo "[$(date)] $TAG has a stale lock, reclaiming"; rm -rf "$LOCK"
  fi
  if ! mkdir "$LOCK" 2>/dev/null; then echo "[$(date)] $TAG lost the claim race, skipping"; continue; fi
  echo "${SLURM_JOB_ID:-nojob}" > "$LOCK/owner"
  CURRENT_LOCK="$LOCK"

  PAIRS="$WORK/pairs/mimic_${SPLIT}_${SLUG}.json"
  [ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }
  PRESENT="$OUTDIR/${SLUG}_present.npz"
  ABSENT="$OUTDIR/${SLUG}_absent.npz"
  JSON="$OUTDIR/${SLUG}.json"

  echo "=== [$(date)] finding='$FINDING' order=$ORDER report present -> $PRESENT ==="
  cache_arm "$PAIRS" present "$PRESENT" "${TAG}_present"
  echo "=== [$(date)] finding='$FINDING' order=$ORDER report absent  -> $ABSENT ==="
  cache_arm "$PAIRS" absent "$ABSENT" "${TAG}_absent"

  # Same exporter as slurm/38, with the text-first present store standing in for the headline.
  python scripts/summarize_all14_no_report.py export \
      --finding "$FINDING" --store "$ABSENT" --pairs "$PAIRS" --headline "$PRESENT" --out "$JSON"

  mark_done "$TAG"
  release_lock
  echo "=== [$(date)] $TAG DONE ==="
  if [ -n "${SMOKE_ONLY:-}" ]; then echo "SMOKE_ONLY set, stopping"; exit 0; fi
done

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "WORKER DONE $(date)"

#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdl-fam13q
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/fam13q_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/fam13q_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# Cross-model evaluation on questions selected independently of the source label (external
# review, item 3). The one-question design asks a finding-specific question on the 2,707 positive
# source cases and the composite question on the 492 negative ones, so a rule that answers yes to
# every finding-specific question and no to the composite scores 100% on the source label without
# reading anything. Source-image accuracy on that design therefore cannot establish competence.
#
# This runs the same four cells, under the answer instruction with generated answers, on a
# PRESPECIFIED set of finding-specific questions asked of every case regardless of its label. The
# rule was fixed before any result was seen: findings whose source-label yes-rate on the 3,199
# test cases lies between 20% and 80%, so every question has both classes. That selects six:
# atelectasis 22.3%, cardiomegaly 27.1%, edema 20.8%, lung opacity 32.0%, pleural effusion 32.4%,
# support devices 32.7%. No finding is chosen or dropped by how it responds.
#
# One array task per model; each task walks the six findings under a mkdir lock so extra workers
# can be added per model without repeating work. run_second_family.py writes per-cell JSON as it
# goes, so a preempted cell is re-run from its own start, not from the model's.
#
#   MODEL_IDX=0 sbatch slurm/69-family-prespecified.sh        # array 0-1: two workers per model
#   LIMIT=5 SMOKE_ONLY=1 sbatch --array=0 --time=00:45:00 slurm/69-family-prespecified.sh

set -euo pipefail
WT="${WT:-/orcd/pool/005/sebasmos/code/modalens-wt-order}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"; setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_second_family.py modalens/render.py
python -c "import modalens; print('[69] modalens from', modalens.__file__)"

MODEL_IDX="${MODEL_IDX:-0}"
case "$MODEL_IDX" in
  0) MODEL=Qwen/Qwen3.5-9B;  REVISION=c202236235762e1c871ad0ccb60c8ee5ba337b9a; ARCH=qwen3vl;    SLUG=qwen35-9b ;;
  1) MODEL=Qwen/Qwen3.5-27B; REVISION="${REV27B:?set REV27B}";                      ARCH=qwen3vl;    SLUG=qwen35-27b ;;
  2) MODEL=llava-hf/llava-v1.6-mistral-7b-hf; REVISION="${REVLLAVA:?set REVLLAVA}"; ARCH=llava_next; SLUG=llava16-mistral7b ;;
  *) echo "bad MODEL_IDX $MODEL_IDX" >&2; exit 1 ;;
esac
FINDINGS=(atelectasis cardiomegaly edema lung_opacity pleural_effusion support_devices)
TASK="${SLURM_ARRAY_TASK_ID:-0}"; N=${#FINDINGS[@]}
ROT=(); for (( k=0; k<N; k++ )); do ROT+=("${FINDINGS[$(( (TASK + k) % N ))]}"); done
LIMIT="${LIMIT:-0}"; MAX_PIXELS="${MAX_PIXELS:-802816}"; GEN="${GEN:-8}"
OUTROOT="$WORK/family-prespecified/$SLUG"; [ "$LIMIT" != "0" ] && OUTROOT="$OUTROOT/smoke_n$LIMIT"
mkdir -p "$OUTROOT" "$WORK/logs" "$WORK/flags"
CELLS=(report_concordant report_discordant noreport_concordant noreport_discordant)

CUR=""; release() { [ -n "$CUR" ] && [ -d "$CUR" ] && rm -rf "$CUR"; CUR=""; }
trap 'echo "[$(date)] signal, releasing lock, requeue $SLURM_JOB_ID"; release; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release' EXIT
echo "=== fam13q $SLUG task=$TASK model=$MODEL rev=${REVISION:0:12} arch=$ARCH limit=$LIMIT ==="; date; nvidia-smi --query-gpu=name --format=csv,noheader

for F in "${ROT[@]}"; do
  TAG="fam13q_${SLUG}_${F}"; [ "$LIMIT" != "0" ] && TAG="${TAG}_n$LIMIT"
  if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; continue; fi
  LOCK="$WORK/flags/.lock_$TAG"
  if [ -d "$LOCK" ]; then
    OWNER=$(cat "$LOCK/owner" 2>/dev/null || echo ""); set +e; ST=$(squeue -h -j "$OWNER" -o "%T" 2>/dev/null); RC=$?; set -e
    if [ -n "$OWNER" ] && { [ "$RC" -ne 0 ] || [ -n "$ST" ]; }; then echo "[$(date)] $TAG claimed by $OWNER, skipping"; continue; fi
    rm -rf "$LOCK"
  fi
  mkdir "$LOCK" 2>/dev/null || { echo "[$(date)] $TAG lost claim race"; continue; }
  echo "${SLURM_JOB_ID:-nojob}" > "$LOCK/owner"; CUR="$LOCK"
  PAIRS="$WORK/pairs/mimic_test_${F}.json"; [ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }
  OUT="$OUTROOT/$F"; mkdir -p "$OUT"
  LIM=(); [ "$LIMIT" != "0" ] && LIM=(--limit "$LIMIT")
  echo "=== [$(date)] $SLUG finding=$F -> $OUT ==="
  python scripts/run_second_family.py run --pairs "$PAIRS" --out-dir "$OUT" --cells "${CELLS[@]}" \
      --model "$MODEL" --revision "$REVISION" --arch "$ARCH" --max-pixels "$MAX_PIXELS" \
      --answer-instruction --generate "$GEN" --device-map cuda "${LIM[@]}" \
      > >(tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
  PID=$!; wait "$PID"
  for C in "${CELLS[@]}"; do [ -f "$OUT/cell_${C}.json" ] || { echo "ERROR: $OUT/cell_${C}.json missing" >&2; exit 1; }; done
  python scripts/run_second_family.py summarize --out-dir "$OUT" --n-boot 2000 --seed 0 > >(tee -a "$WORK/logs/${TAG}_summary.log") 2>&1
  mark_done "$TAG"; release; echo "=== [$(date)] $TAG DONE ==="
  [ -n "${SMOKE_ONLY:-}" ] && { echo "SMOKE_ONLY, stopping"; exit 0; }
done
echo "WORKER DONE $(date)"

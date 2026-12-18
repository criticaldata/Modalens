#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-ansorder
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/ansorder_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/ansorder_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# Reversed answer order in the instruction (second external review, item 10: answer order as a
# prompt factor).
#
# The readout validation (slurm/40-readout-validation.sh) appends "Answer with exactly Yes or No."
# to the question. This repeats its four WITH-instruction passes on the 3,199-pair test cohort
# with the options reversed, "Answer with exactly No or Yes.", and nothing else changed: arm
# `full` (report present) and arm `image_only` (report absent), each on the concordant and the
# substituted image, --generate 8 as before. Four passes of 3,199. The default-order outputs are
# NOT rerun; the summarizer (scripts/summarize_answer_order.py) reads them from
# $WORK/readout-validation/<arm>_<side>_instr.json and pairs the two orders case by case.
#
# Two workers walk the unit list forward and claim the next unclaimed unit through an atomic
# mkdir lock; a preempted or timed-out worker drops its lock in the USR1 trap and requeues; done
# flags mean nothing finished is repeated. Each worker first runs a 5-case smoke of both arms
# with the reversed instruction (task 0: concordant, task 1: discordant) and exits if it fails,
# so a broken flag costs minutes, not a slot for hours. The smoke prints the rendered prompt and
# the generation per arm to the log, which is where the reversed instruction is checked by eye.
#
# Outputs: $WORK/answer-order/<arm>_<side>_instr_noyes.json (same per-case content as the
# readout validation, plus the exact instruction string). Generated text can echo the
# (de-identified) report, so it stays under $WORK. No residuals.
#
#   sbatch slurm/41-answer-order.sh                                # 2 h100 workers
#   SMOKE_ONLY=1 sbatch --array=0 slurm/41-answer-order.sh         # smoke and stop

set -euo pipefail
WT="${WT:-/home/sebasmos/orcd/scratch/modalens-wt/anso}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_modality_ablation.py scripts/summarize_answer_order.py modalens/render.py
python -c "import modalens, sys; print('[41] modalens from', modalens.__file__)"
grep -q -- "--answer-instruction-text" "$WT/scripts/run_modality_ablation.py" \
  || { echo "ERROR: driver in $WT lacks --answer-instruction-text" >&2; exit 1; }

# arm:side, priority order
UNITS_DEFAULT=(
  "full:concordant" "full:discordant"
  "image_only:concordant" "image_only:discordant"
)
if [ -n "${UNIT_LIST:-}" ]; then IFS=',' read -r -a UNITS <<< "$UNIT_LIST"; else UNITS=("${UNITS_DEFAULT[@]}"); fi

MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
N_BOOT="${N_BOOT:-2000}"
GEN="${GEN:-8}"
SMOKE_LIMIT="${SMOKE_LIMIT:-5}"
INSTR_TEXT="${INSTR_TEXT:-Answer with exactly No or Yes.}"
SUFFIX="${SUFFIX:-noyes}"
PAIRS="$WORK/pairs/mimic_test.json"
OUTDIR="$WORK/answer-order"
mkdir -p "$OUTDIR" "$OUTDIR/smoke_n${SMOKE_LIMIT}" "$WORK/logs"
[ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] preemption/time-limit signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

TASK="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== answer-order worker task=$TASK model=$MODEL gen=$GEN instruction='$INSTR_TEXT' ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_driver() {  # ARM SIDE JSON LOGTAG [extra args...]
  local ARM="$1" SIDE="$2" JSON="$3" LOGTAG="$4"; shift 4
  python scripts/run_modality_ablation.py \
      --pairs "$PAIRS" \
      --out "$JSON" \
      --arms $ARM \
      --image-side "$SIDE" \
      --generate "$GEN" \
      --answer-instruction-text "$INSTR_TEXT" \
      --model "$MODEL" \
      --revision "$REVISION" \
      --device-map auto \
      --n-boot "$N_BOOT" \
      --seed 0 \
      "$@" \
      > >(tee -a "$WORK/logs/${LOGTAG}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
  # background + wait, not a foreground pipeline: bash only runs a signal trap once the
  # foreground command returns, so a foreground driver would swallow the USR1 that arrives
  # 120 s before preemption and the lock would never be released. `wait` is interruptible.
  local DRIVER_PID=$!
  wait "$DRIVER_PID"
  [ -f "$JSON" ] || { echo "ERROR: driver exited without writing $JSON" >&2; exit 1; }
  python - "$JSON" "$INSTR_TEXT" <<'PY'
import json, sys
run = json.load(open(sys.argv[1]))
assert run["answer_instruction"] == sys.argv[2], (run["answer_instruction"], sys.argv[2])
assert run["answer_instruction_is_default"] is False
for arm, tpl in run["prompt_templates"].items():
    text = next(b["text"] for b in tpl if b.get("type") == "text")
    assert text.endswith(sys.argv[2]), (arm, text)
print(f"[41] {sys.argv[1]}: instruction recorded as {run['answer_instruction']!r}, templates end with it")
PY
}

# Smoke: both arms, 5 cases, one side per worker so the two together cover both sides.
if [ "$TASK" = "0" ]; then S_SIDE=concordant; else S_SIDE=discordant; fi
S_TAG="ansorder_smoke_${S_SIDE}_${SUFFIX}_n${SMOKE_LIMIT}"
if is_done "$S_TAG" && [ -z "${SMOKE_ONLY:-}" ]; then
  echo "[$(date)] $S_TAG done, skipping smoke"
else
  S_JSON="$OUTDIR/smoke_n${SMOKE_LIMIT}/full+image_only_${S_SIDE}_instr_${SUFFIX}.json"
  echo "=== [$(date)] SMOKE side=$S_SIDE instruction='$INSTR_TEXT' limit=$SMOKE_LIMIT -> $S_JSON ==="
  run_driver "full image_only" "$S_SIDE" "$S_JSON" "$S_TAG" --limit "$SMOKE_LIMIT"
  mark_done "$S_TAG"
  echo "=== [$(date)] $S_TAG DONE ==="
  if [ -n "${SMOKE_ONLY:-}" ]; then echo "SMOKE_ONLY set, stopping"; exit 0; fi
fi

for UNIT in "${UNITS[@]}"; do
  IFS=':' read -r ARM SIDE <<< "$UNIT"
  TAG="ansorder_${ARM}_${SIDE}_${SUFFIX}"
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

  JSON="$OUTDIR/${ARM}_${SIDE}_instr_${SUFFIX}.json"
  echo "=== [$(date)] unit arm=$ARM side=$SIDE instruction='$INSTR_TEXT' -> $JSON ==="
  run_driver "$ARM" "$SIDE" "$JSON" "$TAG"
  mark_done "$TAG"
  release_lock
  echo "=== [$(date)] $TAG DONE ==="
done

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "WORKER DONE $(date)"

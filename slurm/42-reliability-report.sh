#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=mdl-reliab
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/reliab_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/reliab_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# Explicit reliability warning in the prompt (seventh review, item 1).
#
# The seventh review's first point: the paper's prompt never tells the model the report might
# not describe the image, so deferring to the report can be a rational reading of an
# under-specified prompt rather than evidence that the image is ignored. This arm says it
# outright. The full report is kept verbatim and the text block is prefixed with "The report
# below may not describe this image and may be wrong; answer from the image and treat the
# report only as unverified context.", with "Answer with exactly Yes or No." appended to the
# question (both strings are constants in scripts/run_modality_ablation.py and are written
# into the output). Arm `full` of the one-question design (MedGemma-27B, 3,199 test cases, 293
# patients) runs on the concordant and on the substituted image with --generate 8, so the flip
# rate can be read from the yes/no logits and from the generated answer.
#
# The companion arm is slurm/41-historical-report.sh, which frames the report as old but true;
# this one frames it as possibly false, the stronger warning. Same driver, cohort, model
# revision, instruction and case order, so the summarizer can pair the three framings case by
# case.
#
# One worker, one H100, the two passes in sequence (about 25 to 35 min each). A 5-case smoke
# of the concordant pass runs first and stops the job if the driver is broken; it prints the
# rendered prompt so the two strings can be checked in the log. Done flags mean a requeued
# (preempted) job skips the finished pass. No residuals are cached. --device-map cuda is
# mandatory: under auto an earlier 27B run loaded silently on the CPU.
#
# Outputs: $WORK/reliability-report/full_{concordant,discordant}.json (per case the readout,
# the yes/no logits, the generated text and its parse, the family masses, the top-1 token).
# Generated text can echo the (de-identified) report, so it stays under $WORK.
#
#   sbatch slurm/42-reliability-report.sh
#   SMOKE_ONLY=1 sbatch slurm/42-reliability-report.sh     # smoke and stop

set -euo pipefail
WT="${WT:-/orcd/scratch/orcd/011/sebasmos/modalens-wt/reliab}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_modality_ablation.py modalens/render.py
python -c "import modalens, sys; print('[42] modalens from', modalens.__file__)"

MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
N_BOOT="${N_BOOT:-2000}"
GEN="${GEN:-8}"
SMOKE_LIMIT="${SMOKE_LIMIT:-5}"
PAIRS="$WORK/pairs/mimic_test.json"
OUTDIR="$WORK/reliability-report"
mkdir -p "$OUTDIR" "$OUTDIR/smoke_n${SMOKE_LIMIT}" "$WORK/logs"
[ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }

trap 'echo "[$(date)] preemption/time-limit signal, requeueing $SLURM_JOB_ID"; \
      scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1

echo "=== reliability-report worker job=${SLURM_JOB_ID:-nojob} model=$MODEL gen=$GEN ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_driver() {  # SIDE JSON LOGTAG [extra args...]
  local SIDE="$1" JSON="$2" LOGTAG="$3"; shift 3
  python scripts/run_modality_ablation.py \
      --pairs "$PAIRS" \
      --out "$JSON" \
      --arms full \
      --image-side "$SIDE" \
      --report-transform reliability_report \
      --answer-instruction \
      --generate "$GEN" \
      --model "$MODEL" \
      --revision "$REVISION" \
      --device-map cuda \
      --n-boot "$N_BOOT" \
      --seed 0 \
      "$@" \
      > >(tee -a "$WORK/logs/${LOGTAG}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
  # background + wait, not a foreground pipeline: bash only runs a signal trap once the
  # foreground command returns, so a foreground driver would swallow the USR1 that arrives
  # 120 s before preemption. `wait` is interruptible.
  local DRIVER_PID=$!
  wait "$DRIVER_PID"
  [ -f "$JSON" ] || { echo "ERROR: driver exited without writing $JSON" >&2; exit 1; }
}

S_TAG="reliab_smoke_concordant_n${SMOKE_LIMIT}"
if is_done "$S_TAG" && [ -z "${SMOKE_ONLY:-}" ]; then
  echo "[$(date)] $S_TAG done, skipping smoke"
else
  S_JSON="$OUTDIR/smoke_n${SMOKE_LIMIT}/full_concordant.json"
  echo "=== [$(date)] SMOKE side=concordant limit=$SMOKE_LIMIT -> $S_JSON ==="
  run_driver concordant "$S_JSON" "$S_TAG" --limit "$SMOKE_LIMIT"
  mark_done "$S_TAG"
  echo "=== [$(date)] $S_TAG DONE ==="
  if [ -n "${SMOKE_ONLY:-}" ]; then echo "SMOKE_ONLY set, stopping"; exit 0; fi
fi

for SIDE in concordant discordant; do
  TAG="reliab_full_${SIDE}"
  if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; continue; fi
  JSON="$OUTDIR/full_${SIDE}.json"
  echo "=== [$(date)] pass side=$SIDE -> $JSON ==="
  run_driver "$SIDE" "$JSON" "$TAG"
  mark_done "$TAG"
  echo "=== [$(date)] $TAG DONE ==="
done

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "WORKER DONE $(date)"

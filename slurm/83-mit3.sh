#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:55:00
#SBATCH --job-name=ml_mit3
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/mitigation-gpu/logs/ml_mit3_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/mitigation-gpu/logs/ml_mit3_%A_%a.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h200:1

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS
MWORK="$REPO/work/modalens-runs/mitigation-gpu"
OUTDIR="$MWORK/mit3"
LOCKDIR="$MWORK/locks"
FLAGDIR="$MWORK/flags"
mkdir -p "$OUTDIR/stale_prior" "$OUTDIR/describe_first" "$LOCKDIR" "$FLAGDIR" "$MWORK/logs"

if [ -z "${HF_TOKEN:-}" ] && [ -f "$HOME/.bashrc" ]; then
  HF_TOKEN="$(grep -E '^export HF_TOKEN=' "$HOME/.bashrc" | tail -n1 | cut -d= -f2- | tr -d '"'\''')"
  export HF_TOKEN
fi
[ -n "${HF_TOKEN:-}" ] || { echo "ERROR: HF_TOKEN missing" >&2; exit 1; }

module load cuda/12.9.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO"
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export NO_RESIDUALS=1

PY=/home/sebasmos/.conda/envs/medcalc-vllm/bin/python
cd "$REPO"

echo "[ml_mit3] job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-0} host=$(hostname) head=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

FINDINGS=(
  "Atelectasis" "Cardiomegaly" "Consolidation" "Edema"
  "Enlarged Cardiomediastinum" "Fracture" "Lung Lesion" "Lung Opacity"
  "Pleural Effusion" "Pleural Other" "Pneumonia" "Pneumothorax"
  "Support Devices"
)

CURRENT_LOCK=""
cleanup_lock() {
  if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then
    rm -rf "$CURRENT_LOCK"
  fi
}
PID=""
trap cleanup_lock EXIT
trap 'echo "[$(date)] USR1 preemption signal; stopping python cleanly and requeueing"; [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null || true; [ -n "$PID" ] && wait "$PID" 2>/dev/null || true; cleanup_lock; scontrol requeue "${SLURM_JOB_ID}"; exit 0' USR1

claim_unit() {
  local tag="$1"
  local ldir="$LOCKDIR/.lock_${tag}"
  local owner="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-$$}}_${SLURM_ARRAY_TASK_ID:-0}"
  if mkdir "$ldir" 2>/dev/null; then
    echo "$owner" > "$ldir/owner"
    CURRENT_LOCK="$ldir"
    return 0
  fi
  if [ -f "$ldir/owner" ]; then
    local prev_owner prev_jid
    prev_owner="$(cat "$ldir/owner" 2>/dev/null || true)"
    prev_jid="${prev_owner%%_*}"
    if [ -n "$prev_jid" ] && squeue -j "$prev_jid" -h 2>/dev/null | grep -q .; then
      return 1
    fi
    rm -rf "$ldir"
    if mkdir "$ldir" 2>/dev/null; then
      echo "$owner" > "$ldir/owner"
      CURRENT_LOCK="$ldir"
      return 0
    fi
  fi
  return 1
}

TASK="${SLURM_ARRAY_TASK_ID:-0}"
OFFSET="${OFFSET:-0}"

UNITS=()
for FN in "${FINDINGS[@]}"; do UNITS+=("stale_prior:${FN}"); done
for FN in "${FINDINGS[@]}"; do UNITS+=("describe_first:${FN}"); done

echo "=== [$(date)] Running single-model-load batched MIT-3 worker (offset=$((TASK + OFFSET))) ==="
"$PY" scripts/run_mit3_prior_prompt.py \
  --all-findings \
  --pair-batch-size "${PAIR_BATCH_SIZE:-8}" \
  --desc-batch-size "${DESC_BATCH_SIZE:-16}" \
  --offset "$((TASK + OFFSET))" \
  --descriptions-file "$OUTDIR/descriptions.json" \
  --dir "$OUTDIR" &
PID=$!
wait "$PID"

# Auto-summarize once all 26 units complete
ALL_DONE=1
for ENTRY in "${UNITS[@]}"; do
  VAR="${ENTRY%%:*}"
  FN="${ENTRY#*:}"
  SLUG="$(echo "$FN" | tr '[:upper:] ' '[:lower:]_')"
  if [ ! -f "$FLAGDIR/.done_mit3_${VAR}_${SLUG}" ]; then
    ALL_DONE=0
    break
  fi
done

if [ "$ALL_DONE" -eq 1 ] && [ ! -f "$FLAGDIR/.done_mit3_record" ]; then
  if claim_unit "mit3_summarize_record"; then
    if [ ! -f "$FLAGDIR/.done_mit3_record" ]; then
      echo "=== [$(date)] All 26 MIT-3 units complete; writing schema-valid run record ==="
      "$PY" scripts/run_mit3_prior_prompt.py \
        --summarize \
        --dir "$OUTDIR" \
        --out-dir "$REPO/results/mimic-cxr/tmp_mit3_${SLURM_JOB_ID:-0}" \
        --write-record
      touch "$FLAGDIR/.done_mit3_record"
    fi
    cleanup_lock; CURRENT_LOCK=""
  fi
fi

echo "[ml_mit3] WORKER COMPLETE $(date)"

#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=ml_mit5b
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/mitigation-gpu/logs/ml_mit5b_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/mitigation-gpu/logs/ml_mit5b_%j.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS
MWORK="$REPO/work/modalens-runs/mitigation-gpu"
OUTDIR="$MWORK/mit5b_text_only_instructed"
FLAGDIR="$MWORK/flags"
LOCKDIR="$MWORK/locks"
mkdir -p "$OUTDIR" "$FLAGDIR" "$LOCKDIR" "$MWORK/logs"

if [ -f "$FLAGDIR/.done_mit5b_txt_all13" ]; then
  echo "[ml_mit5b] Already completed; exiting."
  exit 0
fi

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

PID=""
trap 'echo "[$(date)] USR1 preemption signal; stopping python cleanly and requeueing"; [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null || true; [ -n "$PID" ] && wait "$PID" 2>/dev/null || true; scontrol requeue "${SLURM_JOB_ID}"; exit 0' USR1

FINDINGS=(
  "Atelectasis" "Cardiomegaly" "Consolidation" "Edema"
  "Enlarged Cardiomediastinum" "Fracture" "Lung Lesion" "Lung Opacity"
  "Pleural Effusion" "Pleural Other" "Pneumonia" "Pneumothorax"
  "Support Devices"
)

echo "=== [$(date)] Running single-model-load batched MIT-5b instructed text_only ==="
"$PY" scripts/run_mit3_prior_prompt.py \
  --variant text_only_instructed \
  --all-findings \
  --text-batch-size "${TEXT_BATCH_SIZE:-32}" \
  --offset "${OFFSET:-0}" &
PID=$!
wait "$PID"

ALL_DONE=1
for FN in "${FINDINGS[@]}"; do
  SLUG="$(echo "$FN" | tr '[:upper:] ' '[:lower:]_')"
  [ -f "$FLAGDIR/.done_mit5b_txt_${SLUG}" ] || ALL_DONE=0
done
[ "$ALL_DONE" -eq 1 ] && touch "$FLAGDIR/.done_mit5b_txt_all13"
echo "[ml_mit5b] COMPLETE $(date)"

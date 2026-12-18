#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --job-name=ml_w5_maira2
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave5/w5b_two_image_maira2/logs/ml_w5_maira2_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave5/w5b_two_image_maira2/logs/ml_w5_maira2_%j.err
#SBATCH --exclude=node3101,node3300,node4301,node4500,node5201
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h200:1

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS
OUTDIR="$REPO/work/modalens-runs/wave5/w5b_two_image_maira2"
ARCH="${ARCH:-medgemma}"
RUN_TAG="${ARCH}${LORA_PATH:+_mit6}"
mkdir -p "$OUTDIR/logs"
if [ -f "$OUTDIR/.done_${RUN_TAG}" ]; then echo "[ml_w5_maira2] Already completed for $RUN_TAG"; exit 0; fi

CHILD_PID=""
handle_usr1() {
  echo "[$(date)] [ml_w5_maira2] SIGUSR1 received; saving checkpoint cleanly"
  if [ -n "${CHILD_PID:-}" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -USR1 "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    scontrol requeue "$SLURM_JOB_ID" 2>/dev/null || true
  fi
  exit 0
}
trap handle_usr1 USR1

if [ -z "${HF_TOKEN:-}" ] && [ -f "$HOME/.bashrc" ]; then
  HF_TOKEN="$(grep -E '^export HF_TOKEN=' "$HOME/.bashrc" | tail -n1 | cut -d= -f2- | tr -d '"'\''')"
  export HF_TOKEN
fi
module load cuda/12.9.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO"
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export MODALENS_MIMIC_SECTION_RULES="$REPO/work/private/mimic_cxr_section_rules.json"
export NO_RESIDUALS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/sebasmos/.conda/envs/medcalc-vllm/bin/python
cd "$REPO"
GPU_NAME="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
echo "[ml_w5_maira2] job=${SLURM_JOB_ID:-local} arch=$ARCH host=$(hostname) gpu=$GPU_NAME head=$(git rev-parse --short HEAD)"

LORA_ARGS=()
if [ -n "${LORA_PATH:-}" ]; then
  LORA_ARGS+=(--lora-path "$LORA_PATH")
fi

if [ ! -f "$OUTDIR/.smoke_${RUN_TAG}" ]; then
  echo "[ml_w5_maira2] === 5-CASE SMOKE ($ARCH) ==="
  "$PY" scripts/run_wave5b_two_image_maira2.py \
    --arch "$ARCH" \
    --work-dir "$OUTDIR" \
    --smoke-limit 5 \
    --checkpoint-every 16 \
    "${LORA_ARGS[@]}" &
  CHILD_PID=$!
  wait "$CHILD_PID"
  CHILD_PID=""
  touch "$OUTDIR/.smoke_${RUN_TAG}"
fi

echo "[ml_w5_maira2] === FULL 400-CASE RUN ($ARCH) ==="
"$PY" scripts/run_wave5b_two_image_maira2.py \
  --arch "$ARCH" \
  --work-dir "$OUTDIR" \
  --limit 400 \
  --checkpoint-every 16 \
  "${LORA_ARGS[@]}" &
CHILD_PID=$!
wait "$CHILD_PID"
CHILD_PID=""

echo "[ml_w5_maira2] === SUMMARIZE + WRITE RECORD ($ARCH) ==="
"$PY" scripts/run_wave5b_two_image_maira2.py \
  --arch "$ARCH" \
  --work-dir "$OUTDIR" \
  --n-boot 2000 \
  --seed 0 \
  --hardware-note "MIT ORCD $GPU_NAME (${SLURM_JOB_PARTITION:-mit_normal_gpu}), bf16" \
  "${LORA_ARGS[@]}" \
  --summarize \
  --write-record &
CHILD_PID=$!
wait "$CHILD_PID"
CHILD_PID=""

touch "$OUTDIR/.done_${RUN_TAG}"
echo "[ml_w5_maira2] COMPLETE $ARCH $(date)"

#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --job-name=ml_w5_mit6_27b
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave5/mit6_lora_27b/logs/ml_w5_mit6_27b_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave5/mit6_lora_27b/logs/ml_w5_mit6_27b_%j.err
#SBATCH --exclude=node3101,node3300,node4301,node4500,node5201
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h200:1

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS
OUTDIR="$REPO/work/modalens-runs/wave5/mit6_lora_27b"
mkdir -p "$OUTDIR/smoke" "$OUTDIR/logs"
if [ -f "$OUTDIR/.done" ]; then echo "[ml_w5_mit6_27b] Already completed (.done exists)"; exit 0; fi

CHILD_PID=""
handle_usr1() {
  echo "[$(date)] [ml_w5_mit6_27b] SIGUSR1 received; saving checkpoint cleanly"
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
echo "[ml_w5_mit6_27b] job=${SLURM_JOB_ID:-local} host=$(hostname) gpu=$GPU_NAME head=$(git rev-parse --short HEAD)"

if [ ! -f "$OUTDIR/smoke/.done" ]; then
  echo "[ml_w5_mit6_27b] === 5-CASE SMOKE ==="
  "$PY" scripts/run_wave5a_mit6_lora.py \
    --model 27b \
    --save-dir "$OUTDIR/smoke" \
    --limit 5 \
    --findings atelectasis \
    --checkpoint-every 16 \
    --pair-batch-size 4 &
  CHILD_PID=$!
  wait "$CHILD_PID"
  CHILD_PID=""
  touch "$OUTDIR/smoke/.done"
  echo "[ml_w5_mit6_27b] === SMOKE PASSED ==="
fi

echo "[ml_w5_mit6_27b] === TRAIN + EVAL (MIMIC-CXR + IU X-RAY) ==="
"$PY" scripts/run_wave5a_mit6_lora.py \
  --model 27b \
  --save-dir "$OUTDIR" \
  --eval-protocol 6f \
  --lora-r 16 \
  --lora-alpha 32 \
  --checkpoint-every 16 \
  --pair-batch-size 8 &
CHILD_PID=$!
wait "$CHILD_PID"
CHILD_PID=""

echo "[ml_w5_mit6_27b] === SUMMARIZE + WRITE RECORD ==="
"$PY" scripts/run_wave5a_mit6_lora.py \
  --model 27b \
  --save-dir "$OUTDIR" \
  --eval-protocol 6f \
  --n-boot 2000 \
  --seed 0 \
  --hardware-note "MIT ORCD $GPU_NAME (${SLURM_JOB_PARTITION:-mit_normal_gpu}), bf16 LoRA r=16 alpha=32" \
  --summarize \
  --write-record &
CHILD_PID=$!
wait "$CHILD_PID"
CHILD_PID=""

touch "$OUTDIR/.done"
echo "[ml_w5_mit6_27b] COMPLETE $(date)"

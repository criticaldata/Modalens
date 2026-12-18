#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=03:30:00
#SBATCH --job-name=ml_w5_rprobe
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave5/w5c_router_probe/logs/ml_w5_rprobe_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave5/w5c_router_probe/logs/ml_w5_rprobe_%j.err
#SBATCH --exclude=node3101,node3300,node4301,node4500,node5201
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h200:1

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS
OUTDIR="$REPO/work/modalens-runs/wave5/w5c_router_probe"
mkdir -p "$OUTDIR/smoke" "$OUTDIR/logs"
if [ -f "$OUTDIR/.done" ]; then echo "[ml_w5_rprobe] Already completed (.done exists)"; exit 0; fi

CHILD_PID=""
handle_usr1() {
  echo "[$(date)] [ml_w5_rprobe] SIGUSR1 received; saving checkpoint cleanly"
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
echo "[ml_w5_rprobe] job=${SLURM_JOB_ID:-local} host=$(hostname) gpu=$GPU_NAME head=$(git rev-parse --short HEAD)"

MIT_ARGS=()
if [ -n "${MIT_PREDS:-}" ]; then
  MIT_ARGS+=(--mit-preds "$MIT_PREDS")
fi

if [ ! -f "$OUTDIR/smoke/.done" ]; then
  echo "[ml_w5_rprobe] === 5-CASE SMOKE ==="
  "$PY" scripts/run_wave5c_router_heads_and_probe_gate.py \
    --work-dir "$OUTDIR" \
    --smoke-limit 5 \
    --max-layer 22 \
    --k-values 8 16 32 64 \
    --checkpoint-every 16 &
  CHILD_PID=$!
  wait "$CHILD_PID"
  CHILD_PID=""
  touch "$OUTDIR/smoke/.done"
  echo "[ml_w5_rprobe] === SMOKE PASSED ==="
fi

echo "[ml_w5_rprobe] === FULL ROUTER HEADS + CONFLICT PROBE GATE RUN ==="
"$PY" scripts/run_wave5c_router_heads_and_probe_gate.py \
  --work-dir "$OUTDIR" \
  --dev-limit 200 \
  --test-limit 400 \
  --max-layer 22 \
  --k-values 8 16 32 64 \
  --checkpoint-every 16 &
CHILD_PID=$!
wait "$CHILD_PID"
CHILD_PID=""

echo "[ml_w5_rprobe] === SUMMARIZE + WRITE RECORD ==="
"$PY" scripts/run_wave5c_router_heads_and_probe_gate.py \
  --work-dir "$OUTDIR" \
  --n-boot 2000 \
  --seed 0 \
  --hardware-note "MIT ORCD $GPU_NAME (${SLURM_JOB_PARTITION:-mit_normal_gpu}), MedGemma-27B eager bf16" \
  "${MIT_ARGS[@]}" \
  --summarize \
  --write-record &
CHILD_PID=$!
wait "$CHILD_PID"
CHILD_PID=""

touch "$OUTDIR/.done"
echo "[ml_w5_rprobe] COMPLETE $(date)"

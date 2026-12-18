#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --job-name=ml_w3_iuxray
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave3/iuxray/logs/ml_w3_iuxray_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave3/iuxray/logs/ml_w3_iuxray_%j.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:b200:1

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS
OUTDIR="$REPO/work/modalens-runs/wave3/iuxray"
mkdir -p "$OUTDIR/smoke" "$OUTDIR/logs"

if [ -z "${HF_TOKEN:-}" ] && [ -f "$HOME/.bashrc" ]; then
  HF_TOKEN="$(grep -E '^export HF_TOKEN=' "$HOME/.bashrc" | tail -n1 | cut -d= -f2- | tr -d '"'\''')"
  export HF_TOKEN
fi
module load cuda/12.9.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO"
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export NO_RESIDUALS=1

PY=/home/sebasmos/.conda/envs/medcalc-vllm/bin/python
cd "$REPO"
echo "[ml_w3_iuxray] job=${SLURM_JOB_ID:-local} host=$(hostname) head=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PID=""
trap 'echo "[$(date)] USR1 preemption signal; stopping and requeueing"; [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null || true; [ -n "$PID" ] && wait "$PID" 2>/dev/null || true; scontrol requeue "${SLURM_JOB_ID}"; exit 0' USR1

if [ ! -f "$OUTDIR/smoke/.done_smoke" ]; then
  echo "=== [$(date)] 5-report SMOKE ==="
  "$PY" scripts/run_wave3_iuxray_mit.py --dir "$OUTDIR/smoke" --limit-reports 5 --pair-batch-size 4 --desc-batch-size 8 --overwrite &
  PID=$!; wait "$PID"; PID=""
  touch "$OUTDIR/smoke/.done_smoke"
  echo "=== [$(date)] SMOKE PASSED ==="
fi

if [ -n "${SMOKE_ONLY:-}" ]; then exit 0; fi

echo "=== [$(date)] FULL IU X-RAY MIT-2 + MIT-3 ==="
"$PY" scripts/run_wave3_iuxray_mit.py --dir "$OUTDIR" --pair-batch-size "${PAIR_BATCH_SIZE:-8}" --desc-batch-size "${DESC_BATCH_SIZE:-16}" &
PID=$!; wait "$PID"; PID=""

echo "=== [$(date)] SUMMARIZING IU X-RAY RECORD ==="
"$PY" scripts/run_wave3_iuxray_mit.py --summarize --dir "$OUTDIR" --write-record --n-boot 2000 --seed 0 \
  --hardware-note "MIT ORCD $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), bfloat16"
echo "[ml_w3_iuxray] COMPLETE $(date)"

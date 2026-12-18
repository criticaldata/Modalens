#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --job-name=ml_mit5a
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/mitigation-gpu/logs/ml_mit5a_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/mitigation-gpu/logs/ml_mit5a_%j.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS
MWORK="$REPO/work/modalens-runs/mitigation-gpu"
OUTDIR="$MWORK/mit5a"
FLAGDIR="$MWORK/flags"
mkdir -p "$OUTDIR" "$FLAGDIR" "$MWORK/logs"

if [ -f "$FLAGDIR/.done_mit5a_record" ]; then
  echo "[ml_mit5a] Already completed; exiting."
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

trap 'echo "[$(date)] USR1 preemption signal; requeueing"; scontrol requeue "${SLURM_JOB_ID}"; exit 0' USR1

GPU_NAME="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
echo "[ml_mit5a] job=${SLURM_JOB_ID:-local} host=$(hostname) gpu=$GPU_NAME head=$(git rev-parse --short HEAD)"

# 8-case smoke verification first
if [ ! -f "$FLAGDIR/.done_mit5a_smoke" ]; then
  echo "=== [$(date)] Running 8-case MIT-5a + R_L smoke check ==="
  "$PY" scripts/run_mit5a_soft_attn.py \
    --limit 8 \
    --n-boot 100 \
    --out-raw "$OUTDIR/smoke_mit5a_n8.json" \
    --out-dir "$OUTDIR/smoke_record_n8"
  touch "$FLAGDIR/.done_mit5a_smoke"
  echo "=== [$(date)] MIT-5a 8-case smoke PASSED ==="
  if [ -n "${SMOKE_ONLY:-}" ]; then exit 0; fi
fi

echo "=== [$(date)] Running full 400-case MIT-5a + MIT-4 per-case Pareto + R_L trajectory ==="
"$PY" scripts/run_mit5a_soft_attn.py \
  --limit 400 \
  --n-boot 2000 \
  --out-raw "$OUTDIR/mit5a_rl_n400.json" \
  --out-dir "$REPO/results/mimic-cxr/tmp_mit5a_${SLURM_JOB_ID:-0}" \
  --hardware-note "MIT ORCD $GPU_NAME ($SLURM_JOB_PARTITION), attn_implementation=eager, bfloat16" \
  --write-record &
PID=$!
wait "$PID"

touch "$FLAGDIR/.done_mit5a_record"
echo "[ml_mit5a] COMPLETE $(date)"

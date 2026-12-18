#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --job-name=ml_nla
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/mitigation-gpu/logs/ml_nla_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/mitigation-gpu/logs/ml_nla_%j.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h200:1

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS
MWORK="$REPO/work/modalens-runs/mitigation-gpu"
OUTDIR="$MWORK/nla"
FLAGDIR="$MWORK/flags"
LOCKDIR="$MWORK/locks"
mkdir -p "$OUTDIR" "$FLAGDIR" "$LOCKDIR" "$MWORK/logs"

if [ -f "$FLAGDIR/.done_nla_l41_record" ]; then
  echo "[ml_nla] Already completed; exiting."
  exit 0
fi

NLA_LOCK="$LOCKDIR/nla_l41.lock"
if ! mkdir "$NLA_LOCK" 2>/dev/null; then
  echo "[ml_nla] Another worker holds $NLA_LOCK; exiting cleanly."
  exit 0
fi
cleanup_lock() {
  rmdir "$NLA_LOCK" 2>/dev/null || true
}
trap cleanup_lock EXIT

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

PY=/home/sebasmos/.conda/envs/medcalc-vllm/bin/python
cd "$REPO"

trap 'echo "[$(date)] USR1 preemption signal; requeueing"; scontrol requeue "${SLURM_JOB_ID}"; exit 0' USR1

GPU_NAME="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
echo "[ml_nla] job=${SLURM_JOB_ID:-local} host=$(hostname) gpu=$GPU_NAME head=$(git rev-parse --short HEAD)"

echo "=== [$(date)] Running RE-01 20-case Gate + 400-case Paired Anthropic NLA L41 ==="
"$PY" scripts/run_nla_l41.py \
  --limit 400 \
  --gate-n 20 \
  --n-boot 2000 \
  --work-dir "$OUTDIR" \
  --out-dir "$REPO/results/mimic-cxr/tmp_nla_l41_${SLURM_JOB_ID:-0}" \
  --hardware-note "MIT ORCD $GPU_NAME ($SLURM_JOB_PARTITION), MedGemma-27B + kitft/nla-gemma3-27b-L41-{av,ar}, bfloat16" \
  --write-record &
PID=$!
wait "$PID"

touch "$FLAGDIR/.done_nla_l41_record"
echo "[ml_nla] COMPLETE $(date)"

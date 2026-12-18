#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=ml_w3_qwen
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave3/p22/qwen35-27b/logs/ml_w3_qwen_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave3/p22/qwen35-27b/logs/ml_w3_qwen_%j.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:b200:1

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS
OUTDIR="$REPO/work/modalens-runs/wave3/p22/qwen35-27b"
mkdir -p "$OUTDIR/smoke" "$OUTDIR/logs"

if [ -z "${HF_TOKEN:-}" ] && [ -f "$HOME/.bashrc" ]; then
  HF_TOKEN="$(grep -E '^export HF_TOKEN=' "$HOME/.bashrc" | tail -n1 | cut -d= -f2- | tr -d '"'\''')"
  export HF_TOKEN
fi
module load cuda/12.9.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
export PYTHONPATH="${EXTRA_PYPATH:+$EXTRA_PYPATH:}$REPO"
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export MODALENS_MIMIC_SECTION_RULES="$REPO/work/private/mimic_cxr_section_rules.json"
export NO_RESIDUALS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/sebasmos/.conda/envs/medcalc-vllm/bin/python
cd "$REPO"
echo "[ml_w3_qwen] job=${SLURM_JOB_ID:-local} host=$(hostname) head=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PID=""
trap 'echo "[$(date)] USR1 preemption signal; stopping and requeueing"; [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null || true; [ -n "$PID" ] && wait "$PID" 2>/dev/null || true; scontrol requeue "${SLURM_JOB_ID}"; exit 0' USR1

if [ ! -f "$OUTDIR/smoke/.done_smoke" ]; then
  echo "=== [$(date)] 5-case SMOKE (atelectasis) ==="
  "$PY" scripts/run_wave3_p22_qwen.py --dir "$OUTDIR/smoke" --findings atelectasis --limit 5 --pair-batch-size 2 --desc-batch-size 4 --overwrite &
  PID=$!; wait "$PID"; PID=""
  touch "$OUTDIR/smoke/.done_smoke"
  echo "=== [$(date)] SMOKE PASSED ==="
fi

if [ -n "${SMOKE_ONLY:-}" ]; then exit 0; fi

echo "=== [$(date)] FULL QWEN3.5-27B MIT-2 + MIT-3 (600+ cases x 6 findings) ==="
EXTRA_Q=(); if [ -n "${QWEN_ARMS:-}" ]; then read -r -a QA <<< "$QWEN_ARMS"; EXTRA_Q+=(--arms "${QA[@]}"); fi; if [ -n "${QWEN_FINDINGS:-}" ]; then read -r -a QF <<< "$QWEN_FINDINGS"; EXTRA_Q+=(--findings "${QF[@]}"); fi; if [ -n "${QWEN_UNBATCHED:-}" ]; then EXTRA_Q+=(--unbatched); fi; if [ -n "${QWEN_DEVICE_MAP:-}" ]; then EXTRA_Q+=(--device-map "$QWEN_DEVICE_MAP"); fi
"$PY" scripts/run_wave3_p22_qwen.py --dir "$OUTDIR" --target-n 600 --pair-batch-size "${PAIR_BATCH_SIZE:-4}" --desc-batch-size "${DESC_BATCH_SIZE:-8}" "${EXTRA_Q[@]}" &
PID=$!; wait "$PID"; PID=""

if [ -n "${NO_SUMMARIZE:-}" ]; then echo "[ml_w3_qwen helper] DONE $(date)"; exit 0; fi
echo "=== [$(date)] SUMMARIZING QWEN RECORD ==="
"$PY" scripts/run_wave3_p22_qwen.py --summarize --dir "$OUTDIR" --write-record --n-boot 2000 --seed 0 \
  --hardware-note "MIT ORCD $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), bfloat16"
echo "[ml_w3_qwen] COMPLETE $(date)"

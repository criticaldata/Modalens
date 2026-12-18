#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --job-name=ml_w3_chex
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave3/p22/chexagent/logs/ml_w3_chex_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave3/p22/chexagent/logs/ml_w3_chex_%j.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:rtx_a6000:1

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS
OUTDIR="$REPO/work/modalens-runs/wave3/p22/chexagent"
mkdir -p "$OUTDIR/smoke" "$OUTDIR/logs"

if [ -z "${HF_TOKEN:-}" ] && [ -f "$HOME/.bashrc" ]; then
  HF_TOKEN="$(grep -E '^export HF_TOKEN=' "$HOME/.bashrc" | tail -n1 | cut -d= -f2- | tr -d '"'\''')"
  export HF_TOKEN
fi
module load cuda/12.9.1 2>/dev/null || true
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO"
export HF_HOME=/home/sebasmos/orcd/pool/.huggingface
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export MODALENS_MIMIC_SECTION_RULES="$REPO/work/private/mimic_cxr_section_rules.json"
export NO_RESIDUALS=1

PY=/home/sebasmos/.conda/envs/chexagent/bin/python
cd "$REPO"
echo "[ml_w3_chex] job=${SLURM_JOB_ID:-local} host=$(hostname) head=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PID=""
trap 'echo "[$(date)] USR1 preemption signal; stopping and requeueing"; [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null || true; [ -n "$PID" ] && wait "$PID" 2>/dev/null || true; scontrol requeue "${SLURM_JOB_ID}"; exit 0' USR1

if [ ! -f "$OUTDIR/smoke/.done_smoke" ]; then
  echo "=== [$(date)] 5-case SMOKE ==="
  "$PY" scripts/run_wave3_p22_chexagent.py --dir "$OUTDIR/smoke" --limit 5 --overwrite &
  PID=$!; wait "$PID"; PID=""
  touch "$OUTDIR/smoke/.done_smoke"
  echo "=== [$(date)] SMOKE PASSED ==="
fi

if [ -n "${SMOKE_ONLY:-}" ]; then exit 0; fi

echo "=== [$(date)] FULL CHEXAGENT-2-3B MIT-2 + MIT-3 (n=3199) ==="
EXTRA_C=(); if [ -n "${CHEX_ARMS:-}" ]; then read -r -a CA <<< "$CHEX_ARMS"; EXTRA_C+=(--arms "${CA[@]}"); fi
"$PY" scripts/run_wave3_p22_chexagent.py --dir "$OUTDIR" "${EXTRA_C[@]}" &
PID=$!; wait "$PID"; PID=""

if [ -n "${NO_SUMMARIZE:-}" ]; then echo "[ml_w3_chex helper] DONE $(date)"; exit 0; fi
echo "=== [$(date)] SUMMARIZING CHEXAGENT RECORD ==="
"$PY" scripts/run_wave3_p22_chexagent.py --summarize --dir "$OUTDIR" --write-record --n-boot 2000 --seed 0 \
  --hardware-note "MIT ORCD $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), bfloat16, chexagent env"
echo "[ml_w3_chex] COMPLETE $(date)"

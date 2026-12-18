#!/bin/bash
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --job-name=ml_w4_mg4b
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave4/p1_medgemma4b/logs/ml_w4_mg4b_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave4/p1_medgemma4b/logs/ml_w4_mg4b_%j.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h200:1

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS
OUTDIR="$REPO/work/modalens-runs/wave4/p1_medgemma4b"
mkdir -p "$OUTDIR/smoke" "$OUTDIR/logs"
if [ -f "$OUTDIR/.done" ]; then echo "Already completed (.done exists)"; exit 0; fi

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
echo "[ml_w4_mg4b] job=${SLURM_JOB_ID:-local} host=$(hostname) head=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ ! -f "$OUTDIR/smoke/.done" ]; then
  echo "[ml_w4_mg4b] === 5-CASE SMOKE ==="
  "$PY" scripts/run_wave4_p1_medgemma4b_mit.py \
    --dir "$OUTDIR/smoke" \
    --limit 5 \
    --findings atelectasis \
    --pair-batch-size 5 \
    --desc-batch-size 5
  touch "$OUTDIR/smoke/.done"
  echo "[ml_w4_mg4b] === 5-CASE SMOKE PASSED ==="
fi

echo "[ml_w4_mg4b] === FULL 603x6 RUN ==="
"$PY" scripts/run_wave4_p1_medgemma4b_mit.py \
  --dir "$OUTDIR" \
  --pair-batch-size 16 \
  --desc-batch-size 16

echo "[ml_w4_mg4b] === SUMMARIZE ==="
"$PY" scripts/run_wave4_p1_medgemma4b_mit.py \
  --dir "$OUTDIR" \
  --summarize \
  --n-boot 2000 \
  --seed 0
touch "$OUTDIR/.done"
echo "[ml_w4_mg4b] COMPLETED ALL ARMS"

#!/usr/bin/env bash
#SBATCH --job-name=ml_w7_g11
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:30:00
#SBATCH --signal=B:USR1@180
#SBATCH --requeue
#SBATCH --exclude=node3101,node3300,node4301,node4500,node4602,node5201,node5702-c1
#SBATCH --output=work/modalens-runs/wave7/logs/%x_%j.out
#SBATCH --error=work/modalens-runs/wave7/logs/%x_%j.err

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/MODALENS
mkdir -p work/modalens-runs/wave7/logs

export NO_RESIDUALS=1
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/orcd/pool/005/sebasmos/code/MODALENS
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf
export TOKENIZERS_PARALLELISM=false

PY=/home/sebasmos/.conda/envs/medcalc-vllm/bin/python
MODEL_KEY="${MODEL_KEY:-4b}"
SAVE_DIR="${SAVE_DIR:-work/modalens-runs/wave7/g11_mg${MODEL_KEY}}"
PAIR_BS="${PAIR_BS:-16}"
VQA_BS="${VQA_BS:-16}"
P41_BS="${P41_BS:-8}"
LR="${LR:-1e-4}"
HW_NOTE="${HW_NOTE:-MIT ORCD GPU, bf16}"

echo "[ml_w7_g11] host=$(hostname) model=$MODEL_KEY save_dir=$SAVE_DIR py=$PY"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PY" scripts/run_wave7_g11_replay_mit6.py \
  --model "$MODEL_KEY" \
  --save-dir "$SAVE_DIR" \
  --pair-batch-size "$PAIR_BS" \
  --vqa-batch-size "$VQA_BS" \
  --p41-batch-size "$P41_BS" \
  --lr "$LR" \
  --hardware-note "$HW_NOTE"

#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --job-name=ml_w6_g3_mg
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave6/g3_single_error/logs/g3_mg_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave6/g3_single_error/logs/g3_mg_%j.err
#SBATCH --exclude=node3101,node3300,node4301,node4500,node4602,node5201,node5702-c1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:b200:1

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS
mkdir -p "$REPO/work/modalens-runs/wave6/g3_single_error/logs"
module load cuda/12.9.1 2>/dev/null || true
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REPO"
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf HF_HUB_CACHE=/orcd/pool/006/lceli_shared/models/hf/hub
export MODALENS_MIMIC_SECTION_RULES="$REPO/work/private/mimic_cxr_section_rules.json"
export NO_RESIDUALS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/sebasmos/.conda/envs/medcalc-vllm/bin/python
cd "$REPO"
GPU_NAME="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
echo "[g3:mg] job=${SLURM_JOB_ID} host=$(hostname) gpu=$GPU_NAME"
"$PY" scripts/run_wave6_gpu_g3_single_error.py \
  --arch medgemma --batch-size 12 \
  --hardware-note "MIT ORCD $GPU_NAME (${SLURM_JOB_PARTITION}), bf16"

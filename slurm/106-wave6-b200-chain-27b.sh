#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --job-name=ml_w6_27b_all
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave6/b200_chain_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/wave6/b200_chain_%j.err
#SBATCH --exclude=node3101,node3300,node4301,node4500,node4602,node5201,node5702-c1
#SBATCH --gres=gpu:b200:1

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS
module load cuda/12.9.1 2>/dev/null || true
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REPO"
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf HF_HUB_CACHE=/orcd/pool/006/lceli_shared/models/hf/hub
export MODALENS_MIMIC_SECTION_RULES="$REPO/work/private/mimic_cxr_section_rules.json"
export NO_RESIDUALS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/sebasmos/.conda/envs/medcalc-vllm/bin/python
cd "$REPO"
GPU_NAME="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
echo "=== [B200 CHAIN] job=${SLURM_JOB_ID} host=$(hostname) gpu=$GPU_NAME start=$(date) ==="

echo "=== STEP 1: G8 Mechanistic Loop-Closing (R_L + L41) ==="
"$PY" scripts/run_wave6_gpu_g8_mech_mit6.py \
  --hardware-note "MIT ORCD $GPU_NAME (${SLURM_JOB_PARTITION}), eager attn bf16" \
  --write-record

echo "=== STEP 2: G1-27B Anti-Forgetting & Non-Binary Transfer ==="
"$PY" scripts/run_wave6_gpu_g1_antiforgetting.py \
  --model 27b --batch-size 16 \
  --hardware-note "MIT ORCD $GPU_NAME (${SLURM_JOB_PARTITION}), bf16" \
  --write-record

echo "=== STEP 3: G10 External Stanford CheXpert Test ==="
"$PY" scripts/run_wave6_gpu_g10_chexpert.py \
  --n-per-finding 160 --batch-size 16 \
  --hardware-note "MIT ORCD $GPU_NAME (${SLURM_JOB_PARTITION}), bf16" \
  --write-record

echo "=== STEP 4: G5 Full 13-Question 41,587-Trial MedGemma-27B + MIT-6 ==="
"$PY" scripts/run_wave6_gpu_g5_13q_mit6_27b.py \
  --pair-batch-size 16 \
  --hardware-note "MIT ORCD $GPU_NAME (${SLURM_JOB_PARTITION}), bf16" \
  --write-record

echo "=== [B200 CHAIN] COMPLETE $(date) ==="

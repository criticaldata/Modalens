#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=00:20:00
#SBATCH --job-name=mdl-412-probe
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-412/slurm/logs/probe412_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-412/slurm/logs/probe412_%j.err
#SBATCH --gres=gpu:h200:1
set -euo pipefail
module load miniforge/24.3.0-0
module load cuda/12.9.1
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
export HF_HOME=/home/sebasmos/orcd/pool/.huggingface
export TRANSFORMERS_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
source activate modalens
cd /orcd/pool/005/sebasmos/code/MODALENS-412
export PYTHONPATH="/orcd/pool/005/sebasmos/code/MODALENS-412:${PYTHONPATH:-}"
python /orcd/pool/005/sebasmos/code/MODALENS-412/slurm/probe_gen_412.py

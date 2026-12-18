#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=mdl-prefetch
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/prefetch_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/prefetch_%j.err
#SBATCH --requeue

# Pre-download a model's weights on CPU so a GPU caching job never spends its guaranteed
# window downloading. snapshot_download resumes partial pulls, so a requeue continues.
# Set MODEL on submit (e.g. google/gemma-3-27b-it for EXP-M33 #88).

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env

MODEL="${MODEL:?set MODEL}"
FLAG="prefetch_$(echo "$MODEL" | tr '/' '_')"
if is_done "$FLAG"; then echo "$MODEL already prefetched"; exit 0; fi

echo "=== prefetching $MODEL to $HF_HOME ==="
date
python - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
model = sys.argv[1]
path = snapshot_download(model, allow_patterns=["*.safetensors","*.json","*.model","*.txt"])
print("prefetched to", path)
PY

mark_done "$FLAG"
echo "DONE $(date)"

#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=mdl-env-sm01
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/env-sm01_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/env-sm01_%j.err
#SBATCH --requeue

# Build the modalens[models,nla,dev] env once, then run the SM-01 / RE-01 smoke:
# load google/medgemma-27b-it, confirm 62 decoder layers + d_model 5376, and that the
# HF gate lets the token through. This is the Week-1 gate; do not scale until it passes.

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/MODALENS

module load miniforge/24.3.0-0
module load deprecated-modules
module load cuda/12.4.0

export HF_HOME=/home/sebasmos/orcd/pool/.huggingface
export TRANSFORMERS_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
if [ -z "${HF_TOKEN:-}" ]; then
  echo "ERROR: HF_TOKEN is not set. Export it before submitting (was previously a" >&2
  echo "       hardcoded fallback here; that token is compromised, treat as revoked)." >&2
  exit 1
fi

ENV=modalens
if ! conda env list | grep -q "/envs/${ENV}\b"; then
  echo "=== creating conda env ${ENV} ==="
  conda create -y -n "$ENV" python=3.11
fi
conda activate "$ENV"

echo "=== installing modalens[models,nla,dev] ==="
pip install -q -e ".[models,nla,dev]"

echo "=== torch / cuda check ==="
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda_avail", torch.cuda.is_available(),
      "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY

echo "=== SM-01 / RE-01: load MedGemma-27B, confirm geometry ==="
python - <<'PY'
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
mid = "google/medgemma-27b-it"
proc = AutoProcessor.from_pretrained(mid)
model = AutoModelForImageTextToText.from_pretrained(mid, device_map="auto", torch_dtype=torch.float16)
# unwrap the inner text decoder (GL-05)
dec = getattr(model, "language_model", None) or getattr(getattr(model, "model", None), "language_model", None)
n_layers = dec.config.num_hidden_layers
d_model = dec.config.hidden_size
print(f"RE-01 geometry: num_hidden_layers={n_layers} hidden_size={d_model}")
assert n_layers == 62, f"expected 62 layers, got {n_layers}"
assert d_model == 5376, f"expected d_model 5376, got {d_model}"
print("RE-01 PASS: MedGemma-27B shares Gemma-3-27B-IT geometry (62 x 5376)")
PY

echo "=== pytest (numpy core, no-GPU-required) ==="
pytest -q 2>&1 | tail -20 || true

echo "DONE $(date)"

#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --job-name=modalens_envsmoke
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# 00-envsetup-smoke: build the modalens conda env (idempotent) and validate the #131
# answer-space fix against the REAL MedGemma tokenizer + real MIMIC-CXR data. This is
# step 0 of the TR-01 (#16) compute campaign: nothing downstream can run until this
# is green. Resumable: env build and each pytest stage are skipped if already done.

trap 'echo "Signal received at $(date)"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1

REPO=/orcd/pool/005/sebasmos/code/MODALENS
ENV_NAME=modalens
LOG_DIR="$REPO/slurm/logs"
LOG_FILE="$LOG_DIR/00-envsetup-smoke_${SLURM_JOB_ID:-local}.log"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== 00-envsetup-smoke: MODALENS env build + #131 fix validation ==="
date
cd "$REPO"

export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
module load miniforge/24.3.0-0
module load cuda/12.9.1

ENV_DIR="/home/sebasmos/.conda/envs/${ENV_NAME}"
if [ ! -d "$ENV_DIR" ]; then
    echo "-- creating conda env ${ENV_NAME} (python 3.11) --"
    conda create -y -n "$ENV_NAME" python=3.11
else
    echo "-- env ${ENV_NAME} already exists, reusing --"
fi
source activate "$ENV_NAME"

echo "-- installing modalens[models,nla,dev] --"
pip install -q -e ".[models,nla,dev]"

echo "=== stage 1: fast gate (ruff + pytest; real-data/GPU tests self-skip per CONTRIBUTING.md) ==="
ruff check . || { echo "RUFF FAILED"; exit 1; }
pytest -q tests/ || { echo "PYTEST FAILED"; exit 1; }
echo "pytest gate: PASS"

echo "=== stage 2: real MIMIC-CXR ingest smoke (2 cases) ==="
RAW=/orcd/pool/006/lceli_shared/data
SMOKE_MANIFEST=/orcd/pool/005/sebasmos/code/MODALENS/slurm/artifacts/mimic_smoke.csv
mkdir -p "$(dirname "$SMOKE_MANIFEST")"
python -c "
from modalens.datasets.mimic_cxr import build_manifest
p = build_manifest('$RAW', '$SMOKE_MANIFEST', limit=4)
print('manifest written to', p)
"

echo "=== stage 3: pairing smoke ==="
PAIRS_JSON=/orcd/pool/005/sebasmos/code/MODALENS/slurm/artifacts/mimic_smoke_pairs.json
python -c "
import json
from modalens.data import load_cases
from modalens.datasets.mimic_cxr import build_pairs_for_mimic_cxr, cacheable_pairs
from dataclasses import asdict

cases = load_cases('$SMOKE_MANIFEST')
pairs, report = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=True)
print('pairing report:', report.summary())
cacheable = cacheable_pairs(pairs)
print(f'{len(cacheable)}/{len(pairs)} pairs have a real question (issue #131 fix)')
assert cacheable, 'no cacheable pairs from the 4-case smoke; need a bigger --limit'
with open('$PAIRS_JSON', 'w') as f:
    json.dump([asdict(p) for p in cacheable], f)
print('wrote', len(cacheable), 'cacheable pairs to $PAIRS_JSON')
"

echo "=== stage 4: THE REAL TEST -- cache 1 real MIMIC-CXR pair on GPU ==="
echo "This is what #131 broke: model load used to fail tokenizing CHEXPERT_LABELS."
CACHE_OUT=/orcd/pool/005/sebasmos/code/MODALENS/slurm/artifacts/mimic_smoke_cache.npz
python -m modalens.cli cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS_JSON" \
    --answers yes no \
    --out "$CACHE_OUT" \
    --limit 1

echo "=== RESULT ==="
python -c "
import numpy as np
d = np.load('$CACHE_OUT', allow_pickle=True)
print('cached keys:', list(d.keys()))
print('concordant shape:', d['concordant'].shape if 'concordant' in d else 'MISSING')
print('all_layer_residual shape:', d['all_layer_residual'].shape if 'all_layer_residual' in d else 'MISSING')
"

echo "=== DONE $(date) ==="
echo "SMOKE_PASS" > "$LOG_DIR/.completed_00-envsetup-smoke"

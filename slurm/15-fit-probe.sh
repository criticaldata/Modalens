#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=mdl-probe
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/probe_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/probe_%j.err
#SBATCH --requeue

# EXP #93 + #164: fit the per-layer image-ignoring probe on cached residuals and its
# permuted-label null, patient-grouped split. CPU only (no GPU): loads the residual
# stores and fits 62 logistic regressions. Not run on the login node (multi-user policy).

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env

MODEL_SLUG="${MODEL_SLUG:-27b}"
SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-3199}"
OUT="${OUT:-$WORK/../code/MODALENS/results/mimic-cxr/probe_${MODEL_SLUG}_${SPLIT}/summary.json}"

require_scripts scripts/fit_probe.py

# the 4 findings cached with residuals (balanced yes/no)
python /orcd/pool/005/sebasmos/code/MODALENS/scripts/fit_probe.py \
  --findings "Atelectasis" "Cardiomegaly" "Pleural Effusion" "Support Devices" \
  --split "$SPLIT" --limit "$LIMIT" --model-slug "$MODEL_SLUG" \
  --out "$OUT"

echo "DONE $(date)"

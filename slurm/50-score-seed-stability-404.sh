#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=mdl-404-score
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-404/slurm/logs/score404_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-404/slurm/logs/score404_%j.err

# EXP-M51 #404 stage 2: score seed stability across the 5 tuned lenses.
#
# NO GPU on purpose. This reads five already-cached readout stores and computes
# correlations; requesting a GPU here would hold one of six scarce slots idle while doing
# numpy work. "The GPUs are busy" is not "there is nothing to run", and the converse also
# holds: CPU work belongs on the CPU partition.
#
# Submit with a dependency so it cannot score a partial set:
#   sbatch --dependency=afterok:<seed-array-jobid> slurm/50-score-seed-stability-404.sh

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS-404
WORK=/orcd/pool/005/sebasmos/modalens-runs

module load miniforge/24.3.0-0
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
source activate modalens
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
mkdir -p "$REPO/slurm/logs" "$REPO/results/mimic-cxr/404-tuned-lens-seed-stability"

SEEDS=(0 1 2 3 4)
STORES=()
for seed in "${SEEDS[@]}"; do
  store="$WORK/stores/mimic_tunedlens_test_seed${seed}.npz"
  # Refuse to score a partial set. Silently dropping a seed would change the correlation
  # without changing the reported seed count, which is the kind of quiet substitution that
  # makes a number unauditable.
  [ -f "$store" ] || { echo "FATAL: missing store for seed $seed: $store"; exit 1; }
  STORES+=("$store")
done

echo "=== scoring seed stability across ${#SEEDS[@]} seeds ==="
date

python3 scripts/summarize_tuned_lens_seed_stability.py \
    --stores "${STORES[@]}" \
    --seeds "${SEEDS[@]}" \
    --out "$REPO/results/mimic-cxr/404-tuned-lens-seed-stability/summary.json"

echo "DONE $(date)"

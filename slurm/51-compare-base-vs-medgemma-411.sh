#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=mdl-411-cmp
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-411/slurm/logs/cmp411_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-411/slurm/logs/cmp411_%j.err

# EXP-M57 #411 stage 2: merge the base-Gemma shards, then compare against MedGemma-27B.
#
# NO GPU: both stages read cached readouts and do numpy work. Holding one of six scarce
# GPU slots to run a bootstrap would be pure waste.
#
# Submit with a dependency so it cannot run against a half-finished cache:
#   sbatch --dependency=afterok:<shard-array-jobid> slurm/51-compare-base-vs-medgemma-411.sh

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS-411
WORK=/orcd/pool/005/sebasmos/modalens-runs

module load miniforge/24.3.0-0
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
source activate modalens
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
RESULTS="$REPO/results/mimic-cxr/411-base-vs-medgemma"
mkdir -p "$REPO/slurm/logs" "$RESULTS"

MERGED="$WORK/stores/mimic_basegemma27b_test_merged.npz"
MEDICAL="$WORK/stores/perfinding_atelectasis_test_n3199_27b.npz"

for shard in 0 1; do
  path="$WORK/stores/mimic_basegemma27b_test_shard${shard}of2.npz"
  [ -f "$path" ] || { echo "FATAL: missing shard $shard: $path"; exit 1; }
done
[ -f "$MEDICAL" ] || { echo "FATAL: MedGemma store missing: $MEDICAL"; exit 1; }

echo "=== merging base-Gemma shards ==="
date
# --expect-cases pins the merge against the known cohort size: a shard that silently ran
# short would otherwise produce a smaller cohort and a quietly different denominator.
python3 scripts/merge_readout_shards.py \
    "$WORK/stores/mimic_basegemma27b_test_shard0of2.npz" \
    "$WORK/stores/mimic_basegemma27b_test_shard1of2.npz" \
    --out "$MERGED" \
    --expect-cases 3199

echo "=== comparing base Gemma-3-27B against MedGemma-27B ==="
# --labels is what produces the accuracy arm, and the accuracy arm is what showed both models
# sit BELOW chance and made the image-ignoring comparison not interpretable. Without it this
# script reproduces every number in the PR except the one the conclusion rests on.
LABELS="$WORK/manifests/mimic_test_atelectasis.csv"
[ -f "$LABELS" ] || { echo "FATAL: labels manifest missing: $LABELS"; exit 1; }

python3 scripts/compare_base_vs_medgemma.py \
    --base "$MERGED" \
    --medical "$MEDICAL" \
    --labels "$LABELS" \
    --out "$RESULTS/summary.json"

echo "DONE $(date)"

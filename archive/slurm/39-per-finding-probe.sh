#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdl-perfindprobe
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/perfindprobe_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/perfindprobe_%j.err
#SBATCH --requeue

# EXP-M21 #79: per-finding probe AUROC at the frozen layer-20 recipe.
#
# NO --gres ON PURPOSE. This fits logistic probes on already-cached all_layer_residual, no model
# load and no decode. Runs on mit_normal to leave every GPU slot for decode-bound work.
#
# Single task, not an array: the script itself loops over all 13 findings (no_finding excluded,
# same convention as everywhere else in this project), since each finding's fit is seconds, not
# hours, and an array would spend more time on SLURM scheduling overhead than the work itself.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
require_scripts scripts/summarize_per_finding_probe.py modalens/probe.py

SPLIT="${SPLIT:-test}"
SEED="${SEED:-0}"
TEST_FRACTION="${TEST_FRACTION:-0.3}"

TAG="perfinding_probe_${SPLIT}_seed${SEED}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

OUT="$WORK/results/mimic-cxr/perfinding_test_27b/probe_summary.json"
mkdir -p "$(dirname "$OUT")"

echo "=== #79 per-finding probe: split=$SPLIT seed=$SEED ==="
date

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/summarize_per_finding_probe.py \
    --split "$SPLIT" \
    --seed "$SEED" \
    --test-fraction "$TEST_FRACTION" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

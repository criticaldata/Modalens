#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=mdl-410-scale
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-410/slurm/logs/scale410_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-410/slurm/logs/scale410_%j.err

# EXP-M56 #410: MIMIC model-scale ablation, MedGemma-4B vs 27B relative commitment depth.
#
# NO GPU: both readout stores already exist, this is a numpy comparison.
#
# BLOCKED ON #403. The 4B residual store carries inf at layers 28-32 on 67% of cases and the
# 27B at 50-60, so any deep-layer read was invalid before that fix. The readout stores this
# script consumes are 2-dim answer logits rather than residuals and are not themselves
# corrupted, but this experiment is only meaningful once the lane's stores are known clean,
# so it is sequenced after the re-cache rather than racing it.
#
# Submit with:  sbatch --dependency=afterok:<403-recache-jobid> slurm/52-mimic-model-scale-410.sh

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS-410
WORK=/orcd/pool/005/sebasmos/modalens-runs

module load miniforge/24.3.0-0
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
source activate modalens
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
RESULTS="$REPO/results/mimic-cxr/410-model-scale"
mkdir -p "$REPO/slurm/logs" "$RESULTS"

SMALL="$WORK/stores/perfinding_atelectasis_test_n3199_4b.npz"
LARGE="$WORK/stores/perfinding_atelectasis_test_n3199_27b.npz"

for path in "$SMALL" "$LARGE"; do
  [ -f "$path" ] || { echo "FATAL: store missing: $path"; exit 1; }
done

# Record that the residual stores for this lane are clean before reporting a scale result,
# so the claim is auditable rather than assumed. Non-zero exit here is informational: this
# experiment reads readouts, not residuals, so it is reported and not treated as fatal.
echo "=== residual-store audit (context for the scale result) ==="
python3 scripts/audit_residual_stores.py \
    "$WORK/stores/perfinding_atelectasis_test_n3199_27b_resid_bf16.npz" \
    "$WORK/stores/perfinding_atelectasis_test_n3199_4b_resid_bf16.npz" \
    --json "$RESULTS/residual_audit.json" || echo "(audit reported findings, see JSON)"

echo "=== #410 model-scale comparison ==="
date
python3 scripts/mimic_model_scale_commitment.py \
    --small "$SMALL" \
    --large "$LARGE" \
    --out "$RESULTS/summary.json"

echo "DONE $(date)"

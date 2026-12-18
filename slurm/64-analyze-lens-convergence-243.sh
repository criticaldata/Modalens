#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=mdl-243-analyze
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-243/slurm/logs/analyze243_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-243/slurm/logs/analyze243_%j.err

# #243 / #91: compare MIMIC commitment depth across the GL-03 convergence ladder, and write
# the provenance bundle. CPU ONLY: this reads cached readouts, runs no model and needs no GPU.
# Runs on mit_normal rather than a GPU partition for exactly that reason.
#
# This exists so the driver has a committed invocation path from the day it lands, which is
# the thing #458 is about: nine drivers in this repo have no committed caller, so their
# committed form is exactly what cannot be checked against what ran. Not repeating that.
#
# Depends on slurm/63-cache-mimic-converged-lens-243.sh having produced the rung stores.

set -euo pipefail

REPO=/orcd/pool/005/sebasmos/code/MODALENS-243
WORK=/orcd/pool/005/sebasmos/modalens-runs
STORES=$WORK/stores
LENSROOT=$WORK/lens/medgemma-27b-wikitext103
RESULTS=$REPO/results/mimic-cxr/243-lens-convergence

module load miniforge/24.3.0-0
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
source activate modalens
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
mkdir -p "$RESULTS" "$REPO/slurm/logs"

LOGIT="$STORES/perfinding_atelectasis_test_n3199_27b.npz"
INCUMBENT="$STORES/mimic_tunedlens_test.npz"
for f in "$LOGIT" "$INCUMBENT"; do
  [ -f "$f" ] || { echo "FATAL: missing $f"; exit 1; }
done

# Only pass rungs whose store actually exists, so a preempted rung degrades the comparison
# rather than failing it, and the summary records which rung is missing.
RUNGS=()
for s in 4000 8000 16000; do
  p="$STORES/mimic_tunedlens_test_gl03_${s}.npz"
  if [ -f "$p" ]; then RUNGS+=(--rung "${s}=${p}"); else echo "note: rung $s not present, skipping"; fi
done
[ ${#RUNGS[@]} -gt 0 ] || { echo "FATAL: no rung stores present; run 63-... first"; exit 1; }

echo "=== #243: comparing $(( ${#RUNGS[@]} / 2 )) rung(s) against the incumbent ==="
python3 scripts/compare_lens_convergence_243.py \
    --logit-store "$LOGIT" \
    --incumbent-tuned-store "$INCUMBENT" \
    "${RUNGS[@]}" \
    --lens-root "$LENSROOT" \
    --out "$RESULTS/summary.json"

echo "=== provenance bundle ==="
python3 scripts/make_run_bundle.py \
    --dir "$RESULTS" \
    --slug mimic-lens-convergence \
    --task "#243/#91: does MIMIC commitment depth depend on tuned-lens convergence?" \
    --jobs "${CACHE_JOBS:-}" \
    --model google/medgemma-27b-it \
    --revision 2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f \
    --readout tuned_lens \
    --prompt-version vqa-image-question-v1 \
    --answer-labels yes no \
    --dataset-name mimic-cxr \
    --dataset-source "PhysioNet MIMIC-CXR-JPG, read in place under DUA" \
    --manifest "$WORK/manifests/mimic_test.csv" \
    --pairs "$WORK/pairs/mimic_test.json" \
    --n-cases 3199 \
    --seed 0 \
    --split-policy "official MIMIC-CXR test split, all 3199 shared cases" \
    --command "slurm/64-analyze-lens-convergence-243.sh" \
    --limitation "Val KL is still falling at 16k steps, so the deepest rung is the best lens available rather than a converged one; criterion (1) of #50, a visible plateau, is met by no rung here." \
    --limitation "Criterion (2) of #50 is VQA-RAD non-inferiority and is deliberately out of scope: this is the MIMIC-side question only." \
    --limitation "The incumbent store records no lens checkpoint, so which rung produced it is inferred from its 2026-08-02 13:49 mtime rather than read. That gap is part of what this reports." \
    --limitation "Only reconverged cases carry a measured depth; still-apart cases are mapped to n_layers by convention and are excluded from every depth statistic, so this compares two lenses rather than two conventions."

echo "DONE $(date)"

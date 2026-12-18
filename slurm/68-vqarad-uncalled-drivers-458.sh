#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=mdl-vqarad-458
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/vqarad_458_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/vqarad_458_%A_%a.err
#SBATCH --requeue
#SBATCH --array=0-3

# #458 (folded in from #435): committed callers for the four VQA-RAD drivers that had none.
# Each arm is the invocation its committed record was produced with. The only difference from
# the brev box is where the data and outputs live: the drivers now read VQARAD_RAW_ROOT and
# VQARAD_OUT (defaults unchanged, still the /data paths), so the flag set itself is the same.
#
#   arm 0  scripts/vqarad_pool_relaxation.py, bare
#            -> results/vqa-rad/20260804T231500Z-vqarad-pool-relaxation-338
#   arm 1  scripts/vqarad_relaxed_pool.py --manifest <dir>/manifest.csv --pairs <dir>/pairs.json
#            -> pool builder of results/vqa-rad/20260805T064846Z-vqarad-pool-comparison-338
#   arm 2  VQARAD_CACHE=<52-case store> scripts/vqarad_lane.py
#            -> results/vqa-rad/20260803T141504Z-vqarad-lane-cache-analyses-seed0 (logit store)
#            -> results/vqa-rad/20260812T045156Z-vqarad-tunedlens-headline-252-seed0 when
#               VQARAD_TUNED_STORE names the tuned store (arm 2 of slurm/69 builds it)
#   arm 3  scripts/vqarad_pool_comparison.py --shipped <52-case store> --relaxed <64-case store>
#            --out <dir>/summary.json
#            -> results/vqa-rad/20260805T064846Z-vqarad-pool-comparison-338
#
# Arms 0 and 1 need only the canonical OSF release under VQARAD_RAW_ROOT. Arms 2 and 3 need the
# two logit-lens stores that slurm/69-vqarad-cache-stores-458.sh builds, and arm 1 writes the
# pairs file its relaxed arm consumes, so the order is:
#
#   a=$(sbatch --parsable --array=0-1 slurm/68-vqarad-uncalled-drivers-458.sh)
#   b=$(sbatch --parsable --dependency=afterok:$a slurm/69-vqarad-cache-stores-458.sh)
#   sbatch --dependency=afterok:$b --array=2-3 slurm/68-vqarad-uncalled-drivers-458.sh
#
# Runs from a worktree (WT), the same way slurm/67-second-family.sh does; PYTHONPATH puts the
# worktree's package first so the drivers under test are the ones that run.

set -euo pipefail
WT="${WT:-/orcd/scratch/orcd/011/sebasmos/modalens-wt/458}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/vqarad_lane.py scripts/vqarad_pool_comparison.py \
                scripts/vqarad_pool_relaxation.py scripts/vqarad_relaxed_pool.py
cd "$WT"

export VQARAD_RAW_ROOT="${VQARAD_RAW_ROOT:-$SHARED/vqa-rad}"
OUT="${VQARAD_OUT_ROOT:-$WORK/vqarad}"
STORE52="${VQARAD_STORE52:-$WORK/stores/vqarad_logit_full.npz}"
STORE64="${VQARAD_STORE64:-$WORK/stores/vqarad_relaxed_logit_full.npz}"
RELAXED="$OUT/relaxed"
mkdir -p "$OUT"
if [ ! -f "$VQARAD_RAW_ROOT/VQA_RAD Dataset Public.json" ]; then
  echo "ERROR: no VQA-RAD release under $VQARAD_RAW_ROOT (canonical OSF layout, see modalens/datasets/vqarad.py)" >&2
  exit 1
fi

ARM="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== #458 VQA-RAD driver arm $ARM, HEAD $(git -C "$WT" rev-parse --short HEAD), raw $VQARAD_RAW_ROOT ==="
date
case "$ARM" in
  0)
    VQARAD_OUT="$OUT/pool_relaxation" python scripts/vqarad_pool_relaxation.py
    ;;
  1)
    python scripts/vqarad_relaxed_pool.py --manifest "$RELAXED/manifest.csv" --pairs "$RELAXED/pairs.json"
    ;;
  2)
    [ -f "$STORE52" ] || { echo "ERROR: missing $STORE52; run slurm/69-vqarad-cache-stores-458.sh first" >&2; exit 1; }
    VQARAD_CACHE="$STORE52" VQARAD_OUT="$OUT/lane_logit" python scripts/vqarad_lane.py
    if [ -n "${VQARAD_TUNED_STORE:-}" ]; then
      [ -f "$VQARAD_TUNED_STORE" ] || { echo "ERROR: missing $VQARAD_TUNED_STORE" >&2; exit 1; }
      VQARAD_CACHE="$VQARAD_TUNED_STORE" VQARAD_OUT="$OUT/lane_tuned" python scripts/vqarad_lane.py
    fi
    ;;
  3)
    for s in "$STORE52" "$STORE64"; do
      [ -f "$s" ] || { echo "ERROR: missing $s; run slurm/69-vqarad-cache-stores-458.sh first" >&2; exit 1; }
    done
    python scripts/vqarad_pool_comparison.py --shipped "$STORE52" --relaxed "$STORE64" --out "$OUT/pool_comparison/summary.json"
    ;;
  *)
    echo "unknown arm $ARM" >&2; exit 2
    ;;
esac
echo "DONE $(date)"

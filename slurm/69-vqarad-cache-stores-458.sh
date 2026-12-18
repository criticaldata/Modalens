#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --job-name=mdl-vqarad-store
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/vqarad_store_458_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/vqarad_store_458_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1
#SBATCH --array=0-1

# #458: the two logit-lens ReadoutStores that vqarad_lane.py and vqarad_pool_comparison.py read.
# Neither store had a committed builder either; the chains below are the recorded ones.
#
#   arm 0  the shipped 52-case store, the three commands recorded in
#          results/vqa-rad/20260720T124542Z-vqa-rad-logit-lens-415acbf-seed0 (ingest, pair, cache)
#   arm 1  the relaxed 64-case store of results/vqa-rad/20260805T064846Z-vqarad-pool-comparison-338,
#          cached from the pairs file that arm 1 of slurm/68-vqarad-uncalled-drivers-458.sh writes
#   arm 2  optional, the tuned-lens store of
#          results/vqa-rad/20260812T045156Z-vqarad-tunedlens-headline-252-seed0; needs VQARAD_LENS
#          pointing at a GL-03 checkpoint, so it is outside the default array:
#            VQARAD_LENS=<checkpoint dir> sbatch --array=2 slurm/69-vqarad-cache-stores-458.sh
#
# medgemma-27b-it needs an 80 GB card: h100 on mit_preemptable or h200 on mit_normal_gpu, never a
# bare gpu:1 (slurm/43-vqarad-control-matrix.sh). A store that already exists is skipped, so a
# requeued job fast-forwards.

set -euo pipefail
WT="${WT:-/orcd/scratch/orcd/011/sebasmos/modalens-wt/458}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
trap_requeue
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts modalens/cli.py modalens/datasets/vqarad.py scripts/vqarad_relaxed_pool.py
cd "$WT"

export VQARAD_RAW_ROOT="${VQARAD_RAW_ROOT:-$SHARED/vqa-rad}"
OUT="${VQARAD_OUT_ROOT:-$WORK/vqarad}"
STORE52="${VQARAD_STORE52:-$WORK/stores/vqarad_logit_full.npz}"
STORE64="${VQARAD_STORE64:-$WORK/stores/vqarad_relaxed_logit_full.npz}"
STORE_TUNED="${VQARAD_STORE_TUNED:-$WORK/stores/vqarad_tuned_252.npz}"
MANIFEST52="$WORK/manifests/vqarad_main.csv"
PAIRS52="$WORK/pairs/vqarad_main.json"
PAIRS64="$OUT/relaxed/pairs.json"
mkdir -p "$WORK/stores" "$WORK/manifests" "$WORK/pairs"

ARM="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== #458 VQA-RAD store arm $ARM, HEAD $(git -C "$WT" rev-parse --short HEAD), raw $VQARAD_RAW_ROOT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

build_shipped_pairs() {
  if [ ! -f "$PAIRS52" ]; then
    python -m modalens.cli ingest --dataset vqa-rad --raw "$VQARAD_RAW_ROOT" --out "$MANIFEST52"
    python -m modalens.cli pair --manifest "$MANIFEST52" --out "$PAIRS52" --seed 0 --no-random-fallback
  fi
}

case "$ARM" in
  0)
    if [ -f "$STORE52" ]; then echo "$STORE52 exists, skipping"; exit 0; fi
    build_shipped_pairs
    python -m modalens.cli cache --dataset vqa-rad --pairs "$PAIRS52" --out "$STORE52"
    ;;
  1)
    if [ -f "$STORE64" ]; then echo "$STORE64 exists, skipping"; exit 0; fi
    [ -f "$PAIRS64" ] || { echo "ERROR: missing $PAIRS64; run arm 1 of slurm/68-vqarad-uncalled-drivers-458.sh first" >&2; exit 1; }
    python -m modalens.cli cache --dataset vqa-rad --pairs "$PAIRS64" --out "$STORE64"
    ;;
  2)
    if [ -f "$STORE_TUNED" ]; then echo "$STORE_TUNED exists, skipping"; exit 0; fi
    [ -n "${VQARAD_LENS:-}" ] || { echo "ERROR: arm 2 needs VQARAD_LENS=<GL-03 checkpoint dir>" >&2; exit 1; }
    build_shipped_pairs
    python -m modalens.cli cache --dataset vqa-rad --pairs "$PAIRS52" --answers yes no --lens "$VQARAD_LENS" --out "$STORE_TUNED" --limit 52
    ;;
  *)
    echo "unknown arm $ARM" >&2; exit 2
    ;;
esac
ls -la "$WORK/stores" | grep vqarad || true
echo "DONE $(date)"

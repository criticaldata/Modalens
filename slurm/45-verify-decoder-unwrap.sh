#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=00:30:00
#SBATCH --job-name=mdl-unwrap-check
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/unwrap_check_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/unwrap_check_%j.err
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# GL-05 #65: one real forward pass on the pinned multimodal checkpoint. Verifies the
# inner-decoder unwrap (62 blocks, d_model 5376) and compares every output_hidden_states entry
# with a live forward hook on the unwrapped decoder's own blocks, at every block including the
# last, then checks the last entry against the final norm of block 61's output. The mismatch
# #90's activation-patching driver saw indirectly (a 73.6 logit diff at the last layer only,
# in its noop control) is measured directly here. 30 min is generous for model load plus one
# forward pass (the 2026-08-05 run took 28 s).
#
# Runs from a worktree so a queued job cannot start against a switched shared tree:
#   sbatch slurm/45-verify-decoder-unwrap.sh                       # shared tree, default output
#   WT=/path/to/worktree sbatch slurm/45-verify-decoder-unwrap.sh  # that tree's code and output
# The output lands in a results directory named by the short HEAD; the record is then bundled
# (run.json, environment.txt, checksums.sha256) and the directory renamed to its run_id, as
# results/mimic-cxr/20260905T225759Z-mimic-cxr-decoder-unwrap-check-a04742a-seed0 was.

set -euo pipefail
WT="${WT:-/orcd/pool/005/sebasmos/code/MODALENS}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/verify_decoder_unwrap_and_residual_convention.py modalens/lens.py \
  modalens/render.py
python -c "import modalens; print('[45] modalens from', modalens.__file__)"

OUT="${OUT:-$WT/results/mimic-cxr/decoder-unwrap-check-$(git -C "$WT" rev-parse --short HEAD)/unwrap_check.json}"
TAG="unwrap_check_$(git -C "$WT" rev-parse --short HEAD)"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

echo "=== GL-05 #65 decoder unwrap + residual convention check ==="
date

python "$WT/scripts/verify_decoder_unwrap_and_residual_convention.py" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

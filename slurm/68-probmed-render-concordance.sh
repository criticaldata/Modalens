#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=01:30:00
#SBATCH --job-name=mdl-pm-concord
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/pm_concord_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/pm_concord_%j.err
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# Scalar-versus-batched renderer concordance on the real checkpoint (PR #473 review, #311).
#
# render_batch (right-padded, --batch-size 16) produced the ProbMed #311 frozen-replication
# stores and had no recorded concordance against the scalar path on the actual model. This job
# renders N cases both ways with the same renderer and records the per-case, per-layer
# comparison as a run record under results/probmed/<run_id>/ in the checkout it runs from.
#
# The manifest is a parameter: with the ProbMed images staged, point MANIFEST at a ProbMed
# manifest and set DATASET=probmed PAIRING=probmed; otherwise any yes/no VQA manifest with the
# same image-plus-bare-question prompt convention exercises the same code path.
#
#   WT=<worktree> MANIFEST=<csv> DATASET=vqa-rad DATASET_SOURCE=<url> PAIRING=cases \
#     sbatch slurm/68-probmed-render-concordance.sh

set -euo pipefail
WT="${WT:?set WT to the checkout the record should be written into}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$WT"
require_scripts scripts/probmed_render_concordance.py scripts/run_probmed_commitment.py modalens/render.py
python -c "import modalens; print('[68] modalens from', modalens.__file__)"

MANIFEST="${MANIFEST:?set MANIFEST}"
DATASET="${DATASET:?set DATASET (probmed, vqa-rad, ...)}"
PAIRING="${PAIRING:-cases}"
N_CASES="${N_CASES:-128}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
SOURCE_ARG=()
if [ -n "${DATASET_SOURCE:-}" ]; then SOURCE_ARG=(--dataset-source "$DATASET_SOURCE"); fi
[ -f "$MANIFEST" ] || { echo "ERROR: missing $MANIFEST" >&2; exit 1; }

GIT_COMMIT="$(git rev-parse HEAD)"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-probmed-render-concordance-$(git rev-parse --short=7 HEAD)-seed0}"
echo "=== render concordance run_id=$RUN_ID commit=$GIT_COMMIT dataset=$DATASET n=$N_CASES bs=$BATCH_SIZE ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python scripts/probmed_render_concordance.py \
    --manifest "$MANIFEST" \
    --dataset-name "$DATASET" "${SOURCE_ARG[@]}" \
    --pairing "$PAIRING" \
    --n-cases "$N_CASES" \
    --batch-size "$BATCH_SIZE" \
    --model "$MODEL" \
    --revision "$REVISION" \
    --results-dir "results/probmed/$RUN_ID" \
    --run-id "$RUN_ID" \
    --git-commit "$GIT_COMMIT" \
    --seed 0

echo "DONE $(date)"

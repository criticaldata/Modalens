#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=mdl-412-multilabel
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-412/slurm/logs/multilabel412_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-412/slurm/logs/multilabel412_%j.err
#SBATCH --gres=gpu:h200:1

# #412: multi-label commitment via the open-ended lexicon readout.
#
# 04:00:00, matching #269's own budget (slurm/30-open-ended-grounding.sh): this run does the
# SAME free generation #269 did (max_new_tokens=96) on a much smaller sample (600 cases vs
# 3199), reading every layer's logit-lens projection off generate()'s own hidden states
# (output_hidden_states=True), so no second forward pass is needed at all. Kept at the same
# ceiling anyway since #269's own comment notes the wall must sit below the 06:00:00 partition
# cap, not at it, so a TIMEOUT (which kills outright, unlike preemption) does not silently
# lose whatever is in flight.
#
# PHI: unlike #269, this driver never writes raw generated text anywhere, not even to a
# generations-out path outside the repo -- score_case() discards the decoded text the moment
# it is turned into a finding-presence vector. Only aggregate per-finding statistics and
# case_ids (already committed project-wide, not real patient identifiers) reach the output.

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS-412
WORK=/orcd/pool/005/sebasmos/modalens-runs

module load miniforge/24.3.0-0
module load cuda/12.9.1
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
export HF_HOME=/home/sebasmos/orcd/pool/.huggingface
export TRANSFORMERS_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
source activate modalens
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
RESULTS="$REPO/results/mimic-cxr/412-multilabel-commitment"
mkdir -p "$REPO/slurm/logs" "$RESULTS"

# LIMIT unset/0 means the full --sample 600; set LIMIT=3 for a cheap real-hardware smoke test
# before committing GPU time to the full run.
LIMIT="${LIMIT:-0}"
OUT="$RESULTS/summary.json"
LIMIT_ARGS=()
if [ "$LIMIT" != "0" ]; then
  OUT="$RESULTS/summary_smoke_n${LIMIT}.json"
  LIMIT_ARGS=(--limit "$LIMIT")
fi

echo "commit: $(git -C "$REPO" rev-parse HEAD)"
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python3 scripts/mimic_multilabel_commitment_412.py \
    --pairs "$WORK/pairs/mimic_test.json" \
    --stores-dir "$WORK/stores" \
    --split test \
    --variant 27b \
    --sample 600 \
    --seed 0 \
    --max-new-tokens 96 \
    "${LIMIT_ARGS[@]}" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/multilabel412_${SLURM_JOB_ID}.log"

echo "DONE $(date)"

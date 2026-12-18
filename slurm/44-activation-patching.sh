#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=48:00:00
#SBATCH --job-name=mdl-actpatch
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/actpatch_%A.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/actpatch_%A.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1

# h100 on mit_preemptable, never a bare gpu:1 (l40s is 48GB and OOMs the 27B); this is the
# issue's own compute line ("mit_preemptable 48h").

# EXP-M35 #90: activation patching across conditions (per-layer causal localization).
#
# Swap-and-continue patching: run the model on the CONCORDANT input, and at a swept layer L
# replace the decoder's answer-position residual with the DISCORDANT baseline's own residual
# at that layer (and the reverse), then read the answer off the patched forward pass's own
# logits. Sweep L across every one of the 62 decoder layers, on the SAME 4-finding probe pool
# (atelectasis, cardiomegaly, pleural_effusion, support_devices) every other CPU driver this
# project ships pools -- reused via scripts.run_frozen_protocol_stats.PROBE_FINDINGS, not
# re-derived.
#
# COST ACCOUNTING, per case: 2 heavier baseline passes (output_hidden_states=True, once per
# condition, captures both conditions' full per-layer residuals so the sweep never repeats a
# hidden-states pass) + up to 3*2*20 noop-control passes (cheap, one-time) + 2 patched passes
# PER SWEPT LAYER (concordant patched with discordant's residual, and the reverse), but ONLY
# on grounded cases (baseline concordant/discordant predictions differ -- image-ignoring cases
# have no distinguishable patch target). Default LIMIT below is intentionally far below the
# full 3199-case pool: at n_grounded ~ 40-60% of LIMIT and 62 swept layers, the sweep alone is
# 2 * 62 * n_grounded forward passes, which at LIMIT=3199 would be tens of thousands of
# forward passes -- not sized to fit 48h with margin on a shared preemptable partition. Set
# LIMIT higher only after confirming this default completes with time to spare.
#
# PHI: no report text, dicom id or study id is written. Per-case predictions are hashed in
# the driver's own output.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/run_activation_patching.py scripts/run_frozen_protocol_stats.py \
  modalens/render.py modalens/trajectory.py modalens/schema.py modalens/lens.py

SEED="${SEED:-0}"
LIMIT="${LIMIT:-300}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
N_BOOT="${N_BOOT:-10000}"
LAYERS="${LAYERS:-}"

TAG="actpatch_4finding_test_seed${SEED}_limit${LIMIT}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

STORES_DIR="$WORK/stores"
PAIRS_DIR="$WORK/pairs"
OUT="$WORK/results/activation-patching/${TAG}.json"
mkdir -p "$WORK/results/activation-patching"

echo "=== EXP-M35 #90 activation patching: seed=$SEED limit=$LIMIT layers=${LAYERS:-all} ==="
date
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

LAYERS_ARG=()
if [ -n "$LAYERS" ]; then LAYERS_ARG=(--layers "$LAYERS"); fi

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_activation_patching.py \
    --stores-dir "$STORES_DIR" \
    --pairs-dir "$PAIRS_DIR" \
    --model "$MODEL" \
    --revision "$REVISION" \
    --seed "$SEED" \
    --limit "$LIMIT" \
    --n-boot "$N_BOOT" \
    "${LAYERS_ARG[@]}" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

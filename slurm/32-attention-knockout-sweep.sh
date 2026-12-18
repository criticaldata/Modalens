#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-knockout
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/knockout_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/knockout_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-15
#SBATCH --gres=gpu:h100:1

# h100 on mit_preemptable for the 48h MaxTime and requeue-on-preemption; h200 there is contended
# and pends. Never a bare gpu:1: l40s is 48GB and OOMs the 27B. This is the one experiment on the
# #264-#273 list that genuinely needs the long wall clock.

# EXP-M61 #267: layer-swept attention knockout to image tokens.
#
# The commitment-layer result is observational: it says when two readout trajectories reconverge,
# not whether the image is read at that depth. This is the causal version. Mask attention from text
# positions to the 256 image-token positions at ONE layer, sweep the layer over all 62, and measure
# where losing image access changes the answer.
#
# Task 0 runs the three CONTROLS plus its layer slice. Tasks 1-15 run sweep slices only, because
# the controls are layer-independent and running them 16 times would burn 15 GPU-hours to recompute
# an identical number.
#
#   noop  mask nothing through the identical hook path, must be BIT-identical to baseline
#   all   mask the image at every layer at once, the positive control, must move the answers
#   image / random  the measurement and its attention-mass control, at every swept layer
#
# The no-op and all-layer controls are what separate "the image is never used" from "the hook is
# inert". Both produce a flat zero-flip curve. The driver raises rather than writing a result if
# either control fails, so a broken run cannot be quoted.
#
# EAGER ATTENTION IS REQUIRED, not preferred. Under SDPA transformers passes attention_mask=None
# and builds its own causal mask internally, so the hook has nothing to rewrite and becomes a
# SILENT no-op reporting zero flips at every layer. The driver pins attn_implementation="eager" and
# raises on a None mask. Measured on transformers 5.3.0.
#
# Sliding window: 52 of 62 layers are sliding_attention with a 1024-token window. The longest real
# test prompt is 697 tokens (median 373), so no layer truncates and the depth sweep is not
# comparing windowed layers against full ones. Asserted per case at runtime.
#
# GPU budget: submit as --array=0-15%4 to stay inside 4 of the 6 concurrent GPUs and leave the two
# mit_normal_gpu h200s for the shorter jobs. The cap counts allocated GPUs, not jobs.
#
# Cost: 62 layers x 2 arms x 500 cases = 62,000 forward passes, about 13 GPU-hours at the measured
# 0.75 s/pair, so roughly 50 min per task at 16-way slicing. The sweep runs a 500-case subsample;
# only a transition region, if one appears, is rerun at the full 3199 via LIMIT=0 LAYERS=<region>.
#
# PHI: case ids are hashed in the output. No report text, dicom id or study id is written.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/run_attention_knockout_sweep.py modalens/render.py

N_LAYERS="${N_LAYERS:-62}"
N_TASKS="${N_TASKS:-16}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

# Interleaved slicing, not contiguous blocks: every task then covers the whole depth range, so a
# preempted task leaves gaps spread across depth rather than deleting one contiguous band of the
# curve. A missing band could be read as a flat region.
LAYERS=""
for ((L = TASK; L < N_LAYERS; L += N_TASKS)); do
  LAYERS="${LAYERS:+$LAYERS,}$L"
done
if [ -z "$LAYERS" ]; then
  echo "task $TASK has no layers to sweep for N_LAYERS=$N_LAYERS N_TASKS=$N_TASKS, exiting clean"
  exit 0
fi

# Controls are layer-independent, so only task 0 pays for them.
if [ "$TASK" = "0" ]; then
  ARMS="${ARMS:-noop all image random}"
else
  ARMS="${ARMS:-image random}"
fi

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-500}"
CONDITION="${CONDITION:-concordant}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
SEED="${SEED:-0}"

TAG="knockout_${SPLIT}_${CONDITION}_t${TASK}of${N_TASKS}_n${LIMIT}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
OUT="$WORK/results/knockout/${TAG}.json"

if [ ! -f "$PAIRS" ]; then
  echo "ERROR: no pairs at $PAIRS" >&2
  exit 1
fi
mkdir -p "$WORK/results/knockout"

echo "=== #267 attention knockout: task $TASK/$N_TASKS layers=$LAYERS arms=$ARMS limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

LIMIT_ARG=()
if [ "$LIMIT" != "0" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

# shellcheck disable=SC2086  # ARMS is a deliberate word-split list
python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_attention_knockout_sweep.py \
    --pairs "$PAIRS" \
    --layers "$LAYERS" \
    --arms $ARMS \
    --condition "$CONDITION" \
    --answers yes no \
    --model "$MODEL" \
    --revision "$REVISION" \
    --seed "$SEED" \
    "${LIMIT_ARG[@]}" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

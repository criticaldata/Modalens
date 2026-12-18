#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --job-name=mdl-nullbands
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/nullbands_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/nullbands_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# EXP-M54 #164 control 1: the shuffled-label probe null, widened from 4 findings to all 12
# with residual caches, and from one seed to several.
#
# The control itself is not new: `scripts/fit_probe.py` has run it and the paper reports it.
# What the paper also reports is that the *balanced* null (the correction that makes the
# control meaningful under a 94%-positive label) is unstable: it peaks at 0.56 on 27B test,
# 0.69 on 27B validation, and 0.77 on 4B, so the supervised margin over it ranges from +0.34
# down to +0.12. A margin quoted as "somewhere between 0.12 and 0.34" is not a control that
# has passed, it is a control whose own variance is larger than some of its readings.
#
# This run separates the two things that could be driving that: the finding set (4 vs 12) and
# the seed (which fixes both the patient-grouped split and the balanced subsample). One task
# per seed, so the spread across tasks is the band.
#
# CPU only, no --gres: fits logistic regressions on cached residuals, no model load. Large
# --mem because 12 stores of (3199, 62, 5376) float32 is ~52 GB of residuals before the
# probe's own standardization copies.
#
# COST, measured not guessed. One layer's probe fit is memory-bandwidth-bound: LogisticProbe
# standardizes into float64, so 500 epochs over an (18800, 5376) train matrix streams ~800 GB,
# clocked at ~4 GB/s and ~190s per layer on these nodes. All 62 layers x 3 fits (real, naive
# null, balanced null) is ~10 hours per task, and extra cores do not help a bandwidth-bound
# loop. A first attempt at 5 seeds x 2 finding sets was cancelled for exactly that reason: it
# would have held two 180G nodes for days of shared-cluster time to answer a question about
# three layers.
#
# So LAYERS is deliberately a subset. The paper quotes AUROC at layer 20, at layer 30, and at
# the best layer (41 on 27B test), and the null spikes at 34/41/61, so those are what the band
# needs. This is a real scope limit and it is stated rather than hidden: the per-layer CURVES
# from this run cover only these layers, and the best layer is picked among them, so if the
# true best layer on some seed lies outside the set this run will understate the real AUROC
# (never the null, which is the conservative direction for a control). Set LAYERS=all for the
# full 10-hour sweep when that matters.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/fit_probe.py

MODEL_SLUG="${MODEL_SLUG:-27b}"
SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-3199}"

# Seed comes from the array index, so `--array=0-4` gives five independent splits.
SEED="${SLURM_ARRAY_TASK_ID:-0}"

# Which finding set. FINDING_SET=wide is the 12 with residual caches; FINDING_SET=paper is
# the 4 the current paper number uses, kept so the widening can be attributed rather than
# assumed. Pleural Other is absent from both: its residual cache is still running.
FINDING_SET="${FINDING_SET:-wide}"
case "$FINDING_SET" in
  paper)
    FINDINGS=("Atelectasis" "Cardiomegaly" "Pleural Effusion" "Support Devices")
    ;;
  wide)
    FINDINGS=("Atelectasis" "Cardiomegaly" "Consolidation" "Edema"
              "Enlarged Cardiomediastinum" "Fracture" "Lung Lesion" "Lung Opacity"
              "Pleural Effusion" "Pneumonia" "Pneumothorax" "Support Devices")
    ;;
  *)
    echo "ERROR: unknown FINDING_SET=$FINDING_SET (expected 'paper' or 'wide')" >&2
    exit 1
    ;;
esac

# Colon-delimited so SLURM's own --export parser does not comma-split it.
LAYERS="${LAYERS:-20:30:34:41:61}"
if [ "$LAYERS" = "all" ]; then
  LAYER_ARGS=()
  LAYER_TAG="alllayers"
else
  read -r -a LAYER_LIST <<< "$(echo "$LAYERS" | tr ':' ' ')"
  LAYER_ARGS=(--layers "${LAYER_LIST[@]}")
  LAYER_TAG="L$(echo "$LAYERS" | tr ':' '-')"
fi

TAG="nullbands_${FINDING_SET}_${MODEL_SLUG}_${SPLIT}_${LAYER_TAG}_seed${SEED}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

OUT="$WORK/results/probe-null-bands/${TAG}.json"

echo "=== EXP-M54 #164: set=$FINDING_SET (${#FINDINGS[@]} findings) model=$MODEL_SLUG split=$SPLIT seed=$SEED layers=$LAYERS ==="
date

# -u so the per-stage progress lines reach the log while the job is still running; without it
# the whole run looks hung from the outside for hours.
python -u /orcd/pool/005/sebasmos/code/MODALENS/scripts/fit_probe.py \
  --findings "${FINDINGS[@]}" \
  --split "$SPLIT" \
  --limit "$LIMIT" \
  --model-slug "$MODEL_SLUG" \
  --seed "$SEED" \
  "${LAYER_ARGS[@]}" \
  --out "$OUT"

date
mark_done "$TAG"
echo "=== done: $OUT ==="

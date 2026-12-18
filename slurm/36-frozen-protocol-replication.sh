#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-frozen273
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/frozen273_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/frozen273_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-3
#SBATCH --gres=gpu:h100:1

# h100 on mit_preemptable for the 24h MaxTime and requeue-on-preemption; h200 there is contended
# and pends. Never a bare gpu:1: l40s is 48GB and OOMs the 27B. The requeue plus trap_requeue
# plus is_done/mark_done matter here specifically: a preempted frozen-protocol run must RESUME,
# not restart, because restarting raises the obvious question of how many times the cohort was
# actually run, and the issue's protocol allows exactly one.
#
# EXP-M67 #273: frozen-protocol replication on an untouched MIMIC train cohort.
#
# This is the h100/mit_preemptable half of a two-partition GPU split (companion:
# 37-frozen-protocol-replication-h200.sh on mit_normal_gpu/h200), matching how #264-#273's other
# GPU-hungry drivers split a 6-GPU budget across the two partitions (see e.g.
# 29-corruption-dose-response.sh's h100 array + 26-steering-positive-control.sh's h200 array).
#
# WHAT RUNS HERE, in order:
#   1. Cohort sampling (CPU, scripts/sample_frozen_protocol_cohort.py). Runs ONCE, guarded by
#      is_done, on whichever task grabs it first; every other task (here and on the h200
#      companion) polls for its completion flag before touching the cohort.
#   2. The no-residuals READOUT pass over all 13 real CheXpert findings (No Finding excluded
#      as the null class everywhere else in this project), sharded 4-ways across this array.
#      `modalens cache --no-residuals` writes only the 2-dim answer logits per layer, which is
#      what the image_ignoring_rate / never_diverged_rate / commitment_layer_median statistics
#      need; none of those three touches a residual.
#
# The residual pass over the 4 probe findings (Atelectasis, Cardiomegaly, Pleural Effusion,
# Support Devices -- the same 4 slurm/15-fit-probe.sh and the probe-null-bands "paper" set use)
# runs on the h200 companion script, and the CPU stats step (run_frozen_protocol_stats.py) runs
# there too, once every readout AND residual store this script and its companion produce is done.
#
# SIZING (issue's own numbers, EXP-M67 #273): ~30,000 pairs across 13 findings at the measured
# 0.75s/pair is ~6.3 GPU-hours for the no-residuals pass, so at 4-way sharding here that is
# roughly 1.6 GPU-hours per task, well inside the 24h ceiling with room for one preemption.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/sample_frozen_protocol_cohort.py configs/frozen_protocol_273.json

PROTOCOL="$REPO/configs/frozen_protocol_273.json"
N_PATIENTS="${N_PATIENTS:-650}"
SEED="${SEED:-0}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
READ_LAYER="${READ_LAYER:-41}"

COHORT_DIR="$WORK/pairs/frozen273"
COHORT_SUMMARY="$WORK/results/frozen273/cohort_summary.json"
COHORT_TAG="frozen273_cohort_n${N_PATIENTS}_seed${SEED}"

# --- stage 1: cohort sampling, runs exactly once across BOTH this array and its h200 companion.
if ! is_done "$COHORT_TAG"; then
  # A second guard against two tasks racing between the is_done check and mark_done: mkdir is
  # atomic, so only the task that creates the lock directory proceeds past this point.
  LOCK="$WORK/flags/.lock_${COHORT_TAG}"
  if mkdir "$LOCK" 2>/dev/null; then
    echo "=== task $SLURM_ARRAY_TASK_ID: sampling the frozen-protocol cohort ==="
    mkdir -p "$COHORT_DIR" "$(dirname "$COHORT_SUMMARY")"
    python "$REPO/scripts/sample_frozen_protocol_cohort.py" \
        --protocol "$PROTOCOL" \
        --pairs-dir "$WORK/pairs" \
        --stores-dir "$WORK/stores" \
        --manifest-dirs "$WORK/manifests" "$WORK/deprecated-gemma-cohort-170/manifests" \
        --test-pairs "$WORK/pairs/mimic_test.json" \
        --out-dir "$COHORT_DIR" \
        --out-summary "$COHORT_SUMMARY" \
        --n-patients "$N_PATIENTS" \
        --seed "$SEED" \
        2>&1 | tee -a "$WORK/logs/${COHORT_TAG}_${SLURM_JOB_ID}.log"
    mark_done "$COHORT_TAG"
  fi
fi
# Every task (including the one that just sampled) waits here so the rest of this script never
# reads a partially-written cohort.
for i in $(seq 1 180); do
  is_done "$COHORT_TAG" && break
  echo "waiting for $COHORT_TAG (attempt $i/180)..."
  sleep 10
done
is_done "$COHORT_TAG" || { echo "ERROR: cohort sampling never completed" >&2; exit 1; }

# --- stage 2: no-residuals readout caching, sharded across this array's 4 tasks.
FINDINGS=(
  "atelectasis" "cardiomegaly" "consolidation" "edema"
  "enlarged_cardiomediastinum" "fracture" "lung_lesion" "lung_opacity"
  "pleural_effusion" "pleural_other" "pneumonia" "pneumothorax"
  "support_devices"
)
N_TASKS=4
TASK="${SLURM_ARRAY_TASK_ID:-0}"

echo "=== task $TASK/$N_TASKS: readout caching shard ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for ((i = TASK; i < ${#FINDINGS[@]}; i += N_TASKS)); do
  FINDING="${FINDINGS[$i]}"
  PAIRS="$COHORT_DIR/mimic_frozen273_${FINDING}.json"
  OUT="$WORK/stores/frozen273_${FINDING}_readout.npz"
  TAG="frozen273_readout_${FINDING}"

  if is_done "$TAG"; then
    echo "$TAG already cached, skipping"
    continue
  fi
  if [ ! -f "$PAIRS" ]; then
    echo "ERROR: missing cohort pairs $PAIRS (cohort sampling did not write this finding)" >&2
    exit 1
  fi

  echo "--- caching $FINDING (readout only) ---"
  modalens cache \
      --dataset mimic-cxr \
      --pairs "$PAIRS" \
      --out "$OUT" \
      --answers yes no \
      --model "$MODEL" \
      --revision "$REVISION" \
      --read-layer "$READ_LAYER" \
      --device-map auto \
      --no-residuals \
      2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

  mark_done "$TAG"
done

echo "DONE $(date)"

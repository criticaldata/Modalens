#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-frozen273-h200
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/frozen273h200_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/frozen273h200_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h200:1

# h200 because this is the mit_normal_gpu partition, where h200 is the type actually available;
# h100 is the type on mit_preemptable (see the companion 36-frozen-protocol-replication.sh).
# Never widen to a bare gpu:1: l40s is 48GB and OOMs the 27B. A gpu:X:1 request has been seen
# allocating 2 physical GPUs, so read `scontrol show job <id> | grep AllocTRES` before assuming
# a slot is free (the issue's own budgeting note).
#
# EXP-M67 #273: frozen-protocol replication, h200/mit_normal_gpu half.
#
# WHAT RUNS HERE:
#   task 0  the RESIDUAL pass over the 4 probe findings (Atelectasis, Cardiomegaly, Pleural
#           Effusion, Support Devices -- the same 4 slurm/15-fit-probe.sh and the
#           probe-null-bands "paper" set already use), the ONLY findings the probe-AUROC and
#           AURC statistics need residuals for. The issue is explicit that residuals are taken
#           "only on the small subset the probe needs", not the full 13-finding cohort: at
#           ~1.3 MB/case (build_grounded_cohort.py's own estimate) even the smaller probe subset
#           is the expensive write, and the other 9 findings never touch a residual at all.
#   task 1  waits for EVERY readout store (this script's own residual stores included) from
#           both this array and its h100 companion, then runs the CPU stats step
#           (run_frozen_protocol_stats.py) that computes all five pre-registered statistics and
#           diffs them against the existing test-split baseline. This step itself needs no GPU;
#           it runs on task 1's allocation only because that is where the wait naturally lands
#           and the analysis must not race the caching it depends on.
#
# Cohort sampling (stage 1) is shared with the h100 companion via the same is_done flag and an
# mkdir-based lock, so whichever of the two scripts' tasks reaches it first performs it once.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/sample_frozen_protocol_cohort.py scripts/run_frozen_protocol_stats.py \
  configs/frozen_protocol_273.json

PROTOCOL="$REPO/configs/frozen_protocol_273.json"
N_PATIENTS="${N_PATIENTS:-650}"
SEED="${SEED:-0}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
READ_LAYER="${READ_LAYER:-41}"

COHORT_DIR="$WORK/pairs/frozen273"
COHORT_SUMMARY="$WORK/results/frozen273/cohort_summary.json"
COHORT_TAG="frozen273_cohort_n${N_PATIENTS}_seed${SEED}"

PROBE_FINDINGS=("atelectasis" "cardiomegaly" "pleural_effusion" "support_devices")
ALL_FINDINGS=(
  "atelectasis" "cardiomegaly" "consolidation" "edema"
  "enlarged_cardiomediastinum" "fracture" "lung_lesion" "lung_opacity"
  "pleural_effusion" "pleural_other" "pneumonia" "pneumothorax"
  "support_devices"
)

# --- stage 1: cohort sampling, shared with the h100 companion (same lock/flag names).
if ! is_done "$COHORT_TAG"; then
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
for i in $(seq 1 180); do
  is_done "$COHORT_TAG" && break
  echo "waiting for $COHORT_TAG (attempt $i/180)..."
  sleep 10
done
is_done "$COHORT_TAG" || { echo "ERROR: cohort sampling never completed" >&2; exit 1; }

TASK="${SLURM_ARRAY_TASK_ID:-0}"

if [ "$TASK" = "0" ]; then
  echo "=== task 0: residual caching for the 4 probe findings ==="
  date
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

  for FINDING in "${PROBE_FINDINGS[@]}"; do
    PAIRS="$COHORT_DIR/mimic_frozen273_${FINDING}.json"
    OUT="$WORK/stores/frozen273_${FINDING}_resid.npz"
    TAG="frozen273_resid_${FINDING}"

    if is_done "$TAG"; then
      echo "$TAG already cached, skipping"
      continue
    fi
    if [ ! -f "$PAIRS" ]; then
      echo "ERROR: missing cohort pairs $PAIRS" >&2
      exit 1
    fi

    echo "--- caching $FINDING (with residuals) ---"
    modalens cache \
        --dataset mimic-cxr \
        --pairs "$PAIRS" \
        --out "$OUT" \
        --answers yes no \
        --model "$MODEL" \
        --revision "$REVISION" \
        --read-layer "$READ_LAYER" \
        --device-map auto \
        2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

    mark_done "$TAG"
  done
  echo "DONE $(date)"
  exit 0
fi

# --- task 1: CPU stats step, waits on every readout AND residual store from both partition
# scripts before running. No GPU work happens in this branch; the allocation is unused after
# the wait, which is the deliberate cost of keeping the DAG on the simple is_done primitive
# this project's lib-common.sh already provides rather than a separate CPU-only submission.
echo "=== task 1: waiting for all readout + residual stores, then computing statistics ==="
for i in $(seq 1 720); do
  ALL_DONE=1
  for FINDING in "${ALL_FINDINGS[@]}"; do
    is_done "frozen273_readout_${FINDING}" || ALL_DONE=0
  done
  for FINDING in "${PROBE_FINDINGS[@]}"; do
    is_done "frozen273_resid_${FINDING}" || ALL_DONE=0
  done
  [ "$ALL_DONE" = "1" ] && break
  echo "waiting for readout/residual caching to finish (attempt $i/720)..."
  sleep 30
done
if [ "$ALL_DONE" != "1" ]; then
  echo "ERROR: not every readout/residual store finished within the wait budget" >&2
  exit 1
fi

STATS_TAG="frozen273_stats_n${N_PATIENTS}_seed${SEED}"
if is_done "$STATS_TAG"; then
  echo "$STATS_TAG already run, skipping"
  exit 0
fi

READOUT_STORES=()
for FINDING in "${ALL_FINDINGS[@]}"; do
  READOUT_STORES+=("$WORK/stores/frozen273_${FINDING}_readout.npz")
done
RESID_STORES=()
for FINDING in "${PROBE_FINDINGS[@]}"; do
  RESID_STORES+=("$WORK/stores/frozen273_${FINDING}_resid.npz")
done

OUT="$WORK/results/frozen273/stats_n${N_PATIENTS}_seed${SEED}.json"
mkdir -p "$(dirname "$OUT")"

python "$REPO/scripts/run_frozen_protocol_stats.py" \
    --protocol "$PROTOCOL" \
    --cohort-summary "$COHORT_SUMMARY" \
    --cohort-pairs-dir "$COHORT_DIR" \
    --baseline-stores-dir "$WORK/stores" \
    --baseline-manifests-dir "$WORK/manifests" \
    --new-readout-stores "${READOUT_STORES[@]}" \
    --new-resid-stores "${RESID_STORES[@]}" \
    --out "$OUT" \
    --seed "$SEED" \
    2>&1 | tee -a "$WORK/logs/${STATS_TAG}_${SLURM_JOB_ID}.log"

mark_done "$STATS_TAG"
echo "DONE $(date)"

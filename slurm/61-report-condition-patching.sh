#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-repatch
#SBATCH --output=/orcd/scratch/orcd/011/sebasmos/modalens-wt/layerwise/slurm/logs/repatch_%A_%a.out
#SBATCH --error=/orcd/scratch/orcd/011/sebasmos/modalens-wt/layerwise/slurm/logs/repatch_%A_%a.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --exclude=node3401-c1
#SBATCH --gres=gpu:h100:1

# Cross-condition residual patching, report-absent state into the report-present run. See
# scripts/run_report_condition_patching.py for the design; this file only shards it.
#
# SHARDING IS BY CASE, not by layer, because this driver captures both prompts' residuals once per
# case and then reuses them at every swept layer. Sharding by layer would repeat the two capture
# passes for every shard; sharding by case pays them once. Each shard therefore reports its own
# baselines and its own eligible count, and the shards are pooled afterwards.
#
# --device-map cuda, never auto: accelerate will place decoder blocks on CPU when it reads the card
# as busy and the run then takes hours with no error. The driver raises if the model is not on cuda.
# Verify with srun --jobid=<id> --overlap -n1 nvidia-smi.
#
# PHI: case ids are hashed in the output.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

WT=/orcd/scratch/orcd/011/sebasmos/modalens-wt/layerwise
export PYTHONPATH="$WT"
cd "$WT"
mkdir -p "$WT/slurm/logs" "$WT/out"
echo "[61-report-patching] worktree HEAD: $(git -C "$WT" rev-parse --short HEAD) branch: $(git -C "$WT" rev-parse --abbrev-ref HEAD)"
[ -f "$WT/scripts/run_report_condition_patching.py" ] || { echo "ERROR: driver missing" >&2; exit 1; }

TASK="${SLURM_ARRAY_TASK_ID:-0}"
N_TASKS="${N_TASKS:-1}"
LIMIT="${LIMIT:-400}"
SEED="${SEED:-0}"
NBOOT="${NBOOT:-2000}"
LAYERS="${LAYERS:-0:62:4}"
POSITIONS="${POSITIONS:-answer suffix}"
TAG="${TAG_PREFIX:-repatch}_t${TASK}of${N_TASKS}_n${LIMIT}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

PAIRS="${PAIRS:-/orcd/pool/005/sebasmos/modalens-runs/pairs/mimic_test.json}"
OUT="$WT/out/${TAG}.json"
[ -f "$PAIRS" ] || { echo "ERROR: no pairs at $PAIRS" >&2; exit 1; }

echo "=== cross-condition patching: task $TASK/$N_TASKS layers=$LAYERS limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# shellcheck disable=SC2086  # POSITIONS is a deliberate word-split list
python "$WT/scripts/run_report_condition_patching.py" \
    --pairs "$PAIRS" \
    --layers "$LAYERS" \
    --positions $POSITIONS \
    --limit "$LIMIT" \
    --shard "$TASK" \
    --n-shards "$N_TASKS" \
    --seed "$SEED" \
    --n-boot "$NBOOT" \
    --device-map cuda \
    --out "$OUT" \
    2>&1 | tee -a "$WT/slurm/logs/${TAG}_${SLURM_JOB_ID:-local}.log"

mark_done "$TAG"
echo "DONE $(date)"

#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-repko
#SBATCH --output=/orcd/scratch/orcd/011/sebasmos/modalens-wt/layerwise/slurm/logs/repko_%A_%a.out
#SBATCH --error=/orcd/scratch/orcd/011/sebasmos/modalens-wt/layerwise/slurm/logs/repko_%A_%a.err
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --exclude=node3401-c1
#SBATCH --gres=gpu:h100:1

# Report-token attention knockout, layer swept. See scripts/run_report_knockout_sweep.py for the
# design; this file only shards it.
#
# WHY --device-map cuda AND NOT auto. Under auto, accelerate is free to place decoder blocks on CPU
# when it reads the card as busy, and the run then produces correct numbers hours late with no
# error anywhere. The driver additionally raises if the model's device is not cuda, so a silent CPU
# placement fails in seconds rather than at the end. Verify from outside with
#   srun --jobid=<id> --overlap -n1 nvidia-smi
# and expect roughly 55 GB resident for the 27B in bfloat16.
#
# SHARDING is by LAYER, interleaved rather than contiguous, so a preempted task leaves gaps spread
# across depth instead of deleting one contiguous band that could be misread as a flat region.
# Every task recomputes its own baselines and its own noop control, because those are what make a
# task's numbers interpretable on their own and they cost 3 forward calls per case against the
# sweep's hundreds.
#
# GPU budget: 4 concurrent on mit_preemptable, 2 on mit_normal_gpu. Submit with %N to respect it.
#
# PHI: case ids are hashed in the output. No report text, dicom id or study id is written.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

# The shared tree at $REPO is read-only for this lane; everything runs from the worktree.
WT=/orcd/scratch/orcd/011/sebasmos/modalens-wt/layerwise
export PYTHONPATH="$WT"
cd "$WT"
mkdir -p "$WT/slurm/logs" "$WT/out"
echo "[60-report-knockout] worktree HEAD: $(git -C "$WT" rev-parse --short HEAD) branch: $(git -C "$WT" rev-parse --abbrev-ref HEAD)"
for rel in scripts/run_report_knockout_sweep.py scripts/run_attention_knockout_sweep.py; do
  [ -f "$WT/$rel" ] || { echo "ERROR: $rel missing from $WT" >&2; exit 1; }
done

N_LAYERS="${N_LAYERS:-62}"
N_TASKS="${N_TASKS:-4}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
LAYER_STEP="${LAYER_STEP:-4}"

# Coarse grid: every LAYER_STEP-th layer, then interleaved across tasks.
GRID=""
for ((L = 0; L < N_LAYERS; L += LAYER_STEP)); do GRID="${GRID:+$GRID }$L"; done
if [ -n "${LAYERS_OVERRIDE:-}" ]; then GRID="${LAYERS_OVERRIDE//,/ }"; fi

LAYERS=""
i=0
for L in $GRID; do
  if [ "$((i % N_TASKS))" = "$TASK" ]; then LAYERS="${LAYERS:+$LAYERS,}$L"; fi
  i=$((i + 1))
done
if [ -z "$LAYERS" ]; then echo "task $TASK has no layers, exiting clean"; exit 0; fi

LIMIT="${LIMIT:-400}"
SEED="${SEED:-0}"
NBOOT="${NBOOT:-2000}"
CONDITIONS="${CONDITIONS:-}"
TAG="${TAG_PREFIX:-repko}_t${TASK}of${N_TASKS}_n${LIMIT}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

PAIRS="${PAIRS:-/orcd/pool/005/sebasmos/modalens-runs/pairs/mimic_test.json}"
OUT="$WT/out/${TAG}.json"
[ -f "$PAIRS" ] || { echo "ERROR: no pairs at $PAIRS" >&2; exit 1; }

echo "=== report knockout: task $TASK/$N_TASKS layers=$LAYERS limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

COND_ARG=()
if [ -n "$CONDITIONS" ]; then COND_ARG=(--conditions "$CONDITIONS"); fi

python "$WT/scripts/run_report_knockout_sweep.py" \
    --pairs "$PAIRS" \
    --layers "$LAYERS" \
    --limit "$LIMIT" \
    --seed "$SEED" \
    --n-boot "$NBOOT" \
    --device-map cuda \
    "${COND_ARG[@]}" \
    --out "$OUT" \
    2>&1 | tee -a "$WT/slurm/logs/${TAG}_${SLURM_JOB_ID:-local}.log"

mark_done "$TAG"
echo "DONE $(date)"

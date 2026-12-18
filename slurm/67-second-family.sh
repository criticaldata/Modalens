#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --job-name=mdl-family
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/family_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/family_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1

# Second model family (Qwen3.5-9B) through the one-question MIMIC-CXR image-swap audit: the
# four cells of the MedGemma cell D record, one GPU, then the summary and the run record.
#
# Stages, each behind a done flag so a preempted and requeued job fast-forwards:
#   smoke     all four cells on LIMIT_SMOKE cases (default 5), aborts the job on any error
#   cell x4   report_concordant, report_discordant, noreport_concordant, noreport_discordant
#   summary   flip rates with the patient-clustered bootstrap, then the run record under
#             $WT/results/mimic-cxr/<run_id>/ (to be committed from the worktree afterwards)
#
# Runs from the exp/mimic-second-family worktree (WT), not the shared tree, because the driver
# lives on that branch; PYTHONPATH puts the worktree's package first.
#
#   sbatch slurm/67-second-family.sh
#   LIMIT=5 sbatch slurm/67-second-family.sh      # smoke only, separate flags and out dir

set -euo pipefail
WT="${WT:-/home/sebasmos/orcd/scratch/modalens-wt/family}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_second_family.py scripts/runrecord.py modalens/render.py
python -c "import modalens, sys; print('[67] modalens from', modalens.__file__)"

MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
REVISION="${REVISION:-c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
MODEL_SLUG=qwen35-9b
MAX_PIXELS="${MAX_PIXELS:-802816}"
PAIRS="$WORK/pairs/mimic_test.json"
LIMIT="${LIMIT:-0}"
LIMIT_SMOKE="${LIMIT_SMOKE:-5}"
OUTDIR="$WORK/second-family/$MODEL_SLUG"
SUFFIX=""
if [ "$LIMIT" != "0" ]; then SUFFIX="_n${LIMIT}"; OUTDIR="$OUTDIR/smoke${SUFFIX}"; fi
mkdir -p "$OUTDIR" "$WORK/logs"
[ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }

trap 'echo "[$(date)] preemption/time-limit signal, requeueing $SLURM_JOB_ID"; \
      scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1

HEAD_SHA=$(git -C "$WT" rev-parse HEAD)
GPU_LINE=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)
echo "=== second family: model=$MODEL rev=$REVISION limit=$LIMIT out=$OUTDIR ==="
date; echo "node $(hostname) gpu $GPU_LINE HEAD $HEAD_SHA"
JOB_START_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)

run_cells() {  # $1 = out dir, $2 = limit (0 = all), $3.. = cells
  local out="$1" lim="$2"; shift 2
  local lim_arg=(); if [ "$lim" != "0" ]; then lim_arg=(--limit "$lim"); fi
  python scripts/run_second_family.py run \
      --pairs "$PAIRS" --out-dir "$out" --cells "$@" \
      --model "$MODEL" --revision "$REVISION" --max-pixels "$MAX_PIXELS" "${lim_arg[@]}" \
      > >(tee -a "$WORK/logs/family_${MODEL_SLUG}${SUFFIX}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
  # background + wait so the USR1 trap can fire while python runs (see 38-all14-no-report.sh)
  local pid=$!
  wait "$pid"
}

CELLS=(report_concordant report_discordant noreport_concordant noreport_discordant)

if [ "$LIMIT" != "0" ]; then
  TAG="family_${MODEL_SLUG}_smoke${SUFFIX}"
  if is_done "$TAG"; then echo "$TAG done"; else run_cells "$OUTDIR" "$LIMIT" "${CELLS[@]}"; mark_done "$TAG"; fi
  echo "SMOKE DONE $(date)"; exit 0
fi

# in-job smoke first: a driver bug costs five cases, not a GPU slot
TAG="family_${MODEL_SLUG}_smoke_n${LIMIT_SMOKE}"
if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; else
  run_cells "$OUTDIR/smoke_n${LIMIT_SMOKE}" "$LIMIT_SMOKE" "${CELLS[@]}"
  mark_done "$TAG"; echo "[$(date)] $TAG DONE"
fi

for CELL in "${CELLS[@]}"; do
  TAG="family_${MODEL_SLUG}_${CELL}_test"
  if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; continue; fi
  run_cells "$OUTDIR" 0 "$CELL"
  [ -f "$OUTDIR/cell_${CELL}.json" ] || { echo "ERROR: no output for $CELL" >&2; exit 1; }
  mark_done "$TAG"; echo "[$(date)] $TAG DONE"
done

TAG="family_${MODEL_SLUG}_summary_test"
if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; else
  python scripts/run_second_family.py summarize --out-dir "$OUTDIR" --n-boot 2000 --seed 0
  ENV_TXT="$OUTDIR/environment.txt"
  {
    echo "# Captured from inside the job, $(date -u +%Y-%m-%d)."
    echo "scheduler: SLURM job ${SLURM_JOB_ID:-nojob}, restarts ${SLURM_RESTART_COUNT:-0}"
    echo "partition: ${SLURM_JOB_PARTITION:-?}   gres: gpu:h100:1"
    echo "gpu: $GPU_LINE"
    echo "node: $(hostname)"
    echo "window: $JOB_START_UTC to $(date -u +%Y-%m-%dT%H:%M:%SZ) (this job; per-cell windows in the cell JSONs)"
    echo "repo HEAD at run time: $HEAD_SHA (worktree $WT, branch exp/mimic-second-family)"
    echo "launcher: slurm/67-second-family.sh"
    echo "model cache: $HF_HOME/hub/models--Qwen--Qwen3.5-9B/snapshots/$REVISION"
    python -c "import torch, transformers, importlib; print('python', __import__('sys').version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__, 'fla', importlib.util.find_spec('fla') is not None, 'torchvision', importlib.util.find_spec('torchvision') is not None)"
  } > "$ENV_TXT"
  python scripts/run_second_family.py record --out-dir "$OUTDIR" --environment "$ENV_TXT" \
      --git-commit "$HEAD_SHA" \
      --hardware "1x $GPU_LINE, ${SLURM_JOB_PARTITION:-mit_preemptable}, $(hostname)" \
      --command "sbatch slurm/67-second-family.sh"
  mark_done "$TAG"; echo "[$(date)] $TAG DONE"
fi

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "ALL DONE $(date)"

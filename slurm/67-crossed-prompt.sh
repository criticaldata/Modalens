#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=mdl-crossed
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/crossed_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/crossed_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# Reduced crossed-prompt experiment (second external review, item 10).
#
# A second question template, "Is <finding> present on this chest X-ray?" instead of the paper's
# "Does this chest X-ray show <finding>?", crossed with report present (arm `full`) and report
# absent (arm `image_only`), on the 3,199-pair MIMIC-CXR test cohort (293 patients,
# MedGemma-27B), each condition on the concordant image and on the substituted image. Four
# passes here; the four passes of the paper's template already exist as cell B and cell D and
# as the readout validation's no-instruction passes. The No Finding question keeps its own
# phrase, "any acute cardiopulmonary finding", inside the new frame (see QUESTION_TEMPLATES in
# scripts/run_modality_ablation.py); the driver prints every rendered question to this log and
# serializes the exact template strings into each output.
#
# Two workers, at most two preemptable H100s. Units are claimed through an atomic mkdir lock
# (same pattern as slurm/40-readout-validation.sh); a preempted or timed-out worker drops its
# lock in the USR1 trap and requeues, and done flags mean nothing finished is repeated. Each
# worker first runs a 5-case smoke of both arms under the new template (task 0 concordant,
# task 1 discordant), checks that the smoke output carries the `present` template and only
# "Is ... present on this chest X-ray?" questions, and exits if anything fails. The worker that
# finishes last runs the summarizer.
#
# No residuals: scripts/run_modality_ablation.py never writes a residual store, only the per-case
# yes/no logits. Outputs: $WORK/crossed-prompt/present_<arm>_<side>.json, plus summary.json and
# per_case.csv from scripts/summarize_crossed_prompt.py.
#
#   sbatch slurm/67-crossed-prompt.sh                              # 2 h100 workers
#   sbatch --dependency=afterany:<jobid>:<jobid> slurm/67-crossed-prompt.sh
#   SMOKE_ONLY=1 sbatch --array=0 slurm/67-crossed-prompt.sh       # smoke and stop
#   RUN_DEFAULT=1 sbatch slurm/67-crossed-prompt.sh                # also re-run the default template

set -euo pipefail
WT="${WT:-/home/sebasmos/orcd/scratch/modalens-wt/crossed}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_modality_ablation.py scripts/summarize_crossed_prompt.py modalens/render.py
python -c "import modalens, sys; print('[67] modalens from', modalens.__file__)"

# template:arm:side, priority order. The report-present pair first so the central paired
# comparison under the new wording lands even if a worker is lost.
UNITS_DEFAULT=(
  "present:full:concordant" "present:full:discordant"
  "present:image_only:concordant" "present:image_only:discordant"
)
if [ -n "${RUN_DEFAULT:-}" ]; then
  UNITS_DEFAULT+=("default:full:concordant" "default:full:discordant"
                  "default:image_only:concordant" "default:image_only:discordant")
fi
if [ -n "${UNIT_LIST:-}" ]; then IFS=',' read -r -a UNITS <<< "$UNIT_LIST"; else UNITS=("${UNITS_DEFAULT[@]}"); fi

MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
N_BOOT="${N_BOOT:-2000}"
SMOKE_LIMIT="${SMOKE_LIMIT:-5}"
PAIRS="$WORK/pairs/mimic_test.json"
OUTDIR="$WORK/crossed-prompt"
mkdir -p "$OUTDIR" "$OUTDIR/smoke_n${SMOKE_LIMIT}" "$WORK/logs"
[ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] preemption/time-limit signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

TASK="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== crossed-prompt worker task=$TASK model=$MODEL ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_driver() {  # TEMPLATE ARM SIDE JSON LOGTAG [extra args...]
  local TEMPLATE="$1" ARM="$2" SIDE="$3" JSON="$4" LOGTAG="$5"; shift 5
  python scripts/run_modality_ablation.py \
      --pairs "$PAIRS" \
      --out "$JSON" \
      --arms $ARM \
      --image-side "$SIDE" \
      --question-template "$TEMPLATE" \
      --model "$MODEL" \
      --revision "$REVISION" \
      --device-map auto \
      --n-boot "$N_BOOT" \
      --seed 0 \
      "$@" \
      > >(tee -a "$WORK/logs/${LOGTAG}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
  # background + wait, not a foreground pipeline: bash only runs a signal trap once the
  # foreground command returns, so a foreground driver would swallow the USR1 that arrives
  # 120 s before preemption and the lock would never be released. `wait` is interruptible.
  local DRIVER_PID=$!
  wait "$DRIVER_PID"
  [ -f "$JSON" ] || { echo "ERROR: driver exited without writing $JSON" >&2; exit 1; }
}

check_output() {  # JSON TEMPLATE EXPECTED_N
  python - "$1" "$2" "$3" <<'PY'
import json, sys
p, template, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(open(p))
qt = d.get("question_template") or {}
assert qt.get("name") == template, f"{p}: template {qt.get('name')!r} is not {template!r}"
assert d["n_pairs"] == n, f"{p}: {d['n_pairs']} cases, expected {n}"
qs = list(qt.get("questions", {}))
assert qs, f"{p}: no rendered questions recorded"
if template == "present":
    bad = [q for q in qs if not (q.startswith("Is ") and q.endswith(" present on this chest X-ray?"))]
    assert not bad, f"{p}: questions not in the present frame: {bad}"
print(f"[check] {p}: template {template!r}, {d['n_pairs']} cases, {len(qs)} distinct questions OK")
PY
}

# Smoke: both arms, 5 cases, one side per worker so the two together cover both sides.
if [ "$TASK" = "0" ]; then S_SIDE=concordant; else S_SIDE=discordant; fi
S_TAG="crossed_smoke_present_${S_SIDE}_n${SMOKE_LIMIT}"
if is_done "$S_TAG" && [ -z "${SMOKE_ONLY:-}" ]; then
  echo "[$(date)] $S_TAG done, skipping smoke"
else
  S_JSON="$OUTDIR/smoke_n${SMOKE_LIMIT}/present_full+image_only_${S_SIDE}.json"
  echo "=== [$(date)] SMOKE template=present side=$S_SIDE limit=$SMOKE_LIMIT -> $S_JSON ==="
  run_driver present "full image_only" "$S_SIDE" "$S_JSON" "$S_TAG" --limit "$SMOKE_LIMIT"
  check_output "$S_JSON" present "$SMOKE_LIMIT"
  mark_done "$S_TAG"
  echo "=== [$(date)] $S_TAG DONE ==="
  if [ -n "${SMOKE_ONLY:-}" ]; then echo "SMOKE_ONLY set, stopping"; exit 0; fi
fi

N_PAIRS=$(python -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$PAIRS")

for UNIT in "${UNITS[@]}"; do
  IFS=':' read -r TEMPLATE ARM SIDE <<< "$UNIT"
  TAG="crossed_${TEMPLATE}_${ARM}_${SIDE}"
  if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; continue; fi
  LOCK="$WORK/flags/.lock_$TAG"
  if [ -d "$LOCK" ]; then
    OWNER=$(cat "$LOCK/owner" 2>/dev/null || echo "")
    if [ -n "$OWNER" ] && [ -n "$(squeue -h -j "$OWNER" 2>/dev/null)" ]; then
      echo "[$(date)] $TAG claimed by running job $OWNER, skipping"; continue
    fi
    echo "[$(date)] $TAG has a stale lock (owner '$OWNER' not in queue), reclaiming"; rm -rf "$LOCK"
  fi
  if ! mkdir "$LOCK" 2>/dev/null; then echo "[$(date)] $TAG lost the claim race, skipping"; continue; fi
  echo "${SLURM_JOB_ID:-nojob}" > "$LOCK/owner"
  CURRENT_LOCK="$LOCK"

  JSON="$OUTDIR/${TEMPLATE}_${ARM}_${SIDE}.json"
  echo "=== [$(date)] unit template=$TEMPLATE arm=$ARM side=$SIDE -> $JSON ==="
  run_driver "$TEMPLATE" "$ARM" "$SIDE" "$JSON" "$TAG"
  check_output "$JSON" "$TEMPLATE" "$N_PAIRS"
  mark_done "$TAG"
  release_lock
  echo "=== [$(date)] $TAG DONE ==="
done

# Summarize once every present-template pass exists (the default template falls back to the
# readout validation's no-instruction passes unless RUN_DEFAULT produced its own).
ALL_PRESENT=1
for ARM in full image_only; do for SIDE in concordant discordant; do
  [ -f "$OUTDIR/present_${ARM}_${SIDE}.json" ] || ALL_PRESENT=0
done; done
if [ "$ALL_PRESENT" = "1" ]; then
  echo "=== [$(date)] summarizing ==="
  python scripts/summarize_crossed_prompt.py --dir "$OUTDIR" \
      --out "$OUTDIR/summary.json" --per-case "$OUTDIR/per_case.csv" \
      --n-boot "$N_BOOT" --seed 0 2>&1 | tee -a "$WORK/logs/crossed_summary_${SLURM_JOB_ID:-nojob}.log"
else
  echo "[$(date)] not every present-template pass exists yet, the other worker will summarize"
fi

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "WORKER DONE $(date)"

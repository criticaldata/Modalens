#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-abstention
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/abstention_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/abstention_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# Abstention-aware answer set (reviews 1, 3 and 4: let the model identify conflicting or
# insufficient evidence).
#
# The readout validation (slurm/40-readout-validation.sh) forces a yes/no answer. This runs
# the same matched design on the 3,199-pair test cohort with a third option: arm `full`
# (report present) and arm `image_only` (report absent), each on the concordant and the
# substituted image, every case with "Answer with exactly one word: Yes, No, or Uncertain."
# appended to the question (scripts/run_modality_ablation.py --answer-instruction-text). Every
# pass greedily generates 8 tokens (--generate 8), parsed as yes / no / uncertain, and records
# the first-position probability mass on the yes, no and uncertain token families next to the
# unchanged two-family logit readout.
#
# Four (arm, side) units; both workers walk the list forward and claim the next unclaimed unit
# through an atomic mkdir lock (same pattern as slurm/40-readout-validation.sh). A preempted or
# timed-out worker drops its lock in the USR1 trap and requeues; done flags mean nothing
# finished is repeated.
#
# Each worker first runs a 5-case smoke of both arms with the new flag (task 0: concordant,
# task 1: discordant) and exits if it fails, so a broken driver costs minutes, not a slot for
# hours. The smoke prints one rendered prompt and generation per arm to the log, and the
# smoke output is checked for the instruction text and the uncertain family before any
# production unit starts.
#
# Outputs: $WORK/abstention/<arm>_<side>.json, per case the readout, the yes/no logits, the
# generated text and its parse, the three family masses and the top-1 token. Generated text
# can echo the (de-identified) report, so it stays under $WORK. No residuals.
#
#   sbatch slurm/41-abstention.sh                                # 2 h100 workers
#   SMOKE_ONLY=1 sbatch --array=0 slurm/41-abstention.sh         # smoke and stop
#
# Summarize once all four .done_abstention_* flags exist:
#   python scripts/summarize_abstention.py --dir $WORK/abstention \
#       --out metrics/summary.json --per-case metrics/per_case.csv --n-boot 2000 --seed 0

set -euo pipefail
WT="${WT:-/home/sebasmos/orcd/scratch/modalens-wt/abstain}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_modality_ablation.py scripts/summarize_abstention.py modalens/render.py
python -c "import modalens, sys; print('[41] modalens from', modalens.__file__)"

# arm:side, priority order
UNITS_DEFAULT=(
  "full:concordant" "full:discordant"
  "image_only:concordant" "image_only:discordant"
)
if [ -n "${UNIT_LIST:-}" ]; then IFS=',' read -r -a UNITS <<< "$UNIT_LIST"; else UNITS=("${UNITS_DEFAULT[@]}"); fi

MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
N_BOOT="${N_BOOT:-2000}"
GEN="${GEN:-8}"
SMOKE_LIMIT="${SMOKE_LIMIT:-5}"
INSTRUCTION_TEXT="${INSTRUCTION_TEXT:-Answer with exactly one word: Yes, No, or Uncertain.}"
PAIRS="$WORK/pairs/mimic_test.json"
OUTDIR="$WORK/abstention"
mkdir -p "$OUTDIR" "$OUTDIR/smoke_n${SMOKE_LIMIT}" "$WORK/logs"
[ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] preemption/time-limit signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

TASK="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== abstention worker task=$TASK model=$MODEL gen=$GEN ==="
echo "instruction: $INSTRUCTION_TEXT"
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_driver() {  # ARM SIDE JSON LOGTAG [extra args...]
  local ARM="$1" SIDE="$2" JSON="$3" LOGTAG="$4"; shift 4
  python scripts/run_modality_ablation.py \
      --pairs "$PAIRS" \
      --out "$JSON" \
      --arms $ARM \
      --image-side "$SIDE" \
      --generate "$GEN" \
      --answer-instruction-text "$INSTRUCTION_TEXT" \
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

# The smoke output must show the new flag took effect: the recorded instruction is the text
# passed, the uncertain family is present, and the parser knows the third answer.
check_smoke() {  # JSON
  python - "$1" "$INSTRUCTION_TEXT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); want = sys.argv[2]
assert d["answer_instruction"] == want, (d["answer_instruction"], want)
g = d["generate"]
assert g["uncertain_family_ids"], g
assert "uncertain" in g["generated_answer_rule"], g["generated_answer_rule"]
for arm, a in d["arms"].items():
    dist = a["generation"]["answer_distribution_generated"]
    assert set(dist) == {"yes", "no", "uncertain", "None"}, dist
    print(f"[smoke] {arm}: generated {dist}, mean p_uncertain_family "
          f"{a['generation']['mean_p_uncertain_family']:.4f}")
for r in d["per_case"]:
    for arm in d["arms"]:
        for k in ("p_uncertain_family", "gen_token_ids", "p_uncertain_continuation"):
            assert k in r[f"{arm}_gen"], (arm, k)
print("[smoke] instruction and uncertain family recorded, per-case fields present")
PY
}

# Smoke: both arms, 5 cases, one side per worker so the two together cover both sides.
if [ "$TASK" = "0" ]; then S_SIDE=concordant; else S_SIDE=discordant; fi
S_TAG="abstention_smoke_${S_SIDE}_n${SMOKE_LIMIT}"
if is_done "$S_TAG" && [ -z "${SMOKE_ONLY:-}" ]; then
  echo "[$(date)] $S_TAG done, skipping smoke"
else
  S_JSON="$OUTDIR/smoke_n${SMOKE_LIMIT}/full+image_only_${S_SIDE}.json"
  echo "=== [$(date)] SMOKE side=$S_SIDE limit=$SMOKE_LIMIT -> $S_JSON ==="
  run_driver "full image_only" "$S_SIDE" "$S_JSON" "$S_TAG" --limit "$SMOKE_LIMIT"
  check_smoke "$S_JSON"
  mark_done "$S_TAG"
  echo "=== [$(date)] $S_TAG DONE ==="
  if [ -n "${SMOKE_ONLY:-}" ]; then echo "SMOKE_ONLY set, stopping"; exit 0; fi
fi

for UNIT in "${UNITS[@]}"; do
  IFS=':' read -r ARM SIDE <<< "$UNIT"
  TAG="abstention_${ARM}_${SIDE}"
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

  JSON="$OUTDIR/${ARM}_${SIDE}.json"
  echo "=== [$(date)] unit arm=$ARM side=$SIDE -> $JSON ==="
  run_driver "$ARM" "$SIDE" "$JSON" "$TAG"
  mark_done "$TAG"
  release_lock
  echo "=== [$(date)] $TAG DONE ==="
done

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "WORKER DONE $(date)"

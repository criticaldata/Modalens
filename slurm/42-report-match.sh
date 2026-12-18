#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-report-match
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/report_match_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/report_match_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h200:1

# Mismatch-detection question (review 8, clinical, 2026-09-17).
#
# The paper's questions ask about one finding and can only be answered yes or no, so the model
# has no way to say that the report and the image disagree. This run asks one question that names
# no finding, "Does the report correctly describe this image?", on the 3,199-pair test cohort,
# arm `full` (report + image) only, on the concordant image (the report's own study, where the
# expected answer is yes) and on the substituted image (another study's, where the answer should
# be no whenever the label profile changed), for MedGemma-27B and MedGemma-4B. Every pass carries
# "Answer with exactly Yes or No." (the abstention run's binary baseline) and greedily generates
# 8 tokens next to the two-family logit readout. scripts/summarize_report_match.py scores the
# answer against the change in the 13 finding labels between the two studies (none, resolved
# only, omitted only, mixed); the driver's own accuracy against pair.answer is meaningless here
# and is ignored.
#
# Four (model, side) units; both workers walk the list forward and claim the next unclaimed unit
# through an atomic mkdir lock (same pattern as slurm/41-abstention.sh). A preempted or timed-out
# worker drops its lock in the USR1 trap and requeues; done flags mean nothing finished is
# repeated. Each worker first runs a 5-case smoke (task 0: concordant, task 1: discordant) and
# exits if the rendered question is not the single mismatch question.
#
# Outputs: $WORK/report-match/<model>_<side>.json. Generated text can echo the (de-identified)
# report, so it stays under $WORK. No residuals.
#
#   sbatch slurm/42-report-match.sh                              # 2 h200 workers
#   SMOKE_ONLY=1 sbatch --array=0 slurm/42-report-match.sh       # smoke and stop
#
# Summarize once all four .done_report_match_* flags exist:
#   python scripts/summarize_report_match.py --dir $WORK/report-match \
#       --out-dir results/mimic-cxr/report-match --n-boot 2000 --seed 0 --write-record

set -euo pipefail
WT="${WT:-/orcd/scratch/orcd/011/sebasmos/modalens-wt/certainty}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$WT"
require_scripts scripts/run_modality_ablation.py scripts/summarize_report_match.py modalens/render.py
python -c "import modalens, sys; print('[42] modalens from', modalens.__file__)"

# model:side, priority order
UNITS_DEFAULT=(
  "27b:discordant" "27b:concordant"
  "4b:discordant" "4b:concordant"
)
if [ -n "${UNIT_LIST:-}" ]; then IFS=',' read -r -a UNITS <<< "$UNIT_LIST"; else UNITS=("${UNITS_DEFAULT[@]}"); fi

model_name() { case "$1" in 27b) echo google/medgemma-27b-it ;; 4b) echo google/medgemma-4b-it ;; *) echo "bad model $1" >&2; exit 1 ;; esac; }
model_rev()  { case "$1" in 27b) echo 2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f ;; 4b) echo 290cda5eeccbee130f987c4ad74a59ae6f196408 ;; esac; }

N_BOOT="${N_BOOT:-2000}"
GEN="${GEN:-8}"
SMOKE_LIMIT="${SMOKE_LIMIT:-5}"
INSTRUCTION_TEXT="${INSTRUCTION_TEXT:-Answer with exactly Yes or No.}"
QUESTION="Does the report correctly describe this image?"
PAIRS="$WORK/pairs/mimic_test.json"
OUTDIR="$WORK/report-match"
mkdir -p "$OUTDIR" "$OUTDIR/smoke_n${SMOKE_LIMIT}" "$WORK/logs" "$WORK/flags"
[ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] preemption/time-limit signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

TASK="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== report-match worker task=$TASK gen=$GEN ==="
echo "instruction: $INSTRUCTION_TEXT"
echo "question: $QUESTION"
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_driver() {  # MODEL SIDE JSON LOGTAG [extra args...]
  local M="$1" SIDE="$2" JSON="$3" LOGTAG="$4"; shift 4
  python scripts/run_modality_ablation.py \
      --pairs "$PAIRS" \
      --out "$JSON" \
      --arms full \
      --image-side "$SIDE" \
      --question-template report_match \
      --generate "$GEN" \
      --answer-instruction-text "$INSTRUCTION_TEXT" \
      --model "$(model_name "$M")" \
      --revision "$(model_rev "$M")" \
      --device-map auto \
      --n-boot "$N_BOOT" \
      --seed 0 \
      --print-example 1 \
      "$@" \
      > >(tee -a "$WORK/logs/${LOGTAG}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
  local DRIVER_PID=$!
  wait "$DRIVER_PID"
  [ -f "$JSON" ] || { echo "ERROR: driver exited without writing $JSON" >&2; exit 1; }
}

# The smoke output must show the template took effect: one distinct question, the mismatch one,
# the instruction recorded, and the per-case readout, logits and generation present.
check_smoke() {  # JSON
  python - "$1" "$INSTRUCTION_TEXT" "$QUESTION" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); want, question = sys.argv[2], sys.argv[3]
assert d["answer_instruction"] == want, (d["answer_instruction"], want)
def find(o):
    if isinstance(o, dict):
        if "questions" in o and isinstance(o["questions"], dict):
            return o["questions"]
        for v in o.values():
            r = find(v)
            if r is not None:
                return r
    return None
q = find(d)
assert q is not None, "no question wording block in the output"
assert set(q) == {question}, q
for r in d["per_case"]:
    assert r["full"] in ("yes", "no"), r["full"]
    assert set(r["full_logits"]) == {"yes", "no"}, r["full_logits"]
    for k in ("gen_answer", "gen_text", "p_yes_family", "p_no_family"):
        assert k in r["full_gen"], k
print(f"[smoke] question {question!r} on {len(d['per_case'])} cases, readouts "
      f"{[r['full'] for r in d['per_case']]}, generated {[r['full_gen']['gen_answer'] for r in d['per_case']]}")
PY
}

if [ "$TASK" = "0" ]; then S_SIDE=concordant; else S_SIDE=discordant; fi
S_TAG="report_match_smoke_${S_SIDE}_n${SMOKE_LIMIT}"
if is_done "$S_TAG" && [ -z "${SMOKE_ONLY:-}" ]; then
  echo "[$(date)] $S_TAG done, skipping smoke"
else
  S_JSON="$OUTDIR/smoke_n${SMOKE_LIMIT}/27b_${S_SIDE}.json"
  echo "=== [$(date)] SMOKE side=$S_SIDE limit=$SMOKE_LIMIT -> $S_JSON ==="
  run_driver 27b "$S_SIDE" "$S_JSON" "$S_TAG" --limit "$SMOKE_LIMIT"
  check_smoke "$S_JSON"
  mark_done "$S_TAG"
  echo "=== [$(date)] $S_TAG DONE ==="
  if [ -n "${SMOKE_ONLY:-}" ]; then echo "SMOKE_ONLY set, stopping"; exit 0; fi
fi

for UNIT in "${UNITS[@]}"; do
  IFS=':' read -r M SIDE <<< "$UNIT"
  TAG="report_match_${M}_${SIDE}"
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

  JSON="$OUTDIR/${M}_${SIDE}.json"
  echo "=== [$(date)] unit model=$M side=$SIDE -> $JSON ==="
  run_driver "$M" "$SIDE" "$JSON" "$TAG"
  mark_done "$TAG"
  release_lock
  echo "=== [$(date)] $TAG DONE ==="
done

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "WORKER DONE $(date)"

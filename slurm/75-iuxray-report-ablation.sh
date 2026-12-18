#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=05:30:00
#SBATCH --job-name=mdl-iuxray
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/iuxray_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/iuxray_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0
#SBATCH --gres=gpu:h200:1

# Second paired image-report dataset (ICLR LLM feedback, 2026-09-18): does the MIMIC-CXR report
# effect replicate on the Indiana University chest X-ray collection (NLM Open-i)?
#
# Same primary protocol as the paper: MedGemma-27B, arm `full` (report + image) and arm
# `image_only`, each on the report's own frontal image (concordant) and on a frontal image from a
# different report (discordant), the 13 finding-specific questions asked of every case, "Answer
# with exactly Yes or No." appended, 8 greedy tokens next to the two-family logit readout. IU has
# no CheXpert labels and no longitudinal same-patient studies, so the pairs carry no answers
# (accuracy is not scored) and every swap is the paper's "random" tier. Pairs are built by
# scripts/build_iuxray_pairs.py into $WORK/iu-xray/pairs/iuxray.json.
#
# Four units claimed through an atomic mkdir lock (slurm/41-abstention.sh pattern); a preempted
# or timed-out worker drops its lock and requeues. The 27B needs an 80 GB card, and the cache is
# not resumable, so this runs on mit_normal_gpu (h200), one job at a time.
#
#   sbatch slurm/75-iuxray-report-ablation.sh                        # 1 h200 worker
#   SMOKE_ONLY=1 sbatch slurm/75-iuxray-report-ablation.sh           # smoke and stop
#
# Summarize once the four .done_iuxray_* flags exist:
#   python scripts/summarize_iuxray_ablation.py --dir $WORK/iuxray-ablation \
#       --out-dir results/iu-xray/<run> --write-record

set -euo pipefail
WT="${WT:-/orcd/scratch/orcd/011/sebasmos/modalens-wt/iuxray}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$WT"
require_scripts scripts/run_modality_ablation.py scripts/summarize_iuxray_ablation.py modalens/render.py
python -c "import modalens, sys; print('[75] modalens from', modalens.__file__)"

UNITS_DEFAULT=( "full:concordant" "full:discordant" "image_only:concordant" "image_only:discordant" )
if [ -n "${UNIT_LIST:-}" ]; then IFS=',' read -r -a UNITS <<< "$UNIT_LIST"; else UNITS=("${UNITS_DEFAULT[@]}"); fi

MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
N_BOOT="${N_BOOT:-200}"
GEN="${GEN:-8}"
SMOKE_LIMIT="${SMOKE_LIMIT:-5}"
INSTRUCTION_TEXT="${INSTRUCTION_TEXT:-Answer with exactly Yes or No.}"
PAIRS="${PAIRS:-$WORK/iu-xray/pairs/iuxray.json}"
OUTDIR="$WORK/iuxray-ablation"
mkdir -p "$OUTDIR" "$OUTDIR/smoke_n${SMOKE_LIMIT}" "$WORK/logs" "$WORK/flags"
[ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] preemption/time-limit signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

TASK="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== iuxray worker task=$TASK model=$MODEL gen=$GEN pairs=$PAIRS ==="
date; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_driver() {  # ARM SIDE JSON LOGTAG [extra args...]
  local ARM="$1" SIDE="$2" JSON="$3" LOGTAG="$4"; shift 4
  python scripts/run_modality_ablation.py \
      --pairs "$PAIRS" --out "$JSON" --arms "$ARM" --image-side "$SIDE" \
      --generate "$GEN" --answer-instruction-text "$INSTRUCTION_TEXT" \
      --model "$MODEL" --revision "$REVISION" --device-map auto \
      --n-boot "$N_BOOT" --seed 0 --print-example 1 "$@" \
      > >(tee -a "$WORK/logs/${LOGTAG}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
  local DRIVER_PID=$!
  wait "$DRIVER_PID"
  [ -f "$JSON" ] || { echo "ERROR: driver exited without writing $JSON" >&2; exit 1; }
}

check_smoke() {  # JSON
  python - "$1" "$INSTRUCTION_TEXT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); want = sys.argv[2]
assert d["answer_instruction"] == want, (d["answer_instruction"], want)
arm = list(d["arms"])[0]
for r in d["per_case"]:
    assert r[arm] in ("yes", "no"), r[arm]
    for k in ("gen_answer", "gen_text", "p_yes_family", "p_no_family"):
        assert k in r[f"{arm}_gen"], k
print(f"[smoke] {arm}: readouts {[r[arm] for r in d['per_case']]}, generated {[r[f'{arm}_gen']['gen_answer'] for r in d['per_case']]}")
PY
}

S_TAG="iuxray_smoke_n${SMOKE_LIMIT}"
if is_done "$S_TAG" && [ -z "${SMOKE_ONLY:-}" ]; then
  echo "[$(date)] $S_TAG done, skipping smoke"
else
  S_JSON="$OUTDIR/smoke_n${SMOKE_LIMIT}/full_concordant.json"
  echo "=== [$(date)] SMOKE full/concordant limit=$SMOKE_LIMIT -> $S_JSON ==="
  run_driver full concordant "$S_JSON" "$S_TAG" --limit "$SMOKE_LIMIT"
  check_smoke "$S_JSON"
  S_JSON2="$OUTDIR/smoke_n${SMOKE_LIMIT}/image_only_discordant.json"
  run_driver image_only discordant "$S_JSON2" "$S_TAG" --limit "$SMOKE_LIMIT"
  check_smoke "$S_JSON2"
  mark_done "$S_TAG"
  echo "=== [$(date)] $S_TAG DONE ==="
  if [ -n "${SMOKE_ONLY:-}" ]; then echo "SMOKE_ONLY set, stopping"; exit 0; fi
fi

for UNIT in "${UNITS[@]}"; do
  IFS=':' read -r ARM SIDE <<< "$UNIT"
  TAG="iuxray_${ARM}_${SIDE}"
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
echo "WORKER DONE $(date)"

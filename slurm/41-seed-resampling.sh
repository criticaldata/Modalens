#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-seedres
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/seedres_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/seedres_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# Substitute resampling across seeds (reviews 1 and 4: one substitute image per case is a
# limitation). The paper's discordant condition draws ONE substitute per case with pairing seed
# 0. scripts/make_pair_file_seed.py rebuilds the test pair file with seeds 1 and 2 from the same
# manifest: same 3,199 source cases in the same order, same reports, questions, answers and
# concordant images, different substitutes (2,806 and 2,805 of 3,199 change).
#
# Only the substituted-image passes depend on the seed, so this runs arm `full` (report +
# image + question) and arm `image_only` (image + question) on the discordant image of each
# new pair file, with NO answer instruction (the paper's readout), so the numbers pair with
# the seed-0 cells already recorded by slurm/40-readout-validation.sh (full_discordant_noinstr
# and image_only_discordant_noinstr, cells B 1.41% and D 10.28%) and share its concordant
# readouts (full_concordant_noinstr, image_only_concordant_noinstr), which do not change with
# the seed. --generate 8 is kept so the per-case records have the same shape as the seed-0
# files (family masses, generated text) and the family readout can be checked as well.
#
# Four (seed, arm) units, both workers walk the list forward and claim the next unclaimed
# unit through an atomic mkdir lock (same pattern as slurm/40). A preempted or timed-out
# worker drops its lock in the USR1 trap and requeues; done flags mean nothing finished is
# repeated. Seed 1 units come first so one complete seed exists before the second starts.
#
# Each worker first runs a 5-case smoke of both arms on its own seed's pair file (task 0:
# seed 1, task 1: seed 2) and exits if it fails, so a broken pair file or driver costs
# minutes, not a slot for hours. The smoke prints one rendered prompt and generation per arm.
#
# Outputs: $WORK/seed-resampling/seed<seed>/<arm>_discordant_noinstr.json, per case the
# readout, the yes/no logits, the generated text and its parse, the family masses and the
# top-1 token. Generated text can echo the (de-identified) report, so it stays under $WORK.
# No residuals. Flags: $WORK/flags/.done_seedres_seed<seed>_<arm>_discordant_noinstr.
#
#   sbatch slurm/41-seed-resampling.sh                                   # 2 h100 workers
#   SMOKE_ONLY=1 sbatch --array=0 slurm/41-seed-resampling.sh            # smoke and stop
#   python scripts/summarize_seed_resampling.py --out summary.json       # once the flags exist

set -euo pipefail
WT="${WT:-/home/sebasmos/orcd/scratch/modalens-wt/seeds}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_modality_ablation.py scripts/make_pair_file_seed.py \
                scripts/summarize_seed_resampling.py modalens/render.py modalens/pairing.py
python -c "import modalens, sys; print('[41] modalens from', modalens.__file__)"

# seed:arm, priority order
UNITS_DEFAULT=("1:full" "1:image_only" "2:full" "2:image_only")
if [ -n "${UNIT_LIST:-}" ]; then IFS=',' read -r -a UNITS <<< "$UNIT_LIST"; else UNITS=("${UNITS_DEFAULT[@]}"); fi

MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
N_BOOT="${N_BOOT:-2000}"
GEN="${GEN:-8}"
SIDE=discordant
SMOKE_LIMIT="${SMOKE_LIMIT:-5}"
OUTDIR="$WORK/seed-resampling"
mkdir -p "$OUTDIR" "$OUTDIR/smoke_n${SMOKE_LIMIT}" "$WORK/logs"

pairs_for_seed() { echo "$WORK/pairs/mimic_test_seed$1.json"; }
for SEED in 1 2; do
  P="$(pairs_for_seed "$SEED")"
  [ -f "$P" ] || { echo "ERROR: missing $P; build it with python scripts/make_pair_file_seed.py --seeds 1 2" >&2; exit 1; }
done
[ -f "$WORK/pairs/mimic_test_seeds_report.json" ] || echo "WARNING: no $WORK/pairs/mimic_test_seeds_report.json (make_pair_file_seed.py writes it)"

CURRENT_LOCK=""
release_lock() { if [ -n "$CURRENT_LOCK" ] && [ -d "$CURRENT_LOCK" ]; then rm -rf "$CURRENT_LOCK"; fi; CURRENT_LOCK=""; }
trap 'echo "[$(date)] preemption/time-limit signal, releasing lock and requeueing $SLURM_JOB_ID"; \
      release_lock; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
trap 'release_lock' EXIT

TASK="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== seed-resampling worker task=$TASK model=$MODEL gen=$GEN side=$SIDE noinstr ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_driver() {  # SEED ARM JSON LOGTAG [extra args...]
  local SEED="$1" ARM="$2" JSON="$3" LOGTAG="$4"; shift 4
  python scripts/run_modality_ablation.py \
      --pairs "$(pairs_for_seed "$SEED")" \
      --out "$JSON" \
      --arms $ARM \
      --image-side "$SIDE" \
      --generate "$GEN" \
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

# Smoke: both arms, 5 cases, on this worker's own seed (task 0: seed 1, task 1: seed 2), so
# the two together exercise both new pair files before either production unit starts.
if [ "$TASK" = "0" ]; then S_SEED=1; else S_SEED=2; fi
S_TAG="seedres_smoke_seed${S_SEED}_${SIDE}_noinstr_n${SMOKE_LIMIT}"
if is_done "$S_TAG" && [ -z "${SMOKE_ONLY:-}" ]; then
  echo "[$(date)] $S_TAG done, skipping smoke"
else
  S_JSON="$OUTDIR/smoke_n${SMOKE_LIMIT}/seed${S_SEED}_full+image_only_${SIDE}_noinstr.json"
  echo "=== [$(date)] SMOKE seed=$S_SEED side=$SIDE noinstr limit=$SMOKE_LIMIT -> $S_JSON ==="
  run_driver "$S_SEED" "full image_only" "$S_JSON" "$S_TAG" --limit "$SMOKE_LIMIT"
  python - "$S_JSON" "$(pairs_for_seed "$S_SEED")" <<'PY'
import json, sys
out, pairs = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
pc = out["per_case"]
assert out["image_side"] == "discordant", out["image_side"]
assert out["answer_instruction"] is None, out["answer_instruction"]
assert [r["case_id"] for r in pc] == [p["case_id"] for p in pairs[:len(pc)]], "case order"
assert [r["discordant_answer"] for r in pc] == [p["discordant_answer"] for p in pairs[:len(pc)]], "discordant_answer"
for arm in ("full", "image_only"):
    assert all(r[arm] in ("yes", "no") for r in pc), arm
    assert all("p_yes_family" in r[f"{arm}_gen"] for r in pc), arm
print(f"smoke ok: {len(pc)} cases, arms full/image_only, discordant, no instruction, pairs_sha256={out['pairs_sha256']}")
PY
  mark_done "$S_TAG"
  echo "=== [$(date)] $S_TAG DONE ==="
  if [ -n "${SMOKE_ONLY:-}" ]; then echo "SMOKE_ONLY set, stopping"; exit 0; fi
fi

for UNIT in "${UNITS[@]}"; do
  IFS=':' read -r SEED ARM <<< "$UNIT"
  TAG="seedres_seed${SEED}_${ARM}_${SIDE}_noinstr"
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

  mkdir -p "$OUTDIR/seed$SEED"
  JSON="$OUTDIR/seed$SEED/${ARM}_${SIDE}_noinstr.json"
  echo "=== [$(date)] unit seed=$SEED arm=$ARM side=$SIDE noinstr -> $JSON ==="
  run_driver "$SEED" "$ARM" "$JSON" "$TAG"
  mark_done "$TAG"
  release_lock
  echo "=== [$(date)] $TAG DONE ==="
done

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "WORKER DONE $(date)"

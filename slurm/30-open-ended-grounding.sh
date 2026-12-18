#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=mdl-openend
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/openend_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/openend_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-1
#SBATCH --gres=gpu:h200:1

# h200 on mit_normal_gpu (h100 is the mit_preemptable type). Never a bare gpu:1: l40s is 48GB and
# OOMs the 27B.
#
# 04:00:00 and NOT the 06:00:00 partition ceiling. is_done only protects against preemption; a
# TIMEOUT kills the process outright and silently loses whatever is in flight, so the wall is set
# below the ceiling to leave room.

# EXP-M63 #269: does the image-ignoring result survive OPEN-ENDED generation?
#
# Every MIMIC number so far is a forced binary readout over two candidate answer tokens. That is
# the claim's weakest point: a reviewer can argue the 98.62% image-ignoring rate is an artifact of
# collapsing the output to one of two tokens. This generates freely instead and scores the
# generations against a rule list committed in the driver BEFORE any output is read.
#
# Two array tasks, split by cohort half rather than by arm, because a single task is 2 generations
# per case x 3199 cases and generation is far slower per case than a single forward pass:
#   0  first half of the split
#   1  second half
# Each half hashes its OWN slice, so pairs_sha256 differs between them by construction and cannot
# be used to check the halves came from one cohort. --cohort-sha256 carries the parent file's hash
# into both outputs for that, and the slices are contiguous and disjoint so the two halves
# partition the cohort exactly.
#
# PHI: generated text can echo MIMIC report content verbatim. Raw generations go to
# $WORK/generations (0600, outside the repo) and the driver hard-refuses any --generations-out path
# that resolves inside the repo. Only aggregate counts land in the committed results file.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/run_open_ended_grounding.py modalens/render.py

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-0}"                       # 0 means the full split
HALVES="${HALVES:-2}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
MAX_NEW="${MAX_NEW:-96}"
HALF="$SLURM_ARRAY_TASK_ID"

TAG="openend_${SPLIT}_half${HALF}of${HALVES}"
if [ "$LIMIT" != "0" ]; then TAG="${TAG}_n${LIMIT}"; fi
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
OUT="$WORK/results/openend/${TAG}.json"
GEN="$WORK/generations/${TAG}.json"

if [ ! -f "$PAIRS" ]; then
  echo "ERROR: no pairs at $PAIRS" >&2
  exit 1
fi
mkdir -p "$WORK/results/openend"
# 0700: this directory holds generations that can echo PHI report text.
mkdir -p "$WORK/generations" && chmod 700 "$WORK/generations"

echo "=== #269 open-ended grounding: split=$SPLIT half=$HALF/$HALVES max_new=$MAX_NEW ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Slice the pair file into this task's half. Written to the node's local scratch, not $WORK, and
# removed on exit: it is a copy of PHI-bearing pair records.
SLICE="$(mktemp /tmp/mimic_${SPLIT}_half${HALF}_XXXXXX.json)"
trap 'rm -f "$SLICE"' EXIT
python - "$PAIRS" "$SLICE" "$HALF" "$HALVES" "$LIMIT" <<'PY'
import json, sys
src, dst, half, halves, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
rows = json.loads(open(src).read())
if limit:
    rows = rows[:limit]
# Contiguous slice, so the two halves partition the cohort exactly with no case in both.
lo = (len(rows) * half) // halves
hi = (len(rows) * (half + 1)) // halves
part = rows[lo:hi]
open(dst, "w").write(json.dumps(part))
print(f"half {half}/{halves}: cases [{lo}, {hi}) = {len(part)} of {len(rows)}")
PY

COHORT_SHA="$(sha256sum "$PAIRS" | cut -d' ' -f1)"
echo "parent cohort sha256: $COHORT_SHA"

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_open_ended_grounding.py \
    --pairs "$SLICE" \
    --model "$MODEL" \
    --revision "$REVISION" \
    --max-new-tokens "$MAX_NEW" \
    --cohort-sha256 "$COHORT_SHA" \
    --slice "${HALF}of${HALVES}" \
    --generations-out "$GEN" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

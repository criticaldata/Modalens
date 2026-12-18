#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --job-name=mdl-cond-recache
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cond-recache_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/cond-recache_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-3

# EXP-M24 (#81 report-section ablation) + EXP-M25 (#82 blank-image sentinel).
# LANE B (@felipeocampoos). These are the data-condition manipulations: each needs its
# own forward pass, so they are the GPU work on the data side and run concurrently with
# @sebasmos's 12-cache-residuals array.
#
#   array 0 -> findings_only     (EXP-M24)
#   array 1 -> impression_only   (EXP-M24)
#   array 2 -> both_sections     (EXP-M24 reference arm)
#   array 3 -> blank_image       (EXP-M25 sentinel; report unchanged, image blanked)
#
# Run capped first (LIMIT=200) to get the comparison shape, then uncapped if it holds.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

CONDS=(findings_only impression_only both_sections blank_image)
COND=${CONDS[$SLURM_ARRAY_TASK_ID]}
SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-200}"
TAG="cond_${COND}_${SPLIT}_n${LIMIT}"

if is_done "$TAG"; then echo "$TAG done, skipping"; exit 0; fi

MANIFEST="$WORK/manifests/mimic_${SPLIT}_${COND}.csv"
PAIRS="$WORK/pairs/mimic_${SPLIT}_${COND}.json"

echo "=== build the $COND manifest variant ==="
if [ "$COND" = "blank_image" ]; then
  # EXP-M25: reuse the standard manifest; the blank-image Condition is applied at render
  # time (Condition.BLANK_IMAGE, shared with ProbMed #68 -- modalens.render.blank_image_for).
  cp "$WORK/manifests/mimic_${SPLIT}.csv" "$MANIFEST"
else
  # EXP-M24: rebuild the manifest with the report restricted to specific sections,
  # via build_manifest's own `sections` kwarg (no monkeypatching needed).
  python - "$SPLIT" "$COND" "$MANIFEST" <<'PY'
import sys
from modalens.datasets.mimic_cxr import build_manifest
split, cond, out = sys.argv[1], sys.argv[2], sys.argv[3]
SECTIONS = {
    "findings_only":   ("FINDINGS",),
    "impression_only": ("IMPRESSION",),
    "both_sections":   ("FINDINGS", "IMPRESSION"),
}[cond]
p = build_manifest("/orcd/pool/006/lceli_shared/data", out, split=split, sections=SECTIONS)
print(f"{cond}: wrote {p}")
PY
fi

echo "=== pairs for $COND ==="
python - "$MANIFEST" "$PAIRS" <<'PY'
import json, sys
from modalens.data import load_cases
from modalens.datasets.mimic_cxr import build_pairs_for_mimic_cxr, cacheable_pairs
cases = load_cases(sys.argv[1])
pairs, report = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=False)
# issue #131: only pairs with a real per-finding yes/no question are safe to cache --
# a question=None pair would silently fall back to the prose report as "the question".
cacheable = cacheable_pairs(pairs)
with open(sys.argv[2], "w") as fh:
    json.dump([p.__dict__ for p in cacheable], fh)
print(f"{len(cases)} cases -> {len(pairs)} pairs -> {len(cacheable)} cacheable "
      f"(same_patient={report.n_same_patient})")
PY

if [ "$COND" = "blank_image" ]; then
  echo "=== blank-image ablation (EXP-M25 #82): concordant vs blank-image answer agreement ==="
  python scripts/blank_image_ablation.py \
      --dataset mimic-cxr \
      --pairs "$PAIRS" \
      --out "$WORK/stores/mimic_${SPLIT}_${COND}_n${LIMIT}_summary.json" \
      --limit "$LIMIT" \
      2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"
else
  echo "=== cache condition=$COND split=$SPLIT limit=$LIMIT ==="
  modalens cache \
      --dataset mimic-cxr \
      --pairs "$PAIRS" \
      --out "$WORK/stores/mimic_${SPLIT}_${COND}_n${LIMIT}.npz" \
      --answers yes no \
      --read-layer 41 \
      --device-map auto \
      --limit "$LIMIT" \
      2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"
fi

mark_done "$TAG"
echo "DONE $(date)"

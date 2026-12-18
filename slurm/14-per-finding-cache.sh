#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=mdl-perfinding
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/perfinding_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/perfinding_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-13
#SBATCH --gres=gpu:h200:1

# EXP-M52 #162: cache one CheXpert finding per array task, asking EVERY case that same
# question. Array index -> finding, so 14 tasks cover the full label set for one split.
#
# Why this exists: the default path asks each case only about its own primary finding, so
# ~99% of answers are "yes" by construction and the image-ignoring class swamps everything
# (the 99/1 imbalance crippling the probe #93 and the steering direction #160). Asking a
# FIXED finding across all cases produces a genuinely mixed yes/no split, and removes the
# fixed-order tie-break confound in one move.
#
# Readout-only by default (NO_RESIDUALS=1): 14 findings x 7740 pairs x 2 conditions with
# residuals would be ~280 TB against a 1 TB quota. Readouts are ~KB/case. Set
# NO_RESIDUALS=0 ONLY for a small LIMIT when the probe needs real residuals.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

FINDINGS=(
  "Atelectasis" "Cardiomegaly" "Consolidation" "Edema"
  "Enlarged Cardiomediastinum" "Fracture" "Lung Lesion" "Lung Opacity"
  "Pleural Effusion" "Pleural Other" "Pneumonia" "Pneumothorax"
  "Support Devices" "No Finding"
)
FINDING="${FINDINGS[$SLURM_ARRAY_TASK_ID]}"
SLUG=$(echo "$FINDING" | tr ' ' '_' | tr '[:upper:]' '[:lower:]')

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-976}"
MODEL="${MODEL:-google/medgemma-27b-it}"

# REVISION and READ_LAYER are model-specific: a pinned commit is not valid across repos
# (HF 404s with RevisionNotFound), and the read layer must be inside the decoder's depth
# (4B has 34 layers, so 27B's 41 is out of bounds). Deriving them from MODEL means
# overriding MODEL alone is safe; overriding them explicitly still wins.
case "$MODEL" in
  google/medgemma-27b-it)
    DEFAULT_REVISION=2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f; DEFAULT_READ_LAYER=41
    MODEL_SLUG=27b ;;
  google/medgemma-4b-it)
    DEFAULT_REVISION=290cda5eeccbee130f987c4ad74a59ae6f196408; DEFAULT_READ_LAYER=22
    MODEL_SLUG=4b ;;
  google/gemma-3-27b-it)
    # base Gemma-3-27B, no medical finetuning: same architecture as MedGemma-27B
    # (62 layers), so read layer 41 matches. Isolates finetuning in the #88/#89 ablation.
    DEFAULT_REVISION=005ad3404e59d6023443cb575daa05336842228a; DEFAULT_READ_LAYER=41
    MODEL_SLUG=basegemma27b ;;
  *)
    DEFAULT_REVISION=main; DEFAULT_READ_LAYER=41
    MODEL_SLUG=$(echo "$MODEL" | tr '/' '_' | tr '[:upper:]' '[:lower:]')
    echo "WARNING: no pinned revision/read-layer known for $MODEL; using 'main' and layer 41." ;;
esac
REVISION="${REVISION:-$DEFAULT_REVISION}"
READ_LAYER="${READ_LAYER:-$DEFAULT_READ_LAYER}"
NO_RESIDUALS="${NO_RESIDUALS:-1}"
RESID_FLAG=""
RESID_TAG=""
[ "$NO_RESIDUALS" = "1" ] && RESID_FLAG="--no-residuals"
# A residual run writes the full 5376-dim residual stream, a readout run writes only the
# 2-dim answer logits, but both otherwise share the same (finding, split, n, model). They
# must NOT share a store name, or the residual run would overwrite (or skip on) the
# readout store the paper's numbers come from. Suffix residual runs so they are distinct.
[ "$NO_RESIDUALS" != "1" ] && RESID_TAG="_resid"

# TAG (store name + completion flag) MUST include the model: the manifest and pairs depend
# only on (split, finding) and are correctly shared across models, but the readout store is
# model-specific. Without the model slug, 27B and 4B at the same (split, limit) collide, and
# the second run silently skips on the first's is_done flag, or overwrites its store. That is
# exactly what happened with the matched-cell runs before this fix.
TAG="perfinding_${SLUG}_${SPLIT}_n${LIMIT}_${MODEL_SLUG}${RESID_TAG}"
if is_done "$TAG"; then echo "$TAG already cached, skipping"; exit 0; fi

MANIFEST="$WORK/manifests/mimic_${SPLIT}_${SLUG}.csv"
PAIRS="$WORK/pairs/mimic_${SPLIT}_${SLUG}.json"
OUT="$WORK/stores/${TAG}.npz"

echo "=== EXP-M52 #162: finding='$FINDING' split=$SPLIT limit=$LIMIT model=$MODEL ==="
date

# 1. manifest asking EVERY case about this one finding
if [ ! -f "$MANIFEST" ]; then
  python - "$SPLIT" "$FINDING" "$MANIFEST" <<'PY'
import sys
from modalens.datasets.mimic_cxr import build_manifest
split, finding, out = sys.argv[1], sys.argv[2], sys.argv[3]
p = build_manifest("/orcd/pool/006/lceli_shared/data", out, split=split, finding=finding)
print("manifest:", p)
PY
fi

# 2. pairs + the #131 cacheable filter, and report the yes/no balance this finding produces
#    (the balance IS a headline number for #162: it is what the primary-finding path hides)
python - "$MANIFEST" "$PAIRS" "$FINDING" <<'PY'
import json, os, sys
from collections import Counter
from modalens.data import load_cases
from modalens.datasets.mimic_cxr import build_pairs_for_mimic_cxr, cacheable_pairs
manifest, out, finding = sys.argv[1], sys.argv[2], sys.argv[3]
cases = load_cases(manifest)
# finding=finding: discordant_answer is the swapped image's label for THIS finding. Before
# 2026-12-09 the finding was not passed and the field was scored against each case's primary
# finding, so every per-finding pairs file carried the one-question file's value unchanged.
# An existing pairs file is never overwritten here: run outputs reference it by hash.
pairs, report = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=False, finding=finding)
cacheable = cacheable_pairs(pairs)
if os.path.exists(out):
    with open(out) as fh:
        stored = [r.get("discordant_answer") for r in json.load(fh)]
    fresh = [p.discordant_answer for p in cacheable]
    n_diff = sum(a != b for a, b in zip(stored, fresh)) if len(stored) == len(fresh) else None
    print(f"pairs file already exists, left untouched: {out}")
    print(f"  its discordant_answer differs from the asked-finding label on {n_diff} pairs "
          "(None: different pair count). The balance printed below is the asked-finding label; "
          "drivers relabel the stored file on load (scripts/asked_label.py).")
else:
    with open(out, "w") as fh:
        json.dump([p.__dict__ for p in cacheable], fh)
bal = Counter(p.answer for p in cacheable)
disc = Counter(p.discordant_answer for p in cacheable)
print(f"{finding}: {len(cases)} cases -> {len(cacheable)} cacheable pairs")
print(f"  concordant answer balance: {dict(bal)}")
print(f"  discordant answer balance: {dict(disc)}")
PY

# 3. cache
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
modalens cache \
    --dataset mimic-cxr \
    --pairs "$PAIRS" \
    --out "$OUT" \
    --answers yes no \
    --model "$MODEL" \
    --revision "$REVISION" \
    --read-layer "$READ_LAYER" \
    --device-map auto \
    --limit "$LIMIT" \
    ${RESID_FLAG} \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

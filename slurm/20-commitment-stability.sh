#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --job-name=mdl-commitstab
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/commitstab_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/commitstab_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# EXP-M50 #229: seed + subsample stability bands on the MIMIC commitment-layer headline.
# The last of the four cross-dataset parity checks (SLAKE #182, OmniMedVQA #195,
# ProbMed #223 all have one; MIMIC, the primary spine, did not).
#
# No --gres on purpose. This reads the cached readout-only stores, so it needs no model and
# no GPU, and running it on a CPU partition keeps the 6-GPU quota free for the residual,
# steering, and per-layer-sweep arrays.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/commitment_stability.py

SPLIT="${SPLIT:-test}"
THRESHOLD="${THRESHOLD:-0.05}"
METRIC="${METRIC:-tv}"
N_RESAMPLES="${N_RESAMPLES:-200}"
SEED="${SEED:-0}"

# No Finding is excluded: it is the null class, not a finding, same as the steering sweep.
# Colon-delimited because SLURM's own --export parser comma-splits values (see the #160
# results README, bug 1).
read -r -a FINDINGS <<< "$(echo "${FINDINGS:-atelectasis:cardiomegaly:consolidation:edema:enlarged_cardiomediastinum:fracture:lung_lesion:lung_opacity:pleural_effusion:pleural_other:pneumonia:pneumothorax:support_devices}" | tr ':' ' ')"

FINDING="${FINDINGS[$SLURM_ARRAY_TASK_ID]:-}"
if [ -z "$FINDING" ]; then
  echo "ERROR: array index $SLURM_ARRAY_TASK_ID past the end of FINDINGS (${#FINDINGS[@]} entries)" >&2
  exit 1
fi

TAG="commitstab_${FINDING}_${SPLIT}_${METRIC}_thr${THRESHOLD}_seed${SEED}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

# Readout-only store (no _resid suffix): the commitment layer is computed from the per-layer
# answer distributions alone, and the readout store is ~200x smaller than the residual one.
STORE="$WORK/stores/perfinding_${FINDING}_${SPLIT}_n3199_27b.npz"
OUT="$WORK/results/commitment-stability/${TAG}.json"

if [ ! -f "$STORE" ]; then
  echo "ERROR: store not found: $STORE" >&2
  exit 1
fi

echo "=== EXP-M50 #229: finding=$FINDING split=$SPLIT metric=$METRIC thr=$THRESHOLD ==="
date

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/commitment_stability.py \
  --store "$STORE" \
  --out "$OUT" \
  --threshold "$THRESHOLD" \
  --metric "$METRIC" \
  --n-resamples "$N_RESAMPLES" \
  --seed "$SEED"

date
mark_done "$TAG"
echo "=== done: $OUT ==="

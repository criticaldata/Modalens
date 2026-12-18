#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=mdl-onesplit
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/onesplit_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/onesplit_%j.err
#SBATCH --requeue

# Build the manifest + discordant pairs for ONE split (set SPLIT), so the smallest split
# (test) can unblock GPU caching without waiting for the full train split. Idempotent with
# the completion flags used by 10-mimic-manifest-and-pairs.sh -- if that job already built
# this split, this one skips instantly.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

SPLIT="${SPLIT:-test}"

if ! is_done "manifest_$SPLIT"; then
  echo "=== manifest: $SPLIT ==="
  python - "$SPLIT" <<'PY'
import sys
from modalens.datasets.mimic_cxr import build_manifest
split = sys.argv[1]
out = f"/orcd/pool/005/sebasmos/modalens-runs/manifests/mimic_{split}.csv"
print("wrote", build_manifest("/orcd/pool/006/lceli_shared/data", out, split=split))
PY
  mark_done "manifest_$SPLIT"
else
  echo "manifest $SPLIT already done"
fi

if ! is_done "pairs_$SPLIT"; then
  echo "=== pairs (DA-09 swap policy + #131 cacheable filter): $SPLIT ==="
  python - "$SPLIT" <<'PY'
import json, sys
from modalens.data import load_cases
from modalens.datasets.mimic_cxr import build_pairs_for_mimic_cxr, cacheable_pairs
split = sys.argv[1]
base = "/orcd/pool/005/sebasmos/modalens-runs"
cases = load_cases(f"{base}/manifests/mimic_{split}.csv")
pairs, report = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=False)
cacheable = cacheable_pairs(pairs)
out = f"{base}/pairs/mimic_{split}.json"
with open(out, "w") as fh:
    json.dump([p.__dict__ for p in cacheable], fh)
print(f"{split}: {len(cases)} cases -> {len(pairs)} pairs -> {len(cacheable)} cacheable "
      f"(same_patient={report.n_same_patient}, skipped={report.n_skipped}) -> {out}")
PY
  mark_done "pairs_$SPLIT"
else
  echo "pairs $SPLIT already done"
fi

echo "DONE $(date)"

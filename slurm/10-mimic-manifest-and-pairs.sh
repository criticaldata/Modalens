#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=mdl-mimic-pairs
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/mimic-pairs_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/mimic-pairs_%j.err
#SBATCH --requeue

# EXP-M00 (part): build the MIMIC-CXR manifest PER SPLIT and the discordant pairs.
# CPU only, no GPU needed. Runs the DA-07/08/09 stack (PRs #76/#77/#78).
#
# NOTE: we call build_manifest(split=...) DIRECTLY rather than `modalens ingest`,
# because the CLI never passes --split and would merge train/val/test into one pool
# with no split column (the non-blocking finding on PR #76). Per-split manifests keep
# the boundary intact for the probe train/test carve-out and GE-02 transfer.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

# Which splits this job builds.  Override to run them as separate jobs: `train` is by far
# the largest (~369k metadata rows, one report read per row) and nothing that consumes
# `test`/`val` should sit behind it on a job-level --dependency.
SPLITS="${SPLITS:-train val test}"

for SPLIT in $SPLITS; do
  if is_done "manifest_$SPLIT"; then echo "manifest $SPLIT done, skipping"; continue; fi
  echo "=== building MIMIC-CXR manifest: $SPLIT ==="
  python - "$SPLIT" <<'PY'
import sys
from modalens.datasets.mimic_cxr import build_manifest
split = sys.argv[1]
out = f"/orcd/pool/005/sebasmos/modalens-runs/manifests/mimic_{split}.csv"
p = build_manifest("/orcd/pool/006/lceli_shared/data", out, split=split)
print("wrote", p)
PY
  mark_done "manifest_$SPLIT"
done

for SPLIT in $SPLITS; do
  if is_done "pairs_$SPLIT"; then echo "pairs $SPLIT done, skipping"; continue; fi
  echo "=== building discordant pairs (MIMIC swap policy, DA-09): $SPLIT ==="
  python - "$SPLIT" <<'PY'
import json, sys
from modalens.data import load_cases
from modalens.datasets.mimic_cxr import build_pairs_for_mimic_cxr, cacheable_pairs
split = sys.argv[1]
base = "/orcd/pool/005/sebasmos/modalens-runs"
cases = load_cases(f"{base}/manifests/mimic_{split}.csv")
# same-study siblings excluded; prefers a different CheXpert profile (DA-09 #75)
pairs, report = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=False)
# issue #131 fix: only pairs with a real per-finding yes/no question are safe to cache.
# A case with no usable CheXpert label still served its purpose as a swap-image SOURCE
# for other cases inside build_pairs_for_mimic_cxr above; it must not itself be handed
# to `modalens cache`, or it silently renders the prose report as if it were a question.
cacheable = cacheable_pairs(pairs)
out = f"{base}/pairs/mimic_{split}.json"
with open(out, "w") as fh:
    json.dump([p.__dict__ for p in cacheable], fh)
print(f"{split}: {len(cases)} cases -> {len(pairs)} pairs -> {len(cacheable)} cacheable "
      f"(same_patient={report.n_same_patient}, skipped={report.n_skipped}) -> {out}")
PY
  mark_done "pairs_$SPLIT"
done

echo "DONE $(date)"

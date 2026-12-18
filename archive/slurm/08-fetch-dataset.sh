#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=mdl-fetch
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/fetch_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/fetch_%j.err
#SBATCH --requeue

# Fetch a HF dataset repo to local disk (CPU, no GPU wasted). Set REPO and DEST.
# Used to bring VALID-label cohorts (SLAKE, VQA-RAD, ProbMed) onto this ORCD node so the
# pipeline can run on data where the discordant swap actually changes the ground-truth
# answer, unlike the normal-only MIMIC subset (#170).

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env

REPO="${REPO:?set REPO, e.g. BoKelvin/SLAKE}"
DEST="${DEST:?set DEST}"
FLAG="fetch_$(echo "$REPO" | tr '/' '_')"
if is_done "$FLAG"; then echo "$REPO already fetched"; exit 0; fi

mkdir -p "$DEST"
echo "=== fetching $REPO -> $DEST ==="
date
python - "$REPO" "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
p = snapshot_download(repo, repo_type="dataset", local_dir=dest)
print("fetched to", p)
PY
du -sh "$DEST"
mark_done "$FLAG"
echo "DONE $(date)"

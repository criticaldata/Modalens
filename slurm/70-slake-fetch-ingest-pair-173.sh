#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=mdl-slake-fetch
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/slake_fetch_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/slake_fetch_%j.err
#SBATCH --exclude=node3401-c1

# #173 / #213: bring SLAKE onto ORCD and build the manifest and pairs the corrected steering
# driver needs. Raw data goes under the shared data root in a subdirectory named for the
# dataset (owner-authorised, public CC-BY-4.0 release BoKelvin/SLAKE); manifest and pairs go
# to $WORK like the MIMIC lane. CPU only.
set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
WT="${WT:-/orcd/scratch/orcd/011/sebasmos/modalens-wt/fix213}"
PY=/home/sebasmos/.conda/envs/modalens/bin/python
export PYTHONPATH="$WT"
export LD_LIBRARY_PATH=/home/sebasmos/.conda/envs/modalens/lib:${LD_LIBRARY_PATH:-}
DEST="${DEST:-$SHARED/slake}"
MANIFEST="$WORK/manifests/slake_full.csv"
PAIRS="$WORK/pairs/slake_full.json"
mkdir -p "$DEST" "$WORK/manifests" "$WORK/pairs"

echo "=== fetch BoKelvin/SLAKE -> $DEST ==="; date
$PY - "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("BoKelvin/SLAKE", repo_type="dataset", local_dir=sys.argv[1]))
PY
if [ ! -d "$DEST/imgs" ]; then
  echo "=== extracting imgs.zip ==="
  rm -rf "$DEST/_unzip" && mkdir -p "$DEST/_unzip"
  unzip -q -n "$DEST/imgs.zip" -d "$DEST/_unzip"
  if [ -d "$DEST/_unzip/imgs" ]; then
    mv "$DEST/_unzip/imgs" "$DEST/imgs"; rmdir "$DEST/_unzip" 2>/dev/null || true
  else
    mv "$DEST/_unzip" "$DEST/imgs"
  fi
fi
ls "$DEST" | head; echo "n image dirs: $(ls "$DEST/imgs" | wc -l)"

echo "=== ingest ==="
$PY -m modalens.cli ingest --dataset slake --raw "$DEST" --out "$MANIFEST"
echo "=== pair ==="
$PY -m modalens.cli pair --manifest "$MANIFEST" --out "$PAIRS" --seed 0 --no-random-fallback
$PY - "$PAIRS" <<'PY'
import collections, json, sys
p = json.load(open(sys.argv[1]))
print("pairs:", len(p), dict(collections.Counter(x["swap_source"] for x in p)),
      dict(collections.Counter(x["label"] for x in p)))
PY
sha256sum "$MANIFEST" "$PAIRS"
echo "DONE $(date)"

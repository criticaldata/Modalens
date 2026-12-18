#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --job-name=mdl-slake-steer
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/slake_steer_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/slake_steer_%j.err
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# #173 / #213: cache the SLAKE readout store on ORCD (all 62 residual layers, both
# conditions), then run the corrected DOM steering driver (out.logits readout) at L61 on
# the norm-relative grid the invalidated record used, and a second arm at the
# reconverged-only median, which a store finite at every layer now allows. h100, not h200
# (see 16-run-mimic-steering.sh); MedGemma-27B fits an H100 80GB.
set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
WT="${WT:-/orcd/scratch/orcd/011/sebasmos/modalens-wt/fix213}"
PY=/home/sebasmos/.conda/envs/modalens/bin/python
export PYTHONPATH="$WT"
export LD_LIBRARY_PATH=/home/sebasmos/.conda/envs/modalens/lib:${LD_LIBRARY_PATH:-}
PAIRS="$WORK/pairs/slake_full.json"
STORE="$WORK/stores/slake_full_27b.npz"
OUTDIR="$WORK/results/slake-steering/${SLURM_JOB_ID}"
mkdir -p "$WORK/stores" "$OUTDIR"
[ -f "$PAIRS" ] || { echo "missing $PAIRS; run 70-slake-fetch-ingest-pair-173.sh first"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date

if [ ! -f "$STORE" ]; then
  echo "=== cache: $PAIRS -> $STORE ==="
  $PY -m modalens.cli cache --dataset slake --pairs "$PAIRS" --out "$STORE" \
      --answers yes no --read-layer 41 --device-map auto \
      2>&1 | tee -a "$OUTDIR/cache.log"
fi
sha256sum "$STORE"

echo "=== steer L61, relative grid 5,10,20,40,80, corrected readout ==="
$PY "$WT/scripts/run_slake_steering.py" --store "$STORE" --pairs "$PAIRS" \
    --layer 61 --scales 5,10,20,40,80 --scales-relative --seed 0 --device cuda:0 \
    --out "$OUTDIR/L61-relative-hi/summary.json" 2>&1 | tee -a "$OUTDIR/steer_L61.log"

echo "=== steer reconverged-only median, relative grid ==="
$PY "$WT/scripts/run_slake_steering.py" --store "$STORE" --pairs "$PAIRS" \
    --layer -1 --layer-policy reconverged_median --scales 5,10,20,40,80 --scales-relative \
    --seed 0 --device cuda:0 \
    --out "$OUTDIR/reconverged-median-relative-hi/summary.json" \
    2>&1 | tee -a "$OUTDIR/steer_recon.log"
echo "DONE $(date)"

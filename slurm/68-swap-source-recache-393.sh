#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --job-name=mdl-swapsrc-393
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/swapsrc393_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/swapsrc393_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1,node1702

# PR #393 (EXP-M26 #83, small-N note on the EXP-M42 #97 pool): regenerate the readout cache of
# that pool and rerun scripts/run_mimic_swap_source_comparison.py on it.
#
# Why a GPU pass for a CPU analysis: the review asked for metrics/per_case.json and a
# decisiveness split, both of which need the readout store the August run read. That store
# (sha256 b4bcc287...) lives on the author's own project storage and is not group-readable,
# so the pool is rebuilt instead. It reproduces: build_manifest(limit=200, split=None) on
# main gives the manifest hash the #97 and #393 records carry byte for byte, and
# build_pairs_for_mimic_cxr(seed=0) the same 185 cacheable cases split 168 same_patient /
# 17 different_label (the pairing code is unchanged since 2026-08-01). The rebuilt manifest
# and pairs sit under $WORK; step 1 refuses to run on anything else.
#
# Logit lens, MedGemma-27B at the pinned revision, no residuals: the driver reads only the
# per-layer yes/no readouts. The model is pinned to cuda:0 rather than device_map=auto: the
# first attempt (job 22063283, node1702) loaded the 27B onto the CPU under auto, 0% GPU and
# 55 GB RSS, and crawled for 36 minutes where the August expm46-cache jobs took 3; a pinned
# map fails at load instead of silently offloading, and the pre-flight below refuses to
# start without a visible CUDA device. Output: $WORK/results/mimic-cxr/swap_source_393/{summary.json,
# per_case.json,inputs.sha256}; the committed record is bundled from those with
# scripts/make_run_bundle.py and supersedes 20260805T114606Z-...-21ede16-seed0.
#
#   sbatch slurm/68-swap-source-recache-393.sh
#   WT=/path/to/worktree sbatch slurm/68-swap-source-recache-393.sh

set -euo pipefail
WT="${WT:-/orcd/scratch/orcd/011/sebasmos/modalens-wt/fix393}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
trap_requeue
require_scripts scripts/run_mimic_swap_source_comparison.py modalens/render.py modalens/cli.py
python -c "import modalens; print('[68] modalens from', modalens.__file__)"

MANIFEST="$WORK/manifests/mimic_expm42_official_n200.csv"
PAIRS="$WORK/pairs/mimic_expm42_official_n200.json"
STORE="$WORK/stores/mimic_expm42_official_n200_27b_logitlens.npz"
OUTDIR="$WORK/results/mimic-cxr/swap_source_393"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
EXPECT_MANIFEST=56364354ce5035091f1d651e524892ec67c2163c61b0d1c8745733fd391ecf83
mkdir -p "$OUTDIR" "$WORK/logs"
echo "=== swap-source recache for PR #393, model=$MODEL revision=$REVISION ==="
date

# 1. the pool must be the #97 pool: manifest byte for byte, pairs 185 cases split 168/17
echo "$EXPECT_MANIFEST  $MANIFEST" | sha256sum -c -
python - "$PAIRS" <<'PY'
import json, sys
from collections import Counter
rows = json.load(open(sys.argv[1]))
tiers = Counter(r["swap_source"] for r in rows)
print(f"pairs: {len(rows)} cacheable, tiers={dict(tiers)}", flush=True)
assert len(rows) == 185 and tiers == {"same_patient": 168, "different_label": 17}, "not the #97 pool"
PY

# 2. cache (logit lens, no residuals)
if [ -f "$STORE" ] && is_done swapsrc393_cache; then
  echo "cache done, skipping"
else
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
  python -c "import torch, sys; ok = torch.cuda.is_available(); print('cuda visible:', ok, torch.cuda.device_count() if ok else 0); sys.exit(0 if ok else 1)"
  python -m modalens.cli cache \
      --dataset mimic-cxr \
      --pairs "$PAIRS" \
      --out "$STORE" \
      --answers yes no \
      --model "$MODEL" \
      --revision "$REVISION" \
      --device-map cuda:0 \
      --no-residuals
  mark_done swapsrc393_cache
fi

# 3. the CPU driver, per-case audit table beside the summary, and the input hashes
python scripts/run_mimic_swap_source_comparison.py \
    --pairs "$PAIRS" --store "$STORE" --out "$OUTDIR/summary.json"
sha256sum "$MANIFEST" "$PAIRS" "$STORE" > "$OUTDIR/inputs.sha256"
cat "$OUTDIR/inputs.sha256"
echo "DONE $(date)"

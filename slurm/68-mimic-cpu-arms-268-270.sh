#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --job-name=mdl-480-cpu-arms
#SBATCH --array=0-1
#SBATCH --exclude=node3401-c1
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/arms480_%A_%a.out

# #480: the two MIMIC control-matrix arms that ran on a login node on 2026-08-03 with no job,
# no log and no recoverable commit: #268 grounded-case mining (stage 1) and #270 clinical
# consequence by actionability tier. Both are CPU-only reads of cached readouts, so they run on
# mit_normal, never a GPU partition. This launcher exists so each arm has a committed caller,
# a SLURM window for sacct, and a log that names the tree it ran from, which is what the
# 2026-08-03 runs lacked. Task 0 is #268, task 1 is #270.
#
# Submit from a worktree:  MODALENS_REPO=<worktree> sbatch slurm/68-mimic-cpu-arms-268-270.sh
# The surviving 2026-08-03 outputs under $WORK/results/mine and $WORK/results/tiers are never
# overwritten; this writes beside them so the two can be compared byte for byte.

set -euo pipefail

REPO=${MODALENS_REPO:-/orcd/pool/005/sebasmos/code/MODALENS}
WORK=/orcd/pool/005/sebasmos/modalens-runs
STORES=$WORK/stores
PAIRS=$WORK/pairs

module load miniforge/24.3.0-0
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
source activate modalens
# The compute-node libstdc++ is older than the env's, so the env's lib must come first.
export LD_LIBRARY_PATH="${CONDA_PREFIX:-/home/sebasmos/.conda/envs/modalens}/lib:${LD_LIBRARY_PATH:-}"
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

echo "[68] job ${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-none} node $(hostname) start $(date -u +%FT%TZ)"
echo "[68] repo $REPO HEAD $(git rev-parse HEAD) branch $(git rev-parse --abbrev-ref HEAD) dirty_paths $(git status --porcelain | wc -l)"
echo "[68] python $(command -v python) $(python -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)')"

case "${SLURM_ARRAY_TASK_ID:-0}" in
  0)
    # EXP-M62 #268 stage 1: mine the 14 cached train stores; the cohort pair file carries
    # dicom ids and stays in $WORK, only the aggregate summary is committed.
    OUT=$WORK/results/mine480
    mkdir -p "$OUT"
    python scripts/build_grounded_cohort.py \
      --stores "$STORES"/perfinding_*_train_n12000_27b.npz \
      --pairs-dir "$PAIRS" \
      --test-pairs "$PAIRS/mimic_test.json" \
      --out-pairs "$PAIRS/mimic_grounded_cohort_480.json" \
      --out-summary "$OUT/stage1_summary.json" \
      --match-ratio 1.0 --seed 0
    sha256sum "$STORES"/perfinding_*_train_n12000_27b.npz "$PAIRS"/mimic_train_*.json \
      "$PAIRS/mimic_test.json" > "$OUT/inputs.sha256"
    sha256sum "$PAIRS/mimic_grounded_cohort_480.json" "$PAIRS/mimic_grounded_cohort_480.arms.json" \
      > "$OUT/outputs_kept_in_work.sha256"
    ;;
  1)
    # EXP-M64 #270: condition_accuracy per finding and per pre-registered tier over the cached
    # test readouts. n_boot 2000 matches the 2026-08-03 run so the two are comparable.
    OUT=$WORK/results/tiers480
    mkdir -p "$OUT"
    python scripts/run_condition_accuracy_tiers.py \
      --stores-dir "$STORES" --pairs-dir "$PAIRS" \
      --split test --model-slug 27b \
      --out "$OUT/condacc_tiers_test_27b.json" \
      --n-boot 2000 --seed 0
    # Hash exactly the stores the driver reports having read, plus the 14 pair files.
    python - "$OUT/condacc_tiers_test_27b.json" "$STORES" "$PAIRS" > "$OUT/inputs.list" <<'EOF'
import json, sys
summary, stores, pairs = sys.argv[1], sys.argv[2], sys.argv[3]
for row in json.load(open(summary))["per_finding"]:
    if row.get("status") == "ok":
        print(f"{stores}/{row['store']}")
        print(f"{pairs}/mimic_test_{row['finding']}.json")
EOF
    xargs -a "$OUT/inputs.list" sha256sum > "$OUT/inputs.sha256"
    rm "$OUT/inputs.list"
    ;;
  *)
    echo "unknown array task ${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
    ;;
esac
echo "[68] done $(date -u +%FT%TZ)"

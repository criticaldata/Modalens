#!/bin/bash
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=mdl-rv5-cpu
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/rv5/logs/rv5_%j.out

# RV5 referee-response re-analyses: CPU-only reads of saved per-trial outputs, no GPU, no model.
# One sub-command of scripts/run_rv5_cpu_reanalyses.py per job (each fits mit_quicktest).
#
# Submit from a worktree:
#   MODALENS_REPO=<worktree> sbatch --export=ALL,RV5_CMD="anchoring --write-record" slurm/112-rv5-cpu-reanalyses.sh
# RV5_CMD is the sub-command and its flags, for example "vqa --dataset slake --write-record".

set -euo pipefail

REPO=${MODALENS_REPO:-/orcd/pool/005/sebasmos/code/MODALENS}
RV5_CMD=${RV5_CMD:?set RV5_CMD to a sub-command of scripts/run_rv5_cpu_reanalyses.py}

module load miniforge/24.3.0-0
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
source activate modalens
# The compute-node libstdc++ is older than the env's, so the env's lib must come first.
export LD_LIBRARY_PATH="${CONDA_PREFIX:-/home/sebasmos/.conda/envs/modalens}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

echo "[112] job ${SLURM_JOB_ID:-none} node $(hostname) start $(date -u +%FT%TZ)"
echo "[112] repo $REPO HEAD $(git rev-parse HEAD) branch $(git rev-parse --abbrev-ref HEAD) dirty_paths $(git status --porcelain | wc -l)"
echo "[112] python $(command -v python) $(python -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)')"
echo "[112] command: $RV5_CMD"

# shellcheck disable=SC2086
python scripts/run_rv5_cpu_reanalyses.py $RV5_CMD
echo "[112] done $(date -u +%FT%TZ)"

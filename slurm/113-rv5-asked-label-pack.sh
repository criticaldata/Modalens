#!/bin/bash
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=mdl-rv5-pack
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs/rv5/logs/pack_%j.out

# Asked-finding-label pack: CPU-only reads of saved per-trial outputs, no GPU, no model.
# One sub-command of scripts/run_rv5_asked_label_pack.py per job (each fits mit_quicktest).
#
# Submit from a worktree:
#   MODALENS_REPO=<worktree> sbatch --export=ALL,RV5_CMD="utility --write-record" slurm/113-rv5-asked-label-pack.sh
# RV5_CMD is the sub-command and its flags, for example "arms13 --write-record".

set -euo pipefail

REPO=${MODALENS_REPO:-/orcd/pool/005/sebasmos/code/MODALENS}
RV5_CMD=${RV5_CMD:?set RV5_CMD to a sub-command of scripts/run_rv5_asked_label_pack.py}

module load miniforge/24.3.0-0
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
source activate modalens
# The compute-node libstdc++ is older than the env's, so the env's lib must come first.
export LD_LIBRARY_PATH="${CONDA_PREFIX:-/home/sebasmos/.conda/envs/modalens}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

echo "[113] job ${SLURM_JOB_ID:-none} node $(hostname) start $(date -u +%FT%TZ)"
echo "[113] repo $REPO HEAD $(git rev-parse HEAD) branch $(git rev-parse --abbrev-ref HEAD) dirty_paths $(git status --porcelain | wc -l)"
echo "[113] python $(command -v python) $(python -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)')"
echo "[113] command: $RV5_CMD"

# shellcheck disable=SC2086
python scripts/run_rv5_asked_label_pack.py $RV5_CMD
echo "[113] done $(date -u +%FT%TZ)"

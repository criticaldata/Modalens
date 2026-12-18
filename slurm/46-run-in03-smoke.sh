#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH --job-name=mdl-in03-smoke
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/in03_smoke_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/in03_smoke_%j.err
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1

# IN-03 #54: `modalens run --config configs/in03_smoke.yaml`, the whole pair -> cache ->
# probe -> eval chain from ONE command, on a small real 8-case MIMIC-CXR subset -- this
# issue's own DoD ("a full run reproduces end-to-end from one command on a small real
# subset"). The pair stage already ran directly (CPU, no GPU needed, confirmed working);
# this job proves cache (needs the real 27B model) through eval in one call, then a second
# invocation with the SAME config proves resume (every stage should report resumed=true and
# do no new work).

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
require_scripts modalens/runner.py modalens/cli.py configs/in03_smoke.yaml

TAG="in03_smoke"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

echo "=== IN-03 #54: modalens run --config configs/in03_smoke.yaml (first pass) ==="
date
modalens run --config configs/in03_smoke.yaml \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

echo ""
echo "=== IN-03 #54: second pass, SAME config, proving resume ==="
modalens run --config configs/in03_smoke.yaml \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}_resume.log"

mark_done "$TAG"
echo "DONE $(date)"

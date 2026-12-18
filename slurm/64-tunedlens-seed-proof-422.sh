#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --job-name=mdl-422-seedproof
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-422/slurm/logs/seed422_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-422/slurm/logs/seed422_%j.err
#SBATCH --gres=gpu:h200:1

# #422 proof on real hardware: --seed now changes the result, and --legacy-order still does not.
#
# #404 established the negative on five full training runs. This establishes the positive with
# three short ones on the same corpus and hyperparameters, which is all the claim needs:
#   seed 0, seeded order
#   seed 1, seeded order      -> must differ from seed 0
#   seed 1, --legacy-order    -> must be bit-identical to a legacy seed-0 run
# The last arm is the one that matters for trust: it proves the escape hatch really reproduces
# the pre-fix behaviour, so every lens already reported stays regenerable.

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS-422
WORK=/orcd/pool/005/sebasmos/modalens-runs

module load miniforge/24.3.0-0
module load cuda/12.9.1
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
export HF_HOME=/home/sebasmos/orcd/pool/.huggingface
export TRANSFORMERS_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
source activate modalens
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
BASE="$WORK/lens/422-seed-proof"
mkdir -p "$REPO/slurm/logs" "$BASE"

echo "commit: $(git -C "$REPO" rev-parse HEAD)"
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run_arm () {   # name, seed, extra flags
  local NAME="$1" SEED="$2"; shift 2
  echo "=== arm $NAME (seed $SEED $*) ==="
  python scripts/train_medgemma_tuned_lens.py \
      --model google/medgemma-27b-it \
      --revision 2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f \
      --dataset Salesforce/wikitext --dataset-config wikitext-103-raw-v1 \
      --seq-len 256 --batch-size 1 --num-steps 60 --lr 1e-3 --weight-decay 1e-3 \
      --train-limit 2000 --val-limit 64 --checkpoint-every 60 \
      --seed "$SEED" "$@" \
      --out "$BASE/$NAME" \
      2>&1 | tee -a "$WORK/logs/seed422_${SLURM_JOB_ID}.log"
}

run_arm seeded-s0 0
run_arm seeded-s1 1
run_arm legacy-s0 0 --legacy-order
run_arm legacy-s1 1 --legacy-order

python3 scripts/check_seed_effect_422.py --base "$BASE" \
    --out "$REPO/results/gl03/422-seed-proof/summary.json" \
    2>&1 | tee -a "$WORK/logs/seed422_${SLURM_JOB_ID}.log"

echo "DONE $(date)"

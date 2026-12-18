#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=mdl-vqarad-cm
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/vqarad_cm_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/vqarad_cm_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h200:1
#SBATCH --array=0-9

# EXP-V30 #277: VQA-RAD replication of the MIMIC control matrix (#264-#273).
#
# n is a HARD CEILING here: arm zero (#268, vqarad_pool_mining.py) showed the leakage-safe pool tops
# out at 66 cases (52 cached), so every arm's table cell carries a CI and states the ceiling. At the
# measured 0.75 s/pair on 27B, each arm is minutes -- pool expansion was the only expensive row and
# it is off the table. Assemble the table afterwards with scripts/vqarad_control_matrix.py.
#
# h200 on mit_normal_gpu, h100 on mit_preemptable; never a bare gpu:1 (l40s 48GB OOMs the 27B).
# mit_normal_gpu has a 6h hard wall and can lose in-flight work on TIMEOUT (the done flag only guards
# preemption), so keep each task short here. Use --array=0-9%2 for the 2-GPU cap, %6 across both parts.

set -euo pipefail
REPO="${REPO:-/orcd/pool/005/sebasmos/code/MODALENS}"
source "$REPO/slurm/lib-common.sh"
setup_env
trap_requeue

ARM="${SLURM_ARRAY_TASK_ID:-0}"
echo "=== #277 VQA-RAD control matrix, arm $ARM ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

case "$ARM" in
  4)  python "$REPO/scripts/vqarad_pool_mining.py" ;;         # #268 grounded-case mining (done)
  7)  python "$REPO/scripts/vqarad_aurc.py" ;;                # #271 abstention / AURC (done)
  6)  echo "#270 clinical consequence: per-category accuracy, assembled in vqarad_control_matrix.py" ;;
  9)  echo "#273 frozen replication: BLOCKED by the #268 pool ceiling (66); replicates nothing at this n" ;;
  0)  RUN=vqarad_steering_poscontrol.py ;;                    # #264 steering positive control
  1)  RUN=vqarad_report_swap.py ;;                            # #265 report-swap symmetry
  2)  RUN=vqarad_modality_ablation.py ;;                      # #266 modality ablation
  3)  RUN=vqarad_attention_knockout.py ;;                     # #267 attention knockout
  5)  RUN=vqarad_open_ended.py ;;                             # #269 open-ended generation
  8)  RUN=vqarad_corruption.py ;;                             # #272 corruption dose-response
  *)  echo "unknown arm $ARM"; exit 2 ;;
esac

if [ -n "${RUN:-}" ]; then
  if [ -f "$REPO/scripts/$RUN" ]; then
    python "$REPO/scripts/$RUN"
  else
    echo "arm $ARM driver $RUN not implemented yet (#277)"; exit 1
  fi
fi
echo "DONE $(date)"

#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdl-tmplrobust
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/tmplrobust_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/tmplrobust_%A_%a.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=0-3
#SBATCH --gres=gpu:h100:1

# h100 on mit_preemptable (h200 is contended there and pends). Never a bare gpu:1: l40s is 48GB
# and OOMs the 27B.

# EXP-M53 #163: prompt-template robustness of the MIMIC Report/Question format.
#
# Every MIMIC number in this project flows through one hardcoded rendering (#131/#134). This
# re-caches a fixed 300-case subsample under four container templates (baseline, question_first,
# explicit_instruction, untrusted_report) and reports the flip rate + commitment layer per
# variant, so a template effect and a sampling effect never become indistinguishable (the issue's
# own caveat: one thing at a time, pairs and seed held fixed across every task).
#
# One template per array task, 4 tasks. Each task runs BOTH the concordant and discordant forward
# pass per case (the flip-rate measurement this issue actually needs, not corruption-style
# change-vs-native), so ~1.5 s/case at the measured h100 throughput, ~7.5 min per template at
# n=300.
#
# Deliberately NOT sweeping the question's own phrasing (paraphrase variant) -- that axis already
# belongs to EXP-M42 #97's question_for_finding(template=...), and #163's own text asks to
# coordinate with #97 rather than duplicate it.
#
# Throttled to %4 by default: mit_preemptable allows 4 concurrent GPUs and mit_normal_gpu's 2 are
# held for other work.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/run_prompt_template_robustness.py modalens/render.py modalens/trajectory.py

TEMPLATE_LIST=(baseline question_first explicit_instruction untrusted_report)
TEMPLATE="${TEMPLATE_LIST[$SLURM_ARRAY_TASK_ID]:-}"
if [ -z "$TEMPLATE" ]; then
  echo "ERROR: array index $SLURM_ARRAY_TASK_ID past the end of TEMPLATE_LIST (${#TEMPLATE_LIST[@]})" >&2
  exit 1
fi

SPLIT="${SPLIT:-test}"
LIMIT="${LIMIT:-300}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
THRESHOLD="${THRESHOLD:-0.05}"
SEED="${SEED:-0}"

TAG="tmplrobust_${TEMPLATE}_${SPLIT}_n${LIMIT}_seed${SEED}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

PAIRS="$WORK/pairs/mimic_${SPLIT}.json"
OUT="$WORK/results/tmplrobust/${TAG}.json"

if [ ! -f "$PAIRS" ]; then
  echo "ERROR: no pairs at $PAIRS" >&2
  exit 1
fi
mkdir -p "$WORK/results/tmplrobust"

echo "=== #163 prompt-template robustness: template=$TEMPLATE split=$SPLIT limit=$LIMIT seed=$SEED ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_prompt_template_robustness.py \
    --pairs "$PAIRS" \
    --template "$TEMPLATE" \
    --answers yes no \
    --model "$MODEL" \
    --revision "$REVISION" \
    --threshold "$THRESHOLD" \
    --limit "$LIMIT" \
    --seed "$SEED" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

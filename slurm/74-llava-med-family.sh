#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --job-name=mdl-llavamed
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/llavamed_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/llavamed_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# Seventh external review, generalization: is the MIMIC report-anchoring effect a property of the
# Gemma lineage, or shared? Two arms, both the four cells of slurm/68-second-family-instr.sh with
# the same instruction, the same 8-token greedy generation, the same pairs file, seed and readouts:
#
#   ARM=llava   llava-hf/llava-v1.6-mistral-7b-hf, a THIRD family (LLaVA-NeXT on Mistral-7B),
#               built with the checkpoint's own LlavaNextProcessor (--arch llava_next)
#   ARM=qwen27  Qwen/Qwen3.5-27B, a scale check inside the second family, same driver path as 9B
#
# Stages, each behind a done flag so a preempted or requeued job fast-forwards:
#   smoke     all four cells on LIMIT_SMOKE cases (default 5), aborts on any error or if a cell
#             has no scoreable generation
#   cell x4   report_concordant, report_discordant, noreport_concordant, noreport_discordant
#   summary   flip rates under both readouts with the patient-clustered bootstrap, then the run
#             record under $WT/results/mimic-cxr/<run_id>/ (committed from the worktree after)
#
# Runs from the exp/llava-med-family worktree (WT), not the shared tree. Added for the LLaVA-Med
# domain-tuned baseline (ARM=llavamed); the llava and qwen27 arms are kept as in 72 for reference.
#
#   ARM=llava  sbatch slurm/74-llava-med-family.sh
#   ARM=qwen27 sbatch slurm/74-llava-med-family.sh
#   ARM=llava LIMIT=5 sbatch slurm/74-llava-med-family.sh   # smoke only, separate out dir

set -euo pipefail
WT="${WT:-/orcd/scratch/orcd/011/sebasmos/modalens-wt/llavamed}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_second_family.py scripts/runrecord.py modalens/render.py
python -c "import modalens, sys; print('[72] modalens from', modalens.__file__)"

ARM="${ARM:-llavamed}"
case "$ARM" in
  llava)
    MODEL="llava-hf/llava-v1.6-mistral-7b-hf"
    REVISION="2424fdd47412fccc66d91719126b420e9fbd7065"
    ARCH="llava_next"
    MODEL_SLUG="llava16-mistral7b-instr"
    RUN_SLUG="third-family-llava16-mistral7b-instr"
    TASK="Third model family for the seventh external review's generalization question: the \
MIMIC-CXR one-question image-swap audit re-run on llava-v1.6-mistral-7b-hf (LLaVA-NeXT on \
Mistral-7B), a lineage that is neither Gemma nor Qwen. The same four report-present/absent x \
concordant/discordant cells, every question followed by 'Answer with exactly Yes or No.', with 8 \
tokens generated greedily per case and parsed as yes/no next to the first-position family \
readout, so the paper can say whether report anchoring belongs to the Gemma lineage or is shared \
across families. Reports format compliance, yes rate, agreement of the generated answer with the \
family readout, flip rates under both readouts and the paired report-absent minus report-present \
difference under both."
    EXTRA_LIM=(
      "Each family is run with its own processor at its own default visual resolution (2544 \
anyres image tokens here against ~750 for the Qwen arms and MedGemma's 896x896 area), so what is \
comparable across families is the report-presence contrast within each model, not absolute \
accuracies between them."
    )
    ;;
  qwen27)
    MODEL="Qwen/Qwen3.5-27B"
    REVISION="b7ca741b86de18df552fd2cc952861e04621a4bd"
    ARCH="qwen3vl"
    MODEL_SLUG="qwen35-27b-instr"
    RUN_SLUG="second-family-qwen35-27b-instr"
    TASK="Scale check inside the second model family for the seventh external review: the \
MIMIC-CXR one-question image-swap audit re-run on Qwen3.5-27B, the same four \
report-present/absent x concordant/discordant cells, every question followed by 'Answer with \
exactly Yes or No.', with 8 tokens generated greedily per case and parsed as yes/no next to the \
first-position family readout, so the report-presence effect measured at 9B can be read at 27B \
with the pairs file, prompts, readouts and bootstrap held fixed. Reports format compliance, yes \
rate, agreement of the generated answer with the family readout, flip rates under both readouts \
and the paired report-absent minus report-present difference under both."
    EXTRA_LIM=(
      "Only the model size changes relative to the instructed Qwen3.5-9B record \
20260905T190446Z-mimic-cxr-second-family-qwen35-9b-instr-d365edfc-seed0: same driver, chat \
template, max_pixels, answer families, pairs file, bootstrap seed and draw count. It is a scale \
point inside one family, not an independent family."
    )
    ;;
  llavamed)
    MODEL="/orcd/pool/005/sebasmos/modalens-runs/hf-converted/llava-med-v1.5-mistral-7b-hf"
    REVISION="91bb16c122001ddc9cf1fd36ce1dae09448943a2"
    ARCH="llava_med"
    MODEL_SLUG="llava-med-v15-mistral7b-instr"
    RUN_SLUG="llava-med-v15-mistral7b-instr"
    TASK="Domain-tuned baseline for the ICLR pre-submission feedback: the MIMIC-CXR one-question \
image-swap audit re-run on LLaVA-Med v1.5 (microsoft/llava-med-v1.5-mistral-7b, a biomedical \
instruction-tuned LLaVA on Mistral-7B-Instruct-v0.2), so the paper can say whether medical \
instruction tuning mitigates report anchoring. The same four report-present/absent x \
concordant/discordant cells, every question followed by 'Answer with exactly Yes or No.', with 8 \
tokens generated greedily per case and parsed as yes/no next to the first-position family readout. \
Reports format compliance, yes rate, agreement of the generated answer with the family readout, \
flip rates under both readouts and the paired report-absent minus report-present difference."
    EXTRA_LIM=(
      "The published checkpoint (LlavaMistralForCausalLM, original LLaVA codebase) was converted once to \
the transformers Llava layout by scripts/convert_llava_med_to_hf.py from hub revision \
91bb16c122001ddc9cf1fd36ce1dae09448943a2: key rename, the <image> token (id 32000), embedding and \
lm_head rows extended 32000 to 32064, tokenizer taken from llava-hf/llava-v1.6-mistral-7b-hf whose \
SentencePiece model is byte-identical to the checkpoint's. All language, projector and vision weights \
are the checkpoint's own. Images are padded to a square with the CLIP mean colour, the checkpoint's \
image_aspect_ratio, then processed at 336x336 (576 image tokens), so what is comparable across \
families is the report-presence contrast within each model, not absolute accuracies between them."
    )
    ;;
  *) echo "ERROR: ARM must be llavamed, llava or qwen27, got '$ARM'" >&2; exit 1 ;;
esac

MAX_PIXELS="${MAX_PIXELS:-802816}"   # qwen3vl only, ignored by --arch llava_next
GENERATE="${GENERATE:-8}"
PAIRS="$WORK/pairs/mimic_test.json"
LIMIT="${LIMIT:-0}"
LIMIT_SMOKE="${LIMIT_SMOKE:-5}"
OUTDIR="$WORK/second-family/$MODEL_SLUG"
SUFFIX=""
if [ "$LIMIT" != "0" ]; then SUFFIX="_n${LIMIT}"; OUTDIR="$OUTDIR/smoke${SUFFIX}"; fi
mkdir -p "$OUTDIR" "$WORK/logs"
[ -f "$PAIRS" ] || { echo "ERROR: missing $PAIRS" >&2; exit 1; }

trap 'echo "[$(date)] preemption/time-limit signal, requeueing $SLURM_JOB_ID"; \
      scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1

HEAD_SHA=$(git -C "$WT" rev-parse HEAD)
GPU_LINE=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)
echo "=== generalization families: arm=$ARM model=$MODEL rev=$REVISION arch=$ARCH generate=$GENERATE limit=$LIMIT out=$OUTDIR ==="
date; echo "node $(hostname) gpu $GPU_LINE HEAD $HEAD_SHA"
JOB_START_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)

run_cells() {  # $1 = out dir, $2 = limit (0 = all), $3.. = cells
  local out="$1" lim="$2"; shift 2
  local lim_arg=(); if [ "$lim" != "0" ]; then lim_arg=(--limit "$lim"); fi
  python scripts/run_second_family.py run \
      --pairs "$PAIRS" --out-dir "$out" --cells "$@" \
      --model "$MODEL" --revision "$REVISION" --arch "$ARCH" --max-pixels "$MAX_PIXELS" \
      --answer-instruction --generate "$GENERATE" "${lim_arg[@]}" \
      > >(tee -a "$WORK/logs/genfam_${MODEL_SLUG}${SUFFIX}_${SLURM_JOB_ID:-nojob}.log") 2>&1 &
  # background + wait so the USR1 trap can fire while python runs (see 68-second-family-instr.sh)
  local pid=$!
  wait "$pid"
}

check_smoke() {  # $1 = smoke out dir: every cell must have text and at least one scoreable answer
  python - "$1" <<'PY'
import json, sys
from pathlib import Path
bad = 0
for f in sorted(Path(sys.argv[1]).glob("cell_*.json")):
    c = json.loads(f.read_text()); g = c["generation"]
    empty = sum(1 for r in c["per_case"] if not r.get("gen_text", "").strip())
    print(f"smoke {c['cell']}: compliance={g['format_compliance']:.2f} "
          f"agree={g['agreement_generated_vs_family_all']:.2f} empty_text={empty} "
          f"texts={[r['gen_text'] for r in c['per_case']]}")
    if g["n_scoreable"] == 0 or empty == len(c["per_case"]):
        bad += 1
if bad:
    print(f"ERROR: {bad} smoke cell(s) have no scoreable generation", file=sys.stderr); sys.exit(1)
PY
}

CELLS=(report_concordant report_discordant noreport_concordant noreport_discordant)

if [ "$LIMIT" != "0" ]; then
  TAG="genfam_${MODEL_SLUG}_smoke${SUFFIX}"
  if is_done "$TAG"; then echo "$TAG done"; else run_cells "$OUTDIR" "$LIMIT" "${CELLS[@]}"; check_smoke "$OUTDIR"; mark_done "$TAG"; fi
  echo "SMOKE DONE $(date)"; exit 0
fi

# in-job smoke first: a driver bug costs five cases, not a GPU slot
TAG="genfam_${MODEL_SLUG}_smoke_n${LIMIT_SMOKE}"
if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; else
  run_cells "$OUTDIR/smoke_n${LIMIT_SMOKE}" "$LIMIT_SMOKE" "${CELLS[@]}"
  check_smoke "$OUTDIR/smoke_n${LIMIT_SMOKE}"
  mark_done "$TAG"; echo "[$(date)] $TAG DONE"
fi

for CELL in "${CELLS[@]}"; do
  TAG="genfam_${MODEL_SLUG}_${CELL}_test"
  if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; continue; fi
  run_cells "$OUTDIR" 0 "$CELL"
  [ -f "$OUTDIR/cell_${CELL}.json" ] || { echo "ERROR: no output for $CELL" >&2; exit 1; }
  mark_done "$TAG"; echo "[$(date)] $TAG DONE"
done

TAG="genfam_${MODEL_SLUG}_summary_test"
if is_done "$TAG"; then echo "[$(date)] $TAG done, skipping"; else
  python scripts/run_second_family.py summarize --out-dir "$OUTDIR" --n-boot 2000 --seed 0
  ENV_TXT="$OUTDIR/environment.txt"
  {
    echo "# Captured from inside the job, $(date -u +%Y-%m-%d)."
    echo "scheduler: SLURM job ${SLURM_JOB_ID:-nojob}, restarts ${SLURM_RESTART_COUNT:-0}"
    echo "partition: ${SLURM_JOB_PARTITION:-?}   gres: gpu:h100:1   mem: 100G   time: 04:00:00"
    echo "gpu: $GPU_LINE"
    echo "node: $(hostname)"
    echo "window: $JOB_START_UTC to $(date -u +%Y-%m-%dT%H:%M:%SZ) (this job; per-cell windows in the cell JSONs)"
    echo "repo HEAD at run time: $HEAD_SHA (worktree $WT, branch exp/llava-med-family)"
    echo "launcher: slurm/74-llava-med-family.sh (ARM=$ARM)"
    echo "driver flags: --arch $ARCH --answer-instruction --generate $GENERATE --max-pixels $MAX_PIXELS"
    echo "model cache: $HF_HOME/hub/models--${MODEL//\//--}/snapshots/$REVISION"
    python -c "import torch, transformers, importlib; print('python', __import__('sys').version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__, 'fla', importlib.util.find_spec('fla') is not None, 'torchvision', importlib.util.find_spec('torchvision') is not None)"
  } > "$ENV_TXT"
  python scripts/run_second_family.py record --out-dir "$OUTDIR" --environment "$ENV_TXT" \
      --git-commit "$HEAD_SHA" --run-slug "$RUN_SLUG" \
      --hardware "1x $GPU_LINE, ${SLURM_JOB_PARTITION:-mit_preemptable}, $(hostname)" \
      --command "ARM=$ARM sbatch slurm/74-llava-med-family.sh" \
      --task "$TASK" \
      --limitation "The instruction 'Answer with exactly Yes or No.' appended to every question is the only prompt change from the un-instructed arms; the pairs file, cell definitions, readouts, bootstrap seed and draw count are those of the instructed Qwen3.5-9B record." \
      --limitation "${EXTRA_LIM[0]}" \
      --limitation "SLURM job ${SLURM_JOB_ID:-nojob} on ${SLURM_JOB_PARTITION:-mit_preemptable}, ${SLURM_RESTART_COUNT:-0} requeue(s); the per-cell windows in the cell JSONs are the authoritative timings and the hardware line names the node of the attempt that wrote the record."
  mark_done "$TAG"; echo "[$(date)] $TAG DONE"
fi

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "ALL DONE $(date)"

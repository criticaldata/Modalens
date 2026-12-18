#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --job-name=mdl-chexagent
#SBATCH --output=/orcd/pool/005/sebasmos/modalens-runs/logs/chexagent_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/modalens-runs/logs/chexagent_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=node3401-c1

# Domain-tuned baseline for the ICLR 2027 feedback: is report anchoring mitigated by chest-X-ray
# instruction tuning? One arm, the same four cells, instruction, 8-token greedy generation, pairs
# file, seed and readouts as slurm/72-generalization-families.sh:
#
#   ARM=chexagent  StanfordAIMI/CheXagent-2-3b (phi-2 backbone, XraySigLIP tower, 512x512),
#                  --arch chexagent, run in the dedicated `chexagent` conda env because the
#                  checkpoint's remote code asserts transformers==4.40.0 and needs torchvision,
#                  albumentations, cv2 and einops. The driver is the same file.
#
# Runs from the exp/chexagent-family worktree (WT), not the shared tree.
#
#   ARM=chexagent sbatch slurm/73-chexagent-family.sh
#   ARM=chexagent LIMIT=5 sbatch slurm/73-chexagent-family.sh   # smoke only, separate out dir

set -euo pipefail
WT="${WT:-/orcd/scratch/orcd/011/sebasmos/modalens-wt/chexagent}"
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
REPO="$WT"
setup_env
source activate chexagent   # transformers 4.40 env for the remote code; see the header
cd "$WT"
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
require_scripts scripts/run_second_family.py scripts/runrecord.py modalens/render.py
python -c "import modalens, transformers, sys; print('[73] modalens from', modalens.__file__, 'transformers', transformers.__version__)"

ARM="${ARM:-chexagent}"
case "$ARM" in
  chexagent)
    MODEL="StanfordAIMI/CheXagent-2-3b"
    REVISION="8f19b53a2eceda4c33b0acec6c81fbc293ad80d0"
    ARCH="chexagent"
    MODEL_SLUG="chexagent-2-3b-instr"
    RUN_SLUG="chexagent-2-3b-instr"
    TASK="Domain-tuned baseline for the ICLR 2027 feedback: the MIMIC-CXR one-question image-swap \
audit re-run on StanfordAIMI/CheXagent-2-3b, a chest-X-ray instruction-tuned vision-language model \
(phi-2 backbone, XraySigLIP tower), to test whether medical-domain tuning mitigates report \
anchoring. The same four report-present/absent x concordant/discordant cells, every question \
followed by 'Answer with exactly Yes or No.', 8 tokens generated greedily per case and parsed as \
yes/no next to the first-position family readout, same pairs file, seed and bootstrap as the \
other families. Reports format compliance, yes rate, agreement of the generated answer with the \
family readout, flip rates under both readouts and the paired report-absent minus report-present \
difference under both."
    EXTRA_LIM=(
      "CheXagent is run at its own 512x512 input through the checkpoint's remote code, which \
loads the image from a file path written into the prompt and pads the span to 1024 image \
tokens; the checkpoint's chat template adds a fixed system turn the other families do not carry. \
Comparable across families is the report-presence contrast within each model, not absolute \
accuracy between them."
    )
    ;;
  *) echo "ERROR: ARM must be chexagent, got '$ARM'" >&2; exit 1 ;;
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
    echo "partition: ${SLURM_JOB_PARTITION:-?}   gres: gpu:h100:1   mem: 100G   time: 03:00:00"
    echo "gpu: $GPU_LINE"
    echo "node: $(hostname)"
    echo "window: $JOB_START_UTC to $(date -u +%Y-%m-%dT%H:%M:%SZ) (this job; per-cell windows in the cell JSONs)"
    echo "repo HEAD at run time: $HEAD_SHA (worktree $WT, branch exp/chexagent-family)"
    echo "launcher: slurm/73-chexagent-family.sh (ARM=$ARM)"
    echo "driver flags: --arch $ARCH --answer-instruction --generate $GENERATE --max-pixels $MAX_PIXELS"
    echo "model cache: $HF_HOME/hub/models--${MODEL//\//--}/snapshots/$REVISION"
    python -c "import torch, transformers, importlib; print('python', __import__('sys').version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__, 'fla', importlib.util.find_spec('fla') is not None, 'torchvision', importlib.util.find_spec('torchvision') is not None)"
  } > "$ENV_TXT"
  python scripts/run_second_family.py record --out-dir "$OUTDIR" --environment "$ENV_TXT" \
      --git-commit "$HEAD_SHA" --run-slug "$RUN_SLUG" \
      --hardware "1x $GPU_LINE, ${SLURM_JOB_PARTITION:-mit_preemptable}, $(hostname)" \
      --command "ARM=$ARM sbatch slurm/73-chexagent-family.sh" \
      --task "$TASK" \
      --limitation "The instruction 'Answer with exactly Yes or No.' appended to every question is the only prompt change from the un-instructed arms; the pairs file, cell definitions, readouts, bootstrap seed and draw count are those of the instructed Qwen3.5-9B record." \
      --limitation "${EXTRA_LIM[0]}" \
      --limitation "SLURM job ${SLURM_JOB_ID:-nojob} on ${SLURM_JOB_PARTITION:-mit_preemptable}, ${SLURM_RESTART_COUNT:-0} requeue(s); the per-cell windows in the cell JSONs are the authoritative timings and the hardware line names the node of the attempt that wrote the record."
  mark_done "$TAG"; echo "[$(date)] $TAG DONE"
fi

echo "=== disk ==="; df -h /orcd/pool/005 | tail -1
echo "ALL DONE $(date)"

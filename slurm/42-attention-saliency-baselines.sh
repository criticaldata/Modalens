#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --job-name=mdl-attnsal
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/attnsal_%A.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/attnsal_%A.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --gres=gpu:h100:1

# h100 on mit_preemptable, never a bare gpu:1: l40s is 48GB and OOMs the 27B. h200 sits on
# mit_normal_gpu, which is contended and pends; the issue's own 6h budget is sized for
# mit_normal_gpu's shorter queue, but h100/mit_preemptable is this project's working substitute
# everywhere else a single 27B GPU job is needed (see slurm/32, slurm/38's own header note).

# EXP-M40 #95: attention-mass and input-gradient saliency baselines vs the probe, on MIMIC-CXR.
#
# Block RB. Two cheap, obvious baselines a reviewer will ask about before trusting the layer-20
# probe: (a) attention mass on image tokens -- does the model simply attend less to the image on
# ungrounded cases -- and (b) input-gradient saliency on the image. Both are scored on the exact
# same risk-coverage AURC axis as the probe (modalens.eval.risk_coverage_curve, imported not
# reimplemented), on the SAME cases the probe's own held-out test fold uses: the 4-finding pool
# (atelectasis, cardiomegaly, pleural_effusion, support_devices), patient-grouped 0.3 test split,
# seed 0 -- this project's established probe recipe (run_frozen_protocol_stats.fit_probe_pool),
# reused via import rather than re-derived. Verified directly against the real stores/pairs
# before this job was written: the pooled 4-finding test fold is 4,036 cases over 88 of the
# pool's 293 patients.
#
# EAGER ATTENTION, SCOPED TO THE TEXT DECODER ONLY, IS REQUIRED. Under SDPA transformers passes
# attention_mask=None and does not materialize a per-head attention-weights tensor at all, so
# output_attentions has nothing to read (see run_attention_knockout_sweep.py's docstring, which
# independently measured this on the same transformers version) -- attn_implementation="eager" is
# the only path that produces real attention weights. Forcing it GLOBALLY also puts the SigLIP
# vision tower on eager, materializing a (heads x patches x patches) softmax per vision layer that
# can OOM before the language model is even reached; this driver passes the composite dict
# attn_implementation={"text_config": "eager", "vision_config": "sdpa"} (the pattern verified
# present in criticaldata/MODALENS PR #386's merged diff, commit e68f2a4, for the VQA-RAD sibling
# arm) and asserts model.config.text_config._attn_implementation == "eager" before running a
# single case.
#
# max_memory is sized from torch.cuda.mem_get_info's FREE figure, not device_map="auto"'s default
# (each card's TOTAL memory), so this job spreads across every visible card instead of packing
# onto whichever card another user's job already has resident on this shared box (same
# _free_max_memory fix as PR #386).
#
# Cost: two forward passes (one with output_attentions, one backward for the gradient) per case,
# roughly the same per-case cost class as run_mimic_aurc.py's single-generation loop measured at
# ~1s/case on h100 for this model, so ~4036 cases is on the order of 2-3 GPU-hours plus model load
# -- inside the 6h budget with headroom. LIMIT below defaults to the full fold; set LIMIT to a
# small number spread across patients for a smoke test.
#
# PHI: no report text, dicom id or study id is written. Per-case case_ids are hashed in the
# driver's own _per_case.json output.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue
require_scripts scripts/run_attention_saliency_baselines.py scripts/run_frozen_protocol_stats.py \
  modalens/render.py modalens/eval.py modalens/probe.py

SEED="${SEED:-0}"
TEST_FRACTION="${TEST_FRACTION:-0.3}"
MODEL="${MODEL:-google/medgemma-27b-it}"
REVISION="${REVISION:-2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f}"
N_BOOT="${N_BOOT:-10000}"
LIMIT="${LIMIT:-0}"

TAG="attnsal_4finding_test_seed${SEED}_limit${LIMIT}"
if is_done "$TAG"; then echo "$TAG already run, skipping"; exit 0; fi

STORES_DIR="$WORK/stores"
PAIRS_DIR="$WORK/pairs"
OUT="$WORK/results/attention-saliency/${TAG}.json"
mkdir -p "$WORK/results/attention-saliency"

echo "=== EXP-M40 #95 attention/saliency baselines: seed=$SEED limit=$LIMIT ==="
date
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

LIMIT_ARG=()
if [ "$LIMIT" != "0" ]; then LIMIT_ARG=(--limit "$LIMIT"); fi

python /orcd/pool/005/sebasmos/code/MODALENS/scripts/run_attention_saliency_baselines.py \
    --stores-dir "$STORES_DIR" \
    --pairs-dir "$PAIRS_DIR" \
    --model "$MODEL" \
    --revision "$REVISION" \
    --seed "$SEED" \
    --test-fraction "$TEST_FRACTION" \
    --n-boot "$N_BOOT" \
    "${LIMIT_ARG[@]}" \
    --out "$OUT" \
    2>&1 | tee -a "$WORK/logs/${TAG}_${SLURM_JOB_ID}.log"

mark_done "$TAG"
echo "DONE $(date)"

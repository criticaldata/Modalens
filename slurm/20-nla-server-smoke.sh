#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h200:2
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --job-name=mdl-nla-smoke
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/nla-smoke_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS/slurm/logs/nla-smoke_%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

# EXP-M11 / RE-02+RE-03 + SM-02: stand up the released NLA inference and check that it
# verbalizes real MedGemma-27B L41 residuals into coherent text.
# LANE B (@felipeocampoos). Independent of the trajectory lane once residuals exist.
#
# THIS IS THE GO/NO-GO GATE FOR THE NLA DIFFERENTIATOR:
#   PASS (coherent phrases) -> proceed to EXP-M13 verbalization at scale
#   FAIL (garbage)          -> fall back to the SAE (EXP-M20 / RE-05). Do NOT try the
#                              Gemma-3-12B NLA: different base/width, not a drop-in.
#
# Reuse policy: run the released repo verbatim (kitft/natural_language_autoencoders,
# nla_inference.py). We only supply the activation parquet in ITS format, taken from
# the checkpoint's nla_meta.yaml. Do not invent the format.

set -euo pipefail
source /orcd/pool/005/sebasmos/code/MODALENS/slurm/lib-common.sh
setup_env
trap_requeue

CKPT=kitft/nla-gemma3-27b-L41-av
NLA_DIR="$WORK/nla"
STORE="${STORE:-$WORK/stores/mimic_test.npz}"     # any cached store with L41 residuals
[ -f "$STORE" ] || { echo "missing $STORE; run 12-cache-residuals-tr01.sh first"; exit 1; }

echo "=== 1. resolve the NLA checkpoint locally (nla_inference wants a dir, not a hub id) ==="
python - "$CKPT" "$NLA_DIR" <<'PY'
import sys
from modalens.nla import ensure_local_checkpoint
path = ensure_local_checkpoint(sys.argv[1], cache_dir=sys.argv[2])
print("checkpoint dir:", path)
PY

echo "=== 2. RE-03: write the activation parquet in NLA's exact format ==="
python - "$STORE" "$NLA_DIR" <<'PY'
import sys, numpy as np
from modalens.cache import ReadoutStore
from modalens.nla import write_activation_parquet
store = ReadoutStore.load(sys.argv[1])
# take the first 10 L41 residuals as the coherence sample (SM-02)
res = np.asarray(store.all_layer_residual)
print("residual store shape:", res.shape)   # expect (N, 62, 5376)
l41 = res[:10, 41, :]
out = f"{sys.argv[2]}/smoke_l41.parquet"
write_activation_parquet(l41, out)          # writer emits RAW vectors; client normalizes
print("wrote", out, l41.shape)
PY

echo "=== 3. RE-02: launch the SGLang server for the AV (activation verbalizer) ==="
python -m sglang.launch_server --model-path "$CKPT" --port 30000 \
    > "$WORK/logs/sglang_${SLURM_JOB_ID}.log" 2>&1 &
SGLANG_PID=$!
trap 'kill $SGLANG_PID 2>/dev/null || true' EXIT

echo "waiting for the server to come up..."
for i in $(seq 1 60); do
  curl -sf http://localhost:30000/health >/dev/null 2>&1 && { echo "server up after ${i}0s"; break; }
  sleep 10
done
curl -sf http://localhost:30000/health >/dev/null 2>&1 || {
  echo "SERVER DID NOT START; see $WORK/logs/sglang_${SLURM_JOB_ID}.log"; exit 1; }

echo "=== 4. SM-02 GATE: verbalize 10 real L41 residuals, then EYEBALL the output ==="
python - "$NLA_DIR" <<'PY'
import sys
from modalens.verbalize import run_av
texts = run_av(
    checkpoint_dir=sys.argv[1],
    parquet=f"{sys.argv[1]}/smoke_l41.parquet",
    sglang_url="http://localhost:30000",
)
for i, t in enumerate(texts):
    print(f"[{i}] {t}")
print("\nSM-02 verdict is MANUAL: coherent medical phrases -> PASS, proceed to EXP-M13.")
print("Word salad -> FAIL, fall back to the SAE (EXP-M20 / RE-05), not the 12B NLA.")
PY

echo "DONE $(date)"

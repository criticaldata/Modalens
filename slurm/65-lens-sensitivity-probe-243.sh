#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --job-name=mdl-243-sens
#SBATCH --output=/orcd/pool/005/sebasmos/code/MODALENS-243/slurm/logs/sens243_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/MODALENS-243/slurm/logs/sens243_%j.err
#SBATCH --requeue

# #243: is the tuned-lens readout sensitive to WHICH lens checkpoint is loaded?
#
# The full-cohort run under steps_16000 produced readouts BITWISE IDENTICAL to the incumbent
# store, which was cached from a different checkpoint on 2026-08-02. That should be impossible:
# loading both params.pt files and applying h + W h + b to a plausible residual shows the two
# transforms differ by 105-126% of |h| itself. So either the lens is not reaching the readout,
# or something else explains the identity.
#
# This runs the SAME two cases under two checkpoints in one job, one model load, and dumps the
# answer logits at full precision. Two cases is enough: if the lens is applied at all, the
# logits must differ. Cheap, decisive, and it does not depend on any earlier store.

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/MODALENS-243
WORK=/orcd/pool/005/sebasmos/modalens-runs
LENSROOT=$WORK/lens/medgemma-27b-wikitext103

module load miniforge/24.3.0-0
module load cuda/12.9.1
export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
export HF_HOME=/home/sebasmos/orcd/pool/.huggingface
export TRANSFORMERS_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
source activate modalens
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
mkdir -p "$REPO/slurm/logs"
echo "commit: $(git -C "$REPO" rev-parse HEAD)"

OUT=$REPO/results/mimic-cxr/243-lens-convergence/lens_sensitivity_probe.json
mkdir -p "$(dirname "$OUT")"

python3 - "$LENSROOT" "$WORK" "$OUT" <<'PY'
import json, sys, numpy as np, torch
lensroot, work, out = sys.argv[1], sys.argv[2], sys.argv[3]
import json as _json
from modalens.datasets import get
from modalens.schema import Pair
from modalens.render import MedGemmaTunedLens
from modalens.cache import Condition

# same loading path as cli.py's _cmd_cache, so this probes what the CLI actually does
with open(f"{work}/pairs/mimic_test.json") as fh:
    pairs = [Pair(**r) for r in _json.load(fh)][:2]
spec = get("mimic-cxr").SPEC
res = {}
for steps in (4000, 16000):
    ckpt = f"{lensroot}/steps_{steps}/checkpoints/best"
    print(f"=== loading lens {ckpt}", flush=True)
    r = MedGemmaTunedLens.load(
        ["yes", "no"], lens_resource=ckpt,
        modality_order=spec.modality_order, preprocessing="native",
        system_prompt=spec.system_prompt,
    )
    # what did the translators actually become, in memory, after loading?
    w = r.lens.layer_translators[30].weight.detach().float()
    print(f"    layer-30 translator mean|w| = {w.abs().mean().item():.6e}", flush=True)
    rows = []
    for p in pairs:
        logits, _ = r(p, Condition.CONCORDANT)
        rows.append(np.asarray(logits).tolist())
    res[str(steps)] = {"translator_l30_mean_abs_w": float(w.abs().mean()),
                       "logits": rows}
    del r
    torch.cuda.empty_cache()

a = np.array(res["4000"]["logits"], dtype=np.float64)
b = np.array(res["16000"]["logits"], dtype=np.float64)
res["comparison"] = {
    "identical": bool(np.array_equal(a, b)),
    "max_abs_diff": float(np.abs(a - b).max()),
    "mean_abs_diff": float(np.abs(a - b).mean()),
    "translators_differ_in_memory": res["4000"]["translator_l30_mean_abs_w"]
                                    != res["16000"]["translator_l30_mean_abs_w"],
}
res["reading"] = (
    "If translators_differ_in_memory is true and identical is also true, the loaded lens is "
    "not reaching the readout and every tuned-lens number in this project is not a "
    "tuned-lens number."
)
json.dump(res, open(out, "w"), indent=2)
print(json.dumps(res["comparison"], indent=2))
PY
echo "DONE $(date)"

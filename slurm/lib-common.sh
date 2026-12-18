# Shared setup for all MODALENS SLURM jobs on MIT ORCD. Source this, do not run it.
# Pattern borrowed from QML-MedImage/slurm: requeue-on-signal + completion flags so a
# 48h mit_preemptable job that gets preempted resumes instead of restarting from zero.

REPO=/orcd/pool/005/sebasmos/code/MODALENS
WORK=/orcd/pool/005/sebasmos/modalens-runs          # stores, caches, outputs (POOL, backed up)
SHARED=/orcd/pool/006/lceli_shared/data             # MIMIC-CXR images + reports + gemma labels

setup_env() {
  module load miniforge/24.3.0-0
  module load cuda/12.9.1
  # `conda activate` needs shell init that a non-interactive SLURM shell does not have;
  # putting miniforge's bin on PATH and using `source activate` works in both.
  export PATH="/orcd/software/core/001/pkg/miniforge/24.3.0-0/bin:$PATH"
  export HF_HOME=/home/sebasmos/orcd/pool/.huggingface
  export TRANSFORMERS_CACHE=$HF_HOME/hub
  export HF_DATASETS_CACHE=$HF_HOME/datasets
  if [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN is not set. Export it in your shell profile before submitting" >&2
    echo "       (was previously a hardcoded fallback here; that token is compromised" >&2
    echo "       and must be treated as revoked, not reused)." >&2
    exit 1
  fi
  source activate modalens
  cd "$REPO"
  mkdir -p "$WORK"/{manifests,pairs,stores,residuals,lens,nla,logs,flags}
}

# Requeue instead of dying when preempted (mit_preemptable sends USR1 before SIGTERM).
trap_requeue() {
  trap 'echo "[$(date)] preemption signal, requeueing $SLURM_JOB_ID"; \
        scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
}

# Skip work that already finished, so a requeued job fast-forwards.
done_flag()  { echo "$WORK/flags/.done_$1"; }
is_done()    { [ -f "$(done_flag "$1")" ]; }
mark_done()  { touch "$(done_flag "$1")"; }

# Fail loudly at the top of a job if a driver it needs is not in the tree, and always record which
# commit the job actually ran from.
#
# Why this exists: all jobs share ONE working tree ($REPO), and SLURM spools only the batch script
# at submit time, not the python it calls. A job that waits hours behind other users' jobs can
# therefore start against a tree that has since been switched to a branch where its driver does not
# exist, and the only symptom is python's "can't open file" two seconds in. That is exactly how the
# 2026-08-01 Pleural Other steer/AURC chain died, and three more queued arrays were headed the same
# way. Checking here converts a wasted scheduled slot into an immediate, readable failure, and the
# HEAD line means a finished run can always be traced to the code that produced it.
require_scripts() {
  echo "[lib-common] repo HEAD: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)" \
       "branch: $(git -C "$REPO" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
  local missing=0
  for rel in "$@"; do
    if [ ! -f "$REPO/$rel" ]; then
      echo "ERROR: $rel is not in $REPO. The shared working tree is on a branch that does not" >&2
      echo "       carry it, so this job cannot run. Check out the right branch and resubmit." >&2
      missing=1
    fi
  done
  [ "$missing" -eq 0 ] || exit 1
}

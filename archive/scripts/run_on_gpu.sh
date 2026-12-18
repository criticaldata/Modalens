#!/usr/bin/env bash
# Run a MODALENS job on the shared node under a GPU lease.
#
# The node is shared and nvidia-smi alone cannot arbitrate it: a process takes 1-2 minutes
# between launch and its first CUDA allocation, so the card reads 0 MiB the whole time and a
# second agent grabs it. /home/nvidia/GPUS.txt is the source of truth; claim before starting,
# release the moment you are done.
#
# This wrapper claims a card, pins CUDA_VISIBLE_DEVICES to it, runs the command, and releases
# on ANY exit -- success, failure, or Ctrl-C -- so a crashed job cannot leak a lease.
#
#   scripts/run_on_gpu.sh "#292 poscontrol re-run" .venv/bin/python scripts/omnimedvqa_x.py
# Defaults to GPU 7, the card allocated to this project. Set GPU=<n> to pick another card;
# it refuses anything but 7 unless GPU_ALLOW_ANY=1 is also set.
#
# Why pin at all: MedGemma-27B is ~54GB in bf16 and fits on one 80GB card. Left unpinned,
# device_map="auto" spreads it over every visible GPU and squats other people's headroom --
# which is how a 10-minute arm once took 7 hours against 242k allocator OOM warnings while
# our own allocated card sat idle.
set -uo pipefail

LEASE="${GPU_LEASE_SH:-/data/PROJECTS/bohdi/gpu_lease.sh}"
OWNER="${GPU_OWNER:-quang}"
PURPOSE="${1:?usage: run_on_gpu.sh "<purpose>" <command...>}"; shift
[ $# -gt 0 ] || { echo "run_on_gpu.sh: no command given" >&2; exit 2; }

[ -x "$LEASE" ] || { echo "run_on_gpu.sh: no lease script at $LEASE" >&2; exit 2; }

# GPU 7 is the card allocated to this project. GPU 0 is mateo's vLLM engine and 1-5 are
# sebasmos's JAMBA sweep (no checkpointing -- killing those destroys days of work); 6 is not
# ours to take either. So this deliberately does NOT auto-pick a "free" card: the only
# default is 7, and using anything else has to be a conscious override.
IDX="${GPU:-7}"
if [ "$IDX" != "7" ]; then
    if [ "${GPU_ALLOW_ANY:-0}" = "1" ]; then
        echo "run_on_gpu.sh: warning -- using GPU $IDX, not this project's GPU 7 (GPU_ALLOW_ANY=1)" >&2
    else
        echo "run_on_gpu.sh: refusing GPU $IDX -- this project uses GPU 7 only." >&2
        echo "  If that has genuinely changed, set GPU_ALLOW_ANY=1 to override." >&2
        exit 2
    fi
fi
"$LEASE" claim "$IDX" "$OWNER" "$PURPOSE" || exit 1

# Release on every exit path -- success, failure, or signal -- so a dead job cannot leak a
# lease. The job is killed FIRST: releasing while it still holds the card would publish a
# false "free" and invite exactly the collision this table exists to prevent.
cleanup() {
    if [ -n "${JOB_PID:-}" ] && kill -0 "$JOB_PID" 2>/dev/null; then
        echo "run_on_gpu: stopping job $JOB_PID before releasing GPU $IDX"
        kill -TERM "-$JOB_PID" 2>/dev/null || kill -TERM "$JOB_PID" 2>/dev/null
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            kill -0 "$JOB_PID" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "-$JOB_PID" 2>/dev/null || kill -KILL "$JOB_PID" 2>/dev/null
    fi
    if ! "$LEASE" release "$IDX"; then
        echo "run_on_gpu: LEASE RELEASE FAILED for GPU $IDX -- free it by hand" >&2
    fi
}
# EXIT only. Registering cleanup on INT/TERM as well ran it twice -- once from the signal
# trap and again from EXIT -- and a double release can free a lease someone else has since
# re-claimed, which is the exact collision this table exists to prevent. Signals instead
# just exit, which routes them through the single EXIT handler.
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "run_on_gpu: GPU $IDX leased to $OWNER -- $PURPOSE"
# own process group so the whole job tree dies with us, not just the direct child
set -m
CUDA_VISIBLE_DEVICES="$IDX" "$@" &
JOB_PID=$!
set +m
wait "$JOB_PID"
status=$?
JOB_PID=""          # finished on its own; nothing to kill
echo "run_on_gpu: exit $status, releasing GPU $IDX"
exit $status

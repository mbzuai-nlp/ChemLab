#!/bin/bash
# stop_run.sh RUN [--keep-sims] : ends a training started with start_run.sh, by the process ids it wrote: the loop (with its trainer), the drivers,
# the simulators (through the guard, by slot, and only those started for RUN: others are left alone and named), the picture programs, the policy server.
# Nothing of the run's data is touched.
set -uo pipefail
RUN=$(realpath "${1:?RUN}"); KEEP=${2:-}; . "$(dirname "$(realpath "$0")")/../where.sh"; MAT=$RL_SIM_PY
HERE=$(cd "$(dirname "$(realpath "$0")")/../.." && pwd); cd "$RUN/code" 2>/dev/null || cd "$HERE" || exit 1
grep -q RUA_GUARD_RUN rua/isaac_guard.sh 2>/dev/null || { cd "$HERE" || exit 1; echo "the tools of $HERE stop it: $RUN/code is older and stops simulators by number, whoever started them"; }
[ -f "$RUN/run.env" ] && . "$RUN/run.env"
export RL_ROOT=$RUN RL_CKPT=$RUN PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
is() { [ -s "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null && tr '\0' ' ' < "/proc/$(cat "$1")/cmdline" 2>/dev/null | grep -q "$2"; }
is "$RUN/keep.pid" "keep_loop.sh $RUN" && kill -TERM "$(cat "$RUN/keep.pid")" && echo "keep_loop stopped"        # first: it would start the loop again
if is "$RUN/loop.pid" "loop.py --run $RUN"; then L=$(cat "$RUN/loop.pid"); kill -TERM "$L"; for _ in $(seq 1 40); do kill -0 "$L" 2>/dev/null || break; sleep 1; done; kill -0 "$L" 2>/dev/null && echo "loop $L still ends" || echo "loop stopped"; fi
if [ "$KEEP" = --keep-sims ]; then "$MAT" -B rua/rl_lab/fleet.py down --run "$RUN" --drivers-only --batch 8 | tail -n 1; exit; fi
"$MAT" -B rua/rl_lab/fleet.py down --run "$RUN" --batch 8 | tail -n 6 | cut -c1-300
for f in "$RUN"/logs/eyes_*.pid; do [ -e "$f" ] && is "$f" "rua.host2.vision.raycast .* $(basename "$f" .pid | cut -d_ -f2) " && kill "$(cat "$f")" && echo "picture program $(basename "$f" .pid) stopped"; done
for d in "$RUN"/server_*; do [ -s "$d/server.pid" ] && QWEN_PORT=${d##*_} rua/rl_lab/serve_policy.sh stop; done

#!/bin/bash
# host_down.sh [--of RUN] SLOT... : stops the simulators of ONE run folder, through the guard.  The folder is RL_ROOT, as for host_up.sh.  Slots are numbers that every run and every
# development simulator shares: one that was started for another folder is left alone, with a line that says for which (12-23: typed on an old run it would have ended the training's).
#   --of RUN   that run's simulators too: for an exam that restarts a hung simulator of the training it examines.  Exit code: 0; 5, 6 = something was left alone; 3 = a lock stayed
cd "$(dirname "$(realpath "$0")")/../.." || exit 2
kids() { local c; for c in $(cat /proc/"$1"/task/*/children 2>/dev/null); do echo "$c"; kids "$c"; done; }
. rua/where.sh
WHOSE=${RL_ROOT:-}; S=(); rc=0
while [ $# -gt 0 ]; do case "$1" in --of) WHOSE="${WHOSE:+$WHOSE:}${2:?--of RUN}"; shift 2;; *) S+=("$1"); shift;; esac; done
[ -n "$WHOSE" ] || { echo "host_down.sh: whose simulators? RL_ROOT is not set: RL_ROOT=/path/to/run_folder rua/rl_lab/host_down.sh SLOT..; nothing was stopped" | tee /dev/stderr; exit 2; }
for s in "${S[@]}"; do
  P=$(RUA_GUARD_SLOT=$s bash rua/isaac_guard.sh status 2>&1 | sed -n 's/.*host \([0-9][0-9]*\) alive.*/\1/p' | head -n 1)
  K=$([ -n "$P" ] && kids "$P")
  T=$(RUA_GUARD_RUN=$WHOSE RUA_GUARD_OWNER=RLLAB RUA_GUARD_SLOT=$s bash rua/isaac_guard.sh stop 2>&1); r=$?; tail -n 1 <<< "$T"
  [ $r = 0 ] || rc=$r; case $r in 5|6) continue;; esac                       # not ours: its children neither
  for k in $K; do        # a child this simulator forked can outlive it (doors area, 12-22: 0.85 GB each): stopped by its PID
    { tr '\0' ' ' < "/proc/$k/cmdline"; } 2>/dev/null | grep -q run_frozen.py && kill "$k"
  done
done
exit $rc

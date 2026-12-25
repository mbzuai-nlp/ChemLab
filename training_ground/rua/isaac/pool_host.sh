#!/bin/bash
# Start ONE host of the RUA host pool (rua/isaac/pool.py) through rua/isaac_guard.sh, the way rua/results/1206_2200/start_host.sh does:
# retries while the guard refuses, then waits for /rua/health.  Every guard check applies unchanged
# (lock per slot, windowed 30 GB GPU test, watchdog, owner tag, port refusal).
#   pool_host.sh SLOT PORT GPU RUN_DIR [host args...]
# Env (set by pool.py): RUA_GUARD_OWNER (default POOL), RUA_PIN_CPUS / RUA_PIN_NODE (rua/isaac/launch.sh pinning), RH_TRACES,
# RUA_CKPT_RUNS, POOL_START_TRIES (default 30 guard attempts, 20 s apart), POOL_HEALTH_S (default 600).
# Slot 1 is never used by the pool (another agent's slot): refused here.
set -u
cd "$(dirname "$(realpath "$0")")/../.." || exit 2
SLOT=$1; PORT=$2; GPU=$3; RUN=$4; shift 4
[ "$SLOT" -ge 2 ] 2>/dev/null || { echo "pool_host.sh: slot must be >= 2 (slot 1 is not the pool's)"; exit 1; }
export RUA_GUARD_SLOT=$SLOT RUA_GUARD_OWNER=${RUA_GUARD_OWNER:-POOL} RUA_GUARD_GPU=$GPU RUA_HOST_SCRIPT=${RUA_HOST_SCRIPT:-host.py}
mkdir -p "$(dirname "$RUN")"
LOG=$(dirname "$RUN")/start_host.log
rc=1
for i in $(seq 1 "${POOL_START_TRIES:-30}"); do
  out=$(bash rua/isaac_guard.sh start "$RUN" "$PORT" --executor scripted "$@" 2>&1); rc=$?
  echo "[$(date +%H:%M:%S)] slot $SLOT port $PORT gpu $GPU rc=$rc $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$LOG"
  [ $rc -eq 0 ] && break
  [ $rc -eq 1 ] && { echo "$out" | tail -2; echo START_FAILED; exit 1; }    # usage / launch / port refusal: retrying does not help
  sleep 20
done
[ $rc -eq 0 ] || { echo "guard refused $i times (last rc $rc)"; echo START_FAILED; exit 2; }
echo "$out" | tail -1
for i in $(seq 1 $(( ${POOL_HEALTH_S:-600} / 3 ))); do
  curl -s -m 3 "http://127.0.0.1:$PORT/rua/health" | grep -q '"ok": true' && { echo HEALTHY; exit 0; }
  sleep 3
done
echo NOT_HEALTHY; exit 3

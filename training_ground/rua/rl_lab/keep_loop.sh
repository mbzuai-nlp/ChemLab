#!/bin/bash
# keep_loop.sh RUN : runs the loop (RUN/loop_cmd.sh, written by start_run.sh) and starts it again a minute after it broke or halted for something that may pass
# (a card short of memory, a server away); the loop goes on at the round it was in.  Not after its end (0: last round, stop: true, --until) and not after a policy
# that ran away twice (4: RUN/HALTED.json and RUN/ALERT say why).  After 5 starts that did not last an hour it gives up, with a line in RUN/ALERT.
# stop_run.sh ends this shell first, then the loop.
set -u
RUN=${1:?RUN}; echo $$ > "$RUN/keep.pid"; L=""; few=0
say() { echo "[$(date '+%m-%d %T')] keep_loop: $*" | tee -a "$RUN/loop.log"; }
trap 'say "ended"; [ -n "$L" ] && kill -TERM "$L" 2>/dev/null; rm -f "$RUN/keep.pid"; exit 0' TERM INT
while true; do
  t0=$SECONDS; bash "$RUN/loop_cmd.sh" >> "$RUN/loop.out" 2>&1 < /dev/null & L=$!; echo "$L" > "$RUN/loop.pid"
  wait "$L"; rc=$?
  [ $rc = 0 ] || [ $rc = 4 ] && break
  [ $((SECONDS - t0)) -ge 3600 ] && few=0
  few=$((few + 1)); why=$(grep -v "keep_loop:" "$RUN/loop.log" 2>/dev/null | tail -n 1 | cut -c1-300)
  [ -f "$RUN/HALTED.json" ] && mv "$RUN/HALTED.json" "$RUN/HALTED_$(date +%m%d_%H%M%S).json"
  if [ $few -gt "${KEEP_TRIES:-5}" ]; then say "given up after $few starts, rc $rc"; echo "$(date '+%m-%d %T') loop: given up after $few starts (rc $rc): $why" > "$RUN/ALERT"; break; fi
  say "the loop ended with rc $rc; start $few of ${KEEP_TRIES:-5} in ${KEEP_PAUSE:-60} s"
  sleep "${KEEP_PAUSE:-60}" & L=$!; wait "$L"; L=""
done
rm -f "$RUN/keep.pid"

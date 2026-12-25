#!/bin/bash
# The ONLY way the RUA team starts the Isaac (Kit, CPU PhysX) embodied host.  CONTRACT.md section 8.
#   isaac_guard.sh check                          dry run: lock free? which GPU? (starts nothing)
#   isaac_guard.sh start RUN_DIR PORT [args...]   lock + GPU check, then the launcher (prints the host PID)
#   isaac_guard.sh status                         who holds the lock, is the host alive
#   isaac_guard.sh stop [--force]                 kill the recorded host PID (only it), then release the lock; refused when
#                                                 RUA_GUARD_OWNER is not the recorded owner (another agent's host), or when the host was
#                                                 not started for a folder in RUA_GUARD_RUN, unless --force
# One host per slot (slot 1 = the original team slot).  The lock is an flock on $DIR/host.lock held by a small holder process for the life of the host;
# $DIR/host.json records host PID, holder PID, GPU, port, run dir, owner, command line.
# GPU memory: text RL on the same cards swings by > 45 GB, so one snapshot is not enough.  The 30 GB test is on the MINIMUM free
# memory of each card over a sampling window (RUA_GUARD_WINDOW_S, default 60 s, a sample every 5 s), and the lock holder keeps
# watching the host's card: when its free memory falls below RUA_GUARD_FLOOR_MB (default 6144) it stops the host (TERM, then KILL)
# so Kit's memory never pushes the training into OOM; the event goes to $DIR/watchdog.log.
# Exit codes: 0 ok, 1 usage/launch error, 2 GPU refused (< 30 GB free), 3 locked by a live host, 4 live host without a lock holder,
# 5 stop refused (another owner's host), 6 left alone (a host started for another run folder).
# RUA_GUARD_RUN (stop): the run folder that wants the host gone (several: "A:B").  All trainings and all development hosts of rua/rl_lab carry one owner
# tag, RLLAB, and take their slots by number: with that tag a stop without a folder is refused, and one that names a folder ends only a host started for
# it (RUN_DIR = the folder/hosts/slotN, or RUA_GUARD_FOR at its start: an exam's host in the place of one of the training it examines).
# Env: RUA_GUARD_OWNER (tag written into host.json, e.g. B1), RUA_GUARD_SLOT, RUA_GUARD_GPU (see below), RUA_GUARD_FOR (start: written down as for_run).
# Tests only (RUA_GUARD_TEST=1): RUA_GUARD_DIR, RUA_GUARD_SMI (file with "index, memory.free [MiB]" csv lines), RUA_GUARD_LAUNCHER.
# In test mode the launcher MUST be RUA_GUARD_LAUNCHER and the lock dir MUST be RUA_GUARD_DIR, so a test can never start Isaac or take
# the team lock.  Outside test mode those variables are ignored.
set -u
ROOT=$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)          # this tree, wherever it lies (12-23: a copy started the live folder's launcher)
MIN_FREE_MB=${RUA_GUARD_MIN_FREE_MB:-30720}   # 12-22: a host2 simulator computes on the CPU and takes 0.7 GB of the card: rua/rl_lab/host_up.sh asks for less
if [ "${RUA_GUARD_TEST:-0}" = 1 ]; then
  DIR=${RUA_GUARD_DIR:?test mode needs RUA_GUARD_DIR}
  LAUNCHER=${RUA_GUARD_LAUNCHER:?test mode needs RUA_GUARD_LAUNCHER}
  SMI_FILE=${RUA_GUARD_SMI:?test mode needs RUA_GUARD_SMI}
else
  for v in RUA_GUARD_DIR RUA_GUARD_LAUNCHER RUA_GUARD_SMI; do
    [ -n "${!v:-}" ] && echo "[guard] ignoring $v (only with RUA_GUARD_TEST=1)" >&2
  done
  # RUA_SLOTS_DIR = the one folder in which every simulator of this machine is written down (whole path).  One per machine: with two folders two simulators
  # could take one slot.  The same setting is read by rua/isaac/pool.py and rua/rl_lab/fleet.py.
  DIR=${RUA_SLOTS_DIR:-${RUA_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/rua}/slots}
  case "$DIR" in /*) ;; *) echo "[guard] RUA_SLOTS_DIR must be a whole path (got '$DIR')" >&2; exit 1 ;; esac
  if [ -x "$ROOT/rua/isaac/launch.sh" ]; then LAUNCHER=$ROOT/rua/isaac/launch.sh; else LAUNCHER=$ROOT/robot_harness/envs/embodied/launch.sh; fi
  SMI_FILE=
fi
# Slots (12-06 slot 2, 12-07 N slots for the RUA host pool): RUA_GUARD_SLOT=k.  Unset or 1 = the original single slot, unchanged
# ($DIR itself); k = 2..RUA_GUARD_MAX_SLOTS (default 64) -> its own lock dir $DIR/slot<k> (own lock, host.json, watchdog log), same GPU
# checks and watchdog.  Every start is refused (exit 1) when PORT is the port of a live host recorded by ANY other slot.
# RUA_GUARD_GPU=<card> (optional) restricts the card choice to that one card (the pool spreads its hosts this way); the windowed
# 30 GB test applies to it unchanged.
SLOT=${RUA_GUARD_SLOT:-1}
MAX_SLOTS=${RUA_GUARD_MAX_SLOTS:-64}
SLOT1_DIR=$DIR
case "$SLOT" in
  ''|*[!0-9]*) echo "[guard] RUA_GUARD_SLOT must be a number 1..$MAX_SLOTS (got '$SLOT')" >&2; exit 1 ;;
esac
if [ "$SLOT" -lt 1 ] || [ "$SLOT" -gt "$MAX_SLOTS" ]; then
  echo "[guard] RUA_GUARD_SLOT must be 1..$MAX_SLOTS (got '$SLOT')" >&2; exit 1
fi
[ "$SLOT" -ge 2 ] && DIR=$SLOT1_DIR/slot$SLOT
WANT_GPU=${RUA_GUARD_GPU:-}
case "$WANT_GPU" in ''|[0-9]|[0-9][0-9]) ;; *) echo "[guard] RUA_GUARD_GPU must be a card index (got '$WANT_GPU')" >&2; exit 1 ;; esac
WINDOW_S=${RUA_GUARD_WINDOW_S:-60}
[ "${RUA_GUARD_TEST:-0}" = 1 ] && WINDOW_S=${RUA_GUARD_WINDOW_S:-0}
FLOOR_MB=${RUA_GUARD_FLOOR_MB:-6144}
WATCH_S=${RUA_GUARD_WATCH_S:-15}
LOCK=$DIR/host.lock
INFO=$DIR/host.json
mkdir -p "$DIR"

say() { echo "[guard $(date +%H:%M:%S)] $*" >&2; }

jget() {  # jget KEY -> value from host.json ('' if none)
  [ -f "$INFO" ] || { echo ""; return; }
  python3 -c 'import json,sys
try: print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))
except Exception: print("")' "$INFO" "$1"
}

holder_alive() {  # holder_alive PID HOST_PID -> 0 if PID is alive and is our holder of that host
  [ -n "$1" ] && kill -0 "$1" 2>/dev/null || return 1
  case "$(cmdline_of "$1")" in *"rua_guard_holder $2 "*) return 0;; *) return 1;; esac
}

cmdline_of() { [ -r "/proc/$1/cmdline" ] && tr '\0' ' ' < "/proc/$1/cmdline" | sed 's/ *$//'; }

alive_as() {  # alive_as PID RECORDED_CMDLINE -> 0 if PID is alive and still runs that command (PID reuse safe)
  local pid=$1 want=$2
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || return 1
  [ -z "$want" ] && return 0
  [ "$(cmdline_of "$pid")" = "$want" ]
}

gone() {  # gone PID TICKS -> 0 when nothing of that process is left.  12-24 (an earlier check saw it): a process that is ENDING has no command line any more, so alive_as says no, but it
  local st                                               # keeps its memory, its card and its threads for up to 90 s more.  TICKS = when it began (the record's host_ticks): another process with its number is not it
  [ -n "$1" ] && st=$(cat "/proc/$1/stat" 2>/dev/null) || return 0
  set -- "$1" "${2:-}" ${st##*) }                        # from the third on: state, ..; the 20th here is the number of threads, the 22nd when it began
  [ -n "$2" ] && [ "$2" != 0 ] && [ "${22}" != "$2" ] && return 0
  [ "$3" = Z ] && [ "${20}" -le 1 ] && return 0          # only its number is left, for whoever started it
  return 1
}

kids_of() { local c; for c in $(cat /proc/"$1"/task/*/children 2>/dev/null); do tr '\0' ' ' 2>/dev/null < "/proc/$c/cmdline" | grep -q run_frozen.py && echo "$c"; kids_of "$c"; done; }   # simulator processes it forked (0.8 GB each; they can outlive it)

smi() {
  # 12-15 22:56: the shared <=10 s cache of rua/smi_cached.sh; if it fails, nvidia-smi itself (same output, same decisions)
  if [ -n "$SMI_FILE" ]; then cat "$SMI_FILE"; else "$ROOT/rua/smi_cached.sh" --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null || nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits; fi
}

pick_gpu() {  # prints "GPU MIN_FREE_MB" of the card whose minimum free memory over the sampling window is the largest
  local n=$(( WINDOW_S / 5 + 1 )) i
  { for i in $(seq "$n"); do smi; [ "$i" -lt "$n" ] && sleep 5; done; } | tr -d ' ' | sed 's/MiB//' | awk -F, -v want="$WANT_GPU" -v allow=" $ALLOW_GPUS " '
    NF>=2 && (want == "" || $1+0 == want+0) && (allow == " * " || index(allow, " " ($1+0) " ")) { f=$2+0; if (!($1 in m) || f < m[$1]) m[$1]=f }
    END { best=-1; for (g in m) if (m[g] > best || (m[g] == best && g+0 < bg+0)) { best=m[g]; bg=g }; if (best>=0) print bg, best }'
}

take_lock() {  # opens fd 9 on the lock and takes it, or explains and exits
  exec 9>>"$LOCK"
  if ! flock -n 9; then
    local hp hc
    hp=$(jget host_pid); hc=$(jget cmdline)
    if alive_as "$hp" "$hc"; then
      say "LOCKED: host pid $hp of $(jget owner) on GPU $(jget gpu), port $(jget port), since $(jget started)"; exit 3
    fi
    say "lock held but host pid ${hp:-?} is dead: waiting up to 20 s for its holder to let go (stale lock)"
    if ! flock -w 20 9; then
      say "LOCKED: holder pid $(jget holder_pid) still holds the lock with a dead host; it exits within 5 s of the host's death - retry, or ask its owner"; exit 3
    fi
  fi
  local hp hc
  hp=$(jget host_pid); hc=$(jget cmdline)
  if alive_as "$hp" "$hc"; then
    say "LIVE HOST WITHOUT LOCK: pid $hp (owner $(jget owner)) runs but nothing holds the lock; run '$0 stop' first"; exit 4
  fi
}

# Card allow-list: rua/gpu_policy.sh reads from rua/gpu_policy.tsv which cards may be used; a card outside
# the list is never picked and RUA_GUARD_GPU outside it is refused (exit 2).  No readable rule = refuse.  In test mode the list
# applies only when the test sets RUA_GPU_POLICY_TEST=1 (with its own schedule file); outside test mode those test variables
# are dropped, so they cannot widen the list.
allow_or_refuse() {
  ALLOW_GPUS="*"
  if [ "${RUA_GUARD_TEST:-0}" = 1 ]; then
    [ "${RUA_GPU_POLICY_TEST:-0}" = 1 ] || return 0
    ALLOW_GPUS=$(bash "$ROOT/rua/gpu_policy.sh" list) || { say "REFUSED: no card rule readable (rua/gpu_policy.sh)"; exit 2; }
  else
    ALLOW_GPUS=$(env -u RUA_GPU_POLICY_TEST -u RUA_GPU_POLICY_NOW -u RUA_GPU_POLICY_FILE bash "$ROOT/rua/gpu_policy.sh" list) \
      || { say "REFUSED: no card rule readable (rua/gpu_policy.sh)"; exit 2; }
  fi
  if [ -n "$WANT_GPU" ]; then
    case " $ALLOW_GPUS " in *" $((10#$WANT_GPU)) "*) ;; *) say "REFUSED: card $WANT_GPU is outside the cards RUA may use now ($ALLOW_GPUS)"; exit 2 ;; esac
  fi
}

gpu_or_refuse() {
  allow_or_refuse
  read -r GPU FREE < <(pick_gpu)
  if [ -z "${GPU:-}" ]; then say "REFUSED: no GPU readable from nvidia-smi${WANT_GPU:+ (card $WANT_GPU)} among the allowed cards ($ALLOW_GPUS)"; exit 2; fi
  if [ "${FREE%.*}" -lt "$MIN_FREE_MB" ]; then
    say "REFUSED: best GPU $GPU has at least ${FREE} MiB free over ${WINDOW_S} s < $MIN_FREE_MB MiB (30 GB); retry later"; exit 2
  fi
}

whose() {  # is the recorded host one of the folders in RUA_GUARD_RUN?  0 yes (or nothing recorded), 6 a live one that is not, 7 a dead one that is not; WHOSE = the line that says so
  WHOSE=$(python3 - "$INFO" "${RUA_GUARD_RUN:-}" "${SLOT:-1}" <<'EOF'
import json, os, re, sys, time
try:
    d = json.load(open(sys.argv[1])); pid, run = int(d["host_pid"]), os.path.realpath(d["run_dir"])
except Exception:
    sys.exit(0)                                          # no readable record: nothing that could be stopped
want, slot = [os.path.realpath(x) for x in sys.argv[2].split(":") if x], sys.argv[3]
root = run[:-len(m.group(0))] if (m := re.search(r"/hosts/slot\d+$", run)) else run
mine = any(w in (root, run, d.get("for_run")) for w in want)
try:
    lives = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").rstrip(b" ").decode(errors="replace") == d.get("cmdline")
    ticks = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[19])                                       # when it began, counted from the machine's start
    if d.get("host_ticks"):
        other = ticks != d["host_ticks"]
    else:                                                # a record from before 12-24: by the clock, which may have been set since
        born = int(re.search(r"btime (\d+)", open("/proc/stat").read())[1]) + ticks / os.sysconf("SC_CLK_TCK")
        other = born > 600 + time.mktime(time.strptime(d["started"], "%Y-%m-%d %H:%M:%S"))
except Exception:
    lives, other = False, False
said = "no folder was named" if not want else "not for " + " or ".join(want)
if lives and other:                                      # the number was given to another process since
    print(f"LEFT ALONE: slot {slot}: process {pid} is not the one that was written down there (it began at another time), and that one was started for {root}, not for this process: not stopped"); sys.exit(6)
if mine:
    sys.exit(0)
if lives:
    print(f"LEFT ALONE: slot {slot}: the simulator there (pid {pid}, since {d.get('started')}) was started for {root}, {said}: not stopped"); sys.exit(6)
print(f"no live host recorded (the last one in slot {slot} was started for {root}, {said})"); sys.exit(7)
EOF
)
}

case "${1:-}" in
check)
  take_lock
  gpu_or_refuse
  say "OK: lock free; would start on GPU $GPU (min ${FREE} MiB free over ${WINDOW_S} s) with $LAUNCHER"
  echo "$GPU"
  ;;
start)
  [ $# -ge 3 ] || { echo "usage: $0 start RUN_DIR PORT [host args...]" >&2; exit 1; }
  RUN=$(realpath -m "$2"); PORT=$3; shift 3
  for other in "$SLOT1_DIR/host.json" "$SLOT1_DIR"/slot*/host.json; do
    [ -f "$other" ] || continue
    [ "$(dirname "$other")" = "$DIR" ] && continue
    p1=$(python3 -c 'import json,sys
try: d=json.load(open(sys.argv[1])); print(d.get("port",""), d.get("host_pid",""))
except Exception: print("")' "$other")
    if [ -n "${p1%% *}" ] && [ "${p1%% *}" = "$PORT" ] && kill -0 "${p1##* }" 2>/dev/null; then
      say "REFUSED: port $PORT is the port of the live host recorded in $other"; exit 1
    fi
  done
  take_lock
  gpu_or_refuse
  say "starting host on GPU $GPU (${FREE} MiB free): $LAUNCHER $RUN $PORT $*"
  OUT=$(RH_GPU=$GPU "$LAUNCHER" "$RUN" "$PORT" "$@" 9>&-) || { say "launcher failed: $OUT"; exit 1; }
  HPID=$(echo "$OUT" | tail -n 1 | tr -d '[:space:]')
  case "$HPID" in ''|*[!0-9]*) say "launcher printed no PID: $OUT"; exit 1;; esac
  sleep 1
  kill -0 "$HPID" 2>/dev/null || { say "host pid $HPID died at once; see $RUN/host.out"; exit 1; }
  HCMD=$(cmdline_of "$HPID")
  # the holder keeps fd 9 (the lock) until the host is gone, and stops the host when its card's free memory falls below the floor
  rm -f "$DIR/holder.pid"
  setsid bash -c '
    echo $$ > "$2"; t=0; W_GPU=$3; W_SMI=$5; W_CACHE=$8
    free_now() { if [ -n "$W_SMI" ]; then cat "$W_SMI"; else "$W_CACHE" --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null || nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits; fi \
                 | tr -d " " | sed "s/MiB//" | awk -F, -v g="$W_GPU" "\$1==g {print \$2+0}"; }
    while kill -0 "$1" 2>/dev/null; do
      sleep 3 9>&-; t=$((t+3))
      if [ "$t" -ge "$7" ]; then
        t=0; f=$(free_now)
        if [ -n "$f" ] && [ "$f" -lt "$4" ]; then
          echo "$(date "+%F %T") GPU $3 free $f MiB < floor $4 MiB: stopping host pid $1 (protects the training on that card)" >> "$6"
          kill -TERM "$1" 2>/dev/null; for _ in $(seq 20); do kill -0 "$1" 2>/dev/null || break; sleep 1 9>&-; done
          kill -0 "$1" 2>/dev/null && kill -KILL "$1" 2>/dev/null
        fi
      fi
    done' rua_guard_holder "$HPID" "$DIR/holder.pid" "$GPU" "$FLOOR_MB" "$SMI_FILE" "$DIR/watchdog.log" "$WATCH_S" "$ROOT/rua/smi_cached.sh" \
    </dev/null >/dev/null 2>&1 &
  for _ in $(seq 50); do [ -s "$DIR/holder.pid" ] && break; sleep 0.1; done
  HOLDER=$(cat "$DIR/holder.pid" 2>/dev/null)
  [ -n "$HOLDER" ] || { say "holder did not start; stopping host $HPID"; kill -TERM "$HPID"; exit 1; }
  G_HPID=$HPID G_HOLDER=$HOLDER G_GPU=$GPU G_FREE=$FREE G_PORT=$PORT G_RUN=$RUN G_LAUNCHER=$LAUNCHER G_OWNER=${RUA_GUARD_OWNER:-?} \
  G_CMD=$HCMD G_FOR=${RUA_GUARD_FOR:-} python3 -c '
import json, os, sys, time
e = os.environ
try: ticks = int(open("/proc/" + e["G_HPID"] + "/stat").read().rsplit(")", 1)[1].split()[19])      # when it began: tells it from a later process with its number
except Exception: ticks = 0
json.dump({"host_pid": int(e["G_HPID"]), "holder_pid": int(e["G_HOLDER"]), "gpu": e["G_GPU"], "free_mb": e["G_FREE"],
           "port": e["G_PORT"], "run_dir": e["G_RUN"], "launcher": e["G_LAUNCHER"], "owner": e["G_OWNER"],
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "cmdline": e["G_CMD"], "host_ticks": ticks, **({"for_run": os.path.realpath(e["G_FOR"])} if e["G_FOR"] else {})},
          open(sys.argv[1], "w"), indent=1)' "$INFO"
  exec 9>&-
  say "host pid $HPID up (holder $HOLDER); stop with: $0 stop"
  echo "$HPID"
  ;;
status)
  exec 9>>"$LOCK"
  if flock -n 9; then L=free; flock -u 9; else L=held; fi
  hp=$(jget host_pid)
  if alive_as "$hp" "$(jget cmdline)"; then H="alive"; else H="not running"; fi
  echo "lock $L; host ${hp:-none} $H; owner $(jget owner); gpu $(jget gpu); port $(jget port); run $(jget run_dir); since $(jget started)"
  ;;
stop)
  hp=$(jget host_pid); hc=$(jget cmdline); port=$(jget port)
  ow=$(jget owner); me=${RUA_GUARD_OWNER:-?}
  if [ -f "$INFO" ] && [ "${2:-}" != "--force" ] && [ "$ow" != "$me" ] && alive_as "$hp" "$hc"; then
    say "REFUSED: the live host pid $hp belongs to owner '$ow', you are '$me' (RUA_GUARD_OWNER); not yours to stop (--force overrides)"
    exit 5
  fi
  if [ -f "$INFO" ] && [ "${2:-}" != "--force" ] && { [ -n "${RUA_GUARD_RUN:-}" ] || [ "$ow" = RLLAB ]; }; then
    whose; w=$?                                          # 12-23: slots are numbers, the same in every run; the record says for which folder this one was started
    [ $w = 6 ] && { say "$WHOSE"; exit 6; }
    [ $w = 7 ] && { say "$WHOSE"; exit 0; }              # nothing lives there and the record is another folder's: not ours to clear away
  fi
  hl=$(jget holder_pid); ht=$(jget host_ticks); [ -n "$ht" ] || ht=$(alive_as "$hp" "$hc" && sed 's/.*) //' "/proc/$hp/stat" 2>/dev/null | cut -d' ' -f20); K=
  if alive_as "$hp" "$hc"; then
    K=$(for c in $(kids_of "$hp"); do echo "$c:$(sed 's/.*) //' "/proc/$c/stat" 2>/dev/null | cut -d' ' -f20)"; done)
    if [ -n "$port" ] && [ "${RUA_GUARD_TEST:-0}" != 1 ]; then
      curl -s -m 5 -X POST "http://127.0.0.1:$port/shutdown" >/dev/null 2>&1 || true
      for _ in $(seq 30); do alive_as "$hp" "$hc" || break; sleep 1; done
    fi
    if alive_as "$hp" "$hc"; then
      kill -TERM "$hp" 2>/dev/null
      for _ in $(seq 20); do alive_as "$hp" "$hc" || break; sleep 1; done
    fi
    if alive_as "$hp" "$hc"; then kill -KILL "$hp" 2>/dev/null; sleep 1; fi
    say "host pid $hp stopped"
  else
    say "no live host recorded (pid ${hp:-none})"
  fi
  # 12-24: the lock is given back when the host is really gone, with the processes it forked; until then the slot counts as taken (a new one beside it would stand on a full card and core)
  for c in $K; do gone "${c%:*}" "${c#*:}" || kill -TERM "${c%:*}" 2>/dev/null; done
  t0=$SECONDS; left=
  while :; do
    left=; if [ -n "$ht" ] && ! gone "$hp" "$ht"; then left=$hp; fi
    for c in $K; do gone "${c%:*}" "${c#*:}" || left="$left ${c%:*}"; done
    [ -n "$left" ] || break
    if [ $((SECONDS - t0)) -ge 20 ]; then for c in $K; do gone "${c%:*}" "${c#*:}" || kill -KILL "${c%:*}" 2>/dev/null; done; fi       # a forked one that does not listen
    if [ $((SECONDS - t0)) -ge "${RUA_GUARD_GONE_S:-150}" ]; then
      say "NOT GONE after $((SECONDS - t0)) s: process(es) $left still end; the lock stays held until then: ask again"; exit 3
    fi
    sleep 1
  done
  [ $((SECONDS - t0)) -lt 3 ] || say "it took $((SECONDS - t0)) s more until its processes were gone"
  if holder_alive "$hl" "$hp"; then kill -TERM "$hl" 2>/dev/null; fi
  exec 9>>"$LOCK"
  if flock -w 15 9; then
    [ -f "$INFO" ] && mv "$INFO" "$DIR/host.json.stopped.$(date +%m%d_%H%M%S)"
    flock -u 9
    say "lock released"
  else
    say "lock still held by another process after 15 s (not ours to kill); see $0 status"; exit 3
  fi
  ;;
*)
  sed -n 2,14p "$0"; exit 1
  ;;
esac

#!/bin/bash
# Start the RUA embodied host (rua/isaac/host.py) in one Isaac process, CPU PhysX, one GPU (Kit only).  Called by rua/isaac_guard.sh ONLY
# (the guard sets RH_GPU to the card it chose and holds the team lock):
#   rua/isaac_guard.sh start RUN_DIR PORT [host args...]     e.g. ... start $RUN 18970 --executor scripted
# Same environment as robot_harness/envs/embodied/launch.sh (freeze snapshot, traces, sweep env file, thread caps); defaults added here:
# --gestures (config B, the counted config) and --ckpt_resume <the freeze's own sweep run> (the step reset needs the checkpoint module;
# each step's own candidate runs are set per reset).  Prints the host PID (also RUN_DIR/host.pid).
set -e
RUN=$(realpath -m "$1"); PORT=$2; shift 2
[ -n "${RH_GPU:-}" ] || { echo "rua/isaac/launch.sh: RH_GPU unset (start the host through rua/isaac_guard.sh)" >&2; exit 1; }
mkdir -p "$RUN"
HERE=$(dirname "$(realpath "$0")")
REPO=$(dirname "$(dirname "$HERE")")
. "$REPO/rua/where.sh"                                     # the folders outside the code (rua/where.py says which settings there are)
# The lab: RH_SNAP=<folder>, else lab/snapshot.  RUA_OVERLAY is only its name (kept start states of one lab are not used in another).
export RUA_OVERLAY=${RUA_OVERLAY:-pt1214_c16d_balfront_s1}
SNAP=${RH_SNAP:-$CHEMLAB_LAB/snapshot}
if [ ! -f "$SNAP/run_frozen.py" ]; then
  echo "rua/isaac/launch.sh: the frozen lab is not there: $SNAP.  The labs are a download of their own (lab/, see README.md): put it beside the folder of the code, or export CHEMLAB_LAB=/path/to/lab" >&2
  exit 1
fi
export RH_SNAP=$SNAP
echo "$SNAP" > "$RUN/snapshot.txt"
TR=$RH_TRACES
ENVF=${RH_ENV:-$HERE/data/env_1120b.sh}
[ -f "$ENVF" ] || { echo "rua/isaac/launch.sh: no env file $ENVF" >&2; exit 1; }
CKR=${RUA_CKPT_RESUME:-$RUA_CACHE/states/none}             # only its name labels the resume; the step reset takes its start states from RUA_CACHE/states
PY=$RL_SIM_PY
nvidia_licence || exit 1
HOST_PY=$HERE/$(basename "${RUA_HOST_SCRIPT:-host.py}")      # frames work: RUA_HOST_SCRIPT=host_export.py (host.py + a stage export route)
[ -f "$HOST_PY" ] || { echo "rua/isaac/launch.sh: no $HOST_PY" >&2; exit 1; }
# CPU pinning (host pool): RUA_PIN_CPUS=<cpu list> [RUA_PIN_NODE=<numa node>] runs the host under
# numactl --physcpubind (and --membind), the embodied sweeps' gpu/pin_slot.sh scheme (core slot = physical core(s) + HT siblings).
# 12-19 (speed part 2): pinned by default.  RUA_PIN_CPUS empty -> the host's own shell (below, before it becomes the host) asks
# rua.isaac.pool.pick_cores for free cores the way rua/host2/start_host2.py does (2 physical cores + HT siblings, NUMA node 0 first,
# slot = RUA_GUARD_SLOT); the pick's reservation is given the host's pid and removed once numactl has set the affinity.  No free
# core / the pick fails: unpinned as before, $RUN/pin_default.txt says why.  RUA_PIN_DEFAULT=0: as before 12-19 (unpinned unless
# RUA_PIN_CPUS is set).  A caller that sets RUA_PIN_CPUS: unchanged.
PIN=()
if [ -n "${RUA_PIN_CPUS:-}" ]; then
  PIN=(numactl "--physcpubind=$RUA_PIN_CPUS")
  [ -n "${RUA_PIN_NODE:-}" ] && PIN+=("--membind=$RUA_PIN_NODE")
fi
# Kept gold-replay checkpoints (every 10 steps + the last 2).  Default OFF = unchanged: the env file is the
# sweep's (EB_CKPT=1, KEEP_EVERY ...), and below EB_CKPT / EB_CKPT_RESUME are unset for every host, so that a RUA host neither writes
# checkpoints of every call into its run tree nor resumes by the sweep's row rules (the step reset alone chooses its start).
# RUA_CKPT_KEEP=1 + RUA_CKPT_KEEP_DIR=<absolute durable store root> -> EB_CKPT=1, EB_CKPT_KEEP_EVERY=10, EB_CKPT_KEEP=2,
# EB_CKPT_DIR=<root>/ckpt/B (the step-snapshot store layout: the root can later be a RUA_SNAPSHOT_DIR); EB_CKPT_RESUME is never set.
# Refused (exit 1, nothing started): relative path, a scratchpad or /tmp, the shared store or any default-named store
# (rua_snapshots/<freeze>__...), the store this host reads its step starts from (RUA_SNAPSHOT_DIR): the writer prunes its own dir.
# 12-16 03:0x: lab-physics hosts started by other ways than rua/isaac/pool.py keep checkpoints by default too, as pool.keep_env:
# RUA_GUARD_OWNER PHYS* or PERF and RUA_CKPT_KEEP unset -> RUA_CKPT_KEEP=1 and, if RUA_CKPT_KEEP_DIR is unset, the directory
# pool.py derives (rua/isaac/keep_dir.py).  RUA_CKPT_KEEP=0 stays the way out; every other owner is unchanged.
if [ -z "${RUA_CKPT_KEEP+x}" ] && [[ "${RUA_GUARD_OWNER:-}" == PHYS* || "${RUA_GUARD_OWNER:-}" == PERF ]]; then
  export RUA_CKPT_KEEP=1
  if [ -z "${RUA_CKPT_KEEP_DIR:-}" ]; then
    RUA_CKPT_KEEP_DIR=$(python3 "$(dirname "$(realpath "$0")")/keep_dir.py") || { echo "rua/isaac/launch.sh: could not derive RUA_CKPT_KEEP_DIR" >&2; exit 1; }
    export RUA_CKPT_KEEP_DIR
  fi
  echo "ckpt keep by default (owner $RUA_GUARD_OWNER, launch.sh): $RUA_CKPT_KEEP_DIR" > "$RUN/ckpt_keep_default.txt"
fi
KEEP=()
if [ "${RUA_CKPT_KEEP:-0}" = 1 ]; then
  KD=${RUA_CKPT_KEEP_DIR:-}
  case "$KD" in /*) ;; *) echo "rua/isaac/launch.sh: RUA_CKPT_KEEP=1 needs RUA_CKPT_KEEP_DIR as an absolute path (got '$KD')" >&2; exit 1;; esac
  KD=$(realpath -m "$KD")
  case "$KD/" in
    */scratchpad/*|/tmp/*|*/tmp/claude-*) echo "rua/isaac/launch.sh: RUA_CKPT_KEEP_DIR $KD is a scratchpad / temporary folder" >&2; exit 1;;
    "$RUA_CACHE"/states/*__*) echo "rua/isaac/launch.sh: RUA_CKPT_KEEP_DIR $KD is the shared (default-named) snapshot store" >&2; exit 1;;
  esac
  if [ -n "${RUA_SNAPSHOT_DIR:-}" ] && [ "$(realpath -m "$RUA_SNAPSHOT_DIR")" = "$KD" ]; then
    echo "rua/isaac/launch.sh: RUA_CKPT_KEEP_DIR is this host's step store RUA_SNAPSHOT_DIR" >&2; exit 1
  fi
  mkdir -p "$KD/ckpt/B" || { echo "rua/isaac/launch.sh: cannot create $KD/ckpt/B" >&2; exit 1; }
  KEEP=(EB_CKPT=1 EB_CKPT_KEEP_EVERY=10 EB_CKPT_KEEP=2 "EB_CKPT_DIR=$KD/ckpt/B")
  echo "ckpt keep: $KD/ckpt/B (every 10 + last 2)" > "$RUN/ckpt_keep.txt"
fi
EXTRA=()
case " $* " in *" --gestures "*) ;; *) EXTRA+=(--gestures);; esac
case " $* " in *" --ckpt_resume "*) ;; *) EXTRA+=(--ckpt_resume "$CKR");; esac
(
  if [ ${#PIN[@]} -eq 0 ] && [ "${RUA_PIN_DEFAULT:-1}" != 0 ]; then
    PICK=$(PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REPO" "$PY" -B -c '
import fcntl, os, sys
from rua.isaac import pool as P
cpus, node, resv = P.pick_cores(0, 2, int(sys.argv[2]), prefer_node=0)
keep = resv.with_name("cpus.pool.%s.%s" % (sys.argv[1], sys.argv[2]))   # held under the pid of the shell that becomes the host
with open(P.PIN_DIR / "pick.lock", "a") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    os.replace(resv, keep)
print(cpus, node, keep)' "$BASHPID" "${RUA_GUARD_SLOT:-1}" 2> "$RUN/pin_default.err") || PICK=
    if [ -n "$PICK" ]; then
      read -r RUA_PIN_CPUS RUA_PIN_NODE PIN_RESV <<< "$PICK"
      export RUA_PIN_CPUS RUA_PIN_NODE
      PIN=(numactl "--physcpubind=$RUA_PIN_CPUS" "--membind=$RUA_PIN_NODE" bash -c 'rm -f "$0"; exec "$@"' "$PIN_RESV")
      echo "pinned by default (launch.sh 12-19): cpus $RUA_PIN_CPUS node $RUA_PIN_NODE" | tee "$RUN/pin_default.txt"
    else
      echo "NOT pinned (launch.sh 12-19): no free cores or the pick failed: $(tail -n 1 "$RUN/pin_default.err" 2>/dev/null)" | tee "$RUN/pin_default.txt"
    fi
  fi
  [ -f "$ENVF" ] && . "$ENVF"
  unset EB_CKPT EB_CKPT_RESUME EMBODIED_GOLD_PLUGINS EB_CLAMPS
  if [ ${#KEEP[@]} -gt 0 ]; then export "${KEEP[@]}"; fi     # RUA_CKPT_KEEP=1 only (see above); EB_CKPT_RESUME stays unset
  export PYTHONDONTWRITEBYTECODE=1 ISAACL5_DEVICE=cpu
  export LD_LIBRARY_PATH=$("$PY" -c "import sysconfig; print(sysconfig.get_path('platlib'))")/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$RH_GPU
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
  export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
  [ -f "$SNAP/gestures/class_table.json" ] && export CHEMLAB_GESTURE_CLASS_TABLE=$SNAP/gestures/class_table.json
  export CHEMLAB_ROOT="$SNAP/chemsim/chemlab"
  cd "$SNAP/chemsim/chemlab"
  exec "${PIN[@]}" $PY "$SNAP/run_frozen.py" "$SNAP" "$HOST_PY" --port "$PORT" --out "$RUN" --trace_dir "$TR" --device cpu \
       --kit_args "--/persistent/physics/numThreads=2 --/plugins/carb.tasking.plugin/threadCount=4" "${EXTRA[@]}" "$@"
) > "$RUN/host.out" 2>&1 &
echo $! > "$RUN/host.pid"
echo $!

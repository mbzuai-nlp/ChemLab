# host2 launcher env file (RH_ENV=<this file>; rua/isaac/launch.sh sources RH_ENV inside the subshell that runs run_frozen.py).
# 1. The launcher's own env file, unchanged (the same EB_* switches as every RUA host).
# 2. HOST_PY: the script run_frozen.py runs.  rua/isaac/launch.sh only runs rua/isaac/<basename of RUA_HOST_SCRIPT>, and no file may be
#    added to rua/isaac (its *.py files are the pilot's host identity); the launcher expands $HOST_PY after sourcing this file, so it is
#    set here.  Everything else of the start is the guard's and the launcher's (lock, card, CPU PhysX, pinning, thread caps, cu13 path).
#    Proposed to the project: a launcher option for a host script outside rua/isaac (then this line goes).
_RUA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"          # this tree, wherever it lies
. "$_RUA/isaac/data/env_1120b.sh"
: "${RUA_BODY:?host2 needs RUA_BODY (unitree_g1d_dex3 | unitree_h2plus)}"
export RUA_BODY
# speed settings (rua/host2/SPEED.md; read in rua/host2/fastpaths.py): passed on when the caller set them, defaults otherwise
export HOST2_IDLE_BATCH HOST2_DRIVE_SLEEP HOST2_WALK_PLACE HOST2_VISION_DIR
# 1 = the arms go around what stands in their straight way, and base folds them first (rua/bodies/_twohand/around.py)
export HOST2_MOVE_AROUND
export HOST2_FAST HOST2_FAST_SHADOW HOST2_ASSET_SLEEP HOST2_CAP_DEFER HOST2_CAP_WRITE HOST2_ACT_FAST HOST2_IDLE_SKIP HOST2_LAB_EVERY HOST2_HAND_READ_NEAR_M HOST2_REACH_CACHE HOST2_CACHE_DIR HOST2_REST_SKIP HOST2_WHERE_CACHE HOST2_REST_WATCH HOST2_BATCH HOST2_RULE_BATCH HOST2_CAP_TOUCH_ONCE HOST2_SNAP_REUSE HOST2_SNAP_SHADOW HOST2_WHERE_FILTER HOST2_WHERE_SHADOW HOST2_CAP_TURN_MEMO HOST2_SNAP_LOG HOST2_SNAP_DELTA HOST2_SLOT_BATCH HOST2_ROOM_KEEP
# scene (rua/host2/room/): HOST2_SCENE unset or 'lab' = the zone-bench lab (default); 'room:lab1' = the L6 lab 1 room with the
# build's task scene placed into it; HOST2_ROOM_START = the room station the body starts at (optional); L6_RUNTIME_RULES = the room's
# runtime rules (l6_runtime.py, default rockers,follow)
export HOST2_SCENE HOST2_ROOM_START L6_RUNTIME_RULES HOST2_ROOM_DUMP HOST2_ROOM_STACK_DIR HOST2_ROOM_CARRIER HOST2_ROOM_PARK_ALL HOST2_ROOM_NO_DEACT
# rest skip (overlay part restskip): the lab's own switch follows the host's setting from the scene build on (the host sets the mode
# again when the body takes the scene over); unset here = the part's default (on)
if [ "${HOST2_FAST:-1}" = 0 ] || [ "${HOST2_REST_SKIP:-1}" = 0 ]; then export EB_REST_SKIP=0
elif [ "${HOST2_FAST_SHADOW:-}" = 1 ]; then export EB_REST_SKIP=shadow; fi
HOST_PY=$_RUA/host2/host.py
# the launcher pins a host only when its caller sets RUA_PIN_CPUS.  rua/host2/start_host2.py is the host2 start that
# does it by default (free cores from rua.isaac.pool.pick_cores, NUMA node 0 first, through the guard); a start without it is said here.
[ -n "${RUA_PIN_CPUS:-}" ] || echo "[host2] this host is NOT pinned to cores (RUA_PIN_CPUS is empty): start it with python -m rua.host2.start_host2" >&2

# run_env.sh (sourced by start_run.sh): read_back FILE NAME.. : every NAME that is not set in the environment gets the value the FILE (declare -p of an earlier
# start) holds for it; a name the file does not know stays unset.
read_back() {
  local file=$1 n v; shift
  [ -f "$file" ] || return 0
  for n in "$@"; do
    [ -n "${!n+x}" ] && continue
    v=$(unset "$n"; . "$file" > /dev/null 2>&1; [ -n "${!n+x}" ] && printf '%sX' "${!n}")
    [ -n "$v" ] && printf -v "$n" '%s' "${v%X}"
  done
  return 0
}
# same_plan RUN : what a second start cannot change.  TASK, SLOTS, STARTS, RUA_TURNS, RUA_OLD_TURNS and RUA_THOUGHT stand in the plan (RUN/fleet.json) since the first start; one of
# them said now with another value would be ignored: one line and exit 1 instead.  Not said, or the same value: nothing.
same_plan() {
  [ -f "$1/fleet.json" ] || return 0
  "${MAT:-python3}" -I - "$1" <<'PY'
import json, os, re, sys
run, said = sys.argv[1], {k: os.environ.get(k, "").replace(" ", "") for k in ("TASK", "SLOTS", "STARTS", "RUA_TURNS", "RUA_OLD_TURNS", "RUA_THOUGHT")}
try:
    plan, first = json.load(open(run + "/fleet.json")), open(run + "/run.env").read() if os.path.isfile(run + "/run.env") else ""
except (OSError, ValueError) as e:
    sys.exit(f"{run}/fleet.json: {e}")
drv, slots = plan.get("driver") or {}, plan.get("slots") or {}
places = str(len({((v.get("driver") or {}).get("task"), v.get("start_verb")) for v in slots.values()}))       # may be fewer than asked for: a short list has not so many
asked = re.search(r'\bSTARTS="?(\d+)', first)
ids = lambda s: {n for x in s.split(",") if x for a, _, b in [x.partition("-")] for n in range(int(a), int(b or a) + 1)}      # noqa: E731
had = {"TASK": drv.get("tasks") or drv.get("task") or "", "SLOTS": ",".join(sorted(slots, key=int)), "STARTS": asked[1] if asked else places, **{k: (drv.get("env") or {}).get(k, "") for k in ("RUA_TURNS", "RUA_OLD_TURNS", "RUA_THOUGHT")}}
same = {"TASK": lambda a, b: sorted(a.split(",")) == sorted(b.split(",")), "SLOTS": lambda a, b: ids(a) == ids(b), "STARTS": lambda a, b: a in (b, places)}
other = [k for k, v in said.items() if v and not same.get(k, str.__eq__)(v, had[k])]
if other:
    n = sorted(ids(had["SLOTS"]))
    had["SLOTS"] = f"{n[0]}-{n[-1]}" if n and n == list(range(n[0], n[-1] + 1)) else had["SLOTS"]
    sys.exit(f"{run} was planned with " + ", ".join(f"{k} {had[k] or '(none)'}, not {said[k]}" for k in other) + f" (fleet.json): leave {' and '.join(other)} out to go on as planned, or take another run folder")
PY
}

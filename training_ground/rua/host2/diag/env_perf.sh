# RH_ENV for host2 with timers (rua/host2/diag/perf_host.py): host2's own env file, then HOST_PY = the timed entry.
HERE=$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" && pwd)
. "$HERE/../env_host2.sh"
export PERF_MODE PERF_NO_OBJ_REPORTS HOST2_FAST_SHADOW
HOST_PY=$HERE/perf_host.py

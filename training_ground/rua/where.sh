# where.sh : where everything lies that is not in the code, for the shell scripts (sourced; rua/where.py says the same for Python and explains the settings).
_code=$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)
CHEMLAB_LAB=${CHEMLAB_LAB:-$(realpath -m "$(dirname "$_code")/lab")}
RUA_CACHE=${RUA_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/rua}
RUA_FROZEN_LAB=${RUA_FROZEN_LAB:-$([ -d "$CHEMLAB_LAB/planner" ] && echo "$CHEMLAB_LAB/planner" || echo "${RH_SNAP:-$CHEMLAB_LAB/snapshot}")}
CHEMLAB_ROOT=${CHEMLAB_ROOT:-$CHEMLAB_LAB/textworld/Chemistry-Sim/chemlab}
CHEMLAB_L6_ROOT=${CHEMLAB_L6_ROOT:-$CHEMLAB_LAB/rooms/l6}
RH_TRACES=${RH_TRACES:-$CHEMLAB_LAB/traces}
RUA_SLOTS_DIR=${RUA_SLOTS_DIR:-$RUA_CACHE/slots}
RL_SIM_PY=${RL_SIM_PY:-$(command -v python3)}
export CHEMLAB_LAB RUA_CACHE RUA_FROZEN_LAB CHEMLAB_ROOT CHEMLAB_L6_ROOT RH_TRACES RUA_SLOTS_DIR RL_SIM_PY
# nvidia_licence || exit 1 : before the first simulator (the question is asked once, at a terminal)
nvidia_licence() {
  case "${OMNI_KIT_ACCEPT_EULA:-}" in YES|yes|Yes|Y|y|1|true) export OMNI_KIT_ACCEPT_EULA=YES; return 0;; esac
  [ -f "$RUA_CACHE/nvidia_licence_accepted" ] || PYTHONDONTWRITEBYTECODE=1 "$RL_SIM_PY" -B "$_code/rua/where.py" licence || return 1
  export OMNI_KIT_ACCEPT_EULA=YES
}

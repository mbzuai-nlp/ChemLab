# RH_ENV for a body's primitives check (rua/host2/diag/prim_check.py): the guard-started launcher runs HOST_PY (set here).
export PRIM_SECTIONS PRIM_BODY PRIM_OUT PRIM_SECTIONS_FLAG PRIM_ARGS
HOST_PY=$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" && pwd)/prim_check.py

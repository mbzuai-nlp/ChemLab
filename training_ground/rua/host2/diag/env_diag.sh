# RH_ENV for the G1-D standing diagnosis (rua/host2/diag/g1d_stand.py): the guard-started launcher runs HOST_PY (set here).
: "${DIAG_VARIANT:?DIAG_VARIANT must be set}"
export DIAG_VARIANT DIAG_STEPS
HOST_PY=$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" && pwd)/g1d_stand.py

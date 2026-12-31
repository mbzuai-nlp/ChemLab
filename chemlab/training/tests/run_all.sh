#!/usr/bin/env bash
# All tests that need no graphics card.   tests/run_all.sh           the quick ones (two to three minutes)
#                                         tests/run_all.sh labs      also those that run the lab (many minutes)
# LAB_PY, VERL_PY and CHEMLAB_ROOT as in settings.sh; tests/patches.sh and the rules need neither.  Those that load the model's
# tokenizer take MODEL, any folder of Qwen3.5.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
[ ! -f "${SETTINGS:-$HERE/settings.sh}" ] || source "${SETTINGS:-$HERE/settings.sh}"
export CUDA_VISIBLE_DEVICES="" TRAINING_DIR=$HERE PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH} CHEMLAB_ROOT=${CHEMLAB_ROOT:-} MODEL=${MODEL:-}
ok=0 bad=0 left=0 without=()
try() {           # try PYTHON FILE ARGS...
  local py=$1 f=$2; shift 2
  local t0=$SECONDS out
  if out=$("$py" "$HERE/tests/$f" "$@" 2>&1); then ok=$((ok + 1)); echo "ok      $f ($((SECONDS - t0)) s)"
  else bad=$((bad + 1)); echo "FAILED  $f"; grep -E "FAIL|Error" <<< "$out" | tail -n 5 | sed 's/^/        /'; fi
}
have() {          # have NAME N: is NAME set?  If not, its N tests are left out, and the last line says so.
  [ -z "${!1:-}" ] || return 0            # (set, but no program: its tests fail, as they should)
  left=$((left + $2)); [[ " ${without[*]:-} " == *" $1 "* ]] || without+=("$1")
  echo "left out: $2 tests, $1 is not set"; return 1
}
try bash patches.sh
for f in rules first_half stall; do try python3 $f.py; done
if have LAB_PY 6; then for f in turn_rewards reward_floor repeat_cost refunds graded_reward records; do try "$LAB_PY" $f.py; done; fi
if have VERL_PY 8; then for f in config context segments agent_loop refill advantage advantage_aligned advantage_weights; do try "$VERL_PY" $f.py; done; fi
if [ "${1:-}" = labs ] && have LAB_PY 5; then
  for f in history grade_solutions graders server; do try "$LAB_PY" $f.py; done; try "$LAB_PY" stall.py --server
fi
names=$(printf ', %s' "${without[@]:-}")
rest=$([ $left = 0 ] || echo ", $left left out (${names:2} not set)")
if [ $bad != 0 ]; then echo "$bad failed, $ok passed$rest"; exit 1; fi
if [ $left = 0 ]; then echo "all $ok passed"; else echo "$ok passed$rest"; fi

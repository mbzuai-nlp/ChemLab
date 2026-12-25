#!/usr/bin/env bash
# All tests that need no graphics card.   tests/run_all.sh           the quick ones (about three minutes)
#                                         tests/run_all.sh labs      also those that run the lab (many minutes)
# LAB_PY, VERL_PY and CHEMLAB_ROOT as in settings.sh; tests/patches.sh and the rules need neither.  Those that load the model's
# tokenizer take MODEL, any folder of Qwen3.5.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
[ ! -f "${SETTINGS:-$HERE/settings.sh}" ] || source "${SETTINGS:-$HERE/settings.sh}"
export CUDA_VISIBLE_DEVICES="" TRAINING_DIR=$HERE PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH} CHEMLAB_ROOT=${CHEMLAB_ROOT:-} MODEL=${MODEL:-}
bad=0
try() {           # try PYTHON FILE ARGS...
  local py=$1 f=$2; shift 2
  local t0=$SECONDS out
  if out=$("$py" "$HERE/tests/$f" "$@" 2>&1); then echo "ok      $f ($((SECONDS - t0)) s)"
  else bad=$((bad + 1)); echo "FAILED  $f"; grep -E "FAIL|Error" <<< "$out" | tail -n 5 | sed 's/^/        /'; fi
}
try bash patches.sh
for f in rules first_half stall; do try python3 $f.py; done
if [ -x "${LAB_PY:-}" ]; then for f in turn_rewards reward_floor repeat_cost refunds graded_reward records; do try "$LAB_PY" $f.py; done
else echo "left out: LAB_PY is not set"; fi
if [ -x "${VERL_PY:-}" ]; then for f in config context segments agent_loop refill advantage advantage_aligned advantage_weights; do try "$VERL_PY" $f.py; done
else echo "left out: VERL_PY is not set"; fi
if [ "${1:-}" = labs ]; then for f in history grade_solutions graders server; do try "$LAB_PY" $f.py; done; try "$LAB_PY" stall.py --server; fi
[ $bad = 0 ] && echo "all passed" || { echo "$bad failed"; exit 1; }

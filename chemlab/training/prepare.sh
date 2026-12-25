#!/usr/bin/env bash
# Make the task files of a training: which tasks it practises, which it is judged on, and where the expert starts begin.
#   ./prepare.sh                 for train.sh and evaluate.sh (the third part replays about 390 recorded solutions: an hour or more)
#   ./prepare.sh small           for small.sh (a minute)
# Settings: LAB_PY, VERL_PY, WORK; FAMILIES (30: kinds of L4 experiments), PER_FAMILY (13: variants of each), SEED (1), JOBS (6: replays
# at a time).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_lab; need_work
need_python VERL_PY "veRL's Python, see install.sh" pandas
SET=${1:-full}
case $SET in full|small) ;; *) die "usage: prepare.sh [full|small]" ;; esac
D=$WORK/data
"$LAB_PY" "$HERE/make_data.py" draw "$D" --set "$SET" --families "${FAMILIES:-30}" --per-family "${PER_FAMILY:-13}" --seed "${SEED:-1}"
"$VERL_PY" "$HERE/make_data.py" write "$D" --set "$SET"
[ "$SET" = full ] || exit 0
for s in train val; do
  "$LAB_PY" "$HERE/build_prefix_cuts.py" --ids "$D/$s.ids.json" --out "$D/$s.prefix_cuts.json" --cache "$WORK/cuts_cache" -j "${JOBS:-6}"
done

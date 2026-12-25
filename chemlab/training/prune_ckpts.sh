#!/usr/bin/env bash
# Keep only the KEEP newest checkpoints of ONE training while it runs, and once after it (train.sh starts this when KEEP_CKPTS is set;
# veRL's own option for it has no effect here).
#   prune_ckpts.sh CKPT_DIR KEEP TRAINER_PID [KEEP_STEPS] [KEEP_FILE]
#     KEEP_STEPS  steps that are never deleted, e.g. 100,150        KEEP_FILE  the same, one step a line, read anew each minute
# Deletes only folders global_step_N in CKPT_DIR that are fully saved and older than the KEEP newest.
set -u
DIR=$1; KEEP=$2; PID=$3; KEEP_STEPS=",${4:-},"; KEEP_FILE=${5:-}
prune() {
  [ -f "$DIR/latest_checkpointed_iteration.txt" ] || return
  latest=$(cat "$DIR/latest_checkpointed_iteration.txt")
  mapfile -t steps < <(ls -d "$DIR"/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | awk -v l="$latest" '$1<=l')
  n=${#steps[@]}
  for ((i=0; i<n-KEEP; i++)); do
    case "$KEEP_STEPS" in *",${steps[$i]},"*) continue;; esac
    [ -n "$KEEP_FILE" ] && [ -f "$KEEP_FILE" ] && grep -qx "${steps[$i]}" "$KEEP_FILE" && continue
    echo "[$(date '+%m-%d %H:%M:%S')] prune $DIR/global_step_${steps[$i]} (latest $latest, keep $KEEP)"
    rm -rf -- "$DIR/global_step_${steps[$i]}"
  done
}
while kill -0 "$PID" 2>/dev/null; do prune; sleep 60; done
prune

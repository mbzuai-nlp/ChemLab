#!/usr/bin/env bash
# A small first try on ONE card: Qwen3.5-4B, short episodes, the lab's plain reward (configs/small.yaml).  It shows that everything
# is in place; it is not the training of the 9B model.  First: settings.sh, install.sh, prepare.sh small.
#   ./small.sh look [veRL overrides]     only judge the model on 32 tasks
#   ./small.sh train [veRL overrides]    judge, STEPS steps (4), judge again
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
MODE=${1:-look}; shift || true
case $MODE in look) ARGS=(trainer.val_only=true) ;; train) ARGS=(trainer.total_training_steps="${STEPS:-4}" trainer.test_freq="${STEPS:-4}" trainer.save_freq="${STEPS:-4}") ;;
  *) die "usage: small.sh look|train" ;; esac
need_trainer
[ "$NGPU" = 1 ] || die "GPUS=$GPUS: small.sh works on one card."
[ "$ENV_N" -le 64 ] || ENV_N=64
D=$WORK/data
[ -f "$D/small_train.parquet" ] && [ -f "$D/small_val.parquet" ] || die "No $D/small_train.parquet: run prepare.sh small first."
NAME=$(date +%m%d_%H%M%S)_small_$MODE
OUT=$WORK/results/$NAME; mkdir -p "$OUT"
echo "results: $OUT"
start_server "$OUT"
export CHEMLAB_MAX_EPISODE_WALL_S=300      # as in train.sh: an episode that only sleeps is ended after 5 minutes
run_trainer "$OUT" "$NAME" small data.train_files="$D/small_train.parquet" data.val_files="$D/small_val.parquet" "${ARGS[@]}" "$@"

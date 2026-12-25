#!/usr/bin/env bash
# Train the 9B model (configs/train.yaml).  First: settings.sh, install.sh, prepare.sh.
#   ./train.sh [veRL overrides, e.g. actor_rollout_ref.actor.optim.lr=1.5e-6]
# Settings beside settings.sh:
#   STEPS (200)             number of steps, counted from the first step ever when it goes on from a checkpoint
#   SAVE_EVERY (10)         a checkpoint every so many steps
#   KEEP_CKPTS (0 = all)    keep only the newest ones; older ones of THIS training are deleted while it runs
#   RESUME_FROM             a folder .../global_step_N to go on from.  It loads only on as many cards as it was saved with; on another
#                           number of cards merge it (evaluate.sh does) and give the merged folder as MODEL
#   CURRICULUM              curriculum.json of the earlier training (its results folder), to go on with
#   STALL (4:200)           an L4 episode ends after 200 turns without progress; empty = never
#   HALF_SHARE (0)          share of the groups with a late expert start that practise the first half of the task from scratch instead
# Results: $WORK/results/<time>_train (train_report.py makes a table of them), checkpoints: $WORK/ckpt/<time>_train.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_trainer
[ $((NGPU % 2)) = 0 ] || die "GPUS=$GPUS: the training needs an even number of cards (two share one long row)."
D=$WORK/data
for f in train.parquet train.pool.json train.prefix_cuts.json val.parquet; do [ -f "$D/$f" ] || die "No $D/$f: run prepare.sh first."; done
RESUME=(trainer.resume_mode=disable)
if [ -n "${RESUME_FROM:-}" ]; then
  [ -d "$RESUME_FROM/actor" ] || die "RESUME_FROM=$RESUME_FROM holds no folder actor: it must be a checkpoint .../global_step_N."
  RESUME=(trainer.resume_mode=resume_path trainer.resume_from_path="$RESUME_FROM")
fi
CUR=()
if [ -n "${CURRICULUM:-}" ]; then
  [ -f "$CURRICULUM" ] || die "CURRICULUM=$CURRICULUM is not there."
  CUR=(--curriculum-init "$CURRICULUM")
fi
STALL=${STALL-4:200}; [ -z "$STALL" ] || CUR+=(--stall-turns "$STALL@train_l4_scratch")
[ "${HALF_SHARE:-0}" = 0 ] || CUR+=(--half-share "$HALF_SHARE")
NAME=$(date +%m%d_%H%M%S)_train
OUT=$WORK/results/$NAME; mkdir -p "$OUT"
echo "results: $OUT"
start_server "$OUT" "${SERVER_ARGS[@]}" --pool "$D/train.pool.json" --forget-every 0 --forget-first 0 \
    --prefix-cut progress --prefix-cut-table "$D/train.prefix_cuts.json" "${CUR[@]}"
python3 "$HERE/sglang_metrics_poll.py" "$OUT/sglang_metrics.jsonl" --every 10 --pid-root $$ & POLL_PID=$!
[ "${KEEP_CKPTS:-0}" = 0 ] || { "$HERE/prune_ckpts.sh" "$WORK/ckpt/$NAME" "$KEEP_CKPTS" $$ >> "$WORK/logs/$NAME.prune.log" 2>&1 & PRUNE_PID=$!; }
export "${AGENT_ENV[@]}" CHEMLAB_ROLLOUT_STATE_FILE="$OUT/rollout_state"
run_trainer "$OUT" "$NAME" train data.train_files="$D/train.parquet" data.val_files="$D/val.parquet" trainer.n_gpus_per_node=$NGPU \
    trainer.total_training_steps="${STEPS:-200}" trainer.save_freq="${SAVE_EVERY:-10}" \
    trainer.v1.sampler.sampler_kwargs.kv_metrics_file="$OUT/sglang_metrics.jsonl" "${RESUME[@]}" "$@"

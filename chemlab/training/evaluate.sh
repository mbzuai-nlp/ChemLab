#!/usr/bin/env bash
# Judge one model on tasks it never practised: 26 L4 experiments, each from scratch and from an expert's half-way point, 4 episodes each
# (208 episodes), and 26 tasks of L1 to L3 once.
#   ./evaluate.sh MODEL_FOLDER          a model in Hugging Face form
#   ./evaluate.sh .../global_step_N     a checkpoint of train.sh: merged first (on the processors) into global_step_N/merged
# Works on every card of GPUS; ENV_N: 60 lab processes a card are enough.  Results: $WORK/results/<time>_evaluate, the table is report.md.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
M=${1:?a model folder or a checkpoint .../global_step_N}; shift
if [ -d "$M/actor" ]; then
  need_python VERL_PY "veRL's Python, see install.sh" verl
  if [ ! -f "$M/merged/config.json" ]; then
    echo "merging $M/actor"
    rm -rf "$M/merged.part"
    CUDA_VISIBLE_DEVICES="" "$VERL_PY" -m verl.model_merger merge --backend fsdp --local_dir "$M/actor" --target_dir "$M/merged.part" \
      || die "The checkpoint could not be merged."
    mv "$M/merged.part" "$M/merged"
  fi
  M=$M/merged
fi
MODEL=$M
need_trainer
D=$WORK/data
for f in val.parquet val.prefix_cuts.json train.pool.json; do [ -f "$D/$f" ] || die "No $D/$f: run prepare.sh first."; done
NAME=$(date +%m%d_%H%M%S)_evaluate
OUT=$WORK/results/$NAME; mkdir -p "$OUT"
echo "results: $OUT"
start_server "$OUT" "${SERVER_ARGS[@]}" --pool "$D/train.pool.json" --forget-every 0 --forget-first 1 \
    --prefix-cut progress --prefix-cut-table "$D/val.prefix_cuts.json"
export "${AGENT_ENV[@]}" CHEMLAB_VAL_WALL_S=86400
rc=0
run_trainer "$OUT" "$NAME" evaluate data.train_files="$D/val.parquet" data.val_files="$D/val.parquet" trainer.n_gpus_per_node=$NGPU \
    trainer.validation_data_dir="$OUT/conversations" "$@" || rc=$?
"$VERL_PY" "$HERE/eval_report.py" "$OUT" | tee "$OUT/report.md"
exit $rc

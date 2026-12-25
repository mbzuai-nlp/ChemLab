# Sourced by prepare.sh, train.sh, evaluate.sh and small.sh: the settings with their checks, the start of the environment server and of
# the trainer.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TRAINING_DIR=$HERE

die() { echo "$*" >&2; exit 1; }

SETTINGS=${SETTINGS:-$HERE/settings.sh}
[ -f "$SETTINGS" ] || die "No settings at $SETTINGS: copy settings.example.sh to settings.sh and fill it in."
source "$SETTINGS"

need() {          # need NAME WHAT: the setting must have a value
  [ -n "${!1:-}" ] || die "The setting $1 is empty: $2 (settings.sh)."
}
need_python() {   # need_python NAME WHAT MODULE
  need "$1" "$2"
  [ -x "${!1}" ] || die "$1=${!1} is not a program that can be started: $2."
  "${!1}" -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('$3') is None)" || die "$1=${!1} has no module $3: $2."
}
need_lab() {
  need_python LAB_PY "the Python that runs the lab, with the packages of its requirements.txt" numpy
  CHEMLAB_ROOT=$(CHEMLAB_ROOT=${CHEMLAB_ROOT:-} "$LAB_PY" -c "import sys; sys.path.insert(0, '$HERE'); import lab_path; print(lab_path.chemlab_root())") || exit 1
  export CHEMLAB_ROOT
}
need_work() {
  need WORK "a folder for task files, checkpoints, logs and results"
  mkdir -p "$WORK/data" "$WORK/logs" "$WORK/results"
}
need_trainer() {
  need_lab; need_work
  need_python VERL_PY "veRL's Python, see install.sh" verl
  need MODEL "a model folder in Hugging Face form"
  [ -f "$MODEL/config.json" ] || die "MODEL=$MODEL holds no config.json: it must be a model folder in Hugging Face form."
  [ -d "${CUDA_HOME:-}" ] || die "CUDA_HOME=${CUDA_HOME:-} is not a folder: the CUDA toolkit of the machine."
  [ ${#RAY_TMPDIR} -le 37 ] || die "RAY_TMPDIR=$RAY_TMPDIR is too long (${#RAY_TMPDIR} letters, at most 37): Ray's sockets would not fit."
  CHECK_ONLY=1 VERL_PY="$VERL_PY" "$HERE/patches/apply.sh" > "$WORK/logs/patches.txt" 2>&1 \
    || die "veRL has not all the patches this training needs (see $WORK/logs/patches.txt): run patches/apply.sh or install.sh."
  NGPU=$(tr ',' '\n' <<< "$GPUS" | grep -c .)
  export CUDA_VISIBLE_DEVICES=$GPUS CUDA_HOME RAY_TMPDIR TOKENIZERS_PARALLELISM=false MODEL
  export PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH}
  export PATH=$(dirname "$VERL_PY"):$PATH          # SGLang compiles kernels with the ninja of this environment
  mkdir -p "$RAY_TMPDIR"
}

# What the agent loop does (chemlab_agent_loop.py), the same in training and in evaluation: segments of 16,384 answer tokens, at most 4 of
# an episode trained, 1,024 tokens a turn, 5 minutes of active time for L1 to L3 and an hour for L4, the last 12 turns in full and
# older ones as one line, replies of at most 4,000 characters (12,000 for help, describe and list).
AGENT_ENV=(CHEMLAB_GRADED=1 CHEMLAB_SEG_TOKENS=16384 CHEMLAB_MAX_TRAIN_SEGMENTS=4 CHEMLAB_SEGMENT_SELECT=uniform
    CHEMLAB_MAX_EPISODE_WALL_S=300 CHEMLAB_MAX_EPISODE_WALL_S_BY_LEVEL=1:300,2:300,3:300,4:3600
    CHEMLAB_MAX_TOKENS_PER_TURN=1024 CHEMLAB_EXACT_SAMPLING=1 CHEMLAB_CUT_REPLY_MSG=1
    CHEMLAB_VAL_WALL_S=3600 CHEMLAB_VAL_NO_CALL_STREAK=3 CHEMLAB_RESET_WAIT_S=172800
    CHEMLAB_LONG_TAG=train_l4_scratch CHEMLAB_LONG_WALL_S=3600
    CHEMLAB_KEEP_FULL_TURNS=12 CHEMLAB_REF_MAX_CHARS=24000 CHEMLAB_STUB_SUMMARY_CHARS=1000
    CHEMLAB_PROMPT_OBS_FACT=1 CHEMLAB_OBS_CHARS=4000 CHEMLAB_DOC_OBS_CHARS=12000)

# The rules of the environment server (env_server.py --help says what each one does), the same in training and in evaluation.
SERVER_ARGS=(--turn-rewards --graded --max-turns 1:101,2:151,3:151,4:301 --val-max-turns 1:101,2:151,3:151,4:501
    --long-tags train_l4_scratch --doc-max-obs-chars 12000 --repeat-cost 0.005 --rb-refund-mode penalties --rb-pen-cap 0.02,0.25
    --rb-forced-pass-scale 0.8 --reply-style compact --fixed-start-tag dev_l4_half:0.5 --curriculum-ladder 0,0.25,0.5,0.75
    --cmd-timeout-s 120 --prefix-cmd-timeout-s 600)

SERVER_PID=; POLL_PID=; PRUNE_PID=
stop_all() { local p; for p in $POLL_PID $PRUNE_PID $SERVER_PID; do kill "$p" 2>/dev/null || true; done; }
trap stop_all EXIT

start_server() {  # start_server OUT ARGS...: waits until it answers
  local out=$1; shift
  export CHEMLAB_ENV_URL=http://127.0.0.1:$ENV_PORT
  ! curl -sf "$CHEMLAB_ENV_URL/health" > /dev/null || die "Something already answers on port $ENV_PORT: choose another ENV_PORT."
  CUDA_VISIBLE_DEVICES="" "$LAB_PY" "$HERE/env_server.py" --port "$ENV_PORT" --n "$ENV_N" --log "$out/episodes.jsonl" "$@" \
      > "$out/env_server.log" 2>&1 &
  SERVER_PID=$!
  local i
  for i in $(seq 300); do
    curl -sf "$CHEMLAB_ENV_URL/health" > /dev/null && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  tail -n 20 "$out/env_server.log" >&2
  die "The environment server did not start (see $out/env_server.log)."
}

run_trainer() {   # run_trainer OUT NAME CONFIG OVERRIDES...: returns the trainer's exit code
  local out=$1 name=$2 config=$3 rc=0; shift 3
  export VERL_FILE_LOGGER_PATH=$out/metrics.jsonl
  echo "log: $WORK/logs/$name.log"
  "$VERL_PY" -m verl.trainer.main_ppo --config-path "$HERE/configs" --config-name "$config" "hydra.searchpath=[pkg://verl.trainer.config]" \
      trainer.experiment_name="$name" trainer.default_local_dir="$WORK/ckpt/$name" "$@" > "$WORK/logs/$name.log" 2>&1 || rc=$?
  "$VERL_PY" "$HERE/summarize.py" "$out" || true
  [ $rc = 0 ] || echo "the trainer ended with code $rc; the last lines of its log:" >&2
  [ $rc = 0 ] || tail -n 20 "$WORK/logs/$name.log" >&2
  return $rc
}

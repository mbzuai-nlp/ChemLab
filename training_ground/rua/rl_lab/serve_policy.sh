#!/usr/bin/env bash
# Serve the RL policy: the base model (RL_MODEL, default Qwen3.5-9B) + LoRA adapters kept beside it (SGLang's own LoRA serving), swapped while the rollouts go on.
# Same flags as rua/vlm/serve_qwen.sh, served name = the model folder's name; the client (rua/rl_lab/policy.py) asks for the newest adapter.
#
#   rua/rl_lab/serve_policy.sh start CARD [RUN/it_0007]   (none = an adapter that changes nothing, "it_0000": the base model)
#   rua/rl_lab/serve_policy.sh load RUN/it_0008           (hot: ~1 s, nobody waits; requests in flight end on the policy they began with)
#   rua/rl_lab/serve_policy.sh check RUN/it_0008          (does the server compute what the trainer computed?)
#   rua/rl_lab/serve_policy.sh stop                       (kills only the PID recorded in the pid file + its session children)
#   rua/rl_lab/serve_policy.sh status
# The way of the 12-21 pilot, merged weights: start with QWEN_LORA=0 and an adapter folder; reload [ADAPTER_DIR|base] (merge 25-70 s + 4 s,
# small updates are rounded into bf16 weights, replies in flight change policy in the middle).
#
# Why a wrapper and not serve_qwen.sh itself: serve_qwen.sh refuses a card that has ANY process on it (a simulator may share
# card 7).  This script launches with the identical server flags but only checks that enough memory is free on the card.
# Env: QWEN_PORT (18980), QWEN_MEM (0.45), QWEN_CTX (262144), QWEN_MAX_RUNNING (256), QWEN_MAMBA (300), QWEN_CHUNK (16384),
#      QWEN_EXTRA (more flags), RL_CKPT = the run folder, must be set (its files: RL_CKPT/server_PORT/), RL_KEEP_MERGED (2),
#      RUA_SGLANG_SPEED (1 = load sglang_plugin/, SGLang's own plugin interface; 0 = SGLang as installed),
#      QWEN_LORA (1), QWEN_LORA_RANK (32 = the trainer's --rank), QWEN_LORA_SLOTS (3 = adapters loaded at a time).
#      RL_MODEL = the model that is trained, RL_SERVE_MODEL = other weights of the same model to serve (its FP8 copy); defaults by size: rl_model.py.
#      QWEN_DRAFT (27B: 3, 9B: 0) = tokens the model's own draft layer proposes per pass (speculative decoding, NEXTN: the same distribution, 2.7 tokens a pass; with QWEN_TOKENS only:
#      without a said number of tokens SGLang fills the card).  RUA_SGLANG_PICTURES (cpu; card = SGLang's own way), QWEN_THREADS (8).
#      RUA_SGLANG_AHEAD (16) = the words in front of the first picture that belong to this turn only, in tokens: the state is kept in front of them (128 with the close view, whose caption has 65 to 118).
#      QWEN_TOKENS (none; Qwen3.8-27B: 220000) = tokens of the KV cache said outright; then QWEN_MEM has no say (it is a share of what is free on the card).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUA="$(dirname "$HERE")"
[[ -n "${RL_CKPT:-}" ]] || { echo "serve_policy.sh: RL_CKPT is not set: RL_CKPT=/path/to/run_folder rua/rl_lab/serve_policy.sh ${1:-status} .." >&2; exit 2; }
PY=${RL_TRAIN_PY:-}; [[ -n "$PY" || "${1:-status}" == start ]] || PY=$(command -v python3)
[[ -n "$PY" ]] || { echo "serve_policy.sh: RL_TRAIN_PY is not set: the Python of the policy server (requirements_train.txt)" >&2; exit 2; }
KEPT="$RL_CKPT/server_${QWEN_PORT:-18980}/server.env"
[[ -z "${RL_MODEL:-}" && "${1:-status}" != start && -s "$KEPT" ]] && RL_MODEL="$(sed -n 's/^RL_MODEL=//p' "$KEPT")"       # load, check, stop: the model of the server that runs
[[ -n "${RL_MODEL:-}" || "${1:-status}" != start ]] || { echo "serve_policy.sh: RL_MODEL is not set: the folder of the model" >&2; exit 2; }
export RL_MODEL="${RL_MODEL:-}"
export RL_SERVE_MODEL="${RL_SERVE_MODEL:-$RL_MODEL}"
BASE="$RL_MODEL"
NAME="$(basename "$BASE")"
if [[ -n "$RL_MODEL" ]]; then eval "$("$PY" -B "$HERE/rl_model.py" serve)"; else D_CTX=0 D_MEM=0.45 D_MAXRUN=1 D_MAMBA= D_TOKENS= D_DRAFT=0 D_WEIGHTS_MB=0 D_KV_KB=0 D_STATE_MB=0; fi     # no model noted: nothing ran here                     # D_CTX D_MEM D_MAXRUN D_MAMBA D_TOKENS: this model's defaults; D_WEIGHTS_MB D_KV_KB D_STATE_MB: its sizes
CKPT="$RL_CKPT"
PORT="${QWEN_PORT:-18980}"
CTX="${QWEN_CTX:-$D_CTX}"
MEM="${QWEN_MEM:-$D_MEM}"
MAXRUN="${QWEN_MAX_RUNNING:-$D_MAXRUN}"
QWEN_MAMBA="${QWEN_MAMBA-$D_MAMBA}"
TOKENS="${QWEN_TOKENS-$D_TOKENS}"
[[ -n "$TOKENS" ]] && MEM="$D_MEM"
DRAFT="${QWEN_DRAFT:-$D_DRAFT}"
[[ "$DRAFT" != 0 && -z "$TOKENS" ]] && { echo "QWEN_DRAFT needs QWEN_TOKENS (without it SGLang takes the whole card for the two caches)"; exit 2; }
CHUNK="${QWEN_CHUNK:-16384}"
KEEP="${RL_KEEP_MERGED:-2}"
LORA="${QWEN_LORA:-1}"
RANK="${QWEN_LORA_RANK:-32}"
SLOTS="${QWEN_LORA_SLOTS:-3}"
DIR="$CKPT/server_$PORT"
PIDF="$DIR/server.pid"
LOG="$DIR/server.log"
mkdir -p "$DIR" "$CKPT/merged"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=${PYTHONPYCACHEPREFIX:-${RUA_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/rua}/pycache} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

runs() { [[ -s "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }                         # the noted process lives, whatever it is
began() { sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | cut -d' ' -f20; }                    # when, counted from the machine's start
alive() {   # ... and is this server: a number is given out again after its process has ended
  runs || return 1
  local p; p=$(cat "$PIDF")
  [[ "$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null) " == *"sglang.launch_server "*"--port $PORT "* ]] || return 1
  [[ ! -s "$DIR/server.began" || "$(cat "$DIR/server.began")" == "$p $(began "$p")" || "$(cut -d' ' -f1 "$DIR/server.began")" != "$p" ]]       # (a note of another number is an older start's)
}
port_free() { ! ss -ltn "( sport = :$PORT )" 2>/dev/null | grep -q ":$PORT"; }

stop_server() {
  [[ -s "$PIDF" ]] || { echo "not running"; return 0; }
  local PID KIDS
  PID=$(cat "$PIDF")
  if runs && ! alive && [[ "$(sed 's/.*) //' "/proc/$PID/stat" 2>/dev/null | cut -c1)" != Z ]]; then
    echo "not running: the noted process $PID is another program now ($(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null | cut -c1-120)): left alone"; rm -f "$PIDF"; return 0
  fi
  # its workers: the processes of the session it was started in; when it died without them (they keep the card's memory) only what is sglang's
  KIDS=$(ps -eo pid=,sid=,args= | awk -v s="$PID" -v a="$(alive && echo 1 || echo 0)" '$2==s && $1!=s && (a==1 || /sglang|multiprocessing/) {print $1}' | tr '\n' ' ')
  if ! alive && [[ -z "${KIDS// /}" ]]; then echo "not running"; rm -f "$PIDF"; return 0; fi
  kill -TERM "$PID" $KIDS 2>/dev/null || true
  for _ in $(seq 1 30); do runs || break; sleep 1; done
  for k in $PID $KIDS; do kill -0 "$k" 2>/dev/null && kill -KILL "$k" 2>/dev/null || true; done
  # wait until the card memory of our processes is released (no pid of the session left)
  for _ in $(seq 1 30); do
    local left=0; for k in $PID $KIDS; do kill -0 "$k" 2>/dev/null && left=1; done
    [[ $left == 0 ]] && break; sleep 1
  done
  rm -f "$PIDF"
  echo "$(date '+%F %T') stop pid=$PID kids=[$KIDS]" >> "$LOG"
  echo "stopped pid $PID ${KIDS:+(children $KIDS)}"
}

resolve_model() {   # $1 = adapter dir or "" / "base" -> sets MODEL (merges the adapter once; keeps the newest $KEEP merges)
  local ADAPTER="${1:-}" TAG t0
  MODEL="$BASE"; POLICY_NAME=base
  [[ -z "$ADAPTER" || "$ADAPTER" == base ]] && return 0
  [[ -d "$ADAPTER/adapter" ]] && ADAPTER="$ADAPTER/adapter"
  [[ -f "$ADAPTER/adapter_config.json" ]] || { echo "no adapter_config.json in $ADAPTER"; exit 2; }
  ADAPTER="$(cd "$ADAPTER" && pwd)"
  POLICY_NAME="$ADAPTER"
  TAG=$(echo -n "$ADAPTER" | sha1sum | cut -c1-12)
  MODEL="$CKPT/merged/$TAG"
  if [[ ! -f "$MODEL/MERGED_OK" ]]; then
    t0=$(date +%s.%N)
    "$PY" "$HERE/merge_lora.py" --adapter "$ADAPTER" --base "$BASE" --out "$MODEL"
    echo "merged in $(echo "$(date +%s.%N) - $t0" | bc) s -> $MODEL"
  fi
  touch "$MODEL"
  ls -1dt "$CKPT"/merged/*/ 2>/dev/null | tail -n +$((KEEP + 1)) | while read -r old; do
    [[ "$(cd "$old" && pwd)" == "$MODEL" ]] || rm -rf "$old"
  done
}

case "${1:-status}" in
  start)
    CARD="${2:?usage: start CARD [ADAPTER_DIR]}"
    ADAPTER="${3:-}"
    env -u RUA_GPU_POLICY_TEST -u RUA_GPU_POLICY_NOW -u RUA_GPU_POLICY_FILE bash "$RUA/gpu_policy.sh" allowed "$CARD" \
      || { echo "card $CARD is outside the cards RUA may use now"; exit 2; }
    if alive; then echo "already running: pid $(cat "$PIDF") model $(cat "$DIR/server.model" 2>/dev/null) - stop first"; exit 2; fi
    for _ in $(seq "${QWEN_PORT_WAIT_S:-60}"); do port_free && break; sleep 1; done      # a server that just died keeps its port for some seconds; a second try of the caller costs 100 s
    port_free || { echo "port $PORT is in use"; exit 2; }
    if [[ "$LORA" == 1 ]]; then
      MODEL="$RL_SERVE_MODEL"
      if [[ -z "$ADAPTER" ]]; then
        ADAPTER="$(dirname "$DIR")/it_0000"
        [[ -f "$ADAPTER/adapter_srv/adapter_model.safetensors" ]] || "$PY" -B "$HERE/serving.py" zero "$ADAPTER" >> "$LOG" 2>&1
      fi
      [[ -f "$ADAPTER/adapter_srv/adapter_model.safetensors" ]] || { echo "no adapter_srv/ in $ADAPTER"; exit 2; }
      ADAPTER="$(cd "$ADAPTER" && pwd)"; POLICY_NAME="$ADAPTER"
    else
      resolve_model "$ADAPTER"
    fi
    # memory check instead of serve_qwen.sh's "empty card" check: the static pool + ~6 GB of activations/cuda graphs must fit
    TOTAL=$(nvidia-smi -i "$CARD" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')
    FREE=$(nvidia-smi -i "$CARD" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    NEED=$(echo "$TOTAL * $MEM + 6144" | bc | cut -d. -f1)
    [[ -n "$TOKENS" ]] && NEED=$(( D_WEIGHTS_MB + TOKENS * D_KV_KB / 1024 + (${QWEN_MAMBA:-0} + 1) * D_STATE_MB + 8192 ))       # weights + the two pools + graphs and activations
    [[ -n "$TOKENS" && "$DRAFT" != 0 ]] && NEED=$(( NEED + D_WEIGHTS_MB / 9 + MAXRUN * (DRAFT + 1) * D_STATE_MB ))       # the draft layer's weights, and a state for every token it proposes
    [[ "$FREE" -ge "$NEED" ]] || { echo "card $CARD: $FREE MiB free < $NEED MiB needed (QWEN_MEM=$MEM)"; nvidia-smi -i "$CARD" --query-compute-apps=pid,used_memory --format=csv; exit 2; }
    ARGS=(--model-path "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT"
          --context-length "$CTX" --mem-fraction-static "$MEM" --max-running-requests "$MAXRUN"
          --chunked-prefill-size "$CHUNK" --enable-multimodal --reasoning-parser qwen3 --enable-metrics --enable-cache-report
          --log-level info)
    [[ -n "${QWEN_MAMBA:-}" ]] && ARGS+=(--max-mamba-cache-size "$QWEN_MAMBA")
    [[ -n "$TOKENS" ]] && ARGS+=(--max-total-tokens "$TOKENS")
    [[ "$LORA" == 1 ]] && ARGS+=(--enable-lora --lora-paths "$(basename "$ADAPTER")=$ADAPTER/adapter_srv" --max-lora-rank "$RANK" --max-loaded-loras "$SLOTS" --max-loras-per-batch "$SLOTS")
    [[ "$DRAFT" != 0 ]] && ARGS+=(--speculative-algorithm NEXTN --speculative-num-steps "$DRAFT" --speculative-eagle-topk 1 --speculative-num-draft-tokens $((DRAFT + 1)))
    # shellcheck disable=SC2206
    [[ -n "${QWEN_EXTRA:-}" ]] && ARGS+=($QWEN_EXTRA)
    echo "$(date '+%F %T') start card=$CARD adapter=${ADAPTER:-none} ${ARGS[*]}" >> "$LOG"
    export RUA_SGLANG_SPEED="${RUA_SGLANG_SPEED:-1}" RUA_SGLANG_AHEAD="${RUA_SGLANG_AHEAD:-16}"
    export OMP_NUM_THREADS="${QWEN_THREADS:-8}"        # not one per processor of the machine: pictures wait for the last of 96 threads while the simulators hold the cores
    if [[ "$RUA_SGLANG_SPEED" != 0 ]]; then
      export PYTHONPATH="$HERE/sglang_plugin${PYTHONPATH:+:$PYTHONPATH}"
      [[ "${RUA_SGLANG_PICTURES:-cpu}" == cpu ]] && ARGS+=(--mm-processor-worker-num 4)       # the plugin cuts the pictures on the processor: four at a time, beside the main process
      [[ "$LORA" == 1 && "$RUA_SGLANG_SPEED" == 1 ]] && { export SGLANG_LORA_CONFIG_DIR="$HERE/sglang_plugin"; ARGS+=(--max-lora-chunk-size 128); }      # block sizes tuned for rank 32
    fi
    PATH="$(dirname "$PY"):$PATH" CUDA_VISIBLE_DEVICES="$CARD" SGLANG_DISABLE_REQUEST_LOGGING=1 \
      setsid nohup "$PY" -m sglang.launch_server "${ARGS[@]}" >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo "$! $(began $!)" > "$DIR/server.began"
    echo "$CARD" > "$DIR/server.card"
    printf '%s\n' "RL_MODEL=$RL_MODEL" "RL_SERVE_MODEL=$RL_SERVE_MODEL" "QWEN_TOKENS=$TOKENS" "QWEN_CTX=$CTX" "QWEN_MEM=$MEM" "QWEN_MAX_RUNNING=$MAXRUN" "QWEN_MAMBA=$QWEN_MAMBA" "QWEN_DRAFT=$DRAFT" "QWEN_CHUNK=$CHUNK" "QWEN_LORA=$LORA" "QWEN_LORA_RANK=$RANK" \
      "QWEN_LORA_SLOTS=$SLOTS" "QWEN_EXTRA=${QWEN_EXTRA:-}" "RUA_SGLANG_AHEAD=${RUA_SGLANG_AHEAD:-16}" > "$DIR/server.env"          # loop.py starts it again with the same settings
    echo "$POLICY_NAME" > "$DIR/server.model"
    t0=$(date +%s)
    echo "started pid $(cat "$PIDF") on card $CARD, port $PORT, model $MODEL; waiting for /health ..."
    for _ in $(seq 1 750); do                                 # the 27B: 4-6 minutes when the machine is busy (graphs of the prefill)
      if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "ready after $(( $(date +%s) - t0 )) s: http://127.0.0.1:$PORT/v1 model=$NAME policy=$POLICY_NAME"; exit 0; fi
      runs || { echo "server died; see $LOG"; tail -20 "$LOG"; exit 1; }
      sleep 2
    done
    echo "not ready after $(( $(date +%s) - t0 )) s; see $LOG"; exit 1 ;;
  reload)
    # hot switch (no restart): merge if needed, then SGLang /update_weights_from_disk; the next requests use the new weights
    # (in-flight requests are not aborted: call it between rollout phases).  Falls back to stop + start if the reload fails.
    # works on any SGLang server on $QWEN_PORT (also one started by rua/vlm/serve_qwen.sh); restart fallback only for our own
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo "no server answers on port $PORT - use start"; exit 2; }
    resolve_model "${2:-}"
    t0=$(date +%s.%N)
    R=$(curl -s -m 600 -X POST "http://127.0.0.1:$PORT/update_weights_from_disk" -H 'Content-Type: application/json' \
          -d "{\"model_path\": \"$MODEL\", \"weight_version\": \"$(basename "$MODEL")\"}" || true)
    if echo "$R" | grep -q '"success":true'; then
      echo "$POLICY_NAME" > "$DIR/server.model"
      echo "$(date '+%F %T') reload $MODEL ($POLICY_NAME)" >> "$LOG"
      echo "reloaded in $(echo "$(date +%s.%N) - $t0" | bc) s: policy=$POLICY_NAME"
    else
      echo "hot reload failed ($R)"
      alive || exit 1
      echo "restarting our server"
      CARD=$(cat "$DIR/server.card"); stop_server; exec "$0" start "$CARD" "${2:-}"
    fi ;;
  load|check)
    "$PY" -B "$HERE/serving.py" "$1" "http://127.0.0.1:$PORT" "${2:?usage: $1 RUN/it_0008}"
    [[ "$1" == load ]] && { echo "$2" > "$DIR/server.model"; echo "$(date '+%F %T') load $2" >> "$LOG"; }
    exit 0 ;;
  stop) stop_server ;;
  status)
    if alive; then
      echo "running: pid $(cat "$PIDF") card $(cat "$DIR/server.card" 2>/dev/null) port $PORT policy $(cat "$DIR/server.model" 2>/dev/null)"
      curl -s "http://127.0.0.1:$PORT/v1/models" || true; echo
    else echo "not running"; fi ;;
  *) echo "usage: $0 start CARD [RUN/it_0007] | load RUN/it_0008 | check RUN/it_0008 | stop | status   (merged weights: reload [ADAPTER_DIR|base])"; exit 2 ;;
esac

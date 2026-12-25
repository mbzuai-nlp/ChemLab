#!/usr/bin/env bash
# Local Qwen3.5 for the RUA react loop: one SGLang server, loopback only, pinned to ONE card.
#
#   rua/vlm/serve_qwen.sh start [card]     (default: the second card of rua/gpu_policy.sh list; refuses a card outside that list, with any process, or > 1 GiB used)
#   rua/vlm/serve_qwen.sh stop             (kills only the PID recorded in the pid file, by number)
#   rua/vlm/serve_qwen.sh status
#
# Engine: SGLang of the text-RL env (sglang 0.5.20), RUN read-only: byte code
# goes to a private prefix (PYTHONPYCACHEPREFIX), nothing is installed into it.  The backend is rua/vlm/local_openai.py.
# Env overrides: QWEN_MODEL (default RL_MODEL), QWEN_PORT (18980), QWEN_CTX (262144 = the model's max: a 40-turn react transcript reaches ~190 k tokens),
#   QWEN_MEM (0.88), QWEN_MAX_RUNNING (256), QWEN_MAMBA (max mamba cache slots, default 300 = running cap 60; empty = SGLang's own sizing), QWEN_CHUNK (16384),
#   QWEN_DIR (pid file + log; default rua/results/1207_0130/qwen), QWEN_EXTRA (more server flags).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUA="$(dirname "$HERE")"
PY=${RL_TRAIN_PY:?RL_TRAIN_PY = the Python of the policy server (requirements_train.txt)}
MODEL="${QWEN_MODEL:-${RL_MODEL:?RL_MODEL = the folder of the model}}"
NAME="${QWEN_NAME:-$(basename "$MODEL")}"
PORT="${QWEN_PORT:-18980}"
CTX="${QWEN_CTX:-262144}"
MEM="${QWEN_MEM:-0.88}"
MAXRUN="${QWEN_MAX_RUNNING:-256}"
# 12-07 measurement: SGLang's own mamba sizing (1032 slots, 49.5 GB) left 1.81 M KV tokens and the KV ran full at ~55-64 long
# requests; 300 slots (14.4 GB, running cap 60) give 2.96 M KV tokens (+64 %), episode load +7-12 % turns/s.  Chunked prefill 16384.
QWEN_MAMBA="${QWEN_MAMBA-300}"
CHUNK="${QWEN_CHUNK:-16384}"
DIR="${QWEN_DIR:-$RUA/results/1207_0130/qwen}"
PIDF="$DIR/server.pid"
LOG="$DIR/server.log"
mkdir -p "$DIR"

alive() { [[ -s "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

card_free() {   # $1 = card index: no compute process and < 1 GiB used
  local used procs
  used=$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  procs=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  [[ "$procs" == 0 && "$used" -lt 1024 ]]
}

port_free() { ! ss -ltn "( sport = :$PORT )" 2>/dev/null | grep -q ":$PORT"; }

case "${1:-status}" in
  start)
    POLICY() { env -u RUA_GPU_POLICY_TEST -u RUA_GPU_POLICY_NOW -u RUA_GPU_POLICY_FILE bash "$RUA/gpu_policy.sh" "$@"; }
    CARD="${2:-$(POLICY list | cut -d' ' -f2)}"     # default: the second allowed card (the detector's default is the first)
    # 12-07: only a card RUA may use now (rua/gpu_policy.sh; from 23:59:59 on 12-07 that is 4-7)
    POLICY allowed "$CARD" || { echo "card '$CARD' is outside the cards RUA may use now ($(POLICY list 2>&1))"; exit 2; }
    if alive; then echo "already running: pid $(cat "$PIDF") (card $(cat "$DIR/server.card" 2>/dev/null))"; exit 0; fi
    card_free "$CARD" || { echo "card $CARD is not free:"; nvidia-smi -i "$CARD" --query-compute-apps=pid,used_memory --format=csv; exit 2; }
    port_free || { echo "port $PORT is in use"; exit 2; }
    ARGS=(--model-path "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT"
          --context-length "$CTX" --mem-fraction-static "$MEM" --max-running-requests "$MAXRUN"
          --chunked-prefill-size "$CHUNK" --enable-multimodal --reasoning-parser qwen3 --enable-metrics --enable-cache-report
          --log-level info)
    [[ -n "${QWEN_MAMBA:-}" ]] && ARGS+=(--max-mamba-cache-size "$QWEN_MAMBA")
    # shellcheck disable=SC2206
    [[ -n "${QWEN_EXTRA:-}" ]] && ARGS+=($QWEN_EXTRA)
    echo "$(date '+%F %T') start card=$CARD ${ARGS[*]}" >> "$LOG"
    # PATH: the venv bin first (flashinfer JIT-builds its top-k sampler with the venv's ninja; without it the server died)
    PATH="$(dirname "$PY"):$PATH" CUDA_VISIBLE_DEVICES="$CARD" PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=${RUA_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/rua}/pycache \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_DISABLE_REQUEST_LOGGING=1 \
      setsid nohup "$PY" -m sglang.launch_server "${ARGS[@]}" >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo "$CARD" > "$DIR/server.card"
    echo "started pid $(cat "$PIDF") on card $CARD, port $PORT; waiting for /health ..."
    for _ in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "ready: http://127.0.0.1:$PORT/v1 model=$NAME"; exit 0; fi
      alive || { echo "server died; see $LOG"; tail -20 "$LOG"; exit 1; }
      sleep 5
    done
    echo "not ready after 900 s; see $LOG"; exit 1 ;;
  stop)
    if ! alive; then echo "not running"; rm -f "$PIDF"; exit 0; fi
    PID=$(cat "$PIDF")
    # the server runs in its own session (setsid): its children (scheduler, detokenizer) share the session id = PID
    KIDS=$(ps -eo pid=,sid= | awk -v s="$PID" '$2==s && $1!=s {print $1}' | tr '\n' ' ')
    kill -TERM "$PID" $KIDS 2>/dev/null || true
    for _ in $(seq 1 30); do alive || break; sleep 1; done
    for k in $PID $KIDS; do kill -0 "$k" 2>/dev/null && kill -KILL "$k" 2>/dev/null || true; done
    rm -f "$PIDF"
    echo "$(date '+%F %T') stop pid=$PID kids=[$KIDS]" >> "$LOG"
    echo "stopped pid $PID ${KIDS:+(children $KIDS)}" ;;
  status)
    if alive; then
      echo "running: pid $(cat "$PIDF") card $(cat "$DIR/server.card" 2>/dev/null) port $PORT"
      curl -s "http://127.0.0.1:$PORT/v1/models" || true; echo
    else echo "not running"; fi ;;
  *) echo "usage: $0 start [card] | stop | status"; exit 2 ;;
esac

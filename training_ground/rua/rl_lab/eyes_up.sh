#!/bin/bash
# eyes_up.sh CARD PORT [GEOM.npz] : one picture program on a card (rua/host2/vision/raycast.py); pid in $RL_ROOT/logs/eyes_<PORT>.pid
cd "$(dirname "$(realpath "$0")")/../.." || exit 2
. rua/where.sh
ROOT=${RL_ROOT:-}; [ -n "$ROOT" ] || { echo "eyes_up.sh: RL_ROOT is not set: RL_ROOT=/path/to/run_folder rua/rl_lab/eyes_up.sh CARD PORT" >&2; exit 2; }
CARD=$1; PORT=$2; GEOM=${3:-$(ls -t $ROOT/vision/geom_*.npz 2>/dev/null | head -1)}; GEOM=${GEOM:--}      # "-": starts empty and loads a room at the first request
CUDA_VISIBLE_DEVICES=$CARD PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 nohup $RL_SIM_PY -B \
  -m rua.host2.vision.raycast $GEOM $PORT > $ROOT/logs/eyes_$PORT.out 2>&1 &
echo $! > $ROOT/logs/eyes_$PORT.pid
for i in $(seq 1 60); do kill -0 "$(cat $ROOT/logs/eyes_$PORT.pid)" 2>/dev/null; gone=$?
  grep -q "raycast:" $ROOT/logs/eyes_$PORT.out && { tail -n 1 $ROOT/logs/eyes_$PORT.out; exit 0; }
  [ $gone = 0 ] || { echo "the picture program on port $PORT ended at once: $(tail -n 1 $ROOT/logs/eyes_$PORT.out)"; exit 1; }; sleep 2; done
echo "eyes on $PORT did not come up"; exit 1

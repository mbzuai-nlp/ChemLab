#!/bin/bash
# The Unreal side of the renderer.  Run it on the machine with Unreal Engine 5.8 (Linux, an NVIDIA card):
#   export UE_ROOT=/path/to/UnrealEngine            the folder that holds Engine/
#   export UE_PROJECT=/path/to/MyProject.uproject   an empty C++ project with the plug-ins "USD Importer" and "Python Editor Script Plugin"
#   ue.sh plugin                    build the ChemCapture plug-in and put it into the project (about a minute)
#   ue.sh import NAME               import $CHEMLAB_UE5_HOME/scenes/NAME (made by build_ue_stage.py)
#   ue.sh import-lab STAGE.usda     import a whole lab with Nanite (STAGE made by usd_for_ue5.py)
#   ue.sh serve NAME                start the render server for this scene; it listens on 127.0.0.1:$CHEMLAB_UE5_PORT (18990) only
#   ue.sh stop | status
# Scenes, logs and the pid file are in CHEMLAB_UE5_HOME (default: work/ beside this folder).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
export CHEMLAB_UE5_HOME=${CHEMLAB_UE5_HOME:-$HERE/../work}
FLAGS="-RenderOffscreen -unattended -nosplash -nopause -NoSound -stdout"
usage() { sed -n '2,11p' "$0" | cut -c3-; }
need() { : "${UE_ROOT:?set UE_ROOT to the folder that holds Engine/}" "${UE_PROJECT:?set UE_PROJECT to your .uproject file}"; ED=$UE_ROOT/Engine/Binaries/Linux/UnrealEditor
  [ -x "$ED" ] || { echo "$ED is missing" >&2; exit 1; }; }
R=$CHEMLAB_UE5_HOME
pid_ok() { [ -f "$R/run/server.pid" ] && p=$(cat "$R/run/server.pid") && kill -0 "$p" 2>/dev/null && tr '\0' ' ' < "/proc/$p/cmdline" | grep -q ue_render_server.py; }
case "${1:-}" in
  plugin)
    need; mkdir -p "$R/logs"
    "$UE_ROOT/Engine/Build/BatchFiles/RunUAT.sh" BuildPlugin -Plugin="$HERE/ChemCapture/ChemCapture.uplugin" -Package="$R/plugin" \
      -TargetPlatforms=Linux -Rocket > "$R/logs/build_plugin.log" 2>&1 || { tail -30 "$R/logs/build_plugin.log"; exit 1; }
    P=$(dirname "$UE_PROJECT")/Plugins
    [ -e "$P/ChemCapture" ] && { echo "$P/ChemCapture exists: remove it first; the new one is in $R/plugin" >&2; exit 1; }
    mkdir -p "$P" && cp -r "$R/plugin" "$P/ChemCapture" && echo "ChemCapture is in $P" ;;
  import)
    need; export CHEMLAB_UE5_SCENE=${2:?scene name}; mkdir -p "$R/logs"
    [ -f "$R/scenes/$2/scene.usda" ] || { echo "$R/scenes/$2/scene.usda is missing (build_ue_stage.py makes it)" >&2; exit 1; }
    timeout 3600 "$ED" "$UE_PROJECT" -ExecutePythonScript="$HERE/ue_import_scene.py" $FLAGS > "$R/logs/import_$2.log" 2>&1
    grep "chemlab import" "$R/logs/import_$2.log" | tail -3 ;;
  import-lab)
    need; CHEMLAB_UE5_USD=$(readlink -f "${2:?stage}"); export CHEMLAB_UE5_USD; mkdir -p "$R/logs"
    "$ED" "$UE_PROJECT" -ExecutePythonScript="$HERE/ue_import_lab.py" $FLAGS > "$R/logs/import_lab.log" 2>&1
    grep "chemlab import" "$R/logs/import_lab.log" | tail -4 ;;
  serve)
    need; export CHEMLAB_UE5_SCENE=${2:?scene name} CHEMLAB_UE5_PORT=${CHEMLAB_UE5_PORT:-18990} CHEMLAB_UE5_EV=${CHEMLAB_UE5_EV:--9}
    if pid_ok; then echo "already running: pid $(cat "$R/run/server.pid")"; exit 1; fi
    mkdir -p "$R/logs" "$R/run"; rm -f "$R/run/stop"
    LOG=$R/logs/server_$(date +%Y%m%d_%H%M%S).log
    setsid nohup "$ED" "$UE_PROJECT" -ExecutePythonScript="$HERE/ue_render_server.py" $FLAGS > "$LOG" 2>&1 < /dev/null &
    echo $! > "$R/run/server.pid"; ln -sf "$LOG" "$R/logs/server_latest.log"
    echo "server pid $(cat "$R/run/server.pid"), 127.0.0.1:$CHEMLAB_UE5_PORT, log $LOG (answers after about 15 s)" ;;
  stop)
    if pid_ok; then
      p=$(cat "$R/run/server.pid"); touch "$R/run/stop"
      for _ in $(seq 30); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
      kill -0 "$p" 2>/dev/null && kill "$p"
      rm -f "$R/run/server.pid" "$R/run/stop"; echo "stopped $p"
    else echo "no server running"; fi ;;
  status)
    if pid_ok; then echo "running: pid $(cat "$R/run/server.pid")"; grep -a "chemlab serve" "$R/logs/server_latest.log" | tail -5; else echo "not running"; fi ;;
  -h|--help) usage ;;
  *) usage >&2; exit 1 ;;
esac

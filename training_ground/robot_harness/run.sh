#!/bin/bash
# robot_harness launcher: matterix python, cwd Chemistry-Sim/chemlab, repo on PYTHONPATH.  CPU only unless a backend needs a GPU
# (then set CUDA_VISIBLE_DEVICES yourself).
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
. "$(dirname "$(realpath "$0")")/../rua/where.sh"
MATTERIX_PY=${MATTERIX_PY:-$RL_SIM_PY}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-}
export PYTHONPATH=$REPO:$CHEMLAB_ROOT${PYTHONPATH:+:$PYTHONPATH}
export RH_CWD=$PWD
cd "$CHEMLAB_ROOT" && exec "$MATTERIX_PY" -m robot_harness.core.runner "$@"

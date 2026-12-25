#!/bin/bash
# The start of a simulator as robot_harness knows it: the same as rua/isaac/launch.sh (RUN_DIR PORT [host args ..], the card in RH_GPU).
exec bash "$(dirname "$(realpath "$0")")/../../../rua/isaac/launch.sh" "$@"

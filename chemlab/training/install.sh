#!/usr/bin/env bash
# Make veRL's own Python environment in FOLDER and put our patches into it.  Needs git, uv, a CUDA toolkit and about 15 GB; it loads from
# github.com and pypi.org.   ./install.sh FOLDER
# What we trained with: veRL f4fb2b6 (its lock file: torch 2.13.0 for CUDA 13.0, SGLang 0.5.20, transformers 5.18.0).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
F=${1:?usage: install.sh FOLDER (a new folder for veRL)}
[ ! -e "$F" ] || { echo "$F is there already: give a new folder." >&2; exit 1; }
command -v uv > /dev/null || { echo "uv is missing (https://docs.astral.sh/uv)." >&2; exit 1; }
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
[ -d "$CUDA_HOME" ] || { echo "CUDA_HOME=$CUDA_HOME is not a folder: set it to the CUDA toolkit of this machine." >&2; exit 1; }
git clone https://github.com/volcengine/verl "$F"
cd "$F"
git checkout f4fb2b6
uv sync --extra sglang --extra fsdp
VERL_PY=$PWD/.venv/bin/python
# faster short convolutions of Qwen3.5 in the update; without it transformers takes its own slower ones, so a failure is no end
echo "now compiling causal-conv1d: 15 to 40 minutes without a word, please let it run"
uv pip install --python "$VERL_PY" --no-build-isolation causal-conv1d || echo "causal-conv1d could not be built: training works, slower"
VERL_PY=$VERL_PY "$HERE/patches/apply.sh"
echo "done: set VERL_PY=$VERL_PY in settings.sh"

# The settings of the training scripts: copy this file to settings.sh and fill it in.  A variable that is already set in the
# shell wins over the value here.

# veRL's Python (install.sh makes it) and the Python that can run the lab (its requirements.txt)
: "${VERL_PY:=}"                 # e.g. /home/me/verl/.venv/bin/python
: "${LAB_PY:=}"                  # e.g. /home/me/chemlab-env/bin/python

# the folder that holds the package chemlab; empty = the folder above this one
: "${CHEMLAB_ROOT:=}"

# the model in Hugging Face form: Qwen3.5-9B for train.sh, Qwen3.5-4B for small.sh
: "${MODEL:=}"                   # e.g. /home/me/models/Qwen3.5-9B

# big files: task files, checkpoints (about 110 GB each for the 9B model), logs, results
: "${WORK:=}"                    # e.g. /data/me/chemlab_training

# the cards, as CUDA_VISIBLE_DEVICES writes them; train.sh needs an even number
: "${GPUS:=0,1,2,3}"

# lab processes that run at a time (about one processor core each when busy) and the port of the environment server
: "${ENV_N:=448}"
: "${ENV_PORT:=18911}"

# a SHORT folder for Ray (at most 37 letters: Ray puts sockets in it and their whole path may have 107)
: "${RAY_TMPDIR:=/tmp/chemlab_ray}"

# the CUDA toolkit of the machine; some kernels are compiled at the first step
: "${CUDA_HOME:=/usr/local/cuda}"

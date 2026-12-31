# When something goes wrong

**English** · [中文](10_when_something_goes_wrong_zh.md) · [Map of the handbook](README.md)

Goal of this page: you have a message on the screen and want to go on. Search the page for a few words of it. Everything here has really happened to somebody.

Many of the lab's own errors carry their remedy with them, in the line that begins with `fix:`. This page has the cases where that line is missing or not enough.

[Installing](#installing) · [Starting a lab or a task](#starting-a-lab-or-a-task) · [In the lab](#in-the-lab) · [Tasks and things of your own](#tasks-and-things-of-your-own) · [Models and training](#models-and-training) · [Robots](#robots) · [Headset and pictures](#headset-and-pictures)

## Installing

**`python3.12` is not found, or `python3.12 -m venv` fails** (`ensurepip is not available`, `ensurepip ... returned non-zero exit status 1`). Your system has another Python, or one without the part that builds environments. Stay in the folder `ChemLab`.

First try the system's own Python 3.12. The first `python3.12` that your terminal finds may be another one, for example one that uv once put into `~/.local/bin`:

```bash
/usr/bin/python3.12 -m venv --clear .venv && source .venv/bin/activate && which python
```

If that fails too, there are two ways.

With administrator rights, on Ubuntu 24.04 or another system that offers Python 3.12:

```bash
sudo apt install python3.12-venv
rm -rf .venv
python3.12 -m venv .venv && source .venv/bin/activate && which python
```

Without them: uv, a program of the company Astral, fetches a Python 3.12 into your own folder:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv --clear --seed --python 3.12 .venv && source .venv/bin/activate && which python
```

The first of these lines puts uv into `~/.local/bin` and may add this folder to the start file of your shell.

Whichever way you take, the last line has to end in `ChemLab/.venv/bin/python`. Then go on on page 1 with the line that installs the packages.

| What you see | Cause | Remedy |
|---|---|---|
| `which python` shows another folder, or nothing | The environment is not active in this terminal | `source .venv/bin/activate` in the folder `ChemLab`. Do not install anything before |
| `httpx.DecodingError: brotli: ...`, or `No module named ...`, from `download_assets.py` | It ran with another Python than the one in `.venv`, or the packages went into another one | `.venv/bin/python -m pip install -r chemlab/requirements.txt`, then `.venv/bin/python tools/download_assets.py --data-only`: with the path in front nothing can go astray |
| `A virtual environment already exists at: .venv` | uv does not overwrite what a failed attempt left behind | `--clear`, as above |
| `Rate limited. Waiting 105.0s before retry` | Hugging Face limits how many files a visitor without an account may fetch in five minutes | It goes on by itself. With an account, `hf auth login` raises the limit |
| The download broke off | | The same command again; what is there is kept |
| `a C compiler (cc, gcc or clang; or set CC) is needed once` | The small program `chemlab` is compiled at the first start | Ubuntu, Debian: `sudo apt install gcc` |
| The start stops because the sandbox is missing something | The shell locks itself in with a part of the Linux kernel (Landlock) that exists from version 6.2 on; `uname -r` shows yours | A newer kernel. To try things out by yourself: `--no-sandbox`. Never let a model work that way, it could then reach your files |

## Starting a lab or a task

| What you see | Cause | Remedy |
|---|---|---|
| `No module named chemlab.labtasks` | Wrong folder | `cd` into `chemlab/` of the repository, the one that holds `requirements.txt` |
| Lines like `skipped module l4_distill (... No module named 'numpy')` | The environment is not active in this terminal | `source .venv/bin/activate` in the folder `ChemLab` |
| `most tasks are left out, because the instruments' data are not here`, or `the instruments' data are not here` | The data were not downloaded, or not to the end | `python tools/download_assets.py --data-only` in the folder `ChemLab` |
| `... assets is a link to ...` | `assets` is a symbolic link to another folder. The instruments' programs only read inside the clone | Put the folder itself there: copy or download the data into `assets/` |
| `unknown task id 'l4_...'`, `no such task: l4_...` | A letter is missing | `python -m chemlab.labtasks list --level 4` shows the fixed names, such as `l4_identify_solid_1`. The same name with a number from 1000 on is a practice version: `l4_identify_solid_s1000` |
| `this kind of task is kept for the tests, because it needs an instrument that no training task uses` | About a quarter of the L4 kinds have no practice versions | The `fix:` line behind it names the fixed ones, for example `l4_acid_titration_1`. Or take another kind |
| `a session (...) is already running in ...: stop it first` | An earlier task is still open in this folder | `python -m chemlab.labtasks session stop --dir DIR`, or another `--dir` |
| `no session is running in ...` | It has ended: checked, stopped, or the computer was restarted | Start it anew |

## In the lab

| What you see | Cause | Remedy |
|---|---|---|
| `error[refused/NOT_AT_STATION]` | The robot stands somewhere else | `chemlab robot goto STATION`; the message names it. An instrument you added yourself: `chemlab robot goto room:NAME` |
| `error[refused/CAPPED]` | The bottle is closed | Put it down, `chemlab robot uncap BOTTLE`, pick it up again |
| `error[refused/HELD]` | The hand holds the bottle that it should open | Put it down first |
| `error[refused/GRIPPER_FULL]` | The hand is not free: it needs to be empty for caps, doors, pipette and picking up | Put down what it holds; `chemlab robot status` says what that is |
| `error[refused/DOOR_CLOSED]` at the balance | The glass doors are shut | `chemlab run mt_xpr204e door open` |
| `error[refused/DOOR_SHUT]` at a cupboard or fridge | Its door is shut | `chemlab robot open-door NAME`, with an empty hand |
| `error[refused/UNSTABLE]: the reading ... is not stable` | A glass door is open, or something was just put on, or the sample is losing weight | Close the doors, wait half a minute, weigh again. For a liquid that evaporates: weigh it in a closed bottle, or use `weigh` without `--stable` |
| `error[refused/BUSY]` | The instrument is still measuring | `chemlab wait job-1`, or stop it |
| `error[usage/NO_ROBOT]` | The lab was opened with `gserve`, it has instruments only | Open a task with `labtasks session` |
| `error[refused/HEATING_OFF]` | The set point is set, but the heating is off. It would never get warm | `chemlab run INSTRUMENT heat on`, then `wait-temp` |
| `error[refused/INVALID_ARGUMENT]` from `chemlab call` | A name or a value does not fit; the message says which | Copy the line from `chemlab help INSTRUMENT FUNCTION`. Capital letters count: `--temperature_k`, `--pressure_Pa` |
| `python3: Permission denied`, `curl: Permission denied`, `/tmp/x: Permission denied` | In the lab's shell there is only bash with text tools, no internet, and one folder to write in | `jq`, `awk` and `bc` calculate; write into the folder you start in |
| `the lab-time budget of this task (6:00:00) is used up; nothing was sent. Submit.` | A task has a limit in lab time | Hand in: `session check`. The next time, let two things run side by side |
| `chemlab wait 8h` takes minutes on your clock | The lab computes every open vessel, second by second. A quiet hour takes 0.1 s, an hour with an evaporating beaker half a minute | Wait. Closed vessels go faster |
| The result is right and the task still fails, with the line `FAIL no safety violation or spill` | One accident is enough, also one that the reply did not mention | `chemlab safety` lists what counts; most often a poisonous bottle opened outside the fume hood |

## Tasks and things of your own

| What you see | Cause | Remedy |
|---|---|---|
| `no such task: l4_...` or `unknown task id 'l4_...'` for a task that you wrote | This terminal does not know your folder | `export CHEMLAB_ADDITIONS=/path/to/my_lab`, in every new terminal; `python -m chemlab.additions` lists what it finds there ([Write a task](06_write_a_task.md)) |
| Any command ends with an error and `(set in CHEMLAB_ADDITIONS)` behind it | Something in your folder is wrong; the sentence names the file and the fault | Mend it; `python -m chemlab.additions` checks again. To work without your folder: `unset CHEMLAB_ADDITIONS` |
| `labtasks: skipped module l4_... (SyntaxError: ... line 81)`, then `no such task` | A slip in the Python of your task file, so that it cannot be read | Mend the line it names, then check with `python -m chemlab.additions` |
| `the task cannot set up its lab: the lab has no vessel type '...' (did you mean ...?)` | A slip in the name of a vessel | The message proposes the nearest name and gives file and line. All types: `assets/labware/catalog.json` |
| `the script ended with exit code ...; its last error line: ...` under the PASS and FAIL lines | The solution script broke off. The FAIL lines are only what follows from that | Mend the script. All it printed stands in the `transcript.json` named below |
| `the reaction ... names the substance ..., which the lab does not know` | A slip in the name, or the substance is new and has no record yet | The message proposes the nearest name. A new substance: [Add substances, reactions, instruments](07_add_substances_reactions_instruments.md) |
| A solid of your own does not dissolve and does not react | Its record has no `water_solubility_kg_per_kg`, and only what is dissolved reacts | Add the solubility with its source ([Add substances, reactions, instruments](07_add_substances_reactions_instruments.md)) |
| A script runs on after a refusal, or stops at the first one | With `set -e` at its top it stops, without it goes on | Choose one. A reference solution should stop |

## Models and training

| What you see | Cause | Remedy |
|---|---|---|
| `the model server at ... does not answer: ... Connection refused` from `rl.play` | Wrong address, or the server is still loading the model | The address ends in `/v1`. Wait until the server says it is ready, then the same command again; nothing was played |
| `the model never sent a command: five answers without a call of a tool` | The model only talks: the server does not turn its text into tool calls | Start the server with the right `--tool-call-parser` ([Run your own agent](04_run_your_own_agent.md)); for vLLM also `--enable-auto-tool-choice` |
| Every task of a set is "not solved", and the lines of the `--out` file hold `error` | The model server or the computer broke down, not the model | Repair it, then the same command again: only these tasks are played again |
| A second run of `rl.play` ends at once and plays nothing | The tasks are in the `--out` file already | `--tries 2` for a second try of each; or another `--out` file |
| Two runs of the same model give different numbers | Chance: with 20 tasks it is up to 21 points either way | More tasks |
| `task l5_aspirin is in split test_l5; only ('train', 'dev') are served` | The server for training refuses test tasks | Play test tasks with `rl.play`, train on `train` |
| `tests/run_all.sh` ends with `4 passed, 14 left out (LAB_PY, VERL_PY not set)` | Most of it was not tested: the tests need the lab's Python and the one of veRL | Fill in `settings.sh` ([Train a language agent](05_train_a_language_agent.md#5-start-a-training)). Then the last line is `all 18 passed` |
| `RAY_TMPDIR=... is too long (51 letters, at most 37)` | Ray keeps sockets in this folder, and their paths must be short | `RAY_TMPDIR=/tmp/chemlab_ray` |
| `Something already answers on port 18911: choose another ENV_PORT.` | Another training, or a server left over | Stop it, or `ENV_PORT=18913` |
| `GPUS=0: the training needs an even number of cards` | Two cards share one long row | `GPUS=0,1`; with one card `./small.sh` |
| `main_ppo.py: error: unrecognized arguments: ...` | `--cfg job` stands before other options | Put `--cfg job` last |
| `install.sh` seems to hang at `causal-conv1d` | It is compiling: 14 minutes here, up to 40 on a busy machine | Wait |

## Robots

| What you see | Cause | Remedy |
|---|---|---|
| `the lab of the simulators is not there: ...`, or `FileNotFoundError: ... lab/textworld/Chemistry-Sim/chemlab` | The labs are a download of their own and are not where the programs look | They belong in `ChemLab/lab`. Elsewhere: `export CHEMLAB_LAB=/path/to/lab`. `python rua/where.py` says what is found |
| A step has another number than on the page; at the end `next places: 3 steps asked differ from the task's list` | The made-up robot was started without the settings that decide which steps an experiment has | Use `standin` from [Robots](08_robots.md), with its `HOST2_...` settings. With a real simulator nothing is needed: `host_up.sh` sets them |
| `No module named 'torch'`, many times, and the run goes on | A part that only the real simulator uses looks for PyTorch | Nothing to do |
| `score` is 0.2 (or 0) although every step says `OK` | `score` is the whole experiment's, and most of it has not been played | Look at `verdict` of the steps in `labtask.json` |
| `[refused, nothing ran] ...` in the model's next prompt | The answer had no closed Python block, or the block imports something else than `math` and `numpy` | The rest of the line says which. For a model: show it the shipped `example_reply.txt` |
| `host_up.sh: RL_ROOT is not set` | The simulator does not know where to write | `export RL_ROOT=/path/to/a/new/folder` |
| `host_up.sh` prints nothing for ten minutes | The first opening of a room: Isaac Sim prepares the shapes once | Wait. Later openings take two to five minutes. The state stands in `$RL_ROOT/logs/start_slot1.json` |
| A test of your own robot says `assert ('unitree_g1d_dex3', ..., 'my_robot') == ...` | The name is missing in the third place | Put it into `TWO_HANDED` in `rua/host2/manual.py` too |
| `No module named 'isaaclab'` in the robot tests | The tests of the H2 Plus load Isaac Lab | Run them with Isaac Sim's Python; the registry test runs with any |

## Headset and pictures

| What you see | Cause | Remedy |
|---|---|---|
| `Rate limited. Waiting 154.0s before retry` during the download | Hugging Face limits visitors without an account; the labs are about 7,000 files | It goes on by itself. Broken off: give the same command again, what is there is kept. With `hf auth login` the limit is higher |
| `the labs were not found (looked for rooms/l6 in: ...)` | `--labs-dir` names the wrong folder | Name the folder that holds `rooms/` |
| `PROBLEM guide step 2: no joint door_left_joint in ...`, or `PROBLEM missing file: ...` | Only a part of `training_ground/` was downloaded | Fetch the whole folder; the rooms use parts from its other folders |
| `Isaac Sim is missing in this python` | `start_vr.py` was started with an ordinary Python | `C:\isaacsim\python.bat start_vr.py ...`. An ordinary Python is enough for `--check` |
| `OSError: cannot open resource` from `make_panels.py` | Neither DejaVu Sans nor Arial is on this computer | `--font FILE.ttf` |
| `no renderer at 127.0.0.1:18990: ... Connection refused` | The render server is not running, or not ready yet | `unreal/ue.sh status`; it answers about 15 seconds after `serve`. On another machine: is the SSH tunnel open? |
| `UE_ROOT: set UE_ROOT to the folder that holds Engine/` | The script does not know your Unreal | `export UE_ROOT=... UE_PROJECT=...` |

## Not on this page?

Open an [issue](https://github.com/mbzuai-nlp/ChemLab/issues). What helps: the command, the whole reply with its `request:` line, and the system you work on. `chemlab log --last 20 --full` prints the last commands with their replies.

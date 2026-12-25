# Settings: which ones are yours, and which are not

Everything is set by the environment, in front of a command (`NAME=value rua/rl_lab/start_run.sh ..`) or by `export`. What you set wins over what the version brings.

## Yours to set
**Where things are** (`python rua/where.py` prints what holds now)

| name | what | when it is not set |
|---|---|---|
| `RL_SIM_PY` | the Python with Isaac Sim | `python3` |
| `PY` | the same Python, for the commands typed from the texts (`$PY -m ..`); no program reads it | not set |
| `RL_TRAIN_PY` | the Python of the policy server and the trainer | a training refuses to start |
| `RL_MODEL` | the folder of the model's weights | a training refuses to start |
| `CHEMLAB_LAB` | the folder of the labs, `lab/` | `lab/` beside this folder |
| `RL_ROOT` | the folder of your run: everything it writes | asked for |
| `RUA_CACHE` | what is kept about this machine: places taken, start states, your answer to NVIDIA's licence | `~/.cache/rua` |

**What is started**

| name | what | when it is not set |
|---|---|---|
| `RL_LAB` | the room of one simulator: `room:lab1` to `room:lab5` | `room:lab1` |
| `RL_BODY` | the robot: `unitree_g1d_dex3`, `unitree_h2plus` | `unitree_g1d_dex3` |
| `HOST2_ROOM_INVENTORY` | which arrangement of its own things a job starts with, `JOB=name,JOB=name`; the arrangements are the files in `host2/room/inventories` | the ones in `rl_lab/settings.env` |
| `HOST2_VARY` | 1: every try of a training begins a little elsewhere (things up to 25 mm off and turned); the same in simulator and driver | 0 |
| `RUA_GUARD_MIN_FREE_MB`, `RUA_GUARD_FLOOR_MB` | free memory a card needs before a start; under the second a simulator ends itself | 4096, 1024 |
| `HOST2_PIN_CORES` | 0: a simulator is not held on processors of its own | held on a machine with two sockets of 48 cores, elsewhere never |
| `HOST2_HEALTH_S` | seconds a simulator may take until it answers | 900 |

**What the model is given**

| name | what | when it is not set |
|---|---|---|
| `RUA_VISION_URL` | the program that draws the pictures (`eyes_up.sh`) | text only |
| `RUA_LOCAL_URL`, `RUA_LOCAL_MODEL` | a server of your own, and the name it gives its model | `http://127.0.0.1:18980/v1`, `Qwen3.5-9B` |
| `RUA_TURNS` | how many answers it has for one step, `12` or by kind: `12,pipette=24` | the numbers in `rl_lab/settings.env` |
| `RUA_OLD_TURNS` | `whole`: earlier turns stay in the prompt as they were; `cut`: shortened | `whole` |
| `RUA_CLOSE_VIEW`, `RUA_THIRD_CAMERA` | 1: pictures cut out around the things of the step; a third camera at each station | 1, 1 |

**A training** (`rl_lab/start_run.sh` explains every one of them at its top): `TASK`, `SLOTS`, `SIM_CARDS`, `SERVER_CARD`, `TRAIN_CARDS`, `QUOTA`, `UNTIL`, `LR`, `KL_AIM`, `FOCUS`, `EXPLORE`. The defaults for cards and
places are those of a machine with eight cards: give yours. Cards that may be used at all stand in `rua/gpu_policy.tsv`.

`OMNI_KIT_ACCEPT_EULA=YES` says that you accept NVIDIA's licence for Isaac Sim; without it the first start asks.

## Not yours: the version itself
About 600 more names, nearly all `HOST2_..`, stand in `rl_lab/host_up.sh` and `rl_lab/settings.env` with the value this version is played with. Each is a mend of the lab, the robot's controls, the judge or the
text that could be compared with and without. They belong together: the counts of what can be done, the exam and the tests hold only for these values, and most combinations have never been tried.
They are internal: they will be taken out one by one and their names may change without a note. `RL_SETTINGS=0` leaves out those of `settings.env`; use it only to look for a fault.

# RUA training ground: guide

For whoever trains with it, or adds a robot, a job or an instrument. Begin with the quick start in `README.md` and with `KNOWN_LIMITS.md`. What the parts of the training exchange: `rl_lab/CONTRACT.md`. Every setting of a training: `rl_lab/README.md`.
Which settings are yours at all: `docs/SWITCHES.md`. Numbers of "our trainings" are from our own machine; their folders are not here. Comments in the code call them `run2` to `run6`, in their order. All commands are given from the folder `ChemLab/training_ground/`; the texts call it `code/`.

## 1. What it is
A model that sees camera pictures drives a simulated robot with two dexterous hands through chemistry-lab work, by writing short Python blocks that call robot controls. The lab is a whole room in Isaac Sim (PhysX on
the CPU). A task is a whole lab job: fetch, weigh, dissolve, cap, load an instrument, read it, report. Physics decides what happens, a judge reads the scene. The model is trained by reinforcement learning on its own
tries and their reward; no recorded solutions are used. Two words differ from `README.md`: its *job* is the code's **task**, its *step* the code's **verb**.

| word | meaning |
|---|---|
| task | one of ten whole-lab jobs, `l6_lab1_...` to `l6_lab5_...`, two in each of five rooms |
| command | one line typed at the lab's terminal. The recorded, correct list of the task (in the code: *gold*) is typed, so the planning is given |
| verb | one robot action of a command, "Pick up bottle_100ml_1."; 17 classes. Hand verbs are the model's; walks (class `base`) are placed by the driver. A task's verbs are numbered: its *verb list* |
| turn | one reply of the model inside a verb: at most five lines of thought and ONE Python block; then it reads what happened and gets new pictures |
| try | one verb done once by the model, from its first turn to the verdict. It ends by `done()`, by its limits (turns, robot calls, one hour), or when a thing is lost for good. A verb that is already right does not end by itself. Robot calls: 60, with a tool 8 more for each load, at a cap 8 more for each stroke its thread needs. After a loss that is not made good a few turns are left (`HOST2_LOST_TURNS`: 3, or 6 when the thing only fell over; a pick has the 3 only) |
| round | every simulator's quota of verbs or model calls, or one number of calls for all together (`pool_calls`); then the calls are scored and the policy is updated. The simulators do not wait: they are already in the next round |
| run | one training: a folder with its own frozen code, plan, rounds and policies |
| slot | the number of a simulator on the machine, 1 to 64 (`RUA_GUARD_MAX_SLOTS`): its lock in the guard, its port, by habit 19100 + slot. All runs and people of a machine share the numbers |
| phi | how far a verb is, 0 to 1, read from the scene; what a turn is paid by (section 13). The model never sees it |
| policy `it_NNNN` | the LoRA adapter after an update; the base model's weights never change |
| host, driver | the simulator process (HTTP, one room, one robot); the process beside it that types the commands and asks the model |
| skill pack | the program part for one verb class, `skills/<class>/`: its sentence, facts, judge and reward. The model does not learn from it |
| guard | the script that starts every simulator and stops it when a card runs full (`isaac_guard.sh`) |
| bridge | the code that ties an instrument's 3D parts to its program |
| body | a robot, `bodies/<body>/`: `unitree_g1d_dex3` (default), `unitree_h2plus` |
| helper | after a failed verb, or one the model is not asked for, it puts the scene into that verb's finished state, so that the long task goes on. A helped verb never counts as done |
| near start | a try that begins with the first grip already made. Training only, never in an exam |
| room variant | another inventory for a task's room (`host2/room/inventories/<task>.<variant>.json`); it can change the command list too |
| build | the lab a simulator loads: `lab/snapshot`. Its name in every record is `pt1214_c16d_balfront_s1` (a build number, it means nothing else) |

Bodies, skills and lab rules are separate. Lab rules depend on the assets, never on a robot.

## 2. Folder map
Paths from `rua/`.

| folder / file | what |
|---|---|
| `rl_lab/` | the training: start scripts, `fleet.py`, `loop.py`, server, reward, trainer, exam, `doable/` tables. An edit never reaches a running training: each run has its own copy |
| `host2/host.py`, `session.py`, `scene.py` | the host's routes; what joins a body to the lab's rules; what is built into the scene. They never name a robot |
| `host2/bodies.py` | the one hand interface (`HandBody`) and an adapter per body: the only place outside `bodies/` with a robot's name |
| `host2/step_session.py`, `hand_words.py`, `sandbox.py`, `manual.py` | what the model reads and how its code runs |
| `host2/wholetask.py`, `labtask/` | the driver: `run.py` (commands), `expand.py` (command to verbs), `gate.py` (rounds), `assist.py` (helper), `host_side.py` (routes), `stand_clear.py`, `start_reach.py` (where the robot stands), `nearstart.py`, `heldstart.py`, `heldpour.py`, `doable.py`, `milestones.py` (the task's score), `compile.py` (verb list) |
| `host2/room/` | the rooms: placing, walking routes, `inventories/`, `make_inventory.py`, `gold.py` (a room's changes of the command list) |
| `host2/*_repairs.py`, `*_holds.py`, `gc_sampler.py`, `xrd_*.py`, `parr_vent.py`, `furnace_hook.py`, ... | corrections of 3D parts, made while the scene is built; no file of the build is changed; one setting each |
| `host2/vision/` | pictures, `locate()`, `seen()` |
| `host2/fastpaths*.py`, `SPEED.md` | speed settings; they must give the lab's own answers |
| `host2/start_host2.py`, `watchdog.py`, `cores.py` | start of a pinned host, its watch over itself, reserved cores |
| `skills/` | the 17 packs; shared: `_facts.py`, `_now.py` (the `[target]` line), `_reward.py`, `_terms.py`. `INDEX.md` and `CARD.md` are generated |
| `bodies/` | the two bodies; `_twohand/` what they share; `_vendor/` third-party copies, never edited |
| `isaac/` | the host's core, the step index |
| `where.py`, `where.sh` | the folders outside the code: lab, caches, the two Pythons, the model. `$PY rua/where.py` prints them |
| `isaac_guard.sh`, `gpu_policy.tsv` | the only way to start a simulator; the cards that may be used |
| `tests/`, `skills/test_skills.py` | the test suite |
| `docs/` | `SWITCHES.md` (the settings that are yours); `steps.py` (a job's numbered steps); `read_try.py`, `own_faults.py` (sections 3 and 13); `release_check.py`: for whoever publishes a changed copy: looks for personal things, documents and what the copy still needs from outside |
| `host2/checks/room/*_verbs.json` | the verb lists in use |

Outside `rua/`: `robot_harness/` (the text world's harness), `third_party/x-as-policies` (X-Harness, the frame the turns run in). `perception/`, `frames/`, `xh/`, `physcheck/` are not used by the training.

## 3. Start, watch, stop, examine
**What you need** beside the README's list
- Memory of a card: a simulator 0.7 GB (it computes on one or two processor cores; to start it the guard wants 4 GB free, `RUA_GUARD_MIN_FREE_MB`), a picture program about 1 GB a room, and

  | model | policy server | trainer |
  |---|---|---|
  | Qwen3.5-9B | 58 GB | 32 GB |
  | Qwen3.8-27B | 110 to 118 GB | 86 to 95 GB a card; never on the server's card |

- **Two cards**: `SIM_CARDS=0 SERVER_CARD=1 TRAIN_CARDS=0`, the 9B: simulators, pictures and trainer on one, the server on the other. (This pairing has not been run with real models; each part was measured alone on a card of 141 GB. The server takes its caches as a share of the card, `SERVER_MEM`, default 0.35; on a smaller card nobody has tried.)
- The cards that may be used stand in `gpu_policy.tsv`, one line `YYYY-MM-DD HH:MM:SS<TAB>0 1`: from when, which. The last line whose time has come holds; the file allows cards 0 to 7. A card that is not named is refused.
- Order for the first day: the quick start with one simulator, then the smallest training, then an exam, then everything.

**In every shell first:**
```bash
export RL_SIM_PY=/path/to/isaac/python RL_TRAIN_PY=/path/to/the/trainers/python RL_MODEL=/path/to/Qwen3.5-9B PYTHONDONTWRITEBYTECODE=1
export PY=$RL_SIM_PY RUN=/path/to/a/new/run_folder            # RUN = a training's folder, outside the code
export CHEMLAB_LAB=/path/to/lab                               # not needed when the labs are ChemLab/lab
export OMNI_KIT_ACCEPT_EULA=YES                               # only when you do accept NVIDIA's licence; without it the first start asks
$PY rua/where.py                                              # which folders are used, and what is missing
```
Do **not** set `MATTERIX_PATH`: the driver would then plan with a different lab than the simulator shows. On a processor that is not 2 x 48 cores simulators are not held on cores of their own; nothing has to be set for that.

**Which settings a simulator has.** The version brings its own: `rl_lab/settings.env` (simulators and drivers) and `rl_lab/host_up.sh` (simulators). They are put by themselves, by hand as in a training. What you set in the environment, or say after the port of `host_up.sh`, wins. What a simulator really has: `/rua/health` (`room_inventory`, `body`, `speed`),
and all of it `tr '\0' '\n' < /proc/$(cat $RL_ROOT/hosts/slot$SLOT/host.pid)/environ | grep -E '^(HOST2|RUA)_'`.

| to | one command |
|---|---|
| **start** (again after a stop or a crash: it goes on) | `rua/rl_lab/start_run.sh $RUN` with the settings in the environment, see below |
| **whose slots?** (before any start) | `$PY -B rua/rl_lab/fleet.py whose --run $RUN` ; **before the first start** the folder has no slots yet and it asks nothing: say them, `--slots 61-64`. Nothing printed = yours or empty; exit 3 or 4 and one line = other folders' simulators stand there |
| **watch** | `$PY -B rua/rl_lab/fleet.py status --run $RUN` (one line per simulator; it asks the ports, so on a folder that was only planned `host ok` can be somebody else's simulator); the course: `tail -f $RUN/loop.log`; something wrong: `cat $RUN/ALERT` (no file = nothing). A training that is over says `last round done` in `loop.log`; `status` goes on showing its last round with drivers waiting |
| **stop** | `$RUN/code/rua/rl_lab/stop_run.sh $RUN` (`--keep-sims`: only loop and drivers). It ends only simulators that were started for `$RUN`; one that another folder started is left alone and named. Read its first line: `still_up` has to be `[]`, for the exit code is 0 also when something stayed |
| **examine** a policy | `$PY -B rua/rl_lab/evaluate.py run ...`, see below; the table: `$PY -B rua/rl_lab/evaluate.py report --run $EVAL` |
| is it learning? | `$PY -B rua/rl_lab/lead.py $RUN --round K` (trained against frozen policy, same rounds; how to read it: below), `$PY -B rua/rl_lab/progress.py $RUN` (every verb against its own earlier tries) |
| **read one try** as the model saw it | `python3 -I -B rua/docs/read_try.py $RUN 5` lists the last tries of slot 5, with a number behind it (`.. $RUN 5 990`) that try is printed: every message, reply, verdict. The quickest way to understand what the training does; exams too (`$EVAL/NAME`) |
| **is it the environment's fault and not the model's?** | `python3 -I -B rua/docs/own_faults.py` with `said`, `named`, `dips`, `starts` or `acts` and `$RUN`: section 13, "The environment's own faults first" |
| which verbs, which starts | `$PY -B rua/rl_lab/curriculum.py show --run $RUN` (from the first round on; before it: `FileNotFoundError .. gate/rest.json`), `$PY -B rua/rl_lab/nearstart.py show --run $RUN` |
| change a setting between rounds | write it into `$RUN/control.json`, e.g. `{"lr": 2e-5, "quota_verbs": 6}`; names: head of `rl_lab/loop.py`; `{"stop": true}` ends after the round |
| what a body can do, per task | `$PY -B rua/rl_lab/curriculum.py tasks` (in `RUN/code`, with the pairs of `RUN/fleet.json: host_env` in the environment: the lists depend on them). It counts kinds of steps (1,983 of 2,158 are of a kind that worked at least once); `KNOWN_LIMITS.md` counts the steps themselves (2,147) |

**The smallest training that is one** (four simulators, one task, two rounds with one update between them; one card each for simulators, server and trainer; an hour or more, estimated):
```bash
export TASK=l6_lab1_gc_monitored_ester SLOTS=61-64 STARTS=4 SIM_CARDS=0 SERVER_CARD=1 TRAIN_CARDS=2 QUOTA=10 LOOP_ARGS="--rounds 2"
rua/rl_lab/start_run.sh $RUN
```
In order it says: the code's number, the simulators, `policy server(s) .. are up`, `loop pid ..`. Then `tail -f $RUN/loop.log`; done = two lines in `$RUN/rounds.jsonl` and the folder `$RUN/it_0001`; an update needs 64 model calls.
End it with `$RUN/code/rua/rl_lab/stop_run.sh $RUN`. (Run from this package on 2026-12-25 with two simulators, the 9B, `--mem-gb 45`, and everything on ONE card of 141 GB: the first round, 31 tries, took an hour, the first update three minutes, and the server then computed what the trainer had computed. The three cards of this example were only played with stand-ins; the large form, 60 simulators on four cards, is what we trained with.)
- `--rounds N` counts from the run's first round and is remembered in `run.env`: a run that ended by it goes on only with a larger number, `LOOP_ARGS="--rounds 5" rua/rl_lab/start_run.sh $RUN`. With a `{"stop": true}` still in `$RUN/control.json` nothing is started, and it says so: take it out first.
- `the loop ended at once: ..` (exit 1) says why in the same line (`last round done`: nothing is wrong, the run was at its `--rounds`); the simulators, servers and picture programs **stay up**: mend it and start again, or stop. Do not pipe `stop_run.sh` into `head`: it ends with the pipe, before the servers.

**A start with everything said:**
```bash
export RL_MODEL=/path/to/Qwen3.8-27B TASK=l6_lab1_gc_monitored_ester,l6_lab5_parr_hydrogenation
export SLOTS=1-40 STARTS=20 SIM_CARDS=4,5,6,7 SERVER_CARD=7,6 TRAIN_CARDS=4,5 UNTIL=07:45 RUA_TURNS="12,pipette=24,recap=20"
export PLAN_ARGS="--host-env HOST2_VARY=1"                                         # settings of the plan, for simulators and drivers alike
export LOOP_ARGS="--frozen-share 0.1 --start-from /path/to/old_run/it_0043"      # --start-from: begin from another run's policy (of the same RL_MODEL: nothing checks it; the folder needs its `adapter/`)
rua/rl_lab/start_run.sh $RUN
```
- It makes, in this order: a frozen copy of the code (`RUN/code`), policy servers, one picture program per card, the plan (`RUN/fleet.json`), a check that plan and drivers number the verbs alike (`lists_agree.py`),
  simulators and drivers, the loop (kept alive by `keep_loop.sh`). `NO_LOOP=1` stops before the loop. Settings and defaults: head of the script.
- `RUN/code` and `RUN/fleet.json` are made once: a change of the code reaches the next run, not this one.
- **Say a switch in the plan** (`PLAN_ARGS="--host-env VAR=VALUE"`), not in `host_up.sh`: some are read by the driver as well, and both must have the same value (section 5).
- Without touching a card you can try: `freeze_code.sh DIR`, then in `DIR/code` `fleet.py plan --run DIR --slots 61-64 --cards 4 $PLAN_ARGS` (without slots and cards: a traceback), `lists_agree.py DIR`, `fleet.py status --run DIR`.
- **A whole task without simulator, card and model:**
  ```bash
  STEPS="HOST2_HAND_PARTS=2 HOST2_GC_SAMPLER=1 HOST2_PARTS_TOLD=1 HOST2_PARR_VENT=1 \
    HOST2_COVER_REPAIR=parr_4591,antonpaar_autosorb6100 HOST2_XRD_DOOR=2 \
    HOST2_FTIR_LID=1 HOST2_DR6000_LID=1 HOST2_DR6000_WIDE=2 HOST2_TURBISCAN_LID=1"
  env $STEPS $PY -B -m rua.host2.labtask.standin_run --task l6_lab1_gc_monitored_ester --out DIR
  ```
  plays the driver against a made-up lab in which every verb succeeds (the ester: 354 verbs in two to four minutes, score 1.0; `--max-commands 12`: 8 seconds; `--fail pick` and more: its head). `STEPS` is what `host_up.sh` starts every simulator with and what decides which steps a task has. Without it the made-up lab has other steps than the task's list (the ester 397) and the end says "next places: N steps asked differ from the task's list": harmless, one line each in `DIR/host/next_places.log`. It shows how a task runs and what a driver
  writes, nothing about hands. It needs no simulator and no card: any Python 3.12 with `numpy` and `pyyaml` will do for `$PY`.

**From one training to the next**
1. The loop ends by itself (`UNTIL`) or by `{"stop": true}` in `control.json`. The exam goes first: it uses the old run's simulators and servers.
2. `stop_run.sh` with the old run's folder; `fleet.py whose` for the new one: nothing.
3. A new folder, `start_run.sh`, `LOOP_ARGS="--start-from RUN_OLD/it_NNNN"`. The learning rate and the counts of which verbs come out differently do not come along by themselves (`LR`, `FOCUS_FROM`).
4. Right after: `loop.log` says "the run begins at round 1 with the policy .. and its optimizer", `ALERT` is not there, the first round is scored with most rows judged, then "serves after".
- A run that goes on keeps its code. Between rounds only what `control.json` knows can be changed; for anything else begin a new run.
- After a change of the code: the test suite (section 9), then one simulator a room with a whole reference answer (below).

**Who may stop what.** Slots, ports and cards are shared by everybody on the machine, so every tool ends only what was started for the folder it is given:
- `host_down.sh` without `RL_ROOT` stops nothing; another folder's simulator is left alone, with a line that says whose it is. `fleet.py down` and `ensure` the same; `--of OTHER_RUN` says on purpose that they are that run's (an exam does).
- `start_run.sh` on slots where others' simulators stand says so and starts no drivers there, or starts nothing. `serve_policy.sh load` into the server of another run that is training is refused, on purpose with `RL_SERVER_OF=THAT_RUN`; `stop` ends only a process that is really that server.
- By hand: only by a process number that you wrote down yourself, never by a name pattern. A running training is ended by the person who leads it, nobody else.

**How the lead is read** (`lead.py`, a line in `loop.log` and `lead.out` after every round, `lead.json`). A share of the tries (`--frozen-share 0.1`: a tenth; `frozen_share` in `control.json` wins) is played by the policy the run began with, the *frozen* one: same verbs, same rooms, same rounds, nothing is learned from them. The lead = how much more often the trained policies' tries are
done, after taking out how hard each verb is; ± one standard error, first over the last 5 rounds, then over the whole run, then by class.
- It is measured against **where this run began**, not against the untrained model; a new run starts at 0 again.
- Few frozen tries make it slow. A lead smaller than two standard errors says nothing, up or down; with a tenth of the tries frozen it took us about 15 to 30 rounds to see one.
- The whole-run figure lags: it contains the first rounds, in which there was nothing to lead by. The last five show where the policy is now, with three times the error.

**An exam** of one policy of a run, on that run's simulators, with the run's own code and settings:
```bash
export EVAL=/path/to/a/new/exam_folder                                          # one folder for all policies that are to be compared; each gets its `--name`
cd $RUN/code && . $RUN/run.env && export RL_CKPT=$RUN RL_ROOT=$RUN              # TASK, SLOTS, RUA_TURNS, RL_MODEL, PLAN_ARGS (the --host-env pairs) as in the run
rua/rl_lab/stop_run.sh $RUN --keep-sims                                        # the loop and the drivers end; simulators, servers and picture programs stay
QWEN_PORT=18980 rua/rl_lab/serve_policy.sh load $RUN/it_0043                    # once per server, and only the policy whose exam comes next
$PY -B rua/rl_lab/evaluate.py run --run $EVAL --name it_0043 --slots $SLOTS --cards $SIM_CARDS --task $TASK --verbs-each 12 --strict 0 $PLAN_ARGS --of $RUN \
    --policy http://127.0.0.1:18980/v1 --vision 4=http://127.0.0.1:18774,5=http://127.0.0.1:18775    # all servers and picture programs: RUN/fleet.json, "policy" and "vision"
```
- **Load one policy, hold its exam, then load the next.** The server's newest policy answers, not the one `--name` says. Loading an older policy also throws the newer ones off the server. So two policies loaded first and examined after it would be one policy examined twice.
  `evaluate.py run` refuses that: exit 2 before anything is written when the servers' newest policy is not the `it_NNNN` in `--name` (with `--of`: that run's), or the servers differ; exit 3 and no `result.json` when the policy changed in the middle: such an exam cannot be gone on with, take a new folder. A name
  without `it_NNNN` is only a label; who answered is printed and stands in `result.json`, `answered_by`. Afterwards `python3 -I -B rua/docs/read_try.py $EVAL/it_0043` counts who answered: it has to be that policy alone.
- `load`: `not a finished update` = the loop has cleared that policy's copy for the server (only the last three, the one before and the frozen one keep theirs; `adapter/` stays for all). Make it again, 3 seconds, no card:
  `$RL_TRAIN_PY -B rua/rl_lab/server_adapter.py --adapter $RUN/it_0005/adapter --out $RUN/it_0005/adapter_srv` with the run's `RL_MODEL`. A run that goes on clears it again.
- `--of $RUN`: these are that run's simulators, and one that hangs may be ended and started again. Without it an exam on another folder's simulators is refused (the guard has written down for which folder it started them): slots are numbers that all runs share.
- An exam that was broken off goes on with the same line. A picture program that the exam had to start again is written down in the exam's folder, and `stop_run.sh $RUN` leaves it on its card: `ls $EVAL/*/logs/eyes_*.pid`, `kill` the number in it.
- Compare only exams with the same slots, tasks, `--verbs-each`, turns and `--host-env` pairs: else they did not ask the same verbs. Without `--vision` the model sees nothing.
- **How far it gets alone**: `--strict 0 --alone 12` (60 simulators, five tasks) plays every task once from end to end; what the policy does not finish the helper does, counted. `--then stop` ends each simulator at its first such verb: much shorter,
  the same number of verbs in a row. `$PY -B rua/rl_lab/alone.py $EVAL/NAME` reads the verbs in a row from an ordinary exam's records.
- Exams have no near starts and no focus. The luck in one is large: 446 verbs asked of two policies gave an error of 2.3 points.
- **Rounds are not an exam.** S of two rounds differs by which verbs were asked, by near starts and by settings, not only by the policy. Inside a run only the frozen policy's share of the tries compares (`--frozen-share`, `lead.py`), and slowly: after seven rounds ± 0.03.
- For a small difference ask both policies the same steps, at the same time, on the same servers, dealt anew at every chain of verbs from an empty hand to an empty hand, and compare step by step. The package has no program for that: `evaluate.py` asks one policy after the other, each going on from what it left.

**How an exam is run and told**
- **Written down before it, and not changed after the first answer:** which policy (the one the loop itself calls good, nobody picks), which questions, the main number and its test, what else is told without a test, what is left out. Late changes stand in the plan with their time.
- All policies get the same version, switches, turns and starts, also those that only one was trained with; what the older ones see for the first time is said beside the number (in ours: the two cut-out pictures).
- **The number** is the difference step by step with its error, not the difference of two averages. Beside it: against whom, how often one policy's own two tries of a step disagree (0.20 in ours: the luck), trained and never-trained tasks apart, how tries ended (turns, robot calls, lost).
- Another weighting gives another number: lay only numbers of the same weighting beside each other from exam to exam.
- **Alone** (whole tasks, `--alone`) is another question: how far it gets by itself. Its answer is verbs in a row, not a share.
- A policy server may never let an old adapter go although nobody asks for it (a request that ended with an error counts as its user for ever); it is started anew with the run's own settings, not waited for.
- **Rooms on a card:** a picture program keeps `EYES_KEEP` rooms loaded (default 8, about 1 GB each). An exam over ten tasks has ten rooms: with 8 it throws one out and loads another all the time, pictures become slow for every policy alike and the card's memory runs down (at 3 GB the guard stops every simulator of that card). For ten tasks say `export EYES_KEEP=12` in the shell that starts the picture programs and in the exam's, which starts a lost one again; five labs need 8.

**One simulator, one try, by hand** (more than the README's quick start):
```bash
export RL_ROOT=/path/to/a/new/scratch_folder SLOT=1 CARD=0 PORT=19101 TASK=l6_lab1_gc_monitored_ester
RL_LAB=room:lab1 rua/rl_lab/host_up.sh $SLOT $CARD $PORT                # the room of the task's name; RL_BODY=unitree_h2plus for the other robot.  Prints nothing: $RL_ROOT/logs/start_slot1.json, faults in .err
curl -s http://127.0.0.1:$PORT/rua/health                               # "ok": true
# 1. the way through without a model: each verb ends at once and the helper does it (the first robot verb of this task is in command 7)
$PY -B -m rua.host2.wholetask labtask --port $PORT --task $TASK --model nothing --on-fail assist --max-commands 12 --out $RL_ROOT/try1
# 2. the task's verbs with their numbers
$PY -B rua/docs/steps.py $TASK            # with a word behind it only the lines that hold it
# 3. one verb with your own replies: the helper does all before number 28, then the driver writes spool/prompt_1.txt (system.txt beside it) and waits for spool/reply_1.txt
$PY -B -m rua.host2.wholetask labtask --port $PORT --task $TASK --model spool:$RL_ROOT/spool --on-fail assist --start-verb 28 --max-verbs 1 --out $RL_ROOT/try2
rua/rl_lab/host_down.sh $SLOT                                           # only a simulator that was started with this RL_ROOT; another's is left alone
```
- Up in about 1.5 minutes; the first try took 4 minutes (the room is opened), the second 2.3. A line `RUA_REFS_DIR ..: not used` is harmless.
- **A reply** is what the model would write: a few lines of thought and one block, for example
  ````
  I look where the hands are and fold the arms.
  ```python
  print(state())
  print(tuck())
  ```
  ````
  Then `prompt_2.txt` has what it printed. A verb ends with `done()` alone in a block, and only once a robot call's outcome has been read: before that `done()` is left out. Write the reply elsewhere and move it to its name: the driver reads it as soon as it is there.
- **The verdict**: `OUT/labtask.json`, `verbs`: one entry a verb with `verdict` (`success`, `code`: the verb's own, also when the helper did it afterwards: `assist` beside it says what he did; `ASSISTED` = never asked, before the start); the turns of a verb: `OUT/sessions/*.json`.
- **With pictures**: `rua/rl_lab/eyes_up.sh $CARD 18794 -` (ends with `kill $(cat $RL_ROOT/logs/eyes_18794.pid)`) and `RUA_VISION_URL=http://127.0.0.1:18794` before the driver's command. A model gets them as pictures; `spool` writes each
  as one long line of bytes into the prompt file: read it with `grep -v "^{'jpeg'" prompt_1.txt`.
- **The same verb by a served model**: `--model rl:$RL_ROOT/try3` instead of `spool:`, with `RUA_LOCAL_URL=http://127.0.0.1:<server port>/v1` and the same `RL_MODEL` as the server. The server: `RL_CKPT=$RL_ROOT QWEN_PORT=<port> RL_MODEL=.. rua/rl_lab/serve_policy.sh start CARD [RUN/it_00NN]`, needs
  60 to 120 GB of a card; `serve_policy.sh stop` ends it.
- The first task opens the room: 2.5 minutes, at worst 9, without a word on the screen. `--model`: `nothing`, `random`, `standin:FILE.json` (a list of replies), `spool:DIR`, `local_qwen`, `rl:OUT` (keeps every call as a training row), `claude_code` (a paid model through its own command line program).
- A **whole reference answer** = command 1 without `--max-commands` (11 to 40 minutes): `OUT/labtask.json` must say `end: task_finished` and `score.score: 1.0` (`task_success` stays false: the helper did it). It shows that nothing of the lab broke, not that a hand can do it.
- One simulator as an environment for another trainer: `rl_lab/env.py`.

**What a run writes** (`RUN/`): `gate/{gate,rest,near}.json` (the round, the verbs that rest, near starts); `drivers/slotN/verbs.jsonl` (every verb with verdict, reward readings, start, times), `samples_rNNNN.jsonl` (every model call: whole
prompt, reply, log-probs), `img/`; `round_NNNN/{samples.jsonl, stats.json}`; `it_NNNN/` (adapter, `train_log.json`, `steps.jsonl`); `rounds.jsonl`, `lead.json`, `learning.json`, `state.json`; `hosts/slotN/host.log`; `ensure.out` (repairs).

## 4. What the model reads, and what the host answers
**The text** is made anew for every verb (`host2/step_session.py`); a run keeps whole prompts in `samples_rNNNN.jsonl`: read one before you change a word.

| part | from |
|---|---|
| system: the robot, the frame, how a hand is turned, its shapes and limits | `bodies/<body>/manual.py` (`RUA_MANUAL=short`) |
| system: number of turns and minutes, rules of a block, the functions, what Python may do | `step_session.py`, `host2/manual.py`. Turns by class: `RUA_TURNS` |
| system, "Success: ..": what the judge asks of this class at the end, with the codes of what can be missing | `host2/manual.py` (`success_short`) |
| THE STEP: the one sentence | `skills/<class>/instruction.py` |
| FACTS: where things are, sizes, amounts, limits, measured as the verb starts | what a two-handed body reads is `short_facts` in `skills/<class>/facts.py`; for a pick it calls `pick()` in `skills/_facts.py`. `step_facts`, `_pick` there are the older long text: a change in them never reaches the model |
| THE START: hands, what they hold, where the robot stands | the host's state |
| CAMERAS NOW: three pictures (head, left wrist, right wrist); with `RUA_CLOSE_VIEW=1` (as we train) instead two cut-outs around what the step names, from the two cameras that show it best: of five, with `RUA_THIRD_CAMERA=1` of up to six, a third fixed one at the station | `host2/vision/` |
| the end of the first message: the `[target]` line as it is before the first turn, the hand's own place first (`RUA_FIRST_TEXT=2`) | `host2/first_text.py` |
| after every turn: what the block printed, one line per robot call (how it ended, what stopped it), the state, one `[target]` line, new pictures | `step_session.py`, `skills/_now.py` |

- Functions: `move`, `move_both`, `hand`, `fingers`, `posture`, `tuck`, `base`, `press`, `turn`, `actuate`, `hold`, `done`, `state`, `locate`, `seen`. A block holds up to 12 robot calls, 20 `state()`, 8 `locate()` / `seen()`; a verb up to 60 robot
  calls, more for tools and caps (`api.py: episode_caps`); the number stands in the system text ("up to 12, 124 in the step"), and [state] says what is left. A reply is cut after 1,500 tokens in training. `done()` counts in a block without a robot call after at least one robot call's outcome was read, or on the last turn.
- **What ends a block early.** The next call of a block runs also after one that was refused or stopped, with one exception (`HOST2_STOP_ON_MISS=2`, set for the driver in `settings.env`; 0 = never): a call that would open a hand that holds something is not run and ends the block when that hand's last move in it was refused or stopped more than 50 mm from its goal; the answer says so, the next block
  may open it. Not at an uncap, a push or a hinged part. Value 1 (every missed move ends the block) cuts blocks that work. Without training it makes no sure difference (places 277 of 354 with it, 266 of 356 without): it keeps the thing in the hand, another way has to be learned. `HOST2_STOP_RELEASE=2` (on in this version): the same thought for the `release` of a pipette and of a spatula's load.
- There is no chat: every call is the system text and **one** message; the start, the earlier replies (`== YOUR TURN 1 ==`) and their answers (`== FEEDBACK 1 ==`) are pasted into it as text.
- The first prompt of a try has 4,800 to 7,000 tokens with its two pictures (half of them under 6,100); later ones 5,000 to 27,000 (half under 9,100). Earlier turns stay in it word for word (`RUA_OLD_TURNS=whole`): the server and the trainer then compute only what is new. Only the newest message has pictures.
- Never shown: phi, the stage, the judge's reading, how a thing is done. The text gives facts and limits; the method is the model's.

**The pictures.** The simulator does not render. The host writes the room's visible shapes to a file once (`HOST2_VISION_DIR`) and then only gives poses; one program per card (`host2/vision/raycast.py`, started by `rl_lab/eyes_up.sh`) draws them:
640x480, flat colours, no textures, no shadows. A room's first picture takes 5 to 35 s, later ones 0.01 to 0.03 s. The same program answers `locate(name)` and `seen()`: where the cameras see a thing now, with a depth
camera's error; a hidden thing has no position. The driver finds it through `RUA_VISION_URL`; without it the prompt is text only. No pictures = an infrastructure failure of that verb, no row.

**Two cut-outs instead of three whole pictures** (`RUA_CLOSE_VIEW=1`, read by the driver; `host2/vision/zoom.py`). The step's sentence names its things; the picture program looks which cameras
show them best and sends two square cut-outs (256 to 512 pixels, never more pixels than the camera has there), each with a line: which camera, what is in the middle, how far, which way right and up are.
Cameras: on the robot an add-on kit (`cameras.json` "real": RealSense D435i in the head, a D405 on each wrist, on Unitree's own bracket; a lab can buy and mount them, a G1-D does not come with them) and two fixed 4K
cameras a station (`host2/vision/lab_cameras.json`). `RUA_ROBOT_CAMERAS=own` (driver; default: the kit) takes the cameras the robot is built with instead (`cameras.json` "own", from the maker's calibration of a real G1-D and of a
real H2-D): with them the named thing is clear in 131 of 153 recorded G1-D turns, with the kit in 144. A station's two places are chosen once, from the things that stand there, and kept in `fixed_<room>.json` beside the
room's geometry file; `HOST2_DOOR_PLACES=1` (host; on in this version) also counts the grips of hinged doors standing open. `RUA_THIRD_CAMERA=1` (driver; on in this version) hangs a station's cameras only where a lab can hang them (at the
ceiling, or within 0.2 m of a shelf, a wall or a housing; never inside a cupboard) and adds a third one for the first goal, grip or valve that no camera shows; a turn still has two pictures. `HOST2_GOAL_SLOT=1` (host; on in this version)
shows a rack's slot where it opens and says "hidden" when a wall stands before it. `locate()` and `seen()` use the same cameras. When no camera has the thing in sight, whole pictures (head, then a fixed camera) take the
place of cut-outs, and their line says so: a turn always has two pictures. On 57 recorded turns the named thing was clear
(30 % of its near side unhidden, 40 pixels) in 49, with the three whole pictures in 24; 400 picture tokens a turn instead of 900.
Limits: which camera sees the thing is worked out with rays in the simulator, a real lab needs a detector for it; the brackets and posts of the cameras are no bodies in the room, a hand passes through them;
a robot without "real" cameras uses its `cameras`.

**The routes** (`127.0.0.1:<port>`, JSON):

| route | what |
|---|---|
| GET `/rua/health`, `/rua/info` | busy, open episode, build, body, room, `busy_s` and `job`; the body's controls and limits |
| POST `/rua/labtask/open` `{task, start_station?, start_seed?}` | opens a task in its room |
| POST `/rua/labtask/verb` `{ep, spec}`, `/rua/labtask/end_verb` `{ep}` | opens a verb on the live scene (sentence, facts, state); the judge's verdict on it |
| POST `/rua/act` `{ep, action}` | one control: `reached`, `stopped`, `refused`, `contact`, `no_contact`, `done`, `diverged`, and the state |
| POST `/rua/observe`, `/rua/check`, `/rua/x/reward` `{ep}` | the state; the judge's reading now; the training signal (none of them moves the robot) |
| POST `/rua/labtask/walk`, `/assist`, `/mirror`, `/readout`, `/finish` | a walk; the helper; instrument calls and time of the text world; physical facts; the last command is done |
| POST `/rua/vision/poses`, `/rua/x/manual`, `/rua/close` | poses for the picture program; the robot's text; ends the episode |
| `/rua/reset`, `/rua/next` | the older bench path |

One episode at a time (`BUSY` 409 otherwise); one nobody asks for is closed after 20 minutes. Errors: `api.py: HOST_ERRORS`.

## 5. Switches and speed
- **Which are yours: `docs/SWITCHES.md`**, about thirty. The other six hundred belong to the version: each is a mend of the lab, the robot's controls, the judge or the text that could be compared with and without; one comment each in `rl_lab/host_up.sh`.
- Layers, the later wins: the default in the code, `rl_lab/host_up.sh` and `rl_lab/settings.env`, your environment, the plan (`fleet.py plan --host-env`, kept in `RUN/fleet.json`). By hand: `VAR=VALUE` after the port of `host_up.sh`.
- Some are read by the driver as well; they stand in `settings.env`, not in `host_up.sh`. If a room setting of plan and simulator differ, `fleet.py` starts no driver and writes `RUN/ALERT`; for any other switch nothing says so, its part in the driver just does not act. The driver words the `[target]` line itself, with `skills/_now.py` and the packs' code:
  a switch that changes this line belongs into the plan.
- Some switches change which verbs a task has and so all verb numbers (`HOST2_HAND_PARTS`, `HOST2_GC_SAMPLER`, `HOST2_RIGHT_LEAF`, lids, covers, room variants): `fleet.py: verbs_file` picks the list; a new combination needs a new list (section 7).
- A new switch: default 0 in the code, one comment and `VAR=${VAR:-0}` in `host_up.sh` (in its last command, one very long line of such pairs), or a line in `settings.env` when the driver reads it, and a test that 0 is the way it was. Only a proven one is set to 1.
- **Speed.** A verb costs about 2 wall seconds per simulated second on one or two cores with many simulators running (about 1 alone); there is no number for room 2 below. What one physics step (1/120 s) costs, in ms, one core, robot standing or working in the open room:

  | | lab 1 | lab 3 | lab 4 | lab 5 |
  |---|---|---|---|---|
  | physics itself (contacts, joints) | 3.6 | 2.7 | 1.7 | 1.7 |
  | things follow the instrument they lie in | 1.1 | 3.6 | 0.3 | 1.4 |
  | doors, lids, couplings, the room's rules | 1.9 | 1.3 | 1.3 | 1.2 |
  | caps | 1.2 | 0.4 | 1.0 | 1.7 |
  | drives and joint targets | 3.7 | 2.0 | 2.0 | 1.9 |
  | grip force, which finger is on what | 1.4 | 0.9 | 1.0 | 2.6 |
  | our arm and finger code, reads, rest | 2.2 | 1.5 | 1.9 | 2.1 |
  | **a step** | **15.0** | **12.4** | **9.2** | **12.5** |
  | with `HOST2_STEP_LIGHT=1` (as we train) | 11.1 | 10.5 | 6.5 | 9.6 |

  So physics is a quarter or less; the rest is the lab's rules in Python. Between the steps the arm solver costs almost as much again; `HOST2_ARM_FAST=1` makes it 2.6 times faster. Both give the same numbers to the last digit (two whole answers compared).
  A hand's motions in lab 4: 333 s before, 240 s with both.
- Each speed setting with its proof: `host2/SPEED.md`. `HOST2_FAST=0` turns them off, `HOST2_FAST_SHADOW=1` compares every kept answer with the lab's own.
  `HOST2_DRIVE_SLEEP=1` changes poses slightly: not for exact comparisons.

## 6. Adding a robot body
1. **The pack** `bodies/<body>/`: `__init__.py` with `BODY = _base.Body(...)` (arms, hands, base, `offers`, ...); `spec.py` (every number with its source); `session.py` (the controls of `bodies/_twohand/contract.py`: `act()`, `observe()`);
   `manual.py`; `terms.py` (words for its hand parts); `checks/primitives_check.py` and its result. Put an ability under `offers` only when the check shows it.
2. **The adapter** in `host2/bodies.py`: a class with every method of `HandBody` (its docstring lists them); the name in `NAMES` and `get()` there, in `NAMES` of `bodies/__init__.py` and in `TWO_HANDED` of `host2/manual.py`.
3. **What training needs on top.** Without an optional piece the body still trains, with the loss named.

   | piece | for | without it |
   |---|---|---|
   | `manual.py: short()`, `points()` | the short manual; positions as the hand's grip point | the full manual; positions are the palm's |
   | `cameras.json` | pictures: per camera its link, mount, angle, size | no pictures: no training with sight |
   | `place_base` (session), `walk_pose`, `ready_pose` (adapter) | placed walks, arrival with ready hands | walks are driven; the arms stay tucked |
   | `take` (adapter), `grips.json` | the helper hands a thing over after a failed pick | it stays with the helper, its later verbs too (optional) |
   | `around.py` | the way finder (`HOST2_MOVE_AROUND`) | moves are straight until they touch something (optional) |
   | `closing.py`, `reach_table.json` (made by `checks/reach_table.py`) | facts about grip height and reach | those lines are missing (optional) |
   | `stands.json`, `door_stands.json`, `startreach.py` | proven places to stand for a verb | the usual place at the station (optional) |
   | `nearstart.py`, `near.json` | near starts | every try begins far (optional) |
   | `rl_lab/doable/<body>.json` | which verbs the helper does | every verb is asked (optional) |

4. **Do not change a lab rule, judge or bridge**, and never write a robot's, link's or hand's name into them. Tests hold this: `tests/test_host2_bridges_1219.py`, `test_wholetask_host2.py`, `test_host2_fastpaths_1219.py`,
   `test_bodies_registry.py`, `test_body_terms_1219.py`; add your own `test_body_<body>.py`.
5. **Borrow first.** Vendor code goes under `bodies/_vendor/<repo>/` unchanged, with its licence and a line in `SOURCE.txt`.
6. **Try it**: section 3 by hand with `RL_BODY=<body>`, one whole reference answer, then each kind of verb by hand; write what worked into `rl_lab/doable/<body>.json`.

## 7. Adding a task, an instrument, a skill
**A task** (a new job in one of the rooms)
1. The job itself (world, recorded command list, milestones) is written in the text world, `lab/textworld/Chemistry-Sim/chemlab/chemlab/labtasks/l6_*.py`; the code here only reads it.
2. Its verb list: `$PY -B -m rua.host2.labtask.compile --task T --name NAME_verbs --work DIR` (one to four minutes, no simulator) writes `host2/checks/room/NAME_verbs.json`.
3. Its room: `$PY -B -m rua.host2.room.make_inventory --task T --lab labN --carrier STEP --verbs LIST [--add-instruments a,b]` writes `host2/room/inventories/T.json` (add `--dump FILE`, or it leaves a `.session` folder beside the list). `STEP` = a first step of the
   older index (`l4_spray_dry_yield_1/1/base`) whose scene already has most of the instruments. A second run over an existing file keeps only its `gold_changes`, `same_unit` and `stations`: other lines written by hand (`arrange`, `record_shift`, ..) are lost. What the fields mean: `host2/room/port.py`, `carrier.py`, `place.py`. Where the room has no place the command list names, `gold_changes` replaces lines of it.
4. With `gold_changes` or with switches that change the list, compile it as the room plays it. `settings.env` is put by itself, what stands in `host_up.sh` is not: put `env $STEPS` (section 3, "A whole task without simulator") in front of the command, or the list is short of verbs and nothing says so:
   `$PY -B -m rua.host2.labtask.compile_room --task T --out FILE --work DIR`. The file's name follows `fleet.py: verbs_file`: `NAME[_variant][_parts]..[_leaves]_verbs.json`; **without the file a run silently takes the older list, and nothing notices it**: `lists_agree.py` compares driver and plan, and both fall back to the same one. The sign: rows with `n` 0 in `verbs.jsonl` (a new verb has no number). Ask before a start which file is taken:
   `$PY -B -c "import os, sys; sys.path.insert(0, '.'); from rua.rl_lab import fleet as F; print(F.verbs_file('$TASK', dict(os.environ)))"`.
5. Register it: `rl_lab/fleet.py: VERBS`, and in `host2/labtask/milestones.py` which milestones are read from the scene.
6. One whole reference answer (section 3), then the kinds of verbs that are new, by hand, into `rl_lab/doable/<body>.json` (`shown`, `not_shown`, `impossible` with the reason). `curriculum.py tasks` counts them.

A **variant** of a room is a second file `T.<variant>.json`, chosen by `HOST2_ROOM_INVENTORY=T=<variant>`; if it changes the commands it needs its own list.

**Adding a step to a task** is such a variant: copy the inventory to `T.<variant>.json`, add the command as one line of `gold_changes`, compile its list (point 4), name the variant in `HOST2_ROOM_INVENTORY`. Tried with one more swirl in the ester: 355 verbs instead of 354, and the driver plays it (without a simulator).

**An instrument**
1. Its asset, contract and runtime come from `lab/snapshot` (section 8). In a room it is a line of `add_instruments` in the task's inventory, and a station where a body stands (the room's station table).
2. Keys on its panel are pressed by the `press` pack when the asset names them as press targets. A lid, door or lever that a person moves is a row of `HAND_PARTS` in `host2/labtask/expand.py` (joint, goal, source of how it is really done);
   until a hand has done it, a row in `HAND_PARTS_WAIT` leaves it to the lab.
3. A fault of the asset (a door without a grip, a lid that is a slide) is mended as the scene is built: a module like `host2/lid_repairs.py` with a `RepairPart`, named in `host2/scene.py`, one setting, numbers from the maker's documents; then it belongs
   into the asset library.
4. A new part changes the verb lists: compile them again.

**A skill pack** `skills/<class>/`

| file | what it gives |
|---|---|
| `__init__.py` | `PACK`: title, chemlab commands, `needs` (abilities), the success rule the model reads, codes |
| `instruction.py`, `facts.py` | the sentence; where things are, sizes, amounts, limits, in the action frame |
| `scene.py` | what the scene needs when the verb starts |
| `judge.py` | `check`: success, code, progress; objects only |
| `reward.py` | `phi`, the signal of a turn. It rises all the way to success, pays no standstill, never pays for giving up |

- A new class also goes into `api.py: RUA_CLASSES`, `VERB_CLASS_OF` in `robot_harness/executors/rua.py`, the `[target]` line in `skills/_now.py` and the stage table in `rl_lab/CONTRACT.md`. Then `$PY -B -m rua.skills --write-cards`; `--check` says whether the cards are current.
- A pack says what must happen to the objects, never how a hand does it. The environment states facts and refuses factually; the model finds the way. A rule that surprises is changed.
- Check a new reward with `rl_lab/reward_check.py` on a live simulator: doing nothing, looking, random motion, half the job, the whole job must come out in this order.

**When a step counts as doable.** The measure: *every single step can be done*. Whole tasks need no proof for that.
- **It counts** when a hand (hand-written calls) or the policy did it once and the lab's own judge said OK, with the **same act** (this step, at this station, from this place), the **same state** (as the steps before leave it: cap on or off, lid open or shut, what a hand holds) and the **same start** (from where the walk ends, the robot takes the
  thing itself), in the room and version the training plays, within the step's own calls (60, more for caps and tools: `episode_caps` in `api.py`; answers: `RUA_TURNS`).
- **It does not count:** a thing put there by a script; a state written by hand; places read out of the simulator's own state (`/rua/truth`) and not from what the model is given; a room with lifted limits (calls, places, equipment nobody has allowed); a loosened judge; an OK from a wrong start (a lid that was shut already); an act no real person does (section 13); the same move on the same kind of thing elsewhere. All of these are good
  for measuring: say so in the same sentence.
- **By hand** in a trial simulator (section 3, "One simulator, one try, by hand"). Did it need more than one try, do it twice more. Equal starts with equal moves come out equal to a tenth of a millimetre: **five equal tries are one try**. "3 of 3" needs three that differ; say how.
- Three tries without an OK: stop, and write the cause in mm, degrees or newtons and the one thing that would cure it. Until then the helper does the step (`doable/*.json`) and it stays *open*.
- Told as n of all hand steps, the weak ones as open: the table is in `KNOWN_LIMITS.md`. How *surely* a policy does them is another number.

## 8. The lab's folder
- `lab/snapshot` is what a simulator loads, `lab/planner` what a driver plans with (the same lab as text, without meshes), `lab/textworld` the chemlab text world and the Matterix it reads, `lab/rooms` the five rooms. `rua/where.py` names the setting of each.
- They belong together with the code: the verb lists, the table of what can be done and some files that the code knows by their sums (a speed-up whose file has changed switches itself off, nothing else) come from this very lab.
- To change an asset or a rule: copy `lab/snapshot`, change the copy, start with `RH_SNAP=/path/to/the/copy RUA_OVERLAY=a_new_name`. Smaller mends are made as the scene is built and touch no file: section 7, "An instrument", point 3.
- `/rua/health` shows the build in use. The number of a run's frozen code is `RUN/code/CODE_ID`; the same code has another number in every folder, because the files name their folder.

## 9. Tests
```bash
rua/rl_lab/suite.sh --mine rua/skills/pick/facts.py   # while you work: the tests that can reach your files (mostly under a minute; a file that everything reads, like _facts.py, counts as a whole suite: minutes, and it waits its turn)
rua/rl_lab/suite.sh                              # everything (the first time it asks for NVIDIA's licence, like a simulator); a test file that passed today and read nothing that changed since is counted, not run again
rua/rl_lab/suite.sh --full                       # everything runs; some 60 tests are skipped, most of them because they need our own archive of older versions
rua/rl_lab/suite.sh rua/skills/test_skills.py    # some files
rua/rl_lab/nocard.sh $PY ...                     # any other program that needs no card: an empty CUDA_VISIBLE_DEVICES does not keep it out of the card's driver, where it holds up a training
```
The tests run in a private copy of the tree taken at the start, on free cores (`SUITE_CORES`), no simulator, no card. They read files of `lab/`, USD files with Isaac Sim's own libraries and the model's tokenizer: `RL_SIM_PY` has to be set (and `CHEMLAB_LAB`, when `lab/` does not lie beside `code/`); without `RL_MODEL` the eleven places that count words with it are skipped, nothing fails. The last line says passed and failed; how it knows what a test can reach: `rl_lab/suite.py`.
Run it without the training's variables in the environment: the tests expect the defaults. Groups: `test_body*`, `test_bodies_registry` bodies; `test_host2_*` bridges, no robot names; `test_labtask*`, `test_wholetask_host2` the driver;
`test_rl_*` the training; one file per switch (`test_<topic>_1222.py`: the number is the day it was written).

## 10. Design rules to keep
- Body-neutral: rules and bridges read only `HandBody`; a robot's words only in its `terms.py`.
- No hand-written workarounds in the environment and no recipes in the text. Physics decides wherever a thing has a body; what is booked instead stands in `KNOWN_LIMITS.md`.
- Reinforcement learning only; hand-written solutions are tests, never training data.
- Reuse before writing: vendor code, Isaac Lab, the lab's own code. New assets follow a specific real product with cited data; a value without a source is written as unknown.
- The room and the order of the job are always whole. Within it the model is asked for a choice of the verbs; the helper does the rest. Results are told for whole tasks and also verb by verb.
- Simulators only through the guard.

## 11. What works and what does not yet
**What the robot has done, job by job, and what nobody has done yet: `KNOWN_LIMITS.md`. What training has shown: `README.md`.** Step by step: `rl_lab/doable/<body>.json` (`shown`, `not_shown`, `impossible` with the reason); counted for the settings in force: `$PY -B rua/rl_lab/curriculum.py tasks`. "Shown" there = this *kind* of verb worked at least once, not that every one was tried.

- All ten jobs open in their rooms, and the whole reference answers come out with 1.0: nothing of the lab breaks on the way (the command: section 3, 11 to 40 minutes a job).
- A training runs through a night with the 27B: rounds, updates, hot swap. The longest ran 12.8 hours, 61 updates; simulators and drivers that broke were started again by themselves (11 and 12 times); one limit of the update check had to be raised by hand three times on the first evening (section 13).
- No whole job is done alone. What ends a try from the first step without any help: a part not turned or opened far enough (21 of 63), no firm hold (16), the hand did not get there (7), a thing fell (6).

**How fast** (60 simulators, four cards, two policy servers, 2,200 model calls a round; the 27B):

| | a round | tries an hour | an update |
|---|---|---|---|
| the longest training, 61 rounds | median 12.0 min, eight in ten 10.3 to 14.2 | 1,330 | median 4.9 min |
| a second one, 20 rounds | median 10.3 min, 7.3 to 13.0 | 1,850 | median 4.7 min |
| the last one, rounds 1 to 9 | median 12.4 min, 11.1 to 17.0 | 1,490 | median 4.8 min |

The update runs beside the next round. The first round of a run is longer (13 to 29 min): rooms open, servers fill. A try = one verb asked of the model, far, near and frozen starts together.

**Known limits of the training**
- Planning is not trained: the recorded command list is typed (`--terminal planner:MODULE:FACTORY` is a hook only). Walks are placed.
- Pictures are plain, instrument screens are dark.
- Verb lists, settings and doable table belong together; numbers of exams with other lists do not compare verb by verb.

**The second robot, H2 Plus** (`RL_BODY=unitree_h2plus`) goes through the whole path. It has a way finder, near starts and grips for the hand-over. Only a few kinds of step have been done by hand with it; most kinds have no row yet. Its pelvis is held by the simulator: no walking, no balance. No training with it yet.

## 12. How the tasks are meant
- Tasks are lab-level: a whole lab, fetch from stores, move between instruments, deliver, load. The whole lab stays loaded.
- A training rollout goes through a whole task, the verbs the model is not asked for done by the helper. Walks are placed, not driven, and are not trained.
- The trained model must see.
- Two robots, G1-D with Dex3-1 and H2 Plus; the lab's rules know neither.

## 13. What is paid, how it learns, what goes wrong
**What is paid** (`rl_lab/reward.py`, `CONTRACT.md` sections 1 and 2):

| what | value |
|---|---|
| a turn | the change of phi, the verb's progress between 0 and 1 as the scene shows it: a hand nearer, a grip, a lift, a cap's turns, a door's angle |
| the end of the verb | 1 when the judge says done, else half of the progress made |
| the next hand verbs of the same command | half of what the next one got, a quarter of the one after; **in our trainings nothing** (`next_gamma` 0) |
| the task's final score | a fifth of it, times the share of verbs the model did itself |
| costs | nothing ran 0.05, cut off 0.10, a wrong `done()` 0.15 x (1 - phi), no try 0.10, dropped / knocked over / spilled 0.15, pushed away / wrong key / wrong port 0.05; harm at most 0.30 a verb |

- These are the defaults. A run can change these (`control.json`; the full table: `rl_lab/CONTRACT.md`; a new training has the defaults; the values after "runs" are what we used): `blocked_grip` (how much less a done pick pays whose hand does not fit where the thing goes next; default and runs 0), `next_gamma` (the share of the next verbs; default 0.5, runs 0), `lying_pick` (what the end of a done pick pays when the thing lies in the hand; default 1, runs 0.6), `wrong_done` (what is left of the half for progress after a wrong `done()`; default 1, runs 0),
  `turn_clock` (`actions`: later turns count less by the robot calls made, not by the turn, so a longer block saves nothing; default: every turn counts the same, runs `actions`).
- S = the weighted mean of this over the hand verbs of the task's list, in a round over those the simulators passed; skipped, helped and never reached verbs count 0. Compare S only between rounds with the same settings: it depends on which verbs were asked and on the near starts.
- No row for the training: broken simulator, `DIVERGED`, a reading that was lost, a verb already done at its start, everything the helper did, the tries of the frozen policy.

**The loop** (`rl_lab/loop.py`). Open round k, score round k-1, update, swap, wait for round k. Which verbs are asked (`curriculum.py`): those whose tries come out most differently, a floor per class, a few by lot; the rest rests with the helper
(1.4 s instead of minutes). Credit: value of the state plus a share of what follows (`advantage.py`; `gae3` also reads the words of the start and of the last outcome). Update: policy gradient on the calls' own log-probs (`train_ppo.py`), a small LoRA adapter, loaded beside the base weights while everyone goes
on; after each swap the server must compute what the trainer computed. The update check takes back an update that runs away. With `on_bad: halt` (default) the second time within 5 updates ends the run. With `hold` none does: the second time it goes back to a policy that three rounds have proved, the third time that one plays on and nothing is learned until `"hold_over": N` (the round the hold began, `ALERT` says it) stands in `control.json`.
**The update check: entropy.** Two ways. *Absolute, say it so:* `{"guard": {"entropy_watch": 0.7, "entropy_top": 1.0, "entropy_low": 0.08}}` in `control.json` (what we used): the mean entropy per token of a *round's* own answers; over `watch` one line in `ALERT` and nothing else, over `top` or under `low` the policy that gave them is taken back.
*The default* judges an update against the run's **first** one (at most `entropy_max` = 1.6 times it) and can end a healthy run (the entropy of our longest training rose from .19 to .70 and came down again while it got better): set the absolute limits. That number also belongs to the policy the update *starts*
from, so the loop goes back to that very policy, reads the same number again and halts (exit 4, `keep_loop.sh` does not start it again). Look at `entropy` in `it_NNNN/train_log.json`; `loop.log` says `control: guard entropy_top None -> 1.0` when a limit is taken over. Reply length, replies without code, cut replies and KL keep their limits.

**How long a prompt may be.** Every answer of a try is one row for the trainer, and its prompt holds the whole try so far: it grows by some 800 tokens a turn. A row whose prompt is over `max_tokens` is not learned from. The setting is the loop's: `LOOP_ARGS="--max-tokens 42000"`, or `{"max_tokens": 42000}` in `RUN/control.json` between two rounds; not said: 32000; 0: no limit. What goes missing is always the **end** of long tries. `loop.log` says after every update how many rows that were and of which steps, with a `WARNING` when it is more than 1 % of the rows, or when a step has no row left from some turn on (`rounds.jsonl`, `update.too_long`: all of it). `ALERT` is not written for it.

Steps with up to 36 turns (`RUA_TURNS`) need `--max-tokens 42000`. With 32,000 about 0.3 % of our rows were left out, mostly the ends of long scrapes and doors.

Does it fit on one card? **Reckoned, not run**, from the trainer's own sizes (`rl_model.py: trainer_sizes`; trees of about 95,000 tokens peaked at 88 to 94 GB of the 95 allowed): the 27B with one row of 32,000 / 42,000 / 46,000 tokens alone 70 / 73 / 74 GB of 95; the 9B 40 / 44 / 46 GB of 60. Longer rows make no larger trees, the trees are cut to the memory. What to keep in mind: a tree that does not fit is cut in two, but one single row that does not fit ends the update, and the round's rows are lost. That would happen to the 27B with `--prompt-grad 1` (not the default) over about 39,000 tokens. The policy server has to take the prompt as well (`QWEN_CTX`; the 27B's default is 65,536).

**What goes wrong, and how one sees it**

| sign | what it is | what to do |
|---|---|---|
| `RUN/ALERT` | somebody has to look; the line says who wrote it | read it, then `loop.log`, `ensure.out` |
| `RUN/HALTED.json` | the update check took a policy back twice | look at the round it names. Is it `entropy .. x the first update's`: read "The update check: entropy" above and set the absolute limits first, else it halts again. Remove the file, start again |
| `ALERT`: `HOLD since round N` | with `on_bad: hold`: the third run-away; the proved policy plays on, nothing is learned | look at the rounds before N; then `"hold_over": N` in `control.json` |
| `fleet.py status`: `host dead`, `driver --` for minutes | repairs do not get through | `why` in `RUN/ensure.out`: no free cores (`NoFreeCores`), the slot is locked, the card is full |
| no driver starts, "the simulator has the room X, the plan Y" | a switch in only one of the two places | say it in the plan (section 5) |
| `start_run.sh`: "a driver would number its verbs by another list than the plan" | a switch changes the verbs and no list was compiled | section 7 |
| `start_run.sh`: refused, another `TASK`, `SLOTS`, `RUA_TURNS` | the plan is made once | another run folder |
| a simulator is slow for a long time | `busy_s` and `job` in `/rua/health`; the watchdog ends a step over 60 s and a control over 900 s | `hosts/slotN/host.log`, `hang_stacks.txt.last`, `hangs.jsonl`; it comes back by itself |
| many `HOST_ERROR` or `DIVERGED` in `verbs.jsonl` | a thing of the scene blows up | the same `key` each time? then it is that verb's scene |
| a verb is never done by anybody | the hand cannot, the judge asks more than a person would, or a fact is wrong | read its prompt and the stage at which phi stops; do it by hand (section 3); never loosen the judge for it |
| `kl_first_same` in `train_log.json` above 0.003 | trainer and server do not run the same model | `serve_policy.sh check`, the model folders |
| S rises, nothing else does | other verbs or more near starts | `lead.py`, `progress.py`, `by_start` in `stats.json`; in the end only the exam |
| replies get longer, `no_code`, `cut` rise in `loop.log` ("drift") | the policy runs away | lower `lr` in `control.json` before the update check does it |
| pictures missing | the card's picture program is gone | `ensure.out`; it is started again after 180 s |

**The environment's own faults first.** A step that is lost again and again is ours until shown otherwise. Eight kinds, all of them found here, seven with the count that finds them in the records (`python3 -I -B rua/docs/own_faults.py WHAT RUN`, reads only, half a minute; `--rounds 5-9`, `--show 6` names tries for `read_try.py`):

| our fault | as it was found | the count |
|---|---|---|
| **a false no**: "cannot" where it was only not found, or not looked for | "no way around was found" = a search that ends by the clock after 1.2 s, 2.4 s with a thing in the hand. 778 tries read it; the same move asked once more went in 128 of 426 cases; in 956 it was never asked again | `said RUN "no way around was found"`: the last line |
| **a false yes**: a place named that is none | poses named although the same sentence says that the hand would be inside something: 4 of 104 moves sent there arrived, else 1,195 of 1,734. A named number draws the hand whatever stands behind it | `named RUN`: `goal_inside`, `IK_UNREACHABLE` |
| **a place without the way to it** | the pose is clear, something stands before it: 90 of those 1,734; a pipette in its stand among its neighbours | `named RUN`: `in_the_way`, `contact` |
| **true only for an empty hand** | a pour's "to the right to 75 deg" was the arm alone; with the bottle in the hand it is 41 | `said RUN "WORDS"`: the lines "with a thing in a hand" and "with empty hands" |
| **pay against a detour that is needed** | a quarter of the done picks first lost 0.35 of their progress: the hand has to go back or round, and that answer is charged | `dips RUN`: the steps in which the *progress* fell on the way in at least half of the done tries |
| **a helper that leaves a rule on** | the helper let a watch glass go while it made the start; the judge remembered it and called the model's good placing DROPPED | `starts RUN`: "asked, not come about" |
| **an act that is not real** | a syringe "emptied" by leaning it, a vial of powder set onto the melting point instrument; the lab books them all the same. Those we know stand in `KNOWN_LIMITS.md` | `acts RUN`: each kind of act once, with the number paid. Two questions a line, the maker's manual open: is the movement a true part of the real act, and would the result come from it alone? It knows only what the model was asked; what the helper alone does stands in the step list |
| **a line that is not so**, or two lines of one message against each other | a bottle IN the straight way was told "on its left from y 0.44 on, on its right from y 0.40 on": a free lane through it (13 of 1,368 ways in). A hose end that had fallen over was told "at its rest place", its axis level beside it | none finds it: read one whole first message of each kind of step (`read_try.py`) as somebody who knows nothing, and hold every line against the others. Once it is found, `said RUN "WORDS"` tells who read it and whether it cost anything (the hose end: 12 tries, all done) |

- The counts say where to look, not who is guilty: who stands before a wall reads the sentence about it. Read ten of the tries named, then ask a hand (section 7). One case explains one case.
- Then the whole class: the same sentence, rule or pay at every other thing. Mended in what is *said* or *asked*, behind a switch with default 0, never by a hint and never by a milder judge. Say what was looked at ("not found in the 2.4 s it was looked for"), not more.

What breaks and repairs itself, in detail: `rl_lab/README.md`, "When a simulator breaks", "When the training breaks".

## Sources
`rl_lab/CONTRACT.md`, `rl_lab/README.md`, `docs/SWITCHES.md`, `host2/SPEED.md`, `skills/INDEX.md`, `bodies/_twohand/contract.py`, `bodies/_vendor/SOURCE.txt`, the docstrings named above.

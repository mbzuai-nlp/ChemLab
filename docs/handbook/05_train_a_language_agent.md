# Train a language agent

**English** · [中文](05_train_a_language_agent_zh.md) · [Map of the handbook](README.md)

Goal of this page: you understand what the lab pays a model for, start a training, and can tell from its records whether the model is learning or something is broken.

The training needs graphics cards: one of 140 GB for a small try, four or eight for the real one. Sections 1 to 3 need none; they show the reward at work in the lab from [the first ten minutes](01_first_ten_minutes.md). If you have not played a set of tasks yet, begin with [run your own agent](04_run_your_own_agent.md).

## 1. See the reward, turn by turn

During a training the labs run in a server of their own, the *environment server*. The trainer asks it for a lab, sends the model's commands and gets back what the lab said and what the command was worth. You can ask it yourself. In the folder `chemlab/training`, with the lab's Python:

```bash
mkdir -p ../build
python env_server.py --port 18911 --n 2 --log ../build/episodes.jsonl --turn-rewards --graded \
    --max-turns 1:101,2:151,3:151,4:301 --repeat-cost 0.005 &
```

After a moment it says `env server ready on 127.0.0.1:18911 with 2 envs`. It goes on running in the background; `kill %1` stops it at the end of the page (`jobs` shows its number, if you have started more than one thing). Save this as `watch_reward.py` in the same folder. It plays a reference solution and prints every turn that was worth something:

```python
"""Watch the reward of every turn: a reference solution is played against the environment server.   python watch_reward.py TASK [STOP_AFTER]"""
import json
import sys
import urllib.request

from chemlab.rl.experts import split_gold
from chemlab.rl.tasks import resolve


def post(route, what):
    with urllib.request.urlopen('http://127.0.0.1:18911' + route, json.dumps(what).encode()) as reply:
        return json.load(reply)


task = sys.argv[1]
commands = split_gold(resolve(task)['gold'])
stop = int(sys.argv[2]) if len(sys.argv) > 2 else len(commands)
episode = post('/reset', {'task_id': task, 'tag': 'train'})['ep']
print('turn  progress  reward  command')
for n, command in enumerate(commands[:stop], 1):
    now = post('/step', {'ep': episode, 'action': {'name': 'bash', 'arguments': {'command': command}}})
    line = next((x for x in command.split('\n') if not x.startswith('#')), '')
    if abs(now['turn_reward']) >= 0.0005 or n in (1, stop):
        print('%4d  %8.3f  %+.3f  %s' % (n, now['progress_score'], now['turn_reward'], line[:90]))
    if now['done']:
        break
end = post('/finish', {'ep': episode})
print('handed in: ' + '  '.join('%s %s' % (k, end[k]) for k in ('passed', 'q', 'outcome', 'process', 'penalties', 'rb_return')))
```

```bash
PYTHONPATH=.. python watch_reward.py l4_acid_base_extraction_s943676895
```

The task: get benzoic acid out of a mixture. Dissolve it in base, separate the layers in a funnel, add acid so that it comes out again, cool it on ice.

```text
turn  progress  reward  command
   1     0.000  +0.000  r() { echo "+ chemlab $*"; chemlab "$@"; }
  17     0.111  +0.022  r robot pour --to $F --all
  20     0.361  +0.050  for K in $(seq 1 3); do
  22     0.416  +0.011  r robot pour --to bottle_100ml_1 --all
  24     0.472  +0.011  r robot recap bottle_100ml_1
  28     0.869  +0.079  r robot pour --to $E --volume 9.4mL
  36     1.000  +0.026  r wait 20min
  37     1.000  +0.000  r robot look $E
handed in: passed True  q 1.0  outcome 1.0  process 0.2  penalties 0.0  rb_return 1.2
```

The mixture is in the funnel: something is paid. Three washings: more. The acid makes the product fall out: most of all. Fetching glassware is worth nothing by itself; it only makes the next payment possible.

Now hand in after turn 28, before the cooling:

```bash
PYTHONPATH=.. python watch_reward.py l4_acid_base_extraction_s943676895 28
```
```text
handed in: passed False  q 0.955919  outcome 0.4779595  process 0.173859  penalties 0.0  rb_return 0.6518189
```

`rb_return` is the sum, the pay for the whole try: 0.65 instead of 1.2. (From run to run the last digits differ a little, because nobody pours exactly the same amount twice.) This is the idea of the whole reward: half-done work is worth something, so a model that never finishes can still learn; finishing is worth much more.

## 2. What is paid

For an experiment (L4) the parts are:

| part | in the reply | size |
|---|---|---|
| how good the result is, 0 to 1, from the true state of the lab | `q` | half of it is paid |
| every check passed | `passed` | 0.5; 0.4 if the try was cut off from outside |
| progress over the task's milestones | `process` | 0.2 in all, paid on the turn that makes it |
| refused commands, needless repeats, small accidents | `penalties` | −0.01, −0.005 and −0.05 each, with a cap |
| a severe accident, for example a closed vessel heated | | the try ends at −0.2, and the pay for progress is taken back |

For L1 to L3 it is simpler: half for passing, half for the checker's partial score. The exact rules: [chemlab/training/README.md](../../chemlab/training/README.md#how-it-trains) for this training, [chemlab/rl/README.md](../../chemlab/chemlab/rl/README.md#the-reward) for the lab's plain reward.

Nothing is read from what the model says about its work. A report counts only where the task asks for one, and then it is compared with the truth.

## 3. How a model learns from it

```mermaid
flowchart LR
    T[a task] --> G[16 labs with the same task]
    M[the model] -- commands --> G
    G -- replies --> M
    G --> R[16 rewards]
    R --> C[better or worse than the others?]
    C -- update --> M
```

The method is called GRPO. The model tries the same task 16 times (a *group*). A try that did better than the others becomes more likely, one that did worse less likely. Nobody shows the model a right answer.

From this follows the rule that matters most in practice: **a group teaches only if its tries differ.** If all 16 succeed, or all 16 fail in the same way, there is nothing to compare, and the group is left out. So the tasks must be neither too easy nor too hard for the model as it is *now*. The training looks after that by itself; this is its *curriculum*:

- **A step** takes 16 groups: 8 with experiments (L4), 8 with shorter tasks (L1 to L3). L5, L6 and all test tasks are refused by the server.
- **Head starts.** A whole experiment takes about 190 turns, and an untrained model hardly ever gets to the end. So in two of three L4 groups a reference solution does the first part, and the model takes over at half or three quarters of the way. When half of a group passes from there, an earlier start is opened: a quarter, then the very beginning. The third group always starts from the beginning.
- **Learned tasks drop out.** An L1 to L3 task that passes in nine of ten tries, twice in a row, is not asked again.
- **Tasks in between are asked more often**: three times as often when 10 to 90% of the last group passed, a quarter as often when three groups in a row failed completely.
- **The pay for progress ends** for a task when more than 30% of its last group passed. From then on only the result counts.

Every decision is written down, one line a group, in `curriculum.jsonl`. Two lines from a trial with a stand-in instead of a model, and 4 tries a group instead of 16:

```json
{"t": 1798713441.6, "task": "l4_uv_organic_sulfur_s976843008", "start": 0.5, "level": 4, "requested": "l4_distill_kdl_purify_s249298217", "n": 4, "counted": 4, "passes": 3, "rate": 0.75, "unlocked": 0.25}
{"t": 1798713508.0, "task": "l2g_ps02_turbiscan_tsi_s123591367", "start": 0.0, "level": 2, "requested": "l2g_th08_freezer_s75649841", "n": 4, "counted": 4, "passes": 4, "rate": 1.0}
```

The first: an experiment begun at halfway (`start` 0.5) passed in three of four tries, so its start at a quarter is now open (`unlocked`). `requested` is only the slot in the step; the server itself chooses the `task` that fills it.

## 4. Machines and times

From [our own training](../results.md#language-agent) of Qwen3.5-9B, 370 steps on NVIDIA H200 cards:

| part | cards | tries a step | time |
|---|--:|--:|--:|
| steps 1 to 100, first L1 to L3, then L4 as well | 4 | 128 | 14 hours |
| steps 101 to 170 | 4 | 256 | 29 hours |
| steps 171 to 370 | 8 | 256 | 39 hours |

Tests and restarts are not counted.

`train.sh` does steps like the last ones, 200 of them. By this record that is about 12 minutes a step on eight cards, a day and a half in all, and about 25 minutes a step on four, three and a half days.

| you also need | how much |
|---|---|
| processors | about one core for every lab that is busy; we ran 448 labs on 192 cores |
| disk | 15 GB for the trainer's Python, about 110 GB for every checkpoint: set `KEEP_CKPTS` |
| time for the installation | 16 minutes on our machine, 14 of them for one compile; up to 40 when the machine is busy |

What it brought: on 504 test tasks of L2 and L3 the share of solved tasks rose from 62.1% to 91.5%, on L4 experiments from halfway from 31.3% to 53.7%, from the beginning from 5.5% to 11.6%. All numbers with their intervals: [results](../results.md#language-agent).

## 5. Start a training

All in `chemlab/training`. The lab must be installed already; the trainer, [veRL](https://github.com/volcengine/verl), gets a Python of its own. What each command needs:

| command | the lab | veRL's Python and `settings.sh` | a model folder | a card |
|---|:-:|:-:|:-:|:-:|
| `tests/run_all.sh` | 10 of the 18 tests | the other 8 | | |
| `./prepare.sh small` | yes | yes | | |
| a dry run, `--cfg job` | yes | yes | yes | |
| `small.sh`, `train.sh`, `evaluate.sh` | yes | yes | yes | yes |

So without the 11 GB of the installation there is little to do in this section. Sections 1 and 8 work without it.

**Install and fill in the settings.** It needs git, the CUDA toolkit (the compiler for NVIDIA cards, at `/usr/local/cuda` or where `CUDA_HOME` says) and [uv](https://docs.astral.sh/uv), a program that installs Python packages. The first line puts uv into the lab's environment:

```bash
../../.venv/bin/python -m pip install uv
./install.sh /path/to/verl               # a new folder for veRL; loads 11 GB
cp settings.example.sh settings.sh       # then fill it in
```

In `settings.sh` five things matter: `VERL_PY` (the last line of the installation says it), `LAB_PY` (the lab's Python), `MODEL` (a model folder in Hugging Face form), `WORK` (a folder for big files) and `GPUS` (`0` for the small try, `0,1,2,3` for the training).

**Check without a card.** These three find most mistakes before a card is busy. A *dry run* goes through the whole start and stops before the training:

```bash
tests/run_all.sh                                       # two to three minutes here
./prepare.sh small                                     # draws 64 tasks to practise and 32 to judge; seconds
GPUS=0 ENV_N=2 ./small.sh look --cfg job               # a dry run
```

The tests print `ok` 18 times and end with `all 18 passed`. Before the installation the last line is another one, for example `4 passed, 14 left out (LAB_PY, VERL_PY not set)`: then most of it was not tested. With `--cfg job` at the very end, every start script here checks the settings, the model folder, the patches and the task files, starts the environment server, lets the trainer read all its options, writes them into the log and stops. Exit code 0 and an empty table mean: the start is in order. Look into the log for the value you wanted to change.

**The small try**, on one card, with Qwen3.5-4B:

```bash
./small.sh look                          # judges the model on 32 tasks, trains nothing
./small.sh train                         # judges, 4 steps, judges again
```

It shows that everything is in place. Four steps teach nothing you could measure.

**The training:**

```bash
./prepare.sh                             # draws the tasks and replays about 390 reference solutions; an hour or more
ENV_N=2 ./train.sh --cfg job             # the dry run
./train.sh                               # 200 steps
```

To try `prepare.sh` first with less: `FAMILIES=4 PER_FAMILY=3 JOBS=2 ./prepare.sh` replays 16 solutions; that took nine and a half minutes here.

| before `./train.sh` | what it does |
|---|---|
| `STEPS=100` | so many steps; when it goes on from a checkpoint (the saved state of a training), counted from the very first one |
| `SAVE_EVERY=20` | a checkpoint every 20 steps (without it: 10) |
| `KEEP_CKPTS=3` | keeps the three newest checkpoints of this training and deletes older ones while it runs. Without it all stay |
| `RESUME_FROM=.../global_step_100` | goes on from this checkpoint, on as many cards as it was saved with |
| `CURRICULUM=.../curriculum.json` | with `RESUME_FROM`: takes over what was learned about the tasks. Without it the curriculum starts anew |
| `HALF_SHARE=0.5` | a part of the late starts is replaced by the first half of the task, done from the beginning. We used it for our last 80 steps |

Anything else is an option of the trainer and stands behind the command, for example `./train.sh actor_rollout_ref.actor.optim.lr=1.5e-6`. All of them, with reasons: `configs/train.yaml`.

**Judge a checkpoint**, and use it like any model:

```bash
./evaluate.sh $WORK/ckpt/<name>/global_step_200
```

This makes a normal model folder, `global_step_200/merged`, and plays 26 experiments with new values, from the beginning and from halfway, and 26 short tasks. The table lands in `report.md`. Here the first columns of such a table, made with a stand-in instead of a model (it plays the reference solution and forgets 2 commands in 100), on four experiments:

| step | start | tasks / eps | pass@1 [95 % CI] | pass@k [95 % CI] |
|---|---|---|---|---|
| all | scratch | 4 / 16 | 0.500 [0.312, 0.688] | 1.000 [1.000, 1.000] (k=4) |
| all | 0.5 | 4 / 16 | 0.875 [0.625, 1.000] | 1.000 [1.000, 1.000] (k=4) |
| all | L1-L3 forgetting | 26 / 26 | 0.923 [0.808, 1.000] | 0.923 [0.808, 1.000] (k=1) |

`scratch` means from the beginning, `0.5` from halfway, and the last row asks whether short tasks have been unlearned. `pass@1` is the share of passed tries, `pass@k` the share of tasks that passed at least once. Look at the brackets: with four experiments they are far too wide to conclude anything. For numbers to show to others, start the merged folder in SGLang and play the test sets: [run your own agent](04_run_your_own_agent.md#5-play-a-set-of-tasks). The tasks of `evaluate.sh` are mostly of kinds the model has practised; the clean test sets are not.

## 6. Read the curves

Each training has a folder `$WORK/results/<name>/`:

| file | holds |
|---|---|
| `episodes.jsonl` | one line a try: task, start, reward and its parts, failed checks, accidents, turns, why it ended |
| `metrics.jsonl` | the trainer's numbers, one line a step |
| `curriculum.jsonl`, `curriculum.json` | every finished group; what is learned so far |

While it runs, this prints one row a step:

```bash
$VERL_PY train_report.py $WORK/results/<name> $WORK/logs/<name>.log
```

| column | what it tells you |
|---|---|
| `step s (gen / update)` | seconds for the step, for playing and for the update. If `gen` grows, the step waits for slow tries: too few cores for the labs, or longer tries |
| `L4 groups` | should be 8. Less: experiments do not finish in time |
| `passed`, `q`, `outcome` | the tries of this step. Read the next paragraph before you are glad or sad |
| `process` | pay for progress; it falls when tasks are learned, because it is then switched off |
| `penalties`, `repeats` | falling = the model writes cleaner commands. Often the first thing to improve |
| `forced`, `loop`, `stall` | tries that were cut off: too many turns or too long, the same command five times, 200 turns without progress |
| `infra` | tries that broke because of the machine. They are not trained. Should stay near 0 |

**The pass rate of the training tasks is not the result.** The tasks change under it: learned ones drop out, starts move towards the beginning. A model that gets better can show a flat or falling line. In our own first figure the grey line stops at step 60 for this reason. Look at tasks that are always the same and never practised:

<p align="center"><img src="../media/figs/text_rl_l1_l3.png" width="820" alt="Pass rate on 21 L1 to L3 test tasks rises from 45% to 88% in 100 training steps"></p>
<p align="center"><sub>Blue: the same 21 test tasks at every point, 2 to 4 tries each, with 95% intervals. Grey: about 17,700 tries on the training tasks.</sub></p>

**The blue line is rough too.** With 21 tasks one point can be 13 to 19 points off. Two tests of the same final model, a week apart, gave 21% and 31% on experiments from the beginning. So do not stop a training, or change it, because of one low point. Compare the first with the last model, on many tasks; [how many](04_run_your_own_agent.md#how-many-tasks-how-many-tries).

**Slow is normal.** L1 to L3 rise within 100 steps. Whole experiments need hundreds:

<p align="center"><img src="../media/figs/text_rl_l4.png" width="820" alt="Pass rate on 21 L4 experiments. From the beginning: 8% untrained, 21% trained. From halfway: 37% untrained, 67% trained"></p>

**When you cannot explain a number, read tries.** Take ten failed ones of one task from `episodes.jsonl` and look at `failed_checks`. If all fail at the same check, look at that place yourself in a [session](04_run_your_own_agent.md#4-you-already-have-an-agent) before you blame the model: the text may not say what the check asks for. In our own test sets that was the case for 12 of 504 tasks (mended since, in 2.0.1).

## 7. What goes wrong

| you see | cause | what to do |
|---|---|---|
| `The setting VERL_PY is empty` and similar | a gap in `settings.sh` | fill it in; the message names it |
| `RAY_TMPDIR=... is too long (51 letters, at most 37)` | Ray, the program that spreads the work over the cards, puts sockets in that folder, and their paths must be short | a short folder, such as `/tmp/chemlab_ray` |
| `Something already answers on port 18911` | another training, or a server left over | stop it, or give this one its own `ENV_PORT` |
| `the training needs an even number of cards` | two cards share one long row | `GPUS=0,1` or `0,1,2,3`; one card: `small.sh` |
| `unrecognized arguments` in a dry run | `--cfg job` stands before other options | put it last |
| `veRL has not all the patches` | veRL was updated or installed by hand | `VERL_PY=... patches/apply.sh` |
| a checkpoint does not load | it was saved with another number of cards | let `evaluate.sh` merge it and give `global_step_N/merged` as `MODEL` |
| out of memory on the card in `small.sh` | it takes more than half of a 140 GB card | the smaller settings under [Good to know](../../chemlab/training/README.md#good-to-know) |
| no task is learned, `passed` stays 0 | all tries of a group fail alike, so nothing can be compared | easier tasks first: more L1 to L3, later starts, a stronger model. `small.sh look` shows before the training how much the model can do |
| everything passes, and nothing changes any more | the same from the other side | harder tasks: `FAMILIES`, `PER_FAMILY`, another `SEED` for `prepare.sh` |
| good in training, not better in the test | the model has learned these tasks, not the trade | more kinds of tasks, rather than more steps |
| the disk is full | checkpoints of 110 GB | `KEEP_CKPTS=3`, a larger `SAVE_EVERY` |

## 8. With your own trainer

The server knows nothing about veRL. It speaks JSON over HTTP, to any program in any language on the same machine:

```bash
curl -s localhost:18911/sample -d '{"split": "train", "levels": [2], "n": 1}'
curl -s localhost:18911/reset -d '{"task_id": "l2g_ps03_autosorb_bet_s43470773", "tag": "train"}'
curl -s localhost:18911/step -d '{"ep": "aa3ca987f17e", "action": {"name": "bash", "arguments": {"command": "chemlab list"}}}'
curl -s localhost:18911/step -d '{"ep": "aa3ca987f17e", "action": {"name": "submit", "arguments": {}}}'
curl -s localhost:18911/finish -d '{"ep": "aa3ca987f17e"}'
```

```text
{"task_ids": ["l2g_ps03_autosorb_bet_s43470773"]}
{"ep": "aa3ca987f17e", "obs": "TASK l2g_ps03_autosorb_bet_s43470773 (level 2)\n\n...", "info": {..., "level": 2, "budget_s": 1980.0, "max_turns": 151, ...}}
{"obs": "1 instruments, t = 0.0 s (simulated)\n...", "done": false, "reward": 0.0, "info": {"exit": 0, "invalid": false, ...}, "turn_reward": 0.0, "progress_score": 0.0}
{"obs": "submitted; the task is checked now.\n...", "done": true, "reward": 0.0, "info": {..., "done_reason": "submit", ...}, "turn_reward": 0.0, ...}
{"reward": 0.0, "done_reason": "submit", "passed": false, "infra": false, ..., "turn_reward": 0.0, "turn_refunds": [], "rb_return": 0.0}
```

`ep` is the name of this try. Every `reset` makes up a new one: put yours into the lines after it. What to know:

- **Which number to train on.** With `--turn-rewards --graded`, as in section 1, it is `turn_reward`: one after every turn, and one more in the reply to `/finish`. Their sum is `rb_return`, the pay for the whole try. Without these two options it is `reward`, once at the end and at most 1.
- **How a try ends.** The model hands in with the action `submit`, and `done` is `true`. The try also ends by itself when its turns or its lab time are used up, after a severe accident, or after five identical turns in a row that change nothing.
- **Send `/finish` after every try,** also after `submit`: it writes the line into the log and frees the lab for the next one. For a try that is still open it hands in from outside (`forced_submit`).

- Without `--max-turns` a try ends after 10 turns at L1, 120 at L2, 80 at L3, 850 at L4 and 950 at L5. Our training used the numbers of section 1, and so does this server.
- Test tasks are refused: `task l5_aspirin is in split test_l5; only ('train', 'dev') are served`.

Stop the server now: `kill %1`.

In Python it goes without a server, many labs side by side. Save this in the folder `chemlab/`, one above `training/`, for example as `try_pool.py`, and start it there with `python try_pool.py`:

```python
from chemlab.rl.pool import EnvPool

if __name__ == '__main__':
    tasks = ['l2g_th07_incubator_s1179', 'l3g_th04_recover_safety_limit_s1226']
    with EnvPool(2) as pool:                                 # two processes, one lab each
        first = pool.reset(tasks)                            # the two first messages
        for seen, reward, done, info in pool.step(['chemlab list', 'chemlab run ika_plate_rctdigital set-temp 145C']):
            print(done, reward, info['exit'], seen.split('\n')[0])
        for seen, reward, done, info in pool.step(['submit', 'submit']):
            print(done, reward, info['result']['passed'], info['reward_parts']['partial'])
```

```text
False 0.0 0 1 instruments, t = 1285.0 s (simulated)
False 0.0 3 error[refused/ABOVE_SAFETY_LIMIT]: the set point 145.0 °C is above the safety limit of ika_plate_rctdigital (60.0 °C).
True 0.0 False 0.0
True 0.0 False 0.0
```

An episode's reward comes with its last step. How to give the model its turns, shorten long talks and cut an episode into pieces for the update: `chemlab_agent_loop.py` does it for veRL and can serve as a pattern.

**Please do not train on test tasks.** `Sampler('train')`, the server and `prepare.sh` never draw one by name. A practice task can still come out the same as a test task; `python -m chemlab.rl.overlap TASK` tells you.

## Where to go next

- Tasks of your own to train on: [write a task](06_write_a_task.md)
- Train a robot model instead: [robots](08_robots.md)
- Every option and file: [chemlab/training/README.md](../../chemlab/training/README.md)

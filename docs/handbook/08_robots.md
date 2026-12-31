# A robot in the lab

**English** · [中文](08_robots_zh.md) · [Map of the handbook](README.md)

Goal of this page: you follow one act of a robot, from the shell command to the judge's word. Then: let a model do it, train one, put in a robot of your own.

In ChemLab everything is a command in a shell, and the robot is one part of it: `chemlab robot pick vial_2ml_1`. In the text labs the act happens when the rules of the lab allow it. In the *training ground* the same command goes to a robot with two hands, in a room with physics. There the hand has to reach the vial, close on it and carry it, and it can drop it.

| What | What it needs | Time, measured |
|---|---|---|
| [1. Follow one act](#1-follow-one-act-without-a-graphics-card) | Python 3.12, 2.3 GB of disk, no graphics card | the first list at once; the download 17 minutes; the rest a minute a command |
| [2. What the model gets and gives](#2-what-the-model-gets-and-gives) | reading | |
| [3. Let a model do it](#3-let-a-model-do-it) | Linux, an NVIDIA card, Isaac Sim | installing 26 minutes, opening a room 2 to 10, one step of a model about 2 |
| [4. Train](#4-train) | 58 GB of card memory for the model server, 32 GB for the trainer | first round of the smallest run: 1 hour |
| [5. A robot of your own](#5-a-robot-of-your-own) | the same as 3 | the first check needs no card |

![The robot at the analysis bench, one hand over a rack of tubes](../media/labs/robot_at_bench.webp)

*Unitree G1-D with two Dex3-1 hands, three fingers each. It is the default robot and the only one we trained with.*

## 1. Follow one act, without a graphics card

Have you done [page 1](01_first_ten_minutes.md)? Then you have the code: leave out the first line.

```bash
git clone --depth 1 https://github.com/mbzuai-nlp/ChemLab
cd ChemLab/training_ground
python3.12 rua/docs/steps.py l6_lab1_gc_monitored_ester vial_2ml_1
```
```text
 110  pick        Pick up vial_2ml_1.
 112  place       Place vial_2ml_1 at analysis_pad.
...
 117  recap       Recap vial_2ml_1.
 118  pick        Pick up vial_2ml_1.
 120  place       Place vial_2ml_1 at agilent_gc8890b:vial.
...
19 steps
```

This is an *experiment*: make an ester and follow it with a gas chromatograph (GC, an instrument that separates a small sample and shows what is in it). Its shell commands are cut into 354 *steps*: 237 for the hands, 117 walks. The list above shows only the steps with one small vial in them. We follow this vial into the GC: **118** pick it up, **119** walk to the GC, **120** put it into its seat. In the shell these are two commands:

```bash
chemlab robot pick vial_2ml_1
chemlab robot place agilent_gc8890b:vial
```

There are ten experiments in five rooms; the names are in [the training ground's README](../../training_ground/README.md). It calls them *jobs*; that has nothing to do with the long measurements of page 2, `job-1`.

### Play it with a made-up robot

First a Python environment. The one of page 1 will do: `source ../.venv/bin/activate`, and go on to the download. Without it, make a new one:

```bash
python3.12 -m venv ../.venv && source ../.venv/bin/activate && which python
```

The answer has to end in `ChemLab/.venv/bin/python`. If there is another answer or an error, do not go on; [page 10](10_when_something_goes_wrong.md#installing) helps. Then:

```bash
../.venv/bin/python -m pip install numpy pyyaml huggingface_hub
```

Now fetch the labs, in a folder beside `ChemLab`:

```bash
cd ../..                                            # the folder that holds ChemLab
hf download Ziruibest/ChemLab --repo-type dataset --include "training_ground/*" --local-dir labs
mv labs/training_ground ChemLab/lab                 # the labs are called lab and lie inside ChemLab
cd ChemLab/training_ground
python rua/where.py                                 # the last line has to be: lab/ is there
```

About 7,000 files, 2.3 GB. Without an account at Hugging Face the download stops now and then with `Rate limited. Waiting ...` and goes on by itself; ours took 17 minutes.

Then play steps 118 to 120. The lab's bookkeeping is the real one. Only the robot is made up: it says "done" to everything, and the judge believes it.

```bash
standin() {
  env HOST2_HAND_PARTS=2 HOST2_GC_SAMPLER=1 HOST2_PARTS_TOLD=1 HOST2_PARR_VENT=1 \
      HOST2_COVER_REPAIR=parr_4591,antonpaar_autosorb6100 HOST2_XRD_DOOR=2 HOST2_FTIR_LID=1 \
      HOST2_DR6000_LID=1 HOST2_DR6000_WIDE=2 HOST2_TURBISCAN_LID=1 \
      python -B -m rua.host2.labtask.standin_run --task l6_lab1_gc_monitored_ester "$@"
}
standin --on-fail assist --start-verb 118 --max-verbs 2 --out ../../try/vial
```
```text
...
{"end": "max_verbs", "task_finished": false, "score": 0.2, "failed_at": null}
```

The settings in `standin` are those a real simulator starts with. They decide which steps an experiment has; without them the numbers are others. (Lines like `No module named 'torch'` do no harm here.) What happened to each step stands in `labtask.json`:

```bash
python -c "
import json
for v in json.load(open('../../try/vial/labtask.json'))['verbs'][-4:]:
    print(v['k'], v['instruction'], '|', v['verdict']['code'], '| by', v['verdict']['by'])"
```
```text
117 Recap vial_2ml_1. | ASSISTED | by helper
118 Pick up vial_2ml_1. | OK | by host
119 Move the robot to agilent_gc8890b. | OK | by auto
120 Place vial_2ml_1 at agilent_gc8890b:vial. | OK | by host
```

Three words to keep:

- **by helper**: the *helper* is a program that sets things where they belong, without a hand. It did the 117 steps before ours, so that we could begin in the middle of an experiment.
- **by auto**: walks are done by the program. The model is not asked for them.
- **by host**: a step the robot was asked to do. `host` is the program that holds the simulated room.

And what the shell saw. It stands in `steps.jsonl`, one line for every command that was typed; our two robot commands are the end of a longer one, a loop that prepares the vial from the start. This prints what the last line answered:

```bash
python -c "
import json
print(json.loads(open('../../try/vial/chemlab/steps.jsonl').read().splitlines()[-1])['reply'])"
```
```text
...
+ chemlab robot pick vial_2ml_1
ok: holding vial_2ml_1 (from analysis_pad:P3); vial_2ml_1 is capped (t = 2180.2 s, took 15 s)
+ chemlab robot place agilent_gc8890b:vial
ok: placed vial_2ml_1 at agilent_gc8890b:vial; the GC knows this vial as sample vial_2ml_1 (`chemlab call agilent_gc8890b sample.load --sample_id vial_2ml_1`); vial_2ml_1 is capped; walked 0.7 m first (pads_analysis -> agilent_gc8890b, 1 s) (t = 2196.5 s, took 16 s)
...
```

(The rest of the loop follows. It is refused, because the made-up robot stops after our two steps.)

### And when the hand fails?

```bash
standin --on-fail assist --start-verb 118 --max-verbs 2 --fail place:vial_2ml_1 --out ../../try/vial_lost
```

Read `try/vial_lost/labtask.json` in the same way:

```text
118 Pick up vial_2ml_1. | OK | by host
119 Move the robot to agilent_gc8890b. | OK | by auto
120 Place vial_2ml_1 at agilent_gc8890b:vial. | PLACE_FAILED | by host
```

The last line of the run now has `"failed_at": {"step": 75, "k": 120, ...`. `k` is the number of the step as we know it, 120. The `step` in front of it counts something else: the commands typed at the shell, the lines of `steps.jsonl`.

The step stays failed. Then the helper puts the vial into the GC, and the experiment goes on. So one lost vial does not spoil the 234 steps of the experiment behind it, and every step begins from a proper lab. This is also why the experiment's own `score` says little about the hands: it was 0.2 both times. Look at the verdicts of the steps.

`standin --out ../../try/whole` plays the whole experiment: two minutes, `"score": 1.0`.

## 2. What the model gets and gives

```mermaid
flowchart LR
  A["shell command<br/>chemlab robot place agilent_gc8890b:vial"] --> B["steps<br/>119 walk, 120 place"]
  B --> C["the model reads<br/>2 pictures, facts, state"]
  C --> D["the model answers<br/>a few lines of Python"]
  D --> E["the robot's controls<br/>move, hand, base ..."]
  E -- "what happened, new pictures" --> C
  E --> F["judge<br/>looks at the scene, not at the words"]
```

One answer of the model is a *turn*. A step has 12 turns, many kinds of step more: picking up 16, the pipette 24, scraping powder 36.

### It sees: two pictures and a page of facts

![Bottles, a hotplate and pipettes in a fume hood, seen by the robot's three cameras](../media/labs/robot_eyes.webp)

*Left wrist, head, right wrist, looking into a fume hood. The drawing is plain: flat colours, no shadows. It has to be fast.*

The picture program looks which cameras show the things of the step best: head, two wrists, and fixed ones at the station. The model gets two square cut-outs from them, 256 to 512 pixels wide. Under each stands which camera it is, what is in the middle, how far away it is and which way is right and up.

The text says where things are, how large they are and what the lab asks for. It never says how to do it. This is what the package writes for a pick and for a place; the scene is the sample its tests use, a larger vial on a bare bench:

```text
== THE STEP (pick) ==
Instruction: Pick up hs_vial_20ml_1.
== FACTS (measured as the step starts: until something moves, locate() gives the same places; positions and directions in the action frame, metres) ==
- hs_vial_20ml_1: 50 mm across, 100 mm tall. It stands at bench_1:P1: its middle is at [0.650, 0.120, 0.950], the centre of its base is at [0.650, 0.120, 0.900], its top at z 1.000.
- hs_vial_20ml_1 is open and holds 10.0 mL: tilted 80 deg or more from upright, some of it runs out (SPILLS, at any time in the step).
== THE START (also in the variable start_state) ==
[state] left hand [0.500, 0.120, 1.020], fingers forward, palm down (ypr [0, 0, 0]), shape pinch, opening 50 mm, holding nothing
...
```
```text
== THE STEP (place) ==
Instruction: Place hs_vial_20ml_1 at hood_pad:P1.
== FACTS ...
- hs_vial_20ml_1: 50 mm across, 100 mm tall. It is in the left hand: the centre of its base is at [0.650, 0.120, 1.050], its top at [0.650, 0.120, 1.150].
- The place hood_pad:P1: the centre of the base goes to [0.650, -0.120, 0.900], within 10 mm sideways and 10 deg of upright.
```

A position is `[x, y, z]` in metres: x forward from the robot, y to its left, z up from the floor. Before all this stands a fixed text about the robot, the rules of a turn and the functions. With its two pictures the first prompt has 4,800 to 7,000 tokens.

### It answers: a few lines of Python

The package brings one answer that does its step: number 28 of the same experiment, a 100 mL bottle of acetic acid ([`example_reply.txt`](../../training_ground/rua/docs/example_reply.txt)):

```python
x, y, z = 0.518, 0.127, 1.0                     # its middle, from the facts of the prompt
move('left', [x - 0.12, y, z + 0.01], fingers='forward', palm='right', shape='power', value=1)
move('left', [x, y, z + 0.005], fingers='forward', palm='right', speed_m_s=0.1)
hand('left', 'power', -1)
r = move('left', [x, y, z + 0.06], speed_m_s=0.1)
print(r['status'], state()['hands']['left']['holding'])
```

In words: open the hand and go to 12 cm before the bottle. Go in slowly. Close until the fingers meet something. Lift 6 cm. Say what the hand holds.

The controls are `move`, `move_both`, `hand`, `fingers`, `posture`, `tuck`, `base`, `press`, `turn`, `actuate` and `hold`. `state()`, `locate(name)` and `seen()` only look. `done()` ends the step. One answer may hold up to 12 calls of the robot, a step 60 in most cases.

For our small vial the package's table says what a hand needed: picking up 9 calls and 5.5 seconds of lab time, the seat in the GC 7 calls and 12.4 seconds. The table also names what makes this seat awkward: the oven door of the GC stands open, and the robot has to keep 20 cm between itself and the front so that it does not touch the door ([`doable/unitree_g1d_dex3.json`](../../training_ground/rua/rl_lab/doable/unitree_g1d_dex3.json), key `place|vial_2ml|agilent_gc8890b:vial`).

### What becomes of the answer

The program takes the Python block, runs it in a small closed room (no files, no other imports) and writes back one line per robot call, then the state, then a line on where the thing is now, then new pictures. Real lines:

| The answer | What comes back |
|---|---|
| a good `move` | `1. move(left -> [0.398, 0.127, 1.010], fingers forward, palm right): reached` |
| `hand('left', 'power', -1)` beside the thing | `reached: closed to its end, nothing between its fingers; holding nothing` |
| only words, no code | ```` [refused, nothing ran] no ```python block in the reply; nothing ran ```` |
| `import os` | `[refused, nothing ran] line 1: import os not allowed (only math, numpy, numpy.linalg)` |
| two blocks | only the last one runs |

A move that is stopped, by the oven door for example, is no error. The call returns `r['status']` with the reason, and the next lines can look at it.

### How success is judged

The judge reads the scene, never the model's words.

- **Pick**: after `done()` and half a second of holding still, the vial that was named is held by a hand. Else `PICK_FAILED`.
- **Place**: it is out of the hand and stands at its place, upright, within what the place allows. Else `STILL_HELD`, `MISPLACED`, `TOPPLED` (lies on its side) or `DROPPED` (on the floor).

What a place allows depends on the place. A pad on the bench allows centimetres, the seat of a GC vial 5 mm sideways and 10 mm in height. While the vial is on its way the model reads how much is missing (line from the package's tests):

```text
that is 2.3 mm sideways (asked: at most 5) and 13 mm (asked: at most 10) above its place agilent_gc8890b:vial
```

For training, "done or not" is too coarse. So there is also a *progress* between 0 and 1 after every turn. It is measured in the scene too:

| Pick | Progress | Place | Progress |
|---|---|---|---|
| the hand comes nearer | up to 0.16 | the thing comes nearer to its place, in the hand | up to 0.60 |
| the vial is between thumb and finger | 0.22 | it is within what the place allows | 0.70 to 0.78 |
| touched from two sides | 0.30 | it stands, still held | 0.80 |
| held fast | 0.50 | let go | 0.90 |
| lifted, over 3 cm | up to 0.95 | | |
| the judge says done | 1 | the judge says done | 1 |

A turn earns the change of the progress. A step earns 1 when it is done, else half of the progress it made. Small amounts go off for answers that run nothing, for saying `done()` too early, and for things dropped, spilled or knocked over. The model never sees this number. All values: [`CONTRACT.md`](../../training_ground/rua/rl_lab/CONTRACT.md).

## 3. Let a model do it

*From here on a graphics card is needed. The commands come from [the training ground's README](../../training_ground/README.md), which also says how to install Isaac Sim and what the machine must have.*

```bash
export RL_SIM_PY=/path/to/isaac/python PY=/path/to/isaac/python
export RL_ROOT=/path/to/a/new/folder PYTHONDONTWRITEBYTECODE=1
RL_LAB=room:lab1 rua/rl_lab/host_up.sh 1 0 19101      # slot 1, card 0, port 19101
curl -s http://127.0.0.1:19101/rua/health
```

The simulator is up after one to two minutes. The room itself is opened by your first job: up to ten minutes the very first time, two to five later, and nothing is printed meanwhile. Isaac Sim asks once whether you accept NVIDIA's licence.

**Be the model yourself.** With `--model spool:FOLDER` each prompt is written to a file, and the program waits for your answer in another:

```bash
mkdir -p $RL_ROOT/by_hand
$PY -m rua.host2.wholetask labtask --port 19101 --task l6_lab1_gc_monitored_ester \
    --model spool:$RL_ROOT/by_hand --on-fail assist --start-verb 118 --max-verbs 2 --out $RL_ROOT/vial
```

From a second terminal, read `by_hand/prompt_1.txt`, write `by_hand/reply_1.txt` with one block of Python, read `prompt_2.txt`, and so on. (The controls stand in `system_1.txt`.) Do this once before you judge a model: it shows how much the text gives and how much it leaves to the hand. If you want to see a step succeed first, take number 28 with the answer above; the README has the lines.

**A model of your own.** Any server on this machine that speaks the OpenAI chat form, takes pictures and wants no key:

```bash
rua/rl_lab/eyes_up.sh 0 18770                         # draws the pictures, on card 0
export RUA_VISION_URL=http://127.0.0.1:18770          # without it the model gets text only
export RUA_LOCAL_URL=http://127.0.0.1:8000/v1 RUA_LOCAL_MODEL=name-in-its-/models-list
$PY -m rua.host2.wholetask labtask --port 19101 --task l6_lab1_gc_monitored_ester \
    --model local_qwen --on-fail assist --start-verb 118 --max-verbs 2 --out $RL_ROOT/vial_model
```

`local_qwen` is only the name of this way in; the model can be any. The judge's word is in `vial_model/labtask.json`, to be read as in part 1. Begin with `--start-verb 28 --max-verbs 1`, the bottle. The small vial is hard: the same table counts 2 good tries of 14 when our own model in training took one from the analysis pad.

End: `kill $(cat $RL_ROOT/logs/eyes_18770.pid); rua/rl_lab/host_down.sh 1`

**The same experiment without hands.** [`robot_harness/`](../../training_ground/robot_harness/README.md) lets a language model work through the ten experiments at the shell, where every allowed act of the robot succeeds. It needs no card. This plays the reference solution, with the environment of part 1:

```bash
cd robot_harness
./run.sh run configs/oracle_gold.yaml --tasks l6_lab1_gc_monitored_ester --out ../../../try/text
cd ..
```
```text
  l6_lab1_gc_monitored_ester: passed=True score=1.0 ended=submit commands=125 lab=9410.869 wall=... codes={}
```

One to two minutes. Open `viewer.html` in the experiment's folder: every command with its answer.

## 4. Train

Training is reinforcement learning: many tries of many steps, and answers that earned more than usual become more likely. What is trained is a small add-on to the model (LoRA), not the whole model. The default is Qwen3.5-9B; the result below is from Qwen3.8-27B.

| Part | Takes | |
|---|---|---|
| a simulator, one room with one robot | 0.7 GB of a card, 7 GB of main memory, one processor core | |
| the picture program | about 1 GB of a card per room | |
| the model's server | 58 GB of a card (9B), 110 to 118 GB (27B) | |
| the trainer | 32 GB (9B), 86 to 95 GB (27B) | for the 27B never on the server's card |

The smallest run that is one: four simulators, one experiment, two rounds with one update between them. It needs a second Python for the trainer (`requirements_train.txt`).

```bash
export RL_TRAIN_PY=/path/to/the/trainers/python RL_MODEL=/path/to/Qwen3.5-9B RUN=/path/to/a/new/run_folder
export TASK=l6_lab1_gc_monitored_ester SLOTS=61-64 STARTS=4 SIM_CARDS=0 SERVER_CARD=1 TRAIN_CARDS=2 QUOTA=10 LOOP_ARGS="--rounds 2"
rua/rl_lab/start_run.sh $RUN
tail -f $RUN/loop.log                                  # the course; Ctrl-C leaves it
$PY -B rua/rl_lab/fleet.py status --run $RUN           # one line per simulator
cat $RUN/ALERT                                         # no such file: nothing is wrong
$RUN/code/rua/rl_lab/stop_run.sh $RUN                  # end: "still_up" has to be []
```

The record of the package itself: two simulators, the 9B, everything on one card of 141 GB. The first round, 31 tries, took an hour, the update three minutes. The large form, 60 simulators on four cards, had a round in about 12 minutes and an update in about 5.

**Look at tries, not only at curves.** `python3 -I -B rua/docs/read_try.py $RUN 61` lists the last tries of simulator 61; with a number behind it one try is printed as the model saw it.

**Better or not?** That is a question for an exam: the trained and the untrained model get the same steps at the same time. `rua/rl_lab/evaluate.py` holds one; how: [`GUIDE.md`](../../training_ground/rua/GUIDE.md), section 3.

**With a trainer of your own** use one room as an environment, [`rua/rl_lab/env.py`](../../training_ground/rua/rl_lab/env.py):

```python
from rua.rl_lab.env import RuaLabEnv
with RuaLabEnv(port=19101) as env:                     # the simulator of part 3
    obs = env.reset("l6_lab1_gc_monitored_ester", start_verb=118)
    while obs is not None:
        obs, reward, done, info = env.step(my_model(obs["messages"]))
```

`obs["messages"]` are the chat messages with the pictures in them; `reward` belongs to that one answer. A program without any model that uses it: `rua/rl_lab/example_random.py PORT`.

Which steps are worth asking is counted in the package, and this needs no card:

```bash
python -B rua/rl_lab/curriculum.py tasks --pick 3
```
```text
...
  l6_lab1_gc_monitored_ester           worth 3.86  shown/all  door 20/20  pick 58/58  pipette 19/19  place 58/58  pour 7/7  press 12/12  recap 14/31  uncap 19/31  valve 1/1
...
```

Read: of the 31 steps of this experiment that put a cap on, 14 are of a kind that this robot's hand has done at least once.

**What came of our training.** Qwen3.8-27B went from 75.1 to 90.4 of 100 single steps after 171 updates in about 39 hours; on three experiments it had never trained on from 69.3 to 78.8. The gain is in picking things up, in doors and in caps. You can train and examine a model of your own; our number itself cannot be repeated, because the trained model and the exam's program are not in the package. No model has done a whole experiment alone. More: [results](../results.md), [known limits](../../training_ground/KNOWN_LIMITS.md).

## 5. A robot of your own

The lab's rules and judges name no robot. A robot is a folder, `rua/bodies/<name>/`, and one class that translates between it and the lab. Two are there: `unitree_g1d_dex3` and `unitree_h2plus`; `RL_BODY=unitree_h2plus` in front of `host_up.sh` takes the second.

**First its abilities.** In `__init__.py` a robot says what it can do. Steps are grouped into 17 *skill packs* (pick, place, press, door, ...), and each pack says which abilities it needs. The comparison needs no simulator:

```bash
python -B -c '
from rua import bodies
for pack, (ok, missing, symbolic) in bodies.runs("unitree_h2plus").items():
    print(f"{pack:<11}", "yes" if ok else "no, it lacks: " + ", ".join(missing))'
```
```text
pick        yes
place       yes
...
scrape      no, it lacks: tool_thin
...
```

**Begin with a copy** and change it piece by piece:

1. Copy `rua/bodies/unitree_g1d_dex3` to `rua/bodies/my_robot` and replace the old name in its `__init__.py`.
2. Put `"my_robot"` into `NAMES` in `rua/bodies/__init__.py` and in `rua/host2/bodies.py`, and into `TWO_HANDED` in `rua/host2/manual.py`.
3. In `rua/host2/bodies.py` add a class with the methods of `HandBody` and return it from `get()`. For the copy, `class MyRobot(G1D): name = "my_robot"` is enough.
4. `../.venv/bin/python -m pip install pytest`, then `python -m pytest -q rua/tests/test_bodies_registry.py`: `6 passed`.

Now the copy is a robot of its own to the program, and you can replace what is different:

| File | What it holds |
|---|---|
| `spec.py` | every number, with its source: joints, limits, hand shapes |
| `session.py` | the controls: `act()` and `observe()` |
| `manual.py`, `terms.py` | what the model is told about this robot; the words for the parts of its hand |
| `cameras.json` | where its cameras sit. Without it: no pictures |
| `checks/primitives_check.py` | the trial of every control in the simulator |

- Write an ability into `__init__.py` only when the trial has shown it.
- Do not change a rule or a judge of the lab for your robot, and do not write its name there: they hold for every hand.
- The tests that watch over this are listed in [`GUIDE.md`](../../training_ground/rua/GUIDE.md), section 6, with everything training wants on top. They need Isaac Sim's Python.

**Before you think of a real robot.** Nothing here has been tried on one. The maker of the Dex3-1 hand gives at most 500 g; in the simulation it held bottles of 2 kg and more. In training the robot is set down at its next station, it does not walk there.

Something does not work? [When something goes wrong](10_when_something_goes_wrong.md).

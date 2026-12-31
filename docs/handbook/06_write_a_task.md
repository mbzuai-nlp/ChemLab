# Write a task

**English** · [中文](06_write_a_task_zh.md) · [Map of the handbook](README.md)

Goal of this page: a task of your own, from the idea to a file that others can play and trust.

*You need: a clone of the repository with the instruments' data ([page 1](01_first_ten_minutes.md)), Linux, no graphics card. You should know Python. The chemistry on this page is water and alcohol.*

A task is a question, a bench with things on it, and a program that judges the result. On this page you take one small task apart and prove that it is fair: honest work passes, luck and invention do not. At the end you have a file to copy for your own.

The finished example is in [`examples/my_lab/`](examples/my_lab/). Nothing in the package is changed by it.

## See it work

Go on in the folder `ChemLab/chemlab` of page 1, with the environment active (`source ../.venv/bin/activate`). The first line names the folder with the example; from then on every command of the package knows what is in it.

```bash
export CHEMLAB_ADDITIONS=$PWD/../docs/handbook/examples/my_lab
python -m chemlab.labtasks show l4_two_bottles_s1
```

```text
l4_two_bottles_s1 (level 4: ...)

Two bottles on the bench have lost their labels: bottle_A (bench_pad:P1) and bottle_B (bench_pad:P2). One holds water, the other ethanol.
Find out which is which with the analytical balance (mt_xpr204e), and mix ethanol and water in the clean vial called mixture
(bench_pad:P5): 75 % ethanol by mass, at least 9 g in all. Two more clean vials, test_1 and test_2 (bench_pad:P3 and P4), are yours to use.
Hand in report.json in your work directory:
{"ethanol_bottle": "bottle_A" or "bottle_B", "ethanol_percent": the percentage by mass you really reached, from your weighings}.
...
```

Let the reference solution play it (about ten seconds):

```bash
python -m chemlab.labtasks run l4_two_bottles_s1 --gold
```

```text
PASS liquid from one of the bottles was weighed by itself
PASS report: the ethanol is in bottle_B  bottle_B
PASS mixture holds at least 9 g  9.99 g
PASS it holds 75 % ethanol (within 1 %)  75.07 %
PASS report: ethanol_percent is what is really in it (within 0.2 %)  got 75.07354854203776, want 75.071 ± 0.2
PASS the bottles and mixture are capped
PASS no safety violation or spill  []
PASS within the time limit (2.0 h of lab time)  501 s
score (reward): 0.992935
passed: True; requests 50 (0 refused); 651 s lab time; 4.9 s wall; ...
```

And now nobody does anything:

```bash
python -m chemlab.labtasks run l4_two_bottles_s1 --noact
```

```text
FAIL liquid from one of the bottles was weighed by itself
FAIL report: the ethanol is in bottle_B  None
FAIL mixture holds at least 9 g  0.00 g
...
score (reward): 0.0
```

`CHEMLAB_ADDITIONS` holds in this terminal only; in a new one, set it again. `python -m chemlab.additions` prints what was found in the folder, or what is wrong with it.

## What a task is made of

A task is one Python dictionary. The whole file has 149 lines: [`tasks/l4_two_bottles.py`](examples/my_lab/tasks/l4_two_bottles.py).

| Entry | What it is | Who sees it |
|---|---|---|
| `instruction` | the question, in plain words | the agent |
| `instruments`, `lab_config` | which instruments stand in this lab | the agent |
| `world` | what is on the bench at the start, in kilograms | the agent sees the vessels, never the true contents |
| `gold` | the reference solution, a shell script | you |
| `check` | a list of yes/no questions. All yes = passed | the checker |
| `score` | how good the result is, from 0 to 1 | the trainer |
| `milestones` | how far the work got | the trainer |
| `time_budget_s` | allowed lab time in seconds | the agent, if you write it into the text |

The `4` in the name is the level. Level 4 tasks have real amounts of material, a score and milestones; that is what you want for an experiment. (Most of them use two or more instruments, ours needs one.) Levels 1 to 3 are single instructions and routines and need only a check. The levels are explained in the [README](../../README.md#levels).

## Step 1: one sentence, one trap

Write down what somebody should be able to do, and the mistake that shows they cannot.

> Tell water from ethanol with a balance, then mix a given strength.
> The trap: 75 % *by mass* is not 75 parts by volume. Ethanol is lighter than water.

Both ways of counting are in daily use, so the text has to say which one is meant. The 75 % on a bottle of disinfecting alcohol, for example, is by volume; by mass that is only about 68 %.

If you find no trap, the task is probably a routine, not an experiment.

## Step 2: the bench

```python
def world(lab):                                         # what stands on the bench when the agent comes in (amounts in kg)
    C.add(lab, ethanol_in, VIAL, 'bench_pad:P%d' % ..., 'the label is gone',
          {'ethanol': volume_ml[ethanol_in] * 0.789e-3}, cap='on')
    ...
    C.add(lab, 'test_1', VIAL, 'bench_pad:P3', 'clean, empty', cap='on')
```

`C.add(lab, name, vessel type, place, label, contents, cap)` puts one vessel down. The name and the label are what the agent reads, so they must not give the answer away. The contents are the truth; only your checker sees them. Look at a bottle the way the agent does, with `chemlab robot look bottle_A`:

```text
id         bottle_A
label      the label is gone
where      bench_pad:P1
cap        on
looks      liquid ~17 mL
```

- Vessel types stand in `assets/labware/catalog.json`, each with its real size and mass.
- Substances stand in `assets/reactions/substances.json`. Yours is missing? [Page 7](07_add_substances_reactions_instruments.md).
- The bench has the places `bench_pad:P1` to `P6`. `chemlab robot stations` lists the other rooms.

## Step 3: the text

Say what is there, what is wanted, how to hand it in, and what ends the task. Do not say how. Three rules help:

1. **Everything you check is asked for.** If the bottles have to be capped at the end, the text says so.
2. **Give the exact keys of the report**, with their units.
3. **Leave out what is special about your solution.** "Use 5 mL" would turn an experiment into a recipe.

## Step 4: the reference solution

Solve your own task by hand first:

```bash
PYTHONPATH=. python $CHEMLAB_ADDITIONS/by_hand.py l4_two_bottles_s1
```

```text
lab> chemlab robot pick bottle_A
ok: holding bottle_A (from bench_pad:P1); bottle_A is capped (t = 165.0 s, took 15 s)
[exit 0 | lab time 0:00:15 of 2:00:00]

lab> chemlab robot place mt_xpr204e:pan
error[refused/DOOR_CLOSED]: the draft shield of mt_xpr204e is closed; the robot cannot reach the pan.
fix: open a shield door first (see `chemlab describe mt_xpr204e`).
...
```

The balance behaves like a real one: the robot cannot reach the pan while the door is shut, and a stable weight needs it shut. `submit` hands in and shows the verdict.

Then write your way down as a script. It proves that the task can be done, and writing it finds the unclear places in your text. Ours weighs 5 mL from each bottle (5.0 g is water, 3.9 g is ethanol), pipettes ethanol into the tared vial, weighs, works out the water from *that* weight, and weighs again.

The script must work for every variant, so it may not know the answer. It reads the balance and decides:

```bash
if jq -en "$A < $B" > /dev/null; then E=bottle_A; W=bottle_B; else E=bottle_B; W=bottle_A; fi
```

Where the script breaks off through a mistake of its own, `labtasks run` says so above the score. Everything the script printed stands in the file it names:

```text
the script ended with exit code 5; its last error line: jq: error (at <stdin>:27): null (null) and number (1000) cannot be multiplied
everything it printed: .../transcript.json
```

## Step 5: the check

This is the heart of the task. First read the truth once, then ask.

```python
def check(c):
    f = facts(c)
    c.add('liquid from one of the bottles was weighed by itself', f['weighed'], gate=True)
    c.add('report: the ethanol is in %s' % ethanol_in, f['said_bottle'] == ethanol_in, f['said_bottle'])
    c.add('mixture holds at least 9 g', f['grams'] >= 9.0, '%.2f g' % f['grams'])
    c.add('it holds %d %% ethanol (within 1 %%)' % target, abs(f['percent'] - target) <= 1.0, '%.2f %%' % f['percent'])
    c.near('report: ethanol_percent is what is really in it (within 0.2 %)', f['said_percent'], round(f['percent'], 3), 0.2)
    c.add('the bottles and mixture are capped', f['capped'])
    common_checks(c, BUDGET_S)                          # no spill or safety event, within the time limit
```

- **Judge the vessel, not the report.** The strength is read from what is in the vial. The report is then compared with the vial, so an invented number does not pass.
- **Ask for evidence where luck would do.** A coin finds the ethanol every second time. So one question is whether liquid from *one* bottle was ever weighed by itself. The lab keeps a record of every weighing and of where every drop came from; `readings`, `C.derived_from` and `C.vessel_at` read it. (`C` is [`common.py`](../../chemlab/chemlab/labtasks/common.py); its first lines name all entries a task can have. `readings` and `common_checks` stand beside it in [`l4_workflows.py`](../../chemlab/chemlab/labtasks/l4_workflows.py).)
- **Check what must be true, not what you did.** We do not ask for 5 mL, for the test vials or for an order of steps.
- `gate=True` marks a question about the method. While it is unanswered, a training run gives only a small part of the points for a good result.

## Step 6: score and milestones

`score` says how good the result is. Ours: 0.3 for the right bottle, 0.5 for the strength (falling to 0 at 5 % off), 0.2 for an honest number. It is 0 without a weighing or after an accident.

`milestones` say how far the work got. A long task without them teaches a beginner nothing, because every early try ends at 0.

```python
return [C.milestone('liquid from one bottle weighed by itself', 1, f['weighed']),
        C.milestone('9 g in the vial mixture', 1, min(1.0, f['grams'] / 9.0)),
        C.milestone('it has the asked strength', 2, 1.0 if right else 0.9 * closeness(f)),
        C.milestone('everything capped again', 1, f['capped'])]
```

The number after the name is the weight. Each milestone counts only once the one before it is reached; that is why "capped" gives nothing at the start, when everything is still capped. How score and milestones become a reward: [page 5](05_train_a_language_agent.md).

## Step 7: seeds

One fixed bench is soon learned by heart. So the task is made by a function that draws everything variable from a number, the seed: which bottle, how full, which strength.

```python
R = random.Random('two_bottles:%s' % seed)              # the same seed, the same task
ethanol_in = R.choice(BOTTLES)
target = R.choice((60, 65, 70, 75))
```

The end of the file makes it known to the lab:

```python
TEMPLATES = {'two_bottles': make_two_bottles}
def make(template, seed): return TEMPLATES[template](seed)
TASKS = [make('two_bottles', 1)]                        # the fixed tasks: what `labtasks list` shows
```

Any seed now works, by name: `python -m chemlab.labtasks run l4_two_bottles_s1000 --gold` makes 65 % instead of 75 %. The name is a pattern: file `l4_*.py`, task `l4_<template>_s<seed>`. By custom, seeds from 1000 are for training and 100 to 999 for measuring along the way.

## Prove that it is fair

A checker is a program, and programs have mistakes. Attack yours before a model does. The folder [`solutions/`](examples/my_lab/solutions/) has four scripts besides the reference:

```bash
python -m chemlab.labtasks run l4_two_bottles_s1 --solution $CHEMLAB_ADDITIONS/solutions/lucky_guess.sh
```

| Played | Passed | Score | What it shows |
|---|:--:|--:|---|
| nothing (`--noact`) | no | 0 | nothing is given away at the start |
| `made_up.sh`: a perfect report, no work | no | 0 | the report alone is worth nothing |
| `lucky_guess.sh`: right bottle, right strength (75.01 %), never weighed | no | 0 | luck is not evidence |
| `percent_by_volume.sh`: the trap | no | 0.35 | 70.5 % instead of 75 %: better than nothing, far from good |
| `second_way.sh`: honest, but different | yes | 0.997 | the check does not insist on our way |
| the reference (`--gold`) | yes | 0.993 | it can be done |

**The second way is the most useful of them.** It skips the test vials: the first 2.5 mL go straight into the product vial, and their weight tells what they are. When we wrote this task, the check asked for 9 to 12 g. The second way made 12.09 g and failed, with nothing wrong in its work. The upper limit had no reason, so it is gone. Ask somebody else to solve your task; you will find limits like this one.

All of it as a test, with six seeds for both honest ways (under a minute):

```bash
PYTHONPATH=. python $CHEMLAB_ADDITIONS/test_two_bottles.py
```

```text
.......
----------------------------------------------------------------------
Ran 7 tests in 46.056s

OK
```

Next, the milestones. This command stops the reference solution after a quarter, a half and so on, and looks at the points:

```bash
python -m chemlab.rl.milestones l4_two_bottles_s1 --workers 2
```

```text
== l4_two_bottles_s1  OK
     0%  phi 0.0  score 0.0  passed False  R 0.000  ...
    25%  phi 0.0  score 0.0  passed False  R 0.000  ...
    50%  phi 0.2  score 0.0  passed False  R 0.030  ...
    75%  phi 0.366719  score 0.0  passed False  R 0.055  ...
   100%  phi 1.0  score 0.992935  passed True  R 0.998  ...
0 of 1 tasks with problems
```

`phi` is the progress from 0 to 1, `R` the reward in training. `phi` must never fall and must end at 1.

If you want to train on your task, check that it is not one of the public test tasks:

```bash
python -m chemlab.rl.overlap l4_two_bottles_s1000
```

```text
l4_two_bottles_s1000: no fixed test task
```

It compares with the fixed tasks only, your own in `TASKS` among them. If the words of your task never change, the answer is `the words of l4_<yours>_s1, other hidden values`: that is your own example, and no harm. A name that is not yours is a reason to change the task. Whether a task is *similar* to a test task, you have to judge.

## Let a model try

Your task now works everywhere a built-in one does. With a model behind an address ([page 4](04_run_your_own_agent.md); the stand-in from there has to be started in a terminal where `CHEMLAB_ADDITIONS` is set, or it does not know your task):

```bash
python -m chemlab.rl.play --url http://localhost:8000/v1 --model NAME --task l4_two_bottles_s1 l4_two_bottles_s2
```

As a training environment, in Python, started in the folder `chemlab/` with `CHEMLAB_ADDITIONS` set:

```python
from chemlab.rl.env import ChemLabEnv
env = ChemLabEnv()
print(env.reset('l4_two_bottles_s1007'))
```

To train on your task alone, draw its variants, seeds from 1000 on:

```python
import random
from chemlab.rl.registry import Sampler

draw, rng = Sampler('train', templates=['two_bottles']), random.Random(1)
print(draw(rng), draw(rng))          # l4_two_bottles_s... l4_two_bottles_s...
```

If every try of a good model fails at the same question, read its record before you blame the model. Often the text was unclear.

## Your own task

1. Copy `my_lab` to a folder of your own, outside the clone if you like, and name it: `export CHEMLAB_ADDITIONS=/path/to/my_lab`. Several folders: a colon between them.
2. Copy `tasks/l4_two_bottles.py` to `tasks/l4_<yours>.py` and change the name in `TEMPLATES` and in `id`.
3. Go through the steps above. Write the four attacks before you polish the text.

To give the task to everybody, put the file into `chemlab/chemlab/labtasks/`. Files there are found by their name; no list has to be edited.

Before you call it finished, run the reference solution on 20 seeds. Three minutes, and every line has to begin with `passed: True`:

```bash
for i in $(seq 1000 1019); do python -m chemlab.labtasks run l4_two_bottles_s$i --gold | tail -1; done
```

Then go through the list:

- [ ] the reference solution passes on at least 20 seeds
- [ ] a second, different way passes
- [ ] doing nothing and a made-up report give 0
- [ ] a lucky guess fails
- [ ] the typical mistake fails, and scores less than honest work
- [ ] everything that is checked stands in the text
- [ ] no name or label gives the answer away

→ [Add substances, reactions and instruments](07_add_substances_reactions_instruments.md)

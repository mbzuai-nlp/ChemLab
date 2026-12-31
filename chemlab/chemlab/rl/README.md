# chemlab.rl: the training environment

A task of the lab as an episode: `reset` gives the question, `step` takes one action, the last step gives the reward.

```python
from chemlab.rl import ChemLabEnv
env = ChemLabEnv()                                       # the agent types into its own terminal, one bash for the whole episode
obs = env.reset('l4_identify_solid_1')                   # the task, the time budget, the terminal, the output of `chemlab list`
obs, reward, done, info = env.step('chemlab list --inventory | grep unknown')
obs, reward, done, info = env.step('submit')             # done; info['result'] is the checker's, info['reward_parts'] the reward's parts
env.tools('openai')                                      # the two tools to give a model: bash and submit (also 'anthropic')
```

Actions may be plain text (a command, or a fenced bash block), an OpenAI tool call, an Anthropic tool_use block, or
`{'name': 'bash', 'arguments': {'command': ...}}`. `ChemLabEnv(mode='tools')` takes function calls instead of a shell: `chemlab`, `write_file`,
`read_file`, `submit`. An observation is the command's output and a last line `[exit N | lab time h:mm:ss of h:mm:ss]`.

An episode ends when the agent submits, when the lab time is used up, at the turn limit (L1 10, L2 120, L3 80, L4 850, L5 950; `max_turns=`)
or, at L4 and L5, right after a severe accident.

## Many labs at a time

```python
from chemlab.rl.pool import EnvPool
if __name__ == '__main__':
    with EnvPool(32) as pool:                            # 32 processes, one lab each
        obs = pool.reset(task_ids)
        out = pool.step(actions)                         # [(obs, reward, done, info), ...]
```

## The reward

`reward.py`; every weight can be changed in `RewardConfig`.

| | |
|---|---|
| L1 to L3 | 0.5 if every check passes + 0.5 × the checker's score |
| L4, L5 | 0.5 if every check passes + 0.5 × (0.7 × the score + 0.3 × the progress), both counted from where the agent took over |
| Progress | each L4 template and each synthesis has 4 to 8 milestones, read from the true state of the lab, never from the agent's report |
| Method | some checks say how a thing must be done; each one that failed when it was due multiplies the partial reward by 0.3 |
| Time | up to 0.05 off for a pass that takes longer than the recorded solution |
| Useless commands | 0.01 off for each command that is refused as wrongly written, 0.1 at most |
| Safety | L1 to L3: any accident or spill gives 0. L4 and L5: a severe one gives −0.2 and ends the episode, a minor one costs 0.05 (0.15 at most) |

A severe accident is, for example, heating a closed vessel, bursting one by pressure, or flammable solvent in an oven.

**Starting halfway.** `env.reset(task, start_frac=0.5)` first runs the first half of the recorded solution in the agent's own terminal.
`curriculum.StartCurriculum` moves the start towards the beginning as a template is learned. Handing in at once after such a start gives 0.

**Another world every time.** `ChemLabEnv(world_seed='per_episode')` draws the scatter of pouring and pipetting anew in every episode, so that
remembered masses do not help.

## Which tasks to train on

```python
from chemlab.rl.registry import Sampler, split_of
draw = Sampler('train', levels=(1, 2, 3, 4))             # draw(random.Random(0)) gives a task id
split_of('l4_identify_solid_1')                          # 'test_iid'
```

Training tasks are the 1,263 items of L1 and variants of 91 L2, 77 L3 and 107 L4 templates (seeds from 1000 on). Templates differ in how much
they can vary: with 20 seeds each, 147 of the 275 gave 20 different tasks, 20 gave at most 5, 2 only one. `dev` is for trying
things out: 54 items of L1, and variants with seeds 100 to 999.

**Test tasks: please do not train on these.** There are 940 at L2 to L5, and the ten whole-laboratory jobs of L6:

| split | L2 | L3 | L4 | L5 | what is new to the agent |
|---|---|---|---|---|---|
| `test_heldout_class` | 80 | 82 | 61 | | kinds of instruments that no training task uses (10 of 30 kinds) |
| `test_heldout_maker` | 26 | 25 | 29 | | instruments of makers that no training task uses (6 makers, 17 instruments) |
| `test_l5` | | | | 24 | whole syntheses |
| `test_iid` | 182 | 151 | 280 | | other values in templates that are also trained on |

Report on `test_heldout_class`, `test_heldout_maker` and `test_l5`: these are the clean splits. In `test_iid` a training variant can come out the
same as a test task. We drew 40 variants of every trainable template and compared the words, the lab, the right values and the solution:

| level | drawn | the same task | also counting other names of files or samples | the same words, whatever the hidden values |
|---|---|---|---|---|
| L2 | 3,640 | 110 | 212 | 175 |
| L3 | 3,080 | 156 | 294 | 275 |
| L4 | 4,280 | 79, in 13 templates | 125 | 1,441 |

`python -m chemlab.rl.overlap TASK_ID ...` says it for the tasks you drew, `equals_test(task)` does it in Python. The sampler does not
throw such draws away by itself.

`data/task_registry.jsonl` holds one line per task with its split, `data/splits.json` the rules and lists, `data/splits.md` a summary.
`python -m chemlab.rl.registry build` writes them anew after you add tasks to the package; the choice of the held-out kinds and makers stays.
Tasks in a folder of your own (`CHEMLAB_ADDITIONS`, see `chemlab/README.md`) need no build: the sampler knows them at once, their variants
from seed 1000 on belong to `train`. `Sampler('train', templates=['my_task'])` draws only variants of the templates you name (the name without its level).

Our own exam of L1 (200 items) is not in this package.

## Examples to learn from

Every task has a recorded solution, a shell script (`python -m chemlab.labtasks show ID` prints the question,
`chemlab.rl.tasks.resolve(ID)['gold']` is the solution). `experts.py` plays them as terminal sessions, checks each by playing it again, and
writes them as chat files for supervised training:

```bash
python -m chemlab.rl.experts record --levels 1 --l1-pool --l4-variants 5 --l23-variants 2 --workers 32
python -m chemlab.rl.experts export --splits train --levels 1,2,3,4 --fmt openai --out sft_train.jsonl
python -m chemlab.rl.bench --n 8 32        # replays them in 8, then 32 labs: how many steps a second does this machine make?
```

## Tests

`python -m unittest chemlab.rl.test_rl`

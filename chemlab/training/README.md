# Training a language model in the ChemLab text world

This folder trains a language model to do experiments at the lab's command line: multi-turn reinforcement learning (GRPO) with
[veRL](https://github.com/volcengine/verl) as the trainer and SGLang as the engine that writes the answers. We trained Qwen3.5-9B with it.

The model reads a task, types one shell command a turn, reads the reply, and submits when it is done. A program then checks the state of
the lab. Two parts work together, each with its own Python:

- **The environment server** (`env_server.py`) runs hundreds of labs at a time, one process each, and answers over HTTP on this machine.
- **The trainer** (veRL) lets the model act in these labs, scores the episodes and updates the model. Both share the cards.

## What you need

| | |
|---|---|
| Cards | 4 or 8 with 140 GB each for the 9B model (we used H200); one for `small.sh` and for `evaluate.sh` |
| Processors | many: we ran 448 labs at a time on 192 cores |
| Disk | 15 GB for veRL's Python, about 110 GB for each checkpoint of the 9B model |
| Software | Linux, a CUDA toolkit, git, [uv](https://docs.astral.sh/uv), and a Python that can run the lab (its `requirements.txt`) |
| Model | Qwen3.5-9B, or Qwen3.5-4B for the small try, in Hugging Face form |

## Steps

The lab comes first: a Python 3.12 with its packages, and the instruments' data (once, in the top folder of the repository):

```bash
python3.12 -m venv .venv && source .venv/bin/activate      # .venv/bin/python is LAB_PY below
.venv/bin/python -m pip install -r requirements.txt -r chemlab/requirements.txt
python tools/download_assets.py --data-only
```

Then, in this folder:

```bash
./install.sh /path/to/verl              # veRL's Python with our patches, in a new folder; loads 11 GB. The
                                        # last part, a compile, took 40 minutes on a busy machine
cp settings.example.sh settings.sh      # fill it in: the two Pythons, the model, the folder for big files, the cards
tests/run_all.sh                        # no graphics card, 2 to 3 minutes; 10 to 20 on a busy machine; ends with "all 18 passed"

./prepare.sh small && ./small.sh look   # one card, 32 tasks: shows that everything is in place

./prepare.sh                            # choose the tasks, replay their recorded solutions (an hour or more)
./train.sh                              # 200 steps
./evaluate.sh $WORK/ckpt/<name>/global_step_200
```

Each script stops with a plain sentence when a setting is missing. Every option stands at the top of the script it belongs to.
`$WORK/results/<name>/` holds one line per episode (`episodes.jsonl`), the trainer's numbers (`metrics.jsonl`) and the state of the
curriculum. While it trains:

```bash
$VERL_PY train_report.py $WORK/results/<name> $WORK/logs/<name>.log
```

## How it trains

We trained our model in several rounds and changed these settings between them. This folder holds the last ones.

**A step** takes 16 groups of 16 episodes: 8 groups of L4 tasks (whole experiments) and 8 of L1 to L3. A group is the same task 16
times, and its episodes are compared with each other. Groups run on while the model is updated, and a slow group is used in a later
step, never thrown away (`chemlab_sampler.py`).

Three things keep a step short, all on from the start: turn limits that fit each level, no waiting for the last episodes of a group, and
the engine's own log-probabilities, so they are not calculated a second time.

**The reward of an L4 episode**

| Part | Size |
|---|---|
| Result | 0.5 × *q* + 0.5 if every check passes. *q*, 0 to 1, says how good the result is, from the true state of the lab (`quality/`) |
| Progress | 0.2 × the share of the task's milestones reached, paid on the turn that reaches them; off for a task that already passes in more than 30 % of its episodes |
| Penalties | commands that are refused 0.01, needless repeats 0.005, small safety events 0.05, each with a cap |
| Severe accident | the episode ends at −0.2, and the pay for progress is taken back |

An episode that was ended from outside (too many turns, too long, going in circles) is still graded; its pass counts 0.8. L1 to L3:
0.5 × the checker's partial score + 0.5 if every check passes.

**Starting points.** Two of three L4 groups start where a recorded solution has already done part of the work, one from scratch. The
start moves towards the beginning as a task is learned, and L1 to L3 tasks that are learned drop out (`episode_rules.py`,
`prefix_cut.py`). With `HALF_SHARE` a part of the late starts is replaced by the first half of the task, done from scratch. We switched it
on, at 0.5, for the last 80 steps of our training.

**Long episodes.** An L4 episode can have 500 turns, more than fits in one context. When 16,384 answer tokens are full, the context is
built anew: the task, the help pages read so far, the last 12 turns in full, older turns as one line each. `chemlab history N` shows an
old reply again. Each piece is one training row; at most four rows of an episode are used (`chemlab_agent_loop.py`).

## What it may practise

`prepare.sh` draws 30 kinds of L4 experiments with 13 variants each, and 186 tasks of L1 to L3. To judge, it draws other variants of 26
of these kinds and 26 tasks of L1 to L3. The server hands out only tasks for training and for judging during development; every test
task is refused. For numbers to compare with others, use the lab's fixed test tasks: those with instruments or makers that never occur in
training, and L5. `python -m chemlab.rl.overlap TASK ...` says whether a drawn task equals one of them in content.

## With your own trainer

The server does not know veRL. Start it alone and speak JSON to it:

```bash
mkdir -p ../build
$LAB_PY env_server.py --port 18911 --n 16 --log ../build/episodes.jsonl &
curl -s localhost:18911/sample -d '{"split": "train", "levels": [4], "n": 1}'
curl -s localhost:18911/reset -d '{"task_id": "<a name from sample>", "tag": "train"}'
curl -s localhost:18911/step -d '{"ep": "<ep from reset>", "action": {"name": "bash", "arguments": {"command": "chemlab list"}}}'
curl -s localhost:18911/finish -d '{"ep": "<ep from reset>"}'
```

`/sample` also takes `"templates": ["my_task"]`, to draw only from the ones you name; with `CHEMLAB_ADDITIONS` set these can be your own. An
episode may last as many turns as its level allows (L1 10, L2 120, L3 80, L4 850); `--max-turns` sets another limit. With
`--turn-rewards --graded` every reply also carries the reward of the turn. `env_server.py --help` explains the rest.

## Files

| File | What it does |
|---|---|
| `prepare.sh`, `make_data.py`, `build_prefix_cuts.py` | choose the tasks; find the starting points in the recorded solutions |
| `train.sh`, `evaluate.sh`, `small.sh`, `common.sh` | start the server and the trainer |
| `env_server.py`, `turn_reward_env.py`, `episode_rules.py`, `prefix_cut.py` | the labs, the rewards, the rules of an episode, the starting points |
| `quality/` | the graders that give *q*; `check_graders.py` tries them on recorded solutions |
| `chemlab_agent_loop.py`, `chemlab_sampler.py`, `turn_reward_adv.py` | veRL's side: the turns, the mix of a step, the advantages |
| `configs/` | veRL's settings for training, evaluation and the small try |
| `patches/` | nine small changes of veRL `f4fb2b6`; `apply.sh` puts them in and says what each one is for |
| `eval_report.py`, `train_report.py`, `summarize.py`, `sglang_metrics_poll.py`, `prune_ckpts.sh` | tables, measurements of the engine, old checkpoints |
| `tests/` | `run_all.sh`: the quick ones; `run_all.sh labs`: also those that run the lab |

## Good to know

- A checkpoint loads only on as many cards as it was saved with. On another number, let `evaluate.sh` merge it and go on from the merged
  model.
- The server listens on this machine only and runs the model's shell commands in the lab's sandbox. Do not make its port public.
- `small.sh` takes more than half of a 140 GB card. With these settings behind it, and Qwen3.5-2B as the model, one training step stayed
  below 50 GB: `actor_rollout_ref.rollout.gpu_memory_utilization=0.3 actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384`.
- `RAY_TMPDIR` must be short: Ray puts sockets in it, and their paths may have 107 letters.
- To evaluate while a training runs on other cards, give the evaluation its own `GPUS`, `ENV_PORT` and `RAY_TMPDIR`.

Our code here is under the MIT licence. The patches are our changes of files of veRL and stay under its licence, Apache-2.0
(`patches/NOTICE.txt`, `patches/LICENSE-veRL.txt`).

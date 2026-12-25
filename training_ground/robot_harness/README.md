# robot_harness: a language model at the lab's terminal

Here a model works in the lab by typing commands (`bash` and `submit`), without cameras and without a simulator. When it types `chemlab robot <verb>`, an **executor** carries the act out; the model is not told which one. The text world's ledger of materials alone decides what is true, whatever the executor.
The training of the hands does not run through this folder; it takes a few parts from it. For that, begin with `../README.md`.

## Run it
From this folder; `RL_SIM_PY` and the lab as in step 1 of `../README.md`. No card is needed.
```bash
./run.sh run configs/oracle_gold.yaml --tasks l6_lab1_gc_monitored_ester --out $RL_ROOT/text_gold      # the recorded solution: score 1.0, two to three minutes
./run.sh run configs/oracle_react.yaml --tasks l6_lab1_gc_monitored_ester --out $RL_ROOT/text_model \
  --set agent_cfg.base_url=http://127.0.0.1:8000/v1 --set agent_cfg.model=NAME                         # a model behind an OpenAI-compatible address
```
Use the ten jobs of `../README.md`. The short tasks (`l4_..`, `l5_..`) named in `configs/acc_*.yaml` and `acceptance/` need instruments that are not in `lab/`: they end with "No module named asset_runtime..".
What came of it: `summary.md` in the folder of `--out`; for every job `episode.json`, `steps.jsonl`, and `viewer.html`, which shows each command with its answer.

## What can be put in
| | choices |
|---|---|
| `executor` | `oracle`: the text world itself, every allowed act succeeds. `mock`: for tests, with made-up failures. `scripted`, `vla`, `lowlevel`: a robot in a simulator, from an earlier project; they are kept because `../rua` builds on them and were **not tried with this package**. The robot of this package is reached through `../rua` |
| `agent` | `gold`: the recorded solution. `react`: one command a turn, any OpenAI-compatible address (`base_url`, `model`, `api_key_env`). `cli`: a program that works at the terminal through `labsh` and `labsubmit` |
| `profile` | `shell`: text only. `shell_vision`: `chemlab robot look X --image` adds camera pictures, if the executor has a camera; the text world answers "no camera in text mode" |

Keys of a config: `name, tasks, purpose` (`eval` or `train`; `train` refuses every exam task), `executor, executor_cfg, agent, agent_cfg, profile, profile_cfg, world_seed, budgets, workers`. Every key can be set with `--set key=value`.
A new executor: `executors/CONTRACT.md` and the head of `executors/base.py`.

## Limits of an episode
Commands: three times those of the recorded solution, at least 600. Lab time: that of the solution plus 2 hours, or one and a half times it, whichever is more. 4 million new tokens, 6 hours by the clock. A severe safety event ends the episode. The rules: `core/budgets.py`.

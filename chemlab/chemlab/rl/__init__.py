"""The training ground: chemlab world tasks as multi-turn environments for agents (LLM agents in a terminal, agentic RL).

    from chemlab.rl import ChemLabEnv
    env = ChemLabEnv()                                   # shell-first: the agent types commands into its own terminal
    obs = env.reset('l5_aspirin')                        # the instruction + what the agent sees first
    obs, reward, done, info = env.step('chemlab list --inventory | grep -i salicylic')
    obs, reward, done, info = env.step('submit')         # judged: reward = task score with the shaping of reward.py
    env.close()

The terminal is one bash per episode in the agent sandbox (shell.py): variables, functions and the directory carry over between
commands; chemlab, jq and the usual text tools are there.  The function-call tool mode (``ChemLabEnv(mode='tools')``: chemlab
argv / write_file / read_file / submit) is also accepted.

Pieces (see README.md):
* tasks.py    - resolve any task id (registered TASKS, the L1 pool, seeded template variants);
* episode.py  - one task lab, turn by turn (a command in the agent's terminal, or chemlab argv in-process; work files; the checker);
* shell.py    - the agent's terminal: a persistent sandboxed bash with clean output framing, exit codes and per-command time limits;
* reward.py   - by level: L1-L3 pass + partial credit, safety -> 0; L4/L5 also milestone progress, method gates and safety
                tiers (world/safety.py); small penalties for wasted lab time (on success) and invalid commands;
* curriculum.py - L4/L5 starts from expert mid-states (Reset-50-50): env.reset(task, start_frac=...);
* tools.py    - the tool schema (OpenAI / Anthropic function-call form; bash + submit by default) and the action parser;
* env.py      - ChemLabEnv (Gym-style reset / step);
* pool.py     - EnvPool: N environments in worker processes;  bench.py - its throughput / load-time / memory benchmark;
* registry.py - every task with level, instruments, classes, manufacturers; the splits as data (data/);
* experts.py  - gold solutions recorded turn by turn in shell form (jq, pipes, variables as the gold uses them) for SFT, with
                replay verification; the tool form is kept as an option.

The interactive session for people and other agents (a lab and its terminal kept alive between calls) is chemlab/labtasks/session.py.
"""
from .curriculum import StartCurriculum
from .env import ChemLabEnv
from .reward import RewardConfig

__all__ = ['ChemLabEnv', 'RewardConfig', 'StartCurriculum']

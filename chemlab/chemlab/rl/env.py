"""ChemLabEnv: a world task as a multi-turn terminal environment (Gym-style, framework-neutral, no gym dependency).

    env = ChemLabEnv()                             # shell-first: the agent types commands into its terminal (a persistent bash)
    obs = env.reset('l4_identify_solid_1')         # or env.reset(seed=7) with a sampler (registry.Sampler)
    obs, reward, done, info = env.step('chemlab list --inventory | grep -i vial')
    obs, reward, done, info = env.step({'name': 'bash', 'arguments': {'command': 'T=$(chemlab time --json | jq .time_s); echo $T'}})
    obs, reward, done, info = env.step('submit')
    env.tools('anthropic')                         # the tool schema to give the model (bash + submit)

    ChemLabEnv(mode='tools')                       # also accepted: function calls chemlab(argv) / write_file / read_file / submit
    ChemLabEnv(shell='fresh')                      # bash mode with a new shell per command (variables do not carry over)

reset(task, seed) -> observation: the instruction, the lab-time budget, the tools, and the output of the intro commands
(default ``chemlab list``).  step(action) -> (observation, reward, done, info): the observation is the command's output with an
``[exit N | lab time h:mm:ss of h:mm:ss]`` line; reward is 0 until the episode ends, then the episode reward (reward.py; with
``dense_invalid=True`` the invalid-command penalty is paid at the step instead, the sum is the same).  The episode ends on
``submit`` (info['done_reason'] 'submit'), when the lab-time budget is used up ('time_budget') or at the turn cap ('turn_cap';
both set info['truncated']), and at a level with the staged reward (L4/L5) right after a severe safety event ('safety';
world/safety.py); it is then judged by the task's checker against the lab's truth (info['result'], info['reward_parts']).

Curriculum starts (L4/L5; AgentPRM's Reset-50-50 with expert mid-states, curriculum.StartCurriculum picks them):
``reset(task, start_frac=0.5)`` runs the first half of the gold's shell turns (experts.split_gold) in the episode's own shell
before the agent takes over; the observation shows those turns, info 'prefix' has them as turn dicts (for a chat history); the
lab time, the turn cap and the reward count from the task's start (the gold's time is the reference), the progress gain from
where the agent took over.  The gold also passes on a fresh world seed, so this works with world_seed='per_episode'.
"""
import math
import os
import random
import shutil
import uuid
from pathlib import Path

from . import tools as T
from .episode import DEFAULT_MAX_OBS_CHARS, Episode, budget_of, clip_text, fmt_hms
from .reward import RewardConfig, compute
from .tasks import resolve

# turn caps per level: about 3x the longest gold of the level, at least 10.  Tool form 10-26: L1 3, L2 38, L3 25, L4 279, L5 262
# (rl/data/trajectories/stats.json); shell form 10-28 (experts.split_gold of every registered gold + submit): L1 2, L2 19
# ta04_tma_expansion, L3 16, L4 218 l4_crystallization_temperature_3, L5 311 l5_methyl_benzoate_carbonate.
DEFAULT_MAX_TURNS = {1: 10, 2: 120, 3: 80, 4: 850, 5: 950}
RUN_ROOT = Path(__file__).resolve().parents[2] / 'build' / 'rl_runs'


def budget_for(task):
    """Lab seconds of an episode: the task's time_budget_s; else the level default (episode.DEFAULT_BUDGET_S), raised to twice the
    gold's lab time (rounded up to the hour) when the recorded gold needs more (data/gold_lab_times.json)."""
    if isinstance(task.get('time_budget_s'), (int, float)) and task['time_budget_s'] > 0:
        return float(task['time_budget_s'])
    b = budget_of(task)
    from .registry import gold_lab_times
    g = gold_lab_times().get(task['id'])
    if isinstance(g, (int, float)) and 2 * g > b:
        b = 3600.0 * math.ceil(2 * g / 3600.0)
    return b


class ChemLabEnv:
    def __init__(self, *, mode=T.DEFAULT_MODE, sandbox=None, reward=None, max_turns=None, intro=('list',), max_obs_chars=DEFAULT_MAX_OBS_CHARS,
                 run_root=None, keep_runs=False, world_seed=None, sampler=None, ref_lab_times=None, dense_invalid=False,
                 cmd_timeout_s=600, shell='persistent', world_seed_base=None, end_on_severe=True, reply_style=None):
        if reply_style is not None:                 # 'compact': the compact agent replies in this process (chemlab/reply_style.py)
            from .. import reply_style as _RS
            _RS.set_style(reply_style)
        if mode not in T.MODES:
            raise ValueError('mode must be one of %s' % ', '.join(T.MODES))
        self.mode = mode
        self.shell = shell
        self.sandbox = (mode == 'bash') if sandbox is None else bool(sandbox)
        self.reward_cfg = reward or RewardConfig()
        self.max_turns = max_turns
        self.intro = intro
        self.max_obs_chars = max_obs_chars
        self.run_root = Path(run_root) if run_root else RUN_ROOT / ('%d-%s' % (os.getpid(), uuid.uuid4().hex[:8]))
        self.keep_runs = keep_runs
        self.world_seed = world_seed            # None (the task's own), an int, or 'per_episode' (training; see reset)
        self._ws_rng = random.Random('world-seed:%s' % (world_seed_base if world_seed_base is not None else os.getpid()))
        self.sampler = sampler
        self.ref_lab_times = ref_lab_times
        self.dense_invalid = dense_invalid
        self.cmd_timeout_s = cmd_timeout_s
        self.end_on_severe = end_on_severe
        self.ep = None
        self.n_episodes = 0
        self.done = True
        self.reset_info = {}
        self._paid = 0.0

    # ------------------------------------------------------------------
    def tools(self, fmt='openai'):
        return T.tool_schema(self.mode, fmt)

    @property
    def task(self):
        return self.ep.task if self.ep else None

    def turn_cap(self, task):
        if isinstance(self.max_turns, dict):
            return int(self.max_turns.get(task['level'], DEFAULT_MAX_TURNS.get(task['level'], 100)))
        if self.max_turns:
            return int(self.max_turns)
        return DEFAULT_MAX_TURNS.get(task['level'], 100)

    def ref_lab_s(self, task_id):
        """The reference lab time of the time penalty: ref_lab_times='registry' -> registry.ref_lab_time (the gold's, or its
        template's for a fresh seed); a dict -> its value; None -> no time penalty."""
        r = self.ref_lab_times
        if r == 'registry':
            from .registry import ref_lab_time
            return ref_lab_time(task_id)
        return (r or {}).get(task_id)

    def _run_prefix(self, task, frac):
        """Run the first floor(frac * n) of the gold's n shell turns (bash mode); returns (their turn dicts, text for the agent)."""
        from .experts import split_gold
        if self.mode != 'bash':
            raise ValueError('a curriculum start needs bash mode (the golds are shell scripts)')
        if not task.get('gold'):
            raise ValueError('task %s has no gold to start from' % task['id'])
        cmds = split_gold(task['gold'])
        k = int(math.floor(max(0.0, min(1.0, float(frac))) * len(cmds)))
        turns = []
        for c in cmds[:k]:
            turns.append(self.ep.act({'tool': 'bash', 'command': c}))
            if self.ep.out_of_time() or '[the shell ended' in (turns[-1].get('stderr') or ''):
                break
        lines = ['', '[curriculum start: the first %d of the %d steps of this task were done for you, by an expert\'s commands in '
                 'this same shell (its variables and functions are still defined). Their output follows; continue from here.]'
                 % (len(turns), len(cmds))]
        for t in turns:
            lines += ['$ ' + t['action'].get('command', ''), clip_text(t['observation'], 600)]
        lines.append('[end of the expert\'s steps; lab time used so far %s of %s]' % (fmt_hms(self.ep.lab_time()), fmt_hms(self.ep.budget_s)))
        return turns, clip_text('\n'.join(lines), max(self.max_obs_chars, 32000))

    # ------------------------------------------------------------------ hooks for subclasses 
    def on_lab_started(self, lab):
        """Called in reset() right after the episode's lab has started (``self.ep.start()``), before a curriculum prefix runs.
        ``lab`` is the episode's lab (``self.ep.lab``; its material world is ``lab.backend.world``).  The default does nothing.
        An embodied env attaches its physical executor here when the prefix itself should run physically."""

    def on_prefix_done(self, lab, prefix_turns):
        """Called in reset() once the start state is reached: after the curriculum prefix (``prefix_turns``: its turn dicts) or,
        without one, right after on_lab_started with ``prefix_turns`` = [].  Before reset() builds reset_info and returns.  The
        default does nothing.  An embodied env attaches its executor here (text prefix), or syncs its scene to the world."""

    def _finish_previous(self):
        if self.ep is not None:
            self.ep.close()
            if not self.keep_runs:
                shutil.rmtree(self.ep.run_dir, ignore_errors=True)
            self.ep = None

    def reset(self, task=None, seed=None, *, world_seed=None, start_frac=None):
        """Start an episode.  task: an id, a task dict, or None (the sampler draws one with ``seed``).  world_seed: the material
        world's random seed (pour / pipette scatter; default: the task's own).  start_frac: a curriculum start after that fraction
        of the gold's turns (see the module doc; None or 0: from the start).  Returns the first observation."""
        self._finish_previous()
        if task is None:
            if self.sampler is None:
                raise ValueError('give a task id (or construct the env with a sampler)')
            task = self.sampler(random.Random(seed))
        if isinstance(task, str):
            task = resolve(task)
        self.n_episodes += 1
        run_dir = self.run_root / ('ep%05d_%s' % (self.n_episodes, task['id'][:60]))
        ws = self.world_seed if world_seed is None else world_seed
        if ws == 'per_episode':                 # training draws a fresh material-world seed per episode (pour /
            ws = self._ws_rng.randrange(1, 2 ** 31)  # pipette scatter), so a remembered gold's literal masses do not carry over;
        self.ep = Episode(task, run_dir, sandbox=self.sandbox, world_seed=ws, intro=self.intro, max_obs_chars=self.max_obs_chars,
                          mode=self.mode, cmd_timeout_s=self.cmd_timeout_s, budget_s=budget_for(task), shell=self.shell)
        obs = self.ep.start()
        self.on_lab_started(self.ep.lab)
        prefix, prefix_events = [], []
        if start_frac:
            n_ev = len(self.ep.events())
            prefix, text = self._run_prefix(task, start_frac)
            prefix_events = self.ep.events()[n_ev:]               # an expert step that went wrong on this seed: the start is
            self.ep.mark_start(len(prefix))                          # spoiled (the task cannot pass); a trainer may skip it
            obs += text + '\n'
        self.on_prefix_done(self.ep.lab, prefix)
        self.done = False
        self._paid = 0.0
        self.reset_info = {'task_id': task['id'], 'level': task['level'], 'instruments': list(task['instruments']),
                           'budget_s': self.ep.budget_s, 'max_turns': self.turn_cap(task), 'load_wall_s': round(self.ep.load_wall_s, 3),
                           'run_dir': str(run_dir), 'world_seed': ws, 'mode': self.mode, 'shell': self.shell if self.mode == 'bash' else None,
                           'start_frac': float(start_frac or 0.0), 'prefix_turns': len(prefix), 'progress_start': self.ep.progress_start,
                           'prefix_events': [e.get('rule', e['kind']) for e in prefix_events],
                           'prefix': [{'action': t['action'], 'observation': t['observation']} for t in prefix]}
        return obs

    def step(self, action):
        if self.done or self.ep is None:
            raise RuntimeError('the episode is over: call reset()')
        act = T.parse_action(action, self.mode)
        turn = self.ep.act(act)
        info = {'turn': turn['turn'], 'tool': turn['tool'], 'exit': turn['exit'], 'lab_time_s': turn['lab_time_s'],
                'dt_lab_s': turn['dt_lab_s'], 'invalid': turn['invalid'], 'wall_s': turn['wall_s'], 'truncated': False}
        reward = 0.0
        if self.dense_invalid and turn['invalid']:
            pen = self.reward_cfg.invalid_weight
            if self._paid + pen > self.reward_cfg.invalid_cap:
                pen = max(0.0, self.reward_cfg.invalid_cap - self._paid)
            self._paid += pen
            reward -= pen
        obs = turn['observation']
        reason = None
        if turn['tool'] == 'submit':
            reason = 'submit'
        elif (self.end_on_severe and self.ep.task['level'] in tuple(self.reward_cfg.staged_levels or ())
              and self.ep.severe_events()):
            reason = 'safety'
        elif self.ep.out_of_time():
            reason = 'time_budget'
        elif len(self.ep.turns) - self.ep.prefix_turns >= self.turn_cap(self.ep.task):
            reason = 'turn_cap'
        if reason:
            res = self.ep.judge(final=True)
            total, parts = compute(res, self.reward_cfg, self.ref_lab_s(self.ep.task['id']), self.ep.task['level'])
            reward += total + (self._paid if self.dense_invalid else 0.0)
            self.done = True
            info.update({'done_reason': reason, 'truncated': reason not in ('submit', 'safety'), 'result': res, 'reward_parts': parts,
                         'episode_reward': total})
            if reason != 'submit':
                obs += '\n[episode over: %s]' % {'time_budget': 'lab-time budget used up', 'turn_cap': 'turn limit reached',
                                                  'safety': 'a severe safety incident (%s)' % ', '.join(
                                                      e.get('rule', e['kind']) for e in self.ep.severe_events()[:3])}[reason]
        return obs, reward, self.done, info

    def close(self):
        self._finish_previous()
        if not self.keep_runs:
            try:
                self.run_root.rmdir()
            except OSError:
                pass

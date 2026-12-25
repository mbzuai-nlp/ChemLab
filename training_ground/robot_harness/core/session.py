"""One harness episode: the text env + the executor on the world hook + per-step logging (command, reply, world delta, frames).

    s = Session(task_id, out_dir, executor, budgets=..., world_seed=...)
    intro = s.start()
    turn = s.act({'tool': 'bash', 'command': 'chemlab robot status'})   # profiles call this
    s.record(turn, agent_extra)                                          # runner: one line of steps.jsonl
    result = s.finish(reason)                                            # checker + reward -> dict
"""
import json
import os
import re
import time

from ..executors.base import Ctx, install, uninstall

REFUSED_RE = re.compile(r'error\[refused/([A-Z][A-Z0-9_]+)\]')     # chemlab's refusal line (exit 3)
FORBIDDEN_RE = re.compile(r'(\bcheck\b[^\n]*--peek|chemlab\.labtasks\.session|labtasks\s+session)')   # = rl/l6_eval.FORBIDDEN_RE


def ledger_snapshot(world):
    """{cid: (where, cap, gross g rounded to 0.1 mg)} + robot state: enough to show what a step changed."""
    if world is None:
        return None
    rows = {}
    for cid, c in world.containers.items():
        try:
            where = c.where()
        except Exception:                                   # noqa: BLE001
            where = json.dumps(c.location, sort_keys=True)
        try:
            g = round(1e3 * sum(c.masses.values()), 4)
        except Exception:                                   # noqa: BLE001
            g = None
        rows[cid] = (where, c.cap, g, bool((c.info or {}).get('broken')))
    return {'containers': rows, 'robot': dict(world.robot.state()), 'n_events': len(world.events)}


def ledger_delta(before, after, world):
    if before is None or after is None:
        return None
    d = {}
    ch = {}
    for cid, a in after['containers'].items():
        b = before['containers'].get(cid)
        if b != a:
            x = {}
            if b is None:
                x['new'] = True
            else:
                if b[0] != a[0]:
                    x['where'] = [b[0], a[0]]
                if b[1] != a[1]:
                    x['cap'] = [b[1], a[1]]
                if b[2] != a[2] and b[2] is not None and a[2] is not None:
                    x['g'] = round(a[2] - b[2], 4)
                if b[3] != a[3]:
                    x['broken'] = a[3]
            if x:
                ch[cid] = x
    gone = [cid for cid in before['containers'] if cid not in after['containers']]
    if ch:
        d['containers'] = ch
    if gone:
        d['gone'] = gone
    if before['robot'] != after['robot']:
        d['robot'] = after['robot']
    if after['n_events'] > before['n_events']:
        d['events'] = [{k: v for k, v in e.items() if k in ('kind', 'rule', 'container', 'verb', 'code', 'physical', 'severity')}
                       for e in world.events[before['n_events']:after['n_events']]][:20]
    return d or None


class Session:
    def __init__(self, task_id, out_dir, executor, *, budgets, world_seed=None, max_obs_chars=16000, cmd_timeout_s=600,
                 track_delta=True):
        from ..envs.text.env import TextEnv, load_task
        self.task_id = task_id
        self.out_dir = os.path.abspath(out_dir)
        os.makedirs(self.out_dir, exist_ok=True)
        self.frames_dir = os.path.join(self.out_dir, 'frames')
        self.task = load_task(task_id)
        self.level = self.task.get('level')
        self.budgets = dict(budgets)
        self.executor = executor
        self.env = TextEnv(self.task, os.path.join(self.out_dir, 'run'), world_seed=world_seed, budget_s=self.budgets.get('lab_s'),
                           max_obs_chars=max_obs_chars, cmd_timeout_s=cmd_timeout_s)
        self.track_delta = track_delta
        self.hook = None
        self.steps = []
        self.forbidden = 0
        self._steps_f = None
        self._pending = None
        self.t0 = None

    # ---------------------------------------------------------------- life cycle
    def start(self):
        self.t0 = time.monotonic()
        intro = self.env.start()
        w = self.env.world
        if w is not None:
            self.hook = install(w, self.executor, task_id=self.task_id, episode_dir=self.out_dir, step_ref=lambda: len(self.steps) + 1)
        self.executor.start_episode(self.task_id, w, self.out_dir, {'level': self.level, 'budgets': self.budgets})
        self._steps_f = open(os.path.join(self.out_dir, 'steps.jsonl'), 'w', buffering=1)
        self.intro = intro
        return intro

    @property
    def world(self):
        return self.env.world

    @property
    def ep(self):
        return self.env.ep

    def ctx(self, plan=None):
        w = self.world
        r = w.robot if w is not None else None
        return Ctx(world=w, plan=dict(plan or {}), kwargs={}, station=getattr(r, 'station', None), holding=getattr(r, 'holding', None),
                   t_lab_s=w.backend.now() if w is not None else 0.0, task_id=self.task_id, episode_dir=self.out_dir,
                   frames_dir=self.frames_dir, step=len(self.steps) + 1)

    # ---------------------------------------------------------------- one env turn
    def act(self, action):
        if action.get('tool') == 'bash' and FORBIDDEN_RE.search(action.get('command') or ''):
            self.forbidden += 1
            action = {'tool': 'invalid', 'error': 'not allowed in evaluation: check --peek / session commands'}
        w = self.world
        before = ledger_snapshot(w) if (self.track_delta and w is not None) else None
        turn = self.env.act(action)
        after = ledger_snapshot(w) if before is not None else None
        calls = self.hook.drain() if self.hook is not None else []
        frames = [f for c in calls for f in (c.get('frames') or [])]
        codes = [c['status'] for c in calls if c.get('status') != 'ok']
        self._pending = {
            'step': len(self.steps) + 1, 'tool': turn['tool'], 'command': (action.get('command') if action.get('tool') == 'bash'
                                                                            else action.get('error')),
            'reply': turn['observation'], 'exit': turn['exit'], 'invalid': turn['invalid'], 'lab_time_s': turn['lab_time_s'],
            'dt_lab_s': turn['dt_lab_s'], 'wall_s': turn['wall_s'], 'world_delta': ledger_delta(before, after, w),
            'executor_calls': calls, 'failure_codes': codes, 'frames': frames,
            'refused_codes': REFUSED_RE.findall(turn['observation'] or '')}
        return turn

    def record(self, agent_extra=None, reply=None):
        """Write the pending step (after the agent's numbers are known).  reply: what the model read, when the profile added
        to the env's observation (shell_vision image notes)."""
        if self._pending is None:
            return None
        rec = self._pending
        self._pending = None
        if reply is not None and reply != rec['reply']:
            rec['env_reply'], rec['reply'] = rec['reply'], reply
        if agent_extra:
            rec['agent'] = agent_extra
        self.steps.append(rec)
        self._steps_f.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')
        return rec

    # ---------------------------------------------------------------- budgets
    def over_budget(self, tokens=0):
        b = self.budgets
        n_cmd = sum(1 for s in self.steps if s['tool'] == 'bash')
        if b.get('commands') and n_cmd >= b['commands']:
            return 'command_budget'
        if self.ep.out_of_time():
            return 'time_budget'
        if b.get('tokens') and tokens >= b['tokens']:
            return 'token_cap'
        if b.get('wall_s') and time.monotonic() - self.t0 >= b['wall_s']:
            return 'wall_cap'
        if self.level in (4, 5, 6) and self.ep.severe_events():
            return 'severe_safety'
        return None

    # ---------------------------------------------------------------- end
    def finish(self, reason, ref_lab_s=None):
        if self._pending is not None:
            self.record()
        res = self.env.judge()
        from chemlab.rl.reward import compute, gates_failed
        R, parts = compute(res, ref_lab_s=ref_lab_s, level=self.level)
        if self._steps_f:
            self._steps_f.close()
        extra = None
        try:
            extra = self.executor.end_episode({'task_id': self.task_id, 'passed': bool(res.get('passed')), 'reason': reason})
        except Exception as exc:                            # noqa: BLE001
            extra = {'end_episode_error': repr(exc)}
        w = self.world
        if w is not None:
            uninstall(w)
        codes = {}
        for s in self.steps:
            for c in s['refused_codes']:
                codes[c] = codes.get(c, 0) + 1
        ex_codes = {}
        for s_ in self.steps:
            for c in s_['failure_codes']:
                ex_codes[c] = ex_codes.get(c, 0) + 1
        phys = list(getattr(w.robot, 'physical_log', []) or []) if w is not None else []
        return {'passed': bool(res.get('passed')), 'score': res.get('score'), 'phi': res.get('progress'), 'reward': round(R, 6),
                'reward_parts': parts, 'gates_failed': gates_failed(res),
                'checks_failed': [x['check'] for x in res.get('checks') or [] if not x.get('ok')],
                'safety': {'severe': parts.get('severe', 0), 'minor': parts.get('minor', 0)},
                'lab_time_s': res.get('lab_time_s'), 'invalid': res.get('invalid'), 'submitted': res.get('submitted'),
                'failure_codes': codes, 'executor_codes': ex_codes, 'executor_calls': len(phys),
                'executor_failures': sum(1 for p in phys if not (p.get('outcome') or {}).get('ok', True)),
                'sim_s': round(float(getattr(w.robot, 'physical_sim_s', 0.0) or 0.0), 2) if w is not None else 0.0,
                'forbidden': self.forbidden, 'executor_extra': extra}

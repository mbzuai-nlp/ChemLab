"""Start points for L4/L5 training from expert mid-states (after AgentPRM's Reset-50-50).

    cur = StartCurriculum()
    f = cur.start_frac(task, rng)                  # 0.0 (from scratch) or the template's current start: 0.75 -> 0.5 -> 0.25 -> 0
    obs = env.reset(task, start_frac=f)            # the gold's first f of its shell turns run before the agent takes over
    ...
    cur.update(task, f, info['result']['passed'])

Per template (task['template'], else the task id), the start moves one step earlier once the pass rate of the last ``window``
episodes started there exceeds ``advance_at`` (it never moves back).  ``p_scratch`` of the episodes start from the beginning
whatever the stage, so the policy keeps practising the early decisions.  Levels outside ``levels`` always start from scratch.
The state is a plain dict (state() / load_state()) for a trainer's checkpoint.
"""
import collections

DEFAULT_FRACS = (0.75, 0.5, 0.25, 0.0)


class StartCurriculum:
    def __init__(self, fracs=DEFAULT_FRACS, p_scratch=0.5, advance_at=0.5, window=20, levels=(4, 5)):
        fracs = tuple(float(f) for f in fracs)
        if not fracs or fracs[-1] != 0.0 or any(a <= b for a, b in zip(fracs, fracs[1:])):
            raise ValueError('fracs must fall strictly and end at 0.0, e.g. (0.75, 0.5, 0.25, 0.0)')
        self.fracs, self.p_scratch, self.advance_at, self.window, self.levels = fracs, float(p_scratch), float(advance_at), int(window), tuple(levels)
        self.stage = {}                                         # template -> index into fracs
        self.recent = collections.defaultdict(lambda: collections.deque(maxlen=self.window))

    @staticmethod
    def key(task):
        return task.get('template') or task['id']

    def current(self, task):
        return self.fracs[self.stage.get(self.key(task), 0)]

    def start_frac(self, task, rng):
        if task.get('level') not in self.levels or not task.get('gold'):
            return 0.0
        if rng.random() < self.p_scratch:
            return 0.0
        return self.current(task)

    def update(self, task, start_frac, passed):
        """Record an episode; returns the template's start after it (moved earlier when the pass rate at the current start is high)."""
        k = self.key(task)
        st = self.stage.get(k, 0)
        if start_frac != self.fracs[st] or self.fracs[st] == 0.0:
            return self.fracs[st]
        q = self.recent[k]
        q.append(1.0 if passed else 0.0)
        if len(q) >= self.window and sum(q) / len(q) > self.advance_at:
            self.stage[k] = st + 1
            q.clear()
        return self.fracs[self.stage.get(k, 0)]

    def state(self):
        return {'fracs': list(self.fracs), 'stage': dict(self.stage), 'recent': {k: list(v) for k, v in self.recent.items()}}

    def load_state(self, d):
        self.stage = dict(d.get('stage') or {})
        self.recent.clear()
        for k, v in (d.get('recent') or {}).items():
            self.recent[k].extend(v)
        return self

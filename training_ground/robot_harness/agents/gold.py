"""``gold``: the task's expert command script through the harness (rl/l6_eval.GoldAgent: one top-level command per turn, then
submit; L6 door rewrite as l6_eval does).  It reproduces the known pass in oracle mode and is the reference run on every backend."""
from . import Agent


class GoldAgent(Agent):
    name = 'gold'

    def __init__(self, **_):
        super().__init__()
        self.g = None

    def bind(self, session):
        from chemlab.rl.l6_eval import GoldAgent as G
        self.g = G(session.task, session.ep)

    def start(self, system, intro, tools):
        self.g.start(intro)

    def act(self, out):
        a = self.g.act(out.text if out is not None else None)
        self.tokens_in, self.tokens_out = self.g.tokens_in, self.g.tokens_out
        self.last_extra = {}
        if a.get('tool') == 'submit':
            return {'name': 'submit', 'arguments': {}}
        return {'name': 'bash', 'arguments': {'command': a['command']}}

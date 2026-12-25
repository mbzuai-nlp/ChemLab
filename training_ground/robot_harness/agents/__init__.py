"""Agent backends.  A turn-taking agent:

    agent.start(system, intro, tools)          # system prompt, the env's first observation, OpenAI tool schemas
    call = agent.act(out)                      # out: profiles.StepOut of the previous call (None on the first turn)
                                               # -> {'name': 'bash'|'submit'|..., 'arguments': {...}}  or  {'stop': reason}
    agent.tokens_in / tokens_out / last_extra  # counters; last_extra = what to log for this turn (latency, raw reply, ...)

An agent that drives the terminal itself (``drives = True``: cli) instead implements ``run(session, profile, runner_ctx) -> reason``.
"""


class Agent:
    name = 'base'
    drives = False

    def __init__(self):
        self.tokens_in = self.tokens_out = 0
        self.last_extra = {}

    def start(self, system, intro, tools):
        pass

    def act(self, out):
        raise NotImplementedError

    def close(self):
        pass


REGISTRY = {
    'gold': ('robot_harness.agents.gold', 'GoldAgent'),
    'react': ('robot_harness.agents.react', 'ReactAgent'),
    'cli': ('robot_harness.agents.cli', 'CLIAgent'),
}


def make(name, **cfg):
    import importlib
    mod, cls = REGISTRY[name]
    return getattr(importlib.import_module(mod), cls)(**cfg)

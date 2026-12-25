"""Tool profiles: what tools the LLM gets and how a tool call becomes env actions.

    profile.tools()                      -> OpenAI tool schemas
    profile.system_extra()               -> text appended to the agent's system prompt ('' for shell)
    profile.handle(call, session)        -> StepOut  (call = {'name': ..., 'arguments': {...}})

``session`` (core/session.Session) gives ``act(action)`` (the env turn: {'tool': 'bash', 'command'} | {'tool': 'submit'} |
{'tool': 'invalid', 'error'}), ``executor``, ``world``, ``ctx(plan)`` (an executors.base.Ctx for direct executor calls) and
``frames_dir``.  Profiles: shell (default), shell_vision, lowlevel.
"""
from dataclasses import dataclass, field


@dataclass
class StepOut:
    text: str                                   # the tool reply the model reads
    images: list = field(default_factory=list)  # executors.base.Frame list to send as image parts (shell_vision)
    done: bool = False                          # the agent submitted
    turn: dict | None = None                    # the env turn dict (exit, lab time, ...), None when no env turn was made
    extra: dict = field(default_factory=dict)   # logged


class Profile:
    name = 'base'

    def tools(self):
        raise NotImplementedError

    def system_extra(self):
        return ''

    def handle(self, call, session):
        raise NotImplementedError


REGISTRY = {
    'shell': ('robot_harness.profiles.shell', 'ShellProfile'),
    'shell_vision': ('robot_harness.profiles.shell_vision', 'ShellVisionProfile'),
    'shell+vision': ('robot_harness.profiles.shell_vision', 'ShellVisionProfile'),
    'lowlevel': ('robot_harness.profiles.lowlevel', 'LowLevelProfile'),
}


def make(name, **cfg):
    import importlib
    mod, cls = REGISTRY[name]
    return getattr(importlib.import_module(mod), cls)(**cfg)

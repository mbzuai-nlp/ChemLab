"""Executor backends.  ``make(name, **cfg)`` builds one by name; the embodied ones are imported lazily."""
from .base import CONTRACT_VERSION, FAILURE_CODES, Ctx, Executor, Frame, NoCamera, Result, install, uninstall  # noqa: F401

REGISTRY = {
    'oracle': ('robot_harness.executors.oracle', 'OracleExecutor'),
    'scripted': ('robot_harness.executors.scripted', 'ScriptedExecutor'),
    'vla': ('robot_harness.executors.vla', 'VLAExecutor'),
    'lowlevel': ('robot_harness.executors.lowlevel', 'LowLevelExecutor'),
    'mock': ('robot_harness.executors.mock', 'MockExecutor'),
    'rua': ('robot_harness.executors.rua', 'RuaExecutor'),
}


def make(name, **cfg):
    import importlib
    if name not in REGISTRY:
        raise ValueError('unknown executor %r (have %s)' % (name, ', '.join(REGISTRY)))
    mod, cls = REGISTRY[name]
    return getattr(importlib.import_module(mod), cls)(**cfg)

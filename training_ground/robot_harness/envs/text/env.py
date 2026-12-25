"""The chemlab text env for the harness: one task lab (rl/episode.Episode, persistent sandboxed bash) for L1-L6.

L1-L5: the task from rl/tasks.resolve, lab-time budget = rl/env.budget_for (the task's own; as in training).  L6: the lab
inventory switch is per process (labtasks/level6.ensure_switch), so an L6 episode must run in its own process (core/runner does
that); the task from labtasks.find.  Chemistry-Sim is imported read-only; nothing in it is changed.
"""
import os
from pathlib import Path

from ...core.paths import setup_chemlab

setup_chemlab()


def is_l6(task_id):
    return str(task_id).startswith('l6_')


def load_task(task_id):
    if is_l6(task_id):
        from chemlab.labtasks import level6 as L6
        L6.ensure_switch(task_id)
        os.environ.pop('CHEMLAB_INVENTORY_STATE', None)
        from chemlab.labtasks import find
        return find(task_id)
    from chemlab.rl.tasks import resolve
    return resolve(task_id)


def split_of(task_id):
    from chemlab.rl import registry
    try:
        return registry.split_of(task_id)
    except Exception:                                   # noqa: BLE001 - an L6 id the registry of this process does not list
        return 'test_l6' if is_l6(task_id) else 'unknown'


def task_budget_s(task):
    from chemlab.rl.env import budget_for
    return budget_for(task)


def ref_lab_s(task_id):
    from chemlab.rl.registry import ref_lab_time
    try:
        return ref_lab_time(task_id)
    except Exception:                                   # noqa: BLE001
        return None


class TextEnv:
    """Thin owner of one Episode.  ``start()`` -> intro; ``act(action)`` -> turn; ``judge()``; ``world``."""

    def __init__(self, task, run_dir, *, world_seed=None, budget_s=None, max_obs_chars=16000, cmd_timeout_s=600, sandbox=True):
        from chemlab.rl.episode import Episode
        self.task = task
        self.ep = Episode(task, Path(run_dir), sandbox=sandbox, world_seed=world_seed, budget_s=budget_s, mode='bash',
                          shell='persistent', cmd_timeout_s=cmd_timeout_s, max_obs_chars=max_obs_chars)

    def start(self):
        return self.ep.start()

    @property
    def lab(self):
        return self.ep.lab

    @property
    def world(self):
        return getattr(self.ep.lab.backend, 'world', None) if self.ep.lab is not None else None

    def act(self, action):
        return self.ep.act(action)

    def judge(self):
        return self.ep.judge(final=True)

    def close(self):
        self.ep.close()

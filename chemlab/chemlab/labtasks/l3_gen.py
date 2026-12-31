"""Level 3 (recovery tasks): randomized variants of the 130 level-3 class acceptance tasks, for training.

Same format and CLI as l2_gen (python -m chemlab.labtasks.l3_gen list | show | run | validate | coverage); ids ``l3g_<source>_s<seed>``.
A level-3 generator varies the task parameters and, where the contract and the runtime offer it, the injected fault or odd state
(the error the agent meets and must fix); ``variant`` names it.  TASKS holds one fixed variant per generator (seed 1).
"""
import sys

from ..hosts import say_skipped
from . import gen as G
from .l2_gen import main as _main

LEVEL = 3


def make(src, seed, task_id=None):
    t = G.make(src, seed, task_id)
    if t['level'] != LEVEL:
        raise KeyError('%s is a level-%d source task' % (src, t['level']))
    return t


def variants(n, seed=0, sources=None):
    return G.variants(n, seed, LEVEL, sources)


def _fixed():
    try:
        return [make(s, 1) for s in G.generators(LEVEL)]
    except Exception as exc:                                                    # noqa: BLE001 - never break the world-task listing
        say_skipped('labtasks.l%d_gen: generators not loaded (%s: %s)' % (LEVEL, type(exc).__name__, exc))
        return []


TASKS = _fixed()


def main(argv=None):
    return _main(argv, level=LEVEL)


if __name__ == '__main__':
    sys.exit(main())

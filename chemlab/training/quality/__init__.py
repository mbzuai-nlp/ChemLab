"""The grade q in [0, 1] of a finished L4 task: how good the result is, judged by what is truly in the lab, not by the report alone.

    from quality import grade
    grade(task, lab) -> {'q': float, 'kind': str, 'parts': dict, 'family': str} | None (no grader: not an L4 family)

The graders (qfam/<labtasks module>.py: QFNS = {start of the task's name: fn(task, c)}) read the lab's true state through a fresh
compile.tasks.common.Check after task['check'](c) has run (the same order as common.judge), so they can be called on a finished
episode (the lab is stopped, its world is still in memory) or on a running one.  Nothing is written into the lab.
quality/check_graders.py tries them: a recorded solution must give q = 1, an empty episode q = 0.
"""
import importlib.util
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)            # the adapters `import qlib as Q`

_FAM = None
_ADAPTERS = {}


def family_of(task_id):
    """(labtasks module, variant prefix) of a task id ('l4_<family>_s<seed>'), or (None, prefix) when unknown."""
    global _FAM
    if _FAM is None:
        _FAM = {p: m for m, _, p in json.load(open(os.path.join(HERE, 'fam.json')))}
    head = str(task_id).rsplit('_s', 1)[0]
    return _FAM.get(head), head


def adapter(task_id):
    mod, pre = family_of(task_id)
    if mod is None:
        return None
    if mod not in _ADAPTERS:
        path = os.path.join(HERE, 'qfam', mod + '.py')
        fns = {}
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location('qfam_' + mod, path)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            fns = getattr(m, 'QFNS', {})
        _ADAPTERS[mod] = fns
    return _ADAPTERS[mod].get(pre)


def grade(task, lab):
    """q of the lab as it stands (None when the task has no adapter).  An adapter error gives q = 0 with the error in parts."""
    fn = adapter(task.get('id', ''))
    if fn is None:
        return None
    import qlib
    from chemlab.compile.tasks.common import Check
    c = Check(task, lab)
    try:
        task['check'](c)
    except Exception as exc:                                                 # noqa: BLE001 - as common.judge: a crash fails
        c.add('checker ran', False, '%s: %s' % (type(exc).__name__, exc))
    try:
        r = fn(task, c)
        q = qlib.clip(r.get('q'))
        parts = {k: (round(v, 6) if isinstance(v, float) and math.isfinite(v) else v) for k, v in (r.get('parts') or {}).items()
                 if isinstance(v, (int, float, str, bool, type(None)))}
        return {'q': round(q, 6), 'kind': r.get('kind'), 'parts': parts, 'family': family_of(task.get('id'))[1]}
    except Exception as exc:                                                 # noqa: BLE001
        return {'q': 0.0, 'kind': 'error', 'parts': {'error': '%s: %s' % (type(exc).__name__, str(exc)[:200])},
                'family': family_of(task.get('id'))[1]}

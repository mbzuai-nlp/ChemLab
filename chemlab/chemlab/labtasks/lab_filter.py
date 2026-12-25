"""Task labs without some instruments.

``drop_instruments(task, ids)`` returns the same task on a lab without those instruments: the instrument list and the lab config
(the task's own ``lab_config``, else the default one-lab config of its instruments) leave them out; nothing else changes (world,
gold, checker, instruction).  Used for training variants: held-out instruments (held-out classes and makers, rl/data/splits.json)
that stand unused in a template's lab as distractors (e.g. the OHAUS PX224/E next to the XPR204E in the L4 work-up labs) are taken
out, so a trained agent never sees them.  A task whose gold, instruction or world names a dropped instrument is refused
(ValueError): then it is not a distractor.
"""
import inspect


def drop_instruments(task, ids):
    drop = sorted(set(ids) & set(task.get('instruments') or []))
    if not drop:
        return task
    world_src = ''
    if callable(task.get('world')):
        try:
            world_src = inspect.getsource(task['world'])
        except (OSError, TypeError):
            world_src = ''
    for i in drop:
        if i in (task.get('gold') or '') or i in (task.get('instruction') or ''):
            raise ValueError('%s: %s is named by the gold or the instruction, not a distractor' % (task.get('id'), i))
        if i in world_src:
            raise ValueError('%s: the task world names %s, not a distractor' % (task.get('id'), i))
    t = dict(task)
    t['instruments'] = [i for i in task['instruments'] if i not in drop]
    base = task.get('lab_config')
    if callable(base):
        gone = frozenset(drop)

        def lab_config(base=base, gone=gone):
            cfg = dict(base())
            cfg['instruments'] = [e for e in cfg['instruments'] if e['id'] not in gone]
            return cfg
        t['lab_config'] = lab_config
    t['dropped_instruments'] = drop
    return t

"""World tasks, levels 1-6 (common.LEVELS), on labs with the material world (chemlab/world): containers, the robot, reactions.

    python -m chemlab.labtasks list [--level N]
    python -m chemlab.labtasks show TASK_ID
    python -m chemlab.labtasks run TASK_ID --gold | --noact | --solution FILE [--out DIR] [--no-sandbox]

Same harness as the class acceptance suites (compile/tasks/common.py): the solution is bash run in the agent sandbox, the checker
reads the world's truth.  ``score`` (0-1) is the reward of tasks that have one.

Level 6 (labtasks/level6.py): the modules l6_lab<N>*.py are imported only while lab N's inventory is switched on
(CHEMLAB_INVENTORY), so with the switch off the task list is as before; ``find`` of an L6 id with the switch off or on another lab
raises KeyError with what to set (``run`` sets it itself: labtasks/__main__.py).

Tasks of your own: chemlab/additions.py (CHEMLAB_ADDITIONS); their files are found beside the ones here.
"""
from .. import additions

__path__ += additions.task_folders()


def all_tasks(only=''):
    """TASKS of every module labtasks/l<N>_*.py, by level then module name.  ``only``: just the modules whose name begins so."""
    import importlib
    import pkgutil
    import sys
    from .. import labtasks as pkg
    from ..hosts import say_skipped
    out, own = [], additions.task_modules()
    for m in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: (m.name in own, m.name)):
        if m.name.startswith(only) and task_module(m.name):
            try:
                mod = importlib.import_module('%s.%s' % (pkg.__name__, m.name))
            except Exception as exc:                                        # noqa: BLE001 - one broken module must not hide the rest
                say_skipped('labtasks: skipped module %s (%s: %s)' % (m.name, type(exc).__name__, exc))
                continue
            ts = list(getattr(mod, 'TASKS', []))
            if m.name.startswith('l6_'):                    # level 6: only the switched-on lab's tasks (labtasks/level6.py)
                from . import level6 as L6
                ts = [t for t in ts if t.get('level') == L6.LEVEL and L6.lab_of_id(t.get('id')) == L6.module_lab(m.name)]
            if m.name in own:                               # the names of your tasks are your own
                had = {t['id'] for t in out}
                for t in [t for t in ts if t.get('id') in had]:
                    print('labtasks: %s: a task called %s is there already: yours is left out, give it another name' % (own[m.name], t['id']), file=sys.stderr)
                ts = [t for t in ts if t.get('id') not in had]
            out += ts
    out += _l6_extra()
    from .head_box import rewrite_task          # heads go back into their containers (idempotent, in place)
    for t in out:
        rewrite_task(t)
    from .tube_rack import rewrite_task as _tr_rewrite  # tubes into the stations' tube racks
    for t in out:
        _tr_rewrite(t)
    import os
    if os.environ.get('CHEMLAB_INVENTORY'):    # L6 robot: a stock bottle over the arm's payload stays put (working_bottle.py)
        from .working_bottle import heavy_records, rewrite_task as _wb_rewrite
        heavy = heavy_records()
        for t in out:
            if t.get('level', 0) < 6:
                _wb_rewrite(t, heavy)
    return sorted(out, key=lambda t: t['level'])


def _l6_extra():
    """Level 6 drafts outside labtasks/ (development only): CHEMLAB_L6_EXTRA = comma-separated .py files named l6_lab<N>*.py, imported
    as labtasks modules while lab N is switched on (their relative imports work as in labtasks/)."""
    import os
    files = [f for f in (os.environ.get('CHEMLAB_L6_EXTRA') or '').split(',') if f.strip()]
    if not files:
        return []
    import importlib.util
    import sys
    from pathlib import Path
    from . import level6 as L6
    out = []
    for f in files:
        p = Path(f.strip())
        if L6.module_lab(p.stem) is None or L6.module_lab(p.stem) != L6.active_lab():
            continue
        if (Path(__file__).resolve().parent / (p.stem + '.py')).exists():
            print('labtasks: L6 extra %s skipped: labtasks/%s.py exists (rename the draft)' % (p, p.stem), file=sys.stderr)
            continue
        name = '%s.%s' % (__name__, p.stem)
        mod = sys.modules.get(name)
        if mod is None:
            try:
                spec = importlib.util.spec_from_file_location(name, str(p))
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
            except Exception as exc:                                        # noqa: BLE001
                sys.modules.pop(name, None)
                print('labtasks: skipped L6 extra %s (%s: %s)' % (p, type(exc).__name__, exc), file=sys.stderr)
                continue
        out += [t for t in getattr(mod, 'TASKS', []) if t.get('level') == L6.LEVEL and L6.lab_of_id(t.get('id')) == L6.module_lab(p.stem)]
    return out


def task_module(name):
    """True for a task module name l<N>_*; a level-6 module l6_* only while its lab's inventory is switched on (level6.py)."""
    if not (len(name) > 2 and name[0] == 'l' and name[1].isdigit() and '_' in name):
        return False
    if name.startswith('l6_'):
        from . import level6 as L6
        n = L6.module_lab(name)
        return n is not None and n == L6.active_lab()
    return True


def find(task_id):
    for t in all_tasks():
        if t['id'] == task_id:
            return t
    from . import level6 as L6
    n = L6.lab_of_id(task_id)
    if n is not None and L6.active_lab() != n:
        raise KeyError(L6.switch_message(task_id, n))
    raise KeyError(task_id)

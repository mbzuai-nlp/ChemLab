"""Find a world task by id, wherever it comes from.

Sources, in this order:
1. the TASKS of every labtasks module (``chemlab.labtasks.all_tasks()``: the L1 test items, L2/L3, the fixed L4 seeds, L5);
2. a module hook: a labtasks module may define ``resolve(task_id)`` returning a task dict or None (generators that name their
   variants their own way use this);
3. the L1 pool (``l1_single.pool()``: every L1 item, training and held-out items included);
4. seeded template variants: an id ``l<N>[suffix]_<template>_s<seed>`` (e.g. l4_identify_solid_s12345, l2g_b01_tare_beaker_s42)
   of a module with ``make(template, seed)`` - modules with ``TEMPLATES`` first (the L4 workflows), then any other ``make``
   (the L2/L3 generators).  The id ``make`` returns must equal the asked id, so a template name that is a prefix of another
   cannot be confused.
"""
import importlib
import pkgutil
import re

_cache = {}
VARIANT_RE = re.compile(r'^(?P<pre>l\d+[a-z]*)_(?P<tpl>.+)_s(?P<seed>\d+)$')


def labtask_modules():
    """The labtasks modules l<N>_*.py (imported; a module that fails to import is skipped, as all_tasks() does)."""
    if 'mods' not in _cache:
        from .. import additions, labtasks as pkg
        mods, own = [], additions.task_modules()                             # own: chemlab/additions.py, after the library's
        for m in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: (m.name in own, m.name)):
            if pkg.task_module(m.name):                                     # level-6 modules only with their lab switched on
                try:
                    mods.append(importlib.import_module('%s.%s' % (pkg.__name__, m.name)))
                except Exception:                                           # noqa: BLE001 - one broken module must not hide the rest
                    continue
        _cache['mods'] = mods
    return _cache['mods']


def registered():
    """{id: task} of the TASKS of every labtasks module."""
    if 'reg' not in _cache:
        from ..labtasks import all_tasks
        _cache['reg'] = {t['id']: t for t in all_tasks()}
    return _cache['reg']


def l1_pool():
    if 'l1' not in _cache:
        try:
            from ..labtasks import l1_single
            _cache['l1'] = {t['id']: t for t in l1_single.pool()}
        except Exception:                                                   # noqa: BLE001
            _cache['l1'] = {}
    return _cache['l1']


def template_modules():
    """Modules with seeded templates: [(module, level prefix 'l<N>', template names)]."""
    out = []
    for mod in labtask_modules():
        tpl = getattr(mod, 'TEMPLATES', None)
        if isinstance(tpl, dict) and callable(getattr(mod, 'make', None)):
            out.append((mod, mod.__name__.rsplit('.', 1)[1].split('_', 1)[0], sorted(tpl)))
    return out


def resolve(task_id, drop_heldout=True):
    """The task dict of ``task_id`` (raises KeyError).  Training and dev variants (``..._s<seed>``, seed >= 100) come without the
    held-out instruments (held-out classes and makers of rl/data/splits.json) that stand unused in their template's lab
    (labtasks/lab_filter.drop_instruments); KeptForTests (a ValueError) when the task needs one of them.  ``drop_heldout=False``
    gives the template's lab as it is."""
    t = _resolve(task_id)
    m = VARIANT_RE.match(task_id)
    if drop_heldout and m and int(m.group('seed')) >= 100:
        from .registry import heldout_instruments
        from ..labtasks.lab_filter import drop_instruments
        try:
            t = drop_instruments(t, heldout_instruments())
        except ValueError as exc:
            fixed = sorted(i for i, x in registered().items() if x.get('template') and x.get('template') == t.get('template') and x['level'] == t['level'])
            raise KeptForTests('%s: this kind of task is kept for the tests, because it needs an instrument that no training task uses (%s).%s' % (
                task_id, ', '.join(sorted(set(heldout_instruments()) & set(t['instruments']))),
                '\nfix: take a fixed one: %s' % ', '.join(fixed) if fixed else '')) from exc
    return t


class KeptForTests(ValueError):
    """A practice variant of a template that cannot do without a held-out instrument."""


def _resolve(task_id):
    t = registered().get(task_id)
    if t is not None:
        return t
    for mod in labtask_modules():
        hook = getattr(mod, 'resolve', None)
        if callable(hook):
            try:
                t = hook(task_id)
            except Exception:                                               # noqa: BLE001
                t = None
            if t is not None:
                return t
    t = l1_pool().get(task_id)
    if t is not None:
        return t
    try:                                                                    # the sensory-ladder panel tasks (labtasks/panel_ladder.py)
        from ..labtasks import panel_ladder
        t = panel_ladder.find(task_id)
        if t is not None:
            return t
    except (KeyError, LookupError, ImportError):
        pass
    m = VARIANT_RE.match(task_id)
    if m:
        head = task_id.rsplit('_s', 1)[0]
        for mod, pre, names in template_modules():
            if pre != m.group('pre'):
                continue
            for n in names:                                                 # the id a template gives its variants, minus _s<seed>
                if n == m.group('tpl') or variant_prefix(mod, n) == head:
                    t = mod.make(n, int(m.group('seed')))
                    if t.get('id') == task_id:
                        return layout_rewrites(mod, t)
        for mod in labtask_modules():                                       # other generators with make(name, seed), e.g. l2_gen
            if not callable(getattr(mod, 'make', None)) or isinstance(getattr(mod, 'TEMPLATES', None), dict):
                continue
            try:
                t = mod.make(m.group('tpl'), int(m.group('seed')))
            except Exception:                                               # noqa: BLE001 - not this module's template
                continue
            if isinstance(t, dict) and t.get('id') == task_id:
                return t
        if re.match(r'^l[23]g$', m.group('pre')):                          # the L2/L3 generators of labtasks/gen
            try:
                from ..labtasks import gen as G
                t = G.make(m.group('tpl'), int(m.group('seed')))
                if t.get('id') == task_id:
                    return t
            except Exception:                                               # noqa: BLE001
                pass
    raise KeyError('unknown task id %r (not registered, not in the L1 pool, not a template variant l<N>_<template>_s<seed>)' % task_id)


def layout_rewrites(mod, t):
    """a seeded L4 variant's gold gets the rewrites the module and labtasks.all_tasks() apply to the fixed TASKS (built by the
    same ``make``): the NMR tube rack (l4_workflows, EB_NMR_RACK), the Quantos head containers (head_box), the stations' tube racks
    (tube_rack) and, with an L6 inventory on, the working bottles.  Without them a variant's gold set a G30 vial on a hood pad where
    the fixed gold sets it into the hood's tube rack (the check asks for the rack), and opened the NMR tubes outside the hood."""
    import os
    if mod.__name__.endswith('.l4_workflows') and os.environ.get('EB_NMR_RACK', '1') == '1':
        from ..labtasks import nmr_rack_gold as NRG
        t['gold'] = NRG.rewrite(t.get('gold'))
    from ..labtasks import head_box, tube_rack
    head_box.rewrite_task(t)
    tube_rack.rewrite_task(t)
    if os.environ.get('CHEMLAB_INVENTORY') and t.get('level', 0) < 6:
        from ..labtasks.working_bottle import heavy_records, rewrite_task as wb_rewrite
        wb_rewrite(t, heavy_records())
    return t


def variant_prefix(mod, template):
    """The id of template's variants without the _s<seed> tail (a module may name them its own way, e.g. l4_rotavap_concentrate)."""
    key = ('prefix', mod.__name__, template)
    if key not in _cache:
        try:
            _cache[key] = str(mod.make(template, 1000).get('id', '')).rsplit('_s', 1)[0]
        except Exception:                                                   # noqa: BLE001
            _cache[key] = None
    return _cache[key]


def variant_id(level_prefix, template, seed):
    return '%s_%s_s%d' % (level_prefix, template, int(seed))

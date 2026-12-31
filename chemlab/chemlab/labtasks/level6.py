"""Level 6 (L6): whole-lab tasks in the five L6 lab worlds.

An L6 task is a day of real lab work in ONE of the five L6
labs, on that lab's own inventory (chemlab/lab_inventory.py, ``CHEMLAB_INVENTORY``): material crosses the room, the agent finds the
lab's stock, and the lab must be left as a lab (waste logged, stock back, gas off).  Scoring is that of L4 and L5
(milestones + progress with needs, method gates, safety tiers, rl/reward staged profile).

Where L6 tasks live and when they are listed
* A lab's tasks are in ``labtasks/l6_lab<N>.py`` (N = 1..5; a helper module ``l6_lab<N>_<name>.py`` is allowed).  Task ids start
  with ``l6_lab<N>_``.  The module defines ``TASKS = [level6.task(...), ...]``.
* The modules are imported only while lab N's inventory is switched on (``CHEMLAB_INVENTORY`` names an inventory whose ``lab`` is
  lab N's id, LABS below).  With the switch off nothing of L6 is imported or listed, so L1-L5 (task list, golds, registry) stay
  byte-identical, and the training registry (built with the switch off) can never hold an L6 task.
* ``python -m chemlab.labtasks run l6_lab<N>_... --gold`` sets the switch to lab N's inventory itself when it is unset
  (``ensure_switch``), and refuses with a clear message when it names another lab.

How a module declares a task ::

    from . import level6 as L6
    from .level6_readers import R          # shared readers (milestones, gates, housekeeping)

    TASKS = [L6.task(
        'l6_lab1_acetanilide_campaign', lab=1, difficulty='D1', kind='acetanilide campaign: synthesis -> recrystallisation -> ...',
        instruments=['radleys_mya4', 'mt_xpr204e', ...], distractors=['genevac_mivac2'],
        world=my_world,                     # fn(lab): task-only set-up (the lab's records are already there; bind with C.add)
        instruction=TEXT, gold=GOLD_BASH, time_budget_s=8 * 3600,
        milestones=[
            L6.M('crude charged', 1, 'material', lambda c: ..., needs=()),
            L6.M('reaction heated', 1, 'I', lambda c: ...),               # needs default: the milestone just before
            ...
            L6.M('stock back, capped', 0.5, 'housekeeping', R.stock_back(), at='end', needs=['yield reported']),
        ],
        gates=[L6.Gate('acids opened at working sash', lambda c: ..., on='crude charged')],
        checks=None,                        # optional fn(c): extra checks (c.add ...), e.g. report format
        score=None)]                        # optional fn(c) -> [0, 1]; default: the milestone progress phi

* ``read`` of a milestone is fn(c) -> v (bool or float in [0, 1]) or (v, detail) or (v, met, detail); ``c`` is the checker's
  Check (c.lab.backend.world is the world).  Readers read the world's truth only (journal, robot log, bridge notes, request log,
  evaluator views, the inventory file), never the report - except score parts that compare the report with evidence.
* ``kind``: material, instrument, measurement, gas, waste, housekeeping (or M / I / Q / G / W / H; 'W/H' counts as waste).
* ``at``: 'use' (journal readers, the moment that mattered) or 'end' (final state: housekeeping).  The 'end' milestones weigh at most
  15 % of the total (END_CAP) and each must name its needs explicitly (the main result it builds on), so tidying without the work
  earns nothing.  A task over the cap is refused at build time unless ``over_cap_reason`` says why (written into task['l6']).
* Gates: ``L6.Gate(name, read, on='<milestone>')`` -> ``c.add(name, ok, detail, gate=on)`` (due once that milestone is reached;
  ``on=True``: due once the episode gained score), kappa = 0.3 per failed due gate (rl/reward.py).

What the generated task dict holds (compile/tasks/common.run_task and rl/episode.Episode run it as any world task)
* level 6, lab config = the task's instruments + distractors on the default inventory name (so the lab inventory applies),
  check / milestones / score from the specs, ``lab`` (lab id), ``lab_n``, ``inventory`` (path), and ``l6`` = the spec as data
  (difficulty, stages, per-milestone kind / at / weight, gates, distractors, end share, deviations, gold_ref).
* check(c): one check per milestone ('milestone: <name>', ok = reached with its needs), one per gate ('gate: <name>', gated), 'no
  safety events' (the task's expected_events left out), 'L6 readers ran' when a reader raised, then the task's own checks.  So
  passed = every milestone reached, every gate ok, no safety event.
* score(c): the task's score, else phi (the progress).  milestones(c): the milestone rows (compile/tasks/common.milestone).
* gold_doors: 'own' (default for level 6): the gold opens and shuts the storage doors itself (robot open-door / close-door), so
  run_task does not add the door steps of labtasks/doors.lab_gold; 'rewrite': the gold is written without doors and gets them
  added as the L4/L5 lab versions do (requests lab2_doors_gold_managed / lab4_doors_rewrite_l6_gold).

Run one gold (CPU only; the switch is set for you)::

    cd chemlab && python -m chemlab.labtasks run l6_lab1_acetanilide_campaign --gold --out DIR
    -> DIR/check.json: passed, checks, score, progress, milestones (name, w, v, met, open, credit), requests, refused, sim_time_s
    """
import json
import os
import re
import sys
from pathlib import Path

from . import common as C

ROOT = Path(os.environ.get('CHEMLAB_L6_ROOT') or Path(__file__).resolve().parents[2] / 'configs' / 'l6')
# lab number -> (lab id = the inventory's "lab" field, inventory path under ROOT).  Lab 2's chemlab files stay in lab2v4 (made from
# the lab2v7 layout).
LABS = {1: ('l6_lab1v2', 'lab1v2/inventory_lab1v2.json'),
        2: ('l6_lab2', 'lab2v4/inventory_lab2.json'),
        3: ('l6_lab3', 'lab3/inventory_lab3.json'),
        4: ('l6_lab4', 'lab4/inventory_lab4.json'),
        5: ('l6_lab5', 'lab5/inventory_lab5.json')}
LEVEL = 6
ID_RE = re.compile(r'^l6_lab([1-9])_')
MODULE_RE = re.compile(r'^l6_lab([1-9])(?:_|$)')
KINDS = ('material', 'instrument', 'measurement', 'gas', 'waste', 'housekeeping')
KIND_ABBR = {'M': 'material', 'I': 'instrument', 'Q': 'measurement', 'G': 'gas', 'W': 'waste', 'H': 'housekeeping'}
END_CAP = 0.15
DIFFICULTIES = ('D1', 'D2', 'D3')


class SwitchError(RuntimeError):
    """An L6 task asked for while another lab's inventory is switched on."""


# ------------------------------------------------------------------ labs and the switch
def inventory_of(n):
    return ROOT / LABS[int(n)][1]


def lab_id_of(n):
    return LABS[int(n)][0]


def lab_of_id(task_id):
    """Lab number of an L6 task id (``l6_lab<N>_...``), else None."""
    m = ID_RE.match(str(task_id or ''))
    return int(m.group(1)) if m and int(m.group(1)) in LABS else None


def module_lab(name):
    """Lab number of a labtasks module name ``l6_lab<N>[_...]``, else None (not an L6 module)."""
    m = MODULE_RE.match(name)
    return int(m.group(1)) if m else None


def is_l6_module(name):
    return name.startswith('l6_')


_lab_cache = {}


def active_lab():
    """Lab number of the switched-on inventory (its "lab" field), None when the switch is off or the lab is not an L6 lab."""
    p = os.environ.get('CHEMLAB_INVENTORY')
    if not p:
        return None
    try:
        key = (str(Path(p).resolve()), Path(p).stat().st_mtime)
    except OSError:
        return None
    if key not in _lab_cache:
        try:
            lab = json.loads(Path(p).read_text(encoding='utf-8')).get('lab')
        except (OSError, ValueError):
            lab = None
        _lab_cache[key] = next((n for n, (lid, _) in LABS.items() if lid == lab), None)
    return _lab_cache[key]


def switch_message(task_id, n):
    cur = os.environ.get('CHEMLAB_INVENTORY')
    return ('%s is a level-6 task of lab %d (%s): it runs only with that lab inventory switched on, CHEMLAB_INVENTORY=%s; %s'
            % (task_id, n, lab_id_of(n), inventory_of(n),
               'the switch is off (python -m chemlab.labtasks show, run and session start set it for you)' if not cur
               else 'CHEMLAB_INVENTORY is %s (lab %s)' % (cur, active_lab())))


def ensure_switch(task_id, log=None, env=None):
    """Before anything of the world is imported: an L6 task id with the switch off sets CHEMLAB_INVENTORY to its lab's inventory
    (returns the path set); with the switch on another lab: SwitchError.  Not an L6 id, or the switch already on its lab: None.
    ``env``: the environment of a program about to be started is set instead of our own."""
    env = os.environ if env is None else env
    n = lab_of_id(task_id)
    if n is None:
        return None
    if not env.get('CHEMLAB_INVENTORY'):
        p = str(inventory_of(n))
        if not Path(p).is_file():
            raise SwitchError('%s: lab %d inventory %s is missing' % (task_id, n, p))
        env['CHEMLAB_INVENTORY'] = p
        if log is not None:
            log('level 6: CHEMLAB_INVENTORY set to lab %d (%s): %s' % (n, lab_id_of(n), p))
        return p
    if active_lab() != n:
        raise SwitchError(switch_message(task_id, n))
    return None


# ------------------------------------------------------------------ the spec
class M:
    """One milestone spec (design 2.4): name, weight, kind, reader fn(c), needs (None = the one just before; () = none), at."""

    def __init__(self, name, w, kind, read, needs=None, at='use', confirm=None, stage=None, note=None):
        k = KIND_ABBR.get(str(kind).split('/')[0].strip(), str(kind).split('/')[0].strip())
        if k not in KINDS:
            raise ValueError('milestone %r: kind %r is not one of %s' % (name, kind, ', '.join(KINDS)))
        if at not in ('use', 'end'):
            raise ValueError("milestone %r: at must be 'use' or 'end'" % name)
        if not callable(read):
            raise ValueError('milestone %r: read must be a function of the checker c' % name)
        if not (isinstance(w, (int, float)) and w > 0):
            raise ValueError('milestone %r: weight must be > 0' % name)
        self.name, self.w, self.kind, self.read, self.at = str(name), float(w), k, read, at
        self.needs = None if needs is None else [str(n) for n in needs]
        self.confirm, self.stage, self.note = confirm, stage, note

    def meta(self):
        return {'name': self.name, 'w': self.w, 'kind': self.kind, 'at': self.at, 'needs': self.needs, 'stage': self.stage,
                'confirm': self.confirm, 'note': self.note}


class Gate:
    """A method gate: read fn(c) -> ok or (ok, detail); on = the milestone it is due with (True: once score was gained)."""

    def __init__(self, name, read, on, note=None):
        if not callable(read):
            raise ValueError('gate %r: read must be a function of the checker c' % name)
        self.name, self.read, self.on, self.note = str(name), read, on, note

    def meta(self):
        return {'name': self.name, 'on': self.on, 'note': self.note}


def _unpack(r):
    """(v, met or None, detail) of a reader's return value."""
    if isinstance(r, tuple):
        if len(r) == 3:
            return r[0], r[1], str(r[2])
        if len(r) == 2:
            return r[0], None, str(r[1])
        if len(r) == 1:
            return r[0], None, ''
    if isinstance(r, dict) and 'v' in r:
        return r['v'], r.get('met'), str(r.get('detail', ''))
    return r, None, ''


def evaluate(task, c):
    """Read every milestone and gate of an L6 task once per checker (cached on c): {'ms': [row], 'gates': [row], 'errors': [str]}.
    A reader that raises gives v = 0 (and an error)."""
    cache = c.__dict__.setdefault('_l6_eval', {})
    if task['id'] in cache:
        return cache[task['id']]
    spec = task['_l6_spec']
    out = {'ms': [], 'gates': [], 'errors': []}
    for m in spec['milestones']:
        try:
            v, met, det = _unpack(m.read(c))
        except Exception as exc:                                             # noqa: BLE001 - a broken reader fails its milestone
            v, met, det = 0.0, False, 'reader error %s: %s' % (type(exc).__name__, exc)
            out['errors'].append('%s: %s' % (m.name, det))
        out['ms'].append({'spec': m, 'v': v, 'met': met, 'detail': det})
    for g in spec['gates']:
        try:
            ok, _, det = _unpack(g.read(c))
        except Exception as exc:                                             # noqa: BLE001
            ok, det = False, 'reader error %s: %s' % (type(exc).__name__, exc)
            out['errors'].append('gate %s: %s' % (g.name, det))
        out['gates'].append({'spec': g, 'ok': bool(ok), 'detail': det})
    cache[task['id']] = out
    return out


def milestone_rows(task, c):
    ev = evaluate(task, c)
    return [C.milestone(r['spec'].name, r['spec'].w, r['v'], met=r['met'], needs=r['spec'].needs) for r in ev['ms']]


def _check(task, c):
    ev = evaluate(task, c)
    phi, rows = C.progress(milestone_rows(task, c))
    for r, row in zip(ev['ms'], rows):
        ok = row['met'] and row['open']
        det = r['detail'] or ('v %.3g' % row['v'])
        if row['met'] and not row['open']:
            det = 'reached, but a milestone it builds on is not: %s' % det
        c.add('milestone: %s' % r['spec'].name, ok, det)
    for g in ev['gates']:
        c.add('gate: %s' % g['spec'].name, g['ok'], g['detail'], gate=g['spec'].on)
    w = c.lab.backend.world
    from ..world import safety as SAFETY
    evs = SAFETY.counted(C.safety_events(w), task.get('expected_events') or ())
    c.add('no safety events', not evs, '; '.join('%s (%s)' % (e.get('rule') or e.get('kind'), s) for e, s in evs)[:300] or 'none')
    if ev['errors']:
        c.add('L6 readers ran', False, '; '.join(ev['errors'])[:300])
    if task['_l6_spec'].get('checks'):
        task['_l6_spec']['checks'](c)


def _score(task, c):
    if task['_l6_spec'].get('score'):
        return task['_l6_spec']['score'](c)
    return C.progress(milestone_rows(task, c))[0]


def validate_spec(task_id, milestones, gates, over_cap_reason=None):
    """(errors, warnings, end_share) of a spec (design 2.1 / 2.5): needs name earlier milestones; 'end' milestones name their needs
    and weigh <= END_CAP; gates name a milestone; 10-18 milestones (warning)."""
    errs, warns = [], []
    names = []
    for m in milestones:
        if m.name in names:
            errs.append('milestone %r twice' % m.name)
        for n in m.needs or []:
            if n not in names:
                errs.append('milestone %r needs %r, not an earlier milestone' % (m.name, n))
        if m.at == 'end' and not m.needs:
            errs.append("end-state milestone %r must name the result it needs (design 2.5)" % m.name)
        names.append(m.name)
    total = sum(m.w for m in milestones) or 1.0
    end = sum(m.w for m in milestones if m.at == 'end') / total
    if end > END_CAP + 1e-9:
        (warns if over_cap_reason else errs).append('end-state milestones weigh %.1f %% > %.0f %%%s' % (
            100 * end, 100 * END_CAP, (' (allowed: %s)' % over_cap_reason) if over_cap_reason else ''))
    for g in gates:
        if g.on is not True and g.on not in names:
            errs.append('gate %r is due with %r, not a milestone' % (g.name, g.on))
    if not 10 <= len(milestones) <= 18:
        warns.append('%d milestones (design: 10-18)' % len(milestones))
    return errs, warns, round(end, 4)


def task(task_id, *, lab, instruction, gold, world, instruments, milestones, time_budget_s, kind, distractors=(), gates=(),
         checks=None, score=None, difficulty='D1', stages=None, expected_events=(), world_cfg=None, over_cap_reason=None,
         deviations=None, gold_ref=None, notes=None, gold_doors='own', **extra):
    """An L6 task dict (module doc).  Raises ValueError on a spec error (needs, end cap, id / lab mismatch)."""
    n = int(lab)
    if n not in LABS:
        raise ValueError('%s: lab must be one of %s' % (task_id, sorted(LABS)))
    if lab_of_id(task_id) != n:
        raise ValueError('%s: an L6 task id starts with l6_lab%d_' % (task_id, n))
    if difficulty not in DIFFICULTIES:
        raise ValueError('%s: difficulty must be one of %s' % (task_id, DIFFICULTIES))
    milestones, gates = list(milestones), list(gates)
    errs, warns, end = validate_spec(task_id, milestones, gates, over_cap_reason)
    if errs:
        raise ValueError('%s: %s' % (task_id, '; '.join(errs)))
    insts = list(dict.fromkeys(list(instruments) + list(distractors)))
    wcfg = dict(world_cfg or {})

    def lab_config(insts=tuple(insts), wcfg=wcfg):
        return C.world_config(list(insts), world=dict(wcfg))
    t = dict(extra)
    t.update({
        'id': task_id, 'level': LEVEL, 'kind': kind, 'instruments': insts, 'lab_config': lab_config, 'world': world,
        'instruction': instruction, 'gold': gold, 'time_budget_s': float(time_budget_s), 'expected_events': list(expected_events),
        'lab': lab_id_of(n), 'lab_n': n, 'inventory': str(inventory_of(n)), 'gold_doors': gold_doors,
        'l6': {'difficulty': difficulty, 'stages': stages, 'instruments': list(instruments), 'distractors': list(distractors),
               'milestones': [m.meta() for m in milestones], 'gates': [g.meta() for g in gates], 'end_share': end,
               'warnings': warns, 'over_cap_reason': over_cap_reason, 'deviations': deviations or {}, 'gold_ref': gold_ref,
               'notes': notes},
        '_l6_spec': {'milestones': milestones, 'gates': gates, 'checks': checks, 'score': score}})
    t['check'] = lambda c, t=t: _check(t, c)
    t['milestones'] = lambda c, t=t: milestone_rows(t, c)
    t['score'] = lambda c, t=t: _score(t, c)
    return t


def kinds_of(task_dict):
    """{milestone name: kind} of an L6 task (for the per-kind metrics)."""
    return {m['name']: m['kind'] for m in (task_dict.get('l6') or {}).get('milestones') or []}


def l6_tasks():
    """The L6 tasks listed now (the switched-on lab's), from all_tasks()."""
    from . import all_tasks
    return [t for t in all_tasks() if t.get('level') == LEVEL]


def _log_err(msg):
    print(msg, file=sys.stderr)

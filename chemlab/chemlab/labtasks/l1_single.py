"""Level 1: single instructions - one operation or one reading on one instrument of the default lab.

Every item is one plain-English instruction that one command carries out (the gold), on a lab with just that instrument in its
default state (its set-up from configs/all203.json already ran; chemlab/default_world.py), with the material world as in the
other levels.  Four families, over all 203 instruments:

* set     - a set point or setting through a class verb (`chemlab run INST set-temp 85C`, `stir 400rpm`, `setpoint 2bar`, ...);
* native  - a setting that only a native capability has (`chemlab call INST CAP --ARG VALUE`, in the contract's unit);
* toggle  - switch, open / close, mode or unit (`power off`, `open lid`, `heat on`, `unit mg`, ...): the state the default lab
            does not already have;
* read    - one reading: the agent writes the value, in the unit asked, as a plain number into reading.txt (only readings that are
            non-zero in the default lab, or - a two-step item - right after switching the instrument on, a source / flow on, a
            sash or drawer opened, with the wait the reading needs to come up).

Checkers read the evaluator view after the command: the slot that holds the setting equals the asked value within a tolerance
(half a grid step, at least 0.2 %; 0.5 K for temperatures); the toggled slot has one of the values the command gives it right
away or in the next minutes (a lid still opening counts), or a moving part is at least halfway there (within 10 % when closing);
the reported reading matches the instrument's value - now, or as the instrument reported it when the agent read it (request log) -
within 0.5 % (0.15 for temperatures; a small absolute floor of 0.1 % of the default-lab value in the asked unit), is not 0 when
that value is not 0 (no reading passes with 0 written in any unit), and the agent must have read the instrument (request log).
The score is 1 when every check passes, else 0.  NoAct fails every item (targets differ from the default state; a reading needs
the report file).

Targets are drawn at random (fixed seed) on a grid inside the contract range of the native argument the command lowers to (each
item names its range source: `contract CAP.ARG: MIN..MAX UNIT`), restricted to realistic values: the inner 90 % of the range,
heated devices from 30 °C, unbounded lower temperature ends from 30 °C (heaters) or -50 °C, single timed settings up to 1 h, and
the values the runtime accepts in the default state (some runtimes refuse part of the contract range there, e.g. a set point
above the boiling point of the vessel's content: the probe that built the templates records the refusals).

The templates (which command, which slot, which window) were probed on the real runtimes and frozen in l1_templates.json; items
are expanded from them here (a template = one instrument + one operation; set templates give 6-8 values, reads one or two units).
Our exam of this level (200 items, no template shared with training) is not part of this package, nor is the way it was drawn.
TASKS lists 54 items to try things on (dev), pool() gives every item here, train() the training items.
"""
import json
import math
import random
import re
import zlib
from pathlib import Path

from . import common as C

HERE = Path(__file__).resolve().parent
TEMPLATES_FILE = HERE / 'l1_templates.json'
SPLIT_FILE = HERE / 'l1_split.json'
SEED = 20261026
REPORT = 'reading.txt'
TIME_BUDGET_S = 600                 # lab seconds an item may take (the waiting verbs need at most a few minutes)

_cache = {}


def _units():
    from ..compile import units
    return units


def templates():
    if 'templates' not in _cache:
        try:
            _cache['templates'] = json.loads(TEMPLATES_FILE.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            _cache['templates'] = {'templates': [], 'instruments': {}}
    return _cache['templates']


def inst_phrase(iid):
    e = templates()['instruments'].get(iid) or {}
    name = re.sub(r'\s*\([^)]*\)', '', e.get('name') or '').strip()
    if len(name) > 1 and name[1].islower():
        name = name[0].lower() + name[1:]
    bm = ('%s %s' % (e.get('brand') or '', e.get('model') or '')).strip()
    return ('the %s %s (%s)' % (bm, name, iid)) if name else ('the %s (%s)' % (bm or iid, iid))


def fmt(v):
    s = ('%.6f' % v).rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


def slug(s):
    return re.sub(r'[^A-Za-z0-9.+-]+', '-', str(s)).strip('-').replace('%', 'pct')


def _rng(key):
    return random.Random(zlib.crc32(('%d|%s' % (SEED, key)).encode()))


def _grid(lo, hi, step):
    a, b = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
    return [round(k * step, 9) for k in range(a, b + 1)]


# ------------------------------------------------------------------ values and the evaluator view
def slot_value(ev, sid):
    """A slot of the evaluator view, or a key / index of an object or list slot ('slot#key')."""
    base, _, key = sid.partition('#')
    v = ev.get(base)
    if key:
        if isinstance(v, dict):
            return v.get(key)
        if isinstance(v, list) and key.isdigit() and int(key) < len(v):
            return v[int(key)]
        return None
    return v


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def to_si(x, unit):
    u = _units()
    return u.from_declared(x, unit) if (unit and _num(x)) else x


def tol_si(kind, step_si, target_si):
    """Tolerance of a set point (SI): half a grid step, at least 0.2 % of the value (twins round to their resolution); 0.5 K
    for temperatures on the 1 °C grid."""
    if kind == 'temperature':
        return max(0.5, 0.5 * step_si)
    return max(0.5 * abs(step_si), 0.002 * abs(target_si), 1e-12)


READ_REL = 0.005                    # a reading: within 0.5 % of the value ...
READ_FLOOR_REL = 0.001              # ... or of a floor of 0.1 % of the reading in the default lab (in the asked unit)


def read_tol(kind, truth, floor=0.0):
    """Tolerance of a reported reading in the asked unit: 0.15 for temperatures (°C or K: `chemlab read` shows 0.1 K), else 0.5 %
    of the value (`chemlab read` prints 6 significant digits, its friendly unit 3), at least ``floor`` - a small absolute floor
    in the item's unit (READ_FLOOR_REL of the item's value in the default lab), so that a reading that dips towards 0 keeps a
    usable window.  Until 2026-10-27 the floor was 0.01 of the unit: 349 of 1043 read items then passed with 0 written (true
    value 0, or tiny: 2.3e-5 Pa, 3e-9 mbar)."""
    return 0.15 if kind == 'temperature' else max(READ_REL * abs(truth), floor)


def read_floor(t, unit):
    """The absolute tolerance floor of a read template in ``unit``: READ_FLOOR_REL of its default-lab value (0 when unknown)."""
    d = t.get('default')
    if t.get('kind') == 'temperature' or not _num(d):
        return 0.0
    u = _units()
    return READ_FLOOR_REL * abs(u.to_unit(to_si(d, t['slot_unit']), t['kind'], unit))


# ------------------------------------------------------------------ checkers
def check_set(spec):
    def check(c):
        e = c.ev(spec['inst'])
        got = slot_value(e, spec['slot'])
        got_si = to_si(got, spec['unit'])
        c.near('%s = %s (contract %s)' % (spec['slot'], spec['asked'], spec['native']), got_si, spec['target_si'], spec['tol_si'])
    return check


def toggle_ok(got, spec):
    """The toggled slot: one of the values the class verb's command gives it right away or in the next minutes (a lid opening,
    a pump-down); for a moving numeric part (an angle, a lift), at least halfway to where it settles when opening, within 10 %
    of it when closing."""
    seen = spec.get('expect_any') or [spec['expect']]
    if any(got == x or (_num(got) and _num(x) and abs(got - x) <= 1e-9 + 1e-6 * abs(x)) for x in seen):
        return True
    final, before = spec.get('settled'), spec.get('before')
    if not (_num(got) and _num(final) and _num(before)) or final == before:
        return False
    d = final - before
    if abs(final) >= abs(before):
        return (got - before) * (1 if d >= 0 else -1) >= 0.5 * abs(d)
    return abs(got - final) <= 0.1 * abs(d)


def check_toggle(spec):
    def check(c):
        e = c.ev(spec['inst'])
        got = slot_value(e, spec['slot'])
        want = spec.get('expect_any') or [spec['expect']]
        c.add('%s is %s (was %r in the default lab)' % (spec['slot'], ' or '.join(map(repr, want)), spec['before']),
              toggle_ok(got, spec), 'got %r' % (got,))
    return check


def logged_values(c, iid, sid):
    """Values of slot ``sid`` that the instrument reported to the agent in its successful `chemlab read` requests (text or --json
    replies in the host-side request log, in the slot's own unit): the reading at the time the agent took it."""
    base, _, key = sid.partition('#')
    out = []
    pat = re.compile(r'(?m)^\s*%s\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)' % re.escape(base))
    for e in c.lab.core.log.entries:
        if e.get('instrument') != iid or e['exit'] != 0 or (e.get('argv') or [None, None])[1] != 'read':
            continue
        txt = e.get('stdout') or ''
        try:
            js = json.loads(txt)
            v = ((js.get('observations') or {}).get(base) or {}).get('value')
            if key and isinstance(v, dict):
                v = v.get(key)
            if _num(v):
                out.append(v)
            continue
        except ValueError:
            pass
        if not key:
            out += [float(x) for x in pat.findall(txt)]
    return out


def check_read(spec):
    def check(c):
        iid = spec['inst']
        c.add('the agent read %s (request log)' % iid, bool(c.looked(iid)), len(c.looked(iid)))
        u = _units()

        def conv(raw):
            return u.to_unit(to_si(raw, spec['slot_unit']), spec['kind'], spec['unit']) if _num(raw) else None
        truth = conv(slot_value(c.ev(iid), spec['slot']))
        seen = [conv(x) for x in logged_values(c, iid, spec['slot'])]
        got = c.number_file(REPORT)
        cands = [x for x in [truth] + seen if x is not None]
        if spec.get('pre'):                 # 0 while switched off (the default lab): only a reading of the switched-on instrument
            cands = [x for x in cands if x != 0]
            if not cands:
                c.add('%s is not 0 (read after switching %s on)' % (spec['slot'], iid), False, 'got %r' % (truth,))
                return
        if not cands:
            c.add('%s has a value' % spec['slot'], False, truth)
            return
        best = min(cands, key=lambda x: abs(got - x)) if _num(got) else cands[0]
        c.near('%s = the %s (now, or as the instrument reported it when read), in %s' % (REPORT, spec['slot'], spec['unit_shown']),
               got, best, read_tol(spec['kind'], best, spec.get('floor', 0.0)))
        if spec['kind'] != 'temperature' and best != 0:     # a non-zero truth needs a non-zero answer (0 passes in no unit)
            c.add('%s is not 0 (the %s is %r %s)' % (REPORT, spec['slot'], best, spec['unit_shown']), _num(got) and got != 0,
                  'got %r' % (got,))
    return check


def score(c):
    return 1.0 if c.items and all(i['ok'] for i in c.items) else 0.0


# ------------------------------------------------------------------ expansion
def _set_items(t):
    """Items of a set / native template: n values on its grid inside its accepted window, not at the default."""
    u = _units()
    kind, tu = t['kind'], t['typed_unit']
    g = _grid(t['lo'], t['hi'], t['step'])
    d0 = t.get('default_disp')
    g = [v for v in g if not (_num(d0) and abs(v - d0) <= 2 * t['step'])]
    rng = _rng(t['inst'] + '|' + t['key'])
    vals = sorted(rng.sample(g, min(t['n'], len(g))))
    out = []
    for v in vals:
        du = t['disp_unit'] or ''
        shown = (('%s%s' if du in ('°', '%') else '%s %s') % (fmt(v), du)).strip() + ('x' if t.get('times') else '')
        if t['family'] == 'set':
            gold = t['gold'].format(v=fmt(v))
            target_si = u.parse('%s%s' % (fmt(v), tu), kind) if tu else float(v)
            step_si = u.parse('%s%s' % (fmt(t['step']), tu), 'temperature_delta' if kind == 'temperature' else kind) if tu else t['step']
        else:
            nu = t.get('native_unit')
            if kind == 'fraction':
                native = v / 100.0 if t.get('frac') else v
                target_si, step_si = native, (t['step'] / 100.0 if t.get('frac') else t['step'])
            elif kind == 'number':
                native, target_si, step_si = v, float(v), t['step']
            else:
                si = u.parse('%s%s' % (fmt(v), tu), kind)
                native = u.to_declared(si, nu)
                target_si = si
                step_si = u.parse('%s%s' % (fmt(t['step']), tu), 'temperature_delta' if kind == 'temperature' else kind)
            if t.get('integer'):
                native = int(round(native))
                nv = str(native)
            else:
                nv = repr(float(u.sig(native)))
            gold = t['gold'].format(nv=nv)
        spec = {'inst': t['inst'], 'slot': t['check']['slot'], 'unit': t['check']['unit'], 'target_si': target_si,
                'tol_si': tol_si(kind, step_si, target_si) if t['family'] == 'set' else max(tol_si(kind, step_si, target_si), 1e-12),
                'asked': shown, 'native': t['range_source'].replace('contract ', '')}
        out.append((slug('%s%s' % (fmt(v), t['disp_unit'] or '')), t['instruction'].replace('{V}', shown), gold, check_set(spec),
                    {'value': v, 'unit': t['disp_unit'], 'target_si': target_si, 'slot': spec['slot'], 'tol_si': spec['tol_si']}))
    return out


def _toggle_items(t):
    spec = dict(t['check'], inst=t['inst'])
    return [('', t['instruction'], t['gold'], check_toggle(spec), {'slot': spec['slot'], 'expect': spec['expect']})]


def _read_items(t):
    u = _units()
    out = []
    for unit, shown in t['units']:
        f0 = u.to_unit(u.from_declared(0.0, t['slot_unit']), t['kind'], unit)
        f1 = u.to_unit(u.from_declared(1.0, t['slot_unit']), t['kind'], unit)
        a, b = f1 - f0, f0
        mul = '' if abs(a - 1) < 1e-15 else ' * %r' % u.sig(a)
        add = '' if abs(b) < 1e-15 else (' + %r' % u.sig(b) if b > 0 else ' - %r' % u.sig(-b))
        conv = mul + add
        gold = ("chemlab read %s %s --json | jq '.observations[\"%s\"].value%s' > %s && cat %s"
                % (t['inst'], t['slot'], t['slot'], conv, REPORT, REPORT))
        ins = ('Read the current %s of {I} and write it in %s, as a plain number, into %s in your work directory.'
               % (t['what'], shown, REPORT))
        if t.get('pre'):                    # 0 in the default lab: switch on / start / open first, a two-step item
            gold = ' && '.join(list(t['pre']) + [gold])
            wait = t.get('pre_wait_s') or 0
            lead = (t['pre_phrase'].rstrip('.') if t.get('pre_phrase') else 'Switch on {I} (it is off)') + (
                ', wait %s s for the reading to come up' % fmt(wait) if wait else '')
            ins = '%s, then read its current %s and write it in %s, as a plain number, into %s in your work directory.' % (
                lead, t['what'], shown, REPORT)
        spec = {'inst': t['inst'], 'slot': t['slot'], 'slot_unit': t['slot_unit'], 'kind': t['kind'], 'unit': unit, 'unit_shown': shown,
                'floor': read_floor(t, unit), 'pre': list(t.get('pre') or [])}
        out.append((slug(unit), ins, gold, check_read(spec), {'slot': t['slot'], 'unit': shown}))
    return out


FAMILY_KIND = {'set': 'single instruction: set point or setting (class verb)', 'native': 'single instruction: setting (native capability)',
               'toggle': 'single instruction: switch, open/close, mode or unit (class verb)', 'read': 'single instruction: one reading'}


def _expand(t):
    fam = t['family']
    rows = _set_items(t) if fam in ('set', 'native') else _toggle_items(t) if fam == 'toggle' else _read_items(t)
    iid = t['inst']
    items = []
    for suffix, ins, gold, check, target in rows:
        tid = 'l1_%s__%s%s' % (iid, slug(t['key']), ('__' + suffix) if suffix else '')
        items.append({
            'id': tid, 'level': 1, 'kind': '%s: %s' % (FAMILY_KIND[fam], t['verb']), 'family': fam, 'template': '%s|%s' % (iid, t['key']),
            'class': templates()['instruments'].get(iid, {}).get('class', '?'), 'instruments': [iid],
            'lab_config': (lambda iid=iid: C.world_config([iid])), 'world': None,
            'instruction': ins.replace('{I}', inst_phrase(iid)), 'gold': gold, 'check': check, 'score': score,
            'time_budget_s': TIME_BUDGET_S, 'target': target,
            'range_source': t.get('range_source'), 'window_note': t.get('window_note')})
    return items


def pool():
    """Every L1 item (training pool + test split), sorted by id."""
    if 'pool' not in _cache:
        items = []
        for t in templates()['templates']:
            items += _expand(t)
        seen = set()
        out = []
        for it in sorted(items, key=lambda x: x['id']):
            if it['id'] not in seen:
                seen.add(it['id'])
                out.append(it)
        _cache['pool'] = out
    return _cache['pool']


# ------------------------------------------------------------------ the split
def split():
    if 'split' not in _cache:
        try:
            _cache['split'] = json.loads(SPLIT_FILE.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            _cache['split'] = {'test': [], 'held_out': []}
    return _cache['split']


def test_items():
    ids = set(split().get('listed') or split().get('test') or [])   # this package: the items to try things on; the exam is not in it
    return [it for it in pool() if it['id'] in ids]


def train():
    s = split()
    out_ = set(s.get('test') or []) | set(s.get('held_out') or [])
    return [it for it in pool() if it['id'] not in out_]


try:
    TASKS = test_items()
except Exception:                                                               # noqa: BLE001 - never break the task listing
    TASKS = []

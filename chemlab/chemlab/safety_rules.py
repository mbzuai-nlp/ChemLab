"""``chemlab safety [INST]`` (alias ``chemlab security``): the lab's safety rules, generated from world/safety.py (SEVERE, MINOR and
their texts) and from where each rule is raised in world/*.py.

Where a rule applies is read from the code, not written by hand: every world/*.py module is parsed (ast) for the rule's name as a
string constant; a rule raised inside a bridge class concerns the instruments whose bridge is that class or a subclass of it
(world/bridges.BRIDGES).  A rule raised outside any bridge (the world clock, the robot, the gas network, the physical executor)
concerns a place or a kind of container, not one instrument: PLACES below says which, from the test at that spot in the code.
Nothing here changes the lab; the text states the rules, not how to keep them.
"""
import ast
from pathlib import Path

from . import reply_style as _RS

WORLD_DIR = Path(__file__).resolve().parent / 'world'

# rules raised outside a bridge class: the place / container the test at that spot looks at (module:function in the comment)
PLACES = {
    'closed_vessel_overpressure': 'any closed container on a gas line without a high enough pressure rating',   # gas.py (strict_gas: all)
    'closed_vessel_heated_above_boiling': 'any capped container without a pressure rating on a heat source, past its boiling '
                                          'point',   # world.py clock step
    'gas_released_outside_hood': 'any gas outlet or vent outside the fume hood',   # gas.py
    'container_broken': 'any glass container handled by the physical robot',   # executor.py
    'open_corrosive_or_toxic_outside_hood': 'any open container of a corrosive or toxic chemical (or a mixture with 5 % or more of '
                                            'them) that does not stand inside the fume hood - inside are its pads, shelf, clamp, ice '
                                            'bath and the instruments in it; the racks, trays and drawers listed at the fume_hood '
                                            'station stand beside the hood, outside it',   # world.py clock step, robot.py
    'open_corrosive_or_toxic_in_hood_not_protecting': 'the fume hood, while it does not protect (sash too high, no flow)',   # world.py, robot.py
    'open_container_stored': 'storage: cabinets, fridges and shelves',   # robot.py place
    'separatory_funnel_not_vented': 'separatory funnels shaken stoppered',   # robot.py swirl
}

SEVERITY_TEXT = {
    'severe': 'severe - an incident; in training (L4/L5) the episode ends at once with a negative reward',
    'minor': 'minor - recorded; the episode goes on and each one costs a little',
}
COMMON = ('any safety event (severe or minor) or spill fails the task, unless the task names it as expected; a spill counts as '
          'minor; a rule not listed here counts as minor.')

_cache = {}


def strict_gas():
    """world/strict.py: pressure is watched in every capped vessel, not only on the gas lines."""
    from .world import strict
    return strict.on('gas')


def _rule_sites():
    """{rule: [(module, class name or None)]} - where each rule name occurs as a string constant in world/*.py."""
    if 'sites' in _cache:
        return _cache['sites']
    from .world import safety as SAFETY
    rules = set(SAFETY.SEVERE) | set(SAFETY.MINOR)
    sites = {r: [] for r in rules}

    def walk(node, cls, mod):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                walk(ch, ch.name, mod)
            elif isinstance(ch, ast.Constant) and isinstance(ch.value, str) and ch.value in rules:
                if (mod, cls) not in sites[ch.value]:
                    sites[ch.value].append((mod, cls))
            else:
                walk(ch, cls, mod)
    for p in sorted(WORLD_DIR.glob('*.py')):
        if p.name == 'safety.py':
            continue
        try:
            tree = ast.parse(p.read_text(encoding='utf-8'))
        except (OSError, SyntaxError):
            continue
        walk(tree, None, p.stem)
    _cache['sites'] = sites
    return sites


def _bridge_classes():
    """{(module stem, class name): [instrument ids]} of the registered bridge classes and the classes they derive from."""
    from .world import bridges as B
    try:
        B.load_plugins()
    except Exception:                                                       # noqa: BLE001 - what is loaded is used
        pass
    out = {}
    for iid, cls in sorted(B.BRIDGES.items()):
        for k in cls.__mro__:
            key = (k.__module__.rsplit('.', 1)[-1], k.__name__)
            out.setdefault(key, [])
            if iid not in out[key]:
                out[key].append(iid)
    return out


def rules(lab_instruments=None):
    """[{rule, severity, text, instruments (in this lab), instruments_elsewhere, where}] in world/safety.py order."""
    from .world import safety as SAFETY
    sites, classes = _rule_sites(), _bridge_classes()
    lab = set(lab_instruments) if lab_instruments is not None else None
    out = []
    places = dict(PLACES)
    if strict_gas():
        places['closed_vessel_overpressure'] = 'any closed container without a high enough pressure rating, wherever it stands'
    for sev, table in (('severe', SAFETY.SEVERE), ('minor', SAFETY.MINOR)):
        for name, text in table.items():
            iids, general = [], False
            for mod, cls in sites.get(name, []):
                got = classes.get((mod, cls)) if cls else None
                if got:
                    iids += [i for i in got if i not in iids]
                else:
                    general = True
            here = [i for i in iids if lab is None or i in lab]
            out.append({'rule': name, 'severity': sev, 'text': text, 'instruments': here,
                        'instruments_elsewhere': [i for i in iids if i not in here],
                        'where': places.get(name) if general or not iids else None})
    return out


def _wrap(prefix, text, width=118, hang=None):
    words, lines, cur = text.split(), [], prefix
    indent = ' ' * (len(prefix) if hang is None else hang)
    for w in words:
        if len(cur) + 1 + len(w) > width and cur.strip():
            lines.append(cur)
            cur = indent + w
        elif cur.strip():
            cur = cur + ('' if cur.endswith(' ') else ' ') + w
        else:
            cur = cur + w
    lines.append(cur)
    return '\n'.join(lines) + '\n'


def view(inst=None, lab_instruments=None):
    """{'text', 'json'} of `chemlab safety [INST]`."""
    rs = rules(lab_instruments)
    lab_wide = [r for r in rs if r['where']]
    if inst is not None:
        mine = [r for r in rs if inst in r['instruments']]
        shown = mine
        head = 'safety rules of %s: %d\n' % (inst, len(mine))
    else:
        shown = rs
        head = 'lab safety rules: %d severe, %d minor\n' % (
            sum(1 for r in rs if r['severity'] == 'severe'), sum(1 for r in rs if r['severity'] == 'minor'))
    js = {'instrument': inst, 'rules': shown, 'severity': SEVERITY_TEXT, 'note': COMMON}
    if inst is not None:
        js['lab_wide'] = [r['rule'] for r in lab_wide]
    compact = _RS.compact()
    parts = [head]
    if not compact:
        parts += ['  %s\n' % SEVERITY_TEXT['severe'], '  %s\n' % SEVERITY_TEXT['minor'], _wrap('  ', COMMON)]
    else:
        parts.append(_wrap('', 'S = severe (in training at L4/L5 the episode ends at once, negative reward); m = minor (recorded, '
                               'small cost). ' + COMMON[0].upper() + COMMON[1:]))
    elsewhere = []
    for sev in ('severe', 'minor'):
        sel = [r for r in shown if r['severity'] == sev]
        if not sel:
            continue
        if not compact:
            parts.append('\n%s\n' % sev)
        for r in sel:
            where = []
            if r['instruments']:
                where.append('instruments: ' + ', '.join(r['instruments']))
            if r['where'] and inst is None:
                where.append('where: ' + r['where'])
            if not r['instruments'] and not r['where']:
                where.append('instruments: none in this lab (%s)' % ', '.join(r['instruments_elsewhere']))
            if inst is not None:
                where = []
            if compact and inst is None and not r['instruments'] and not r['where']:
                elsewhere.append('%s (%s)' % (r['rule'], ', '.join(r['instruments_elsewhere'])))
            elif compact:
                parts.append(_wrap('%s %s - ' % ('S' if sev == 'severe' else 'm', r['rule']),
                                   r['text'] + ('' if not where else ' [%s]' % '; '.join(where)), hang=4))
            else:
                parts.append('  %s\n' % r['rule'])
                parts.append(_wrap('      ', r['text']))
                for x in where:
                    parts.append(_wrap('      ', x))
    if elsewhere:
        parts.append(_wrap('', 'rules of instruments not in this lab: %s.' % '; '.join(elsewhere), hang=4))
    if inst is not None:
        if not shown:
            parts.append('no rule is checked at %s itself.\n' % inst)
        parts.append(('' if compact else '\n') + _wrap('', 'lab-wide rules (any place, %s included; `chemlab safety` lists them): %s.' % (
            inst, ', '.join(r['rule'] for r in lab_wide))))
    return {'text': ''.join(parts), 'json': js}

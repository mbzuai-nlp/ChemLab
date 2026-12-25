"""Lab-mode golds: a stock bottle the arm cannot lift stays in its cabinet; a person fills a small working bottle from it (
world/robot_limits.py: the Franka's 2.27 kg net payload; world/bridges_person_refill.py: the person's step).

Only while a lab inventory is switched on (labtasks/__init__.all_tasks applies it then); with the switch off no gold changes.

The rewrite: in a gold, the block that fetches a heavy stock bottle W to the bench, opens it, draws from it with the pipette and takes
it back -

    r robot goto storage
    r robot pick W
    r robot goto bench
    r robot place bench_clamp:C1        (any place line)
    r robot uncap W...
    pipette --from W --to T --volume X ...
    r robot recap W
    r robot pick W
    r robot goto storage
    r robot place HOME

- becomes: the robot takes a clean working bottle WB (a 100 mL DURAN GL 45 of the day's glassware, labware.duran_gl45_100ml_clear,
DWK 21801245) from the glassware cabinet, sets it down at a free position of W's place, a person fills it from W with what the block
draws plus 10 mL (at most 90 mL in the 100 mL bottle), and the robot carries WB where W went: the block's own pipetting then draws from
WB.  WB goes back to that free cabinet position, capped (the lab's working bottle of that solvent).

A stock bottle is "heavy" when its record (lab inventory) weighs more than the net payload: catalog empty mass + cap + contents.
"""
import re

from ..world.robot_limits import NET_PAYLOAD_KG

WB_TYPE = 'labware.duran_gl45_100ml_clear'
WB_IDS = ['bottle_100ml_%d' % i for i in range(1, 5)]        # layout.GLASSWARE: the day's four 100 mL DURAN bottles
MARGIN_ML, WB_MAX_ML = 10.0, 90.0
VAR_RE = re.compile(r'^([A-Z][A-Z0-9_]*)=(\S+)\s*$', re.M)


def heavy_records():
    """{record id: (place, position, kg)} of the switched-on lab's records heavier than the net payload."""
    from .. import inventory as INV
    from .. import lab_inventory as LI
    from ..world.world import amount_kg
    if not LI.active():
        return {}
    types = (INV._catalog() or {}).get('types') or {}
    out = {}
    for r in LI.load().get('containers') or []:
        t = types.get(r.get('type')) or {}
        if r.get('storage_class') == 'compressed_gas' or r.get('units') or r.get('count') or not t:
            continue
        try:
            kg = float(t.get('empty_mass_kg') or 0.0) + float(t.get('mass_cap_kg') or 0.0) + sum(
                amount_kg(it['substance'], it['amount']) for it in r.get('contents') or [] if it.get('amount'))
        except Exception:                                                   # noqa: BLE001 - no density: not judged
            continue
        loc = r.get('location') or {}
        if kg > NET_PAYLOAD_KG and loc.get('place'):
            out[r['id']] = (loc['place'], loc.get('position'), round(kg, 3))
    return out


def _free_positions(place, gold):
    from .. import lab_inventory as LI
    inv = LI.load()
    p = next((x for x in inv.get('places') or [] if x['id'] == place), None)
    used = {(r.get('location') or {}).get('position') for r in inv.get('containers') or [] if (r.get('location') or {}).get('place') == place}
    # the last free positions first: the first free ones are where task worlds put their own bottles (e.g. a feed at S2-04)
    return [q for q in reversed((p or {}).get('positions') or []) if q not in used and '%s:%s' % (place, q) not in gold]


def _ml(v):
    m = re.match(r'^([0-9.]+)\s*(mL|ml|L|uL|µL)$', v)
    if not m:
        return None
    x = float(m.group(1))
    return x * {'mL': 1.0, 'ml': 1.0, 'L': 1000.0, 'uL': 1e-3, 'µL': 1e-3}[m.group(2)]


def _drawn_ml(body, w):
    """mL the block's pipetting draws from w (for-loops over a literal list count each pass)."""
    total, mult = 0.0, [1]
    for ln in body:
        s = ln.strip()
        m = re.match(r'^for \w+ in (.+); do$', s)
        if m:
            mult.append(mult[-1] * len(m.group(1).split()))
            continue
        if s == 'done':
            mult.pop() if len(mult) > 1 else None
            continue
        m = re.search(r'robot pipette --from (\S+) --to \S+ --volume (\S+)', s)
        if m and m.group(1) == w:
            v = _ml(m.group(2))
            if v is None:
                return None
            total += v * mult[-1]
    return total


def rewrite(gold, heavy=None):
    """The gold with each heavy-stock block rewritten (module doc); unchanged when it has none.  Returns (gold, notes)."""
    if not gold:
        return gold, []
    heavy = heavy_records() if heavy is None else heavy
    if not heavy:
        return gold, []
    lines = gold.split('\n')
    notes = []
    i = 0
    while i < len(lines):
        m = re.match(r'^r robot pick (\S+)\s*$', lines[i])
        w = m.group(1) if m else None
        if w not in heavy or i < 1 or lines[i - 1].strip() != 'r robot goto storage':
            i += 1
            continue
        # the block's end: 'r robot pick W' again, then goto storage + place HOME
        j = next((k for k in range(i + 1, min(len(lines), i + 80)) if re.match(r'^r robot pick %s\s*$' % re.escape(w), lines[k])), None)
        nxt = [k for k in range(j + 1, min(len(lines), j + 8)) if lines[k].strip() and not lines[k].lstrip().startswith('#')][:2] \
            if j is not None else []
        if len(nxt) < 2 or lines[nxt[0]].strip() != 'r robot goto storage' or not lines[nxt[1]].startswith('r robot place '):
            notes.append('%s: block of %s not followed (left as is)' % (i, w))
            i += 1
            continue
        end = nxt[1]
        body = lines[i + 1:j]
        if not any(re.search(r'robot pipette --from %s ' % re.escape(w), x) for x in body) or \
                any(re.search(r'robot (pour|pick)\b', x) and w in x for x in body):
            notes.append('%s: %s is used other than by pipetting (left as is)' % (i, w))
            i += 1
            continue
        ml = _drawn_ml(body, w)
        place = heavy[w][0]
        free = _free_positions(place, '\n'.join(lines))
        wb = next((b for b in WB_IDS if not re.search(r'\b%s\b' % b, '\n'.join(lines))), None)
        if ml is None or not free or wb is None or ml + MARGIN_ML > WB_MAX_ML + 1e-9 and ml > WB_MAX_ML:
            notes.append('%s: %s needs %s mL, free %s, bottle %s (left as is)' % (i, w, ml, free[:1], wb))
            i += 1
            continue
        fill = min(WB_MAX_ML, ml + MARGIN_ML)
        at = '%s:%s' % (place, free[0])
        new = ['# (11-26, labtasks/working_bottle.py: %s, %.2f kg, is over the arm\'s 2.27 kg net payload: it stays at %s:%s; a person '
               'fills the working bottle %s with %g mL from it there)' % (w, heavy[w][2], place, heavy[w][1], wb, fill),
               'r robot pick %s' % wb, 'r robot place %s' % at, 'r robot person-refill %s --from %s --volume %gmL' % (wb, w, fill),
               'r robot pick %s' % wb]
        body2 = [re.sub(r'\b%s\b' % re.escape(w), wb, x) for x in body]
        tail = ['r robot pick %s' % wb, 'r robot goto storage', 'r robot place %s' % at]
        lines = lines[:i] + new + body2 + tail + lines[end + 1:]
        notes.append('%s: %s -> working bottle %s (%g mL) at %s' % (i, w, wb, fill, at))
        i += len(new) + len(body2) + len(tail)
    return '\n'.join(lines), notes


def rewrite_task(task, heavy=None):
    """In place (idempotent): the task's gold rewritten for the switched-on lab; task['working_bottle_notes'] says what changed."""
    if task.get('_working_bottle_done'):
        return task
    g, notes = rewrite(task.get('gold'), heavy)
    if notes:
        task['gold'] = g
        task['working_bottle_notes'] = notes
    task['_working_bottle_done'] = True
    return task

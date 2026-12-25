"""EB_TUBE_RACK=1, world/layout.py TUBE_RACK: the conical
50 mL tubes (labware.falcon_tube_50ml) and the Anton Paar G30 vials (labware.antonpaar_monowave_vial_g30), which do not stand on a flat pad,
stand in an SP Bel-Art No-Wire rack for 25-30 mm tubes (labware.belart_nowire_rack_30mm) at each working station instead of on its pads.
A tube a task world puts on <pad>:<Pk> starts in that station's rack at the mapped position; a gold that sets one of these tubes down on a
pad sets it into the rack instead.  Golds pick by literal id or by shell variable / function argument, so the rewrite puts a small shell
helper (_tube_rack) in front of the gold and passes it the picked item and the pad position: it answers the rack position for a tube and
the pad position for anything else (evaluated when the gold runs).  Applied once (idempotent)."""
import os
import re

from ..world import layout as L

ON = bool(getattr(L, 'TUBE_RACK', False))
TYPES = ('labware.falcon_tube_50ml', 'labware.antonpaar_monowave_vial_g30')
TUBE_IDS = ('crude_tube_1', 'crude_tube_2', 'qtube50_1', 'stock_tube', 'tube_50ml_1', 'tube_50ml_2', 'tube_50ml_5', 'g30_1')
"""The ids these two types have in the 391 L4/L5 task worlds (each id is one of these types wherever it occurs; layout-3 census 11-07)."""
PAD_RACK = dict(getattr(L, 'TUBE_RACK_OF_PAD', {}))
PAD_POS = list(getattr(L, 'TUBE_RACK_PAD_ORDER', []))
RACK_POS = list(getattr(L, 'TUBE_RACK_POSITIONS', []))
_PAD = re.compile(r'^(\w+_pad):(\w+)$')
_PICK = re.compile(r'^\s*r robot pick (\S+)')
_PLACE = re.compile(r'^(\s*r robot place )(\w+_pad):(\w+)(\b.*)$')
HELPER = '_tube_rack'


def rack_of(pad, pos):
    """(rack place, rack position) for a pad position, or None."""
    if not ON or pad not in PAD_RACK or pos not in PAD_POS:
        return None
    return PAD_RACK[pad], RACK_POS[PAD_POS.index(pos)]


# part A batch 1, world/layout.py TUBE_RACK20: the 15 mL conical tubes and the 12 mL quartz vessels
# in the Nalgene Unwire 20 mm rack of their station (pad P1-P6, R1, R2 -> the rack's robot holes in order).
TYPES20 = ('labware.falcon_tube_15ml', 'labware.metrohm_quartz_vessel_12ml')
PAD_RACK20 = dict(getattr(L, 'TUBE_RACK20_OF_PAD', {}))
RACK20_POS = list(getattr(L, 'TUBE_RACK20_POSITIONS', []))


def rack20_of(pad, pos):
    """(20 mm rack place, rack position) for a pad position, or None."""
    if pad not in PAD_RACK20 or pos not in PAD_POS or PAD_POS.index(pos) >= len(RACK20_POS):
        return None
    return PAD_RACK20[pad], RACK20_POS[PAD_POS.index(pos)]


def start_place(type_id, where_):
    if ON and type_id in TYPES and isinstance(where_, str):
        m = _PAD.match(where_)
        r = m and rack_of(m.group(1), m.group(2))
        if r:
            return '%s:%s' % r
    if type_id in TYPES20 and isinstance(where_, str):
        m = _PAD.match(where_)
        r = m and rack20_of(m.group(1), m.group(2))
        if r:
            return '%s:%s' % r
    return where_


def _helper():
    cases = ' '.join('%s:%s) echo %s:%s;;' % (p, q, *rack_of(p, q)) for p in PAD_RACK for q in PAD_POS)
    return ('%s() { case "$1" in %s) case "$2" in %s *) echo "$2";; esac;; *) echo "$2";; esac; }   '
            '# a 50 mL tube / G30 vial goes into the station\'s tube rack, not onto the pad' % (HELPER, '|'.join(TUBE_IDS), cases))


def rewrite(gold):
    if not ON or not gold or HELPER + '()' in gold or not any(t in gold for t in TUBE_IDS):
        return gold
    out, held, used = [], None, False
    for line in gold.split('\n'):
        m = _PICK.match(line)
        if m:
            held = m.group(1)
        m = _PLACE.match(line)
        if m and held and rack_of(m.group(2), m.group(3)):
            if held in TUBE_IDS:
                line = '%s%s:%s%s' % (m.group(1), *rack_of(m.group(2), m.group(3)), m.group(4))
            elif held.startswith('$'):
                line = '%s$(%s "%s" %s:%s)%s' % (m.group(1), HELPER, held, m.group(2), m.group(3), m.group(4))
                used = True
        out.append(line)
    if not used:
        return '\n'.join(out)
    lines = out
    k = next((i for i, l in enumerate(lines) if l.lstrip().startswith('r() ')), None)
    lines.insert(k + 1 if k is not None else 0, _helper())
    return '\n'.join(lines)


def rewrite_task(t):
    if ON and isinstance(t, dict) and t.get('gold'):
        t['gold'] = rewrite(t['gold'])
    return t


def place_for(pad):
    """The place a 50 mL tube / G30 vial stands at a pad's station (its rack with the flag on, else the pad itself)."""
    return PAD_RACK.get(pad, pad) if ON else pad


def words(pad, text):
    """'on the hood pad' -> 'in the hood's tube rack' with the flag on (instructions / check names of the tube tasks)."""
    if not ON or pad not in PAD_RACK:
        return text
    return 'in the %s tube rack' % {'hood_pad': "fume hood's", 'workup_pad': "work-up bench's", 'analysis_pad': "analysis bench's",
                                     'storage_pad': "storage bench's"}.get(pad, pad)


# part A batch 1, EB_D169_PARK_RACK, 0 = before: where the embodied golds' plug-ins set a held
# tube down to free the hand (instrument_premoves, the take-out shim of embodied_gold), a tube that does not stand on a flat pad goes into a
# free hole of its station's rack made for it, before any pad; a pad stays the fallback only when no such rack hole is free.
PARK_RACK = os.environ.get('EB_D169_PARK_RACK', '1') == '1'


def rack_types():
    """{rack place: (type ids it seats)} of the world's tube racks (flags of world/layout.py)."""
    out = {rk: TYPES for rk in PAD_RACK.values()} if ON else {}
    if ON and getattr(L, 'BENCH_TUBE_RACK', False):
        out['bench_tube_rack'] = TYPES
    for rk in PAD_RACK20.values():
        out[rk] = TYPES20
    return out


def rack_spots(w, cid, station):
    """['rack:position', ...] free holes of the station's racks that seat container ``cid`` (world places, in rack position order); []
    when the flag is off, the container stands by itself or no rack of the station is made for it."""
    c = w.containers.get(cid) if (PARK_RACK and cid) else None
    tid = getattr(c, 'type_id', None) if c is not None else None
    if not tid:
        return []
    out = []
    for rk, types in sorted(rack_types().items()):
        p = w.places.get(rk)
        if tid not in types or not p or p.get('station') != station:
            continue
        for pos in p.get('positions', []):
            if w.occupant({'place': rk, 'position': pos}) is None:
                out.append('%s:%s' % (rk, pos))
    return out


R20 = 'analysis_tube_rack_20mm'


def gold_rack20(gold, pairs):
    """part A batch 1: exact line edits of one gold for the analysis bench's 20 mm rack (world/layout.py
    TUBE_RACK20), each ``(old line, new line, count)``: a 15 mL tube / quartz vessel goes into the rack instead of onto a tray or pad position.
    The gold unchanged with the flag off."""
    if R20 not in PAD_RACK20.values():
        return gold
    for old, new, n in pairs:
        assert gold.count(old) == n, (old, gold.count(old), n)
        gold = gold.replace(old, new)
    return gold

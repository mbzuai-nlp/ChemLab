"""Gold snippets for refluxing a round-bottom flask in the Radleys Mya 4.  Not a task module.

The Mya 4 Reflux Head condenses only through a reflux tube on the flask (Radleys RR99918/1, glassware cabinet: reflux_tube_1 ...
reflux_tube_4), with the zone's reflux insert seated in the head and the coolant on (operating manual issue 16, p.35, p.58-61,
p.69; the world rule is chemlab/world/process_bridges.Mya4Bridge).  The tube goes on in the hood before the flask goes in; the
flask with its tube is angled into the zone with the zone's reflux insert pulled out; the insert is seated again for the reflux;
out again the same way; the tube comes off (unscrewed) before the flask is poured out, scraped or put on another instrument.

Each function returns bash lines in the golds' style (``r robot ...``, the golds define ``r``); the robot is at the fume hood
with an empty gripper before and after.  A pulled insert waits on the hood shelf (first free position); a tube taken off goes
back to the glassware cabinet.
"""


def fit_tube(flask, tube='reflux_tube_1', at='fume_hood'):
    """Fetch a reflux tube from the glassware cabinet and fit it on ``flask`` (standing at the station ``at``: the fume hood; the bench
    cork ring when the person carries the flask)."""
    return ('# a reflux tube (Radleys RR99918/1) on the flask: the Mya 4 Reflux Head condenses only through it (manual p.58-61)\n'
            'r robot goto storage\nr robot pick {t}\nr robot goto {a}\nr robot place {f}:top\n').format(t=tube, f=flask, a=at)


def load(flask, zone, park='hood_shelf'):
    """Flask (with its tube) into Mya 4 zone ``zone`` (3 or 4): reflux insert out, flask in (angled), insert seated (p.35, p.69)."""
    return ('r robot pick mya4_reflux_insert_{z}\nr robot place {p}\nr robot pick {f}\nr robot place radleys_mya4:zone_{z}\n'
            'r robot pick mya4_reflux_insert_{z}\nr robot place radleys_mya4:head_{z}\n').format(f=flask, z=zone, p=park)


def unload(flask, zone, home, park='hood_shelf'):
    """Flask (with its tube) out of zone ``zone`` to ``home`` (a cork ring, the ice bath ...); the insert seated again."""
    return ('r robot pick mya4_reflux_insert_{z}\nr robot place {p}\nr robot pick {f}\nr robot place {h}\n'
            'r robot pick mya4_reflux_insert_{z}\nr robot place radleys_mya4:head_{z}\n').format(f=flask, z=zone, h=home, p=park)


def unfit_tube(tube='reflux_tube_1'):
    """Unscrew the reflux tube from its flask (standing outside the Mya 4) and put it back in the glassware cabinet."""
    return ('# the reflux tube off (unscrewed, manual p.61) and back to the glassware cabinet\n'
            'r robot pick {t}\nr robot goto storage\nr robot place glassware_cabinet\nr robot goto fume_hood\n').format(t=tube)


# ================================================================================================ the set-up
# The Reflux Head (RR40402, 8.8 kg, bolted on) is more than the robot's 3 kg payload and a 50 / 100 mL flask does not pass through it.
#  tasks that put only vials / tubes into the Mya 4 run without the head (manual 6.7: a head is needed unless only vials or tubes are
#     used): world spec 'mya4_reflux_head': False.
#  tasks with flasks start with the flask, its reflux tube fitted, standing in its zone under the head (a person's set-up); every move
#     of a flask into or out of a zone is a person's step (world/bridges_mya4_person.py: `robot person-load` / `person-unload`), the
#     reflux insert stays seated (the person pulls and seats it).  Everything else the robot does as before.
# CHEMLAB_MYA4_PERSON=0: the tasks as before.
import os as _os
import re as _re

PERSON = _os.environ.get('CHEMLAB_MYA4_PERSON', '1') == '1'
PARK = 'hood_shelf'
_CMD = _re.compile(r'^(?P<ind>\s*)(?P<r>rq?) robot (?P<verb>\S+)(?: (?P<arg>\S+))?\s*$')
_VAR = _re.compile(r'^([A-Z][A-Z0-9_]*)=(\S+)\s*$')


def set_up(lab, flask, zone, tube=None):
    """World step (a person's set-up): FLASK with TUBE fitted into Mya 4 zone ZONE under the Reflux Head, its reflux insert seated."""
    w = lab.backend.world
    br = w.bridges['radleys_mya4']
    c = w.container(flask)
    if tube:
        w.container(tube).location = {'on': flask}
    slot = 'zone_%d' % int(zone)
    br._person = True
    try:
        br.check_place(c, slot)
    finally:
        br._person = False
    c.location = {'instrument': 'radleys_mya4', 'slot': slot}
    br.on_place(c, slot)


def _parse(gold):
    lines = gold.split('\n')
    var = {}
    for ln in lines:
        m = _VAR.match(ln)
        if m and m.group(1) not in var:
            var[m.group(1)] = m.group(2)
    return lines, var


def _res(tok, var):
    if tok is None:
        return None
    m = _re.match(r'^\$\{?([A-Z][A-Z0-9_]*)\}?(.*)$', tok)
    return (var.get(m.group(1), tok) + m.group(2)) if m else tok


def _cmd(ln):
    m = _CMD.match(ln)
    return (m.group('ind'), m.group('r'), m.group('verb'), m.group('arg')) if m else None


def zone_moves(gold):
    """{flask id: (gold token, zone, tube id or None)} for the round-bottom flasks the gold puts into a Mya 4 zone, and the set of the
    other containers it puts there (vials)."""
    lines, var = _parse(gold)
    flasks, others = {}, set()
    for i, ln in enumerate(lines[:-1]):
        a, b = _cmd(ln), _cmd(lines[i + 1])
        if a and b and a[2] == 'pick' and b[2] == 'place' and (b[3] or '').startswith('radleys_mya4:zone_'):
            cid = _res(a[3], var)
            if cid.startswith('rbf_'):
                flasks.setdefault(cid, (a[3], int(b[3].rsplit('_', 1)[1]), None))
            else:
                others.add(cid)
    for i, ln in enumerate(lines):
        a = _cmd(ln)
        if not (a and a[2] == 'pick' and (_res(a[3], var) or '').startswith('reflux_tube')):
            continue
        for ln2 in lines[i + 1:i + 4]:
            b = _cmd(ln2)
            if b and b[2] == 'place' and (b[3] or '').endswith(':top'):
                cid = _res(b[3][:-4], var)
                if cid in flasks and flasks[cid][2] is None:
                    flasks[cid] = (flasks[cid][0], flasks[cid][1], _res(a[3], var))
                break
    return flasks, others


def person_gold(gold, flasks, take_out_after=None, bench_wait=None):
    """The gold with every flask move into / out of a Mya 4 zone as a person's step and the flasks starting in their zones (module
    comment above).  flasks: zone_moves()[0].  bench_wait: {tube id: bench pads}: that tube's first wait is on the first free one
    of those bench pads instead of a hood pad."""
    lines, var = _parse(gold)
    fid = lambda tok: _res(tok, var)                                    # noqa: E731
    in_zone = {f for f in flasks}
    parked = set()
    # mya-2: where the tube waits while the flask is out (until it is fitted again before the person sets the flask back in): a hood pad
    # inside the hood, one tube per pad, not one the gold names before the flask first goes back in.  Not carried out of the hood (the
    # hood-sash set-down outside the hood is the syringe stand's base with its cork ring: the tube fell over there, Isaac my2_hf2c), not
    # the hood shelf (S1-S4 out of a level hand's reach in the scene: my2_hf2b S2 behind R1, my2_hf2d S4 'chain stops at level hover';
    # all 17 hood_shelf places in the Isaac run logs UNREACHABLE), not a cork ring (R1 / R2); P2 / P1 first (the pads most placed on).
    # The gold reads which pads are free when it sets the tube down (`robot look hood_pad --json`: the task's world may have put something
    # on one, e.g. l4_workup's aqueous waste on P6); a position it names itself later stays out of the choice.
    k = next((j for j, ln in enumerate(lines) if 'radleys_mya4:zone_' in ln), len(lines))
    named = set(_re.findall(r'hood_pad:(P\d+)', '\n'.join(lines[:k])))
    cands = [q for q in ('P2', 'P1', 'P4', 'P3', 'P6', 'P5') if q not in named]
    # not the pad straight in front of the cork ring the flask was just set in - the gold picks that flask next with the
    # level hand and its way in runs over that pad (P4 is 160 mm in front of R1 on the hand's line; with the
    # tube on P4, 'the level hand's way in to hood_pad:R1 passes reflux_tube_1'; planner: hand vs tube -64.6 mm)
    ring_front = {'hood_pad:R1': 'P4'}
    park_of = {}                                                        # tube -> its position while it waits (one tube per position)
    # a tube named in bench_wait waits on a free bench pad the first time it comes off.  Why:
    # crystallization_temperature's reflux_tube_2 comes off when the hood's front pads hold portion_a (P1), portion_b (P2) and reflux_tube_1
    # (P3) and P6 the waste bottle: the only free hood pad was P5 in the back row, behind portion_b, and the level hand's way there runs into
    # portion_a (-40.3 mm, 16 of 16 goals; backed-off spots: arm vs the sash glass -65 mm; top-down under the 0.457 m sash: no reach).  The tube is carried out to the bench, where its flask
    # goes next anyway (the tube is fitted there).
    bench_wait = dict(bench_wait or {})
    park_st = {}                                                        # tube -> the station it waits at
    out = []
    i, n = 0, len(lines)
    block = None                                                        # the reflux insert pulled out: (insert, the flask's zone)

    def take_out(ind, r, f, home):
        tok, _, tube = flasks[f]
        s = ['%s%s robot goto fume_hood' % (ind, r), '%s%s robot person-unload %s %s' % (ind, r, tok, home)]
        if tube and tube in bench_wait:
            v = 'TUBE_PAD%d' % (len(park_of) + 1)
            park_of[tube] = v
            park_st[tube] = 'bench'
            jq = ("[.slots[] | select(.holds == null) | .slot] as $f | ([%s] | map(select(. as $p | $f | index($p))) | .[0]) // \"\""
                  % ', '.join('"%s"' % q for q in bench_wait.pop(tube)))
            s += ["%s# the reflux tube waits on a free bench pad while the flask is out (no free hood pad the level hand reaches)" % ind,
                  '%s%s robot pick %s' % (ind, r, tube), '%s%s robot goto bench' % (ind, r),
                  "%s%s=$(chemlab robot look bench_pad --json | jq -r '%s')" % (ind, v, jq),
                  '%s%s robot place bench_pad${%s:+:$%s}' % (ind, r, v, v), '%s%s robot goto fume_hood' % (ind, r)]
            parked.add(tube)
        elif tube:
            v = 'TUBE_PAD%d' % (len(park_of) + 1)
            park_of[tube] = v
            park_st[tube] = 'fume_hood'
            jq = ("[.slots[] | select(.holds == null) | .slot] as $f | ([%s] | map(select(. as $p | $f | index($p))) | .[0]) // \"\""
                  % ', '.join('"%s"' % q for q in cands if q != ring_front.get(home)))
            s += ["%s# the reflux tube waits on a free hood pad while the flask is out" % ind,
                  "%s%s=$(chemlab robot look hood_pad --json | jq -r '%s')" % (ind, v, jq),
                  '%s%s robot pick %s' % (ind, r, tube), '%s%s robot place hood_pad${%s:+:$%s}' % (ind, r, v, v)]
            parked.add(tube)
        in_zone.discard(f)
        return s

    def next_place(j):
        for ln in lines[j:]:
            c = _cmd(ln)
            if c and c[2] == 'place':
                return c[3]
        raise ValueError('no place after line %d' % j)

    started = set()
    while i < n:
        ln = lines[i]
        a = _cmd(ln)
        b = _cmd(lines[i + 1]) if i + 1 < n else None
        c3 = _cmd(lines[i + 2]) if i + 2 < n else None
        c4 = _cmd(lines[i + 3]) if i + 3 < n else None
        if take_out_after and ln == take_out_after:
            out.append(ln)
            for f in sorted(flasks):
                if f in in_zone and f not in started:
                    ind = _re.match(r'^\s*', ln).group(0)
                    out += take_out(ind, 'r', f, flasks[f][3] if len(flasks[f]) > 3 else 'hood_pad:R1')
                    started.add(f)
            i += 1
            continue
        # the first fetch of a flask: (goto storage) pick F, goto fume_hood, place H -> it stands in its zone: out by a person
        if a and a[2] == 'goto' and a[3] == 'storage' and b and b[2] == 'pick' and fid(b[3]) in in_zone and fid(b[3]) not in started \
                and c3 and c3[2] == 'goto' and c3[3] == 'fume_hood' and c4 and c4[2] == 'place':
            f = fid(b[3]); started.add(f)
            out += take_out(a[0], a[1], f, c4[3]); i += 4
            continue
        if a and a[2] == 'pick' and fid(a[3]) in in_zone and fid(a[3]) not in started and b and b[2] == 'goto' and b[3] == 'fume_hood' \
                and c3 and c3[2] == 'place':
            f = fid(a[3]); started.add(f)
            out += take_out(a[0], a[1], f, c3[3]); i += 3
            continue
        # the tube fitted again from where it was parked: (goto storage) pick T, goto fume_hood, place F:top (or goto bench,
        # the flask in the bench cork ring - the parked tube is carried there from the hood)
        if a and a[2] == 'goto' and a[3] == 'storage' and b and b[2] == 'pick' and fid(b[3]) in parked and c3 and c3[2] == 'goto' \
                and c3[3] in ('fume_hood', 'bench') and c4 and c4[2] == 'place' and (c4[3] or '').endswith(':top'):
            parked.discard(fid(b[3]))
            park_of.pop(fid(b[3]), None)
            st = park_st.pop(fid(b[3]), 'fume_hood')                     # a tube that waited at the bench is fetched there
            out += ['%s%s robot goto %s' % (a[0], a[1], st), '%s%s robot pick %s' % (b[0], b[1], b[3])] + \
                ([lines[i + 2]] if c3[3] != st else []) + [lines[i + 3]]; i += 4
            continue
        # the zone's reflux insert pulled out (to a shelf): a person's step does that now - the block ends where the insert is seated again
        if a and a[2] == 'pick' and (a[3] or '').startswith('mya4_reflux_insert_') and b and b[2] == 'place' \
                and not (b[3] or '').startswith('radleys_mya4:head_') and block is None:
            block = [a[3], None]
            i += 2
            continue
        if block is not None and a and a[2] == 'pick' and a[3] == block[0] and b and b[2] == 'place' and (b[3] or '').startswith('radleys_mya4:head_'):
            if block[1] is not None and b[3] != 'radleys_mya4:head_%d' % block[1]:
                out[block[2]:block[2]] = [lines[i], lines[i + 1]]  # an insert from another bore goes back to its own: the robot, before the person
            block = None
            i += 2
            continue
        # a flask into a zone: a person's step
        if a and a[2] == 'pick' and b and b[2] == 'place' and (b[3] or '').startswith('radleys_mya4:zone_') and fid(a[3]) in flasks:
            out.append('%s%s robot person-load %s %s' % (a[0], a[1], a[3], b[3])); in_zone.add(fid(a[3])); i += 2
            continue
        # a flask out of its zone: a person's step (set down where the robot set it down; picked up there again when the robot carries on)
        if a and a[2] == 'pick' and fid(a[3]) in in_zone:
            f = fid(a[3])
            if block is not None and block[1] is None:
                block += [len(out)]
                block[1] = flasks[f][1]
            if b and b[2] == 'place':
                out.append('%s%s robot person-unload %s %s' % (a[0], a[1], a[3], b[3])); in_zone.discard(f); i += 2
                continue
            out.append('%s%s robot person-unload %s %s' % (a[0], a[1], a[3], next_place(i + 1))); in_zone.discard(f)
            out.append(ln); i += 1
            continue
        out.append(ln)
        i += 1
    if block is not None:
        raise ValueError('reflux insert block not closed: %s' % block)
    return '\n'.join(out)


def head_off(cfg):
    """(a) the lab config without the Reflux Head."""
    cfg = dict(cfg)
    cfg['world'] = dict(cfg.get('world') or {}, mya4_reflux_head=False)
    return cfg


def setup_task(t, take_out_after=None, home=None, bench_wait=None):
    """A task dict on this set-up: (a) vials only -> no Reflux Head; (b) flasks -> they start in their zones (with their reflux
    tubes), the gold moves them in and out by a person's step.  Unchanged when CHEMLAB_MYA4_PERSON=0 or the gold uses no Mya 4 zone."""
    if not PERSON:
        return t
    flasks, others = zone_moves(t.get('gold') or '')
    if not flasks and not others:
        return t
    t = dict(t)
    if not flasks:
        lc = t['lab_config']
        t['lab_config'] = lambda: head_off(lc())
        t['mya4_setup'] = 'a'
        return t
    if home:
        flasks = {f: v + (home,) for f, v in flasks.items()}
    t['gold'] = person_gold(t['gold'], flasks, take_out_after, bench_wait)
    w0 = t['world']
    fl = sorted(flasks.items(), key=lambda kv: kv[1][1])

    def world(lab):
        w0(lab)
        for f, (_, z, tube) in ((f, v[:3]) for f, v in fl):
            set_up(lab, f, z, tube)
    t['world'] = world
    t['instruction'] = t['instruction'] + ('\nSet-up: a person has set %s into the Radleys Mya 4 under its Reflux Head. The robot cannot set '
                                           'a flask into a zone or take it out (the head is bolted on); a person does: `chemlab robot '
                                           'person-load FLASK radleys_mya4:zone_N` (from a cork ring at the fume hood or on the bench) and `chemlab robot '
                                           'person-unload FLASK PLACE`.') % '; '.join(
        '%s%s in zone %d' % (f, (' with reflux tube %s fitted' % v[2]) if v[2] else '', v[1]) for f, v in fl)
    t['mya4_setup'] = 'b'
    return t

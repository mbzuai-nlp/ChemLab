"""Does the lab tell what an unknown consists of?  Only an analysis may: what a person reads on a vessel is what was written on it.

``probe``: mixtures without a label set into every slot of an instrument and poured into its own vessels, all it says then is read;
``probe_hands``: the same mixtures poured, pipetted and scraped by hand into a waste bottle and a vial, then everything looked at.
Both return the replies that name a substance of the mixture.  Used by test_unknowns.py; all instruments:

    cd chemlab/tests_world && python unknowns_probe.py                (every instrument of the default lab, long)
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# words that are no give-away on their own: they are in instrument notes, rule texts and in every listing
COMMON = {'water', 'air', 'argon', 'helium', 'nitrogen', 'oxygen', 'hydrogen', 'carbon_dioxide', 'iron', 'zinc', 'lead', 'gold', 'copper',
          'silver', 'tin', 'carbon', 'silica'}

# mixtures nobody knows: (name, {substance: mass share}, 'liquid' | 'solid')
STUFFS = (('organic liquid', {'methyl_benzoate': 0.6, 'benzoic_acid': 0.05, 'toluene': 0.35}, 'liquid'),
          ('chlorinated liquid', {'dichloromethane': 0.7, 'salicylic_acid': 0.05, 'hexane': 0.25}, 'liquid'),
          ('water solution', {'water': 0.93, 'caffeine': 0.01, 'sodium_chloride': 0.03, 'quinine_sulfate_dihydrate': 0.0001, 'ethanol': 0.03}, 'liquid'),
          ('acid', {'water': 0.8, 'nitric_acid': 0.15, 'copper_sulfate_pentahydrate': 0.05}, 'liquid'),
          ('polymer solution', {'polystyrene': 0.05, 'tetrahydrofuran': 0.95}, 'liquid'),
          ('organic powder', {'benzoic_acid': 0.7, 'acetanilide': 0.3}, 'solid'),
          ('inorganic powder', {'zinc_oxide': 0.6, 'copper': 0.2, 'sodium_chloride': 0.2}, 'solid'),
          ('polymer pellets', {'polyethylene_ld': 0.6, 'polystyrene': 0.4}, 'solid'))
# no give-away either: what an instrument says it takes, whatever stands in it
FIXED = ('one peroxide / azo initiator (aibn, cumene_hydroperoxide, di_tert_butyl_peroxide), neat or in toluene',
         '(e.g. methanol, ethanol, water, acetonitrile, toluene)')
PLAIN_VESSEL = 'labware.wheaton_scint_vial_20ml_986546'


def forms(sid, table=None):
    """The ways a reply can name substance sid."""
    if table is None:
        from chemlab.world import substances as S
        table = S.table()
    r = table.get(sid) or {}
    out = {sid, sid.replace('_', ' '), sid.replace('_', '-')}
    for k in ('name', 'cas'):
        v = r.get(k)
        if isinstance(v, str) and len(v) > 3:
            out.add(v)
            if k == 'cas':
                out.add('cas_' + v.replace('-', '_'))
    return {f.lower() for f in out if len(f) > 3}


def pattern(sids, table=None):
    """(regex, {form: sid}) for a set of substances."""
    m = {}
    for s in sorted(sids):
        for f in forms(s, table):
            m.setdefault(f, s)
    if not m:
        return None, {}
    return re.compile(r'(?<![A-Za-z0-9_-])(%s)(?![A-Za-z0-9_-])' % '|'.join(sorted(map(re.escape, m), key=len, reverse=True)), re.I), m


def amounts(shares, state, capacity_m3):
    """{sid: kg}: a vessel filled to 40 % with a liquid, or with a powder to 10 % (at most 1 g)."""
    from chemlab.world import substances as S
    v = sum(x / (S.density(s) or 1000.0) for s, x in shares.items())
    kg = (0.4 if state == 'liquid' else 0.1) * capacity_m3 / v
    if state == 'solid':
        kg = min(kg, 1e-3)
    return {s: x * kg for s, x in shares.items()}


def probe(lab, stuffs=None, iids=None, core=True):
    """What the instruments say about vessels nobody knows the contents of: each mixture in a vessel that fits, set into every slot of every
    instrument (its checks, its reply, all its readable state after that) and poured into the instrument's own vessels.
    -> ({'IID | SLOT | verb | substance': text}, number of texts read)."""
    from chemlab.world import substances as S
    from chemlab.world.world import WorldError
    w = lab.backend.world
    cat = w.catalog()
    table = S.table()
    stuffs = [(n, {s: x for s, x in m.items() if s in table}, st) for n, m, st in (stuffs or STUFFS)]
    hits, count, k, quiet = {}, [0], [0], set()

    def look(iid, slot, verb, text, names):
        count[0] += 1
        rx, m = pattern({s for s in names if s not in COMMON})
        text = text or ''
        for f in FIXED:
            text = text.replace(f, '')
        for x in rx.finditer(text) if rx else ():
            key = '%s | %s | %s | %s' % (iid, slot, verb, m[x.group(1).lower()])
            hits.setdefault(key, re.sub(r'\s+', ' ', text[max(0, x.start() - 110):x.end() + 60]))

    def ask(f, *a):
        try:
            r = f(*a)
        except WorldError as exc:
            return '%s %s' % (exc.message, exc.fix or ''), False
        except Exception as exc:                                        # noqa: BLE001 - a set-up the bridge never sees in a run
            return '', False
        return (r if isinstance(r, str) else ' '.join(map(str, r)) if isinstance(r, (list, tuple)) else ''), True

    def read_all(iid, slot, names):
        for q in (['chemlab', 'read', iid, '--json', '--full'], ['chemlab', 'robot', 'look', iid], ['chemlab', 'run', iid, 'status']):
            r = lab.core.handle(q, 'agent')
            verb = q[1]
            text = r.out + r.err
            if q[1] == 'read':
                rx, m = pattern({s for s in names if s not in COMMON})
                for x in rx.finditer(text):
                    ids = re.findall(r'"([a-z0-9_]+(?:\.[a-z0-9_]+)+)": \{', text[:x.start()])
                    hits.setdefault('%s | %s | read %s | %s' % (iid, slot, ids[-1] if ids else '?', m[x.group(1).lower()]),
                                    re.sub(r'\s+', ' ', text[max(0, x.start() - 110):x.end() + 60]))
                count[0] += 1
            else:
                look(iid, slot, verb, text, names)

    def vessel(tid, shares, state, cap):
        k[0] += 1
        t = w.type_info(tid)
        v = t.get('nominal_capacity_m3') or t.get('brim_capacity_m3') or 1e-5
        c = w.new_container('probe_%d' % k[0], tid, {'robot': True, 'from': None}, label='received sample, no label',
                            masses=amounts(shares, state, v), cap=cap)
        c.info['dissolved'] = {s for s in shares if state == 'liquid' and (table.get(s) or {}).get('phase') == 'solid'}
        return c

    for iid, b in list(w.bridges.items()):
        if iids is not None and iid not in iids:
            continue
        own = [c for c in w.containers.values() if c.location.get('instrument') == iid]
        if core:                                                        # what it says before anything of ours is in it is no secret
            n0 = set(hits)
            read_all(iid, '', set(table))
            quiet |= {(k.split(' | ')[2], k.split(' | ')[3]) for k in set(hits) - n0}
            for k_ in set(hits) - n0:
                del hits[k_]
        for slot, e in list((b.slots or {}).items()):
            fits = set((e or {}).get('fits') or ())
            types = [t for t, r in cat.items() if fits & ({r.get('family') or r.get('labware_class')} | set(r.get('fits') or ()))][:2] \
                if fits else [PLAIN_VESSEL]
            if re.search(r'_([3-9]|\d\d+)$', slot):                     # the third and later of a row of the same positions
                continue
            for tid in types:
                for name, shares, state in stuffs:
                    names = set(shares)
                    for cap in ('off', 'on'):
                        try:
                            c = vessel(tid, shares, state, cap)
                        except Exception:                               # noqa: BLE001 - the catalog type cannot be made alone
                            break
                        w.robot.holding = c.id
                        w.robot.station = w.station_of({'instrument': iid, 'slot': slot}) or w.robot.station
                        t, _ = ask(b.check_place, c, slot)
                        look(iid, slot, 'check_place', t, names)
                        c.location = {'instrument': iid, 'slot': slot}
                        w.robot.holding = None
                        t, _ = ask(b.on_place, c, slot)
                        look(iid, slot, 'on_place', t, names)
                        if cap == 'off' and core:
                            read_all(iid, slot, names)
                        ask(b.on_remove, c, slot)
                        w.containers.pop(c.id, None)
                        if not c.closure:
                            break
        for c in own:
            for name, shares, state in stuffs:
                names = set(shares)
                try:
                    src = vessel(PLAIN_VESSEL, shares, state, 'off')
                except Exception:                                       # noqa: BLE001
                    break
                w.robot.holding = src.id
                slot = c.location.get('slot')
                for f, a in ((b.check_fill, (c, slot)), (b.check_fill_from, (c, slot, src))):
                    look(iid, c.id, f.__name__, ask(f, *a)[0], names)
                before = dict(c.masses)
                try:
                    for s, kg in src.masses.items():
                        c.add(s, kg)
                except Exception:                                       # noqa: BLE001
                    pass
                look(iid, c.id, 'on_fill', ask(b.on_fill, c, slot)[0], names)
                if core:
                    read_all(iid, c.id, names)
                    text = lab.core.handle(['chemlab', 'robot', 'look', c.id], 'agent').out
                    look(iid, c.id, 'look at it', text.replace(str(c.label or 'no label'), ''), names)       # its label may name it
                w.robot.holding = None
                w.containers.pop(src.id, None)
                c.masses.clear()
                c.masses.update(before)
    return {q: t for q, t in hits.items() if (q.split(' | ')[2], q.split(' | ')[3]) not in quiet}, count[0]


def probe_hands(lab, stuffs=None):
    """A mixture nobody knows poured, pipetted and scraped into a waste bottle and a clean vial, then everything looked at.
    -> ({'command | substance': text}, number of replies)."""
    w = lab.backend.world
    r = w.robot
    hits, n = {}, 0
    waste = [c for c in w.containers.values() if c.info.get('waste')]
    pads = [p for p, e in w.places.items() if e.get('station') == 'fume_hood' and (not hasattr(w, 'in_hood') or w.in_hood({'place': p}))]
    free = [{'place': p, 'position': q} for p in pads for q in w.places[p]['positions'] if w.occupant({'place': p, 'position': q}) is None]
    if len(free) < 3:
        return {'(no free pad in the hood)': ''}, 0
    for name, shares, state in stuffs or STUFFS[:3] + STUFFS[5:7]:
        names = {s for s in shares if s not in COMMON}
        rx, m = pattern(names)
        labels = {}
        src = w.new_container('probe_src', PLAIN_VESSEL, dict(free[0]), label='received sample, no label',
                              masses=amounts(shares, state, 2e-5), cap='off')
        dst = w.new_container('probe_dst', PLAIN_VESSEL, dict(free[1]), label='clean, empty', cap='off')
        cans = [c for c in waste][:1] + [dst]
        homes = [(c, dict(c.location), c.cap) for c in cans]
        cans[0].location = dict(free[2]) if cans[0] is not dst else cans[0].location
        for c in cans:
            c.cap = 'off'
        for c in w.containers.values():
            labels[c.id] = str(c.label)
        known = ' '.join(labels.values()).lower()
        cmds = [['robot', 'goto', 'fume_hood']]
        for c in cans:
            if state == 'liquid':
                cmds += [['robot', 'pipette', '--from', 'probe_src', '--to', c.id, '--volume', '1mL'], ['robot', 'pick', 'probe_src'],
                         ['robot', 'pour', '--to', c.id, '--volume', '2mL'], ['robot', 'place', '%(place)s:%(position)s' % free[0]]]
            else:
                cmds += [['robot', 'scrape', '--from', 'probe_src', '--to', c.id, '--mass', '100mg']]
            cmds += [['robot', 'look', c.id], ['robot', 'swirl', c.id], ['robot', 'pour', '--to', 'no_such'], ['robot', 'look', c.id, '--json']]
        cmds += [['list', '--inventory'], ['list', '--inventory', '--json'], ['list', '--inventory', 'fume_hood', '--json'], ['robot', 'look', 'fume_hood'],
                 ['robot', 'look', 'probe_src'], ['robot', 'status', '--json'], ['log'], ['log', '--full']]
        for a in cmds:
            q = lab.core.handle(['chemlab'] + a, 'agent')
            n += 1
            text = q.out + q.err
            for l in set(labels.values()):                              # a bottle's own label may name it
                text = text.replace(l, '').replace(l[:80], '')
            for x in rx.finditer(text):
                if m[x.group(1).lower()] not in known:
                    hits.setdefault('%s | %s' % (' '.join(a), m[x.group(1).lower()]), re.sub(r'\s+', ' ', text[max(0, x.start() - 110):x.end() + 60]))
        for c, loc, cap in homes:
            c.location, c.cap = loc, cap
        for i in ('probe_src', 'probe_dst'):
            w.containers.pop(i, None)
        r.holding = None
    return hits, n


def main(group=12):
    """All instruments with a bridge into the material world, ``group`` in one lab."""
    import tempfile
    from chemlab.glab import GenericLab, single
    from chemlab.labbackend import load_config
    from chemlab.world import bridges as B
    B.load_plugins()
    ids, found = sorted(B.BRIDGES), {}
    for i in range(0, len(ids), group):
        cfg = single(ids[i:i + group], load_config())
        cfg['inventory'], cfg['world'] = 'inventory_default.json', {'seed': 3}
        lab = GenericLab(tempfile.mkdtemp(prefix='chemlab_unknowns_'), cfg, sandbox=False)
        try:
            hits, n = probe(lab)
        finally:
            lab.stop()
        found.update(hits)
        print('%d of %d instruments, %d replies, %d name a substance' % (min(i + group, len(ids)), len(ids), n, len(hits)), flush=True)
    for k, t in sorted(found.items()):
        print(k, '\n   ', t)
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main())

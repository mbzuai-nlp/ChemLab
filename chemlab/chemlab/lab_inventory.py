"""A per-lab inventory whose amounts are live in the material world (opt-in; L6 labs, first lab 2 on 2026-11-23).

Off by default: without CHEMLAB_INVENTORY every lab config keeps its own inventory (configs/inventory_default.json) and nothing here
runs.  With

    CHEMLAB_INVENTORY=<path to a chemlab-format inventory>       (e.g. configs/l6/lab2v4/inventory_lab2.json)
    CHEMLAB_INVENTORY_STATE=<path to a state file>               (optional: amounts carry over from run to run)

a lab config that names the default inventory gets this one instead (inventory.resolve).  No parallel bookkeeping: every record
with material contents becomes a ``ledger.Container`` (world._load_inventory, as the default inventory's records do), every gas
cylinder a ``gas.Cylinder`` of the gas network (gas._load_cylinders).  So what the robot verbs and the bridges take out of a record
(pipette, pour, scoop / dose, a bridge's gas draw) is taken out of its ledger, and the physics refuses what is not there
(robot.pipette NOT_ENOUGH_LIQUID, robot.pour NO_LIQUID, a cylinder that no longer holds its regulator pressure supplies nothing).

What this module adds:
* ``load()``: the lab inventory adapted to the world - each place gets the station of the instrument it stands beside, cylinder
  ``connected_to`` layout ids (``shimadzu_icpe9800_01``) become instrument ids, the sidecar ``<inventory>.ledger.json`` adds the
  waste containers, the default inventory's instrument records (runtime state, not lab stock) are kept, and the state file's
  amounts replace the recorded ones.  The sidecar's ``task_ids`` {record id: task container id} lets a record whose inventory id
  differs from the task's (lab 3 electrolyte_mecn_stock -> electrolyte_mecn) serve that task container (same vessel, same contents).
* ``bind()``: a task world that adds a container under the id of an inventory record (the lab 2 records carry the task ids) gets
  the record itself, moved to the task's start place, with what the record holds now - not a fresh full bottle.
* ``after_run()``: the record amounts before and after a run (``inventory_diff.json`` in the run directory) and, with a state
  file, the new amounts written back to it.

    python -m chemlab.lab_inventory show [ID ...]      amounts now (state applied)
    python -m chemlab.lab_inventory reset              empty the state file (back to the recorded amounts)
"""
import copy
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

ENV = 'CHEMLAB_INVENTORY'
STATE_ENV = 'CHEMLAB_INVENTORY_STATE'
DEFAULT_NAMES = (None, 'inventory_default.json')
INSTANCE_RE = re.compile(r'_\d{2}$')


def active():
    return os.environ.get(ENV) or None


def applies(cfg):
    """The lab config takes the per-lab inventory: the switch is on and the config names the default inventory (task configs
    that bring their own inventory keep it)."""
    return bool(active()) and cfg.get('inventory') in DEFAULT_NAMES


def state_path():
    p = os.environ.get(STATE_ENV)
    return Path(p) if p else None


def _mtime(p):
    try:
        return Path(p).stat().st_mtime
    except OSError:
        return None


def load(path=None):
    path = str(Path(path or active()).resolve())
    sp = state_path()
    side = sidecar_path(path)
    return _load(path, _mtime(path), str(side), _mtime(side), str(sp) if sp else None, _mtime(sp) if sp else None)


def sidecar_path(path):
    p = Path(path)
    return p.with_name(p.stem + '.ledger.json')


def _instrument_id(x):
    return INSTANCE_RE.sub('', str(x))


@lru_cache(maxsize=8)
def _load(path, _m, side, _ms, sp, _mst):
    from .world import layout as L
    inv = json.loads(Path(path).read_text(encoding='utf-8'))
    inv = copy.deepcopy(inv)
    extra = json.loads(Path(side).read_text(encoding='utf-8')) if _ms is not None else {}
    for p in inv.get('places') or []:                      # a working-stock place is at the station of the instrument beside it
        if p.get('station'):
            continue
        st = (extra.get('stations') or {}).get(p['id'])
        if st is None and p.get('beside'):
            st = L.station_of_instrument(_instrument_id(p['beside']))
            st = None if st.startswith('room:') else st
        if st:
            p['station'] = st
    # sidecar "task_ids" {record id: task container id}: a record that serves a task's container under the task's id, so the task
    # binds to it (labtasks/common.add); same bottle, same contents - one role per record (lab 2's records carry the task ids directly)
    ids = {r['id'] for r in inv.get('containers') or []}
    for r in inv.get('containers') or []:
        tid = (extra.get('task_ids') or {}).get(r['id'])
        if tid and tid not in ids:
            r['inventory_id'], r['id'] = r['id'], tid
    have = {r['id'] for r in inv.get('containers') or []}
    for r in extra.get('containers') or []:                # sidecar records (waste containers)
        if r['id'] not in have:
            inv['containers'].append(dict(r, sidecar=True))
            have.add(r['id'])
    # the default set-up's records inside instruments are the instruments' runtime state (lab 2 instrument_contents_note), not stock
    from . import inventory as INV
    dflt = INV._load_cached(str((Path(INV.__file__).resolve().parents[1] / 'configs' / 'inventory_default.json')), 0)
    for r in dflt.get('containers') or []:
        if (r.get('location') or {}).get('place') == 'instrument' and r['id'] not in have:
            inv['containers'].append(copy.deepcopy(r))
            if r['type'] in (dflt.get('container_types') or {}):
                inv.setdefault('container_types', {}).setdefault(r['type'], dflt['container_types'][r['type']])
            if not any(p['id'] == 'instrument' for p in inv['places']):
                inv['places'].append(copy.deepcopy(next(p for p in dflt['places'] if p['id'] == 'instrument')))
    for r in inv.get('containers') or []:
        if r.get('storage_class') == 'compressed_gas' and r.get('connected_to'):
            r['connected_to'] = sorted({_instrument_id(x) for x in r['connected_to']} | set(r.get('for') or []))
    state = json.loads(Path(sp).read_text(encoding='utf-8')) if _mst is not None else {}
    _apply_state(inv, state)
    inv['live'] = {'inventory': path, 'sidecar': side if _ms is not None else None, 'state': sp}
    return inv


def _apply_state(inv, state):
    cs, cy = state.get('containers') or {}, state.get('cylinders') or {}
    for r in inv.get('containers') or []:
        if r['id'] in cs:
            kg = cs[r['id']]['masses_kg']
            items = {it.get('substance'): it for it in r.get('contents') or []}
            out = []
            for sid, m in kg.items():
                it = dict(items.get(sid) or {'substance': sid, 'grade': 'arrived during use (ledger)'})
                it['amount'] = {'value': max(0.0, float(m)), 'unit': 'kg'}
                out.append(it)
            for sid, it in items.items():                   # a substance used up: kept at zero
                if sid not in kg:
                    out.append(dict(it, amount={'value': 0.0, 'unit': 'kg'}))
            r['contents'] = out
            r['ledger_state'] = True
        elif r['id'] in cy:
            r['remaining_mol'] = dict(cy[r['id']]['mol'])  # gas.Cylinder: the fill stays the record's contents (pressure model)


# ------------------------------------------------------------------ binding a task world's container to its record
def bind(world, c, type_id, location, label, masses, cap):
    """The task adds container ``c.id`` that is an inventory record: the record goes to the task's start place with what it holds."""
    if type_id != c.type_id:                              # a different vessel: the task's own (the record stays where it is)
        c.info['record_not_bound'] = 'task adds %s as %s, the record is %s' % (c.id, type_id, c.type_id)
        return None
    full = {k: float(v) for k, v in (masses or {}).items()}
    now = dict(c.masses)
    c.location = dict(location)
    if cap is not None:
        c.cap = cap
    same = set(full) == {k for k, v in now.items() if v > 0} and all(abs(now.get(k, 0.0) - v) <= 1e-3 * max(v, 1e-12)
                                                                      for k, v in full.items())
    if same:
        c.label = label
    c.info['bound'] = {'task_masses_kg': full, 'record_masses_kg': now}
    return c


# ------------------------------------------------------------------ before / after a run
def record_amounts(inv=None):
    """{id: {sid: kg}} of the records with material contents, {id: {sid: mol}} of the cylinders, as loaded (state applied)."""
    from .world import substances as S
    from .world.world import amount_kg
    inv = inv or load()
    cont, cyl = {}, {}
    for r in inv.get('containers') or []:
        if r.get('storage_class') == 'compressed_gas':
            if 'cylinder' in str(r.get('type')):
                cyl[r['id']] = dict(r.get('remaining_mol') or {it['substance']: float(it['amount']['value'])
                                                                 for it in r.get('contents') or [] if it['amount']['unit'] == 'mol'})
            continue
        if r.get('units') or r.get('count'):
            continue
        m = {}
        for it in r.get('contents') or []:
            if S.known(it.get('substance', '')) and it.get('amount'):
                m[it['substance']] = m.get(it['substance'], 0.0) + amount_kg(it['substance'], it['amount'])
        cont[r['id']] = m
    return cont, cyl


def world_amounts(world, ids):
    out = {}
    for cid in ids:
        c = world.containers.get(cid)
        if c is not None and c.info.get('record') == cid:
            out[cid] = {k: v for k, v in c.masses.items() if abs(v) > 0}
    return out


def world_cylinders(world):
    from .world import gas as G
    net = getattr(world, '_gas_net', None) or G.network(world)
    return {k: dict(c.n) for k, c in net.cylinders.items()}


def _delta(a, b):
    d = {}
    for k in set(a) | set(b):
        x = b.get(k, 0.0) - a.get(k, 0.0)
        if abs(x) > 1e-12:
            d[k] = x
    return d


def after_run(world, task_id=None, out_dir=None):
    """Compare the records now with the records loaded; write inventory_diff.json (out_dir) and update the state file."""
    if world is None or not active():
        return None
    inv = load()
    cont0, cyl0 = record_amounts(inv)
    cont1 = world_amounts(world, cont0)
    cyl1 = {k: v for k, v in world_cylinders(world).items() if k in cyl0}
    changes = {}
    for cid, m1 in cont1.items():
        d = _delta(cont0.get(cid) or {}, m1)
        if d:
            changes[cid] = {'before_kg': cont0.get(cid) or {}, 'after_kg': m1, 'delta_kg': d,
                            'at': world.containers[cid].where() if hasattr(world.containers[cid], 'where') else None}
    for cid, n1 in cyl1.items():
        d = _delta(cyl0.get(cid) or {}, n1)
        if d:
            changes[cid] = {'before_mol': cyl0.get(cid) or {}, 'after_mol': n1, 'delta_mol': d}
    res = {'task': task_id, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'inventory': inv['live']['inventory'],
           'state': inv['live']['state'], 'records_tracked': len(cont1), 'cylinders_tracked': len(cyl1),
           'records_not_in_world': sorted(set(cont0) - set(cont1)), 'changes': changes}
    if out_dir:
        Path(out_dir, 'inventory_diff.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    sp = state_path()
    if sp:
        st = json.loads(sp.read_text(encoding='utf-8')) if sp.exists() else {}
        st.setdefault('about', 'live amounts of the lab inventory %s (chemlab/lab_inventory.py); delete to go back to the records'
                      % inv['live']['inventory'])
        st.setdefault('containers', {})
        st.setdefault('cylinders', {})
        for cid, m1 in cont1.items():
            if cid in changes:
                st['containers'][cid] = {'masses_kg': m1}
        for cid, n1 in cyl1.items():
            if cid in changes:
                st['cylinders'][cid] = {'mol': n1}
        st.setdefault('log', []).append({'task': task_id, 'time': res['time'],
                                         'delta': {k: v.get('delta_kg') or v.get('delta_mol') for k, v in changes.items()}})
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(st, indent=1, ensure_ascii=False))
    return res


# ------------------------------------------------------------------ command line
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python -m chemlab.lab_inventory')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('show')
    p.add_argument('ids', nargs='*')
    sub.add_parser('reset')
    a = ap.parse_args(argv)
    if not active():
        ap.error('set %s=<inventory json> first' % ENV)
    if a.cmd == 'reset':
        sp = state_path()
        if sp and sp.exists():
            sp.unlink()
        print('state cleared: %s' % sp)
        return 0
    cont, cyl = record_amounts()
    for cid in a.ids or sorted(cont) + sorted(cyl):
        if cid in cont:
            print('%-28s %s' % (cid, ', '.join('%s %.6g g' % (k, v * 1e3) for k, v in sorted(cont[cid].items())) or 'empty'))
        elif cid in cyl:
            print('%-28s %s' % (cid, ', '.join('%s %.6g mol' % (k, v) for k, v in sorted(cyl[cid].items()))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

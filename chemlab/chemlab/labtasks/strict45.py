"""Evaluator-side helpers for the L4/L5 checks added by the checker audit: what the instruction asks about
amounts, conditions and methods, read from trusted records - never from what the agent says.

* ``record(*iids)``: a task-world step (host side) that wraps the bridges' ``environment(c, slot)`` of the named instruments and the
  robot's ``pour`` / ``pipette``, and records what the world itself used: for every world step the container's environment in the
  instrument (temperature, heat-source temperature, pressure, stirred), and for every robot transfer the source's temperature and
  the destination's fill afterwards.  Nothing is changed (the wrappers return what the originals return), so a gold scores the
  same with and without the recorder.  The records live on ``lab.strict45``.
* ``inputs(world, cid)``: kg of every substance the robot moved into a container (pour, pipette, scrape).
* ``gc_methods(c)``: the GC 8890B method in force at every run.start, from the agent's own native calls (the GC keeps its method
  between runs).
"""
import math

from ..world import substances as S


# ------------------------------------------------------------------ trusted recorder (task world step)
def record(*iids):
    """World step: record the environment the world uses for containers in instruments ``iids`` (all bridges when empty) and the
    robot's liquid transfers."""
    def world(lab):
        w = lab.backend.world
        rec = lab.__dict__.setdefault('strict45', {'env': {}, 'transfers': []})
        for iid, b in w.bridges.items():
            if iids and iid not in iids:
                continue
            _wrap_env(w, b, iid, rec['env'].setdefault(iid, []))
        _wrap_robot(w, rec['transfers'])
    return world


def _wrap_env(w, b, iid, out):
    if getattr(b, '_strict45_env', False):
        return
    orig = b.environment

    def environment(c, slot):
        env = orig(c, slot)
        e = env or {}
        last = out[-1] if out else None
        row = (w.backend.now(), c.id, slot, _f(e.get('temperature_K')), _f(e.get('source_K')), _f(e.get('p_env')),
               bool(e.get('stirred')), _f(c.temperature_K))
        if last is None or last[:3] != row[:3]:          # one sample per container and lab time
            out.append(row)
        return env
    b.environment = environment
    b._strict45_env = True


def _wrap_robot(w, out):
    r = w.robot
    if getattr(r, '_strict45', False):
        return
    for verb in ('pour', 'pipette'):
        orig = getattr(r, verb)

        def wrapped(*a, _orig=orig, _verb=verb, **k):
            src = w.containers.get(r.holding) if _verb == 'pour' else w.containers.get(a[0] if a else k.get('frm'))
            dst_id = (a[0] if a else k.get('to')) if _verb == 'pour' else (a[1] if len(a) > 1 else k.get('to'))
            t_src = src.temperature_K if src is not None else None
            tot = src.contents_kg() if src is not None else 0.0
            water = (src.mass('water') / tot) if tot > 0 else None
            res = _orig(*a, **k)
            dst = w.containers.get(dst_id)
            out.append({'t': w.backend.now(), 'verb': _verb, 'from': src.id if src is not None else None, 'to': dst_id,
                        'src_K': t_src, 'src_water_share': water, 'dst_fill_m3': dst.fill_m3() if dst is not None else None,
                        'dst_liquid_m3': dst.liquid_volume_phase_m3() if dst is not None else None,
                        'dst_capacity_m3': dst.capacity_m3 if dst is not None else None})
            return res
        setattr(r, verb, wrapped)
    r._strict45 = True


def _f(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def env_rows(c, iid, cid=None):
    """[(t, cid, slot, T_K, source_K, p_Pa, stirred, container_K)] the world used for containers in iid (oldest first)."""
    rec = getattr(c.lab, 'strict45', None) or {}
    return [r for r in (rec.get('env') or {}).get(iid, []) if cid is None or r[1] == cid]


def transfers(c):
    return list((getattr(c.lab, 'strict45', None) or {}).get('transfers') or [])


def recorded(c):
    return getattr(c.lab, 'strict45', None) is not None


def weighted(rows, t0, t1, pred):
    """Seconds of [t0, t1] in which the environment samples satisfy pred(row): each sample stands for the step that ended at its
    time (the gap to the previous sample in the window; the first sample in the window counts from t0 only when it is within
    one minute of it)."""
    rows = [r for r in rows if t0 - 1e-9 <= r[0] <= t1 + 1e-9]
    tot = 0.0
    prev = None
    for r in rows:
        dt = (r[0] - prev) if prev is not None else min(r[0] - t0, 60.0)
        if dt > 0 and pred(r):
            tot += dt
        prev = r[0]
    return tot


def _src(r):
    return r[4] if r[4] is not None else r[3]


def period(c, iid, cid, t0, t1, slot=None, warm_s=0.0):
    """What the world did to cid in iid between lab times t0 and t1 (t1 None: now): dict(minutes it stood there, slot_share (the
    share of that time in ``slot``), stirred_share, mean / min / max heat-source temperature in degC after warm_s, min pressure)."""
    t1 = c.lab.backend.now() if t1 is None else t1
    rows = env_rows(c, iid, cid)
    tot = weighted(rows, t0, t1, lambda r: True)
    ins = weighted(rows, t0, t1, lambda r: slot is None or r[2] == slot)
    stir = weighted(rows, t0, t1, lambda r: r[6])
    srcs = [_src(r) for r in rows if t0 + warm_s - 1e-9 <= r[0] <= t1 + 1e-9 and _src(r) is not None and (slot is None or r[2] == slot)]
    ps = [r[5] for r in rows if t0 - 1e-9 <= r[0] <= t1 + 1e-9 and r[5] is not None]
    return {'minutes': round(tot / 60.0, 2), 'slot_share': round(ins / tot, 3) if tot > 0 else 0.0,
            'stirred_share': round(stir / tot, 3) if tot > 0 else 0.0,
            'mean_C': round(sum(srcs) / len(srcs) - 273.15, 2) if srcs else None,
            'min_C': round(min(srcs) - 273.15, 2) if srcs else None, 'max_C': round(max(srcs) - 273.15, 2) if srcs else None,
            'min_p_Pa': round(min(ps), 1) if ps else None}


def stay_summary(c, iid, cid, stays, *, T_K=None, tol_K=None, p_max=None):
    """Per stay (t_in, t_out) of cid in iid: dict(t_in, t_out, minutes, ok_minutes = minutes with the heat-source temperature within
    tol_K of T_K and (with p_max) the chamber pressure at or below p_max, max_C, min_p_Pa)."""
    rows = env_rows(c, iid, cid)
    end = c.lab.backend.now()
    out = []
    for a, b in stays:
        b = end if b is None else b

        def ok(r):
            good = T_K is None or (_src(r) is not None and abs(_src(r) - T_K) <= tol_K)
            return good and (p_max is None or (r[5] is not None and r[5] <= p_max))
        srcs = [_src(r) for r in rows if a - 1e-9 <= r[0] <= b + 1e-9 and _src(r) is not None]
        ps = [r[5] for r in rows if a - 1e-9 <= r[0] <= b + 1e-9 and r[5] is not None]
        out.append({'t_in': a, 't_out': b, 'minutes': round((b - a) / 60.0, 2), 'ok_minutes': round(weighted(rows, a, b, ok) / 60.0, 2),
                    'max_C': round(max(srcs) - 273.15, 2) if srcs else None, 'min_p_Pa': round(min(ps), 1) if ps else None})
    return out


def chain(*fns):
    """One world function running several in order (None skipped)."""
    fns = [f for f in fns if f]

    def world(lab):
        for f in fns:
            f(lab)
    return world


# ------------------------------------------------------------------ matter moved by the robot
MOVE_VERBS = {'pour': 'delivered_kg', 'pipette': 'delivered_kg', 'scrape': 'moved_kg'}


def moves(world, dst=None, src=None, before=None):
    """[(t, verb, from, to, {sid: kg}, asked_m3)] of the robot's pours, pipettings and scrapes."""
    out = []
    for a in world.robot.actions:
        key = MOVE_VERBS.get(a['verb'])
        if key is None:
            continue
        d = a['detail']
        if dst is not None and d.get('to') != dst:
            continue
        if src is not None and d.get('from') not in ((src,) if isinstance(src, str) else tuple(src)):
            continue
        if before is not None and a['t'] > before:
            continue
        out.append((a['t'], a['verb'], d.get('from'), d.get('to'), dict(d.get(key) or {}), d.get('asked_m3')))
    return out


def inputs(world, cid, src=None, before=None):
    """{sid: kg} the robot moved into cid (from src when given)."""
    out = {}
    for _, _, _, _, parcel, _ in moves(world, dst=cid, src=src, before=before):
        for sid, kg in parcel.items():
            out[sid] = out.get(sid, 0.0) + kg
    return out


def volume_ml(parcel, T_K=298.15):
    """mL of a parcel {sid: kg} from the table's densities (volumes taken as additive - an assumption of the check)."""
    v = 0.0
    for sid, kg in parcel.items():
        try:
            rho = S.density(sid)
        except Exception:                                                   # noqa: BLE001 - an unknown species counts as water-like
            rho = None
        v += kg / (rho or 1000.0)
    return v * 1e6


def within(x, want, rel):
    return x is not None and want and abs(x - want) <= rel * abs(want)


def descendants(world, roots):
    """Containers that received matter (directly or through others) from roots, in time order of the robot's transfers."""
    got = set(roots)
    for t, verb, frm, to, parcel, _ in moves(world):
        if frm in got and parcel:
            got.add(to)
    return got


# ------------------------------------------------------------------ GC method in force at each run
GC = 'agilent_gc8890b'


def _rounded(x):
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in sorted(x.items())}
    if isinstance(x, (list, tuple)):
        return [_rounded(v) for v in x]
    if isinstance(x, float):
        return round(x, 6)
    return x


def gc_methods(c, iid=GC):
    """[(t, sample_id, signature)] for every run of the GC: the method it ran with - the GC bridge's snapshot of the method at each
    run.start (labtasks.common.measurements); without snapshots, rebuilt from the agent's calls (the latest
    thermal.set_temperature per zone and the merged method.configure settings per component sent before each run.start)."""
    import json
    from . import common as CM
    try:
        recs = [r for r in CM.measurements(c, iid, completed=False) if r.get('t') is not None]
    except Exception:                                                       # noqa: BLE001 - fall back to the request log
        recs = []
    if recs and all(r.get('settings') for r in recs):
        return [(r['t'], r['sample_id'], json.dumps(_rounded(r['settings']), sort_keys=True)) for r in recs]
    return _gc_methods_from_calls(c, iid)


def _gc_methods_from_calls(c, iid=GC):
    temps, comps, loaded = {}, {}, None
    out = []
    for e in c.lab.core.log.entries:
        for x in e.get('backend_calls') or []:
            if x.get('op') != 'invoke' or x.get('instrument') != iid or x.get('status') not in ('succeeded', 'accepted'):
                continue
            cap, args = x.get('capability'), x.get('arguments') or {}
            if cap == 'thermal.set_temperature':
                temps[args.get('zone')] = round(float(args.get('temperature_K') or 0.0), 2)
            elif cap == 'method.configure':
                comps.setdefault(args.get('component'), {}).update(args.get('settings') or {})
            elif cap == 'sample.load':
                loaded = args.get('sample_id')
            elif cap == 'sample.unload':
                loaded = None
            elif cap == 'run.start':
                sig = (tuple(sorted(temps.items())),
                       tuple(sorted((k, tuple(sorted((kk, round(float(vv), 4) if isinstance(vv, (int, float)) else vv)
                                                      for kk, vv in v.items()))) for k, v in comps.items())))
                out.append((e.get('sim_time_s'), loaded, sig))
    return out


def same_gc_method(c, samples, iid=GC):
    """(ok, detail): every run of the given GC sample ids used one method signature (and at least one run each)."""
    runs = [(t, s, sig) for t, s, sig in gc_methods(c, iid) if s in samples]
    sigs = {sig for _, _, sig in runs}
    ran = {s for _, s, _ in runs}
    return bool(runs) and len(sigs) == 1 and set(samples) <= ran, '%d runs of %d samples, %d method(s)' % (len(runs), len(ran), len(sigs))


# ------------------------------------------------------------------ settings sent by the agent (request log)
def setting_at(c, iid, cap, key, t, match=None):
    """The value of argument ``key`` of the last successful ``cap`` call on iid at or before lab time t (with all items of match in
    its arguments), or None."""
    v = None
    for e in c.lab.core.log.entries:
        if e.get('sim_time_s') is not None and e['sim_time_s'] > t + 1e-9:
            break
        for x in e.get('backend_calls') or []:
            if x.get('op') == 'invoke' and x.get('instrument') == iid and x.get('capability') == cap and \
                    x.get('status') in ('succeeded', 'accepted'):
                args = x.get('arguments') or {}
                if match and any(args.get(k) != vv for k, vv in match.items()):
                    continue
                if key in args:
                    v = args[key]
    return v


# ------------------------------------------------------------------ combined checks used by several templates
def conc_kg_per_m3(world, bottle, sid):
    """kg of sid per m3 of the liquid in a stock bottle (its own composition: what a measured volume of it carries)."""
    b = world.containers.get(bottle)
    if b is None:
        return None
    v = b.liquid_volume_phase_m3()
    return b.mass(sid) / v if v > 0 else None


def amounts(world, cid, want, rel):
    """want {sid: kg}, rel {sid: relative tolerance}: (ok, {sid: (got g, want g)}) for what the robot moved into cid."""
    got = inputs(world, cid)
    det = {sid: (round(got.get(sid, 0.0) * 1e3, 4), round(kg * 1e3, 4)) for sid, kg in want.items()}
    ok = all(within(got.get(sid, 0.0), kg, rel[sid] if isinstance(rel, dict) else rel) for sid, kg in want.items())
    return ok, det


def dilution(world, vial, src, diluent, aliquot_ml, diluent_ml, rel=0.10):
    """A GC / NMR vial made of aliquot_ml from src and diluent_ml of the diluent species only (others than src): (ok, (aliquot mL,
    diluent mL, other species))."""
    a, d, other = 0.0, 0.0, set()
    for _, _, frm, _, parcel, _ in moves(world, dst=vial):
        if frm == src:
            a += volume_ml(parcel)
        else:
            d += volume_ml(parcel)
            other |= set(parcel) - set(diluent if not isinstance(diluent, str) else (diluent,))
    ok = within(a, aliquot_ml, rel) and within(d, diluent_ml, rel) and not other
    return ok, (round(a, 3), round(d, 3), sorted(other))


def read_run_methods(c, runs, iid=GC):
    """{sample: set of method signatures} of GC runs that were read: for each read entry {'sample', 't'} of l4_workflows.gc_runs, the
    method in force at that sample's last run.start before the read."""
    starts = gc_methods(c, iid)
    out = {}
    for r in runs:
        st = [sig for t, smp, sig in starts if smp == r['sample'] and t is not None and t <= r['t'] + 1e-9]
        if st:
            out.setdefault(r['sample'], set()).add(st[-1])
    return out


def common_method(c, groups, iid=GC):
    """groups: lists of read GC runs (e.g. [calibration runs, sample runs]): (ok, detail) - one method signature was used for a read
    run of every group ("run them with the same method")."""
    sets = []
    for g in groups:
        m = read_run_methods(c, g, iid)
        sets.append(set().union(*m.values()) if m else set())
    common = set.intersection(*sets) if sets and all(sets) else set()
    return bool(common), '%s method(s) per group, %d in common' % ([len(x) for x in sets], len(common))


def liquid_kept_only_in(world, root, allowed):
    """(ok, offenders): every container (other than root and the allowed ids / predicate) that received matter from root through the
    robot is empty at the end - "liquid waste goes into X"."""
    bad = []
    for cid in descendants(world, [root]):
        k = world.containers.get(cid)
        if cid == root or k is None or not k.masses:
            continue
        if (callable(allowed) and allowed(k)) or (not callable(allowed) and cid in allowed):
            continue
        bad.append(cid)
    return not bad, sorted(bad)


def cold_washes(c, funnel_ids, exclude=(), max_K=278.15, min_water=0.95):
    """(ok, detail): the agent washed on a funnel with ice-cold water - every robot transfer onto one of funnel_ids from a container
    of (>= min_water) water other than ``exclude`` (the slurry vessels) came from water at or below max_K (5 degC), and there was
    at least one.  Temperatures are the source's when it was poured (strict45 recorder)."""
    ws = [x for x in transfers(c) if x['to'] in funnel_ids and x['from'] not in exclude and (x.get('src_water_share') or 0.0) >= min_water]
    det = [(round(x['t']), x['from'], x['to'], None if x['src_K'] is None else round(x['src_K'] - 273.15, 1)) for x in ws]
    return bool(ws) and all(x['src_K'] is not None and x['src_K'] <= max_K for x in ws), det

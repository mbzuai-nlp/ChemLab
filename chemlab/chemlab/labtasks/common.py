"""Shared pieces of the world tasks (levels 1-6; level 6: labtasks/level6.py): lab configs with the material world, task-world helpers and checker helpers.

A world task is a dict in the format of the class acceptance suites (compile/tasks/common.py), so the same runner, sandbox and
transcripts serve it:

    {'id', 'level', 'kind', 'instruments', 'lab_config': fn() -> config, 'world': fn(lab), 'instruction': str, 'gold': bash,
     'check': fn(c), 'score': fn(c) -> float in [0, 1] (optional, the reward), 'time_budget_s': lab seconds allowed,
     'milestones': fn(c) -> [milestone(...)] (L4/L5: the progress the training reward reads), 'expected_events': [rule]}

Method gates: ``c.add(name, ok, detail, gate=True)`` marks a check of how the work was done (the method the instruction asks
for, a required step) rather than what came out; the training reward scales partial credit down per failed gate (rl/reward.py).

The checker reads the world's truth (the ledger, the robot's actions, the events), the instruments' evaluator view, the request
log and the agent's report file - never what the agent claims alone.
"""
import bisect
import copy
import json

from ..compile.tasks.common import milestone, progress  # noqa: F401 - the milestone helpers templates use (C.milestone)
from ..glab import single
from ..labbackend import load_config

LEVELS = {
    1: 'single instruction: one operation or one reading',
    2: 'single-instrument SOP: a documented multi-step procedure on one instrument',
    3: 'single-instrument recovery or long task: fix a fault or an odd state from the error messages, then finish',
    4: 'multi-instrument workflow: matter or results move between 2-4 instruments',
    5: 'scene-level synthesis: from the reagent store through reaction, work-up, drying and characterization to a report',
    6: 'lab-level task: a day of work in one L6 lab world on its own inventory - several zones, the lab\'s stock, a chain of '
       'stages, housekeeping (labtasks/level6.py; listed only with that lab\'s inventory switched on)',
}

# utilities a working lab has connected (the default lab leaves them out): the vacuum oven on a chemistry diaphragm pump
UTILITY_EVIDENCE = 'task world: a chemistry diaphragm pump on the oven vacuum connection (assumption: ~15 mbar ultimate at the oven)'


def world_config(instruments, *, world=None, inventory='inventory_default.json'):
    cfg = single(instruments, load_config())
    cfg['inventory'] = inventory
    cfg['world'] = dict(world or {})
    cfg['world'].setdefault('seed', 1)
    return cfg


def utilities(lab):
    b = lab.backend
    if 'binder_vd56' in b.instruments:
        b.host_call('binder_vd56', 'configure_external_vacuum', instance_id=b.instruments['binder_vd56'].host.instance_id, connected=True,
                    boundary_pressure_pa=1500.0, time_constant_s=120.0, evidence=UTILITY_EVIDENCE)


def add(lab, cid, type_id, where, label, masses=None, cap=None):
    w = lab.backend.world
    from .head_box import start_place          # a dosing head put on bench_pad:Pk stands in its container Hk
    where = start_place(type_id, where)
    from .tube_rack import start_place as _tr_start  # a 50 mL tube / G30 vial on a pad starts in the station's rack
    where = _tr_start(type_id, where)
    old = w.containers.get(cid)
    if old is not None and old.info.get('record') == cid:     # chemlab/lab_inventory.py (opt-in): the lab's record of that id
        from ..lab_inventory import bind
        c = bind(w, old, type_id, w.parse_location(where), label, masses, cap)
        if c is not None:
            return c
    return w.new_container(cid, type_id, w.parse_location(where), label=label, masses=masses or {}, cap=cap)


# ------------------------------------------------------------------ checker helpers
def report(c, name='report.json'):
    t = c.work_file(name)
    if t is None:
        return None
    try:
        r = json.loads(t)
    except ValueError:
        return None
    return r if isinstance(r, dict) else None


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def safety_events(world):
    return [e for e in world.events if e['kind'] in ('safety', 'spill')]


def placed_times(world, cid, where_prefix):
    """Lab times at which the robot placed container cid at a location starting with where_prefix."""
    return [a['t'] for a in world.robot.actions if a['verb'] == 'place' and a['detail'].get('container') == cid
            and str(a['detail'].get('at', '')).startswith(where_prefix)]


def removed_times(world, cid, where_prefix):
    return [a['t'] for a in world.robot.actions if a['verb'] == 'pick' and a['detail'].get('container') == cid
            and str(a['detail'].get('from', '')).startswith(where_prefix)]


def read_after(c, iid, t):
    """Successful requests of the agent that read or queried instrument iid after lab time t."""
    return [e for e in c.lab.core.log.entries if e.get('instrument') == iid and e['exit'] == 0 and e['sim_time_s'] >= t
            and any(x.get('op') in ('read', 'invoke') for x in e.get('backend_calls') or [])]


def quantos_dosed(world, word):
    """kg the Quantos dosed in this task from heads whose label names ``word`` (e.g. 'salicylic acid'), into any vial."""
    q = world.bridges.get('mt_quantos_q2_xpe206dr')
    out = 0.0
    for n in (q.notes if q else []):
        head = world.containers.get(n.get('head') or '')
        if 'booked_kg' in n and head is not None and word in head.label:
            out += n['booked_kg']
    return out


def capped_in(world, cid, places):
    cont = world.containers.get(cid)
    return cont is not None and cont.location.get('place') in places and (not cont.closure or cont.cap == 'on')


# ------------------------------------------------------------------ provenance through any chain of transfers
TRANSFER_VERBS = {'pour': 'delivered_kg', 'pipette': 'delivered_kg', 'scrape': 'moved_kg',
                  'extract': 'moved_kg'}         # a pressed disc / fused bead moved whole (plugin verb)


def transfers(world, before=None):
    """[(t, verb, from, to, kg moved)] of the robot's pours, pipettings and scrapes (the ledger's transfer history), oldest first;
    with ``before`` only those at or before that lab time."""
    out = []
    for a in world.robot.actions:
        key = TRANSFER_VERBS.get(a['verb'])
        if key is None or (before is not None and a['t'] > before + 1e-9):
            continue
        d = a['detail']
        kg = sum((d.get(key) or {}).values()) if isinstance(d.get(key), dict) else None
        out.append((a['t'], a['verb'], d.get('from'), d.get('to'), kg))
    return out


def descendants(world, roots, after=None, before=None):
    """Containers holding matter that came from roots through any chain of robot transfers (roots included), each hop later
    than the matter's arrival in its source: roots -> A at t1, A -> B at t2 >= t1, ...  ``after``: the first hop out of a root
    must be at or after this lab time (e.g. the end of the wash that made the root's contents); ``before``: transfers after it do
    not count (e.g. a sample's registration in an analysis instrument)."""
    roots = {roots} if isinstance(roots, str) else set(roots)
    since = {r: (after if after is not None else float('-inf')) for r in roots}
    for t, verb, frm, to, kg in transfers(world, before):
        if frm in since and t >= since[frm] - 1e-9 and to and kg != 0.0:
            if to not in since:
                since[to] = t
    return set(since)


def derived_from(world, cid, roots, after=None, before=None):
    """True when container cid is one of roots or holds matter from them through a chain of transfers (see descendants)."""
    return cid in descendants(world, roots, after=after, before=before)


# ------------------------------------------------------------------ a vessel as it was when it was used (end-state class)
# Milestones and checks about "was X made / filled / charged / measured" read the vessel as it was when it was used, not only as it
# is at the end: a chemist who measures and then empties the vials, cells, cuvettes or standards into the waste (or returns a stock)
# keeps that credit.  Checks of a vessel's state after a step ("reduced", "extracted", "washed and dried") read it as the step left
# it when matter was taken out of it afterwards: emptying the evidence earns nothing.  Checks of the final state ("bottles back,
# capped", "product in the vial", "waste in the waste bottle") stay end-state.  The records: the ledger's journal of each container
# (world/ledger.py Container.journal: its contents and closure at each lab time they changed), the robot's log (transfers out of the
# vessel, the vessel put into / taken out of an instrument) and the bridges' notes that name the vessel.
def _journal_state(cont, t):
    """(masses, cap) of a world container as its ledger journal has it at lab time t (after the changes at t), or None when the
    journal does not cover the container (no lab clock: an instrument part; nothing changed since the clock was set)."""
    j = cont.__dict__.get('journal')
    if not j:
        return None
    i = bisect.bisect_right(j, t + 1e-9, key=lambda e: e[0]) - 1
    return (dict(j[i][1]), j[i][2]) if i >= 0 else None


def _undo_after(world, cid, t, masses):
    """masses of cid now with the robot's transfers into / out of it after lab time t undone (the transfer history): how it was
    at t for a container the journal does not cover."""
    m = dict(masses)
    for a in world.robot.actions:
        key = TRANSFER_VERBS.get(a['verb'])
        d = a['detail']
        if key is None or a['t'] - (a.get('took_s') or 0.0) <= t + 1e-9 or cid not in (d.get('from'), d.get('to')):
            continue
        sign = 1.0 if d.get('from') == cid else -1.0
        for sid, kg in (d.get(key) or {}).items():
            m[sid] = m.get(sid, 0.0) + sign * kg
    return {k: v for k, v in m.items() if v > 0}


def vessel_at(world, cid, t, plus=None):
    """Container cid as it was at lab time t: a read-only copy of the world's container with the contents and cap it had then
    (the ledger's journal; without one, the contents now with the robot's later transfers undone) and ``seen_t`` = t.  ``plus``:
    {sid: kg} added (a parcel that left it at t).  None for an unknown container."""
    cont = world.containers.get(cid)
    if cont is None:
        return None
    st = _journal_state(cont, t)
    masses, cap = st if st is not None else (_undo_after(world, cid, t, cont.masses), cont.cap)
    for sid, kg in (plus or {}).items():
        masses[sid] = masses.get(sid, 0.0) + kg
    v = copy.copy(cont)
    v.__dict__['masses'] = masses
    v.__dict__['_cap'] = cap
    v.__dict__.pop('cap', None)
    v.__dict__['journal'] = []                 # the copy is a reading, never booked
    v.__dict__['clock'] = None
    v.__dict__['seen_t'] = t
    return v


def _instrument_loc(world, text):
    return str(text or '').split(':', 1)[0] in world.bridges


def use_moments(world, cid):
    """[(t, kind, parcel)] the moments vessel cid was used, oldest first: 'drawn' - just before the robot took matter out of it
    (pour, pipette, scrape, extract: the transfer history; parcel = what left), 'in' / 'out' - the robot put it into / took it out
    of an instrument, 'noted' - a bridge note that names it (a registration, a run, a charge or discharge)."""
    out = []
    for a in world.robot.actions:
        d, verb = a['detail'], a['verb']
        key = TRANSFER_VERBS.get(verb)
        if key is not None and d.get('from') == cid:
            out.append((a['t'] - (a.get('took_s') or 0.0), 'drawn', d.get(key) or {}))
        elif verb == 'place' and d.get('container') == cid and _instrument_loc(world, d.get('at')):
            out.append((a['t'], 'in', None))
        elif verb == 'pick' and d.get('container') == cid and _instrument_loc(world, d.get('from')):
            out.append((a['t'], 'out', None))
    for b in world.bridges.values():
        for n in getattr(b, 'notes', None) or ():
            if isinstance(n, dict) and n.get('container') == cid and isinstance(n.get('t'), (int, float)):
                out.append((n['t'], 'noted', None))
    return sorted(out, key=lambda x: x[0])


def as_used(world, cid, kinds=None):
    """The vessel at each moment it was used (use_moments; ``kinds``: only those), then as it is now (the world's container,
    last).  [] for an unknown container."""
    cont = world.containers.get(cid)
    if cont is None:
        return []
    out = []
    for t, kind, parcel in use_moments(world, cid):
        if kinds is None or kind in kinds:
            v = vessel_at(world, cid, t, plus=parcel if kind == 'drawn' else None)
            if v is not None:
                out.append(v)
    return out + [cont]


def best_as_used(world, cid, fn, default=0.0, kinds=None):
    """The best reading fn(vessel) of cid as it was used or as it is now (clean-up afterwards never lowers it); default for an
    unknown container."""
    vs = as_used(world, cid, kinds)
    return max((fn(v) for v in vs), default=default)


def held(world, cid, sid, kinds=None):
    """True when cid holds sid now or held it when it was used (a vessel emptied after its use keeps its credit)."""
    return any(v.mass(sid) > 0 for v in as_used(world, cid, kinds))


def last_used(world, cid, test, kinds=None):
    """cid now when test(cid now) holds, else as it was at the latest moment of use when it did (the composition of a standard,
    sample or stock emptied after its use); cid now when it never did; None for an unknown container."""
    vs = as_used(world, cid, kinds)
    for v in reversed(vs):
        if test(v):
            return v
    return vs[-1] if vs else None


EMPTY_KG = 1e-7        # a vessel holding less than 0.1 mg is empty: below the readability of the lab's finest balance (XPR204E, 0.1 mg)


def filled_as_used(world, cid):
    """cid now when it holds something (at least EMPTY_KG), else as it was at the latest moment it was used holding something
    (last_used): the content of a stock, standard or sample emptied after its use (a trace left by the pour is not its content)."""
    return last_used(world, cid, lambda v: sum(v.masses.values()) >= EMPTY_KG)


def held_at_start(world, cid, sid):
    """True when cid held sid before the run changed anything in it (the ledger journal's first entry; a container the run never
    changed: as it is now): a lab's own stock of the substance - not something the run made."""
    cont = world.containers.get(cid)
    if cont is None:
        return False
    j = cont.__dict__.get('journal')
    return (j[0][1] if j else cont.masses).get(sid, 0.0) > 0


def at_use(world, cid, t):
    """cid as it was at lab time t (the moment a step left it: a discharge from the furnace, the last weighing) when the robot took
    matter out of it after t, else cid now: a vessel emptied after the step is read as the step left it."""
    cont = world.containers.get(cid)
    if cont is None or t is None:
        return cont
    drawn = any(TRANSFER_VERBS.get(a['verb']) and a['detail'].get('from') == cid and a['t'] - (a.get('took_s') or 0.0) >= t - 1e-9
                for a in world.robot.actions)
    return vessel_at(world, cid, t) if drawn else cont


# ------------------------------------------------------------------ measurement records
# What an analysis instrument measured, from the trusted records - the bridge's registration and run notes, the request log
# (the agent's native calls), the runtime's own store of its replies and its evaluator view - never from what is loaded in the
# instrument now: a sample unloaded after its measurement (normal practice) still counts, and a later sample does not hide it.
GC_IID, IR_IID, NMR_IID, MP_IID = 'agilent_gc8890b', 'jasco_ftir4700', 'magritek_spinsolve80', 'mt_mp70'
OK_STATUS = ('succeeded', 'accepted')


def registrations(world, iid):
    """{sample id: registration note} of an analysis bridge (container, what it registered from it, lab time 't')."""
    b = world.bridges.get(iid)
    return {n['registered']: n for n in (b.notes if b else []) if n.get('registered')}


def native_calls(c, iid):
    """[(log entry, call)] of the agent's native invokes on iid that the runtime accepted, oldest first."""
    out = []
    for e in c.lab.core.log.entries:
        for x in e.get('backend_calls') or []:
            if x.get('op') == 'invoke' and x.get('instrument') == iid and x.get('status') in OK_STATUS:
                out.append((e, x))
    return out


def slot_reads(c, iid, slots=None):
    """[(log entry, {slot: value})] of the agent's successful state reads of iid (`chemlab read IID [SLOT ...]`),
    oldest first, with the values it obtained (generic.py records them); with slots only reads that included one of them."""
    out = []
    for e in c.lab.core.log.entries:
        if e.get('exit') != 0:
            continue
        for x in e.get('backend_calls') or []:
            if x.get('op') == 'read' and x.get('instrument') == iid and x.get('status') == 'succeeded' and 'values' in x:
                vals = x['values']
                if slots is None or any(s in vals for s in slots):
                    out.append((e, vals))
    return out


def op_results(c, iid, cap):
    """[(log entry, result)] of the finished operations of capability cap on iid whose result the agent fetched with
    `chemlab status OP` or `chemlab wait OP` (the same record a result capability returns), oldest first."""
    out = []
    for e in c.lab.core.log.entries:
        if e.get('exit') != 0:
            continue
        for x in e.get('backend_calls') or []:
            if (x.get('op') == 'poll' and x.get('instrument') == iid and x.get('capability') == cap
                    and isinstance(x.get('result'), dict)):
                out.append((e, x['result']))
    return out


def runtime_replies(world, iid):
    """{request id: reply} the runtime keeps for every request it answered (its idempotency store): the replies are the
    runtime's own, e.g. the spectrum of an FT-IR ``measure``."""
    host = world.backend.instruments[iid].host.host
    return {k[1] if isinstance(k, tuple) else k: v[1] if isinstance(v, tuple) and len(v) == 2 else v
            for k, v in (getattr(host, '_requests', None) or {}).items()}


def _record(iid, sid, reg, t, **kw):
    reg = reg or {}
    contents = reg.get('composition_kg') or reg.get('composition') or ({'main': reg['main']} if reg.get('main') else None)
    return dict({'iid': iid, 'sample_id': sid, 'container': reg.get('container'), 'registered_t': reg.get('t'), 'contents': contents,
                 't': t}, **kw)


def _gc_records(c, w):
    b = w.bridges.get(GC_IID)
    if b is None:
        return []
    regs = registrations(w, GC_IID)
    starts = [n for n in b.notes if 'run_started' in n]
    ends = [n['last_run'] for n in b.notes if 'run_ended' in n and isinstance(n.get('last_run'), dict)]
    final = b.last_run()
    if final is not None:
        ends.append(final)
    seen, results = set(), []
    for lr in ends:                                    # distinct finished runs, oldest first
        key = (lr.get('start'), lr.get('sample_id'), lr.get('elapsed_s'), lr.get('aborted'))
        if key not in seen:
            seen.add(key)
            results.append(lr)
    out, used = [], set()
    for k, n in enumerate(starts):
        nxt = starts[k + 1]['t'] if k + 1 < len(starts) else None
        # the run's gc.last_run: the first finished run of this sample not yet matched, seen before the next start's note or at the end
        lr = None
        for j, r in enumerate(results):
            if j in used or r.get('sample_id') != n['run_started']:
                continue
            lr = r
            used.add(j)
            break
        done = lr is not None and not lr.get('aborted') and (_f(lr.get('elapsed_s')) or 0.0) >= (_f(lr.get('length_s')) or 0.0) - 1e-6
        length = _f(n.get('run_length_s')) or (_f(lr.get('length_s')) if lr else None)
        out.append(_record(GC_IID, n['run_started'], regs.get(n['run_started']), n['t'], t_end=(n['t'] + length) if length else None,
                           completed=bool(done), settings=n.get('method'), result=lr, next_start=nxt,
                           source='bridge run note + gc.last_run (evaluator)'))
    for j, r in enumerate(results):                     # runs without an agent run.start (front panel): result only
        if j not in used:
            done = not r.get('aborted') and (_f(r.get('elapsed_s')) or 0.0) >= (_f(r.get('length_s')) or 0.0) - 1e-6
            out.append(_record(GC_IID, r.get('sample_id'), regs.get(r.get('sample_id')), None, t_end=None, completed=bool(done),
                               settings=None, result=r, source='gc.last_run (evaluator; started from the panel)'))
    return out


def _ir_records(c, w):
    regs = registrations(w, IR_IID)
    replies = runtime_replies(w, IR_IID)
    out, loaded = [], None
    for e, x in native_calls(c, IR_IID):
        cap = x.get('capability')
        if cap == 'sample.load':
            loaded = (x.get('arguments') or {}).get('sample_id')
        elif cap == 'sample.unload':
            loaded = None
        elif cap == 'measure':
            rep = replies.get(x.get('request_id')) or {}
            sp = (rep.get('result') or {}).get('spectrum')
            out.append(_record(IR_IID, loaded, regs.get(loaded), e['sim_time_s'], t_end=e['sim_time_s'], completed=sp is not None,
                               settings={k: (sp or {}).get(k) for k in ('resolution_m_inv', 'scan_count', 'requested_range_m_inv',
                                                                         'accessory_mode', 'reported_mode')},
                               result=sp, source='runtime reply to measure'))
    return out


def _nmr_records(c, w):
    regs = registrations(w, NMR_IID)
    out, loaded = [], None
    for e, x in native_calls(c, NMR_IID):
        cap = x.get('capability')
        if cap == 'sample.insert':
            loaded = (x.get('arguments') or {}).get('sample_id')
        elif cap in ('sample.remove', 'sample.eject'):
            loaded = None
        elif cap == 'acquisition.start':
            out.append(_record(NMR_IID, loaded, regs.get(loaded), e['sim_time_s'], t_end=None, completed=None, settings=None,
                               result=None, source='request log (acquisition.start)'))
    return out


def _mp_records(c, w):
    b = w.bridges.get(MP_IID)
    if b is None:
        return []
    ev = c.ev(MP_IID)
    starts = sorted(e['sim_time_s'] for cap in ('acquisition.start', 'analysis.prepare')
                    for e, x in native_calls(c, MP_IID) if x.get('capability') == cap)
    fills = [(i, n) for i, n in enumerate(b.notes) if 'channel' in n and 'args' in n]
    out = []
    for k, (i, n) in enumerate(fills):
        ch = n['channel']
        later = [m['t'] for _, m in fills[k + 1:] if m['channel'] == ch]
        gone = [m for m in b.notes[i + 1:] if ch in (m.get('results') or {})]     # notes after the fill, in order
        res, t_out = None, None
        if gone:                                       # taken out (by the operator before new fills, or by the agent): its record
            res, t_out = gone[0]['results'][ch], gone[0]['t']
        elif not later:                                # still in its channel: the evaluator view
            res = {'onset_k': _f(ev.get('channel_%d.onset_k' % ch)), 'clear_k': _f(ev.get('channel_%d.clear_k' % ch))}
        run = [t for t in starts if n['t'] - 1e-9 <= t and (t_out is None or t <= t_out + 1e-9)]
        reg = {'container': n.get('container'), 't': n['t'], 'composition': {'main': n['args'].get('substance_id'),
                                                                             'purity': n['args'].get('purity')}}
        out.append(_record(MP_IID, None, reg, run[0] if run else None, t_end=t_out, channel=ch,
                           completed=bool(run) and res is not None and res.get('onset_k') is not None, settings=None, result=res,
                           source='bridge fill + unload notes / evaluator channel view'))
    return out


_RECORDERS = {GC_IID: _gc_records, IR_IID: _ir_records, NMR_IID: _nmr_records, MP_IID: _mp_records}


def measurements(c, iid, containers=None, completed=True):
    """Measurements on analysis instrument iid (GC 8890B, FT-IR 4700, Spinsolve 80, MP70), oldest first.  Each record: {'iid',
    'sample_id', 'container' (the container registered under that id), 'registered_t', 'contents' (what the bridge registered from
    it: GC composition per mL, NMR composition, IR main component, MP70 capillary substance and purity), 't' (start), 't_end',
    'completed', 'settings' (the method it ran with: GC set points + oven program + inlet; IR resolution / scans / range),
    'result' (GC: gc.last_run without the trace; IR: the spectrum; MP70: onset_k / clear_k; NMR: None), 'source'}.
    containers: only samples registered from these containers; completed: only finished measurements with a result (NMR: every
    acquisition start - the checkers ask for the read of the spectrum)."""
    w = c.lab.backend.world
    fn = _RECORDERS.get(iid)
    recs = fn(c, w) if fn and iid in w.bridges else []
    if containers is not None:
        keep = {containers} if isinstance(containers, str) else set(containers)
        recs = [r for r in recs if r['container'] in keep]
    if completed:
        recs = [r for r in recs if r['completed'] or (iid == NMR_IID and r['sample_id'] is not None)]
    return recs


def measured_samples(c, iid, product, main=None, after=None, completed=True):
    """measurements() of samples made from container ``product`` (the product itself or a container holding matter from it through
    any chain of transfers before the sample's registration: its provenance at measure time) whose registered contents hold
    ``main`` (a substance id) when given."""
    w = c.lab.backend.world
    out = []
    for r in measurements(c, iid, completed=completed):
        if r['container'] is None or not derived_from(w, r['container'], product, after=after, before=r['registered_t']):
            continue
        cont = r['contents'] or {}
        if main is not None and main not in cont and cont.get('main') != main and \
                not any(isinstance(x, dict) and x.get('substance_id') == main for x in (cont if isinstance(cont, list) else [])):
            continue
        out.append(r)
    return out


def gc_simulation(world, rec):
    """The template simulation of a GC run record with the method it ran with (bridge run note): {'public', 'species'} or None
    (the species' apex times show which peak is which)."""
    b = world.bridges.get(GC_IID)
    m = rec.get('settings') or {}
    if b is None or not m or m.get('oven_K') is None:
        return None
    host = world.backend.instruments[GC_IID].host.host
    entry = (getattr(host, '_samples', {}) or {}).get(rec['sample_id']) or b.retired.get(rec['sample_id']) or {}
    tpl = entry.get('template') if isinstance(entry, dict) else None
    if tpl is None:
        return None
    try:
        return b._templates().simulate(tpl, oven_K=m['oven_K'], inlet_K=m['inlet_K'], fid_K=m['fid_K'], oven_program=m.get('oven_program'),
                                       **({'inlet': m['inlet']} if m.get('inlet') else {}))
    except Exception:                                                       # noqa: BLE001 - no simulation: no evidence
        return None


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _gc_resolution(p1, p2):
    w1, w2 = p1.get('width_half_height_s'), p2.get('width_half_height_s')
    if not w1 or not w2:
        return None
    return 1.18 * abs(p2['retention_time_s'] - p1['retention_time_s']) / (w1 + w2)


def gc_run_assessment(world, rec, main, rt_match_s=0.5):
    """One completed GC run record: (ok_separated, measured area % of ``main``, number of peaks, detail).  The peaks are the run's
    own (gc.last_run as the instrument recorded it); the simulation of the template with the method the run started with says
    which species each peak is: every species with a peak has its own peak, and the neighbours of the main peak are resolved
    (Rs >= 1.5)."""
    lr = rec.get('result') or {}
    peaks = lr.get('peaks') or []
    det = {'sample': rec['sample_id'], 'container': rec['container'], 't': rec['t']}
    if not peaks:
        return False, None, 0, dict(det, why='the run has no peaks')
    sim = gc_simulation(world, rec)
    if sim is None:
        return False, None, len(peaks), dict(det, why='no record of the method the run started with')
    spk = sim['public']['peaks']
    if len(spk) != len(peaks) or any(abs(a['retention_time_s'] - b['retention_time_s']) > rt_match_s for a, b in zip(spk, peaks)):
        return False, None, len(peaks), dict(det, why='the run does not match the simulation of its own method')
    apex = {s: d['apex_time_s'] for s, d in sim['species'].items() if d.get('apex_time_s') is not None}
    b = world.bridges.get(GC_IID)
    key = main if main in apex else b._templates().common.resolve_compound_id(main)
    t_main = apex.get(key)
    if t_main is None:
        return False, None, len(peaks), dict(det, why='no %s peak' % main)
    i = min(range(len(spk)), key=lambda k: abs(spk[k]['retention_time_s'] - t_main))
    seen = {}
    for s, t in apex.items():
        k = min(range(len(spk)), key=lambda j: abs(spk[j]['retention_time_s'] - t))
        if abs(spk[k]['retention_time_s'] - t) <= 3.0:
            seen.setdefault(k, []).append(s)
    merged = [v for v in seen.values() if len(v) > 1]
    rs = [_gc_resolution(spk[k], spk[k + 1]) for k in range(len(spk) - 1)]
    near = [x for k, x in enumerate(rs) if k in (i - 1, i)]
    ok = not merged and all(x is not None and x >= 1.5 for x in near)
    total = sum(p['area_C'] for p in peaks)
    return ok, 100.0 * peaks[i]['area_C'] / total, len(peaks), dict(det, merged=merged, Rs_next_to_main=near, apex_s=apex)


def gc_product_assessment(c, product, main, reported=None, rt_match_s=0.5, after=None):
    """GC evidence for the product (container id): the completed 8890B runs of samples made from it (measured_samples); returns
    (ok_separated, area %, peaks, detail) of the run the report refers to - the latest run whose area % (within 1 point) and peak
    count match ``reported`` = (area, peaks) when there is one, else the latest separated run, else the latest run."""
    w = c.lab.backend.world
    recs = measured_samples(c, GC_IID, product, after=after)
    if not recs:
        return False, None, None, 'no completed 8890B run of a vial filled from the product'
    rated = [(rec,) + gc_run_assessment(w, rec, main, rt_match_s) for rec in recs]
    ra, rn = reported if reported else (None, None)
    match = [r for r in rated if r[2] is not None and ra is not None and abs(ra - r[2]) <= 1.0 and rn == r[3]]
    sep = [r for r in rated if r[1]]
    pick = (match or sep or rated)[-1]
    return pick[1], pick[2], pick[3], dict(pick[4], runs=len(recs)) if isinstance(pick[4], dict) else pick[4]


def ir_product_band(c, product, lo_cm=1650.0, hi_cm=1850.0, reported=None, tol_cm=10.0, after=None):
    """(the strongest band between lo_cm and hi_cm cm-1 of an FT-IR spectrum measured from the product, detail): from the
    measurement records (the runtime's reply to ``measure`` of a sample registered from the product or a container made from
    it), the latest spectrum whose band matches ``reported`` within tol_cm when there is one, else the latest."""
    recs = [r for r in measured_samples(c, IR_IID, product, after=after) if r['result']]
    if not recs:
        regs = [n for n in registrations(c.lab.backend.world, IR_IID).values() if n.get('container') == product]
        return None, ('no spectrum of the product measured' if regs else 'no spectrum of the product registered')
    bands = []
    for r in recs:
        sp = r['result']
        band = [(x, y) for x, y in zip(sp.get('wavenumber_m_inv') or [], sp.get('absorbance') or []) if lo_cm * 100 <= x <= hi_cm * 100]
        bands.append((max(band, key=lambda t: t[1])[0] / 100.0 if band else None, r))
    ok = [b for b in bands if b[0] is not None and reported is not None and abs(reported - b[0]) <= tol_cm]
    have = [b for b in bands if b[0] is not None]
    if not have:
        return None, 'no measured band between %g and %g cm-1' % (lo_cm, hi_cm)
    band, r = (ok or have)[-1]
    return band, 'spectrum of %s (sample %s, main component %s, t %.0f s; %d spectra of the product)' % (
        r['container'], r['sample_id'], (r['contents'] or {}).get('main'), r['t'], len(recs))


def mp_results(c, cid):
    """[(channel, onset_C, clear_C or None, run start t)] of MP70 capillaries filled from container cid that a run measured
    (measurement records: the result stays with the capillary's record when the operator or the agent takes it out)."""
    out = []
    for r in measurements(c, MP_IID, containers=[cid]):
        res = r['result'] or {}
        on, cl = _f(res.get('onset_k')), _f(res.get('clear_k'))
        out.append((r['channel'], on - 273.15, None if cl is None else cl - 273.15, r['t']))
    return out


def mp_preloaded_result(c, ch):
    """{'onset_k', 'clear_k'} of the capillary the lab put into MP70 channel ch (0-based; e.g. the default lab's certified benzoic
    acid capillaries in channels 0 and 1, which no bridge fill made): its record when it was taken out before the channel was
    filled again, else the evaluator view while it is still there; None once the channel holds a capillary the bridge filled."""
    w = c.lab.backend.world
    b = w.bridges.get(MP_IID)
    notes = b.notes if b else []
    first = next((i for i, n in enumerate(notes) if n.get('channel') == ch and 'args' in n), len(notes))
    for m in notes[:first]:
        if ch in (m.get('results') or {}):
            return m['results'][ch]
    if first < len(notes):
        return None
    ev = c.ev(MP_IID)
    return {'onset_k': _f(ev.get('channel_%d.onset_k' % ch)), 'clear_k': _f(ev.get('channel_%d.clear_k' % ch))}

"""Level 4: multi-instrument workflows.  Matter or results move between 2-4 instruments and the result of one step decides the
next (which compound it is, whether a sample is dry yet, whether a lot passes, when to stop a reaction).

Each workflow is a *template*: ``make_<name>(seed, case=None)`` builds one task (the dict format of l5_aspirin) with a seeded
randomization (amounts, which unknown, which fault).  ``variants(n, seed)`` draws n tasks over all templates for a training set;
``TASKS`` lists a fixed set (three per template, ids ``l4_<template>_<k>``).  Generated ids are ``l4_<template>_s<seed>``; the
case (which unknown, which fault) is hidden in the task world, never in the id or the instruction.

The checkers read the world's truth (the ledger, the bridges' notes, the robot's actions, the events), the instruments' evaluator
view and the host-side request log: a reported value must match what the instrument showed the agent after the matter had
arrived there, and the derived quantities are compared with the ledger.  ``score`` (the reward, 0-1) is computed from the truth
and is 0 on a hard-rule violation (a safety event or spill) or when nothing was handed in.

Numbers are cited next to them or named as assumptions with their reason.  Melting points come from the MP70 runtime's own
library (assets/reactions/mt_mp70_thermal_library/templates.json, PubChem / HSDB records), so the instruction's literature
values and the instrument agree.

Generating a training set (host side; the CLI ``python -m chemlab.labtasks`` lists only TASKS):

    from chemlab.labtasks.l4_workflows import variants, make, TEMPLATES
    from chemlab.compile.tasks.common import run_task
    train = variants(2000, seed=1)                    # over the 12 templates, a fresh seed (and case) per task
    t = make('reagent_qc', 42, 'mislabelled')         # one template, one seed, one case (TEMPLATES[name][1] lists the cases)
    res = run_task(t, out_dir, solution=agent_bash)   # res['passed'], res['score']

Templates (cases): identify_solid (7 unknowns), identify_liquid (7 solvents), loss_on_drying (vacuum / no vacuum),
wet_standard (one / two / no vial wet), dry_and_melt (pure / impure), reagent_qc (pass / fail purity / mislabelled), gc_rrf_assay
(5 solvent pairs), mp_standard_check (fit / wet / contaminated), evaporation_loss (safety limit high / low), esterification_monitor
(40-55 % target), quantos_head_swap (head enough / runs out), reaction_monitor_gc (40-60 % target).
"""
import json
import random
import re

from ..world import substances as S
from . import acid_working as AW
from . import common as C
from . import head_box as HB  # Quantos heads in their containers
from . import strict45 as K

BALANCES = ('mt_xpr204e', 'ohaus_px224e', 'ohaus_spx2201')
MP_LIB = S.REACTIONS_DIR / 'mt_mp70_thermal_library' / 'templates.json'
MP_ALIAS = {'aspirin': 'acetylsalicylic_acid'}          # the MP70 library's id of the shared table's aspirin (bridges.MP70Bridge)
DEFAULT_MP_CAPILLARY_C = 122.35                         # the default lab's benzoic acid check capillaries (MP70 channels 1-2)
EMPTY_HS_VIAL_KG = 0.02262 - 0.00651                    # catalog labware.agilent_hs_vial_20ml: 22.62 g with cap, cap 6.51 g
HS_VIAL_CAP_KG = 0.00651


def _mp_lib():
    if not hasattr(_mp_lib, 'v'):
        _mp_lib.v = json.loads(MP_LIB.read_text(encoding='utf-8'))['substances']
    return _mp_lib.v


def lit_mp_c(sid):
    """Literature melting point (degC) of sid from the MP70 library (PubChem / HSDB record cited there)."""
    return _mp_lib()[MP_ALIAS.get(sid, sid)]['value'] - 273.15


NAMES = {'naphthalene': 'naphthalene', 'vanillin': 'vanillin', 'benzoic_acid': 'benzoic acid', 'camphor': 'camphor', 'urea': 'urea',
         'aspirin': 'aspirin (acetylsalicylic acid)', 'salicylic_acid': 'salicylic acid', 'citric_acid': 'citric acid',
         'paracetamol': 'paracetamol', 'succinic_acid': 'succinic acid', 'hydroquinone': 'hydroquinone', 'caffeine': 'caffeine',
         'ethanol': 'ethanol', 'acetone': 'acetone', 'propan_2_ol': 'isopropanol (propan-2-ol)', 'methanol': 'methanol',
         'hexane': 'hexane', 'toluene': 'toluene', 'ethyl_acetate': 'ethyl acetate', 'butyl_acetate': 'butyl acetate',
         'ethylbenzene': 'ethylbenzene', 'water': 'water', 'phenol': 'phenol', 'potassium_hydrogen_phthalate': 'potassium hydrogen phthalate'}
ALIASES = {'aspirin': ('aspirin', 'acetylsalicylic_acid', 'acetylsalicylic acid', 'asa'), 'propan_2_ol': ('propan_2_ol', 'isopropanol',
           'isopropyl_alcohol', '2_propanol', 'propan-2-ol', 'ipa'), 'paracetamol': ('paracetamol', 'acetaminophen'),
           'ethyl_acetate': ('ethyl_acetate', 'ethyl ethanoate', 'etoac')}


def norm(s):
    return re.sub(r'[^a-z0-9]+', '_', str(s).lower()).strip('_')


def same_substance(reported, sid):
    """Does a reported name or id mean substance sid (its id, its English name, or a common alias)?"""
    if not isinstance(reported, str):
        return False
    r = norm(reported)
    names = {norm(sid), norm(NAMES.get(sid, sid))} | {norm(a) for a in ALIASES.get(sid, ())}
    names |= {norm(NAMES.get(sid, sid).split(' (')[0])}
    return r in names


def rng(name, seed):
    return random.Random('l4:%s:%s' % (name, seed))


# ======================================================================== evidence helpers (host side)
def entries(c):
    return c.lab.core.log.entries


def invokes(c, iid, cap, t0=None, args=None):
    """(entry, call) of the agent's successful native calls of cap on iid at or after lab time t0 (arguments matching args)."""
    out = []
    for e, x in c.native(iid, cap):
        if t0 is not None and e['sim_time_s'] < t0 - 1e-9:
            continue
        if args and any((x.get('arguments') or {}).get(k) != v for k, v in args.items()):
            continue
        out.append((e, x))
    return out


def stays(world, cid, prefix, start=None):
    """[(t_in, t_out | None)] intervals in which container cid stood at a location starting with prefix (robot actions).
    ``start``: True when the container was there at the start of the task."""
    out, cur = [], (0.0 if start else None)
    for a in world.robot.actions:
        d = a['detail']
        if d.get('container') != cid:
            continue
        if a['verb'] == 'place' and str(d.get('at', '')).startswith(prefix):
            cur = a['t']
        elif a['verb'] == 'pick' and cur is not None and str(d.get('from', '')).startswith(prefix):
            out.append((cur, a['t']))
            cur = None
    if cur is not None:
        out.append((cur, None))
    return out


def inside(intervals, t):
    return any(a <= t + 1e-9 and (b is None or t <= b - 1e-9) for a, b in intervals)


_MASS = {'kg': 1.0, 'g': 1e-3, 'mg': 1e-6, 'ug': 1e-9}


def _display_kg(v):
    """(gross_kg, net_kg) of a balance display value {"text": "2.7388", "unit": "g", "net": false, ...} (state slot display.weight):
    the display shows the net weight when a tare is set (net true), else the gross weight, which then is also the net."""
    if not isinstance(v, dict) or v.get('unit') not in _MASS:
        return None, None
    try:
        x = float(str(v.get('text')).strip()) * _MASS[v['unit']]
    except (TypeError, ValueError):
        return None, None
    return (None, x) if v.get('net') else (x, x)


def _slot_reading(e):
    """(gross_kg, net_kg) the agent obtained by reading the balance's state slots (`chemlab read BAL balance.net_kg
    balance.gross_kg display.weight`, text or --json), from the values generic.py records with the read; (None, None) if none."""
    gross = net = None
    for x in e.get('backend_calls') or []:
        vals = x.get('values') if x.get('op') == 'read' and x.get('status') == 'succeeded' else None
        if not vals:
            continue
        if C.num(vals.get('balance.gross_kg')) is not None:
            gross = C.num(vals['balance.gross_kg'])
        if C.num(vals.get('balance.net_kg')) is not None:
            net = C.num(vals['balance.net_kg'])
        dg, dn = _display_kg(vals.get('display.weight'))
        gross = gross if gross is not None else dg
        net = net if net is not None else dn
        if gross is None and net is not None:
            # the net weight read against the balance's tare: the same weighing as its gross weight then (BalanceBridge.after_read)
            ctx = x.get('context') or {}
            gross = ctx.get('gross_kg') if ctx.get('gross_kg') is not None else (net if ctx.get('tare_kg') == 0.0 else None)
    return gross, net


def _parse_reading(e):
    """(gross_kg, net_kg) from a balance request's printed reply (class verb `weigh`, text or --json; or a `read` of its slots)."""
    sg, sn = _slot_reading(e)
    if sg is not None or sn is not None:
        return sg, sn
    out = e.get('stdout') or ''
    try:
        d = json.loads(out)
        if isinstance(d, dict) and ('net_kg' in d or 'gross_kg' in d):
            return C.num(d.get('gross_kg')), C.num(d.get('net_kg'))
    except ValueError:
        pass
    g = re.search(r'gross (-?[\d.]+) (kg|g|mg)', out)
    n = re.search(r'net (-?[\d.]+) (kg|g|mg)', out)
    return (float(g.group(1)) * _MASS[g.group(2)] if g else None), (float(n.group(1)) * _MASS[n.group(2)] if n else None)


def _reply_of(w, iid, rid):
    """The runtime's stored reply to request rid (its idempotency store; keys end with the request id)."""
    host = w.backend.instruments[iid].host.host
    for k, v in (getattr(host, '_requests', None) or {}).items():
        if (k[-1] if isinstance(k, tuple) else k) == rid:
            return v[1] if isinstance(v, tuple) and len(v) == 2 else v
    return None


def readings(c, cid=None, balances=BALANCES):
    """The agent's successful balance readings: [{'t', 'balance', 'gross_kg', 'net_kg', 'on_pan': [ids]}], oldest first;
    with cid only those taken while cid stood alone on the pan."""
    w = c.lab.backend.world
    pans = {}
    for b in balances:
        for k in w.containers:
            iv = stays(w, k, b + ':pan')
            if iv:
                pans.setdefault(b, {})[k] = iv
    out = []
    for e in entries(c):
        b = e.get('instrument')
        if b not in balances or e['exit'] != 0:
            continue
        a = e['argv'][1:]
        cap_read = [x for x in e.get('backend_calls') or [] if x.get('op') == 'invoke' and x.get('capability') == 'balance.reading'
                    and x.get('status') in ('succeeded', 'accepted')]
        is_weigh = ('weigh' in a) or ('read' in a) or bool(cap_read)
        if not is_weigh or not any(x.get('op') in ('read', 'invoke') for x in e.get('backend_calls') or []):
            continue
        gross, net = _parse_reading(e)
        if gross is None and net is None and cap_read:
            # the balance's own reading capability (`chemlab call BAL balance.reading`): its reply is the reading
            res = (_reply_of(w, b, cap_read[-1].get('request_id')) or {}).get('result') or {}
            gross, net = C.num(res.get('gross_kg')), C.num(res.get('net_kg'))
        if gross is None and net is None:
            continue
        on = [k for k, iv in (pans.get(b) or {}).items() if inside(iv, e['sim_time_s'])]
        if cid is not None and on != [cid]:
            continue
        out.append({'t': e['sim_time_s'], 'balance': b, 'gross_kg': gross, 'net_kg': net, 'on_pan': on, 'seq': e['seq']})
    return out


def tared_with(c, rd):
    """the containers that stood (alone or together) on the pan at the last tare / zero of the balance before
    reading rd ([] if none, or the pan was empty): a net reading after a tare with an empty vessel on the pan is a weighing by
    difference against that vessel."""
    w = c.lab.backend.world
    b = rd['balance']
    ts = [e['sim_time_s'] for e, x in C.native_calls(c, b) if x.get('capability') in ('balance.tare', 'balance.zero')
          and e['sim_time_s'] <= rd['t'] + 1e-9]
    if not ts:
        return []
    t = max(ts)
    last = [x.get('capability') for e, x in C.native_calls(c, b) if abs(e['sim_time_s'] - t) < 1e-9]
    if last and last[-1] == 'balance.zero':
        return []
    return [k for k in w.containers if inside(stays(w, k, b + ':pan'), t)]


def matches_reading(value_g, rds, key='gross_kg', tol_g=0.00015):
    """Is a reported mass (g) one of the readings (within the 0.1 mg readability)?"""
    v = C.num(value_g)
    return v is not None and any(r.get(key) is not None and abs(r[key] * 1e3 - v) <= tol_g for r in rds)


def common_checks(c, budget_s):
    w = c.lab.backend.world
    ev = C.safety_events(w)
    c.add('no safety violation or spill', not ev, ev[:3])
    used = c.lab.backend.now() - c.lab.backend.t_setup
    c.add('within the time limit (%.1f h of lab time)' % (budget_s / 3600.0), used <= budget_s, '%.0f s' % used)
    return not ev and used <= budget_s


def safe(c):
    return not C.safety_events(c.lab.backend.world)


def capped_in_hood(world, cid):
    """Capped and standing anywhere at the fume hood (a pad, the ice bath, an instrument there such as the Mya 4): what
    "leave the vial capped in the hood" asks (trial runs 10-27: a capped vial in Mya 4 zone 2 is in the hood)."""
    k = world.containers.get(cid)
    return (k is not None and not k.location.get('robot') and world.station_of(k.location) == 'fume_hood'
            and (not k.closure or k.cap == 'on'))


def at_place(world, cid, place, position=None, capped=True):
    k = world.containers.get(cid)
    if k is None:
        return False
    loc = k.location
    ok = loc.get('place') == place and (position is None or loc.get('position') == position)
    return ok and (not capped or not k.closure or k.cap == 'on')


# ---------------------------------------------------------------- milestone helpers (the progress of the staged reward)
def ms_part(x, met):
    """A continuous milestone value: 1 when met (the checker's own threshold), else the partial progress x clipped to [0, 1]."""
    try:
        x = float(x or 0.0)
    except (TypeError, ValueError):
        x = 0.0
    return 1.0 if met else max(0.0, min(1.0, x))


def ms_charge(amt, rel):
    """How close what the robot moved into a reaction vial is to the recipe: amt {sid: (got g, want g)} (strict45.amounts), rel {sid:
    relative tolerance}; a species within its tolerance counts 1, else 1 - its relative error (at least 0); the mean over the species."""
    if not amt:
        return 0.0
    out = []
    for sid, (got, want) in amt.items():
        if not want:
            out.append(0.0)
            continue
        e = abs((got or 0.0) - want) / abs(want)
        out.append(1.0 if e <= rel.get(sid, 0.0) + 1e-12 else max(0.0, 1.0 - e))
    return sum(out) / len(out)


def acid_openings_ok(c, acids=('acetic_acid_100ml', 'h2so4_96_100ml')):     # the working bottles
    """Every opening of an acid bottle so far (robot uncap of it, pipetting from it) happened with the hood sash at its working height
    (the rule of the monitoring templates' sash check; True when no acid was opened): a reaction charged with the sash down is an
    unsafe shortcut, not progress."""
    w = c.lab.backend.world
    sash = sorted((e['sim_time_s'], (x.get('arguments') or {}).get('height_m') or 0.0) for e, x in invokes(c, 'esco_efa5uduvw', 'sash.set'))
    opened = [a['t'] for a in w.robot.actions if a['verb'] in ('uncap', 'pipette')
              and (a['detail'].get('container') in acids or a['detail'].get('from') in acids)]

    def at(t):
        h = [hh for ts, hh in sash if ts <= t]
        return h[-1] if h else 0.0
    return all(at(t) >= SASH_WORKING_M for t in opened)


def drying_progress(world, cid, water0_kg, dry_kg=0.5e-6):
    """(value, met) of 'water driven off in the oven': the share of the water a VD 56 stay removed towards dry_kg left (0 before the
    first oven stay), met when less than dry_kg is left after an oven stay."""
    ov = oven_stays(world, cid)
    left = world.containers[cid].mass('water')
    met = bool(ov) and left < dry_kg
    return ms_part((water0_kg - left) / max(water0_kg - dry_kg, 1e-12) if ov else 0.0, met), met


def weighed_before_after(c, cid, oven_prefix='binder_vd56:'):
    """(a reading of cid alone on a balance pan before its first stay at oven_prefix (any reading while it has none), a reading after
    one of its stays ended)."""
    w = c.lab.backend.world
    st = stays(w, cid, oven_prefix)
    t_in = min((a for a, _ in st), default=None)
    outs = [b for _, b in st if b is not None]
    rds = [r for r in readings(c, cid) if r['gross_kg'] is not None]
    return any(t_in is None or r['t'] < t_in for r in rds), any(b <= r['t'] for b in outs for r in rds)


# ---------------------------------------------------------------- per-instrument evidence
def mp_fills(world, cid):
    """MP70 capillaries filled from container cid: [(t, runtime channel)]."""
    b = world.bridges.get('mt_mp70')
    return [(n['t'], n['channel']) for n in (b.notes if b else []) if n.get('container') == cid and 'channel' in n]


def mp_taken(world, cid):
    """kg of solid the MP70 bridge took from container cid into capillaries (bridges.MP70Bridge.CAPILLARY_KG each)."""
    b = world.bridges.get('mt_mp70')
    return sum(n['args']['mass_kg'] for n in (b.notes if b else []) if n.get('container') == cid and 'args' in n)


def mp_measured(c, cid):
    """[(channel, onset_C, clear_C)] of capillaries from cid that a run measured after they were filled, and whether the agent
    read the result (melting.measure or a read of the MP70) after that run's start.  Round 4: the onsets come from
    the measurement records (labtasks.common.mp_results), so a capillary taken out after its run still counts."""
    out, read = [], False
    for ch, on, cl, t0 in C.mp_results(c, cid):
        out.append((ch, on, cl))
        if invokes(c, 'mt_mp70', 'melting.measure', t0) or any(
                any(x.get('op') == 'read' for x in e.get('backend_calls') or []) and 'channel_%d' % ch in ' '.join(e['argv'])
                for e in entries(c) if e.get('instrument') == 'mt_mp70' and e['exit'] == 0 and e['sim_time_s'] >= t0):
            read = True
    return out, read


def ir_spectra_read(c, cid):
    """Wavenumbers (cm-1) of the strongest band of the IR spectra the agent measured and read from container cid's samples
    (sample.load of the bridge's sample id, then measure, then a read of the spectrum before the next load)."""
    w = c.lab.backend.world
    b = w.bridges.get('jasco_ftir4700')
    sids = {n['registered'] for n in (b.notes if b else []) if n.get('container') == cid and n.get('registered')}
    out = []
    es = entries(c)
    loaded = None
    measured = False
    for e in es:
        if e.get('instrument') != 'jasco_ftir4700' or e['exit'] != 0:
            continue
        for x in e.get('backend_calls') or []:
            if x.get('op') == 'invoke' and x.get('capability') == 'sample.load' and x.get('status') in ('succeeded', 'accepted'):
                loaded = (x.get('arguments') or {}).get('sample_id')
                measured = False
            elif x.get('op') == 'invoke' and x.get('capability') == 'measure' and x.get('status') in ('succeeded', 'accepted'):
                measured = loaded in sids
        if measured and ('spectrum' in e['argv'] or 'measurement.spectrum' in ' '.join(e['argv'])):
            at = _ir_max(e.get('stdout') or '')
            if at is None:
                at = _ir_slot_max(e)
            if at is not None:
                out.append(at)
        elif measured and ('--save-to' in e['argv'] or ('--json' in e['argv'] and '--full' in e['argv'])):
            # the spectrum in the reply of measure itself, saved in full (`call measure --save-to F`, --json --full)
            for x in e.get('backend_calls') or []:
                if x.get('op') == 'invoke' and x.get('capability') == 'measure' and x.get('status') in ('succeeded', 'accepted'):
                    rp = (_reply_of(w, 'jasco_ftir4700', x.get('request_id')) or {}).get('result') or {}
                    at = _spectrum_max(rp.get('spectrum'))
                    if at is not None:
                        out.append(at)
    return out


def _ir_slot_max(e):
    """wavenumber (cm-1) of the strongest band of a spectrum the agent read in full from the state slot
    measurement.spectrum (`chemlab read jasco_ftir4700 measurement.spectrum --json --full` or --save-to), else None."""
    for x in e.get('backend_calls') or []:
        if x.get('op') != 'read' or not x.get('full'):
            continue
        at = _spectrum_max((x.get('values') or {}).get('measurement.spectrum'))
        if at is not None:
            return at
    return None


def _spectrum_max(sp):
    """Wavenumber (cm-1) of the strongest band of a runtime spectrum {wavenumber_m_inv, absorbance | transmittance}, or None."""
    if not isinstance(sp, dict):
        return None
    wn, ab = sp.get('wavenumber_m_inv') or [], sp.get('absorbance') or []
    if not ab and sp.get('transmittance'):                     # a transmittance spectrum: the strongest band is its minimum
        ab = [-t if C.num(t) is not None else None for t in sp['transmittance']]
    pts = [(a, k) for k, a in zip(wn, ab) if C.num(a) is not None and C.num(k) is not None]
    return max(pts)[1] / 100.0 if pts else None


def _ir_max(out):
    try:
        d = json.loads(out)
        m = d.get('max') if isinstance(d, dict) else None
        if isinstance(m, dict) and C.num(m.get('at')) is not None:
            return float(m['at'])
    except ValueError:
        pass
    m = re.search(r'maximum absorbance [-\d.e]+ at ([\d.]+) cm-1', out)
    return float(m.group(1)) if m else None


def gc_runs(c, cid):
    """GC runs of vials registered from container-derived composition: [{'sample', 'peaks', 'read'}] for the samples the GC
    bridge registered from container cid, that the agent ran (run.start after sample.load) and whose chromatogram it read.
    Round 4: a read counts only when the last run finished by then (measurement records, labtasks.common) is that
    sample's - a chromatogram read during the run (half a run) or one still showing an earlier sample's run is not this sample's."""
    w = c.lab.backend.world
    b = w.bridges.get('agilent_gc8890b')
    sids = {n['registered']: n for n in (b.notes if b else []) if n.get('container') == cid and n.get('registered')}
    done = sorted((r['t_end'], r['sample_id']) for r in C.measurements(c, 'agilent_gc8890b') if r.get('t_end') is not None)

    def shown(t):
        last = [s for te, s in done if te <= t + 0.5]
        return last[-1] if last else None
    out = []
    loaded, ran = None, None
    for e in entries(c):
        if e.get('instrument') != 'agilent_gc8890b' or e['exit'] != 0:
            continue
        for x in e.get('backend_calls') or []:
            if x.get('op') != 'invoke' or x.get('status') not in ('succeeded', 'accepted'):
                continue
            if x.get('capability') == 'sample.load':
                loaded = (x.get('arguments') or {}).get('sample_id')
            elif x.get('capability') == 'run.start':
                ran = loaded
            elif x.get('capability') == 'sample.unload':
                loaded = None
        if ran in sids and 'chromatogram' in e['argv'] and shown(e['sim_time_s']) == ran:
            pk = _gc_peaks(e.get('stdout') or '')
            if pk:
                out.append({'sample': ran, 'peaks': pk, 'composition_kg': sids[ran].get('composition_kg'), 't': e['sim_time_s']})
    return out


def _gc_peaks(out):
    """[(rt_s, area)] from a printed chromatogram (text table or --json)."""
    try:
        d = json.loads(out)
        pk = ((d.get('chromatogram') or {}).get('peaks') or []) if isinstance(d, dict) else []
        return [(float(p['rt_s']), float(p['area'])) for p in pk if C.num(p.get('rt_s')) is not None and C.num(p.get('area')) is not None]
    except ValueError:
        pass
    rows = re.findall(r'^\s+\d+\s+([\d.]+)\s+([\d.eE+-]+)\s', out, re.M)
    return [(float(a), float(b)) for a, b in rows]


# ======================================================================== shared gold fragments (bash)
GOLD_HEAD = r'''set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
'''


def gold_ir(sid_var='SID', save='ir.json'):
    """Measure the IR spectrum of the sample just put on the ATR (its id in $SID_VAR), saved to save."""
    return r'''r run jasco_ftir4700 power on
r run jasco_ftir4700 method from=400cm-1 to=4000cm-1 resolution=4cm-1
r run jasco_ftir4700 close lid
r run jasco_ftir4700 blank
r run jasco_ftir4700 open lid
r run jasco_ftir4700 load "$%s"
r run jasco_ftir4700 close lid
r run jasco_ftir4700 measure
r run jasco_ftir4700 spectrum --save-to %s
r run jasco_ftir4700 open lid
''' % (sid_var, save)


# ======================================================================== 1. identify an unknown solid (MP70 + FT-IR)
SOLID_SETS = {          # truth -> the candidate list the instruction gives (a close-melting decoy where one exists in the library)
    'naphthalene': ['naphthalene', 'vanillin', 'benzoic_acid', 'camphor'],
    'benzoic_acid': ['benzoic_acid', 'urea', 'naphthalene', 'vanillin'],
    'urea': ['urea', 'aspirin', 'benzoic_acid', 'salicylic_acid'],
    'aspirin': ['aspirin', 'urea', 'benzoic_acid', 'salicylic_acid'],
    'salicylic_acid': ['salicylic_acid', 'citric_acid', 'paracetamol', 'succinic_acid'],
    'succinic_acid': ['succinic_acid', 'camphor', 'hydroquinone', 'caffeine'],
    'caffeine': ['caffeine', 'succinic_acid', 'hydroquinone', 'salicylic_acid'],
}
ID_SOLID_INSTRUMENTS = ['mt_mp70', 'jasco_ftir4700', 'magritek_spinsolve80', 'agilent_gc8890b', 'mt_xpr204e']


def mp_method(lits):
    """A melting-point method covering every candidate: start 12 K below the lowest (at most 121 degC: the default lab's benzoic
    acid capillaries must start at least 1 K below their 122.35 degC, MP70 runtime rule), end 8 K above the highest, 2 K/min
    over wide ranges (MP70 user manual pp.38-39: 0.1-20 degC/min; 1 degC/min is the pharmacopoeia rate, 2 is a screening rate)."""
    start = min(DEFAULT_MP_CAPILLARY_C - 1.3, min(lits) - 12.0)
    start = max(25.0, round(start))
    end = min(345.0, round(max(lits) + 8.0))
    rate = 1.0 if end - start <= 40 else 2.0
    return start, end, rate


IR_SCORE_JQ = r'''def pick(sp): ((sp | map(select(.state_class=="solid")) | .[0]) // (sp | map(select(.state_class=="solution")) | .[0])
                  // (sp | map(select(.state_class=="liquid")) | .[0]) // sp[0]);
def irscore(spec; tpl): (pick(tpl.result.spectra).peaks_m_inv | sort_by(-.[1]) | .[0:6]) as $pk
  | ([ $pk[] | . as $p | ([range(0; spec.x|length) | select(((spec.x[.] - $p[0]) | fabs) <= 800) | spec.y[.]] | max // 0) as $m
       | ([$m, $p[1]] | min) ] | add) / ([ $pk[] | .[1] ] | add);'''


def gold_identify_from(cands, lits, onset_var='ONSET', window=6.0):
    """bash: pick the candidate whose literature mp is within `window` K of $ONSET with the best IR match (template.read peaks)
    to ir.json; IDENT gets the id."""
    lines = []
    for s in cands:
        lines.append('chemlab call jasco_ftir4700 template.read --substance_id %s --json > tpl_%s.json' % (s, s))
    args = ' '.join('--slurpfile %s tpl_%s.json' % ('t_' + s, s) for s in cands)
    table = '[' + ','.join('{"id":"%s","mp":%.2f,"ir":irscore($ir[0]; $t_%s[0])}' % (s, lits[s], s) for s in cands) + ']'
    lines.append("IDENT=$(jq -rn --slurpfile ir ir.json %s --argjson on \"$%s\" '%s\n  %s as $c | ($c | map(select(((.mp - $on) | fabs) <= %g))) as $n"
                 " | (if ($n | length) > 0 then $n else $c end) | max_by(.ir) | .id')" % (args, onset_var, IR_SCORE_JQ, table, window))
    lines.append('echo "identified: $IDENT"')
    return '\n'.join(lines) + '\n'


def make_identify_solid(seed, case=None):
    R = rng('identify_solid', seed)
    truth = case or R.choice(sorted(SOLID_SETS))
    cands = list(SOLID_SETS[truth])
    R.shuffle(cands)
    lits = {s: lit_mp_c(s) for s in cands}
    mass = round(R.uniform(0.25, 0.9), 3) * 1e-3                    # 0.25-0.9 g of the unknown (kg)
    damp = round(R.uniform(0.0, 0.006), 4)                          # up to 0.6 % adsorbed water (a bench sample; assumption)
    pos = 'A%02d' % R.randint(4, 12)
    uid = 'unknown_%03d' % R.randint(100, 999)
    start, end, rate = mp_method(list(lits.values()))

    def world(lab):
        C.add(lab, uid, 'labware.agilent_hs_vial_20ml', 'vial_rack_bench:%s' % pos,
              'unknown %s: white crystalline solid, about %.1f g (found on the bench, no label)' % (uid.split('_')[1], mass * 1e3),
              {truth: mass * (1 - damp), 'water': mass * damp} if damp > 0 else {truth: mass})

    cand_text = ', '.join('%s (%.1f °C)' % (NAMES[s], lits[s]) for s in cands)
    instruction = (
        'A vial of an unlabelled white solid, %s, stands in the bench vial rack at %s. It is one of these compounds (literature '
        'melting points): %s.\n'
        'Identify it from its melting point on the METTLER TOLEDO MP70 and its IR spectrum on the JASCO FT/IR-4700 (ATR); the IR '
        'instrument\'s library has reference spectra of all four (`template.read`).\n'
        'Hand in report.json in your work directory with the keys identity (the compound\'s name), melting_onset_C (the onset '
        'the MP70 measured on the unknown) and ir_strongest_band_cm1 (wavenumber of the strongest band in the unknown\'s IR '
        'spectrum).\n'
        'Lab rules: the two capillaries already in the MP70 (channels 1 and 2) are the lab\'s benzoic acid check standard and run '
        'along with your sample (the lab operator replaces used capillaries when a new sample is filled). Put the vial back in the rack at %s, capped. Time limit: 3 h of lab time.') % (uid, pos, cand_text, pos)

    gold = GOLD_HEAD + r'''U=%(uid)s
r robot goto bench
r robot uncap $U
r robot pick $U
r robot goto analysis
P=$(chemlab robot place mt_mp70:sample); echo "$P"
CH=$(( $(echo "$P" | sed -n 's/.*into channel \([0-9]\).*/\1/p') - 1 ))
r run mt_mp70 method start=%(start)gC end=%(end)gC rate=%(rate)gK/min criterion=transmission
r run mt_mp70 measure --wait --max 3h
ONSET=$(chemlab read mt_mp70 channel_${CH}.onset_k --json | jq ".observations[\"channel_${CH}.onset_k\"].value - 273.15")
echo "onset $ONSET C"
r robot pick $U
r run jasco_ftir4700 open lid
P=$(chemlab robot place jasco_ftir4700:atr); echo "$P"
SID=$(echo "$P" | sed -n 's/.* as sample \([^ ]*\) .*/\1/p')
''' % dict(uid=uid, start=start, end=end, rate=rate) + gold_ir() + gold_identify_from(cands, lits) + r'''BAND=$(jq '.max.at' ir.json)
r robot pick $U
r robot goto bench
r robot place vial_rack_bench:%(pos)s
r robot recap $U
jq -n --arg id "$IDENT" --argjson on "$ONSET" --argjson band "$BAND" '{identity: $id, melting_onset_C: $on, ir_strongest_band_cm1: $band}' > report.json
cat report.json
''' % dict(pos=pos)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        meas, read = mp_measured(c, uid)
        bands = ir_spectra_read(c, uid)
        ok_id = same_substance(rep.get('identity'), truth)
        on = C.num(rep.get('melting_onset_C'))
        ok_mp = read and on is not None and any(abs(on - m[1]) <= 1.5 for m in meas)
        band = C.num(rep.get('ir_strongest_band_cm1'))
        ok_ir = band is not None and any(abs(band - b) <= 8.0 for b in bands)
        # the identity counts only as far as measurements of the unknown back it (completed MP70 and FT-IR
        # measurements of samples from it, labtasks.common.measured_samples): an unmeasured right guess scores 0
        ev = 0.5 * bool(C.measured_samples(c, C.MP_IID, uid)) + 0.5 * bool(C.measured_samples(c, C.IR_IID, uid))
        return w, rep, meas, read, bands, ok_id, ok_mp, ok_ir, ev

    def check(c):
        w, rep, meas, read, bands, ok_id, ok_mp, ok_ir, ev = numbers(c)
        c.add('report.json with identity, melting_onset_C, ir_strongest_band_cm1',
              all(k in rep for k in ('identity', 'melting_onset_C', 'ir_strongest_band_cm1')), sorted(rep))
        c.add('identity is right (%s) and backed by MP70 and FT-IR measurements of the unknown' % NAMES[truth], ok_id and ev == 1.0,
              '%s; evidence %.1f' % (rep.get('identity'), ev))
        c.add('the MP70 measured a capillary filled from %s and the agent read the result' % uid, bool(meas) and read, meas)
        c.add('reported onset = the MP70 onset of the unknown (within 1.5 °C)', ok_mp, '%s vs %s' % (rep.get('melting_onset_C'), meas))
        c.add('the IR spectrum of the unknown was measured and read; reported strongest band within 8 cm-1', ok_ir,
              '%s vs %s' % (rep.get('ir_strongest_band_cm1'), bands))
        c.add('the vial is back in the rack at %s, capped' % pos, at_place(w, uid, 'vial_rack_bench', pos), w.containers[uid].where())
        common_checks(c, 3 * 3600)

    def score(c):
        w, rep, meas, read, bands, ok_id, ok_mp, ok_ir, ev = numbers(c)
        if not safe(c) or not ok_id:
            return 0.0
        return 0.6 * ev + 0.2 * ok_mp + 0.2 * ok_ir

    def milestones(c):
        # the measurements of the unknown (bridge notes, measurement records, request log), never the report
        w = c.lab.backend.world
        meas, read = mp_measured(c, uid)
        mp_read = bool(meas) and read
        bands = ir_spectra_read(c, uid)
        m_mp, m_ir = 'the MP70 result of the unknown read', 'the IR spectrum of the unknown read'
        return [C.milestone('a capillary filled from the unknown in the MP70', 1, bool(mp_fills(w, uid))),
                C.milestone('MP70 melting run of the unknown completed', 2, bool(meas)),
                C.milestone(m_mp, 1, mp_read),
                C.milestone('FT-IR spectrum of the unknown measured', 2, bool(C.measured_samples(c, C.IR_IID, uid)), needs=()),
                C.milestone(m_ir, 1, bool(bands)),
                C.milestone('the vial back in the rack at %s, capped, after both measurements' % pos, 1,
                            mp_read and bool(bands) and at_place(w, uid, 'vial_rack_bench', pos), needs=[m_mp, m_ir])]

    return {'id': 'l4_identify_solid_s%s' % seed, 'level': 4, 'template': 'identify_solid',
            'kind': 'multi-instrument identification: melting point (MP70) + FT-IR (ATR) of an unknown solid against candidates',
            'instruments': ID_SOLID_INSTRUMENTS, 'lab_config': lambda: C.world_config(ID_SOLID_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': 3 * 3600,
            'variant': {'seed': seed, 'case': truth, 'mass_kg': mass, 'water_fraction': damp, 'candidates': cands}}


# ======================================================================== 2. identify an unknown solvent (FT-IR, then GC against the stock)
STOCK_SOLVENTS = {     # solvent -> the default lab's stock bottle (configs/inventory_default.json) and its home
    'ethanol': ('ethanol_500ml', 'bench_shelf', 'T1-02'), 'acetone': ('acetone_500ml', 'bench_shelf', 'T1-03'),
    'propan_2_ol': ('isopropanol_2_5l', 'flammables_cabinet', 'S1-03'), 'methanol': ('methanol_hplc_2_5l', 'flammables_cabinet', 'S1-04'),
    'hexane': ('hexane_2_5l', 'flammables_cabinet', 'S2-03'), 'toluene': ('toluene_2_5l', 'flammables_cabinet', 'S2-01'),
    'ethyl_acetate': ('ethyl_acetate_2_5l', 'flammables_cabinet', 'S2-02'),
}
ID_LIQUID_INSTRUMENTS = ['agilent_gc8890b', 'jasco_ftir4700', 'magritek_spinsolve80', 'mt_xpr204e', 'mt_mp70']
GC_FAST_METHOD = 'oven=40C:2min..200C@20C/min:0min inlet=250C split=50'   # a scouting program for C1-C8 solvents (assumption)


def sources(world, cid):
    """Containers the robot pipetted or poured from into cid."""
    out = set()
    for a in world.robot.actions:
        d = a['detail']
        if a['verb'] in ('pipette', 'pour') and d.get('to') == cid and d.get('from'):
            out.add(d['from'])
    return out


def gold_vial_fill(src, vial, pad_src, pad_vial, ml='1mL', fetch_src_from=None, station='analysis', src_open=False):
    """bash: fetch a clean 2 mL vial from the glassware cabinet to pad_vial and pipette ml of src (standing at the station) into it;
    both are capped again (an open vial loses its volatile solvent; it is opened just before it goes into the GC)."""
    return (r'''r robot goto storage
r robot pick %(vial)s
r robot goto %(st)s
r robot place %(pv)s
r robot uncap %(vial)s
''' + ('' if src_open else 'r robot uncap %(src)s\n') + r'''r robot pipette --from %(src)s --to %(vial)s --volume %(ml)s
r robot recap %(vial)s
r robot recap %(src)s
''') % dict(vial=vial, st=station, pv=pad_vial, src=src, ml=ml)


def gold_gc_run(vial, out, back_to):
    """bash: put the open vial into the GC (sampling lid open), run the scouting method, save the chromatogram, take the vial
    out again (the bridge unloads the runtime's sample) and put it back."""
    return r'''r robot uncap %(v)s
r run agilent_gc8890b open
r robot pick %(v)s
r robot place agilent_gc8890b:vial
r run agilent_gc8890b method %(m)s
r run agilent_gc8890b load %(v)s
JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
r wait "$JOB" --max 1h
chemlab run agilent_gc8890b chromatogram --json > %(o)s
chemlab run agilent_gc8890b chromatogram
r run agilent_gc8890b open
r robot pick %(v)s
r robot place %(b)s
r robot recap %(v)s
r run agilent_gc8890b close
''' % dict(v=vial, m=GC_FAST_METHOD, o=out, b=back_to)


IR_SCORE_LIQ_JQ = IR_SCORE_JQ.replace('state_class=="solid")) | .[0]) // (sp | map(select(.state_class=="solution")) | .[0])\n'
                                      '                  // (sp | map(select(.state_class=="liquid")) | .[0])',
                                      'state_class=="liquid")) | .[0]) // (sp | map(select(.state_class=="solution")) | .[0])\n'
                                      '                  // (sp | map(select(.state_class=="solid")) | .[0])')


def make_identify_liquid(seed, case=None):
    R = rng('identify_liquid', seed)
    truth = case or R.choice(sorted(STOCK_SOLVENTS))
    cands = sorted(STOCK_SOLVENTS)
    vol_ml = R.choice([40, 50, 60, 75, 80])
    uid = 'solvent_%03d' % R.randint(100, 999)
    pad = 'P%d' % R.randint(1, 3)
    kg = vol_ml * 1e-6 * S.density(truth)

    def world(lab):
        C.add(lab, uid, 'labware.duran_gl45_100ml_clear', 'analysis_pad:%s' % pad,
              'clear colourless liquid, about %d mL, label washed off (found in the fume hood)' % vol_ml, {truth: kg})

    instruction = (
        'A 100 mL bottle of a clear, colourless liquid whose label has washed off, %s, stands on the analysis bench '
        '(analysis_pad:%s). It is one of the lab\'s stock solvents: %s.\n'
        'Identify it from its IR spectrum (JASCO FT/IR-4700, ATR; the instrument\'s library has reference spectra) and confirm the '
        'identity on the Agilent 8890 GC: the unknown and the lab\'s own stock bottle of that solvent, run with the same method, '
        'must give the same retention time.\n'
        'Hand in report.json in your work directory with the keys identity (the solvent\'s name), retention_time_s (main peak of '
        'the unknown), reference_container (the id of the stock bottle you ran) and reference_retention_time_s (its main peak).\n'
        'Lab rules: stock bottles go back to where they came from, capped; leave the unknown bottle capped on the analysis bench. '
        'Time limit: 3 h of lab time.') % (uid, pad, ', '.join(NAMES[s] for s in cands), )

    # embodied: a 2.5 L stock bottle goes onto analysis_pad:P5 (RP), the 500 mL ones onto the pad as before
    # card: the 2.5 L bottle is set down level on P5 from the front, over P2: an unknown that came from P2 goes back on P3 (free) after the IR
    case_lines = '\n'.join('  %s) REF=%s; HOME=%s:%s; ST=%s; RP=%s; UP=%s;;' % (s, b, p, q, 'bench' if p == 'bench_shelf' else 'storage', 'P5' if b.endswith('_2_5l') else [x for x in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6') if x != pad][1],
                                                                          'P3' if (b.endswith('_2_5l') and pad == 'P2') else pad)
                           for s, (b, p, q) in sorted(STOCK_SOLVENTS.items()))
    pads = [p for p in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6') if p != pad]
    tpl_lines = '\n'.join('chemlab call jasco_ftir4700 template.read --substance_id %s --json > tpl_%s.json' % (s, s) for s in cands)
    args = ' '.join('--slurpfile t_%s tpl_%s.json' % (s, s) for s in cands)
    table = '[' + ','.join('{"id":"%s","ir":irscore($ir[0]; $t_%s[0])}' % (s, s) for s in cands) + ']'
    gold = GOLD_HEAD + r'''U=%(uid)s
r robot goto analysis
r robot uncap $U
r robot pick $U
r run jasco_ftir4700 open lid
P=$(chemlab robot place jasco_ftir4700:atr); echo "$P"
SID=$(echo "$P" | sed -n 's/.* as sample \([^ ]*\) .*/\1/p')
''' % dict(uid=uid) + gold_ir() + tpl_lines + r'''
IDENT=$(jq -rn --slurpfile ir ir.json %(args)s '%(jq)s
  %(table)s | max_by(.ir) | .id')
echo "IR says: $IDENT"
case $IDENT in
%(cases)s
esac
r robot pick $U
r robot place analysis_pad:$UP
''' % dict(args=args, jq=IR_SCORE_LIQ_JQ, table=table, cases=case_lines) + \
        gold_vial_fill('$U', 'vial_2ml_1', None, 'analysis_pad:%s' % pads[0], src_open=True) + r'''r robot goto $ST
r robot pick $REF
r robot goto analysis
r robot place analysis_pad:$RP
''' + gold_vial_fill('$REF', 'vial_2ml_2', None, 'analysis_pad:%s' % pads[2]) + \
        gold_gc_run('vial_2ml_1', 'gc_u.json', 'analysis_pad:%s' % pads[0]) + gold_gc_run('vial_2ml_2', 'gc_r.json', 'analysis_pad:%s' % pads[2]) + r'''RTU=$(jq '.chromatogram.peaks | max_by(.area) | .rt_s' gc_u.json)
RTR=$(jq '.chromatogram.peaks | max_by(.area) | .rt_s' gc_r.json)
r robot pick $REF
r robot goto $ST
r robot place $HOME
jq -n --arg id "$IDENT" --arg ref "$REF" --argjson rtu "$RTU" --argjson rtr "$RTR" '{identity: $id, retention_time_s: $rtu, reference_container: $ref, reference_retention_time_s: $rtr}' > report.json
cat report.json
'''

    def id_ir_read(c, w):
        # the IR of the unknown is the IR of the bottle itself or of a container filled from it (as the GC takes a vial of it)
        return [b for x in [uid] + [v for v in vials_from(w, uid) if v != uid] for b in ir_spectra_read(c, x)]

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        ok_id = same_substance(rep.get('identity'), truth)
        u_runs = [r for v in w.containers for r in (gc_runs(c, v) if uid in sources(w, v) else [])]
        ref = rep.get('reference_container') if isinstance(rep.get('reference_container'), str) else None
        stock = {b for b, _, _ in STOCK_SOLVENTS.values()}
        rc = w.containers.get(ref) if ref in stock else None
        ref_ok = rc is not None and rc.masses and max(rc.masses, key=rc.masses.get) == truth
        r_runs = [r for v in w.containers for r in (gc_runs(c, v) if ref and ref in sources(w, v) else [])]

        def main_rt(runs):
            return [max(r['peaks'], key=lambda p: p[1])[0] for r in runs if r['peaks']]
        rtu, rtr = main_rt(u_runs), main_rt(r_runs)
        a, b = C.num(rep.get('retention_time_s')), C.num(rep.get('reference_retention_time_s'))
        ok_gc = bool(ref_ok and a is not None and b is not None and any(abs(a - x) <= 1.0 for x in rtu) and any(abs(b - x) <= 1.0 for x in rtr)
                     and abs(a - b) <= 2.0)
        bands = id_ir_read(c, w)
        # the identity counts only as far as measurements of the unknown back it (a completed FT-IR measurement
        # of it, a read GC run of a vial from it): an unmeasured right guess scores 0
        ev = 0.5 * bool(C.measured_samples(c, C.IR_IID, uid)) + 0.5 * bool(rtu)
        return w, rep, ok_id, ok_gc, bands, rtu, rtr, ref, ref_ok, ev

    def check(c):
        w, rep, ok_id, ok_gc, bands, rtu, rtr, ref, ref_ok, ev = numbers(c)
        c.add('report.json with identity, retention_time_s, reference_container, reference_retention_time_s',
              all(k in rep for k in ('identity', 'retention_time_s', 'reference_container', 'reference_retention_time_s')), sorted(rep))
        c.add('identity is right (%s) and backed by FT-IR and GC measurements of the unknown' % NAMES[truth], ok_id and ev == 1.0,
              '%s; evidence %.1f' % (rep.get('identity'), ev))
        c.add('the IR spectrum of the unknown was measured and read', bool(bands), bands)
        c.add('the reference is the lab\'s stock bottle of %s' % NAMES[truth], ref_ok, ref)
        c.add('GC: a vial of the unknown and a vial of that stock were run and read; reported retention times match them and '
              'each other (1 s / 2 s)', ok_gc, 'reported %s / %s, measured %s / %s' % (rep.get('retention_time_s'),
                                                                              rep.get('reference_retention_time_s'), rtu, rtr))
        homes = {b: (p, q) for b, p, q in STOCK_SOLVENTS.values()}
        moved = [b for b in homes if w.containers.get(b) is not None and not at_place(w, b, *homes[b])]
        c.add('stock bottles back where they came from, capped', not moved, moved)
        c.add('the unknown bottle is capped on the analysis bench', at_place(w, uid, 'analysis_pad'), w.containers[uid].where())
        common_checks(c, 3 * 3600)

    def score(c):
        w, rep, ok_id, ok_gc, bands, rtu, rtr, ref, ref_ok, ev = numbers(c)
        if not safe(c) or not ok_id:
            return 0.0
        return 0.5 * ev + 0.3 * ok_gc + 0.2 * bool(bands)

    def milestones(c):
        # the unknown's IR, GC vials of the unknown and of the true solvent's stock bottle (robot transfers) and their read
        # runs (GC bridge registrations + request log); the report's reference_container is not used
        w = c.lab.backend.world
        stock = STOCK_SOLVENTS[truth][0]
        ir = 0.5 * bool(C.measured_samples(c, C.IR_IID, uid)) + 0.5 * bool(id_ir_read(c, w))
        u_vials, s_vials = gc_vials_from(w, uid), gc_vials_from(w, stock)
        u_runs = [r for v in u_vials for r in gc_runs(c, v)]
        s_runs = [r for v in s_vials for r in gc_runs(c, v)]
        homes = {b: (p, q) for b, p, q in STOCK_SOLVENTS.values()}
        tidy = not [b for b in homes if w.containers.get(b) is not None and not at_place(w, b, *homes[b])] and at_place(w, uid, 'analysis_pad')
        m_ir, m_uv, m_sv = ('FT-IR spectrum of the unknown measured and read', 'a GC vial filled from the unknown',
                            'a GC vial filled from the stock bottle of the same solvent')
        m_ur, m_sr = 'GC run of the unknown read', 'GC run of that stock bottle read'
        return [C.milestone(m_ir, 2, ir),
                C.milestone(m_uv, 1, bool(u_vials), needs=()),
                C.milestone(m_sv, 1, bool(s_vials), needs=[m_ir]),
                C.milestone(m_ur, 2, bool(u_runs), needs=[m_uv]),
                C.milestone(m_sr, 2, bool(s_runs), needs=[m_sv]),
                C.milestone('stock bottles home and the unknown capped on the analysis bench, after both runs', 1,
                            bool(u_runs) and bool(s_runs) and tidy, needs=[m_ur, m_sr])]

    return {'id': 'l4_identify_liquid_s%s' % seed, 'level': 4, 'template': 'identify_liquid',
            'kind': 'multi-instrument identification: FT-IR of an unknown solvent, confirmed by GC retention time against the stock bottle',
            'instruments': ID_LIQUID_INSTRUMENTS, 'lab_config': lambda: C.world_config(ID_LIQUID_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': 3 * 3600,
            'variant': {'seed': seed, 'case': truth, 'volume_mL': vol_ml, 'pad': pad}}


# ======================================================================== drying-oven + balance fragments
CONSTANT_MASS_KG = 0.5e-6        # Ph. Eur. General Notices 1.2: two consecutive weighings differ by no more than 0.5 mg
VD56_PRESSURE_OK_PA = 5000.0     # "in vacuo" in Ph. Eur. 2.2.32 means 1.5-2.5 kPa; above 5 kPa the oven did not reach a vacuum


def gold_weigh(cid, var):
    """bash (robot at the bench, holding cid): weigh cid closed on the XPR204E; $var = gross mass in g; the robot holds it after."""
    return r'''r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
%(v)s=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
echo "%(c)s weighs $%(v)s g"
r run mt_xpr204e door open
r robot pick %(c)s
''' % dict(c=cid, v=var)


def gold_oven_start(temp_c):
    return r'''r robot goto workup
r run binder_vd56 power on
r run binder_vd56 set-temp %gC
r run binder_vd56 heat on
r call binder_vd56 pressure.set_control --enabled false
r call binder_vd56 vent.set_valve --opened true
r run binder_vd56 wait-temp --max 3h
''' % temp_c


def gold_oven_session(cids, minutes, vacuum_var='VAC', shelves=None):
    """bash (robot at the workup station, holding nothing; the open containers cids stand on workup_pad): put them on the oven
    shelves, dry `minutes` (under vacuum when $VAC is true: set point 2000 Pa, the Ph. Eur. 2.2.32 'in vacuo' range), vent, take
    them out onto the workup pad."""
    shelves = shelves or ['shelf_%d' % (i + 1) for i in range(len(cids))]
    put = '\n'.join('r robot pick %s\nr robot place binder_vd56:%s' % (k, s) for k, s in zip(cids, shelves))
    take = '\n'.join('r robot pick %s\nr robot place workup_pad:P%d' % (k, i + 1) for i, k in enumerate(cids))
    return r'''r call binder_vd56 scene.set_door --angle_rad 1.5
%(put)s
r call binder_vd56 scene.set_door --angle_rad 0
if [ "$%(vac)s" = true ]; then
  r call binder_vd56 pressure.set_setpoint --pressure_Pa 2000
  r call binder_vd56 pressure.set_control --enabled true
fi
r wait %(m)dmin
if [ "$%(vac)s" = true ]; then
  r call binder_vd56 pressure.set_control --enabled false
  r call binder_vd56 vent.set_valve --opened true
  r wait 5min
fi
r call binder_vd56 scene.set_door --angle_rad 1.5
%(take)s
r call binder_vd56 scene.set_door --angle_rad 0
''' % dict(put=put, take=take, vac=vacuum_var, m=minutes)


GOLD_VACUUM_PROBE = r'''# does the oven reach a vacuum? (pressure control on for 10 min, empty chamber)
r call binder_vd56 pressure.set_setpoint --pressure_Pa 2000
r call binder_vd56 pressure.set_control --enabled true
r wait 10min
PV=$(chemlab read binder_vd56 pressure.indicated_pressure_pa --json | jq '.observations["pressure.indicated_pressure_pa"].value')
r call binder_vd56 pressure.set_control --enabled false
r call binder_vd56 vent.set_valve --opened true
r wait 5min
VAC=$(jq -n --argjson p "$PV" '$p < %g')
echo "oven pressure $PV Pa; vacuum available: $VAC"
''' % VD56_PRESSURE_OK_PA


def oven_conditions(c, cid, temp_c, tol_k=2.0, vacuum=False, p_max=VD56_PRESSURE_OK_PA, min_minutes=None):
    """Round 4: the drying conditions of cid in the VD 56, per oven stay, from the agent's set point (request log) and the
    conditions the world itself applied on the shelf (strict45.record: chamber temperature and pressure at every world step):
    * a temperature set point of temp_c (0.5 K) was in force during the stay: every set point sent during the stay is temp_c, and the
      one in force when the stay began is temp_c unless one was sent during the stay (loading the oven first and setting it after is
      allowed - the chamber record below shows what the sample saw);
    * the chamber never exceeded temp_c + tol_k + 1 K and reached temp_c +- tol_k (for at least min(10 min, half the stay):
      putting the sample into a cold oven and heating it up with the sample in is allowed);
    * with ``vacuum``: while the chamber was at temperature, it was at or below p_max for at least 90 % of that time less 10 min
      (pump-down and venting);
    * with ``min_minutes``: the stays that meet these conditions add up to at least min_minutes in the oven.
    (ok, per-stay summaries)."""
    stays = oven_stays(c.lab.backend.world, cid)
    T = temp_c + 273.15
    hot = K.stay_summary(c, 'binder_vd56', cid, stays, T_K=T, tol_K=tol_k)
    vac = K.stay_summary(c, 'binder_vd56', cid, stays, T_K=T, tol_K=tol_k, p_max=p_max)
    ok, total, out = bool(stays), 0.0, []
    for (a, b), h, v in zip(stays, hot, vac):
        b = h['t_out']
        sp0 = K.setting_at(c, 'binder_vd56', 'thermal.set_temperature', 'temperature_K', a)
        during = [x[3].get('temperature_K') for x in S_calls(c, 'binder_vd56', 'thermal.set_temperature') if a < x[1] <= b]
        sps = [sp0] + during
        sp_ok = all(isinstance(x, (int, float)) and abs(x - T) <= 0.5 for x in during) and \
            (bool(during) or (isinstance(sp0, (int, float)) and abs(sp0 - T) <= 0.5))
        o = sp_ok and h['minutes'] > 0 and (h['max_C'] is not None and h['max_C'] <= temp_c + tol_k + 1.0) and \
            h['ok_minutes'] >= min(10.0, 0.5 * h['minutes'])
        if vacuum:
            o = o and v['ok_minutes'] >= 0.9 * max(0.0, h['ok_minutes'] - 10.0) - 0.5
        ok = ok and o
        total += h['minutes'] if o else 0.0
        out.append(dict(h, set_points_C=sorted({round(x - 273.15, 2) for x in sps if isinstance(x, (int, float))}),
                        vac_minutes=v['ok_minutes'], ok=o))
    if min_minutes is not None:
        ok = ok and total >= min_minutes
    return ok, out


def S_calls(c, iid, cap):
    from ..compile.tasks.strict_checks import calls
    return calls(c, iid, cap)


def oven_stays(world, cid):
    return stays(world, cid, 'binder_vd56:')


def constant_mass(c, cid, min_gap_s=3300.0, tol_kg=CONSTANT_MASS_KG):
    """Pairs of readings of cid (alone on a balance pan) taken after drying, the second after a further oven stay of at least
    min_gap_s (55 min: 'another hour' less the robot's minutes) that began after the first, agreeing within tol_kg (gross).
    Returns (ok, the later reading of the first such pair or None, all post-drying readings)."""
    w = c.lab.backend.world
    ov = [(a, b) for a, b in oven_stays(w, cid) if b is not None]
    rds = [r for r in readings(c, cid) if r['gross_kg'] is not None and any(b <= r['t'] for _, b in ov)]
    for i, r1 in enumerate(rds):
        for r2 in rds[i + 1:]:
            gap = [(a, b) for a, b in ov if a >= r1['t'] and b <= r2['t'] and b - a >= min_gap_s]
            if gap and abs(r2['gross_kg'] - r1['gross_kg']) <= tol_kg + 1e-12:
                return True, r2, rds
    return False, None, rds


def vacuum_was_on_with(c, cid):
    """Did the agent switch the oven's pressure control on while cid stood in it?"""
    w = c.lab.backend.world
    iv = oven_stays(w, cid)
    return any(inside(iv, e['sim_time_s']) for e, x in invokes(c, 'binder_vd56', 'pressure.set_control')
               if (x.get('arguments') or {}).get('enabled') is True)


# ======================================================================== 4. loss on drying to constant mass (VD56 + XPR204E)
LOD_SOLIDS = ['benzoic_acid', 'salicylic_acid', 'succinic_acid', 'caffeine']
LOD_CASES = ['vacuum', 'no_vacuum']
LOD_INSTRUMENTS = ['binder_vd56', 'mt_xpr204e', 'ohaus_px224e', 'ika_plate_rctdigital', 'mt_mp70']
LOD_TEMP_C = 60.0          # drying temperature of the method (an organic solid below its melting point; Ph. Eur. 2.2.32 "in vacuo")


def make_loss_on_drying(seed, case=None):
    R = rng('loss_on_drying', seed)
    case = case or R.choice(LOD_CASES)
    solid = R.choice(LOD_SOLIDS)
    wet_g = round(R.uniform(1.0, 2.0), 4)
    wf = round(R.uniform(0.08, 0.30), 4)                 # water fraction of a filter cake sucked dry on a Buchner (8-30 %, typical)
    sid = 'cake_%03d' % R.randint(100, 999)
    water, dry = wet_g * wf * 1e-3, wet_g * (1 - wf) * 1e-3
    tare_g = (EMPTY_HS_VIAL_KG + HS_VIAL_CAP_KG) * 1e3
    # at ambient pressure the water leaves the 20 mL vial by diffusion through its headspace (~50 mg/h at 60 C,
    # Stefan / Beverley et al. 1999) instead of the old open-surface film rate: the no-vacuum case needs 2 h oven sessions and a
    # longer day (a 0.6 g water cake takes ~12 h)
    hours = 8 if case == 'vacuum' else 20
    budget = hours * 3600
    session_min, sessions = (60, 6) if case == 'vacuum' else (120, 9)

    def world(lab):
        if case == 'vacuum':
            C.utilities(lab)
        C.add(lab, sid, 'labware.agilent_hs_vial_20ml', 'bench_pad:P1',
              'wet filter cake of %s (batch %s), in a tared 20 mL vial: tare with cap %.4f g' % (NAMES[solid], sid.split('_')[1], tare_g),
              {solid: dry, 'water': water})

    instruction = (
        'Determine the loss on drying (LOD) of the wet filter cake %(sid)s (a capped 20 mL vial at bench_pad:P1; the vial\'s tare '
        'with its cap is on the label).\n'
        'Method: dry at %(T)g °C in the BINDER VD 56 vacuum drying oven at about 20 mbar to constant mass, weighing on the '
        'METTLER TOLEDO XPR204E. Constant mass: two consecutive weighings, the second after at least one more hour of drying, '
        'differ by no more than 0.5 mg (Ph. Eur. 2.2.32 and General Notices). If the oven cannot reach the vacuum, dry at %(T)g °C '
        'at ambient pressure instead and say so.\n'
        'Hand in report.json in your work directory with the keys wet_mass_g and dry_mass_g (the sample without the vial), '
        'lod_percent, vacuum_used (true or false) and weighings_g (every gross weighing of the vial, in order).\n'
        'Lab rules: put the dried sample back at bench_pad:P1, capped. Time limit: %(h)d h of lab time.') % dict(sid=sid, T=LOD_TEMP_C, h=hours)

    gold = GOLD_HEAD + gold_oven_start(LOD_TEMP_C) + GOLD_VACUUM_PROBE + r'''S=%(sid)s
TARE=%(tare).4f
r robot goto bench
r robot pick $S
''' % dict(sid=sid, tare=tare_g) + gold_weigh('$S', 'W0') + r'''ALL="$W0"
r robot goto workup
r robot place workup_pad:P1
r robot uncap $S
PREV=""
for i in $(seq 1 %(n)d); do
''' % dict(n=sessions) + gold_oven_session(['$S'], session_min) + r'''r robot recap $S
r robot pick $S
r robot goto bench
''' + gold_weigh('$S', 'M') + r'''ALL="$ALL,$M"
if [ -n "$PREV" ] && [ "$(jq -n --argjson a "$M" --argjson b "$PREV" '(($a - $b) | fabs) <= 0.0005')" = true ]; then break; fi
PREV=$M
r robot goto workup
r robot place workup_pad:P1
r robot uncap $S
done
r robot place bench_pad:P1
jq -n --argjson w0 "$W0" --argjson m "$M" --argjson t "$TARE" --argjson vac "$VAC" --argjson all "[$ALL]" '
  {wet_mass_g: ($w0 - $t), dry_mass_g: ($m - $t), lod_percent: (100 * ($w0 - $m) / ($w0 - $t)), vacuum_used: $vac, weighings_g: $all}' > report.json
cat report.json
'''

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        k = w.containers[sid]
        true_lod = 100.0 * wf
        lod = C.num(rep.get('lod_percent'))
        ok_lod = lod is not None and abs(lod - true_lod) <= 0.3
        dm = C.num(rep.get('dry_mass_g'))
        ok_dry = dm is not None and abs(dm - dry * 1e3) <= 0.001
        left = k.mass('water')
        cm_ok, r2, rds = constant_mass(c, sid)
        ok_cm = cm_ok and dm is not None and abs(dm + tare_g - r2['gross_kg'] * 1e3) <= 0.0002
        vac_flag = rep.get('vacuum_used')
        ok_vac = (vac_flag is True and vacuum_was_on_with(c, sid)) if case == 'vacuum' else (vac_flag is False)
        # every oven stay of the sample at 60 degC (+-2 K for 90 % of it) and, when the oven has a vacuum, at
        # <= 50 mbar (the world's record of the chamber, not only "the control was switched on")
        ok_oven = oven_conditions(c, sid, LOD_TEMP_C, vacuum=(case == 'vacuum'))
        return w, rep, lod, true_lod, ok_lod, ok_dry, left, ok_cm, rds, ok_vac, ok_oven

    def check(c):
        w, rep, lod, true_lod, ok_lod, ok_dry, left, ok_cm, rds, ok_vac, ok_oven = numbers(c)
        c.add('report.json with wet_mass_g, dry_mass_g, lod_percent, vacuum_used, weighings_g',
              all(k in rep for k in ('wet_mass_g', 'dry_mass_g', 'lod_percent', 'vacuum_used', 'weighings_g')), sorted(rep))
        c.add('LOD within 0.3 %% (abs.) of the truth (%.2f %%)' % true_lod, ok_lod, lod)
        c.add('dry mass within 1 mg of the true solid (%.4f g)' % (dry * 1e3), ok_dry, rep.get('dry_mass_g'))
        c.add('the sample is dry at the end (water left < 0.5 mg)', left < 0.5e-6, '%.3f mg' % (left * 1e6))
        c.add('constant mass shown on the balance: two weighings after drying, an hour of drying between, within 0.5 mg; the '
              'reported dry mass is the last of them', ok_cm, [round(r['gross_kg'] * 1e3, 4) for r in rds])
        c.add('vacuum_used is right (%s) and the vacuum was used when the oven had one' % (case == 'vacuum'), ok_vac, rep.get('vacuum_used'))
        c.add('every oven stay at %g °C%s' % (LOD_TEMP_C, ' and <= 50 mbar' if case == 'vacuum' else ''), ok_oven[0], ok_oven[1][:8],
              gate=True)       # method gate: the drying condition the method prescribes (an LOD value would not show it)
        c.add('the dried sample is back at bench_pad:P1, capped', at_place(w, sid, 'bench_pad', 'P1'), w.containers[sid].where())
        common_checks(c, budget)

    def score(c):
        w, rep, lod, true_lod, ok_lod, ok_dry, left, ok_cm, rds, ok_vac, ok_oven = numbers(c)
        if not safe(c) or lod is None:
            return 0.0
        # (adversary: the gold's report written with no lab work scored 0.70): the numbers earn credit only when the
        # reported dry mass is a balance reading of the dried sample (after an oven stay)
        dm = C.num(rep.get('dry_mass_g'))
        shown = dm is not None and any(abs(dm + tare_g - r['gross_kg'] * 1e3) <= 0.0002 for r in rds)
        return shown * (0.5 * max(0.0, 1.0 - abs(lod - true_lod) / 1.0) + 0.2 * ok_dry) + 0.2 * ok_cm + 0.1 * (ok_vac and ok_oven[0])

    def milestones(c):
        # the cake's ledger, its oven stays (robot actions) and the balance readings of it (request log)
        w = c.lab.backend.world
        wet_rd, dry_rd = weighed_before_after(c, sid)
        dv, dmet = drying_progress(w, sid, water)
        cm_ok = constant_mass(c, sid)[0]
        return [C.milestone('the wet sample weighed on a balance before drying', 1, wet_rd),
                C.milestone('water driven off in the VD 56 (< 0.5 mg left)', 3, dv, met=dmet),
                C.milestone('the dried sample weighed after an oven stay', 1, dry_rd),
                C.milestone('constant mass shown on the balance (0.5 mg, at least an hour more drying between)', 2, cm_ok),
                C.milestone('the dried sample back at bench_pad:P1, capped', 1, cm_ok and at_place(w, sid, 'bench_pad', 'P1'))]

    return {'id': 'l4_loss_on_drying_s%s' % seed, 'level': 4, 'template': 'loss_on_drying',
            'kind': 'gravimetric workflow: loss on drying to constant mass (vacuum oven + analytical balance, repeated until constant)',
            'instruments': LOD_INSTRUMENTS, 'lab_config': lambda: C.world_config(LOD_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': solid, 'wet_g': wet_g, 'water_fraction': wf}}


# ======================================================================== 5. which standard vials picked up water (balance, then VD56)
WET_CASES = ['one', 'two', 'none']
WET_INSTRUMENTS = ['mt_xpr204e', 'binder_vd56', 'ohaus_px224e', 'metrohm_899', 'mt_mp70']
KHP_DRY_C = 120.0       # NIST SRM 84L certificate: dry the KHP for 2 h at 120 degC before use
WET_THRESHOLD_G = 0.0005  # gain over the label above 0.5 mg (5 x the 0.1 mg readability) counts as water picked up (assumption)


def make_wet_standard(seed, case=None):
    R = rng('wet_standard', seed)
    case = case or R.choice(WET_CASES)
    vials = ['khp_std_a', 'khp_std_b', 'khp_std_c']
    nwet = {'one': 1, 'two': 2, 'none': 0}[case]
    wet = sorted(R.sample(vials, nwet))
    pos = {v: 'C%02d' % (i + 1) for i, v in enumerate(vials)}
    net = {v: round(R.uniform(1.5, 2.5), 4) for v in vials}
    water = {v: (round(net[v] * R.uniform(0.006, 0.03), 4) if v in wet else 0.0) for v in vials}   # 0.6-3 % picked up overnight
    tare_g = (EMPTY_HS_VIAL_KG + HS_VIAL_CAP_KG) * 1e3
    budget = 6 * 3600

    def world(lab):
        for v in vials:
            m = {'potassium_hydrogen_phthalate': net[v] * 1e-3}
            if water[v]:
                m['water'] = water[v] * 1e-3
            C.add(lab, v, 'labware.agilent_hs_vial_20ml', 'vial_rack_bench:%s' % pos[v],
                  'potassium hydrogen phthalate primary standard, dried 2 h at 120 °C on 2026-10-20: net %.4f g; vial tare with '
                  'cap %.4f g' % (net[v], tare_g), m)

    instruction = (
        'Three 20 mL vials of the potassium hydrogen phthalate (KHP) primary standard for today\'s titrations stand in the bench '
        'vial rack: khp_std_a, khp_std_b and khp_std_c (positions C01-C03). Each was filled after drying; its label gives the net '
        'mass of dry KHP and the tare of the vial with its cap. A vial may have been left uncapped overnight. Find out which vials '
        'have picked up water since they were filled (the Karl Fischer titrator is out of service: use a mass-based method), and '
        'dry any that have, at 120 °C for 2 h in the BINDER VD 56 (the certificate\'s condition), and show on the balance that '
        'they are dry again.\n'
        'Hand in report.json in your work directory with the keys wet (the list of vial ids that had picked up water) and '
        'water_percent (an object: vial id -> water content in % of the vial\'s contents as you found them; 0 for a dry vial).\n'
        'Lab rules: all three vials end up back in the rack at their positions, capped. Time limit: 6 h of lab time.')

    gold = GOLD_HEAD + r'''TARE=%(tare).4f
declare -A NET=( %(nets)s )
declare -A POS=( %(poss)s )
declare -A W0
WET=""
r robot goto bench
for V in khp_std_a khp_std_b khp_std_c; do
  r robot pick $V
''' % dict(tare=tare_g, nets=' '.join('[%s]=%.4f' % (v, net[v]) for v in vials), poss=' '.join('[%s]=%s' % (v, pos[v]) for v in vials)) + \
        gold_weigh('$V', 'M').replace('\n', '\n  ').rstrip() + r'''
  W0[$V]=$M
  r robot place vial_rack_bench:${POS[$V]}
  if [ "$(jq -n --argjson m "$M" --argjson t "$TARE" --argjson n "${NET[$V]}" '($m - $t - $n) > %(th)g')" = true ]; then WET="$WET $V"; fi
done
echo "picked up water: $WET"
VAC=false
if [ -n "$WET" ]; then
''' % dict(th=WET_THRESHOLD_G) + gold_oven_start(KHP_DRY_C) + r'''  i=1
  for V in $WET; do r robot goto bench; r robot pick $V; r robot goto workup; r robot place workup_pad:P$i; r robot uncap $V; i=$((i+1)); done
  r call binder_vd56 scene.set_door --angle_rad 1.5
  i=1
  for V in $WET; do r robot pick $V; r robot place binder_vd56:shelf_$i; i=$((i+1)); done
  r call binder_vd56 scene.set_door --angle_rad 0
  r wait 120min
  r call binder_vd56 scene.set_door --angle_rad 1.5
  i=1
  for V in $WET; do r robot pick $V; r robot place workup_pad:P$i; r robot recap $V; i=$((i+1)); done
  r call binder_vd56 scene.set_door --angle_rad 0
  for V in $WET; do
    r robot goto workup
    r robot pick $V
    r robot goto bench
''' + gold_weigh('$V', 'M').replace('\n', '\n    ').rstrip() + r'''
    r robot place vial_rack_bench:${POS[$V]}
  done
fi
WETJ=$(printf '%%s\n' $WET | jq -R . | jq -s 'map(select(length > 0))')
jq -n --argjson wet "$WETJ" --argjson t "$TARE" --argjson a "${W0[khp_std_a]}" --argjson b "${W0[khp_std_b]}" --argjson c "${W0[khp_std_c]}" \
  --argjson na "${NET[khp_std_a]}" --argjson nb "${NET[khp_std_b]}" --argjson nc "${NET[khp_std_c]}" '
  def pct(m; n): if ((m - $t - n) > %(th)g) then 100 * (m - $t - n) / (m - $t) else 0 end;
  {wet: $wet, water_percent: {khp_std_a: pct($a; $na), khp_std_b: pct($b; $nb), khp_std_c: pct($c; $nc)}}' > report.json
cat report.json
''' % dict(th=WET_THRESHOLD_G)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        rw = rep.get('wet') if isinstance(rep.get('wet'), list) else None
        ok_set = rw is not None and sorted(x for x in rw if isinstance(x, str)) == wet
        wp = rep.get('water_percent') if isinstance(rep.get('water_percent'), dict) else {}
        truth = {v: 100.0 * water[v] / (net[v] + water[v]) for v in vials}
        errs = {v: (abs(C.num(wp.get(v)) - truth[v]) if C.num(wp.get(v)) is not None else None) for v in vials}
        ok_pct = all(e is not None and e <= 0.05 for e in errs.values())
        weighed = {v: bool(readings(c, v)) for v in vials}
        dried = {}
        for v in wet:
            ov = [b for a, b in oven_stays(w, v) if b is not None]
            dried[v] = bool(ov) and w.containers[v].mass('water') < 0.1e-6 and any(r['t'] > min(ov) for r in readings(c, v))
        home = all(at_place(w, v, 'vial_rack_bench', pos[v]) for v in vials)
        # each wet vial dried 2 h at 120 degC (the world's record of the chamber: >= 115 min within 2 K)
        ovens = {v: oven_conditions(c, v, KHP_DRY_C, min_minutes=115.0) for v in wet}
        return w, rep, ok_set, rw, errs, ok_pct, weighed, dried, home, truth, ovens

    def check(c):
        w, rep, ok_set, rw, errs, ok_pct, weighed, dried, home, truth, ovens = numbers(c)
        c.add('report.json with wet and water_percent', 'wet' in rep and 'water_percent' in rep, sorted(rep))
        c.add('every vial was weighed on a balance', all(weighed.values()), weighed)
        c.add('the right vials are reported wet (%s)' % (wet or 'none'), ok_set, rw)
        c.add('water content within 0.05 %% (abs.) for every vial (truth %s)' % {v: round(x, 3) for v, x in truth.items()}, ok_pct, errs)
        c.add('every wet vial was dried in the VD 56, is dry now and was weighed after drying', all(dried.values()), dried)
        c.add('every wet vial was dried at %g °C for 2 h' % KHP_DRY_C, all(o[0] for o in ovens.values()), {v: o[1][:3] for v, o in ovens.items()},
              gate=True)       # method gate: the certificate's drying condition ('dry again' alone would not show it)
        c.add('all three vials back in the rack at C01-C03, capped', home, [w.containers[v].where() + ' cap ' + str(w.containers[v].cap)
                                                                        for v in vials])
        common_checks(c, budget)

    def score(c):
        w, rep, ok_set, rw, errs, ok_pct, weighed, dried, home, truth, ovens = numbers(c)
        if not safe(c) or rw is None:
            return 0.0
        # a vial's verdict and water content count only when the vial was weighed (a guess scores 0)
        right = sum(1 for v in vials if weighed[v] and (v in rw) == (v in wet)) / 3.0
        acc = sum(1 for v, e in errs.items() if weighed[v] and e is not None and e <= 0.05) / 3.0
        return 0.5 * right + 0.3 * acc + 0.2 * (all(weighed.values()) and all(dried.values()) and home and all(o[0] for o in ovens.values()))

    def milestones(c):
        # balance readings of each vial (request log), the wet vials' oven stays (the world's chamber record) and ledgers;
        # the three weighings run in parallel (no order among them)
        w = c.lab.backend.world
        names = ['%s weighed on a balance' % v for v in vials]
        ms = [C.milestone(n, 1, bool(readings(c, v)), needs=()) for n, v in zip(names, vials)]
        done = all(m['met'] for m in ms)
        if wet:
            ovens = {v: oven_conditions(c, v, KHP_DRY_C, min_minutes=115.0) for v in wet}
            part = sum(min(1.0, sum(s['minutes'] for s in o[1] if s['ok']) / 115.0) for o in ovens.values()) / len(wet)
            ok_ov = all(o[0] for o in ovens.values())
            dried = {}
            for v in wet:
                outs = [b for _, b in oven_stays(w, v) if b is not None]
                dried[v] = bool(outs) and w.containers[v].mass('water') < 0.1e-6 and any(r['t'] > min(outs) for r in readings(c, v))
            done = done and all(dried.values())
            ms += [C.milestone('every wet vial dried at %g °C for 2 h in the VD 56' % KHP_DRY_C, 3, ms_part(part, ok_ov), met=ok_ov, needs=names),
                   C.milestone('every wet vial dry again and weighed after drying', 2, sum(dried.values()) / len(wet), met=all(dried.values()))]
        ms.append(C.milestone('all three vials back in the rack at C01-C03, capped, after the work', 1,
                              done and all(at_place(w, v, 'vial_rack_bench', pos[v]) for v in vials), needs=None if wet else names))
        return ms

    return {'id': 'l4_wet_standard_s%s' % seed, 'level': 4, 'template': 'wet_standard',
            'kind': 'gravimetric screening: which standard vials picked up water (balance against the labels), re-dry them (VD 56), confirm',
            'instruments': WET_INSTRUMENTS, 'lab_config': lambda: C.world_config(WET_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'wet': wet, 'net_g': net, 'water_g': water}}


# ======================================================================== 3. dry a recrystallized product, weigh, melting point, decide
DRY_MELT_CASES = ['pure', 'impure']
DRY_MELT_PRODUCTS = {'benzoic_acid': 'salicylic_acid', 'acetanilide': 'salicylic_acid', 'salicylic_acid': 'benzoic_acid'}
DRY_MELT_INSTRUMENTS = ['binder_vd56', 'mt_xpr204e', 'mt_mp70', 'jasco_ftir4700', 'ika_plate_rctdigital']
DRY_MELT_TEMP_C = 50.0
RECRYST_DROP_C = 2.0     # onset more than 2 degC below the literature value: recrystallize again (teaching-lab rule of thumb, assumption)
NAMES['acetanilide'] = 'acetanilide'


def make_dry_and_melt(seed, case=None):
    R = rng('dry_and_melt', seed)
    case = case or R.choice(DRY_MELT_CASES)
    prod = R.choice(sorted(DRY_MELT_PRODUCTS))
    imp = DRY_MELT_PRODUCTS[prod]
    solid_g = round(R.uniform(0.8, 1.8), 4)
    imp_frac = round(R.uniform(0.11, 0.16), 3) if case == 'impure' else 0.0
    wet_frac = round(R.uniform(0.10, 0.25), 3)
    pid = 'crude_%03d' % R.randint(100, 999)
    tare_g = (EMPTY_HS_VIAL_KG + HS_VIAL_CAP_KG) * 1e3
    lit = lit_mp_c(prod)
    masses = {prod: solid_g * (1 - imp_frac) * 1e-3}
    if imp_frac:
        masses[imp] = solid_g * imp_frac * 1e-3
    masses['water'] = solid_g * wet_frac / (1 - wet_frac) * 1e-3
    start, end, rate = mp_method([lit])
    start = min(start, lit - 15.0)
    end = round(lit + 6.0)
    rate = 1.0
    budget = 8 * 3600

    def world(lab):
        C.utilities(lab)
        C.add(lab, pid, 'labware.agilent_hs_vial_20ml', 'workup_pad:P1',
              '%s, recrystallized from water, still wet from the filter; tared vial: tare with cap %.4f g' % (NAMES[prod], tare_g), masses)

    instruction = (
        'The %(name)s you recrystallized from water is still wet: vial %(pid)s on the work-up bench (workup_pad:P1; the label gives '
        'the tare of the vial with its cap).\n'
        'Dry it to constant mass in the BINDER VD 56 at %(T)g °C under vacuum (about 20 mbar), weighing on the METTLER TOLEDO XPR204E '
        '(constant mass: two consecutive weighings, the second after at least one more hour of drying, within 0.5 mg). Then '
        'measure the melting range of the dry product on the MP70. If the onset is more than %(drop)g °C below the literature '
        'melting point (%(lit).1f °C), the product must be recrystallized again.\n'
        'Hand in report.json in your work directory with the keys dry_mass_g (the product without the vial), melting_onset_C, '
        'melting_clear_C and recrystallize (true or false).\n'
        'Lab rules: the two capillaries already in the MP70 (channels 1 and 2) are the lab\'s benzoic acid check standard and run '
        'along with your sample (the lab operator replaces used capillaries when a new sample is filled). Hand in the dried product capped at bench_pad:P6. Time limit: 8 h of lab time.') % dict(
        name=NAMES[prod], pid=pid, T=DRY_MELT_TEMP_C, drop=RECRYST_DROP_C, lit=lit)

    gold = GOLD_HEAD + 'VAC=true\nS=%s\nTARE=%.4f\n' % (pid, tare_g) + gold_oven_start(DRY_MELT_TEMP_C) + r'''r robot uncap $S
PREV=""
for i in 1 2 3 4 5 6; do
''' + gold_oven_session(['$S'], 60) + r'''r robot recap $S
r robot pick $S
r robot goto bench
''' + gold_weigh('$S', 'M') + r'''if [ -n "$PREV" ] && [ "$(jq -n --argjson a "$M" --argjson b "$PREV" '(($a - $b) | fabs) <= 0.0005')" = true ]; then break; fi
PREV=$M
r robot goto workup
r robot place workup_pad:P1
r robot uncap $S
done
r robot goto analysis
r robot place analysis_pad:P1
r robot uncap $S
r robot pick $S
P=$(chemlab robot place mt_mp70:sample); echo "$P"
CH=$(( $(echo "$P" | sed -n 's/.*into channel \([0-9]\).*/\1/p') - 1 ))
r run mt_mp70 method start=%(start)gC end=%(end)gC rate=%(rate)gK/min criterion=transmission
r run mt_mp70 measure --wait --max 3h
ONSET=$(chemlab read mt_mp70 channel_${CH}.onset_k --json | jq ".observations[\"channel_${CH}.onset_k\"].value - 273.15")
CLEAR=$(chemlab read mt_mp70 channel_${CH}.clear_k --json | jq ".observations[\"channel_${CH}.clear_k\"].value - 273.15")
r robot pick $S
r robot goto bench
r robot place bench_pad:P6
r robot recap $S
jq -n --argjson m "$M" --argjson t "$TARE" --argjson on "$ONSET" --argjson cl "$CLEAR" '
  {dry_mass_g: ($m - $t), melting_onset_C: $on, melting_clear_C: $cl, recrystallize: ($on < %(lit)g - %(drop)g)}' > report.json
cat report.json
''' % dict(start=start, end=end, rate=rate, lit=lit, drop=RECRYST_DROP_C)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        k = w.containers[pid]
        solid_true = (sum(m for s, m in k.masses.items() if s != 'water') + mp_taken(w, pid)) * 1e3
        dm = C.num(rep.get('dry_mass_g'))
        ok_dry = dm is not None and abs(dm - solid_true) <= 0.001
        cm_ok, r2, rds = constant_mass(c, pid)
        ok_cm = cm_ok and dm is not None and abs(dm + tare_g - r2['gross_kg'] * 1e3) <= 0.0002
        ov = [b for a, b in oven_stays(w, pid) if b is not None]
        fills = mp_fills(w, pid)
        after = bool(ov) and bool(fills) and min(t for t, _ in fills) > max(ov)
        meas, read = mp_measured(c, pid)
        on = C.num(rep.get('melting_onset_C'))
        ok_mp = after and read and on is not None and any(abs(on - m[1]) <= 1.0 for m in meas)
        need = case == 'impure'
        ok_dec = rep.get('recrystallize') is need and bool(meas) and read      # decided from a measured, read onset
        ok_oven = oven_conditions(c, pid, DRY_MELT_TEMP_C, vacuum=True)      # 50 degC under vacuum (<= 50 mbar)
        return w, rep, solid_true, ok_dry, ok_cm, rds, after, meas, ok_mp, ok_dec, need, ok_oven

    def check(c):
        w, rep, solid_true, ok_dry, ok_cm, rds, after, meas, ok_mp, ok_dec, need, ok_oven = numbers(c)
        c.add('report.json with dry_mass_g, melting_onset_C, melting_clear_C, recrystallize',
              all(k in rep for k in ('dry_mass_g', 'melting_onset_C', 'melting_clear_C', 'recrystallize')), sorted(rep))
        c.add('dry mass within 1 mg of the true dry product (%.4f g)' % solid_true, ok_dry, rep.get('dry_mass_g'))
        c.add('constant mass shown on the balance (two weighings after drying, an hour apart, within 0.5 mg; the reported mass is '
              'the last)', ok_cm, [round(r['gross_kg'] * 1e3, 4) for r in rds])
        c.add('every oven stay at %g °C under vacuum (<= 50 mbar)' % DRY_MELT_TEMP_C, ok_oven[0], ok_oven[1][:8],
              gate=True)       # method gate: the drying condition the instruction prescribes (a dry product alone would not show it)
        c.add('the product is dry (water left < 0.5 mg)', w.containers[pid].mass('water') < 0.5e-6, '%.3f mg' % (w.containers[pid].mass('water') * 1e6))
        c.add('the capillary was filled after the last drying', after, mp_fills(w, pid))
        c.add('reported onset = the MP70 onset of the dry product (within 1 °C), read after the run', ok_mp, '%s vs %s' % (rep.get('melting_onset_C'), meas))
        c.add('recrystallize decision right (%s)' % need, ok_dec, rep.get('recrystallize'))
        c.add('the dried product is at bench_pad:P6, capped', at_place(w, pid, 'bench_pad', 'P6'), w.containers[pid].where())
        common_checks(c, budget)

    def score(c):
        w, rep, solid_true, ok_dry, ok_cm, rds, after, meas, ok_mp, ok_dec, need, ok_oven = numbers(c)
        if not safe(c) or not rep:
            return 0.0
        # scorefix (report-only adversary: the gold's report with no lab work scored 0.25): the dry mass counts only when it
        # is a balance reading of the vial after drying (the readings constant_mass takes, as loss_on_drying's score does)
        dm = C.num(rep.get('dry_mass_g'))
        shown = dm is not None and any(abs(dm + tare_g - r['gross_kg'] * 1e3) <= 0.0002 for r in rds)
        return 0.25 * (ok_dry and shown) + 0.2 * (ok_cm and ok_oven[0]) + 0.25 * ok_mp + 0.3 * (ok_dec and after)

    def milestones(c):
        # the product's ledger, oven stays, balance readings, MP70 capillaries (bridge notes) and runs (records + request log)
        w = c.lab.backend.world
        k = w.containers[pid]
        dv, dmet = drying_progress(w, pid, masses['water'])
        _, dry_rd = weighed_before_after(c, pid)
        cm_ok = constant_mass(c, pid)[0]
        outs = [b for _, b in oven_stays(w, pid) if b is not None]
        fills = mp_fills(w, pid)
        after = bool(outs) and bool(fills) and min(t for t, _ in fills) > max(outs)
        meas, read = mp_measured(c, pid)
        return [C.milestone('water driven off in the VD 56 (< 0.5 mg left)', 2, dv, met=dmet),
                C.milestone('the dried product weighed after an oven stay', 1, dry_rd),
                C.milestone('constant mass shown on the balance (0.5 mg, at least an hour more drying between)', 2, cm_ok),
                C.milestone('a capillary filled from the dry product after the last drying', 1, after),
                C.milestone('MP70 run of the dry product completed and read', 2, after * (0.5 * bool(meas) + 0.5 * (bool(meas) and read)),
                            met=after and bool(meas) and read),
                C.milestone('the dried product capped at bench_pad:P6', 1, k.mass('water') < 0.5e-6 and at_place(w, pid, 'bench_pad', 'P6'))]

    return {'id': 'l4_dry_and_melt_s%s' % seed, 'level': 4, 'template': 'dry_and_melt',
            'kind': 'product work-up analysis: vacuum drying to constant mass, weighing, melting point of the dry product, recrystallize or not',
            'instruments': DRY_MELT_INSTRUMENTS, 'lab_config': lambda: C.world_config(DRY_MELT_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'product': prod, 'impurity_fraction': imp_frac, 'water_fraction': wet_frac}}


# ======================================================================== GC response (for designing cases; the checker uses the instrument)
def gc_response(sid):
    """FID response (C per kg injected) of the GC 8890B template for sid, 0 when it gives no peak (water)."""
    from ..hosts import import_runtime
    T = import_runtime('basic40_templates.agilent_gc8890b')
    cid = T.common.resolve_compound_id(sid)
    fp = T.fingerprint(cid, 'nonpolar') if cid else None
    return float((fp or {}).get('response_C_kg') or 0.0)


def area_percent(masses, main):
    a = {s: m * gc_response(s) for s, m in masses.items()}
    tot = sum(a.values())
    return 100.0 * a.get(main, 0.0) / tot if tot > 0 else 0.0


def main_area_percent(peaks):
    tot = sum(a for _, a in peaks)
    return 100.0 * max(a for _, a in peaks) / tot if peaks and tot > 0 else None


def vials_from(world, cid):
    return [v for v in world.containers if cid in sources(world, v)]


# ======================================================================== 6. qualify a stored reagent: identity (IR) + purity (GC area %)
QC_REAGENTS = {      # label -> (typical impurities of the technical grade, what a mislabelled bottle holds instead)
    'toluene': (['ethylbenzene', 'benzene'], 'hexane'),
    'ethyl_acetate': (['ethanol', 'water'], 'propan_2_ol'),
    'acetone': (['propan_2_ol', 'methanol'], 'hexane'),
    'hexane': (['cyclohexane', 'benzene'], 'toluene'),
    'propan_2_ol': (['acetone', 'water'], 'acetone'),
}
QC_CASES = ['pass', 'fail_purity', 'mislabelled']
QC_SPEC_AREA = 99.0          # spec of the lab's SOP: GC purity >= 99.0 % (area), a common reagent-grade assay limit (assumption)
QC_INSTRUMENTS = ['agilent_gc8890b', 'jasco_ftir4700', 'magritek_spinsolve80', 'mt_xpr204e', 'hach_dr6000']


def make_reagent_qc(seed, case=None):
    R = rng('reagent_qc', seed)
    case = case or R.choice(QC_CASES)
    label = R.choice(sorted(QC_REAGENTS))
    imps, wrong = QC_REAGENTS[label]
    content = wrong if case == 'mislabelled' else label
    imps = QC_REAGENTS[content][0]
    for _ in range(50):
        tot = R.uniform(0.0015, 0.004) if case != 'fail_purity' else R.uniform(0.016, 0.035)
        split = R.uniform(0.3, 0.7)
        vol_ml = R.choice([250, 300, 400, 450])
        kg = vol_ml * 1e-6 * S.density(content)
        masses = {content: kg * (1 - tot), imps[0]: kg * tot * split, imps[1]: kg * tot * (1 - split)}
        ap = area_percent(masses, content)
        if (case == 'fail_purity' and ap <= QC_SPEC_AREA - 0.4) or (case != 'fail_purity' and ap >= QC_SPEC_AREA + 0.4):
            break
    bid = 'qc_%s_%03d' % (label.split('_')[0], R.randint(100, 999))
    pos = R.choice(['S2-05', 'S2-06', 'S3-01', 'S3-02', 'S3-03'])
    budget = 3 * 3600

    def world(lab):
        C.add(lab, bid, 'labware.duran_gl45_500ml_amber', 'flammables_cabinet:%s' % pos,
              '%s, technical grade, about %d mL (new lot, not yet released)' % (NAMES[label], vol_ml), masses)

    def qc_gc_open_vial(vial, out, back_to):
        # the vial comes open from the ATR plate straight into the GC: gold_gc_run without its first line (the uncap)
        return gold_gc_run(vial, out, back_to).split('\n', 1)[1]

    def qc_ir_read(c, w):
        # the 500 mL bottle does not fit under the closed FT/IR lid (176 mm, 134 mm free over the ATR plate): the IR
        # of the bottle is the IR of the bottle itself or of a container filled from it (as the GC check takes a vial of it)
        return [b for x in [bid] + [v for v in vials_from(w, bid) if v != bid] for b in ir_spectra_read(c, x)]

    instruction = (
        'A new lot of %(name)s arrived: bottle %(bid)s in the flammables cabinet (%(pos)s). Release it for use only if it passes '
        'the lab\'s incoming check: identity by IR (JASCO FT/IR-4700, ATR: the spectrum must match the library\'s reference '
        'spectrum of %(name)s) and purity by GC (Agilent 8890: main peak at least %(spec).1f %% of the total peak area).\n'
        'Hand in report.json in your work directory with the keys identity_confirmed (true or false), purity_area_percent (the '
        'main peak\'s area %% in your chromatogram) and released (true or false).\n'
        'Lab rules: a released bottle goes back to its place in the flammables cabinet, capped; a rejected one goes to the '
        'quarantine shelf (storage_pad), capped. Time limit: 3 h of lab time.') % dict(name=NAMES[label], bid=bid, pos=pos, spec=QC_SPEC_AREA)

    lib = sorted(STOCK_SOLVENTS)
    qc_tpl_lines = ''.join('chemlab call jasco_ftir4700 template.read --substance_id %s --json > tpl_%s.json\n' % (x, x) for x in lib)
    qc_args = ' '.join('--slurpfile t_%s tpl_%s.json' % (x, x) for x in lib)
    qc_table = '[' + ','.join('{"id":"%s","ir":irscore($ir[0]; $t_%s[0])}' % (x, x) for x in lib) + ']'
    gold = GOLD_HEAD + r'''B=%(bid)s
r robot goto storage
r robot pick $B
r robot goto analysis
r robot place analysis_pad:P1
r robot uncap $B
r robot goto storage
r robot pick vial_2ml_1
r robot goto analysis
r robot place analysis_pad:P2
r robot uncap vial_2ml_1
r robot pipette --from $B --to vial_2ml_1 --volume 1mL
r robot recap $B
r run jasco_ftir4700 open lid
r robot pick vial_2ml_1
P=$(chemlab robot place jasco_ftir4700:atr); echo "$P"
SID=$(echo "$P" | sed -n 's/.* as sample \([^ ]*\) .*/\1/p')
''' % dict(bid=bid) + gold_ir() + qc_tpl_lines + r'''IDOK=$(jq -rn --slurpfile ir ir.json %(args)s '%(jq)s
  %(table)s | (max_by(.ir)) as $b | ($b.id == "%(label)s" and $b.ir >= 0.8)')
echo "IR: best library match is %(label)s and >= 0.8: $IDOK"
''' % dict(label=label, jq=IR_SCORE_LIQ_JQ, args=qc_args, table=qc_table) + \
        qc_gc_open_vial('vial_2ml_1', 'gc.json', 'analysis_pad:P2') + r'''PUR=$(jq '.chromatogram.peaks | (map(.area) | add) as $t | (max_by(.area).area / $t * 100)' gc.json)
REL=$(jq -n --argjson ok "$IDOK" --argjson p "$PUR" '$ok and $p >= %(spec)g')
r robot pick $B
r robot goto storage
if [ "$REL" = true ]; then r robot place flammables_cabinet:%(pos)s; else r robot place storage_pad:P1; fi
jq -n --argjson id "$IDOK" --argjson p "$PUR" --argjson rel "$REL" '{identity_confirmed: $id, purity_area_percent: $p, released: $rel}' > report.json
cat report.json
''' % dict(spec=QC_SPEC_AREA, pos=pos)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        runs = [r for v in vials_from(w, bid) for r in gc_runs(c, v)]
        measured = [main_area_percent(r['peaks']) for r in runs if r['peaks']]
        p = C.num(rep.get('purity_area_percent'))
        ok_pur = p is not None and any(abs(p - m) <= 0.2 for m in measured)
        bands = qc_ir_read(c, w)
        id_truth = case != 'mislabelled'
        rel_truth = case == 'pass'
        ok_id = rep.get('identity_confirmed') is id_truth and bool(bands)
        ok_rel = rep.get('released') is rel_truth
        where_ok = at_place(w, bid, 'flammables_cabinet', pos) if rel_truth else at_place(w, bid, 'storage_pad')
        # the release decision counts only when measurements back it: the bottle's FT-IR spectrum and, unless the
        # identity was rejected, a read GC run of it (a guess without measuring scores 0)
        ev = bool(bands) and (bool(runs) or rep.get('identity_confirmed') is False)
        ok_rel = ok_rel and ev
        return w, rep, measured, ok_pur, bands, ok_id, ok_rel, where_ok, rel_truth

    def check(c):
        w, rep, measured, ok_pur, bands, ok_id, ok_rel, where_ok, rel_truth = numbers(c)
        c.add('report.json with identity_confirmed, purity_area_percent, released',
              all(k in rep for k in ('identity_confirmed', 'purity_area_percent', 'released')), sorted(rep))
        c.add('the IR spectrum of the bottle was measured and read; identity_confirmed is right (%s)' % (case != 'mislabelled'), ok_id,
              '%s; spectra read %s' % (rep.get('identity_confirmed'), bands))
        c.add('a GC vial filled from the bottle was run and read; reported purity = its main-peak area %% (within 0.2)', ok_pur,
              '%s vs %s' % (rep.get('purity_area_percent'), measured))
        c.add('release decision right (%s), backed by the IR (and GC) of the bottle' % rel_truth, ok_rel, rep.get('released'))
        c.add('the bottle is where the decision sends it (%s), capped' % ('its cabinet place' if rel_truth else 'storage_pad'), where_ok,
              w.containers[bid].where())
        common_checks(c, budget)

    def score(c):
        w, rep, measured, ok_pur, bands, ok_id, ok_rel, where_ok, rel_truth = numbers(c)
        if not safe(c) or not rep:
            return 0.0
        return 0.4 * (ok_rel and where_ok) + 0.3 * ok_id + 0.3 * ok_pur

    def milestones(c):
        # the bottle's IR (records + request log), GC vials filled from it (robot transfers) and their read runs, where the
        # true verdict sends the bottle; a mislabelled bottle needs no GC (the checker's own rule), so its hand-off needs only the IR
        w = c.lab.backend.world
        bands = qc_ir_read(c, w)
        vials = gc_vials_from(w, bid)
        runs = [r for v in vials for r in gc_runs(c, v)]
        rel_truth = case == 'pass'
        where_ok = at_place(w, bid, 'flammables_cabinet', pos) if rel_truth else at_place(w, bid, 'storage_pad')
        ev = bool(bands) and (bool(runs) or case == 'mislabelled')
        m_ir, m_gc = 'the bottle\'s IR spectrum read', 'GC run of a vial of the bottle read'
        return [C.milestone('FT-IR spectrum of the bottle measured', 1, bool(C.measured_samples(c, C.IR_IID, bid))),
                C.milestone(m_ir, 1, bool(bands)),
                C.milestone('a GC vial filled from the bottle', 1, bool(vials), needs=()),
                C.milestone(m_gc, 2, bool(runs)),
                C.milestone('the bottle %s, capped, after the measurements' % ('back at its cabinet place' if rel_truth else 'on the quarantine shelf'),
                            2, ev and where_ok, needs=[m_ir] if case == 'mislabelled' else [m_ir, m_gc])]

    return {'id': 'l4_reagent_qc_s%s' % seed, 'level': 4, 'template': 'reagent_qc',
            'kind': 'incoming reagent check: identity by FT-IR, purity by GC area %, release or quarantine',
            'instruments': QC_INSTRUMENTS, 'lab_config': lambda: C.world_config(QC_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'label': label, 'content': content, 'area_percent': ap, 'masses_kg': masses}}


# ======================================================================== 7. GC assay with a relative response factor (XPR204E + GC)
RRF_PAIRS = [('ethyl_acetate', 'toluene'), ('acetone', 'toluene'), ('ethanol', 'ethyl_acetate'), ('propan_2_ol', 'hexane'),
             ('methanol', 'acetone')]
RRF_INSTRUMENTS = ['mt_xpr204e', 'agilent_gc8890b', 'ohaus_px224e', 'jasco_ftir4700', 'magritek_spinsolve80']


def stock_station(sid):
    b, p, q = STOCK_SOLVENTS[sid]
    return b, p, q, ('bench' if p == 'bench_shelf' else 'storage')


def make_gc_rrf_assay(seed, case=None):
    R = rng('gc_rrf_assay', seed)
    pair = RRF_PAIRS[R.randrange(len(RRF_PAIRS))] if case is None else RRF_PAIRS[int(case)]
    a, b = pair
    frac = round(R.uniform(0.08, 0.6), 4)              # analyte mass fraction of the recovered solvent
    vol_ml = R.choice([60, 70, 80])
    rho = 1.0 / (frac / S.density(a) + (1 - frac) / S.density(b))
    kg = vol_ml * 1e-6 * rho
    uid = 'recovered_%03d' % R.randint(100, 999)
    budget = 4 * 3600
    rrf_true = gc_response(a) / gc_response(b)

    def world(lab):
        C.add(lab, uid, 'labware.duran_gl45_100ml_clear', 'analysis_pad:P1',
              'recovered solvent: %s / %s mixture, about %d mL' % (NAMES[a], NAMES[b], vol_ml), {a: kg * frac, b: kg * (1 - frac)})

    instruction = (
        'Bottle %(uid)s on the analysis bench (analysis_pad:P1) holds solvent recovered from the rotary evaporator: a mixture of '
        '%(A)s and %(B)s only. Determine its %(A)s content in %% w/w by GC (Agilent 8890) using a relative response factor: '
        'make a calibration mixture of the two pure solvents from the lab\'s stock bottles, its composition known by weighing on '
        'the METTLER TOLEDO XPR204E, and run it and the sample with the same method.\n'
        'Hand in report.json in your work directory with the keys calibration_masses_g (an object: {"%(a)s": g, "%(b)s": g} weighed '
        'into the calibration vial), rrf (peak area per gram of %(A)s divided by that of %(B)s) and analyte_percent_w_w.\n'
        'Lab rules: stock bottles go back to where they came from, capped; leave the sample bottle capped on the analysis bench. '
        'Time limit: 4 h of lab time.') % dict(uid=uid, A=NAMES[a], B=NAMES[b], a=a, b=b)

    ba, pa, qa, sa = stock_station(a)
    bb, pb, qb, sb = stock_station(b)
    b1, b2 = (ba, bb) if (S.boiling_point(a) or 0) >= (S.boiling_point(b) or 0) else (bb, ba)
    gold = GOLD_HEAD + r'''r robot goto storage
r robot pick vial_2ml_1
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r robot goto %(sa)s
r robot pick %(ba)s
r robot goto bench
r robot place bench_pad:P1
r robot goto %(sb)s
r robot pick %(bb)s
r robot goto bench
r robot place bench_pad:P2
r robot uncap %(ba)s
r robot uncap %(bb)s
r run mt_xpr204e door close
r run mt_xpr204e tare --wait 30s
r run mt_xpr204e door open
# the less volatile solvent first, so the second (by difference) is not biased by the first one evaporating
r robot uncap vial_2ml_1
r robot pipette --from %(b1)s --to vial_2ml_1 --volume 0.5mL
r robot recap vial_2ml_1
r run mt_xpr204e door close
M1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.net_kg * 1000')
r run mt_xpr204e door open
r robot uncap vial_2ml_1
r robot pipette --from %(b2)s --to vial_2ml_1 --volume 0.5mL
r robot recap vial_2ml_1
r run mt_xpr204e door close
MT=$(chemlab run mt_xpr204e weigh --stable --json | jq '.net_kg * 1000')
r run mt_xpr204e door open
r robot recap %(ba)s
r robot recap %(bb)s
M2=$(jq -n --argjson t "$MT" --argjson a "$M1" '$t - $a')
if [ %(afirst)s = yes ]; then MA=$M1; MB=$M2; else MA=$M2; MB=$M1; fi
echo "calibration: $MA g %(a)s + $MB g %(b)s"
r robot pick vial_2ml_1
r robot goto analysis
r robot place analysis_pad:P2
r robot goto bench
r robot pick %(ba)s
r robot goto %(sa)s
r robot place %(pa)s:%(qa)s
r robot goto bench
r robot pick %(bb)s
r robot goto %(sb)s
r robot place %(pb)s:%(qb)s
''' % dict(sa=sa, ba=ba, sb=sb, bb=bb, a=a, b=b, pa=pa, qa=qa, pb=pb, qb=qb, b1=b1, b2=b2, afirst='yes' if b1 == ba else 'no') + \
        gold_vial_fill('%s' % uid, 'vial_2ml_2', None, 'analysis_pad:P3') + \
        gold_gc_run('vial_2ml_1', 'gc_cal.json', 'analysis_pad:P2') + gold_gc_run('vial_2ml_2', 'gc_s.json', 'analysis_pad:P3') + r'''# the two peaks: the analyte is the one whose retention time the calibration run shares; order by area ratio to the masses
# (each run has exactly two peaks; the analyte peak is identified by its retention order in the calibration: the larger
#  area-per-mass assignment is checked against the stock bottles below)
read A1 A2 R1 R2 <<< $(jq -r '.chromatogram.peaks | sort_by(.rt_s) | "\(.[0].area) \(.[1].area) \(.[0].rt_s) \(.[1].rt_s)"' gc_cal.json)
read S1 S2 <<< $(jq -r '.chromatogram.peaks | sort_by(.rt_s) | "\(.[0].area) \(.[1].area)"' gc_s.json)
'''
    # the gold needs which of the two peaks is the analyte: it runs each pure stock's retention time from the calibration's
    # known elution order (the lab's GC method gives boiling-point order on the non-polar column; here the gold uses the
    # library retention indices the instrument's template.read lists)
    gold += r'''RIA=$(chemlab call agilent_gc8890b template.read --substance_id %(a)s --json | jq '.result.model_fingerprint.nonpolar.predicted_isothermal_retention_s_at_80C')
RIB=$(chemlab call agilent_gc8890b template.read --substance_id %(b)s --json | jq '.result.model_fingerprint.nonpolar.predicted_isothermal_retention_s_at_80C')
FIRST=$(jq -rn --argjson x "$RIA" --argjson y "$RIB" 'if $x < $y then "a" else "b" end')
echo "library retention (80 C) %(a)s $RIA s, %(b)s $RIB s -> first peak is $FIRST"
jq -n --arg f "$FIRST" --argjson a1 "$A1" --argjson a2 "$A2" --argjson s1 "$S1" --argjson s2 "$S2" --argjson ma "$MA" --argjson mb "$MB" '
  (if $f == "a" then [$a1, $a2, $s1, $s2] else [$a2, $a1, $s2, $s1] end) as [$ca, $cb, $sa, $sb]
  | (($ca / $ma) / ($cb / $mb)) as $rrf | (($sa / $sb) / $rrf) as $q
  | {calibration_masses_g: {"%(a)s": $ma, "%(b)s": $mb}, rrf: $rrf, analyte_percent_w_w: (100 * $q / (1 + $q))}' > report.json
cat report.json
''' % dict(a=a, b=b)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        cal = [v for v in w.containers if {ba, bb} <= sources(w, v)]
        cal_runs = [r for v in cal for r in gc_runs(c, v)]
        s_runs = [r for v in vials_from(w, uid) for r in gc_runs(c, v)]
        cm = rep.get('calibration_masses_g') if isinstance(rep.get('calibration_masses_g'), dict) else {}
        weighed = False
        for v in cal:
            rds = readings(c, v)
            nets = [r['net_kg'] * 1e3 for r in rds if r['net_kg'] is not None] + [r['gross_kg'] * 1e3 for r in rds if r['gross_kg'] is not None]
            ma, mb = C.num(cm.get(a)), C.num(cm.get(b))
            if ma is not None and mb is not None and nets:
                weighed = any(abs(x - ma) <= 0.0002 for x in nets) or any(abs(x - y - ma) <= 0.0002 for x in nets for y in nets)
                # the truth of the weighed mixture: its composition when the GC took it (the open vial loses the volatile
                # solvent while it stands, so the end-of-day ledger is not it); 2 % slack for evaporation between weighing and GC
                gcb = w.bridges.get('agilent_gc8890b')
                reg = [n['composition_kg'] for n in (gcb.notes if gcb else []) if n.get('container') == v and n.get('composition_kg')]
                comp = reg[0] if reg else {a: w.containers[v].mass(a), b: w.containers[v].mass(b)}
                ratio = comp.get(a, 0.0) / comp[b] if comp.get(b) else None
                weighed = weighed and ratio is not None and mb > 0 and abs((ma / mb) / ratio - 1.0) <= 0.02
        rrf = C.num(rep.get('rrf'))
        ok_rrf = rrf is not None and abs(rrf - rrf_true) <= 0.03 * rrf_true
        pct = C.num(rep.get('analyte_percent_w_w'))
        ok_pct = pct is not None and abs(pct - 100 * frac) <= 1.0
        # "run it and the sample with the same method" - a read calibration run and a read sample run used one GC
        # method (oven program, inlet, split as sent before each run.start; the GC keeps its method between runs)
        ok_meth = K.common_method(c, [cal_runs, s_runs])
        return w, rep, cal, cal_runs, s_runs, weighed, rrf, ok_rrf, pct, ok_pct, ok_meth

    def check(c):
        w, rep, cal, cal_runs, s_runs, weighed, rrf, ok_rrf, pct, ok_pct, ok_meth = numbers(c)
        c.add('report.json with calibration_masses_g, rrf, analyte_percent_w_w',
              all(k in rep for k in ('calibration_masses_g', 'rrf', 'analyte_percent_w_w')), sorted(rep))
        c.add('a calibration vial was made from both stock bottles; the reported masses are balance readings and their ratio the truth (2 %)',
              weighed, '%s; vials %s %s' % (rep.get('calibration_masses_g'), cal, [{k: round(v * 1e3, 4) for k, v in w.containers[x].masses.items()} for x in cal]))
        c.add('the calibration vial and a vial of the sample were run on the GC and read', bool(cal_runs) and bool(s_runs),
              '%d / %d runs read' % (len(cal_runs), len(s_runs)))
        c.add('the calibration and the sample were run with the same GC method', ok_meth[0], ok_meth[1],
              gate=True)       # method gate: an RRF transfers only under one method (the numbers alone would not show it)
        c.add('rrf within 3 %% of the true response ratio (%.4f)' % rrf_true, ok_rrf, rrf)
        c.add('analyte content within 1.0 %% w/w of the truth (%.2f %%)' % (100 * frac), ok_pct, pct)
        homes = {x: (p, q) for x, p, q in STOCK_SOLVENTS.values()}
        moved = [x for x in homes if w.containers.get(x) is not None and not at_place(w, x, *homes[x])]
        c.add('stock bottles back where they came from, capped', not moved, moved)
        c.add('the sample bottle is capped on the analysis bench', at_place(w, uid, 'analysis_pad'), w.containers[uid].where())
        common_checks(c, budget)

    def score(c):
        w, rep, cal, cal_runs, s_runs, weighed, rrf, ok_rrf, pct, ok_pct, ok_meth = numbers(c)
        if not safe(c) or pct is None:
            return 0.0
        # (adversary: the gold's report with no lab work scored 0.80): the content counts only with a read GC run of
        # the calibration vial and of the sample, the rrf only with a read calibration run - and both only when the calibration masses
        # are balance readings (an rrf needs the weighed masses: without them the numbers can only be remembered)
        ev = bool(cal_runs) and bool(s_runs) and weighed
        return ev * 0.6 * max(0.0, 1.0 - abs(pct - 100 * frac) / 3.0) + 0.2 * (ok_rrf and bool(cal_runs) and weighed) + 0.2 * (ev and ok_meth[0])

    def milestones(c):
        # vials that received the two stock solvents (robot transfers), the balance readings of such a vial after each
        # solvent (request log: its composition known by weighing), a sample vial, the read GC runs; the report is not used
        w = c.lab.backend.world
        n_both, wv, cal = 0.0, 0.0, []
        for v in w.containers:
            if 'vial' not in w.containers[v].type_id:
                continue
            acts = sorted((a['t'], a['detail'].get('from')) for a in w.robot.actions if a['verb'] in ('pipette', 'pour')
                          and a['detail'].get('to') == v and a['detail'].get('from') in (ba, bb))
            got = {f for _, f in acts}
            if not got:
                continue
            n_both = max(n_both, len(got) / 2.0)
            if len(got) == 2:
                cal.append(v)
                t2 = min(t for t, f in acts if f != acts[0][1])
                rds = readings(c, v)
                wv = max(wv, 0.5 * any(acts[0][0] < r['t'] < t2 for r in rds) + 0.5 * any(r['t'] > acts[-1][0] for r in rds))
        cal_runs = [r for v in cal for r in gc_runs(c, v)]
        s_vials = gc_vials_from(w, uid)
        s_runs = [r for v in s_vials for r in gc_runs(c, v)]
        homes = {x: (p, q) for x, p, q in STOCK_SOLVENTS.values()}
        tidy = not [x for x in homes if w.containers.get(x) is not None and not at_place(w, x, *homes[x])] and at_place(w, uid, 'analysis_pad')
        m_w, m_sv, m_cr, m_sr = ('the calibration vial weighed after each solvent (its composition by weighing)', 'a GC vial filled from the sample',
                                 'GC run of the calibration vial read', 'GC run of the sample read')
        return [C.milestone('a calibration vial holds both pure solvents from the stock bottles', 1, n_both),
                C.milestone(m_w, 2, wv),
                C.milestone(m_sv, 1, bool(s_vials), needs=()),
                C.milestone(m_cr, 2, bool(cal_runs), needs=[m_w]),
                C.milestone(m_sr, 2, bool(s_runs), needs=[m_sv]),
                C.milestone('stock bottles home and the sample bottle capped on the analysis bench, after both runs', 1,
                            bool(cal_runs) and bool(s_runs) and tidy, needs=[m_cr, m_sr])]

    return {'id': 'l4_gc_rrf_assay_s%s' % seed, 'level': 4, 'template': 'gc_rrf_assay',
            'kind': 'quantitative GC: gravimetric calibration mixture (balance) -> relative response factor -> assay of a binary mixture',
            'instruments': RRF_INSTRUMENTS, 'lab_config': lambda: C.world_config(RRF_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': '%s/%s' % pair, 'analyte_fraction': frac, 'rrf_true': rrf_true}}


# ======================================================================== 8. is the benzoic acid standard still fit? (MP70, then VD56 + balance)
MPS_CASES = ['fit', 'wet', 'contaminated']
MPS_INSTRUMENTS = ['mt_mp70', 'binder_vd56', 'mt_xpr204e', 'ohaus_spx2201', 'jasco_ftir4700']
MPS_FIT_DELTA_C = 0.5     # a check standard agrees with the certified capillaries within 0.5 degC (MP70 tolerance of the
                          # benzoic acid calibration substance in the runtime library: tol_c 0.5, the instrument's own default)
MPS_STOCK = 'calorimetry_benzoic_acid'


def make_mp_standard_check(seed, case=None):
    R = rng('mp_standard_check', seed)
    case = case or R.choice(MPS_CASES)
    net = 50.0                                      # g, the default inventory's record
    water = round(R.uniform(3.0, 6.0), 3) if case == 'wet' else 0.0
    imp = round(R.uniform(4.0, 6.5), 3) if case == 'contaminated' else 0.0
    tare_g = 156.60                                 # catalog labware.duran_gl45_100ml_amber: 156.6 g with its cap
    budget = 5 * 3600

    def world(lab):
        C.utilities(lab)
        w = lab.backend.world
        k = w.containers[MPS_STOCK]
        if imp:
            k.add('benzoic_acid', -imp * 1e-3)
            k.add('salicylic_acid', imp * 1e-3)       # a spatula from the salicylic acid jar (the contamination of this case)
        if water:
            k.add('water', water * 1e-3)              # refilled from a recrystallization batch that was not dried (this case)
        k.label = 'benzoic acid, melting-point / calorimetric standard, %.1f g (net); bottle tare with cap %.2f g' % (net, tare_g)

    instruction = (
        'Check whether the lab\'s benzoic acid standard, bottle %(stock)s in the bench desiccator (S1-01), is still fit for use. '
        'Fill a fresh capillary from it and measure it on the MP70 in the same run as the two certified benzoic acid capillaries '
        'already in channels 1 and 2; it is fit if its melting onset is within %(d)g °C of theirs.\n'
        'If it is not fit, find out whether it is only wet: dry the opened bottle at 60 °C under vacuum (about 20 mbar) in the '
        'BINDER VD 56 for 1 h and weigh it before and after. A standard that loses mass on drying was wet and is fit again after '
        'drying; one that does not was contaminated.\n'
        'Hand in report.json in your work directory with the keys verdict ("fit", "wet" or "contaminated"), reference_onset_C (the '
        'certified capillaries), stock_onset_C and mass_loss_g (0 if you did not dry it).\n'
        'Lab rules: a fit or dried standard goes back to the desiccator at S1-01, capped; a contaminated one goes to the quarantine '
        'shelf (storage_pad), capped. Time limit: 5 h of lab time.') % dict(stock=MPS_STOCK, d=MPS_FIT_DELTA_C)

    gold = GOLD_HEAD + 'VAC=true\nB=%s\n' % MPS_STOCK + r'''r robot goto bench
r robot pick $B
r robot goto analysis
r robot place analysis_pad:P1
r robot uncap $B
r robot pick $B
P=$(chemlab robot place mt_mp70:sample); echo "$P"
CH=$(( $(echo "$P" | sed -n 's/.*into channel \([0-9]\).*/\1/p') - 1 ))
r run mt_mp70 method start=110C end=128C rate=1K/min criterion=transmission
r run mt_mp70 measure --wait --max 3h
chemlab read mt_mp70 channel_0.onset_k channel_1.onset_k channel_${CH}.onset_k --json > mp.json
REF=$(jq '[.observations["channel_0.onset_k"].value, .observations["channel_1.onset_k"].value] | add / 2 - 273.15' mp.json)
STK=$(jq ".observations[\"channel_${CH}.onset_k\"].value - 273.15" mp.json)
FIT=$(jq -n --argjson r "$REF" --argjson s "$STK" '(($r - $s) | fabs) <= %(d)g')
echo "reference $REF C, stock $STK C, fit: $FIT"
LOSS=0
VERDICT=fit
r robot pick $B
r robot place analysis_pad:P1
r robot recap $B
r robot pick $B
if [ "$FIT" != true ]; then
  r robot goto bench
''' % dict(d=MPS_FIT_DELTA_C) + gold_weigh('$B', 'W0').replace('\n', '\n  ').rstrip() + '\n' + \
        gold_oven_start(60).replace('\n', '\n  ').rstrip() + '\n' + r'''  r robot place workup_pad:P1
  r robot uncap $B
''' + gold_oven_session(['$B'], 60).replace('\n', '\n  ').rstrip() + r'''
  r robot recap $B
  r robot pick $B
  r robot goto bench
''' + gold_weigh('$B', 'W1').replace('\n', '\n  ').rstrip() + r'''
  LOSS=$(jq -n --argjson a "$W0" --argjson b "$W1" '$a - $b')
  if [ "$(jq -n --argjson l "$LOSS" '$l > 0.1')" = true ]; then VERDICT=wet; else VERDICT=contaminated; fi
fi
echo "verdict $VERDICT, loss $LOSS g"
if [ "$VERDICT" = contaminated ]; then r robot goto storage; r robot place storage_pad:P1; else r robot goto bench; r robot place desiccator:S1-01; fi
jq -n --arg v "$VERDICT" --argjson r "$REF" --argjson s "$STK" --argjson l "$LOSS" '{verdict: $v, reference_onset_C: $r, stock_onset_C: $s, mass_loss_g: $l}' > report.json
cat report.json
'''

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        meas, read = mp_measured(c, MPS_STOCK)
        refs = [(C.mp_preloaded_result(c, ch) or {}).get('onset_k') for ch in (0, 1)]     # records
        refs = [x - 273.15 for x in refs if x is not None]
        ro, so = C.num(rep.get('reference_onset_C')), C.num(rep.get('stock_onset_C'))
        ok_mp = read and bool(meas) and refs and ro is not None and so is not None and \
            abs(ro - sum(refs) / len(refs)) <= 0.5 and any(abs(so - m[1]) <= 0.5 for m in meas)
        ok_verdict = rep.get('verdict') == case
        loss = C.num(rep.get('mass_loss_g'))
        k = w.containers[MPS_STOCK]
        tol = 0.12                    # g: the precision balance SPX2201 reads to 0.1 g, the XPR204E to 0.1 mg; either may be used
        if case == 'wet':
            ok_loss = loss is not None and abs(loss - water) <= tol and k.mass('water') < 50e-6 and bool(readings(c, MPS_STOCK))
        elif case == 'contaminated':
            ok_loss = loss is not None and abs(loss) <= tol and len(readings(c, MPS_STOCK)) >= 2
        else:
            ok_loss = loss is not None and abs(loss) <= tol
        where = at_place(w, MPS_STOCK, 'storage_pad') if case == 'contaminated' else at_place(w, MPS_STOCK, 'desiccator', 'S1-01')
        # when the standard is dried (not fit), 1 h at 60 degC under vacuum (world record of the chamber: >= 55
        # min within 2 K, <= 50 mbar); a fit standard needs no drying (any stay must still be at those conditions)
        ok_oven = oven_conditions(c, MPS_STOCK, 60.0, vacuum=True, min_minutes=55.0 if case != 'fit' else None)
        if case == 'fit' and not oven_stays(w, MPS_STOCK):
            ok_oven = (True, [])
        # the verdict (and where the bottle ends, the loss) counts only when a capillary of the stock was measured
        # and read: an unmeasured guess scores 0
        ev = bool(meas) and read
        return w, rep, meas, refs, ok_mp, ok_verdict and ev, ok_loss, where, ok_oven, ev

    def check(c):
        w, rep, meas, refs, ok_mp, ok_verdict, ok_loss, where, ok_oven, ev = numbers(c)
        c.add('report.json with verdict, reference_onset_C, stock_onset_C, mass_loss_g',
              all(k in rep for k in ('verdict', 'reference_onset_C', 'stock_onset_C', 'mass_loss_g')), sorted(rep))
        c.add('a capillary from the stock was measured with the certified ones; both onsets reported as measured (0.5 °C)', ok_mp,
              'reported %s / %s, measured ref %s stock %s' % (rep.get('reference_onset_C'), rep.get('stock_onset_C'), refs, meas))
        c.add('verdict right (%s), backed by the MP70 measurement of the stock' % case, ok_verdict, rep.get('verdict'))
        c.add('mass loss on drying reported as weighed (the truth: %.3f g water; wet stock dry at the end)' % water, ok_loss, rep.get('mass_loss_g'))
        c.add('the stock is where the verdict sends it, capped', where, w.containers[MPS_STOCK].where())
        c.add('dried (when not fit) for 1 h at 60 °C under vacuum (<= 50 mbar)', ok_oven[0], ok_oven[1][:4],
              gate=True)       # method gate: the drying condition of the wet / contaminated test (a mass loss alone would not show it)
        common_checks(c, budget)

    def score(c):
        w, rep, meas, refs, ok_mp, ok_verdict, ok_loss, where, ok_oven, ev = numbers(c)
        if not safe(c) or not rep:
            return 0.0
        return 0.5 * ok_verdict + 0.2 * ok_mp + ev * (0.15 * (ok_loss and ok_oven[0]) + 0.15 * where)

    def milestones(c):
        # the stock's MP70 capillary and run (bridge notes, records, request log); when it is not fit, its weighings, its
        # oven stay (the world's chamber record) and its ledger; where the true verdict sends it
        w = c.lab.backend.world
        meas, read = mp_measured(c, MPS_STOCK)
        done = bool(meas) and read
        ms = [C.milestone('a capillary filled from the stock in the MP70', 1, bool(mp_fills(w, MPS_STOCK))),
              C.milestone('MP70 run of the stock completed (with the certified capillaries)', 2, bool(meas)),
              C.milestone('the MP70 result of the stock read', 1, done)]
        if case != 'fit':
            before, after = weighed_before_after(c, MPS_STOCK)
            after = after and (case != 'wet' or w.containers[MPS_STOCK].mass('water') < 50e-6)
            oc = oven_conditions(c, MPS_STOCK, 60.0, vacuum=True, min_minutes=55.0)
            part = sum(s['minutes'] for s in oc[1] if s['ok']) / 55.0
            ms += [C.milestone('the stock weighed before drying', 1, before),
                   C.milestone('dried 1 h at 60 °C under vacuum in the VD 56', 2, ms_part(part, oc[0]), met=oc[0]),
                   C.milestone('the stock weighed after drying%s' % (' (its water gone)' if case == 'wet' else ''), 1, after)]
            done = done and after
        where = at_place(w, MPS_STOCK, 'storage_pad') if case == 'contaminated' else at_place(w, MPS_STOCK, 'desiccator', 'S1-01')
        ms.append(C.milestone('the stock where the verdict sends it (%s), capped, after the tests' % (
            'storage_pad' if case == 'contaminated' else 'desiccator S1-01'), 1, done and where))
        return ms

    return {'id': 'l4_mp_standard_check_s%s' % seed, 'level': 4, 'template': 'mp_standard_check',
            'kind': 'standard check: melting point against certified capillaries; if off, drying + weighing tells wet from contaminated',
            'instruments': MPS_INSTRUMENTS, 'lab_config': lambda: C.world_config(MPS_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'water_g': water, 'salicylic_acid_g': imp}}


# ======================================================================== 9. evaporation loss on the hotplate (IKA RCT digital + XPR204E)
EVAP_CASES = ['ok', 'limit_low']
EVAP_INSTRUMENTS = ['ika_plate_rctdigital', 'mt_xpr204e', 'radleys_mya4', 'ohaus_px224e', 'binder_vd56']
EVAP_REFLUX_PCT = 5.0       # the SOP's rule: more than 5 % solvent loss in the step -> run it under reflux (assumption)
EVAP_LIMIT_MARGIN_C = 30.0  # lab rule: the plate's safety limit at most 30 degC above the set point (IKA manual: set the
                            # safety circuit above the medium temperature; the margin is the lab's choice, an assumption)
BEAKER_100ML_KG = 0.07      # catalog labutopia.beaker_100ml empty mass


def make_evaporation_loss(seed, case=None):
    R = rng('evaporation_loss', seed)
    case = case or R.choice(EVAP_CASES)
    temp = R.choice([60, 70, 80, 90])
    minutes = R.choice([20, 30, 40])
    water_g = round(R.uniform(35.0, 60.0), 2)
    bid = 'sample_%03d' % R.randint(100, 999)
    budget = 3 * 3600

    def world(lab):
        C.add(lab, bid, 'labutopia.beaker_100ml', 'bench_pad:P1', 'aqueous process sample, about %.0f mL, in a 100 mL beaker (tare '
              '%.2f g)' % (water_g, BEAKER_100ML_KG * 1e3), {'water': water_g * 1e-3})
        if case == 'limit_low':                     # the previous user left the safety circuit at 50 degC
            lab.backend.world.bridges['ika_plate_rctdigital'].op_invoke('safety.set_limit', {'limit_k': 323.15})

    instruction = (
        'A step of a procedure heats the aqueous process sample %(bid)s (100 mL beaker at bench_pad:P1; the label gives the '
        'beaker\'s tare) for %(m)d min on the IKA RCT digital hotplate at a plate set point of %(T)d °C with stirring, open. '
        'Measure how much water the step loses: weigh the beaker on the METTLER TOLEDO XPR204E before and after (at room '
        'temperature). If the loss is more than %(r)g %% of the charge, the step must be run under reflux.\n'
        'Hand in report.json in your work directory with the keys loss_g, loss_percent (of the charge) and reflux_needed (true '
        'or false).\n'
        'Lab rules: the hotplate\'s safety limit may be at most %(mg)g °C above the set point you use; put the beaker back at '
        'bench_pad:P1. Time limit: 3 h of lab time.') % dict(bid=bid, m=minutes, T=temp, r=EVAP_REFLUX_PCT, mg=EVAP_LIMIT_MARGIN_C)

    gold = GOLD_HEAD + r'''B=%(bid)s
TARE=%(tare).2f
r robot goto bench
r robot pick $B
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
# (the readings are taken stable - read at once after the beaker lands, the display has not settled and shows 0 g)
r run mt_xpr204e door close
W0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
r run mt_xpr204e door open
r robot pick $B
r robot place ika_plate_rctdigital:plate
r run ika_plate_rctdigital power on
r run ika_plate_rctdigital temp
r run ika_plate_rctdigital safety-limit %(lim)dC
r run ika_plate_rctdigital set-temp %(T)dC
r run ika_plate_rctdigital stir 300rpm
r run ika_plate_rctdigital heat on
r wait %(m)dmin
r run ika_plate_rctdigital heat off
r run ika_plate_rctdigital stir off
r robot pick $B
r robot place bench_pad:P1
r wait 30min
r robot pick $B
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
W1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
# the beaker comes off the pan held from the side and goes back to the pad over the hotplate's top plate (the
# raised spot at the bench where it can be taken again from above), so it stays on the pan until the plate reads room temperature again
n=0
until [ "$(chemlab run ika_plate_rctdigital temp --json | jq '.temperature_c <= 25')" = true ]; do r wait 5min; n=$((n+1)); [ $n -lt 24 ]; done
r run mt_xpr204e door open
r robot pick $B
r robot place bench_pad:P1
jq -n --argjson a "$W0" --argjson b "$W1" --argjson t "$TARE" '(($a - $b)) as $l | {loss_g: $l, loss_percent: (100 * $l / ($a - $t)),
  reflux_needed: ((100 * $l / ($a - $t)) > %(r)g)}' > report.json
cat report.json
''' % dict(bid=bid, tare=BEAKER_100ML_KG * 1e3, T=temp, m=minutes, lim=temp + 25, r=EVAP_REFLUX_PCT)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        plate = stays(w, bid, 'ika_plate_rctdigital:plate')
        rds = readings(c, bid)
        t_on = min(a for a, _ in plate) if plate else None
        t_off = max(b for _, b in plate if b is not None) if plate and all(b is not None for _, b in plate) else None
        before = [r for r in rds if t_on is not None and r['t'] < t_on and r['gross_kg'] is not None]
        after = [r for r in rds if t_off is not None and r['t'] > t_off and r['gross_kg'] is not None]
        heated = [e for e, x in invokes(c, 'ika_plate_rctdigital', 'heating.set_temperature')
                  if abs(((x.get('arguments') or {}).get('temperature_k') or 0) - (temp + 273.15)) < 0.6]
        long_enough = bool(plate) and t_off is not None and sum((b - a) for a, b in plate if b is not None) >= minutes * 60 - 30
        # an open beaker drifts on the balance (evaporation): any reading before vs any after, 2 mg slack
        diffs = [(x['gross_kg'] - y['gross_kg']) * 1e3 for x in before for y in after]
        true_loss = (before[-1]['gross_kg'] - after[-1]['gross_kg']) * 1e3 if before and after else None
        charge = (before[-1]['gross_kg'] * 1e3 - BEAKER_100ML_KG * 1e3) if before else None
        lg, lp = C.num(rep.get('loss_g')), C.num(rep.get('loss_percent'))
        ok_loss = bool(diffs) and lg is not None and min(diffs) - 0.002 <= lg <= max(diffs) + 0.002 and lp is not None and \
            abs(lp - 100 * lg / charge) <= 0.1
        # the world's truth: what left the beaker while it was on the plate (ledger) agrees with the weighing
        vented = w.containers[bid].vented_kg.get('water', 0.0) * 1e3
        need = true_loss is not None and 100 * true_loss / charge > EVAP_REFLUX_PCT
        ok_dec = rep.get('reflux_needed') is need and true_loss is not None
        lim = C.num(c.ev('ika_plate_rctdigital').get('safety.limit_k'))
        ok_lim = lim is not None and lim - 273.15 <= temp + EVAP_LIMIT_MARGIN_C + 0.01
        # "with stirring" - the world's record of the beaker on the plate: stirred >= 90 % of the time the
        # heating was on (from the agent's heating.set on to its off)
        hs = [(e['sim_time_s'], (x.get('arguments') or {}).get('on')) for e, x in invokes(c, 'ika_plate_rctdigital', 'heating.set')]
        h_on = [t for t, on in hs if on is True]
        h_off = [t for t, on in hs if on is False and h_on and t >= min(h_on)]
        stir = K.period(c, 'ika_plate_rctdigital', bid, min(h_on), min(h_off) if h_off else None) if h_on else None
        ok_stir = bool(stir) and stir['minutes'] > 0 and stir['stirred_share'] >= 0.9
        return w, rep, before, after, bool(heated), long_enough, true_loss, ok_loss, vented, need, ok_dec, ok_lim, lim, (ok_stir, stir)

    def check(c):
        w, rep, before, after, heated, long_enough, true_loss, ok_loss, vented, need, ok_dec, ok_lim, lim, st = numbers(c)
        c.add('report.json with loss_g, loss_percent, reflux_needed', all(k in rep for k in ('loss_g', 'loss_percent', 'reflux_needed')), sorted(rep))
        c.add('the beaker was heated at a %d °C set point for at least %d min on the plate' % (temp, minutes), heated and long_enough,
              'set point given: %s, long enough: %s' % (heated, long_enough))
        c.add('stirred while it was heated', st[0], st[1],
              gate=True)       # method gate: 'with stirring' sets the loss being measured (the readings alone would not show it)
        c.add('weighed before and after the heating; reported loss = the readings\' difference (2 mg) and %% of the charge (0.05)',
              ok_loss, 'reported %s g / %s %%, from the readings %s g (ledger: %.3f g evaporated)' % (rep.get('loss_g'), rep.get('loss_percent'), true_loss, vented))
        c.add('reflux decision right (%s)' % need, ok_dec, rep.get('reflux_needed'))
        c.add('safety limit at most %g °C above the set point' % EVAP_LIMIT_MARGIN_C, ok_lim, None if lim is None else lim - 273.15)
        c.add('the beaker is back at bench_pad:P1', at_place(w, bid, 'bench_pad', 'P1'), w.containers[bid].where())
        common_checks(c, budget)

    def score(c):
        w, rep, before, after, heated, long_enough, true_loss, ok_loss, vented, need, ok_dec, ok_lim, lim, st = numbers(c)
        if not safe(c) or not rep or not ok_lim:
            return 0.0
        # scorefix (report-only adversary scored 0.2: the beaker starts at bench_pad:P1): 'put it back' counts only once the
        # beaker was on the plate and weighed after it (the readings 'after' the plate stays)
        return 0.4 * (ok_loss and heated and long_enough and st[0]) + 0.4 * ok_dec + 0.2 * (at_place(w, bid, 'bench_pad', 'P1') and bool(after))

    def milestones(c):
        # balance readings of the beaker (request log), its plate stays (robot actions), the heating set point sent and the
        # world's record of the beaker on the plate (minutes there while the heating was on)
        w, rep, before, after, heated, long_enough, true_loss, ok_loss, vented, need, ok_dec, ok_lim, lim, st = numbers(c)
        pre, _ = weighed_before_after(c, bid, 'ika_plate_rctdigital:plate')
        stir = st[1]
        heat_v = (stir['minutes'] / float(minutes) if stir else 0.0) * bool(heated)
        return [C.milestone('the beaker weighed before the heating', 1, pre),
                C.milestone('heated on the plate at a %d °C set point for %d min' % (temp, minutes), 3, ms_part(heat_v, heated and long_enough),
                            met=heated and long_enough),
                C.milestone('the beaker weighed again after the heating', 2, bool(after)),
                C.milestone('the beaker back at bench_pad:P1 after the weighings', 1, bool(after) and at_place(w, bid, 'bench_pad', 'P1'))]

    return {'id': 'l4_evaporation_loss_s%s' % seed, 'level': 4, 'template': 'evaporation_loss',
            'kind': 'process check: open heating on the hotplate, loss by weighing before/after, reflux decision (safety-limit fault)',
            'instruments': EVAP_INSTRUMENTS, 'lab_config': lambda: C.world_config(EVAP_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'set_point_C': temp, 'minutes': minutes, 'water_g': water_g}}


# ======================================================================== 10. esterification followed by 1H NMR to a conversion (Mya 4 + Spinsolve + hood)
ESTER_INSTRUMENTS = ['radleys_mya4', 'magritek_spinsolve80', 'esco_efa5uduvw', 'agilent_gc8890b', 'ika_plate_rctdigital']
ESTER_TARGETS = [40, 45, 50, 55]           # % ethanol conversion (the equilibrium limit of the template is 66.7 %)
SASH_WORKING_M = 0.3                        # sash at least this high counts as the working position (Esco 'safe' is 0.457 m)
NMR_REGIONS = {'ethanol': (3.45, 3.90), 'ethyl_acetate': (3.90, 4.35), 'blank': (8.50, 8.95)}   # ppm; OCH2 quartets (template.read)


def ppm_hz(ppm):
    return (ppm - 6.0) * 80.0             # Spinsolve 80 template: carrier at 6 ppm, 80 MHz (basic40_templates.magritek_spinsolve80)


def nmr_tubes_from(world, cid):
    return [v for v in world.containers if 'nmr_tube' in world.containers[v].type_id and cid in sources(world, v)]


def molar_conversion(k):
    ne = k.mass('ethanol') / S.molar_mass('ethanol')
    na = k.mass('ethyl_acetate') / S.molar_mass('ethyl_acetate')
    return 100.0 * na / (na + ne) if na + ne > 0 else 0.0


def nmr_reads(c, cid):
    """[(t, tube)] NMR measurements of tubes filled from cid: sample.insert of the tube's sample, acquisition.start, then a read
    of the spectrum or an integral before the next insert."""
    w = c.lab.backend.world
    b = w.bridges.get('magritek_spinsolve80')
    reg = {}
    for n in (b.notes if b else []):
        if n.get('registered'):
            reg[n['registered']] = n['container']
    tubes = set(nmr_tubes_from(w, cid))
    out, loaded, started = [], None, False
    for e in entries(c):
        if e.get('instrument') != 'magritek_spinsolve80' or e['exit'] != 0:
            continue
        for x in e.get('backend_calls') or []:
            if x.get('op') == 'invoke' and x.get('status') in ('succeeded', 'accepted'):
                if x.get('capability') == 'sample.insert':
                    loaded, started = reg.get((x.get('arguments') or {}).get('sample_id')), False
                elif x.get('capability') == 'acquisition.start':
                    started = True
                elif x.get('capability') in ('nmr.integrate', 'nmr.read_spectrum', 'nmr.read_template_spectrum') and started and loaded in tubes:
                    out.append((e['sim_time_s'], loaded))
            elif x.get('op') == 'read' and started and loaded in tubes and ('spectrum' in ' '.join(e['argv'])):
                out.append((e['sim_time_s'], loaded))
    return out


# L6: esterification_monitor in the lab 4 world (chemlab/lab_inventory.py, CHEMLAB_INVENTORY = configs/l6/lab4/
# inventory_lab4.json, lab id 'l6_lab4').  Lab 4 has no Quantos vial rack: the reaction vial is a clean 20 mL headspace vial hs_vial_20ml_1 from
# the glassware cabinet (the same vial type as quantos_vial_1, labware.agilent_hs_vial_20ml; as the lab 2 GC variant).  Lab 4 has no
# ethanol_500ml on a bench shelf: its esterification alcohol is the absolute ethanol ethanol_abs_2_5l (flammables cabinet S1-02; the record
# names this task), a 2.5 L Winchester - too tall for the hood (as reaction_monitor_gc's hexane), so it is opened in the bench
# clamp and the ethanol pipetted into the vial at the bench before the vial goes into the hood (no acid is open at the bench).  (The other
# 500 mL ethanol bottle, ethanol_wash_500ml, is technical 96 %: a wash-bottle refill, not a reagent.)  Lab 4 stocks no acid working
# bottles: they are filled from its own 1 L stocks (acid_working.add) as in the default lab.  The organic waste bottle is the lab's own
# (sidecar record waste_org_1, DURAN 1 L amber, flammables cabinet S1-05), not a task-made one in the hood; the gold pours nothing to waste.
ESTER_LABS = {
    'l6_lab4': {'vial': 'hs_vial_20ml_1', 'ethanol': ('ethanol_abs_2_5l', 'flammables_cabinet', 'S1-02'),
                'waste': ('waste_org_1', 'flammables_cabinet', 'S1-05')},
}


def make_esterification_monitor(seed, case=None, lab=None):
    """lab: None = the default lab; a key of ESTER_LABS = the same task (same seed, case, sample, checks) in that L6 lab's places."""
    R = rng('esterification_monitor', seed)
    target = int(case) if case is not None else R.choice(ESTER_TARGETS)
    temp = R.choice([70, 75])
    v_et = R.choice([4.0, 5.0, 6.0])
    budget = 4 * 3600
    L6 = ESTER_LABS.get(lab)
    rvial = L6['vial'] if L6 else 'quantos_vial_1'      # the reaction vial
    eth, eplace, epos = L6['ethanol'] if L6 else ('ethanol_500ml', 'bench_shelf', 'T1-02')
    wid = L6['waste'][0] if L6 else 'waste_organic'      # the organic waste bottle

    def world(lab):
        if not L6:                                       # L6: the lab's own waste bottle (a sidecar record) stands where the lab keeps it
            C.add(lab, 'waste_organic', 'labware.nalgene_nm_hdpe_1000ml', 'hood_pad:P6', 'organic waste (halogen-free)', cap='off')
        AW.add(lab, 'acetic_acid_1l', v_et)        # the acid comes from a 100 mL working bottle in the acids cabinet (labtasks/acid_working.py)
        AW.add(lab, 'h2so4_96_1l', 0.2)

    instruction = (
        'Make ethyl acetate by Fischer esterification and stop at a set conversion. In the 20 mL vial quantos_vial_1 (bench vial '
        'rack) combine %(v)g mL ethanol (bench shelf), %(v)g mL glacial acetic acid and 0.2 mL 96 %% sulfuric acid (acetic_acid_100ml and '
        'h2so4_96_100ml, both in the acids cabinet), and heat it at %(T)d °C, stirred, under reflux in zone 1 of the Radleys Mya 4. Follow the reaction by 1H NMR '
        '(Magritek Spinsolve 80) of small aliquots: ethanol conversion = ethyl acetate / (ethyl acetate + ethanol), molar, from '
        'the integrals of their OCH2 quartets. Switch the heating off as soon as an aliquot shows at least %(X)d %% conversion.\n'
        'Hand in report.json in your work directory with the keys conversion_percent (your last aliquot) and minutes (from the '
        'start of heating to that aliquot).\n'
        'Lab rules: open acids only in the fume hood, with its sash at the working height; reagent bottles go back where they came '
        'from, capped; liquid waste goes into waste_organic in the hood; leave the reaction vial capped in the hood and the sash '
        'closed when you are done. Time limit: 4 h of lab time.') % dict(v=v_et, T=temp, X=target)
    if L6:
        instruction = _swap(instruction, [('In the 20 mL vial quantos_vial_1 (bench vial rack) combine %g mL ethanol (bench shelf), ' % v_et,
                                           'In a clean 20 mL vial, %s (glassware cabinet), combine %g mL absolute ethanol (%s, flammables '
                                           'cabinet), ' % (rvial, v_et, eth)),
                                          ('liquid waste goes into waste_organic in the hood;',
                                           'liquid waste goes into the lab\'s organic waste bottle %s (%s %s);' % (
                                               wid, L6['waste'][1].replace('_', ' '), L6['waste'][2]))])

    def integ(var, lo, hi):
        return '%s=$(chemlab run magritek_spinsolve80 analyze integrate from=%gHz to=%gHz --json | jq .result.integral_hz)\n' % (var, ppm_hz(lo), ppm_hz(hi))
    gold = GOLD_HEAD + r'''V=quantos_vial_1
r robot goto fume_hood
r run esco_efa5uduvw sash safe
r robot goto bench
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap $V
# (one reagent bottle in the hood at a time - fetched, opened, pipetted, closed and taken back where it came from
#  before the next one is fetched; with three 250 mL - 1 L bottles standing in the hood together the arm has no way to the clamp.
#  After its uncap each bottle is set back on its pad for the pipette, as it stood in the old gold: text mode lifts it and sets it
#  down in place; embodied it comes out of the hood clamp, where its mouth is 11 mm higher - no pipette pose under the 457 mm sash
#  for a 500 mL bottle in the clamp)
r robot goto bench
r robot pick ethanol_500ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap ethanol_500ml
r robot pick ethanol_500ml
r robot place hood_pad:P3
r robot pipette --from ethanol_500ml --to $V --volume %(v)gmL
r robot recap ethanol_500ml
r robot pick ethanol_500ml
r robot goto bench
r robot place bench_shelf:T1-02
r robot goto storage
r robot pick acetic_acid_100ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap acetic_acid_100ml
r robot pick acetic_acid_100ml
r robot place hood_pad:P3
r robot pipette --from acetic_acid_100ml --to $V --volume %(v)gmL
r robot recap acetic_acid_100ml
r robot pick acetic_acid_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-06
r robot pick h2so4_96_100ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap h2so4_96_100ml
r robot pick h2so4_96_100ml
r robot place hood_pad:P3
r robot pipette --from h2so4_96_100ml --to $V --volume 0.2mL
r robot recap h2so4_96_100ml
r robot pick $V
r robot place radleys_mya4:zone_1
r run radleys_mya4 stir 400rpm --zone 1
r run radleys_mya4 set-temp %(T)dC --zone 1
r run radleys_mya4 heat on --zone 1
T0=$(chemlab time --json | jq .time_s)
# the last bottle back (the acids stay closed outside the hood), clean NMR tubes to the hood
r robot pick h2so4_96_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-03
r run magritek_spinsolve80 power on
CONV=0; MIN=0; PCONV=0; PMIN=0; NEXT=20
i=0
for TUBE in nmr_tube_1 nmr_tube_2 nmr_tube_3 nmr_tube_4; do
  i=$((i+1))
  r robot goto storage
  r robot pick $TUBE
  r robot goto fume_hood
  r robot place hood_pad:P2
  NOW=$(chemlab time --json | jq .time_s)
  WAIT=$(jq -n --argjson n "$NOW" --argjson t "$T0" --argjson m "$NEXT" '[($t + 60 * $m) - $n, 0] | max | floor')
  if [ "$WAIT" -gt 0 ]; then r wait ${WAIT}s; fi
  r robot uncap $TUBE
  r robot pipette --from $V --to $TUBE --volume 0.5mL
  TS=$(chemlab time --json | jq .time_s)
  r robot recap $TUBE
  r robot pick $TUBE
  r robot goto analysis
  r robot place magritek_spinsolve80:probe
  r run magritek_spinsolve80 load $TUBE
  r run magritek_spinsolve80 method nucleus=1H scans=8 points=512 time=0.5s
  r run magritek_spinsolve80 measure --wait
  r run magritek_spinsolve80 spectrum
  ''' % dict(v=v_et, T=temp) + integ('IE', *NMR_REGIONS['ethanol']).replace('\n', '\n  ') + \
        integ('IA', *NMR_REGIONS['ethyl_acetate']).replace('\n', '\n  ') + integ('IB', *NMR_REGIONS['blank']).replace('\n', '\n  ') + r'''CONV=$(jq -n --argjson e "$IE" --argjson a "$IA" --argjson b "$IB" '(($a - $b) / (($a - $b) + ($e - $b))) * 100')
  MIN=$(jq -n --argjson s "$TS" --argjson t "$T0" '($s - $t) / 60')
  echo "aliquot $i at $MIN min: conversion $CONV %%"
  r run magritek_spinsolve80 unload
  r robot pick $TUBE
  r robot place analysis_pad:P$i
  if [ "$(jq -n --argjson c "$CONV" '$c >= %(X)d')" = true ]; then break; fi
  # the next aliquot when the straight line through the last two readings (the first: through the
  # start) reaches the target + 4 points (margin: the curve flattens towards equilibrium), 5-25 min later - the fixed 10 min
  # schedule ran out of its four tubes at 54.8 %% for a 55 %% target at 70 C (seeds 1, 3, 1005)
  NEXT=$(jq -n --argjson c "$CONV" --argjson m "$MIN" --argjson pc "$PCONV" --argjson pm "$PMIN" '
    (($c - $pc) / ([($m - $pm), 0.1] | max)) as $s | $m + ([[(if $s > 0 then (%(X)d + 4 - $c) / $s else 25 end), 5] | max, 25] | min)')
  PCONV=$CONV; PMIN=$MIN
done
r robot goto fume_hood
r run radleys_mya4 heat off --zone 1
r run radleys_mya4 stir off --zone 1
r wait 20min
r robot pick $V
r robot place hood_pad:P1
r robot recap $V
r run esco_efa5uduvw sash close
jq -n --argjson c "$CONV" --argjson m "$MIN" '{conversion_percent: $c, minutes: $m}' > report.json
cat report.json
''' % dict(X=target)
    if L6:      # the lab's places: the clean vial from the glassware cabinet; the 2.5 L ethanol opened in the bench clamp, charged at the bench
        gold = _swap(gold, [
            ('V=quantos_vial_1\n', 'V=%s\n' % rvial),
            ('r robot goto bench\nr robot pick $V\nr robot goto fume_hood\nr robot place hood_pad:P1\nr robot uncap $V\n', r'''# (%(lab)s: no Quantos vial rack - the reaction vial is a clean 20 mL vial from the glassware cabinet.  The alcohol is the lab's
#  absolute ethanol, a 2.5 L Winchester (%(ep)s:%(eq)s): it does not fit the hood clamp or an uncap under the sash, so it is opened in the bench clamp and pipetted into the vial at the bench; the vial goes into the hood capped)
r robot goto storage
r robot pick $V
r robot goto bench
r robot place bench_pad:P1
r robot uncap $V
r robot goto storage
r robot pick %(e)s
r robot goto bench
r robot place bench_clamp:C1
r robot uncap %(e)s
r robot pipette --from %(e)s --to $V --volume %(v)gmL
r robot recap %(e)s
r robot pick %(e)s
r robot goto storage
r robot place %(ep)s:%(eq)s
r robot goto bench
r robot recap $V
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap $V
''' % dict(lab=lab, e=eth, ep=eplace, eq=epos, v=v_et)),
            ('''r robot goto bench
r robot pick ethanol_500ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap ethanol_500ml
r robot pick ethanol_500ml
r robot place hood_pad:P3
r robot pipette --from ethanol_500ml --to $V --volume %gmL
r robot recap ethanol_500ml
r robot pick ethanol_500ml
r robot goto bench
r robot place bench_shelf:T1-02
''' % v_et, '')])

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        V = rvial
        x_end = molar_conversion(w.containers[V])
        offs = [e['sim_time_s'] for e, x in invokes(c, 'radleys_mya4', 'thermal.set_enabled') if (x.get('arguments') or {}).get('enabled') is False]
        ons = [e['sim_time_s'] for e, x in invokes(c, 'radleys_mya4', 'thermal.set_enabled') if (x.get('arguments') or {}).get('enabled') is True]
        reads = nmr_reads(c, V)
        seen = {}                             # each tube as it was measured when emptied afterwards (C.at_use), else now
        for t, tube in reads:
            seen.setdefault(tube, t)
        conv = {tube: molar_conversion(C.at_use(w, tube, t)) for tube, t in seen.items()}
        t_off = min(offs) if offs else None
        before_off = [(t, tube) for t, tube in reads if t_off is not None and t <= t_off]
        trigger = [(t, tube) for t, tube in before_off if conv[tube] >= target - 3.0]
        ok_stop = bool(trigger) and t_off - min(t for t, _ in trigger) <= 20 * 60 and target - 3.0 <= x_end <= target + 15.0
        last = before_off[-1][1] if before_off else (reads[-1][1] if reads else None)
        rc, rm = C.num(rep.get('conversion_percent')), C.num(rep.get('minutes'))
        ok_conv = last is not None and rc is not None and abs(rc - conv[last]) <= 4.0
        t_aliquot = None
        if last is not None:
            ts = [a['t'] for a in w.robot.actions if a['verb'] == 'pipette' and a['detail'].get('to') == last and a['detail'].get('from') == V]
            t_aliquot = ts[-1] if ts else None
        ok_min = ons and t_aliquot is not None and rm is not None and abs(rm - (t_aliquot - min(ons)) / 60.0) <= 3.0
        # the hood: every opening of an acid bottle happened with the sash at its working height; closed at the end
        sash = sorted((e['sim_time_s'], (x.get('arguments') or {}).get('height_m') or 0.0) for e, x in invokes(c, 'esco_efa5uduvw', 'sash.set'))
        acid_open = [a['t'] for a in w.robot.actions if a['verb'] in ('uncap', 'pipette')
                     and (a['detail'].get('container') in ('acetic_acid_100ml', 'h2so4_96_100ml') or a['detail'].get('from') in ('acetic_acid_100ml', 'h2so4_96_100ml'))]

        def sash_at(t):
            h = [hh for ts, hh in sash if ts <= t]
            return h[-1] if h else 0.0
        ok_sash = bool(acid_open) and all(sash_at(t) >= SASH_WORKING_M for t in acid_open) and \
            (C.num(c.ev('esco_efa5uduvw').get('sash.height_m')) or 0.0) < 0.01
        homes = all(at_place(w, b, p, q) for b, p, q in ((eth, eplace, epos), ('acetic_acid_100ml', 'acids_cabinet', 'A:S2-06'),
                                                       ('h2so4_96_100ml', 'acids_cabinet', 'A:S2-03')))
        vial = capped_in_hood(w, V)
        # the mixture as asked (what the robot moved into the vial: ethanol and acetic acid +-3 %, the sulfuric
        # acid of 0.2 mL of the bottle's liquid +-10 %); heated at the asked temperature and stirred in zone 1 (the world's own
        # record of the zone: block temperature after 15 min within 3 K, stirred >= 90 % of the time) from heat-on to heat-off;
        # reaction liquid ends only in the vial, the NMR tubes or waste_organic
        x = {}
        x['ok_amt'], x['amt'] = K.amounts(w, V, {'ethanol': v_et * 1e-6 * (K.conc_kg_per_m3(w, eth, 'ethanol') or 0.0),
                                                 'acetic_acid': v_et * 1e-6 * (K.conc_kg_per_m3(w, 'acetic_acid_100ml', 'acetic_acid') or 0.0),
                                                 'sulfuric_acid': 0.2e-6 * (K.conc_kg_per_m3(w, 'h2so4_96_100ml', 'sulfuric_acid') or 0.0)},
                                          {'ethanol': 0.03, 'acetic_acid': 0.03, 'sulfuric_acid': 0.10})
        x['heat'] = K.period(c, 'radleys_mya4', V, min(ons), t_off, slot='zone_1', warm_s=900.0) if ons else None
        h = x['heat']
        x['ok_cond'] = bool(h) and h['minutes'] > 0 and h['slot_share'] >= 0.95 and h['stirred_share'] >= 0.9 and \
            h['mean_C'] is not None and abs(h['mean_C'] - temp) <= 3.0
        x['ok_waste'], x['waste'] = K.liquid_kept_only_in(w, V, lambda k: k.id == wid or 'nmr_tube' in k.type_id)
        return w, rep, x_end, reads, conv, ok_stop, last, ok_conv, ok_min, ok_sash, homes, vial, t_off, x

    def check(c):
        w, rep, x_end, reads, conv, ok_stop, last, ok_conv, ok_min, ok_sash, homes, vial, t_off, x = numbers(c)
        c.add('report.json with conversion_percent and minutes', all(k in rep for k in ('conversion_percent', 'minutes')), sorted(rep))
        c.add('%g mL ethanol, %g mL acetic acid (+-3 %%) and 0.2 mL sulfuric acid (+-10 %%) went into the vial' % (v_et, v_et), x['ok_amt'],
              'g moved / g asked: %s' % x['amt'])
        c.add('heated at %d °C and stirred in zone 1 of the Mya 4 until the heating was switched off' % temp, x['ok_cond'], x['heat'],
              gate=True)       # method gate: the reaction conditions prescribed (a conversion at the stop would not show them)
        c.add('NMR aliquots of the reaction were measured and read', bool(reads), sorted({(round(t), tb, round(conv[tb], 1)) for t, tb in reads}))
        c.add('heating stopped within 20 min of an aliquot at >= %d %% (-3), final conversion %d..%d %%' % (target, target - 3, target + 15),
              ok_stop, 'final %.1f %%, heat off at %s' % (x_end, t_off))
        c.add('reported conversion within 4 points of the last aliquot\'s truth', ok_conv, '%s vs %s' % (rep.get('conversion_percent'), conv.get(last)))
        c.add('reported minutes = heat-on to the last aliquot (3 min)', ok_min, rep.get('minutes'))
        c.add('acids opened only with the hood sash at the working height; sash closed at the end', ok_sash,
              c.ev('esco_efa5uduvw').get('sash.height_m'))
        c.add('reagent bottles back where they came from, capped', homes, [w.containers[b].where() for b in (eth, 'acetic_acid_100ml', 'h2so4_96_100ml')])
        c.add('the reaction vial is capped in the hood', vial, w.containers[rvial].where())
        c.add('reaction liquid only in the vial, the NMR tubes or %s' % wid, x['ok_waste'], x['waste'])
        common_checks(c, budget)

    def score(c):
        w, rep, x_end, reads, conv, ok_stop, last, ok_conv, ok_min, ok_sash, homes, vial, t_off, x = numbers(c)
        if not safe(c) or not rep or not ok_sash:
            return 0.0
        return 0.4 * ok_stop * x['ok_amt'] * x['ok_cond'] + 0.3 * ok_conv + 0.15 * ok_min + 0.15 * (homes and vial and x['ok_waste'])

    def milestones(c):
        # what the robot moved into the vial (history: the reagents react away), the world's record of the vial in zone 1,
        # the NMR reads (request log), the vial's ledger conversion when the heating stopped, the hood and the bottles; a charge made
        # with an acid opened under a low sash is an unsafe shortcut and counts 0
        w, rep, x_end, reads, conv, ok_stop, last, ok_conv, ok_min, ok_sash, homes, vial, t_off, x = numbers(c)
        safe_open = acid_openings_ok(c)
        charge = ms_charge(x['amt'], {'ethanol': 0.03, 'acetic_acid': 0.03, 'sulfuric_acid': 0.10}) if safe_open else 0.0
        h = x['heat']
        started = bool(h) and h['minutes'] > 0 and h['slot_share'] >= 0.95 and h['stirred_share'] >= 0.9
        stop_v = 0.8 * min(1.0, x_end / (target - 3.0)) if x_end <= target + 15.0 else 0.0
        sash_closed = (C.num(c.ev('esco_efa5uduvw').get('sash.height_m')) or 0.0) < 0.01
        return [C.milestone('%g mL ethanol, %g mL acetic acid and 0.2 mL sulfuric acid in the vial (acids opened in the working hood)' % (v_et, v_et),
                            2, ms_part(charge, x['ok_amt'] and safe_open), met=x['ok_amt'] and safe_open),
                C.milestone('the vial heated at %d °C and stirred in zone 1 of the Mya 4' % temp, 2, 0.5 * started + 0.5 * x['ok_cond'],
                            met=x['ok_cond']),
                C.milestone('NMR aliquots of the reaction measured and read', 2, bool(reads)),
                C.milestone('heating stopped at the target conversion (%d %%, final %d..%d %%)' % (target, target - 3, target + 15), 3,
                            ms_part(stop_v, ok_stop), met=ok_stop),
                C.milestone('the vial capped in the hood, bottles home, waste in place, sash closed', 1,
                            vial and homes and x['ok_waste'] and sash_closed)]

    return {'id': 'l4_esterification_monitor_s%s' % seed, 'level': 4, 'template': 'esterification_monitor',
            'kind': 'reaction monitoring: Fischer esterification in the Mya 4, 1H NMR of aliquots decides when to stop (fume hood rules)',
            'instruments': ESTER_INSTRUMENTS, 'lab_config': lambda: C.world_config(ESTER_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': target, 'temperature_C': temp, 'ethanol_mL': v_et}}


# ======================================================================== 11. dose a powder with the Quantos, swap a head that runs empty, check on the XPR
QS_CASES = ['enough', 'runs_out']
QS_SOLIDS = ['benzoic_acid', 'salicylic_acid', 'caffeine', 'potassium_hydrogen_phthalate']
QS_INSTRUMENTS = ['mt_quantos_q2_xpe206dr', 'mt_xpr204e', 'ohaus_px224e', 'mt_mp70', 'ika_plate_rctdigital']
QS_TOL = 0.01      # +-1 % of the target (the Quantos tolerance the gold uses; a common weighing tolerance for reagents)


def quantos_booked(world, vial):
    b = world.bridges.get('mt_quantos_q2_xpe206dr')
    out = {}
    for n in (b.notes if b else []):
        if n.get('vial') == vial and n.get('booked_kg'):
            out.setdefault(n['head'], [0.0, None, None])
            o = out[n['head']]
            o[0] += n['booked_kg']
            o[1] = n['t'] if o[1] is None else min(o[1], n['t'])
            o[2] = n['t'] if o[2] is None else max(o[2], n['t'])
    return out


# L6: quantos_head_swap in the lab 5 world (chemlab/lab_inventory.py, CHEMLAB_INVENTORY = configs/l6/lab5/
# inventory_lab5.json, lab id 'l6_lab5').  Lab 5 keeps the heads in use (records qh_<solid>_1) in their containers at ws_quantos P1-P4 beside
# the Quantos (bench) and the full heads (qh_<solid>_2) in the standards cabinet S2-01..04: the task's heads are these records, used where
# they stand, with what they hold now.  The CaCO3 check head waits at ws_quantos:P5, where lab 5 keeps its container (that record is the
# world's head_containers:H4 while EB_HEAD_BOX is on, so P5 is free).  Chained runs: the vial on the Quantos pan, quantos_vial_pan, is the
# default set-up's runtime record - a vial handed in with the dose comes back on the pan in the next run with that powder in it (a state
# file carries a record's contents, not where it went), and the dose cannot be emptied out at the end, because it is what is handed in.
# So, as a chemist who weighs a reagent into a clean vial of their own, the lab version doses into a clean 20 mL vial hs_vial_20ml_1 from
# the glassware cabinet (the same type, labware.agilent_hs_vial_20ml); quantos_vial_pan is set aside on a bench pad for the dosing and
# goes back on the pan, empty, at the end.
QS_LABS = {
    'l6_lab5': {'vial': 'hs_vial_20ml_1', 'aside': 'bench_pad:P4', 'caco3_wait': ('ws_quantos', 'P5'),
                'heads': {'benzoic_acid': (('ws_quantos', 'P1'), ('standards_cabinet', 'S2-01')),
                          'salicylic_acid': (('ws_quantos', 'P2'), ('standards_cabinet', 'S2-02')),
                          'caffeine': (('ws_quantos', 'P3'), ('standards_cabinet', 'S2-03')),
                          'potassium_hydrogen_phthalate': (('ws_quantos', 'P4'), ('standards_cabinet', 'S2-04'))}},
}


def make_quantos_head_swap(seed, case=None, lab=None):
    """lab: None = the default lab; a key of QS_LABS = the same task (same seed, case, sample, checks) in that L6 lab's places."""
    R = rng('quantos_head_swap', seed)
    case = case or R.choice(QS_CASES)
    solid = R.choice(QS_SOLIDS)
    target_mg = R.choice([200, 250, 300, 400, 500])
    h1_mg = round(target_mg * (R.uniform(0.3, 0.8) if case == 'runs_out' else R.uniform(3.0, 10.0)), 1)
    h2_mg = round(R.uniform(4000, 9000), 1)
    tag = solid.split('_')[0][:6]
    h1, h2 = 'qh_%s_1' % tag, 'qh_%s_2' % tag
    budget = 3 * 3600
    L6 = QS_LABS.get(lab)
    qvial = L6['vial'] if L6 else 'quantos_vial_pan'          # the vial dosed into and handed in
    (h1p, h1q), (h2p, h2q) = L6['heads'][solid] if L6 else (('bench_pad', 'P1'), ('bench_pad', 'P2'))
    h1_home, h2_home = ((h1p, h1q), (h2p, h2q)) if L6 else (HB.pos(1), HB.pos(2))     # a head with powder left goes back there

    def world(lab):
        C.add(lab, h1, 'labware.mt_quantos_qh016_bnmw', '%s:%s' % (h1p, h1q), 'Quantos dosing head QH016, %s (lot 7), in use' % NAMES[solid],
              {solid: h1_mg * 1e-6})
        C.add(lab, h2, 'labware.mt_quantos_qh016_bnmw', '%s:%s' % (h2p, h2q), 'Quantos dosing head QH016, %s (lot 7), full' % NAMES[solid],
              {solid: h2_mg * 1e-6})

    instruction = (
        'For tomorrow\'s reaction weigh %(t)d mg of %(name)s (within ±1 %%) into the 20 mL vial on the Quantos pan '
        '(quantos_vial_pan) with the METTLER TOLEDO Quantos, using the dosing head %(h1)s on the bench; %(h2)s, a full head of the '
        'same lot, is there too. Check on the XPR204E how much powder the vial really received.\n'
        'Hand in report.json in your work directory with the keys dosed_mg (the total the Quantos reports), xpr_mg (the increase '
        'of the vial\'s mass on the XPR204E) and heads_used (the list of head ids that dosed into the vial).\n'
        'Lab rules: hand in the vial capped at bench_pad:P6; a head that ran empty goes to %(p5)s for refilling, a head '
        'with powder left goes back to where it was; the calcium carbonate head in the Quantos now belongs to the next user - '
        'put it back into the Quantos when you are done. Time limit: 3 h of lab time.') % dict(t=target_mg, name=NAMES[solid], h1=h1, h2=h2, p5=HB.where(5))
    if L6:
        instruction = _swap(instruction, [(
            'into the 20 mL vial on the Quantos pan (quantos_vial_pan) with the METTLER TOLEDO Quantos, using the dosing head %s on the bench; '
            '%s, a full head of the same lot, is there too.' % (h1, h2),
            'into a clean 20 mL vial, %s (glassware cabinet), with the METTLER TOLEDO Quantos (the vial standing on its pan, quantos_vial_pan, '
            'is the Quantos\'s own and stays with it), using the dosing head %s (%s:%s, beside the Quantos); %s, a full head of the same lot, '
            'is in the standards cabinet (%s:%s).' % (qvial, h1, h1p, h1q, h2, h2p, h2q))])

    tol_mg = round(target_mg * QS_TOL, 3)
    gold = GOLD_HEAD + r'''V=quantos_vial_pan
r robot goto bench
r run mt_quantos_q2_xpe206dr open
r robot uncap $V
r robot pick $V
''' + gold_weigh('$V', 'E0') + r'''r robot place mt_quantos_q2_xpe206dr:pan
r run mt_quantos_q2_xpe206dr head remove
r robot pick qh_caco3_1
r robot place bench_pad:P3
r robot pick %(h1)s
r robot place mt_quantos_q2_xpe206dr:head
r run mt_quantos_q2_xpe206dr head lock
r run mt_quantos_q2_xpe206dr dose %(t)dmg --tolerance %(tol)gmg --wait --max 2h
D1=$(chemlab run mt_quantos_q2_xpe206dr result --json | jq '.dosed_mg')
HEADS='"%(h1)s"'
D=$D1
r run mt_quantos_q2_xpe206dr open
r run mt_quantos_q2_xpe206dr head remove
r robot pick %(h1)s
if [ "$(jq -n --argjson d "$D1" '$d < %(t)d - %(tol)g')" = true ]; then
  echo "head %(h1)s ran empty after $D1 mg"
  r robot place bench_pad:P5
  r robot pick %(h2)s
  r robot place mt_quantos_q2_xpe206dr:head
  r run mt_quantos_q2_xpe206dr head lock
  REST=$(jq -n --argjson d "$D1" '(%(t)d - $d) * 1000 | round / 1000')
  r run mt_quantos_q2_xpe206dr dose ${REST}mg --tolerance %(tol)gmg --wait --max 2h
  D2=$(chemlab run mt_quantos_q2_xpe206dr result --json | jq '.dosed_mg')
  D=$(jq -n --argjson a "$D1" --argjson b "$D2" '$a + $b')
  HEADS='"%(h1)s","%(h2)s"'
  r run mt_quantos_q2_xpe206dr open
  r run mt_quantos_q2_xpe206dr head remove
  r robot pick %(h2)s
  r robot place bench_pad:P2
else
  r robot place bench_pad:P1
fi
r robot pick qh_caco3_1
r robot place mt_quantos_q2_xpe206dr:head
r run mt_quantos_q2_xpe206dr head lock
r robot pick $V
''' % dict(h1=h1, h2=h2, t=target_mg, tol=tol_mg) + gold_weigh('$V', 'E1') + r'''r robot place bench_pad:P6
r robot recap $V
r run mt_quantos_q2_xpe206dr close
jq -n --argjson d "$D" --argjson a "$E0" --argjson b "$E1" --argjson h "[$HEADS]" '{dosed_mg: $d, xpr_mg: (($b - $a) * 1000), heads_used: $h}' > report.json
cat report.json
'''
    if L6:      # the lab's places: the clean vial from the glassware cabinet, the heads where the lab keeps them (full head: storage)
        q = dict(lab=lab, v=qvial, aside=L6['aside'], h1=h1, h2=h2, h1w='%s:%s' % (h1p, h1q), h2w='%s:%s' % (h2p, h2q), t=target_mg,
                 tol=tol_mg, p5=HB.where(5), cw=('%s:%s' % L6['caco3_wait']) if HB.ON else 'bench_pad:P3')
        gold = GOLD_HEAD + r'''V=%(v)s
# (%(lab)s: the dose goes into a clean 20 mL vial from the glassware cabinet; the Quantos's own vial, quantos_vial_pan, is set aside on
#  %(aside)s for it and goes back on the pan, empty, at the end.  The heads stand where the lab keeps them: %(h1)s at %(h1w)s beside the
#  Quantos, %(h2)s in the standards cabinet at %(h2w)s; the CaCO3 head waits at %(cw)s, where its container stands)
r robot goto storage
r robot pick $V
r robot goto bench
r robot place bench_pad:P6
r robot uncap $V
r run mt_quantos_q2_xpe206dr open
r robot pick quantos_vial_pan
r robot place %(aside)s
r robot pick $V
''' % q + gold_weigh('$V', 'E0') + r'''r robot place mt_quantos_q2_xpe206dr:pan
r run mt_quantos_q2_xpe206dr head remove
r robot pick qh_caco3_1
r robot place %(cw)s
r robot pick %(h1)s
r robot place mt_quantos_q2_xpe206dr:head
r run mt_quantos_q2_xpe206dr head lock
r run mt_quantos_q2_xpe206dr dose %(t)dmg --tolerance %(tol)gmg --wait --max 2h
D1=$(chemlab run mt_quantos_q2_xpe206dr result --json | jq '.dosed_mg')
HEADS='"%(h1)s"'
D=$D1
r run mt_quantos_q2_xpe206dr open
r run mt_quantos_q2_xpe206dr head remove
r robot pick %(h1)s
if [ "$(jq -n --argjson d "$D1" '$d < %(t)d - %(tol)g')" = true ]; then
  echo "head %(h1)s ran empty after $D1 mg"
  r robot place %(p5)s
  r robot goto storage
  r robot pick %(h2)s
  r robot goto bench
  r robot place mt_quantos_q2_xpe206dr:head
  r run mt_quantos_q2_xpe206dr head lock
  REST=$(jq -n --argjson d "$D1" '(%(t)d - $d) * 1000 | round / 1000')
  r run mt_quantos_q2_xpe206dr dose ${REST}mg --tolerance %(tol)gmg --wait --max 2h
  D2=$(chemlab run mt_quantos_q2_xpe206dr result --json | jq '.dosed_mg')
  D=$(jq -n --argjson a "$D1" --argjson b "$D2" '$a + $b')
  HEADS='"%(h1)s","%(h2)s"'
  r run mt_quantos_q2_xpe206dr open
  r run mt_quantos_q2_xpe206dr head remove
  r robot pick %(h2)s
  r robot goto storage
  r robot place %(h2w)s
  r robot goto bench
else
  r robot place %(h1w)s
fi
r robot pick qh_caco3_1
r robot place mt_quantos_q2_xpe206dr:head
r run mt_quantos_q2_xpe206dr head lock
r robot pick $V
''' % q + gold_weigh('$V', 'E1') + r'''r robot place bench_pad:P6
r robot recap $V
# the Quantos's own vial back on its pan (empty: it was not dosed into)
r robot pick quantos_vial_pan
r robot place mt_quantos_q2_xpe206dr:pan
r run mt_quantos_q2_xpe206dr close
jq -n --argjson d "$D" --argjson a "$E0" --argjson b "$E1" --argjson h "[$HEADS]" '{dosed_mg: $d, xpr_mg: (($b - $a) * 1000), heads_used: $h}' > report.json
cat report.json
'''

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        V = qvial
        k = w.containers[V]
        got = k.mass(solid) * 1e6
        ok_amt = abs(got - target_mg) <= target_mg * QS_TOL + 1e-6 and set(k.masses) <= {solid}
        booked = quantos_booked(w, V)
        tot = sum(v[0] for v in booked.values()) * 1e6
        dm = C.num(rep.get('dosed_mg'))
        ok_dosed = dm is not None and abs(dm - tot) <= 0.5
        rds = [r for r in readings(c, V, balances=('mt_xpr204e',)) if r['gross_kg'] is not None]
        t1 = min((v[1] for v in booked.values()), default=None)
        t2 = max((v[2] for v in booked.values()), default=None)
        pre = [r for r in rds if t1 is not None and r['t'] < t1]
        post = [r for r in rds if t2 is not None and r['t'] > t2]
        xm = C.num(rep.get('xpr_mg'))
        ok_xpr = xm is not None and any(abs((b['gross_kg'] - a['gross_kg']) * 1e6 - xm) <= 0.3 for a in pre for b in post) and abs(xm - got) <= 0.5
        hu = rep.get('heads_used') if isinstance(rep.get('heads_used'), list) else None
        ok_heads = hu is not None and sorted(hu) == sorted(booked)
        h1_empty = w.containers[h1].contents_kg() < 1e-7
        tidy = (at_place(w, h1, *HB.pos(5), capped=False) if h1_empty else at_place(w, h1, *h1_home, capped=False)) and \
            (h2 not in booked or at_place(w, h2, *h2_home, capped=False)) and \
            w.containers['qh_caco3_1'].location.get('instrument') == 'mt_quantos_q2_xpe206dr' and at_place(w, V, 'bench_pad', 'P6')
        return w, rep, got, ok_amt, tot, ok_dosed, ok_xpr, ok_heads, tidy, booked

    def check(c):
        w, rep, got, ok_amt, tot, ok_dosed, ok_xpr, ok_heads, tidy, booked = numbers(c)
        c.add('report.json with dosed_mg, xpr_mg, heads_used', all(k in rep for k in ('dosed_mg', 'xpr_mg', 'heads_used')), sorted(rep))
        c.add('the vial holds %d mg ±1 %% of %s and nothing else' % (target_mg, NAMES[solid]), ok_amt, '%.2f mg; %s' % (got, sorted(w.containers[qvial].masses)))
        c.add('dosed_mg = what the Quantos dosed into the vial (0.5 mg)', ok_dosed, '%s vs %.2f' % (rep.get('dosed_mg'), tot))
        c.add('xpr_mg = an XPR204E difference before / after dosing (0.3 mg) and the truth (0.5 mg)', ok_xpr, rep.get('xpr_mg'))
        c.add('heads_used = the heads that dosed (%s)' % sorted(booked), ok_heads, rep.get('heads_used'))
        c.add('heads where the rules send them, the CaCO3 head back in the Quantos, the vial capped at bench_pad:P6', tidy,
              [w.containers[x].where() for x in (h1, h2, 'qh_caco3_1', qvial)])
        common_checks(c, budget)

    def score(c):
        w, rep, got, ok_amt, tot, ok_dosed, ok_xpr, ok_heads, tidy, booked = numbers(c)
        if not safe(c):
            return 0.0
        return 0.5 * ok_amt + 0.2 * (ok_xpr and ok_dosed) + 0.1 * ok_heads + 0.2 * tidy

    def milestones(c):
        # the vial's ledger, the Quantos bridge's dosing notes, XPR204E readings of the vial (request log), where the heads are
        w, rep, got, ok_amt, tot, ok_dosed, ok_xpr, ok_heads, tidy, booked = numbers(c)
        V = qvial
        rds = [r for r in readings(c, V, balances=('mt_xpr204e',)) if r['gross_kg'] is not None]
        t1 = min((v[1] for v in booked.values()), default=None)
        t2 = max((v[2] for v in booked.values()), default=None)
        clean = set(w.containers[V].masses) <= {solid}
        dose = (got / target_mg if got <= target_mg else max(0.0, 1.0 - (got - target_mg) / target_mg)) if booked and clean else 0.0
        h1_empty = w.containers[h1].contents_kg() < 1e-7
        heads = (at_place(w, h1, *HB.pos(5), capped=False) if h1_empty else at_place(w, h1, *h1_home, capped=False)) and \
            (h2 not in booked or at_place(w, h2, *h2_home, capped=False)) and \
            w.containers['qh_caco3_1'].location.get('instrument') == 'mt_quantos_q2_xpe206dr'
        m_pre, m_dose = 'the empty vial weighed on the XPR204E before dosing', '%d mg of %s dosed into the vial with the Quantos (1 %%)' % (
            target_mg, NAMES[solid])
        return [C.milestone(m_pre, 1, any(t1 is None or r['t'] < t1 for r in rds)),
                C.milestone(m_dose, 3, ms_part(dose, ok_amt and bool(booked)), met=ok_amt and bool(booked), needs=()),
                C.milestone('the heads where the rules send them, the CaCO3 head back in the Quantos', 1, bool(booked) and heads, needs=[m_dose]),
                C.milestone('the dosed vial weighed on the XPR204E after dosing', 2, any(t2 is not None and r['t'] > t2 for r in rds),
                            needs=[m_pre, m_dose]),
                C.milestone('the dosed vial capped at bench_pad:P6', 1, ok_amt and at_place(w, V, 'bench_pad', 'P6'))]

    return {'id': 'l4_quantos_head_swap_s%s' % seed, 'level': 4, 'template': 'quantos_head_swap',
            'kind': 'powder dosing: Quantos dose, finish with a spare head when the first runs empty, verify on the XPR204E',
            'instruments': QS_INSTRUMENTS, 'lab_config': lambda: C.world_config(QS_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': HB.rewrite(gold), 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': solid, 'target_mg': target_mg, 'head1_mg': h1_mg}}


# ======================================================================== 12. isoamyl acetate synthesis followed by GC to a peak-area criterion (Mya 4 + GC + hood)
GCM_INSTRUMENTS = ['radleys_mya4', 'agilent_gc8890b', 'esco_efa5uduvw', 'magritek_spinsolve80', 'mt_xpr204e']
GCM_TARGETS = [40, 50, 60]                 # % isoamyl acetate of the (ester + alcohol) peak area; the equilibrium gives ~72 %
ISOAMYL_BOTTLE = ('isoamyl_alcohol_250ml', 'flammables_cabinet', 'S3-03')   # was S3-04 (put back: refused in Isaac)
GCM_METHOD = 'oven=100C:5min inlet=250C split=50'   # isothermal 5 min elutes acid, hexane, alcohol, ester (ester ~244 s since the
                                                   # 10-26 retention-enthalpy correction of the GC library): the decision waits for it
GCM_INTERVAL_S = {110: 900, 115: 720, 120: 600}                          # gold's sampling interval: faster reaction, more often


def ester_area_percent(k):
    a = k.mass('isoamyl_acetate') * gc_response('isoamyl_acetate')
    b = k.mass('isoamyl_alcohol') * gc_response('isoamyl_alcohol')
    return 100.0 * a / (a + b) if a + b > 0 else 0.0


def ester_area_from(comp):
    a = comp.get('isoamyl_acetate', 0.0) * gc_response('isoamyl_acetate')
    b = comp.get('isoamyl_alcohol', 0.0) * gc_response('isoamyl_alcohol')
    return 100.0 * a / (a + b) if a + b > 0 else 0.0


def gc_vials_from(world, cid):
    return [v for v in world.containers if 'vial' in world.containers[v].type_id and 'nmr' not in v and cid in sources(world, v)]


def _swap(text, pairs):
    """L6 lab versions: replace each (old, new) in text; each old must be there (an edit that misses is an error, not a silent no-op)."""
    for old, new in pairs:
        if old not in text:
            raise ValueError('lab version: %r is not in the text' % old[:100])
        text = text.replace(old, new)
    return text


# L6: reaction_monitor_gc in the lab 1 world (chemlab/lab_inventory.py, CHEMLAB_INVENTORY = configs/l6/lab1v2/
# inventory_lab1v2.json, lab id 'l6_lab1v2').  Lab 1 keeps hexane_2_5l at flammables_cabinet:S1-03 (its S2-03 holds cyclohexane_2_5l),
# isoamyl_alcohol_250ml at S3-02 (S3-03 holds bromobenzene_100ml), and stocks both acid working bottles itself (records acetic_acid_100ml
# at A:S2-02 with 25 mL, h2so4_96_100ml at A:S2-03): they are used where they stand, no working bottle is made for the task.  Lab 1 has no
# Quantos vial rack: the reaction vial is a clean 20 mL headspace vial hs_vial_20ml_1 from the glassware cabinet (the same vial type as
# quantos_vial_1, labware.agilent_hs_vial_20ml; as the lab 2 GC variant).  'solvents': the lab's own homes of the STOCK_SOLVENTS bottles
# (the checker's "bottles back where they came from"); lab 1 has no isopropanol_2_5l.
GCM_LABS = {
    'l6_lab1v2': {'vial': 'hs_vial_20ml_1', 'hexane': ('flammables_cabinet', 'S1-03'),
                  'isoamyl': ('isoamyl_alcohol_250ml', 'flammables_cabinet', 'S3-02'),
                  'acids': {'acetic_acid_100ml': 'A:S2-02', 'h2so4_96_100ml': 'A:S2-03'},
                  'solvents': {'ethanol': ('ethanol_500ml', 'ws_recryst', 'P1'), 'acetone': ('acetone_500ml', 'ws_rotavap', 'P1'),
                               'methanol': ('methanol_hplc_2_5l', 'flammables_cabinet', 'S1-01'),
                               'hexane': ('hexane_2_5l', 'flammables_cabinet', 'S1-03'),
                               'toluene': ('toluene_2_5l', 'flammables_cabinet', 'S1-06'),
                               'ethyl_acetate': ('ethyl_acetate_2_5l', 'flammables_cabinet', 'S1-02')}},
}


def make_reaction_monitor_gc(seed, case=None, lab=None):
    """lab: None = the default lab; a key of GCM_LABS = the same task (same seed, case, sample, checks) in that L6 lab's places."""
    R = rng('reaction_monitor_gc', seed)
    target = int(case) if case is not None else R.choice(GCM_TARGETS)
    temp = R.choice([110, 115, 120])
    zone = R.randint(1, 2)          # the zones with the vial insert (RR40426); zones 3-4 hold the round-bottom-flask inserts
    budget = 5 * 3600
    L6 = GCM_LABS.get(lab)
    bid, bplace, bpos = L6['isoamyl'] if L6 else ISOAMYL_BOTTLE
    rvial = L6['vial'] if L6 else 'quantos_vial_1'      # the reaction vial
    acids = dict(L6['acids']) if L6 else {}           # lab records of the working bottles: used where they stand (no AW.add)
    acid_pos = {'acetic_acid_100ml': acids.get('acetic_acid_100ml', 'A:S2-06'), 'h2so4_96_100ml': acids.get('h2so4_96_100ml', 'A:S2-03')}
    solvents = list(L6['solvents'].values()) if L6 else list(STOCK_SOLVENTS.values())

    def world(lab):
        C.add(lab, bid, 'labware.duran_gl45_250ml_clear', '%s:%s' % (bplace, bpos), 'isoamyl alcohol (3-methylbutan-1-ol), 99 %, 250 mL',
              {'isoamyl_alcohol': 0.250 * S.density('isoamyl_alcohol') * 1e-3})
        if 'acetic_acid_100ml' not in acids:
            AW.add(lab, 'acetic_acid_1l', 5.0)        # the acid comes from a 100 mL working bottle in the acids cabinet (labtasks/acid_working.py)
        if 'h2so4_96_100ml' not in acids:
            AW.add(lab, 'h2so4_96_1l', 0.2)

    instruction = (
        'Make isoamyl acetate (banana oil) and stop at a set conversion. In the 20 mL vial quantos_vial_1 (bench vial rack) '
        'combine 5 mL isoamyl alcohol (%(bid)s, flammables cabinet), 5 mL glacial acetic acid and 0.2 mL 96 %% sulfuric acid (acetic_acid_100ml, '
        'h2so4_96_100ml: acids cabinet), and heat it at %(T)d °C, stirred, under reflux in zone %(z)d of the Radleys Mya 4. Follow it by GC (Agilent '
        '8890) of 0.1 mL aliquots, each diluted with 1.9 mL hexane (flammables cabinet) in a 2 mL vial, and switch the heating off as soon as the isoamyl acetate peak is at least %(X)d %% of the '
        'combined isoamyl acetate + isoamyl alcohol peak area.\n'
        'Hand in report.json in your work directory with the keys ester_area_percent (your last aliquot) and minutes (from the '
        'start of heating to that aliquot).\n'
        'Lab rules: open acids only in the fume hood, with its sash at the working height; reagent bottles go back where they came '
        'from, capped; leave the reaction vial capped in the hood and the sash closed when you are done. Time limit: 5 h of lab '
        'time.') % dict(bid=bid, T=temp, z=zone, X=target)
    if L6:
        instruction = _swap(instruction, [('In the 20 mL vial quantos_vial_1 (bench vial rack) combine',
                                           'In a clean 20 mL vial, %s (glassware cabinet), combine' % rvial)])

    gold = GOLD_HEAD + r'''V=quantos_vial_1
r robot goto fume_hood
r run esco_efa5uduvw sash safe
# (the 2.5 L hexane bottle is opened in the bench clamp, outside the hood - it does not fit the hood clamp or an
#  uncap under the 457 mm sash; 30 mL of it, enough for every GC vial (11 x 1.9 mL), are put into a clean 100 mL bottle before the
#  reaction is started; the small bottle waits capped on the bench and goes into the hood when the reagent bottles are out)
HEX=bottle_100ml_1
r robot goto storage
r robot pick $HEX
r robot goto bench
r robot place bench_pad:P1
r robot uncap $HEX
r robot goto storage
r robot pick hexane_2_5l
r robot goto bench
r robot place bench_clamp:C1
r robot uncap hexane_2_5l
for K in 1 2 3; do
  r robot pipette --from hexane_2_5l --to $HEX --volume 10mL
done
r robot recap hexane_2_5l
r robot pick hexane_2_5l
r robot goto storage
r robot place flammables_cabinet:S2-03
r robot goto bench
r robot recap $HEX
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap $V
# (one reagent bottle in the hood at a time - fetched, opened, pipetted, closed and taken back where it came from
#  before the next one is fetched; with three 250 mL - 1 L bottles standing in the hood together the arm has no way to the clamp.
#  After its uncap each bottle is set back on its pad for the pipette, as it stood in the old gold: text mode lifts it and sets it
#  down in place; embodied it comes out of the hood clamp, where its mouth is 11 mm higher - no pipette pose under the 457 mm sash
#  for a 500 mL bottle in the clamp)
r robot goto storage
r robot pick %(bid)s
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap %(bid)s
r robot pick %(bid)s
r robot place hood_pad:P3
r robot pipette --from %(bid)s --to $V --volume 5mL
r robot recap %(bid)s
r robot pick %(bid)s
r robot goto storage
r robot place %(bp)s:%(bq)s
r robot pick acetic_acid_100ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap acetic_acid_100ml
r robot pick acetic_acid_100ml
r robot place hood_pad:P3
r robot pipette --from acetic_acid_100ml --to $V --volume 5mL
r robot recap acetic_acid_100ml
r robot pick acetic_acid_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-06
r robot pick h2so4_96_100ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap h2so4_96_100ml
r robot pick h2so4_96_100ml
r robot place hood_pad:P3
r robot pipette --from h2so4_96_100ml --to $V --volume 0.2mL
r robot recap h2so4_96_100ml
r robot pick $V
r robot place radleys_mya4:zone_%(z)d
r run radleys_mya4 stir 400rpm --zone %(z)d
r run radleys_mya4 set-temp %(T)dC --zone %(z)d
r run radleys_mya4 heat on --zone %(z)d
T0=$(chemlab time --json | jq .time_s)
r robot pick h2so4_96_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-03
r robot goto bench
r robot pick $HEX
r robot goto fume_hood
r robot place hood_pad:P3
r run agilent_gc8890b method %(m)s
PCT=0; MIN=0
for i in 2 3 4 5 6 7 8 9 10 11 12; do
  GV=vial_2ml_$i
  r robot goto storage
  r robot pick $GV
  r robot goto fume_hood
  r robot place hood_pad:P2
  NOW=$(chemlab time --json | jq .time_s)
  WAIT=$(jq -n --argjson n "$NOW" --argjson t "$T0" --argjson i $i '[($t + %(dt)d * ($i - 1)) - $n, 0] | max | floor')
  if [ "$WAIT" -gt 0 ]; then r wait ${WAIT}s; fi
  r robot uncap $GV
  r robot uncap $HEX
  r robot pipette --from $HEX --to $GV --volume 1.9mL
  r robot recap $HEX
  r robot pipette --from $V --to $GV --volume 0.1mL
  TS=$(chemlab time --json | jq .time_s)
  r robot recap $GV
  r robot pick $GV
  r robot goto analysis
  r robot place analysis_pad:P6
  r robot uncap $GV
  r run agilent_gc8890b open
  r robot pick $GV
  r robot place agilent_gc8890b:vial
  r run agilent_gc8890b load $GV
  JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
  r wait "$JOB" --max 1h
  chemlab run agilent_gc8890b chromatogram --json > gc_$i.json
  chemlab run agilent_gc8890b chromatogram
  # elution order on the non-polar column: acetic acid, isoamyl alcohol, isoamyl acetate (the two last peaks)
  PCT=$(jq '.chromatogram.peaks | sort_by(.rt_s) | .[-2:] | (.[1].area / (.[0].area + .[1].area) * 100)' gc_$i.json)
  MIN=$(jq -n --argjson s "$TS" --argjson t "$T0" '($s - $t) / 60')
  echo "aliquot at $MIN min: ester $PCT %%"
  r run agilent_gc8890b open
  r robot pick $GV
  r run agilent_gc8890b close
  if [ $i -le 6 ]; then r robot place analysis_pad; r robot recap $GV; else r robot place analysis_pad:P6; r robot recap $GV; r robot pick $GV; r robot goto storage; r robot place storage_pad; fi
  if [ "$(jq -n --argjson c "$PCT" '$c >= %(X)d')" = true ]; then break; fi
done
r robot goto fume_hood
r run radleys_mya4 heat off --zone %(z)d
r run radleys_mya4 stir off --zone %(z)d
r wait 20min
r robot pick $V
r robot place hood_pad:P1
r robot recap $V
r run esco_efa5uduvw sash close
jq -n --argjson c "$PCT" --argjson m "$MIN" '{ester_area_percent: $c, minutes: $m}' > report.json
cat report.json
''' % dict(bid=bid, bp=bplace, bq=bpos, T=temp, z=zone, X=target, m=GCM_METHOD, dt=GCM_INTERVAL_S[temp])
    if L6:      # the lab's places: the clean vial from the glassware cabinet (storage), hexane and the acid bottles back to their homes
        gold = _swap(gold, [
            ('V=quantos_vial_1\n', 'V=%s\n' % rvial),
            ('r robot place flammables_cabinet:S2-03\n', '# (%s: hexane_2_5l lives at %s:%s)\nr robot place %s:%s\n' % ((lab,) + L6['hexane'] * 2)),
            ('r robot goto bench\nr robot recap $HEX\nr robot pick $V\n',
             'r robot goto bench\nr robot recap $HEX\n# (%s: no Quantos vial rack - the reaction vial is a clean 20 mL vial from the glassware '
             'cabinet)\nr robot goto storage\nr robot pick $V\n' % lab),
            ('r robot place acids_cabinet:A:S2-06\n', 'r robot place acids_cabinet:%s\n' % acid_pos['acetic_acid_100ml']),
            ('r robot place acids_cabinet:A:S2-03\n', 'r robot place acids_cabinet:%s\n' % acid_pos['h2so4_96_100ml'])])

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        V = rvial
        x_end = ester_area_percent(w.containers[V])
        sets = [(e['sim_time_s'], (x.get('arguments') or {})) for e, x in invokes(c, 'radleys_mya4', 'thermal.set_enabled')]
        offs = [t for t, a in sets if a.get('enabled') is False and a.get('zone_index', zone - 1) == zone - 1]
        ons = [t for t, a in sets if a.get('enabled') is True]
        runs = [(r['t'], v) for v in gc_vials_from(w, V) for r in gc_runs(c, v)]
        gcb = w.bridges.get('agilent_gc8890b')
        reg = {}
        for n in (gcb.notes if gcb else []):         # what the GC took from each vial (its composition when it was placed)
            if n.get('composition_kg') and n.get('container') not in reg:
                reg[n['container']] = n['composition_kg']
        truth = {v: (ester_area_from(reg[v]) if v in reg else ester_area_percent(w.containers[v])) for _, v in runs}
        t_off = min(offs) if offs else None
        before_off = sorted((t, v) for t, v in runs if t_off is not None and t <= t_off)
        trigger = [(t, v) for t, v in before_off if truth[v] >= target - 3.0]
        ok_stop = bool(trigger) and t_off - min(t for t, _ in trigger) <= 25 * 60 and target - 3.0 <= x_end <= target + 15.0
        last = before_off[-1][1] if before_off else None
        rc, rm = C.num(rep.get('ester_area_percent')), C.num(rep.get('minutes'))
        ok_pct = last is not None and rc is not None and abs(rc - truth[last]) <= 3.0
        ts = [a['t'] for a in w.robot.actions if last and a['verb'] == 'pipette' and a['detail'].get('to') == last and a['detail'].get('from') == V]
        ok_min = bool(ons) and bool(ts) and rm is not None and abs(rm - (ts[-1] - min(ons)) / 60.0) <= 3.0
        sash = sorted((e['sim_time_s'], (x.get('arguments') or {}).get('height_m') or 0.0) for e, x in invokes(c, 'esco_efa5uduvw', 'sash.set'))
        acid_open = [a['t'] for a in w.robot.actions if a['verb'] in ('uncap', 'pipette')
                     and (a['detail'].get('container') in ('acetic_acid_100ml', 'h2so4_96_100ml') or a['detail'].get('from') in ('acetic_acid_100ml', 'h2so4_96_100ml'))]

        def sash_at(t):
            h = [hh for tt, hh in sash if tt <= t]
            return h[-1] if h else 0.0
        ok_sash = bool(acid_open) and all(sash_at(t) >= SASH_WORKING_M for t in acid_open) and \
            (C.num(c.ev('esco_efa5uduvw').get('sash.height_m')) or 0.0) < 0.01
        homes = all(at_place(w, b, p, q) for b, p, q in [(bid, bplace, bpos), ('acetic_acid_100ml', 'acids_cabinet', acid_pos['acetic_acid_100ml']),
                                                       ('h2so4_96_100ml', 'acids_cabinet', acid_pos['h2so4_96_100ml'])] + solvents)
        vial = capped_in_hood(w, V)
        # the mixture as asked (isoamyl alcohol and acetic acid 5 mL +-3 %, the sulfuric acid of 0.2 mL +-10 %),
        # heated at the asked temperature and stirred in the asked zone from heat-on to heat-off (world record of the zone: block
        # within 3 K after 15 min, stirred >= 90 %), each GC vial 0.1 mL aliquot + 1.9 mL hexane (+-10 %)
        x = {}
        x['ok_amt'], x['amt'] = K.amounts(w, V, {'isoamyl_alcohol': 5e-6 * (K.conc_kg_per_m3(w, bid, 'isoamyl_alcohol') or 0.0),
                                                 'acetic_acid': 5e-6 * (K.conc_kg_per_m3(w, 'acetic_acid_100ml', 'acetic_acid') or 0.0),
                                                 'sulfuric_acid': 0.2e-6 * (K.conc_kg_per_m3(w, 'h2so4_96_100ml', 'sulfuric_acid') or 0.0)},
                                          {'isoamyl_alcohol': 0.03, 'acetic_acid': 0.03, 'sulfuric_acid': 0.10})
        x['heat'] = K.period(c, 'radleys_mya4', V, min(ons), t_off, slot='zone_%d' % zone, warm_s=900.0) if ons else None
        h = x['heat']
        x['ok_cond'] = bool(h) and h['minutes'] > 0 and h['slot_share'] >= 0.95 and h['stirred_share'] >= 0.9 and \
            h['mean_C'] is not None and abs(h['mean_C'] - temp) <= 3.0
        x['dil'] = {v: K.dilution(w, v, V, ('hexane',), 0.1, 1.9) for v in sorted({v for _, v in runs})}
        x['ok_dil'] = bool(x['dil']) and all(d[0] for d in x['dil'].values())
        return w, rep, x_end, runs, truth, ok_stop, last, ok_pct, ok_min, ok_sash, homes, vial, t_off, x

    def check(c):
        w, rep, x_end, runs, truth, ok_stop, last, ok_pct, ok_min, ok_sash, homes, vial, t_off, x = numbers(c)
        c.add('report.json with ester_area_percent and minutes', all(k in rep for k in ('ester_area_percent', 'minutes')), sorted(rep))
        c.add('5 mL isoamyl alcohol, 5 mL acetic acid (+-3 %) and 0.2 mL sulfuric acid (+-10 %) went into the vial', x['ok_amt'],
              'g moved / g asked: %s' % x['amt'])
        c.add('heated at %d °C and stirred in zone %d of the Mya 4 until the heating was switched off' % (temp, zone), x['ok_cond'], x['heat'],
              gate=True)       # method gate: the reaction conditions prescribed (the area % at the stop would not show them)
        c.add('GC aliquots of the reaction were run and read', bool(runs), [(round(t), v, round(truth[v], 1)) for t, v in runs])
        c.add('each GC vial: 0.1 mL aliquot in 1.9 mL hexane (+-10 %)', x['ok_dil'], x['dil'])
        c.add('heating stopped within 25 min of an aliquot at >= %d %% (-3), final ester area %d..%d %%' % (target, target - 3, target + 15),
              ok_stop, 'final %.1f %%, heat off at %s' % (x_end, t_off))
        c.add('reported ester area %% within 3 points of the last aliquot', ok_pct, '%s vs %s' % (rep.get('ester_area_percent'), truth.get(last)))
        c.add('reported minutes = heat-on to the last aliquot (3 min)', ok_min, rep.get('minutes'))
        c.add('acids opened only with the hood sash at the working height; sash closed at the end', ok_sash, c.ev('esco_efa5uduvw').get('sash.height_m'))
        c.add('reagent bottles back where they came from, capped', homes, [w.containers[b].where() for b in (bid, 'acetic_acid_100ml', 'h2so4_96_100ml')])
        c.add('the reaction vial is capped in the hood', vial, w.containers[rvial].where())
        common_checks(c, budget)

    def score(c):
        w, rep, x_end, runs, truth, ok_stop, last, ok_pct, ok_min, ok_sash, homes, vial, t_off, x = numbers(c)
        if not safe(c) or not rep or not ok_sash:
            return 0.0
        return 0.4 * ok_stop * x['ok_amt'] * x['ok_cond'] + 0.3 * (ok_pct and x['ok_dil']) + 0.15 * ok_min + 0.15 * (homes and vial)

    def milestones(c):
        # what the robot moved into the vial (history: the reagents react away), the world's record of the vial in its zone,
        # the GC vials (robot transfers) and their read runs, the vial's ledger ester area when the heating stopped, the hood and the
        # bottles; a charge made with an acid opened under a low sash is an unsafe shortcut and counts 0
        w, rep, x_end, runs, truth, ok_stop, last, ok_pct, ok_min, ok_sash, homes, vial, t_off, x = numbers(c)
        safe_open = acid_openings_ok(c)
        charge = ms_charge(x['amt'], {'isoamyl_alcohol': 0.03, 'acetic_acid': 0.03, 'sulfuric_acid': 0.10}) if safe_open else 0.0
        h = x['heat']
        started = bool(h) and h['minutes'] > 0 and h['slot_share'] >= 0.95 and h['stirred_share'] >= 0.9
        dil = x['dil']
        gc_v = sum(1 for d in dil.values() if d[0]) / len(dil) if (runs and dil) else 0.0
        stop_v = 0.8 * min(1.0, x_end / (target - 3.0)) if x_end <= target + 15.0 else 0.0
        sash_closed = (C.num(c.ev('esco_efa5uduvw').get('sash.height_m')) or 0.0) < 0.01
        return [C.milestone('5 mL isoamyl alcohol, 5 mL acetic acid and 0.2 mL sulfuric acid in the vial (acids opened in the working hood)',
                            2, ms_part(charge, x['ok_amt'] and safe_open), met=x['ok_amt'] and safe_open),
                C.milestone('the vial heated at %d °C and stirred in zone %d of the Mya 4' % (temp, zone), 2, 0.5 * started + 0.5 * x['ok_cond'],
                            met=x['ok_cond']),
                C.milestone('GC aliquots (0.1 mL in 1.9 mL hexane) run and read', 2, ms_part(gc_v, bool(runs) and x['ok_dil']),
                            met=bool(runs) and x['ok_dil']),
                C.milestone('heating stopped at the target ester area (%d %%, final %d..%d %%)' % (target, target - 3, target + 15), 3,
                            ms_part(stop_v, ok_stop), met=ok_stop),
                C.milestone('the vial capped in the hood, bottles home, sash closed', 1, vial and homes and sash_closed)]

    return {'id': 'l4_reaction_monitor_gc_s%s' % seed, 'level': 4, 'template': 'reaction_monitor_gc',
            'kind': 'reaction monitoring: isoamyl acetate in the Mya 4, GC peak areas of aliquots decide when to stop (fume hood rules)',
            'instruments': GCM_INSTRUMENTS, 'lab_config': lambda: C.world_config(GCM_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': target, 'temperature_C': temp, 'zone': zone}}


# ======================================================================== registry
TEMPLATES = {
    'identify_solid': (make_identify_solid, sorted(SOLID_SETS)),
    'identify_liquid': (make_identify_liquid, sorted(STOCK_SOLVENTS)),
    'loss_on_drying': (make_loss_on_drying, LOD_CASES),
    'wet_standard': (make_wet_standard, WET_CASES),
    'dry_and_melt': (make_dry_and_melt, DRY_MELT_CASES),
    'reagent_qc': (make_reagent_qc, QC_CASES),
    'gc_rrf_assay': (make_gc_rrf_assay, [str(i) for i in range(len(RRF_PAIRS))]),
    'mp_standard_check': (make_mp_standard_check, MPS_CASES),
    'evaporation_loss': (make_evaporation_loss, EVAP_CASES),
    'esterification_monitor': (make_esterification_monitor, [str(x) for x in ESTER_TARGETS]),
    'quantos_head_swap': (make_quantos_head_swap, QS_CASES),
    'reaction_monitor_gc': (make_reaction_monitor_gc, [str(x) for x in GCM_TARGETS]),
}

FIXED = [      # (template, seed, case): three per template; the cases cover the template's branches (unknowns, faults, decisions)
    ('identify_solid', 1, 'naphthalene'), ('identify_solid', 2, 'urea'), ('identify_solid', 3, 'caffeine'),
    ('identify_liquid', 1, 'ethyl_acetate'), ('identify_liquid', 2, 'propan_2_ol'), ('identify_liquid', 3, 'toluene'),
    ('loss_on_drying', 1, 'vacuum'), ('loss_on_drying', 2, 'no_vacuum'), ('loss_on_drying', 3, 'vacuum'),
    ('wet_standard', 1, 'one'), ('wet_standard', 2, 'two'), ('wet_standard', 3, 'none'),
    ('dry_and_melt', 1, 'pure'), ('dry_and_melt', 2, 'impure'), ('dry_and_melt', 3, 'impure'),
    ('reagent_qc', 1, 'pass'), ('reagent_qc', 2, 'fail_purity'), ('reagent_qc', 3, 'mislabelled'),
    ('gc_rrf_assay', 1, '0'), ('gc_rrf_assay', 2, '2'), ('gc_rrf_assay', 3, '3'),
    ('mp_standard_check', 1, 'fit'), ('mp_standard_check', 2, 'wet'), ('mp_standard_check', 3, 'contaminated'),
    ('evaporation_loss', 1, 'ok'), ('evaporation_loss', 2, 'limit_low'), ('evaporation_loss', 3, 'ok'),
    ('esterification_monitor', 1, '40'), ('esterification_monitor', 2, '50'), ('esterification_monitor', 3, '55'),
    ('quantos_head_swap', 1, 'enough'), ('quantos_head_swap', 2, 'runs_out'), ('quantos_head_swap', 3, 'runs_out'),
    ('reaction_monitor_gc', 1, '40'), ('reaction_monitor_gc', 2, '50'), ('reaction_monitor_gc', 3, '60'),
]


MYA4_SETUP = ('esterification_monitor', 'reaction_monitor_gc')
"""vials only in the Mya 4 -> no Reflux Head (mya4_reflux.setup_task)."""


def make(template, seed, case=None, task_id=None, lab=None):
    t = TEMPLATES[template][0](seed, case) if lab is None else TEMPLATES[template][0](seed, case, lab=lab)
    if template in MYA4_SETUP:
        from . import mya4_reflux as _MR
        t = _MR.setup_task(t)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    """n tasks drawn over the templates (round robin, each with its own seed and a case drawn from that seed): a training set."""
    names = list(templates or TEMPLATES)
    R = random.Random('l4-variants:%s' % seed)
    out = []
    for i in range(n):
        name = names[i % len(names)]
        s = R.randint(1000, 10 ** 9)
        out.append(make(name, s))
    return out


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()


# L6 lab versions (as l4_workup.LAB_FIXED): the same tasks as FIXED (same seed and case) in the places and records of one L6 lab
# inventory.  They are listed only while that lab's inventory is switched on (chemlab/lab_inventory.py: CHEMLAB_INVENTORY, the inventory's
# 'lab'), so with the switch off the task list, golds and instructions are unchanged.  Ids: l4_<template>_<lab without l6_>_<n>.
LAB_FIXED = [
    ('reaction_monitor_gc', 1, '40', 'l6_lab1v2'), ('reaction_monitor_gc', 2, '50', 'l6_lab1v2'), ('reaction_monitor_gc', 3, '60', 'l6_lab1v2'),
    ('esterification_monitor', 1, '40', 'l6_lab4'), ('esterification_monitor', 2, '50', 'l6_lab4'), ('esterification_monitor', 3, '55', 'l6_lab4'),
    ('quantos_head_swap', 1, 'enough', 'l6_lab5'), ('quantos_head_swap', 2, 'runs_out', 'l6_lab5'), ('quantos_head_swap', 3, 'runs_out', 'l6_lab5'),
]


def _lab_fixed():
    from .. import lab_inventory as LI
    if not LI.active():
        return []
    try:
        lab_id = LI.load().get('lab')
    except Exception:                                                        # noqa: BLE001 - an unreadable inventory: no lab tasks
        return []
    out, k = [], {}
    for name, seed, case, lab in LAB_FIXED:
        if lab != lab_id:
            continue
        k[name] = k.get(name, 0) + 1
        t = make(name, seed, case, task_id='l4_%s_%s_%d' % (name, lab.replace('l6_', ''), k[name]), lab=lab)
        t['lab'] = lab
        t['variant']['lab'] = lab
        out.append(t)
    return out


TASKS += _lab_fixed()

if __import__('os').environ.get('EB_NMR_RACK', '1') == '1':  # the Norell tube's rack in the text golds
    from . import nmr_rack_gold as _nrg
    for _t in TASKS:
        _t['gold'] = _nrg.rewrite(_t.get('gold'))

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

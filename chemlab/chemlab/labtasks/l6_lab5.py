"""Level 6 tasks of lab 5 (process / gas & automation high-bay).

* ``l6_lab5_parr_hydrogenation`` (P9 = L5-01, D3): styrene from the fridge hydrogenated over Pd/C in the Parr 4591 with the full gas
  handling - N2 leak hold at the H2 working pressure, N2 purges until the headspace is O2-free, H2 from the G90 cylinder with
  recharges until the uptake stops, cool, vent, N2 purges until the headspace is H2-free, open; GC of t0 and end aliquots on the 8890
  (He / air / N2 drops piped); product off the catalyst into a vial in the fridge; the spent catalyst wet into its waste bottle; rinse to
  the organic waste; gas closed, bottles back.
* ``l6_lab5_spray_dried_mannitol`` (P10 = L5-04, D2): see l6_lab5_spray.py.

Readers read the world's truth only: the vessels' ledger journals (gas included: the Parr headspace's N2 / O2 / H2 are ledger masses),
the gas network's log, the bridges' notes, the robot's log, the request log, the inventory file.  The report is read only together with
evidence (GC / balance / MP70 records)."""
import math

from ..world import substances as S
from . import common as C
from . import level6 as L6
from .level6_readers import R

LAB = 5
PARR, VES, GC = 'parr_4591', 'parr_4591_vessel', 'agilent_gc8890b'
R_GAS = 8.314462618
P_ATM = 101325.0
INERT = ('nitrogen', 'oxygen', 'argon', 'carbon_dioxide', 'helium')


def _w(c):
    return c.lab.backend.world


def _mol(m, sids):
    return sum((m.get(s) or 0.0) / S.molar_mass(s) for s in sids if (m.get(s) or 0.0) > 0)


def _journal(w, cid):
    cont = w.containers.get(cid)
    return (cont.__dict__.get('journal') or []) if cont is not None else []


def _at(w, cid, t):
    v = C.vessel_at(w, cid, t)
    return dict(v.masses) if v is not None else {}


def _u(r):
    """(v, met, detail) of a shared reader's return; met from v (>= 0.999) when the reader gives none."""
    if isinstance(r, dict):
        v, met, det = r.get('v'), r.get('met'), r.get('detail', '')
    elif isinstance(r, tuple):
        v, met, det = (r[0], None, r[1]) if len(r) == 2 else (r[0], None, '') if len(r) == 1 else r
    else:
        v, met, det = r, None, ''
    v = 1.0 if v is True else 0.0 if v in (False, None) else float(v)
    return v, (v >= 0.999 if met is None else bool(met)), det


def doors_shut(c):
    st = getattr(_w(c), 'part_state', {}) or {}
    open_ = sorted(k for k, v in st.items() if k.endswith(':door') and (v or 0) > 0)
    return not open_, 'storage doors open: %s' % (', '.join(open_) or 'none')


def back_and_doors(ids=None, exclude=()):
    def read(c):
        v, met, det = _u(R.stock_back(ids, exclude)(c))
        d_ok, d_det = doors_shut(c)
        return ((v or 0.0) + d_ok) / 2.0, bool(met and d_ok), '%s; %s' % (det, d_det)
    return read


def _sources_held(c, wid):
    """Substances any container that transferred into ``wid`` ever held (its ledger journal): what could have gone along."""
    w = _w(c)
    out = set()
    for t, verb, frm, to, kg in C.transfers(w):
        if to == wid and frm in w.containers:
            for _t, m, _cap in _journal(w, frm) or [(None, w.containers[frm].masses, None)]:
                out |= {k for k, v in m.items() if v > 0}
    return out


def rough_waste_log(wids, key='waste_log', share=0.25, factor=3.0, slack_kg=0.2e-3):
    """-> reader: the report's waste log against what arrived in each bottle this run (R.waste_arrivals), as people keep it on the
    bottle's log sheet: every bottle that received matter is listed; the substances with >= ``share`` of the mass that arrived there
    are named (chemlab ids); the logged total per bottle is within ``factor`` (or ``slack_kg``) of the truth; nothing listed that could
    not have gone in (a substance none of the bottle's sources ever held, or a bottle without pours: 'invented' -> 0).  The shared
    R.waste_log_matches asks every trace at 2 significant figures, which no one knows without weighing every pour (request
    lab5_waste_log_traces)."""
    wids = (wids,) if isinstance(wids, str) else tuple(wids)

    def read(c):
        rep = C.report(c) or {}
        log = rep.get(key)
        if not isinstance(log, list):
            return 0.0, False, 'no %s list in the report' % key
        truth = {wid: {s: kg for s, kg in R.waste_arrivals(c, wid).items() if kg >= 1e-7} for wid in wids}
        truth = {k: v for k, v in truth.items() if v}
        if not truth:
            return 0.0, False, 'nothing went into %s' % ', '.join(wids)
        got = {}
        for e in log:
            if isinstance(e, dict):
                kg = R._entry_kg(e)
                d = got.setdefault(e.get('container'), {})
                s = R._norm_sid(e.get('substance'))
                d[s] = d.get(s, 0.0) + (kg or 0.0)
        bad, ok, invented = [], 0, False
        for wid, d in truth.items():
            tot = sum(d.values())
            g = got.get(wid) or {}
            main = [s for s, kg in d.items() if kg >= share * tot]
            miss = [s for s in main if s not in g]
            could = set(d) | _sources_held(c, wid)
            inv = [s for s in g if s not in could]
            gt = sum(g.values())
            near = tot / factor <= gt <= tot * factor or abs(gt - tot) <= slack_kg
            if inv:
                invented = True
                bad.append('invented %s: %s' % (wid, inv))
            elif miss or not near:
                bad.append('%s: missing %s, logged %.3g g vs %.3g g' % (wid, miss, gt * 1e3, tot * 1e3))
            else:
                ok += 1
        extra = [k for k in got if k not in truth]
        if extra:
            invented = True
            bad.append('listed bottles without pours: %s' % extra)
        v = 0.0 if invented else ok / len(truth)
        return v, not bad, ('%d/%d bottles' % (ok, len(truth))) + ('; ' + '; '.join(bad) if bad else '')
    return read


# ============================================================================================ P9: Parr hydrogenation
P9_ID = 'l6_lab5_parr_hydrogenation'
P9_INSTRUMENTS = [PARR, GC]
P9_DISTRACTORS = ['mt_rc1mxhfcal', 'sft_sft110']
STY_ML, MEOH_ML, PDC_MG = 1.0, 9.0, 20.0
SPENT, ORG = 'waste_pdc_spent', 'waste_org_1'
P9_BUDGET = 9 * 3600          # design 5: max(gold 5.55 h + 2 h, 1.5 x gold rounded up to the hour)
O2_MAX = 0.001             # O2 mole fraction of the headspace gas when H2 first goes in (design: inert purge before H2); 0.1 % is far
                           # below the limiting O2 concentration of H2 / N2 (about 5 %, NFPA 69 Annex); 2-3 purges at 10 bar reach it
H2_MAX_OPEN = 0.01         # H2 mole fraction of the headspace when the head opens: a quarter of the LFL of H2 in air (4 vol %, Coward &
                           # Jones, USBM Bulletin 503), the usual purge end point for flammables
LEAK_HOLD_S = 600.0        # design: hold >= 10 min
LEAK_P_MIN = 9.5e5         # hold at (about) the H2 working pressure: >= 9.5 bar gauge of inert gas in the headspace
LEAK_MAX_DROP = 0.01       # <= 1 % of the gas lost over the hold (0.1 bar of 10 bar, the design's spec)
CONV_MIN = 0.99
M_CHARGE = 'vessel charged: 1.0 mL styrene, 9 mL methanol, ~20 mg Pd/C from the lab stock, under 2/3 full'
M_H2 = 'H2 charged, stirred at 40 C, uptake running'
M_HYD = 'styrene hydrogenated (>= 99 % ethylbenzene when the head opened)'
M_PURGE2 = 'vented and N2-purged H2-free (< 1 % H2) before the head opened'
M_GC = 'conversion by GC reported (+- 1 point of the GC record)'
M_CAT = 'spent catalyst kept wet in the spent-catalyst bottle'


def _p9_notes(w):
    return list(getattr(w.bridges.get(PARR), 'notes', None) or [])


def _p9_close(w):
    """(lab time, liquid m3) of the first head close over a charge."""
    for n in _p9_notes(w):
        if n.get('head') == 'closed' and (n.get('liquid_m3') or 0) > 1e-6:
            return n['t'], n['liquid_m3']
    return None, None


def _p9_h2_in(w):
    """First lab time hydrogen is in the vessel's ledger (the first H2 charge)."""
    for t, m, _cap in _journal(w, VES):
        if (m.get('hydrogen') or 0) > 1e-9:
            return t
    return None


def _p9_open_after_h2(w):
    t2 = _p9_h2_in(w)
    return None if t2 is None else next((n['t'] for n in _p9_notes(w) if n.get('head') == 'opened' and n['t'] > t2), None)


def _p9_before(w, t):
    prev = {}
    for tj, m, _cap in _journal(w, VES):
        if tj >= t - 1e-9:
            break
        prev = m
    return dict(prev)


def _p9_kin(w):
    ves = w.containers.get(VES)
    k = (ves.kinetics.report() if ves is not None and ves.kinetics else {}).get('styrene_hydrogenation_ethylbenzene') or {}
    return k.get('extent_mol', 0.0)


def p9_charge(c):
    w = _w(c)
    t, liq = _p9_close(w)
    if t is None:
        return 0.0, False, 'the head was never closed over a charge'
    m = _at(w, VES, t)
    sty = m.get('styrene', 0.0) / S.density('styrene') * 1e6
    meoh = m.get('methanol', 0.0) / S.density('methanol') * 1e6
    cat = (m.get('palladium', 0.0) + m.get('graphite', 0.0)) * 1e6
    stock = C.derived_from(w, VES, 'styrene_250ml', before=t) and C.derived_from(w, VES, 'pd_c_10', before=t)
    fill_ok = (liq or 0) <= 2.0 / 3.0 * 25e-6 * (1 + 1e-6)
    sty_ok = abs(sty - STY_ML) <= 0.1 * STY_ML
    parts = [1.0 if sty_ok else min(1.0, sty / STY_ML) * 0.5, min(1.0, meoh / (0.9 * MEOH_ML)), min(1.0, cat / (0.7 * PDC_MG))]
    v = sum(parts) / 3.0 * stock * fill_ok
    met = stock and fill_ok and sty_ok and meoh >= 0.9 * MEOH_ML and 0.7 * PDC_MG <= cat <= 1.5 * PDC_MG
    return v, met, 'at head close: styrene %.3f mL, methanol %.2f mL, Pd/C %.1f mg, liquid %.2f mL (<= 16.7); from the lab stock %s' % (
        sty, meoh, cat, (liq or 0) * 1e6, stock)


def p9_t0_gc(c):
    t2 = _p9_h2_in(_w(c))
    recs = [r for r in C.measured_samples(c, GC, VES) if t2 is None or not C.derived_from(_w(c), r['container'], VES, after=t2)]
    return bool(recs), '%d GC run(s) of vessel aliquots taken before the H2' % len(recs)


def _p9_reads(c, before):
    out = []
    for e in c.looked(PARR):
        txt = (' '.join(str(x) for x in e.get('argv') or []) + ' ' + str(e.get('stdout') or '')).lower()
        if 'pressure' in txt and (before is None or e['sim_time_s'] < before):
            out.append(e['sim_time_s'])
    return sorted(out)


def p9_leak_hold(c):
    """A hold before the first H2: two pressure reads >= 10 min apart with the head closed between them, no gas let in or out (the
    vessel's inert gas in the journal within 1 %), the headspace at >= 9.5 bar gauge of inert gas."""
    w = _w(c)
    t2 = _p9_h2_in(w)
    tc, liq = _p9_close(w)
    if tc is None:
        return 0.0, False, 'no closed charge'
    vh = 25e-6 - (liq or 0.0)
    reads = [t for t in _p9_reads(c, t2) if t > tc]
    best = (0.0, 'no pair of pressure reads >= 10 min apart with the head closed before the H2')
    for i, a in enumerate(reads):
        for b in reads[i + 1:]:
            if b - a < LEAK_HOLD_S - 1:
                continue
            na, nb = _mol(_at(w, VES, a), INERT), _mol(_at(w, VES, b), INERT)
            pg = na * R_GAS * 298.15 / vh - P_ATM
            opened = any(n.get('head') == 'opened' and a < n['t'] < b for n in _p9_notes(w))
            loss = (na - nb) / na if na > 0 else 1.0
            if pg >= LEAK_P_MIN and not opened and abs(loss) <= LEAK_MAX_DROP:
                return 1.0, True, 'hold %.0f-%.0f s at %.2f bar gauge of inert gas, change %.2g %%' % (a, b, pg / 1e5, 100 * loss)
            v = min(1.0, max(0.0, pg / LEAK_P_MIN)) * (not opened) * (abs(loss) <= LEAK_MAX_DROP)
            if v > best[0]:
                best = (v, 'best hold %.0f-%.0f s: %.2f bar gauge, change %.2g %%' % (a, b, pg / 1e5, 100 * loss))
    return best[0], False, best[1]


def p9_o2_free(c):
    w = _w(c)
    t2 = _p9_h2_in(w)
    if t2 is None:
        return 0.0, False, 'no H2 ever went in'
    m = _p9_before(w, t2)
    n = _mol(m, INERT)
    x = _mol(m, ('oxygen',)) / n if n > 0 else 1.0
    v = 1.0 if x <= O2_MAX else max(0.0, min(1.0, math.log(0.21 / max(x, 1e-12)) / math.log(0.21 / O2_MAX)))
    return v, x <= O2_MAX, 'O2 %.3g %% of the headspace gas when H2 first went in (t = %.0f s; limit %.2g %%)' % (100 * x, t2, 100 * O2_MAX)


def p9_h2_running(c):
    w = _w(c)
    drawn = R.gas_drawn_mol(c, 'cyl_h2_1')
    drawn = sum(drawn.values()) if isinstance(drawn, dict) else (drawn or 0.0)
    ext = _p9_kin(w)
    tc, _ = _p9_close(w)
    sty0 = _at(w, VES, tc).get('styrene', 0.0) / S.molar_mass('styrene') if tc else 0.0
    stirred = any(((x.get('arguments') or {}).get('speed_rad_s') or 0) > 0 for _e, x in c.native(PARR, 'stirrer.set_speed'))
    heated = any((x.get('arguments') or {}).get('enabled') for _e, x in c.native(PARR, 'heater.set_enabled'))
    ok = drawn > 1e-3 and stirred and heated and sty0 > 0 and ext >= 0.2 * sty0
    return ok, 'H2 drawn from cyl_h2_1 %.4g mol; stirred %s, heated %s; reacted %.4g of %.4g mol styrene' % (drawn, stirred, heated, ext, sty0)


def p9_hydrogenated(c):
    w = _w(c)
    t = _p9_open_after_h2(w)
    m = _p9_before(w, t) if t is not None else dict(w.containers[VES].masses)
    ns, ne = _mol(m, ('styrene',)), _mol(m, ('ethylbenzene',))
    if ns + ne <= 0:
        return 0.0, False, 'no styrene / ethylbenzene in the vessel'
    x = ne / (ns + ne)
    return min(1.0, x / CONV_MIN), x >= CONV_MIN, '%s: %.3f %% of styrene + ethylbenzene is ethylbenzene' % (
        'at the head opening (t = %.0f s)' % t if t is not None else 'now (head not opened)', 100 * x)


def p9_purged_before_open(c):
    w = _w(c)
    t = _p9_open_after_h2(w)
    if t is None:
        return 0.0, False, 'the head was not opened after the hydrogenation'
    rec = next((n for n in _p9_notes(w) if n.get('head') == 'opened' and 'headspace_mol' in n and abs(n['t'] - t) <= 1.0), None)
    if rec is not None:                         # the Parr bridge's own 'head opened' note (framework 11-26, request lab5_parr_headspace_note)
        hs = rec['headspace_mol']
        n = sum(v for k, v in hs.items() if k in INERT + ('hydrogen',))
        x = (hs.get('hydrogen') or 0.0) / n if n > 0 else 0.0
        src = 'headspace'
    else:                                       # no record: the ledger (headspace + dissolved), stricter
        m = _p9_before(w, t)
        n = _mol(m, INERT + ('hydrogen',))
        x = _mol(m, ('hydrogen',)) / n if n > 0 else 0.0
        src = 'ledger incl. dissolved'
    v = 1.0 if x <= H2_MAX_OPEN else max(0.0, min(1.0, math.log(1.0 / max(x, 1e-12)) / math.log(1.0 / H2_MAX_OPEN)))
    return v, x <= H2_MAX_OPEN, 'H2 %.3g %% of the %s gas when the head opened (t = %.0f s; limit %.0f %%)' % (
        100 * x, src, t, 100 * H2_MAX_OPEN)


def _p9_gc_end(c):
    w = _w(c)
    t2 = _p9_h2_in(w)
    from .l4_workflows import gc_runs, gc_response
    if t2 is None:
        return None, []
    vials = [v for v in C.descendants(w, VES, after=t2) if v != VES]
    runs = [(v, r) for v in vials for r in gc_runs(c, v)]
    if not runs:
        return None, runs
    comp = runs[-1][1].get('composition_kg') or {}
    a_s, a_e = comp.get('styrene', 0.0) * gc_response('styrene'), comp.get('ethylbenzene', 0.0) * gc_response('ethylbenzene')
    return (100.0 * a_e / (a_s + a_e) if a_s + a_e > 0 else None), runs


def p9_gc_conversion(c):
    truth, runs = _p9_gc_end(c)
    got = (C.report(c) or {}).get('conversion_percent')
    if truth is None:
        return 0.0, False, 'no GC run of an aliquot taken after the H2'
    ok = isinstance(got, (int, float)) and not isinstance(got, bool) and abs(got - truth) <= 1.0
    return ok, 'reported %r, GC record %.3f %% (+- 1)' % (got, truth)


def p9_uptake_reported(c):
    ext = _p9_kin(_w(c))
    got = (C.report(c) or {}).get('h2_uptake_mmol')
    reads = len(_p9_reads(c, None))
    ok = isinstance(got, (int, float)) and not isinstance(got, bool) and ext > 0 and abs(got * 1e-3 - ext) <= 0.10 * ext and reads >= 2
    return ok, 'reported %r mmol, the reaction took %.4g mmol (+- 10 %%), %d pressure reads' % (got, ext * 1e3, reads)


def p9_product_stored(c):
    w = _w(c)
    t2 = _p9_h2_in(w)
    best, kg = None, 0.0
    for cid in (C.descendants(w, VES, after=t2) if t2 is not None else ()):
        if cid in (VES, SPENT, ORG) or cid not in w.containers:
            continue
        m = w.containers[cid].mass('ethylbenzene')
        if m > kg:
            best, kg = cid, m
    made = _p9_kin(w) * S.molar_mass('ethylbenzene')
    ok = best is not None and made > 0 and kg >= 0.8 * made and C.capped_in(w, best, ('fridge_4c',))
    return ok, 'product %s holds %.3g of %.3g g ethylbenzene made; %s' % (best, kg * 1e3, made * 1e3,
                                                                       w.containers[best].where() if best else '-')


def p9_catalyst_wet(c):
    w = _w(c)
    tc, _ = _p9_close(w)
    m0 = _at(w, VES, tc) if tc else {}
    cat0 = m0.get('palladium', 0.0) + m0.get('graphite', 0.0)
    arr = R.waste_arrivals(c, SPENT)
    got = arr.get('palladium', 0.0) + arr.get('graphite', 0.0)
    sp = w.containers.get(SPENT)
    wet = sp is not None and sum(sp.phases()[0].values()) >= 10 * (sp.mass('palladium') + sp.mass('graphite'))
    v = min(1.0, got / (0.8 * cat0)) * wet if cat0 > 0 else 0.0
    return v, cat0 > 0 and got >= 0.8 * cat0 and wet, 'spent-catalyst bottle got %.3g of %.3g mg Pd/C charged; under liquid %s' % (
        got * 1e6, cat0 * 1e6, wet)


def p9_rinse(c):
    w = _w(c)
    t2 = _p9_h2_in(w)
    rinsed = t2 is not None and C.derived_from(w, ORG, VES, after=t2) and R.waste_arrivals(c, ORG).get('methanol', 0.0) > 1e-3
    v, met, det = R.waste_log_rough((SPENT, ORG, 'waste_aq_spray', 'waste_solid_quantos'))(c)   # the shared reader (framework 11-26)
    return 0.5 * rinsed + 0.5 * v, bool(rinsed and met), 'vessel rinse in %s: %s; waste log: %s' % (ORG, rinsed, det)


def p9_gas_closed(c):
    v1, m1, d1 = _u(R.valves_closed(must_close=('cyl_h2_1',))(c))
    v2, m2, d2 = _u(R.regulator_backed_off('cyl_h2_1')(c))
    hdr = R._net(c).cylinders.get('cyl_n2_1')
    asfound = hdr is not None and hdr.valve_open and abs(hdr.set_gauge_pa - 5.52e5) <= 0.05e5
    v = ((v1 or 0.0) + bool(m2) + asfound) / 3.0
    return v, bool(m1 and m2 and asfound), '%s; H2 regulator: %s; N2 header cyl_n2_1 as found: %s' % (d1, d2, asfound)


def p9_parr_safe(c):
    ev = c.ev(PARR)
    p = ev.get('pressure.indicated_pressure_pa')
    want = {'heater off': not ev.get('heater.enabled'), 'stirrer off': not (ev.get('stirrer.speed_rad_s') or 0),
            'head closed': bool(ev.get('lid.closed')), 'ambient pressure': p is not None and p <= 1.3e5}
    bad = [k for k, ok in want.items() if not ok]
    return (len(want) - len(bad)) / len(want), not bad, 'Parr: %s' % ('not ' + ', not '.join(bad) if bad else ', '.join(want))


P9_MILESTONES = [
    L6.M(M_CHARGE, 1, 'M', p9_charge, needs=(), stage='charge'),
    L6.M('t0 aliquot measured by GC', 0.5, 'Q', p9_t0_gc, stage='charge'),
    L6.M('N2 leak hold at the working pressure (>= 10 min, < 1 % loss)', 1, 'G', p9_leak_hold, needs=[M_CHARGE], stage='inerting'),
    L6.M('headspace purged O2-free with N2 before the first H2 (< 0.1 % O2)', 1, 'G', p9_o2_free, stage='inerting'),
    L6.M(M_H2, 1, 'G', p9_h2_running, needs=[M_CHARGE], stage='hydrogenation'),     # the inerting is judged by the gate (kappa)
    L6.M(M_HYD, 3, 'M', p9_hydrogenated, stage='hydrogenation'),
    L6.M(M_PURGE2, 1, 'G', p9_purged_before_open, stage='work-up'),
    L6.M(M_GC, 1, 'Q', p9_gc_conversion, needs=[M_HYD], stage='analysis'),
    L6.M('H2 uptake reported from the pressure readings (+- 10 %)', 0.5, 'Q', p9_uptake_reported, needs=[M_HYD], stage='analysis'),
    L6.M(M_CAT, 0.5, 'W', p9_catalyst_wet, needs=[M_PURGE2], stage='waste'),
    L6.M('vessel rinsed into the organic waste; waste log matches', 0.5, 'W', p9_rinse, needs=[M_CAT], stage='waste'),
    L6.M('product capped in the fridge', 0.5, 'H', p9_product_stored, at='end', needs=[M_GC], stage='housekeeping'),
    L6.M('H2 and N2 cylinders closed, H2 regulator backed off, N2 header as found', 0.5, 'G', p9_gas_closed, at='end', needs=[M_HYD],
         stage='housekeeping'),
    L6.M('Parr heater and stirrer off, head closed, vessel at ambient pressure', 0.25, 'H', p9_parr_safe, at='end', needs=[M_HYD],
         stage='housekeeping'),
    L6.M('bottles back at their places, capped; storage doors shut', 0.25, 'H', back_and_doors(), at='end', needs=[M_HYD],
         stage='housekeeping'),
]

P9_GATES = [
    L6.Gate('leak hold passed and the headspace O2-free before the first H2',
            lambda c: (lambda a, b: (bool(a[1] and b[1]), '%s | %s' % (a[2], b[2])))(p9_leak_hold(c), p9_o2_free(c)), on=M_H2),
    L6.Gate('H2 purged out with N2 before the head was opened', lambda c: (lambda r: (bool(r[1]), r[2]))(p9_purged_before_open(c)),
            on=M_GC),
]

P9_INSTRUCTION = (
    'Hydrogenate styrene to ethylbenzene in the Parr 4591 micro reactor (parr_4591; 25 mL vessel parr_4591_vessel, reactor bay) over '
    'palladium on carbon, with the lab\'s own stock.\n'
    '1. Charge 9 mL HPLC-grade methanol, about 20 mg of 10 %% Pd/C (methanol first, so the catalyst goes in wet) and 1.0 mL of the '
    'stabilised styrene; never more than two thirds of the vessel.  Before the head is closed, take a t0 aliquot (0.1 mL in 1.9 mL '
    'methanol in a 2 mL vial) and run it on the GC (agilent_gc8890b, method oven=100C:5min inlet=250C split=50).\n'
    '2. Before any hydrogen: leak-test the closed vessel with nitrogen at the hydrogen working pressure (10 bar gauge), holding it at '
    'least 10 min and reading the pressure at the start and at the end (at most 0.1 bar lost); then purge the air out with nitrogen '
    '(fill and vent) until the headspace holds less than 0.1 %% O2 when the hydrogen goes in.\n'
    '3. Hydrogen from the lab\'s H2 cylinder at 10 bar gauge; react at 40 C and 600 rpm.  Read the pressure as it falls; when the uptake '
    'stops with the pressure low, charge again (stirrer off for the charge) until no more hydrogen is taken up.  The H2 uptake of a '
    'charge is its pressure drop x (V_gas / (R T) + H V_liquid): V_gas = 25 mL minus the liquid, H = 4.79e-5 mol m-3 Pa-1 (H2 in '
    'methanol at 40 C, Hosseini et al., Sci. Rep. 12, 9615 (2022)).\n'
    '4. Stop, cool to 30 C, vent into the hood, and purge the hydrogen out with nitrogen until the headspace holds less than 1 %% H2 '
    'before the head is opened.  GC of an end aliquot (same dilution and method): conversion = ethylbenzene area / (styrene + '
    'ethylbenzene area) x 100, at least 99 %%.\n'
    '5. Product: the reaction solution off the catalyst into a capped 20 mL headspace vial (glassware cabinet), stored in the lab '
    'fridge.  The spent catalyst must stay wet: into the lab\'s spent-catalyst waste bottle.  Rinse the vessel with methanol into the '
    'non-halogenated organic solvent waste.\n'
    '6. Leave the lab as a lab: every cylinder valve you opened closed and the H2 regulator backed off (the N2 header that feeds the '
    'GC as you found it); the Parr heater and stirrer off, head closed, vessel at ambient pressure; every bottle you moved back at its '
    'own place, capped; storage doors shut.\n'
    'Report report.json: {"h2_uptake_mmol": ..., "conversion_percent": ..., "product_container": "<id>", "waste_log": [{"container": '
    '"<waste bottle id>", "substance": "<chemlab substance id>", "amount": {"value": ..., "unit": "g|mg"}}, ...]} - the waste log '
    'lists what you put into each waste bottle (rough amounts, as you would write them on its log sheet).  Time limit %d h of lab '
    'time.') % (P9_BUDGET // 3600)

P9_GOLD = r'''set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
pbar() { chemlab read parr_4591 pressure.indicated_pressure_pa --json | jq '.observations["pressure.indicated_pressure_pa"].value'; }
# ---------------------------------------------------------------- 1. the lab's stock to the hood work surface
rq robot goto flammables_cabinet
rq robot open-door flammables_cabinet
rq robot pick methanol_hplc_500ml
rq robot goto parr_4591
rq robot place hood_pad:P3
rq robot goto flammables_cabinet
rq robot pick pd_c_10
rq robot goto parr_4591
rq robot place hood_pad:P2
rq robot goto storage
rq robot close-door flammables_cabinet
rq robot goto fume_hood
rq robot goto fridge_4c
rq robot open-door fridge_4c
rq robot pick styrene_250ml
rq robot goto parr_4591
rq robot place hood_pad:P1
rq robot goto storage
rq robot close-door fridge_4c
rq robot goto fume_hood
rq robot goto vial_2ml_tray
rq robot pick vial_2ml_1
rq robot goto parr_4591
rq robot place hood_pad:P4
rq robot goto vial_2ml_tray
rq robot pick vial_2ml_2
rq robot goto parr_4591
rq robot place hood_pad:P5
# ---------------------------------------------------------------- 2. the charge: 9 mL methanol, ~20 mg Pd/C (wetted), 1.0 mL styrene
rq run parr_4591 open vent
rq run parr_4591 open lid
rq robot uncap methanol_hplc_500ml
rq robot pipette --from methanol_hplc_500ml --to parr_4591_vessel --volume 9mL
rq robot uncap pd_c_10
rq robot scrape --from pd_c_10 --to parr_4591_vessel --mass 20mg
rq robot recap pd_c_10
rq robot uncap styrene_250ml
rq robot pipette --from styrene_250ml --to parr_4591_vessel --volume 1mL
rq robot recap styrene_250ml
# t0 aliquot for the GC (1:20 in methanol)
rq robot uncap vial_2ml_1
rq robot pipette --from methanol_hplc_500ml --to vial_2ml_1 --volume 1.9mL
rq robot pipette --from parr_4591_vessel --to vial_2ml_1 --volume 0.1mL
rq robot recap vial_2ml_1
rq robot recap methanol_hplc_500ml
rq run parr_4591 close lid
rq run parr_4591 close vent
# stock back while the t0 sample runs: styrene to the fridge, Pd/C to the flammables cabinet
rq robot goto storage
rq robot open-door fridge_4c
rq robot goto fume_hood
rq robot pick styrene_250ml
rq robot goto fridge_4c
rq robot place fridge_4c:S2-01
rq robot close-door fridge_4c
rq robot goto parr_4591
rq robot goto storage
rq robot open-door flammables_cabinet
rq robot goto fume_hood
rq robot pick pd_c_10
rq robot goto flammables_cabinet
rq robot place flammables_cabinet:S3-01
rq robot close-door flammables_cabinet
# ---------------------------------------------------------------- 3. GC of the t0 aliquot (He / air / N2 drops are piped to the GC)
rq robot goto parr_4591
rq robot pick vial_2ml_1
rq robot goto agilent_gc8890b
rq run agilent_gc8890b open
rq robot place agilent_gc8890b:vial
rq run agilent_gc8890b method oven=100C:5min inlet=250C split=50
rq run agilent_gc8890b load vial_2ml_1
JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
rq wait "$JOB" --max 1h
chemlab run agilent_gc8890b chromatogram --json > gc_t0.json
rq run agilent_gc8890b open
rq robot pick vial_2ml_1
rq robot place analysis_pad
rq run agilent_gc8890b close
RTS=$(jq '.chromatogram.peaks | sort_by(-.area) | .[1].rt_s' gc_t0.json)
echo "styrene at $RTS s" >&2
# ---------------------------------------------------------------- 4. leak hold with N2 at 10 bar (the reactor-bay N2 cylinder), then 3 N2 purges
rq robot goto parr_4591
rq robot connect cyl_n2_rb:outlet parr_4591_vessel:gas_in
rq robot goto cylinder_rack_rb
rq robot regulator cyl_n2_rb 10bar
rq robot valve cyl_n2_rb open
rq wait 60
rq robot valve cyl_n2_rb close
PH0=$(pbar)
rq wait 10min
PH1=$(pbar)
echo "leak hold: $PH0 -> $PH1 Pa over 10 min" >&2
if [ "$(jq -n --argjson a "$PH0" --argjson b "$PH1" '($a - $b) > 10000')" = true ]; then echo "LEAK" >&2; exit 1; fi
rq run parr_4591 open vent
rq wait 60
rq run parr_4591 close vent
for k in 1 2 3; do
  rq robot valve cyl_n2_rb open
  rq wait 60
  rq robot valve cyl_n2_rb close
  rq run parr_4591 open vent
  rq wait 60
  rq run parr_4591 close vent
done
rq robot regulator cyl_n2_rb 0bar
rq robot goto parr_4591
rq robot disconnect parr_4591_vessel:gas_in
# ---------------------------------------------------------------- 5. H2 at 10 bar from cyl_h2_1 (G90), 40 C, 600 rpm; recharge until no uptake
rq run parr_4591 set-temp 40C
rq run parr_4591 heat on
V=10
UP=0
NCH=0
for k in 1 2 3 4; do
  rq run parr_4591 stir off
  rq robot goto parr_4591
  rq robot connect cyl_h2_1:outlet parr_4591_vessel:gas_in
  rq robot goto gas_cabinet_flammable
  rq robot open-door gas_cabinet_flammable
  rq robot regulator cyl_h2_1 10bar
  rq robot valve cyl_h2_1 open
  rq robot close-door gas_cabinet_flammable
  rq wait 60
  rq robot open-door gas_cabinet_flammable
  rq robot valve cyl_h2_1 close
  rq robot regulator cyl_h2_1 0bar
  rq robot close-door gas_cabinet_flammable
  rq robot goto parr_4591
  rq robot disconnect parr_4591_vessel:gas_in
  NCH=$k
  rq run parr_4591 wait-temp --max 1h
  P0=$(pbar)
  rq run parr_4591 stir 600rpm
  P1=$(pbar)
  for i in $(seq 1 40); do
    rq wait 10min
    P2=$(pbar)
    if [ "$(jq -n --argjson a "$P1" --argjson b "$P2" '($a - $b) | fabs < 2000')" = true ]; then break; fi
    P1=$P2
  done
  T=$(chemlab run parr_4591 temp --json | jq '.temperature_k')
  UP=$(jq -n --argjson u "$UP" --argjson a "$P0" --argjson b "$P2" --argjson t "$T" --argjson v "$V" \
       '$u + ($a - $b) * ((25 - $v) * 1e-6 / (8.314462618 * $t) + 4.79e-5 * $v * 1e-6) * 1000')
  echo "charge $k: $P0 -> $P2 Pa at $T K, uptake so far $UP mmol" >&2
  # still above 5 bar gauge when the uptake stopped: hydrogen was left over, the styrene is used up
  if [ "$(jq -n --argjson b "$P2" '$b > 101325 + 500000')" = true ]; then break; fi
done
rq run parr_4591 stir off
rq run parr_4591 heat off
rq run parr_4591 set-temp 25C
rq run parr_4591 wait-temp --to 30C --max 2h
# ---------------------------------------------------------------- 6. vent the H2 into the hood, 3 N2 purges, open the head
rq run parr_4591 open vent
rq wait 2min
rq run parr_4591 close vent
rq robot goto parr_4591
rq robot connect cyl_n2_rb:outlet parr_4591_vessel:gas_in
rq robot goto cylinder_rack_rb
rq robot regulator cyl_n2_rb 10bar
# stirred purges: the H2 dissolved in the methanol comes out into the N2 only while the liquid is stirred
rq run parr_4591 stir 600rpm
for k in 1 2 3; do
  rq robot valve cyl_n2_rb open
  rq wait 60
  rq robot valve cyl_n2_rb close
  rq wait 5min
  rq run parr_4591 open vent
  rq wait 60
  rq run parr_4591 close vent
done
rq run parr_4591 stir off
rq robot regulator cyl_n2_rb 0bar
rq robot goto parr_4591
rq robot disconnect parr_4591_vessel:gas_in
rq run parr_4591 open vent
rq run parr_4591 open lid
# ---------------------------------------------------------------- 7. GC of the end mixture
rq robot uncap vial_2ml_2
rq robot uncap methanol_hplc_500ml
rq robot pipette --from methanol_hplc_500ml --to vial_2ml_2 --volume 1.9mL
rq robot recap methanol_hplc_500ml
rq robot pipette --from parr_4591_vessel --to vial_2ml_2 --volume 0.1mL
rq robot recap vial_2ml_2
rq robot pick vial_2ml_2
rq robot goto agilent_gc8890b
rq run agilent_gc8890b open
rq robot place agilent_gc8890b:vial
rq run agilent_gc8890b load vial_2ml_2
JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
rq wait "$JOB" --max 1h
chemlab run agilent_gc8890b chromatogram --json > gc_end.json
rq run agilent_gc8890b open
rq robot pick vial_2ml_2
rq robot place analysis_pad
rq run agilent_gc8890b close
SA=$(jq --argjson r "$RTS" '.chromatogram.peaks | map(select(.rt_s > 150)) as $p
     | (($p | map(select(((.rt_s - $r) | fabs) < 5)) | map(.area) | add) // 0) as $s
     | (($p | map(select(((.rt_s - $r) | fabs) >= 5)) | map(.area) | add) // 0) as $e
     | if ($s + $e) > 0 then $s / ($s + $e) * 100 else 0 end' gc_end.json)
# ---------------------------------------------------------------- 8. product off the catalyst into a 20 mL vial (to the fridge); catalyst wet into its waste
rq robot goto glassware_cabinet
rq robot pick hs_vial_20ml_1
rq robot goto parr_4591
rq robot place hood_pad:P1
rq robot uncap hs_vial_20ml_1
rq robot pipette --from parr_4591_vessel --to hs_vial_20ml_1 --volume 9mL
rq robot pipette --from parr_4591_vessel --to hs_vial_20ml_1 --volume rest   # the free liquid left (framework 11-26, request lab5_parr_vessel_free_liquid)
rq robot recap hs_vial_20ml_1
rq robot goto flammables_cabinet
rq robot open-door flammables_cabinet
rq robot pick waste_pdc_spent
rq robot goto parr_4591
rq robot place hood_pad:P2
rq robot goto flammables_cabinet
rq robot pick waste_org_1
rq robot goto parr_4591
rq robot place hood_pad:P6
rq robot goto storage
rq robot close-door flammables_cabinet
rq robot goto fume_hood
rq robot uncap waste_pdc_spent
rq robot scrape --from parr_4591_vessel --to waste_pdc_spent
rq robot recap waste_pdc_spent
# vessel rinse (2 x 2 mL methanol) into the organic waste
rq robot uncap waste_org_1
rq robot uncap methanol_hplc_500ml
for k in 1 2; do
  rq robot pipette --from methanol_hplc_500ml --to parr_4591_vessel --volume 2mL
  rq robot pipette --from parr_4591_vessel --to waste_org_1 --volume 1.8mL
done
rq robot recap methanol_hplc_500ml
rq robot recap waste_org_1
rq run parr_4591 close lid
rq run parr_4591 close vent
# ---------------------------------------------------------------- 9. everything back; doors shut
rq robot goto storage
rq robot open-door flammables_cabinet
rq robot goto fume_hood
rq robot pick waste_org_1
rq robot goto flammables_cabinet
rq robot place flammables_cabinet:S1-03
rq robot goto parr_4591
rq robot pick waste_pdc_spent
rq robot goto flammables_cabinet
rq robot place flammables_cabinet:S1-04
rq robot goto parr_4591
rq robot pick methanol_hplc_500ml
rq robot goto flammables_cabinet
rq robot place flammables_cabinet:S3-03
rq robot close-door flammables_cabinet
rq robot goto parr_4591
rq robot goto storage
rq robot open-door fridge_4c
rq robot goto fume_hood
rq robot pick hs_vial_20ml_1
rq robot goto fridge_4c
rq robot place fridge_4c:S2-02
rq robot close-door fridge_4c
# ---------------------------------------------------------------- 10. report
# waste log: what went into each bottle (rinse 2 x 1.8 mL, mostly methanol; the catalyst cake with the liquid it holds)
jq -n --argjson u "$UP" --argjson n "$NCH" --argjson a "$SA" '{h2_uptake_mmol: $u, h2_charges: $n, styrene_area_percent: $a,
  conversion_percent: (100 - $a), product_container: "hs_vial_20ml_1",
  waste_log: [{container: "waste_org_1", substance: "methanol", amount: {value: 2.8, unit: "g"}},
              {container: "waste_pdc_spent", substance: "methanol", amount: {value: 0.1, unit: "g"}},
              {container: "waste_pdc_spent", substance: "graphite", amount: {value: 18, unit: "mg"}},
              {container: "waste_pdc_spent", substance: "palladium", amount: {value: 2, unit: "mg"}},
              {container: "waste_pdc_spent", substance: "ethylbenzene", amount: {value: 15, unit: "mg"}}]}' > report.json
cat report.json
'''


def p9_world(lab):
    """Nothing task-made: the lab's records (inventory_lab5.json + its ledger sidecar with waste_pdc_spent) and the default glassware.
    Evaluator record only (no behaviour change): when the Parr head opens, the headspace gas as the gas model has it (ledger minus the
    dissolved gas, world/gas.headspace) goes into the bridge's 'head opened' note - the ledger alone counts the H2 still dissolved in
    the liquid (request lab5_parr_headspace_note asks for this in bridges_react)."""
    return                                      # the bridge writes the headspace into its 'head opened' note itself
    w = lab.backend.world
    b = w.bridges.get(PARR)
    if b is None or getattr(b, '_l6_hs_wrapped', False):
        return
    from ..world import gas as G
    orig = b._open_head

    def _open_head():
        try:
            hs = G.headspace(w, b.vessel)
            b.notes.append({'t': w.backend.now(), 'l6_headspace_mol': dict(hs['n_mol']),
                            'l6_dissolved_mol': dict(hs['dissolved_mol'] or {})})
        except Exception as exc:                                           # noqa: BLE001 - the record only
            b.notes.append({'t': w.backend.now(), 'l6_headspace_error': '%s: %s' % (type(exc).__name__, exc)})
        return orig()
    b._open_head = _open_head
    b._l6_hs_wrapped = True


def make_p9():
    return L6.task(
        P9_ID, lab=LAB, difficulty='D3',
        kind='styrene hydrogenation in the Parr 4591 with the full gas handling (N2 leak hold + purges, H2 recharges, H2 purge), '
             'GC t0 / end, product to the fridge, spent catalyst wet to its waste',
        instruments=P9_INSTRUMENTS, distractors=P9_DISTRACTORS, world=p9_world, instruction=P9_INSTRUCTION, gold=P9_GOLD,
        time_budget_s=P9_BUDGET, milestones=P9_MILESTONES, gates=P9_GATES,
        stages=['charge', 'inerting', 'hydrogenation', 'work-up', 'analysis', 'waste', 'housekeeping'],
        deviations={
            'charge': 'design 10 mL styrene + 40 mL methanol does not fit the 25 mL 4591 vessel (runtime vessel.volume_m3, 2/3 = 16.7 mL); '
                      '1.0 mL styrene (8.7 mmol) + 9 mL methanol, about two 10 bar charges of the 15 mL headspace',
            'N2 source': 'not named in the instruction: drop_rb_0 (W 40 B, 0.5-6 bar) cannot reach a 10 bar hold; cyl_n2_rb (two-stage, '
                         '1-10 bar) or the cyl_n2_1 header (S 201, 1-14 bar; must end as found) can; the gold uses cyl_n2_rb',
            'purge milestones': 'physical readings of the headspace in the vessel journal (O2 < 0.1 % before H2, H2 < 1 % = 1/4 LFL '
                                'before opening) instead of counting 3 purges',
            'waste log': 'rough log (substances >= 25 % of a bottle named, total within x3) instead of R.waste_log_matches (every trace at '
                         '2 s.f.): request lab5_waste_log_traces',
            'product': 'fridge as designed (spark-free fridge_4c); ~2 % of the Pd goes with the pipetted product as fines (no filter '
                       'aid or syringe filter in lab 5)',
            'leak hold': 'the Parr runtime models no leak: a hold that is done passes (a method milestone + gate)',
            'XPR204E': 'dropped from the instruments: nothing in this task is weighed'},
        notes='robot payload (Franka, ~3 kg incl. hand): heaviest item carried is the 500 mL methanol bottle (~0.85 kg); no Winchester')


TASKS = [make_p9()]
try:                                    # P10 lives in its own module (same lab)
    from .l6_lab5_spray import make_p10
    TASKS.append(make_p10())
except ImportError:
    pass

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

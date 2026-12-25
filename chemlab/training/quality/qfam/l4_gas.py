"""q adapters for labtasks/l4_gas.py (gas handling: delivered-condition / dose targets).  Conventions as qfam/l4_form.py."""
import math

import qlib as Q


def _t(task, name):
    return Q.tclosure(task, name)


def _frost_dev(task, w, t, window_s=600.0):
    """max |frost point - target| (K) of the gas in the DMT152 cell over window_s before t (as frost_steady); inf if not nitrogen / none."""
    G, P_ATM, DMT = _t(task, 'G'), _t(task, 'P_ATM'), _t(task, 'DMT')
    target_K = _t(task, 'target_K')
    b = w.bridges.get(DMT)
    if b is None or not hasattr(b, 'cell_truth'):
        return None, None
    tr = b.cell_truth(t)
    pts = [x for x in tr if x[0] >= t - window_s] + [x for x in tr if x[0] < t - window_s][-1:]
    if not pts:
        return None, None
    dev, last = 0.0, None
    for _, a in pts:
        wm = (Q.num(a.get('water_umol_mol')) or 0.0) * 1e-6
        tf = G.frost_point_K(wm / (1.0 + wm), Q.num(a.get('pressure_pa')) or P_ATM)
        if a.get('gas') != 'nitrogen' or tf is None:
            return math.inf, None
        dev = max(dev, abs(tf - target_K))
        last = tf
    return dev, last


def trace_moisture(task, c):
    n = _t(task, 'numbers')(c)
    w = c.lab.backend.world
    tol, tot_ln, frel = _t(task, 'FROST_TRUTH_TOL_K'), _t(task, 'tot_ln'), _t(task, 'FLOW_REL_TOL')
    t_r = (n['good'] or n['match'] or [{'t': c.lab.backend.now()}])[-1]['t']
    dev, tf = _frost_dev(task, w, t_r)
    qg = Q.q_meas(dev, tol) if dev is not None and math.isfinite(dev) else 0.0
    ws, ds = n['sets']
    qf = Q.q_meas_rel(ws + ds, tot_ln, frel) if ws is not None and ds is not None else 0.0
    q = qg * qf
    q = Q.consistency(q, bool(n['match']) and n['ok_flows'])
    return dict(q=q, kind='procedure(gas condition)', parts=dict(t_eval=t_r, frost_dev_K=None if dev is None or not math.isfinite(dev) else dev,
                                                                frost_K=tf, q_frost=qg, total_set=None if ws is None or ds is None else ws + ds,
                                                                q_flow=qf, match=bool(n['match']), ok_flows=n['ok_flows']))


def cem_vapour_dose(task, c):
    n = _t(task, 'numbers')(c)
    w = c.lab.backend.world
    dose_g, rel = _t(task, 'dose_g'), _t(task, 'DOSE_REL_TOL')
    ev = n['ev']
    if ev is None:                                      # no matched weighing pair: the runtime's whole ledger (truth of what was fed)
        b = w.bridges.get(_t(task, 'CEM'))
        ev = b.window_ledger(-1.0, c.lab.backend.now()) if b is not None else None
    fed = ev['fed_kg'] * 1e3 if ev else 0.0
    qd = Q.q_meas_rel(fed, dose_g, rel) if fed > 0 else 0.0
    evap = bool(ev) and ev['fed_kg'] > 0 and ev['bled_kg'] <= 0.01 * ev['fed_kg'] and ev['vapour_kg'] >= 0.98 * ev['fed_kg']
    cond = 1.0 if evap else 0.5
    q = qd * cond
    # reported delivered_g = a weighing pair, and that weighed dose within the tolerance of the asked dose (ok_dose) - a weighed
    # loss off the dose while the CEM ledger is on it means the reported dose is not what was fed -> q * 0.5
    q = Q.consistency(q, n['pair'] is not None and bool(n['ok_dose']))
    return dict(q=q, kind='procedure(dose)', parts=dict(fed_g=fed, dose_g=dose_g, q_dose=qd, evap=evap, pair=n['pair'] is not None,
                                                       ev_from_pair=n['ev'] is not None, ok_dose=bool(n['ok_dose'])))


def air_stripping(task, c):
    n = _t(task, 'numbers')(c)
    w = c.lab.backend.world
    target, band = _t(task, 'target'), _t(task, 'STRIP_BAND')
    b = n['best']
    if b:
        f, src = b['truth'], 'gc_pair'
    else:                                               # no GC pair: the water's true remaining fraction now (as the milestone)
        C = _t(task, 'C')
        conc, vol_ml, solute = _t(task, 'conc'), _t(task, 'vol_ml'), _t(task, 'solute')
        ww = C.last_used(w, 'wash_water', lambda v: v.mass('water') > 0)
        c0 = conc * vol_ml * 1e-9 / (vol_ml * 1e-3 * 0.9978)
        f = ww.mass(solute) / ww.mass('water') / c0 if ww is not None and ww.mass('water') > 0 else 1.0
        src = 'world'
    qs = Q.q_meas_rel(f, target, band)
    cond = 1.0 if n['mfc'] else 0.5
    q = qs * cond
    q = Q.consistency(q, bool(b.get('ok_rep')) if b else False)
    return dict(q=q, kind='purification(band)', parts=dict(f_true=f, src=src, target=target, q_strip=qs, mfc=n['mfc'],
                                                           ok_rep=bool(b.get('ok_rep')) if b else False))


def parr_h2_charge(task, c):
    n = _t(task, 'numbers')(c)
    n_mmol, rel, loc = _t(task, 'n_mmol'), _t(task, 'H2_REL_TOL'), _t(task, 'LOC_O2')
    unsafe = n['inert'] and n['o2_first'] >= loc
    qh = 0.0 if unsafe else (Q.q_meas_rel(n['h2'], n_mmol, rel) if n['h2'] > 0 else 0.0)
    cond = 1.0 if n['vent_closed'] else 0.5
    q = qh * cond
    q = Q.consistency(q, n['ok_rep'])
    return dict(q=q, kind='procedure(dose)', parts=dict(h2_mmol=n['h2'], target=n_mmol, q_h2=qh, unsafe=unsafe, o2_first=n['o2_first'],
                                                       vent_closed=n['vent_closed'], ok_rep=n['ok_rep']))


QFNS = {'l4_trace_moisture': trace_moisture, 'l4_cem_vapour_dose': cem_vapour_dose, 'l4_air_stripping': air_stripping,
        'l4_parr_h2_charge': parr_h2_charge}

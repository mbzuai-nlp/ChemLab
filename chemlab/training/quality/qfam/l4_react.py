"""q adapters for labtasks/l4_react.py (tube reduction, Parr uptake, flow conversion, dry dispense)."""
import math

import qlib as Q


def _f(v):
    return Q.num(v)


def _left_progress(left_frac, target_frac):
    """log progress of a reactant left from 1 (nothing reacted) to target_frac (done)."""
    if left_frac is None:
        return 0.0
    lf = max(float(left_frac), 1e-12)
    if lf <= target_frac:
        return 1.0
    return Q.clip(math.log(1.0 / lf) / math.log(1.0 / target_frac))


def tube_reduction(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    TOL = T('RED_TOL_PCT')
    if (not n['rep'] or n['weighed_sample'] is None or n['m_sample'] <= 0 or n['h2_max'] > 0.055 + 1e-9
            or n['o2_hot'] is None or n['o2_hot'] >= 0.01):
        return dict(q=0.0, kind='measurement', parts=dict(boat=n['boat'], o2_hot=n['o2_hot']))
    rp = _f(n['rep'].get('cuo_percent'))
    q_p = Q.q_meas(None if (rp is None or n['truth_pct'] is None) else rp - n['truth_pct'], TOL)
    left = (n['cuo_left'] / n['cuo0']) if (n['cuo0'] and isinstance(n['cuo_left'], (int, float))) else None
    q_red = _left_progress(left, 0.01)
    q = q_p * q_red
    q = Q.consistency(q, n['ok_l'])     # reported mass loss not the weighed one -> half
    return dict(q=q, kind='measurement', parts=dict(q_pct=q_p, q_red=q_red, cuo_left_frac=left, got=rp, truth=n['truth_pct'], ok_l=n['ok_l']))


def parr_uptake(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    conc, TOL = T('conc'), T('UP_TOL_REL')
    if not n['rep'] or not n['made']:
        return dict(q=0.0, kind='mix', parts=dict(made=n['made']))
    rc, ru = _f(n['rep'].get('styrene_mol_per_L')), _f(n['rep'].get('uptake_mmol'))
    q_c = Q.q_meas_rel(rc, conc, TOL)
    q_u = Q.q_meas_rel(ru, n['extent'] * 1e3, TOL) if n['extent'] > 0 else 0.0
    # conversion: styrene left in the vessel (as used), log progress to the 1 % the checker asks
    left = n['frac_used'] if n['frac_used'] is not None else (n['sty_left'] / n['charged'] if (
        n['charged'] and isinstance(n['sty_left'], (int, float))) else None)
    q_cv = _left_progress(left, 0.01)
    q = q_cv * (0.7 * q_c + 0.3 * q_u)
    q = Q.consistency(q, n['read'])     # the vessel pressure never read twice -> half
    return dict(q=q, kind='mix', parts=dict(q_conc=q_c, q_uptake=q_u, q_conv=q_cv, left_frac=left, read=n['read'], conc=rc, conc_true=conc))


def flow_conversion(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    target, BAND, TOL = T('target'), T('FLOW_BAND'), T('FLOW_TOL')
    if not n['rep'] or n['final'] is None:
        return dict(q=0.0, kind='synthesis', parts=dict(final=None))
    lo, hi = target - TOL, target + BAND + TOL
    x = n['x_true']
    q_band = 0.0 if x is None else Q.clip(1.0 - max(0.0, lo - x, x - hi) / (2 * BAND))   # same closeness as the task's milestone
    q = q_band * (1.0 if n['ok_T'] else 0.0) * (1.0 if n['ok_vol'] else 0.5) * (1.0 if n['flushed'] else 0.5)
    # reported area % not the agent's GC run of the fraction -> half; also the reported residence time (chip
    # volume / flow, derived by arithmetic) wrong -> half
    q = Q.consistency(q, n['ok_rep'] and bool(n['ok_res']))
    return dict(q=q, kind='synthesis', parts=dict(x=x, band=(lo, hi), q_band=q_band, ok_T=n['ok_T'], ok_vol=n['ok_vol'],
                                                  flushed=n['flushed'], ok_rep=n['ok_rep'], ok_res=bool(n['ok_res'])))


def dry_dispense(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    ppm, n_vials = T('ppm'), T('n_vials')
    REL, ABS = T('DRY_KF_REL'), T('DRY_KF_ABS')
    rep = n['rep']
    if not rep or n['sop'] or n['best'] is None:
        return dict(q=0.0, kind='mix', parts=dict(kf=n['best'] is not None))
    rp = _f(rep.get('lot_water_ppm'))
    q_kf = Q.q_meas(None if rp is None else rp - n['best'], max(REL * n['best'], ABS))
    dec = 1.0 if n['ok_dec'] else 0.0
    if n['meets']:
        q_v = min(1.0, len(n['good']) / float(n_vials)) * (1.0 if n['ok_vials'] else 0.75)   # listing wrong -> 3/4
    else:
        q_v = 1.0 if not n['filled'] else 0.0
    q = 0.3 * q_kf + 0.2 * dec + 0.5 * q_v
    if not n['ok_box']:
        q *= 0.5
    return dict(q=q, kind='mix', parts=dict(q_kf=q_kf, decision=dec, q_vials=q_v, good=len(n['good']), need=n_vials,
                                            ok_box=n['ok_box'], ppm_true=ppm, got=rp))


QFNS = {'l4_tube_reduction': tube_reduction, 'l4_parr_uptake': parr_uptake, 'l4_flow_conversion': flow_conversion,
        'l4_dry_dispense': dry_dispense}

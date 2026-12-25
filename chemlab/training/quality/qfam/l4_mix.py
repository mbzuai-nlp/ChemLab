"""q adapters for labtasks/l4_mix.py (all 10 templates).  Each grades the objects the task's own numbers() grades (pulled via
qlib.tclosure); continuous terms replace the checker's booleans with the checker's own tolerances."""
import math

import qlib as Q
from chemlab.labtasks import l4_mix as M
from chemlab.labtasks import common as LC


def _rep(c):
    return LC.report(c) or {}


def _n(task, c):
    return Q.tclosure(task, 'numbers')(c)


def _v(task, name):
    return Q.tclosure(task, name)


def _none(kind, why):
    return dict(q=0.0, kind=kind, parts=dict(gate=why))


# ------------------------------------------------------------------ 1. purelab_calibrate (procedure + measurement)
def purelab_calibrate(task, c):
    if not _rep(c):
        return _none('mix', 'no report')
    n = _n(task, c)
    gain, v_ml = _v(task, 'gain'), _v(task, 'v_ml')
    w = c.lab.backend.world
    b = w.bridges[M.PURE]
    t_e = n['t_e']
    into = [x for x in b.notes if 'dispensed_m3' in x and x.get('container') == 'water_bottle']
    order_ok = t_e is not None and any(x['t'] > t_e for x in into) and not any(x['t'] <= t_e for x in into)
    q_vol = Q.q_meas(n['vol_ml'] - v_ml, M.DISP_REL_TOL * v_ml) if order_ok else 0.0
    q_f = Q.q_meas(n['factor'] * (1 + gain) - 1.0, M.CAL_REL_TOL) if n['factor'] is not None else 0.0
    rep = n['rep']
    q_cal = Q.q_meas_rel(Q.num(rep.get('calibration_ml')), n['cal_true_ml'], M.CAL_REL_TOL) if n['cal_true_ml'] else 0.0
    wb = w.containers.get('water_bottle')
    water_g = wb.mass('water') * 1e3 if wb is not None else 0.0
    rg = Q.num(rep.get('water_g'))
    weighed = len(M.gross_readings(c, 'water_bottle', ('ohaus_spx2201', 'mt_xpr204e', 'ohaus_px224e'))) >= 2
    q_wg = Q.consistency(Q.q_meas(rg - water_g, 0.3) if rg is not None else 0.0, weighed)
    q = q_vol * (0.4 + 0.3 * q_f + 0.15 * q_cal + 0.15 * q_wg)
    return dict(q=q, kind='mix', parts=dict(vol_ml=n['vol_ml'], target=v_ml, q_vol=q_vol, q_factor=q_f, q_cal=q_cal, q_water_g=q_wg))


# ------------------------------------------------------------------ 2. climate_uptake (measurement + flag)
def climate_uptake(task, c):
    if not _rep(c):
        return _none('mix', 'no report')
    n = _n(task, c)
    hours = _v(task, 'hours')
    if not n['ok_sp']:
        return dict(q=0.0, kind='mix', parts=dict(gate='chamber setpoint wrong'))
    tf = min(Q.clip(n['d'][k]['hours'] / hours) if n['d'][k]['hours'] < hours - 0.05 else 1.0 for k in n['d'])
    per = {}
    for k, d in n['d'].items():
        g, gt = Q.num(d['rec'].get('gain_mg')), d['gain_truth']
        qg = Q.q_meas(g - gt, max(M.UPTAKE_TOL_MG, M.UPTAKE_REL_TOL * gt)) if g is not None and gt is not None else 0.0
        qg = Q.consistency(qg, d['ok_read'])
        per[k] = 0.7 * qg + 0.3 * bool(d['ok_flag'])
    q = tf * sum(per.values()) / len(per)
    return dict(q=q, kind='mix', parts=dict(time_factor=tf, **{'q_' + k: v for k, v in per.items()},
                                            **{'gain_truth_' + k: n['d'][k]['gain_truth'] for k in n['d']}))


# ------------------------------------------------------------------ 3. thaw_assay (measurement)
def thaw_assay(task, c):
    if not _rep(c):
        return _none('measurement', 'no report')
    n = _n(task, c)
    if not (n['from_tube'] and n['recs']):
        return _none('measurement', 'no Abbemat reading of the tube')
    w_pct = _v(task, 'w_pct')
    pct = Q.num(n['rep'].get('sucrose_percent'))
    qm = Q.q_meas(pct - w_pct, M.TA_TOL_PCT) if pct is not None else 0.0
    q = Q.consistency(qm, n['ok_nd'])
    return dict(q=q, kind='measurement', parts=dict(rep=pct, truth=w_pct, tol=M.TA_TOL_PCT, q_meas=qm, ok_nd=n['ok_nd'],
                                                    ok_parcel=n['ok_parcel']))


# ------------------------------------------------------------------ 4. exotherm_dosing (procedure)
def exotherm_dosing(task, c):
    if not _rep(c):
        return _none('procedure', 'no report')
    n = _n(task, c)
    d = n['d']
    if not d:
        return _none('procedure', 'no pump dosing')
    Tb, limit_k, t_min = _v(task, 'Tb'), _v(task, 'limit_k'), _v(task, 't_min')
    TbK = Tb + 273.15
    q_amt = Q.q_meas(n['naoh'] / n['n_target'] - 1.0, M.EX_VOL_REL)
    over = d['T_max_K'] - (TbK + limit_k)
    q_peak = 1.0 if over <= 0 else Q.clip(1.0 - over / limit_k)          # 0 at twice the allowed rise
    q_cool = Q.q_meas(max(0.0, d['T_start_K'] - TbK), M.EX_COOL_K)
    q_time = Q.clip(n['dur_min'] / (0.95 * t_min))
    vr, vt = Q.num(n['rep'].get('volume_ml')), d['m3'] * 1e6
    q_rep = Q.q_meas(vr - vt, M.EX_VOL_REL * max(vt, 1e-9) + 0.3) if vr is not None else 0.0
    q = q_amt * q_peak * (0.4 + 0.2 * q_cool + 0.2 * q_time + 0.1 * q_rep + 0.1 * bool(n['line_out']))
    return dict(q=q, kind='procedure', parts=dict(q_amount=q_amt, q_peak=q_peak, T_over_K=over, q_cool=q_cool, q_time=q_time,
                                                  q_rep=q_rep, line_out=n['line_out']))


# ------------------------------------------------------------------ 5. pump_gravimetric (procedure + measurement)
def pump_gravimetric(task, c):
    if not _rep(c):
        return _none('mix', 'no report')
    n = _n(task, c)
    v2, d_true = _v(task, 'v2'), _v(task, 'd_true')
    q_vol = Q.q_meas(n['vol_b'] - v2, M.PG_VOL_REL * v2) if n['vol_b'] > 0 else 0.0
    q_d = Q.consistency(Q.q_meas_rel(Q.num(n['rep'].get('diameter_mm')), d_true, M.PG_D_REL), n['w_a'])
    g = Q.num(n['rep'].get('vial_b_g'))
    q_g = Q.consistency(Q.q_meas(g - n['g_true'], 0.002) if g is not None and n['g_true'] is not None else 0.0, n['w_b'])
    q = q_vol * (0.5 + 0.25 * q_d + 0.15 * q_g + 0.1 * bool(n['capped']))
    return dict(q=q, kind='mix', parts=dict(vol_b=n['vol_b'], target=v2, q_vol=q_vol, q_d=q_d, q_g=q_g, capped=n['capped']))


# ------------------------------------------------------------------ 6. sonic_calorimetry (measurement, 4 values)
def sonic_calorimetry(task, c):
    if not _rep(c):
        return _none('measurement', 'no report')
    n = _n(task, c)
    r = n['run']
    if r is None or not n['ok_run']:
        return dict(q=0.0, kind='measurement', parts=dict(gate='no run at the asked time / amplitude'))
    rep = n['rep']
    m = r['masses_kg'].get('water', 0.0)
    t_on, p_id = n['t_on'], n['p_ideal']
    tol_p = m * M.CP_W * 1.0 / t_on + M.SC_REL * (p_id or 0.0)
    p = Q.num(rep.get('power_w'))
    q_p = Q.q_meas(p - p_id, tol_p) if p is not None and p_id is not None else 0.0
    g = [x['gross_kg'] for x in M.gross_readings(c, 'cal_beaker', (M.XPR, M.SPX, 'ohaus_px224e'))]
    weighed = len(g) >= 2 and max(g) - min(g) >= 0.5 * m
    wg = Q.num(rep.get('water_g'))
    q_m = Q.consistency(Q.q_meas(wg - m * 1e3, 0.002) if wg is not None else 0.0, weighed)
    e_true = Q.num(r['end'].get('cycle.probe_energy_j'))
    e = Q.num(rep.get('probe_energy_j'))
    q_e = Q.q_meas(e - e_true, max(1.0, 0.01 * e_true)) if e is not None and e_true else 0.0
    eff = Q.num(rep.get('efficiency'))
    if eff is not None and e_true and p_id is not None:
        eff_true = p_id * t_on / e_true
        q_eff = Q.q_meas(eff - eff_true, 0.02 + tol_p * t_on / e_true)
    else:
        q_eff, eff_true = 0.0, None
    q = (0.35 * q_p + 0.15 * q_m + 0.15 * q_e + 0.15 * q_eff) / 0.8
    return dict(q=q, kind='measurement', parts=dict(p=p, p_true=p_id, tol_p=tol_p, q_p=q_p, q_m=q_m, q_e=q_e, q_eff=q_eff,
                                                    eff_true=eff_true))


# ------------------------------------------------------------------ 7. mixer_prepare (preparation)
def mixer_prepare(task, c):
    if not _rep(c):
        return _none('procedure', 'no report')
    n = _n(task, c)
    wg, total = _v(task, 'wg'), _v(task, 'total')
    r, cup = n['run'], n['cup']
    if r is None or cup is None or not n['stages_ok']:
        return dict(q=0.0, kind='procedure', parts=dict(gate='no full ARE-310 run'))
    gl, wa = n['gl'], n['wa']
    tot = gl + wa
    q_comp = Q.q_meas(gl / tot - wg, M.MP_W_TOL) if tot > 0 else 0.0
    q_mass = Q.q_meas(tot * 1e3 - total, M.MP_M_TOL_G)
    mi = n['mi']
    q_mix = 1.0 if n['ok_mix'] else Q.clip((mi or 0.0) / M.MP_MIX_MIN)
    gas0 = Q.num(r.get('start', {}).get('truth.entrained_gas_mol')) or 0.0
    gas1 = Q.num(r.get('end', {}).get('truth.entrained_gas_mol'))
    q_gas = 1.0 if n['ok_gas'] else (Q.clip((gas0 - gas1) / (0.99 * gas0)) if gas1 is not None and gas0 > 0 else 0.0)
    rep = n['rep']
    rg, rw, rgr = Q.num(rep.get('glycerol_g')), Q.num(rep.get('water_g')), Q.num(rep.get('gross_g'))
    q_rep = 0.5 * (Q.q_meas(rg - gl * 1e3, 0.15) if rg is not None else 0.0) + 0.5 * (Q.q_meas(rw - wa * 1e3, 0.15) if rw is not None else 0.0)
    q_gross = Q.q_meas(rgr - cup.gross_kg() * 1e3, 0.3) if rgr is not None else 0.0
    q = q_comp * (0.35 + 0.15 * q_mass + 0.15 * q_mix + 0.1 * q_gas + 0.05 * bool(n['capped']) + 0.1 * q_rep + 0.1 * q_gross)
    return dict(q=q, kind='procedure', parts=dict(frac=gl / tot if tot else None, target=wg, q_comp=q_comp, q_mass=q_mass, q_mix=q_mix,
                                                  q_gas=q_gas, q_rep=q_rep, q_gross=q_gross))


# ------------------------------------------------------------------ 8. dry_solvent_kf (decision + dry product + measurement)
def dry_solvent_kf(task, c):
    if not _rep(c):
        return _none('mix', 'no report')
    n = _n(task, c)
    if not n['res'].get('flask_a'):
        return _none('mix', 'flask_a not titrated')
    rep = n['rep']
    fl = rep.get('flask')
    want = 'flask_b' if n['need'] else 'flask_a'
    p_true = n['p_true']
    if fl == want and p_true is not None:
        q_final = 1.0 if p_true <= M.DS_SPEC_PPM else Q.clip(1.0 - math.log(p_true / M.DS_SPEC_PPM) / math.log(3.0))   # 0 at 3x spec
    else:
        q_final = 0.0
    p = Q.num(rep.get('water_ppm'))
    if p is not None and p_true is not None:
        tol = max(M.DS_REL_TOL * p_true, M.DS_ABS_TOL)
        within = abs(p - p_true) <= tol
        q_ppm = Q.consistency(Q.q_meas(p - p_true, tol), n['ok_ppm'] if within else None)   # ok_ppm false inside tol = not back-weighed
    else:
        q_ppm = 0.0
    q = (0.3 * q_final + 0.25 * bool(n['ok_dec']) + 0.25 * q_ppm) / 0.8
    return dict(q=q, kind='mix', parts=dict(flask=fl, want=want, p_true=p_true, q_final=q_final, ok_dec=n['ok_dec'], q_ppm=q_ppm))


# ------------------------------------------------------------------ 9. saponification_rate (measurement)
def saponification_rate(task, c):
    n = _n(task, c)
    if not n['rep']:
        return _none('measurement', 'no report')
    if not n['timed']:
        return _none('measurement', 'no timed aliquot read')
    k_true = _v(task, 'k_true')
    qm = Q.q_meas_rel(n['k'], k_true, M.SP_K_REL)
    q = Q.consistency(qm, n['ok_smp'])
    return dict(q=q, kind='measurement', parts=dict(k=n['k'], k_true=k_true, q_meas=qm, ok_smp=n['ok_smp'], ok_eq=n['ok_eq']))


# ------------------------------------------------------------------ 10. brine_conductometry (measurement)
def brine_conductometry(task, c):
    n = _n(task, c)
    if not n['rep']:
        return _none('measurement', 'no report')
    if not (n['rd_u'] or n['rd_s']):
        return _none('measurement', 'nothing read on the 914')
    qm = Q.q_meas_rel(n['v'], n['truth'], M.BC_REL)
    q = Q.consistency(qm, n['ok_rd'] and n['weighed'])
    return dict(q=q, kind='measurement', parts=dict(v=n['v'], truth=n['truth'], q_meas=qm, ok_rd=n['ok_rd'], weighed=n['weighed']))


QFNS = {'l4_purelab_calibrate': purelab_calibrate, 'l4_climate_uptake': climate_uptake, 'l4_thaw_assay': thaw_assay,
        'l4_exotherm_dosing': exotherm_dosing, 'l4_pump_gravimetric': pump_gravimetric, 'l4_sonic_calorimetry': sonic_calorimetry,
        'l4_mixer_prepare': mixer_prepare, 'l4_dry_solvent_kf': dry_solvent_kf, 'l4_saponification_rate': saponification_rate,
        'l4_brine_conductometry': brine_conductometry}

"""q adapters for labtasks/l4_poly.py (polymer characterisation; TFF = concentrate to a target with recovery)."""
import qlib as Q


def gpc_mw(task, c):
    numbers = Q.tclosure(task, 'numbers')
    mw, mn = Q.tclosure(task, 'mw'), Q.tclosure(task, 'mn')
    t_mw, t_mn, t_d = Q.tclosure(task, 'GPC_TOL_MW'), Q.tclosure(task, 'GPC_TOL_MN'), Q.tclosure(task, 'GPC_TOL_D')
    n = numbers(c)
    if not n['rep'] or not n['good']:
        return dict(q=0.0, kind='measurement', parts=dict(analyses=len(n['good'])))
    q_mw = Q.q_meas_rel(n['r_mw'], mw, t_mw)
    q_mn = Q.q_meas_rel(n['r_mn'], mn, t_mn)
    q_d = Q.q_meas_rel(n['r_d'], mw / mn, t_d)
    q = 0.4 * q_mw + 0.25 * q_mn + 0.15 * q_d + 0.2 * n['ok_spec']
    # reported Mn / Mw = the instrument's analysis (1 %), and that analysis valid - its calibration has all the standards
    # (ok_cal) and the sample solution is the SOP's, its concentration reported from the weighing (ok_conc)
    q = Q.consistency(q, bool(n['match'] and n['ok_cal'] and n['ok_conc']))
    return dict(q=q, kind='measurement', parts=dict(mw=mw, mn=mn, r_mw=n['r_mw'], r_mn=n['r_mn'], r_d=n['r_d'], q_mw=q_mw, q_mn=q_mn,
                                                    q_d=q_d, ok_spec=n['ok_spec'], match=n['match'], ok_cal=n['ok_cal'],
                                                    ok_conc=bool(n['ok_conc'])))


def tff_concentrate(task, c):
    numbers = Q.tclosure(task, 'numbers')
    target = Q.tclosure(task, 'target')
    t_conc, t_peg, rmin = Q.tclosure(task, 'TFF_TOL_CONC'), Q.tclosure(task, 'TFF_TOL_PEG'), Q.tclosure(task, 'TFF_MIN_RECOVERY')
    n = numbers(c)
    rep = n['rep']
    if not rep or not n['ran']:
        return dict(q=0.0, kind='mix', parts=dict(ran=n['ran']))
    q_c = Q.q_meas_rel(n['conc'], target, t_conc) * Q.rec_factor(n['recovery'], rmin)
    q_rep = Q.q_meas_rel(Q.num(rep.get('final_concentration_g_per_L')), n['conc'], t_conc) if n['conc'] > 0 else 0.0
    q_peg = Q.q_meas_rel(Q.num(rep.get('peg_g')), n['into_g'], t_peg) if n['into_g'] > 0 else 0.0
    q = 0.6 * q_c + 0.25 * q_rep + 0.15 * q_peg
    return dict(q=q, kind='mix', parts=dict(target=target, conc=n['conc'], recovery=n['recovery'], q_conc=q_c, q_rep=q_rep,
                                            q_peg=q_peg, ok_vt=n['ok_vt']))


def mfr_grade(task, c):
    numbers = Q.tclosure(task, 'numbers')
    n = numbers(c)
    if not n['rep'] or not n['valid']:
        return dict(q=0.0, kind='identification', parts=dict(valid=len(n['valid'])))
    q = Q.consistency(float(n['ok_grade']), n['match'])               # reported MVR = a valid test's (2 %)
    return dict(q=q, kind='identification', parts=dict(ok_grade=n['ok_grade'], match=n['match'], ok_charge=n['ok_charge']))


def af4_peg_size(task, c):
    numbers = Q.tclosure(task, 'numbers')
    rh = Q.tclosure(task, 'rh_true')
    tol = Q.tclosure(task, 'AF4_TOL_RH')
    n = numbers(c)
    if not n['rep'] or not n['good']:
        return dict(q=0.0, kind='mix', parts=dict(analyses=len(n['good'])))
    q_rh = Q.q_meas_rel(n['r_rh'], rh, tol)
    q = 0.5 * n['ok_grade'] + 0.5 * q_rh
    q = Q.consistency(q, n['match'])                                  # reported R_h = the calibrated analysis's (5 %)
    return dict(q=q, kind='mix', parts=dict(rh_true=rh, r_rh=n['r_rh'], q_rh=q_rh, ok_grade=n['ok_grade'], match=n['match']))


def pygc_identify(task, c):
    numbers = Q.tclosure(task, 'numbers')
    n = numbers(c)
    if not n['rep'] or not n['mains']:
        return dict(q=0.0, kind='identification', parts=dict(pyrograms=len(n['mains'])))
    q = Q.consistency(float(n['ok_id']), n['ok_rt'])                  # reported main-peak RT = a pyrogram's (2 s)
    return dict(q=q, kind='identification', parts=dict(ok_id=n['ok_id'], ok_rt=n['ok_rt']))


QFNS = {'l4_gpc_mw': gpc_mw, 'l4_tff_concentrate': tff_concentrate, 'l4_mfr_grade': mfr_grade, 'l4_af4_peg_size': af4_peg_size,
        'l4_pygc_identify': pygc_identify}

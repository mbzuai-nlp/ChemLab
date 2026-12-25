"""q adapters for labtasks/l4_microwave.py (Monowave 400).  Conventions as qfam/l4_form.py; prescribed reaction conditions
(temperature, stirring, charged amounts) violated -> x 0.5; the vial not made from the asked reagents -> 0."""
import qlib as Q


def _t(task, name):
    return Q.tclosure(task, name)


def mw_ester_target(task, c):
    n = _t(task, 'numbers')(c)
    target, band, tol = _t(task, 'target'), _t(task, 'ESTER_BAND'), _t(task, 'ESTER_TOL')
    lo, hi = target - tol, target + band + tol
    x = n['x_end']
    if x < lo:
        qx = Q.clip(x / lo)                       # conversion progress (start 0) up to the window
    elif x <= hi:
        qx = 1.0
    else:
        qx = Q.clip(1.0 - (x - hi) / (2.0 * tol))  # overshoot: 0 at 2 tolerances beyond the window
    cond = 1.0 if (n['temps_ok'] and n['ok_amt'] and n['ok_stir']) else 0.5
    q = qx * cond if n['made'] else 0.0
    q = Q.consistency(q, n['ok_pct'])
    return dict(q=q, kind='synthesis(conversion window)', parts=dict(x_end=x, lo=lo, hi=hi, q_conv=qx, made=n['made'], temps_ok=n['temps_ok'],
                                                                    ok_amt=n['ok_amt'], ok_stir=n['ok_stir'], ok_pct=n['ok_pct']))


def mw_solvent_limit(task, c):
    n = _t(task, 'numbers')(c)
    win, v_ml, solvent = _t(task, 'LIMIT_WINDOW_K'), _t(task, 'v_ml'), _t(task, 'solvent')
    gap = n['gap']
    qg = Q.q_meas(gap, win) if (n['best'] is not None and gap is not None and gap >= 0) else 0.0
    vial = n['w'].containers.get('g30_1')
    only = vial is not None and bool(vial.masses) and set(vial.masses) == {solvent}
    fill = (1.0 if n['ok_fill'] else Q.clip(1.0 - abs(n['liq'] - v_ml) / v_ml)) if only else 0.0
    cond = 1.0 if (n['ok_stir'] and not n['aborted']) else 0.5
    q = qg * fill * cond
    q = Q.consistency(q, n['ok_t'] and n['ok_p'] and n['ok_m'])
    return dict(q=q, kind='measurement(operating limit)', parts=dict(gap_K=gap, t_hold=n['t_hold'], t_star=n['t_star'], q_gap=qg, fill=fill,
                                                                    ok_stir=n['ok_stir'], aborted=len(n['aborted']), ok_t=n['ok_t'],
                                                                    ok_p=n['ok_p'], ok_m=n['ok_m']))


def mw_suzuki_is(task, c):
    n = _t(task, 'numbers')(c)
    target = _t(task, 'target')
    conv = n['conv_end']
    qx = Q.q_pur(conv / 100.0, 0.0, (target - 1.0) / 100.0)   # remaining bromobenzene on the log scale (as an impurity), pass at target-1
    cond = 1.0 if (n['temps_ok'] and n['ok_amt'] and n['ok_stir']) else 0.5
    q = qx * cond if n['made'] else 0.0
    q = Q.consistency(q, n['ok_pct'] and n['has_t0'])
    return dict(q=q, kind='synthesis(conversion)', parts=dict(conv_end=conv, target=target, q_conv=qx, made=n['made'], temps_ok=n['temps_ok'],
                                                             ok_amt=n['ok_amt'], ok_stir=n['ok_stir'], ok_pct=n['ok_pct'], has_t0=n['has_t0']))


QFNS = {'l4_mw_ester_target': mw_ester_target, 'l4_mw_solvent_limit': mw_solvent_limit, 'l4_mw_suzuki_is': mw_suzuki_is}

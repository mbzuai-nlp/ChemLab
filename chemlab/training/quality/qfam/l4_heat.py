"""q adapters for labtasks/l4_heat.py (calorimetry: RC1, ARC, TAM, SX20).  All five are multi-quantity measurements: q is a
weighted mean of per-quantity q_meas (each on the task's own tolerance, vs the world truth), a decision term where the task has one,
times consistency (the reported number must rest on the agent's own instrument result)."""
import math

import qlib as Q


def _f(v):
    return Q.num(v)


def _wmean(pairs):
    tw = sum(w for w, _ in pairs)
    return sum(w * Q.clip(v) for w, v in pairs) / tw if tw else 0.0


def rc1_anhydride_assay(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    _match = T('_match')
    w_tech, Q_TOL, DH_TOL, ASSAY_TOL, DH = T('w_tech'), T('Q_TOL'), T('DH_TOL'), T('ASSAY_TOL'), T('RC1_DH_J_MOL')
    rep = n['rep']
    if not rep:
        return dict(q=0.0, kind='measurement', parts=dict(rep=False))
    a, dh = _f(rep.get('assay_pct')), _f(rep.get('dH_kJ_mol'))
    q_a = Q.q_meas(None if a is None else a - w_tech * 100, ASSAY_TOL)
    q_dh = Q.q_meas_rel(dh, -DH / 1e3, DH_TOL)
    q_heat, bracketed = [], []
    for key, rk in (('ref', 'reference'), ('tech', 'technical')):
        d = n['doses'][key]
        q, ev = _match(n, key, rep.get(rk) if isinstance(rep.get(rk), dict) else {})
        q_heat.append(Q.q_meas_rel(q, d['q_true_kJ'], Q_TOL) if d['q_true_kJ'] else 0.0)
        bracketed.append(bool(ev) and n['weigh'][key])
    q = _wmean([(0.6, q_a), (0.2, q_dh), (0.2, sum(q_heat) / 2)])
    q = Q.consistency(q, all(bracketed))     # heats not from a bracketed evaluate of the dose, or no back-weighing -> half
    return dict(q=q, kind='measurement', parts=dict(q_assay=q_a, q_dH=q_dh, q_heat=q_heat, bracketed=bracketed,
                                                    assay=a, assay_true=w_tech * 100))


def arc_screening(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    res = T('_from_test')(n)
    tmr_true, safe_true = T('tmr_true'), T('safe_true')
    rep = n['rep']
    if not rep or not n['loads']:
        return dict(q=0.0, kind='mix', parts=dict(loads=len(n['loads'] or [])))
    tm = _f(rep.get('TMR_ad_h'))
    q_tmr = Q.q_meas(math.log(tm / tmr_true), math.log(1.5)) if tm and tm > 0 else 0.0     # factor 1.5 on a log scale
    dec = 1.0 if rep.get('hold_ok') is safe_true else 0.0
    g = _f(rep.get('sample_g'))
    q_g = Q.q_meas_rel(g, n['true_g'], 0.01) if n['weighed'] and n['true_g'] else 0.0
    q = _wmean([(0.4, q_tmr), (0.4, dec), (0.2, q_g)])
    q = Q.consistency(q, res is not None)     # onset not that of a completed HWS test the agent read -> half
    return dict(q=q, kind='mix', parts=dict(q_tmr=q_tmr, decision=dec, q_mass=q_g, from_test=res is not None, tmr=tm, tmr_true=tmr_true))


def tam_stability(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    k_true, w, K_TOL, W_TOL = T('k_true'), T('w'), T('K_TOL'), T('W_TOL')
    sg = T('_sample_g')(n)
    rep = n['rep']
    if not rep or not n['loads']:
        return dict(q=0.0, kind='measurement', parts=dict(loads=len(n['loads'] or [])))
    k, a, g = _f(rep.get('k_s_inv')), _f(rep.get('aibn_pct')), _f(rep.get('sample_g'))
    q_k = Q.q_meas_rel(k, k_true, K_TOL)
    q_a = Q.q_meas(None if a is None else a - w * 100, W_TOL)
    q_g = Q.q_meas_rel(g, sg, 0.01) if n['weighed'] and sg else 0.0
    q = _wmean([(0.4, q_k), (0.5, q_a), (0.1, q_g)])
    # the reported half-life (ln 2 / k, derived by arithmetic) off by more than the checker's K_TOL -> half
    hl, hl_true = _f(rep.get('half_life_h')), math.log(2) / k_true / 3600.0
    ok_hl = hl is not None and abs(hl - hl_true) <= K_TOL * hl_true
    q = Q.consistency(q, bool(n['records']) and ok_hl)  # no completed heat-flow record read -> half
    return dict(q=q, kind='measurement', parts=dict(q_k=q_k, q_aibn=q_a, q_mass=q_g, records=len(n['records']), aibn=a, aibn_true=w * 100,
                                                    ok_hl=ok_hl))


def sx20_vitamin_c(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    c_x_true, k2_true, C_TOL, K2_TOL = T('c_x_true'), T('k2_true'), T('SX_C_TOL'), T('SX_K2_TOL')
    rep = n['rep']
    shots = sum(bool([s for s in n['shots'] if s[2] == k]) for k in ('std', 'x')) / 2.0
    if not rep or shots == 0:
        return dict(q=0.0, kind='measurement', parts=dict(shots=shots))
    cx, k2 = _f(rep.get('c_sample_mM')), _f(rep.get('k2_L_mol_s'))
    q_c = Q.q_meas_rel(cx, c_x_true, C_TOL)
    q_k2 = Q.q_meas_rel(k2, k2_true, K2_TOL)
    fitted = all(_f(rep.get(rk)) is not None and any(abs(_f(rep.get(rk)) - f_) <= 0.005 * f_ for f_ in n['fits'])
                 for rk in ('k_std_s_inv', 'k_sample_s_inv'))
    q = _wmean([(0.75, q_c), (0.25, q_k2)]) * shots
    q = Q.consistency(q, fitted)              # rate constants not the agent's own kinetics.fit results -> half
    return dict(q=q, kind='measurement', parts=dict(q_c=q_c, q_k2=q_k2, shots=shots, fitted=fitted, c=cx, c_true=c_x_true))


def rc1_dosing_time(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    f, k_true, answer = T('f'), T('k_true'), T('answer')
    FEED_TOL, K_TOL, DT_TOL = T('FEED_TOL_PCT'), T('DOSE_K_TOL'), T('DOSE_DT_TOL')
    rep = n['rep']
    if not rep or n['dose'] is None:
        return dict(q=0.0, kind='mix', parts=dict(dose=n['dose'] is not None))
    q_feed = Q.q_meas(n['feed_pct'] - f * 100, FEED_TOL) if (n['weighed'] and n['feed_pct'] is not None) else 0.0
    k, dT = _f(rep.get('k_s_inv')), _f(rep.get('dT_ad_K'))
    q_k = Q.q_meas_rel(k, k_true, K_TOL)
    q_dT = Q.q_meas_rel(dT, n['dT_true'], DT_TOL) if n['dT_true'] else 0.0
    dec = 1.0 if rep.get('feed_time_min') == answer else 0.0
    q = _wmean([(0.2, q_feed), (0.15, q_k), (0.15, q_dT), (0.5, dec * q_feed)])   # the decision counts as far as the feed is the plant's
    if not n['evals']:
        q *= 0.5                                                                    # no bracketed evaluate of the dose
    fp = _f(rep.get('feed_pct'))
    q = Q.consistency(q, fp is not None and n['feed_pct'] is not None and abs(fp - n['feed_pct']) <= 0.3)
    return dict(q=q, kind='mix', parts=dict(q_feed=q_feed, q_k=q_k, q_dT=q_dT, decision=dec, evals=len(n['evals']),
                                            feed_pct=n['feed_pct'], answer=answer, got=rep.get('feed_time_min')))


QFNS = {'l4_rc1_anhydride_assay': rc1_anhydride_assay, 'l4_arc_screening': arc_screening, 'l4_tam_stability': tam_stability,
        'l4_sx20_vitamin_c': sx20_vitamin_c, 'l4_rc1_dosing_time': rc1_dosing_time}

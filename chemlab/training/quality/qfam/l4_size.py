"""q adapters for labtasks/l4_size.py."""
import qlib as Q


def _d50(task, c, n, runs):
    """reported d50 vs the powder's TRUE d50 (tol D50_REL_TOL relative); x0.5 unless it is (1 %) a PSA run's result; no run -> 0."""
    d = Q.num(n['rep'].get('d50_um'))
    if d is None or not runs:
        return 0.0, d, False
    tol = Q.tclosure(task, 'D50_REL_TOL')
    rt = Q.tclosure(task, 'REPORT_REL_TOL')
    cons = any(abs(d - r['result']['d50_m'] * 1e6) <= rt * d for r in runs)
    return Q.consistency(Q.q_meas_rel(d, n['truth'] * 1e6, tol), cons), d, cons


def size_stokes(task, c):
    """mix of three measurements, score() weights: 0.45 d50 (vs truth) + 0.35 velocity (vs the TURBISCAN record, 2 %%: no world
    truth) + 0.2 Stokes prediction (vs the formula on the reported d50, 3 %%) x q_d50."""
    n = Q.tclosure(task, 'numbers')(c)
    runs = [r for r, _ in n['runs']]
    qd, d, cons = _d50(task, c, n, runs)
    v = Q.num(n['rep'].get('measured_velocity_um_s'))
    vs = [r['result']['migration_velocity_m_s'] * 1e6 for r in n['tsr']]
    qv = max([Q.q_meas(v - x, 0.02 * abs(x) + 1e-3) for x in vs] or [0.0]) if v is not None else 0.0
    pred = Q.num(n['rep'].get('predicted_velocity_um_s'))
    qp = 0.0
    if pred is not None and d:
        sheet = Q.tclosure(task, 'sheet')
        want = -((sheet['density_g_cm3'] * 1000 - Q.tclosure(task, 'RHO_WATER_25C')) * Q.tclosure(task, 'G') * (d * 1e-6) ** 2
                 / (18 * Q.tclosure(task, 'MU_WATER_25C'))) * 1e6
        qp = Q.q_meas_rel(pred, want, 0.03)
    q = 0.45 * qd + 0.35 * qv + 0.2 * qp * qd
    return dict(q=q, kind='measurement', parts=dict(d50=d, truth_um=n['truth'] * 1e6, q_d50=qd, d50_cons=cons, q_v=qv, q_pred=qp))


def size_bet(task, c):
    """mix: 0.3 entered mass right (procedure, 0/1) + 0.4 q_bet + 0.3 verdict x q_bet; q_bet = reported BET vs the lot's TRUE surface
    (BET_REL_TOL), x0.5 unless within 1 %% of a run whose entered mass was right."""
    n = Q.tclosure(task, 'numbers')(c)
    true_bet = Q.tclosure(task, 'true_bet')
    bet = Q.num(n['rep'].get('bet_m2_g'))
    if bet is None or not n['good']:
        qb, cons = 0.0, False
    else:
        cons = any(r['mass_ok'] and abs(bet - r['bet']) <= 0.01 * bet for r in n['good'])
        qb = Q.consistency(Q.q_meas_rel(bet, true_bet, Q.tclosure(task, 'BET_REL_TOL')), cons)
    q = 0.3 * bool(n['ok_mass']) + 0.4 * qb + 0.3 * bool(n['ok_spec']) * qb
    return dict(q=q, kind='mix', parts=dict(bet=bet, truth=true_bet, q_bet=qb, cons=cons, ok_mass=n['ok_mass'], ok_spec=n['ok_spec']))


def dls_sol(task, c):
    """measurement: 0.6 q_z + 0.3 q_conc + 0.1 capped x (q_z or q_conc > 0).  q_z = best over runs of the sol: reported z vs that run's
    TRUE z (sol_truth_z at its angle, 5 %%), x0.5 unless within 1 %% of the run's own z.  q_conc vs the registered true concentration (3 %%)."""
    n = Q.tclosure(task, 'numbers')(c)
    z = Q.num(n['rep'].get('z_average_nm'))
    cc = Q.num(n['rep'].get('concentration_mg_per_g'))
    qz = max([Q.consistency(Q.q_meas_rel(z, r['truth_z'] * 1e9, 0.05), abs(z - r['z'] * 1e9) <= 0.01 * z) for r in n['runs']]
             or [0.0]) if z is not None else 0.0
    qc = max([Q.q_meas_rel(cc, r['conc_mg_g'], 0.03) for r in n['runs']] or [0.0]) if cc is not None else 0.0
    q = 0.6 * qz + 0.3 * qc + 0.1 * (bool(n['capped']) and (qz > 0 or qc > 0))
    return dict(q=q, kind='measurement', parts=dict(z=z, q_z=qz, conc=cc, q_conc=qc, capped=n['capped'], n_runs=len(n['runs'])))


def salt_storage(task, c):
    """mix: 0.5 q_d50 (dry PSA run vs the lot's TRUE d50) + 0.5 q_drh.  q_drh = 1 - err/0.06 with err = distance of the true DRH outside
    [drh_below, drh_above] + excess width over 0.03; x0.5 unless both bounds are humidity steps of a DVS run on the salt; no DVS run -> 0."""
    n = Q.tclosure(task, 'numbers')(c)
    runs = [r for r, _ in n['runs']]
    qd, d, cons = _d50(task, c, n, runs)
    drh = Q.tclosure(task, 'drh')
    lo, hi = Q.num(n['rep'].get('drh_below')), Q.num(n['rep'].get('drh_above'))
    qh = 0.0
    if lo is not None and hi is not None and n['dvs']:
        a, b = min(lo, hi), max(lo, hi)
        err = max(0.0, a - drh) + max(0.0, drh - b) + max(0.0, (b - a) - 0.03)
        if a >= drh:                    # the checker wants lo < drh (strict)
            err = max(err, 1e-9)
        qh = Q.clip(1.0 - err / 0.06) if err > 0 else 1.0
        stp = set(n['steps'])
        qh = Q.consistency(qh, round(lo, 4) in stp and round(hi, 4) in stp)
    q = 0.5 * qd + 0.5 * qh
    return dict(q=q, kind='measurement', parts=dict(d50=d, truth_um=n['truth'] * 1e6, q_d50=qd, d50_cons=cons, drh=drh, lo=lo, hi=hi, q_drh=qh))


QFNS = {'l4_size_stokes': size_stokes, 'l4_size_bet': size_bet, 'l4_dls_sol': dls_sol, 'l4_salt_storage': salt_storage}

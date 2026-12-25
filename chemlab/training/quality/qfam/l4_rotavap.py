"""q adapters for labtasks/l4_rotavap.py (concentrate, recover_solvent, gentle)."""
import qlib as Q


def _x(prod_kg, solv_kg):
    t = prod_kg + solv_kg
    return prod_kg / t if t > 0 else None


def concentrate(task, c):
    """mix: isolation by evaporation (log-solvent progress x recovery of product) x (0.6 + 0.2 meas + 0.2 solvent recovery)."""
    n = Q.tclosure(task, 'numbers')(c)
    prod_g = Q.tclosure(task, 'prod_g')
    solvent_kg = Q.tclosure(task, 'solvent_kg')
    fid = Q.tclosure(task, 'fid')
    rec_min = Q.tclosure(task, 'RECOVERY_MIN')
    tol_g = Q.tclosure(task, 'REPORT_TOL_G')
    p0 = prod_g * 1e-3
    x0 = _x(p0, solvent_kg)
    xt = 1.0 / 1.005                                  # solvent <= 0.5 % of the product
    x = _x(n['prod_now'], n['left'])
    qp = Q.q_pur(x, x0, xt)
    rf = Q.rec_factor(n['prod_now'], 0.98 * p0)
    k = c.lab.backend.world.containers[fid]
    truth_g = k.contents_kg() * 1e3                   # true residue in the flask
    # the label gives the tare to 0.01 g only: the tolerance vs truth is the reading tolerance plus half that step
    qm = Q.q_meas(None if n['res'] is None else n['res'] - truth_g, tol_g + 0.005)
    rs = Q.rec_factor(n['recovered'], rec_min * solvent_kg)
    q = qp * rf * (0.6 + 0.2 * qm + 0.2 * rs)
    # the reported residue must also be shown to constant mass (the method gate, as score's 0.4 * (ok_rep and const))
    q = Q.consistency(q, bool(n['ok_rep'] and n['const']) if n['res'] is not None else None)
    return dict(q=q, kind='mix', parts=dict(x0=x0, x=x, xt=xt, q_pur=qp, rec=rf, q_meas=qm, truth_g=truth_g, res=n['res'],
                                             solv_rec=rs, ok_rep=n['ok_rep'], const=bool(n['const'])))


def recover(task, c):
    """mix: 0.5 x solvent recovery (clean) + 0.5 x volume measurement (only when >= 10 % distilled), x0.5 if not weighed."""
    n = Q.tclosure(task, 'numbers')(c)
    solvent_kg = Q.tclosure(task, 'solvent_kg')
    rec_min = Q.tclosure(task, 'RECOVERY_MIN')
    rf = Q.rec_factor(n['got'], rec_min * solvent_kg) * (1.0 if n['clean'] else 0.5)
    tol = max(0.015 * n['truth_ml'], 0.3)
    qm = Q.q_meas(None if n['v'] is None else n['v'] - n['truth_ml'], tol) if n['got'] >= 0.10 * solvent_kg else 0.0
    q = 0.5 * rf + 0.5 * qm
    q = Q.consistency(q, n['weighed'] if n['v'] is not None else None)
    return dict(q=q, kind='mix', parts=dict(rec=rf, q_meas=qm, v=n['v'], truth_ml=n['truth_ml'], clean=n['clean'], weighed=n['weighed']))


def gentle(task, c):
    """procedure+isolation: bath limit is a veto; 0.4 evaporation progress + 0.3 delta-20 + 0.3 reported conditions."""
    n = Q.tclosure(task, 'numbers')(c)
    prod_g = Q.tclosure(task, 'prod_g')
    solvent_kg = Q.tclosure(task, 'solvent_kg')
    sid = Q.tclosure(task, 'sid')
    prod = Q.tclosure(task, 'prod')
    fid = Q.tclosure(task, 'fid')
    delta_k = Q.tclosure(task, 'DELTA_K')
    dtol = Q.tclosure(task, 'DELTA_TOL_K')
    RV = Q.tclosure(task, 'RV')
    stays = Q.tclosure(task, 'stays')
    w = c.lab.backend.world
    k = n['k']
    p0 = prod_g * 1e-3
    x0 = _x(p0, solvent_kg)
    x = _x(k.mass(prod), k.mass(sid))
    qp = Q.q_pur(x, x0, 1.0 / 1.005) * Q.rec_factor(k.mass(prod), 0.98 * p0)
    on_rv = bool(stays(w, fid, RV + ':flask'))
    bm, tb, pmin = n['bath_max'], n['tb_run'], n['pmin']
    qd = Q.q_meas(tb - (bm - delta_k), dtol) if (tb is not None and bm) else 0.0
    rep = n['rep']
    bc, pm, vc = (Q.num(rep.get(x_)) for x_ in ('bath_C', 'pressure_mbar', 'vapour_C'))
    qr = [Q.q_meas(bc + 273.15 - bm, 1.0) if (bc is not None and bm is not None) else 0.0,
          Q.q_meas(pm * 100.0 - pmin, max(0.03 * pmin, 200.0)) if (pm is not None and pmin) else 0.0,
          Q.q_meas(vc + 273.15 - tb, 2.0) if (vc is not None and tb is not None) else 0.0]
    qrep = sum(qr) / 3.0
    q = (1.0 if n['ok_bath'] else 0.0) * (1.0 if on_rv else 0.0) * (0.4 * qp + 0.3 * qd + 0.3 * qrep)
    return dict(q=q, kind='procedure', parts=dict(ok_bath=n['ok_bath'], on_rv=on_rv, q_evap=qp, q_delta=qd, q_rep=qrep, x=x, x0=x0))


QFNS = {'l4_rotavap_concentrate': concentrate, 'l4_rotavap_recover': recover, 'l4_rotavap_gentle': gentle}

"""q adapters for labtasks/l4_liquid.py (measurement / identification families)."""
import qlib as Q


def liquid_identity(task, c):
    numbers = Q.tclosure(task, 'numbers')
    n = numbers(c)
    if not n['rep']:
        return dict(q=0.0, kind='identification', parts={})
    meas = 0.5 * bool(n['dm']) + 0.5 * bool(n['ab'])                 # identity counts only as far as the unknown was measured
    q = float(n['ok_id']) * meas
    q = Q.consistency(q, n['ok_rho'] and n['ok_nd'])
    return dict(q=q, kind='identification', parts=dict(ok_id=n['ok_id'], dma=bool(n['dm']), abbemat=bool(n['ab']),
                                                       ok_rho=n['ok_rho'], ok_nd=n['ok_nd']))


def kf_water(task, c):
    lot_numbers = Q.tclosure(task, 'lot_numbers')
    lots = Q.tclosure(task, 'lots')
    rtol, atol = Q.tclosure(task, 'KF_REL_TOL'), Q.tclosure(task, 'KF_ABS_TOL_PCT')
    per = {}
    for k in lots:
        n = lot_numbers(c, k)
        b = n['best']
        tit = bool(b.get('titrated'))
        pct = Q.num(n['rep'].get('water_percent'))
        tp = b.get('truth_pct')
        q_pct = Q.q_meas(None if pct is None or tp is None else pct - tp, max(rtol * (tp or 0.0), atol))
        q_pct = Q.consistency(q_pct, bool(b.get('ok_g')))            # sample_g vs the syringe's loss on the XPR and the injected mass
        per[k] = dict(q=(0.7 * q_pct + 0.3 * n['ok_spec']) if tit else 0.0, q_pct=q_pct, truth_pct=tp, rep_pct=pct,
                      ok_spec=n['ok_spec'], titrated=tit)
    q = sum(v['q'] for v in per.values()) / len(per)
    return dict(q=q, kind='measurement', parts=dict(per_lot=per))


def acid_assay_ph(task, c):
    numbers = Q.tclosure(task, 'numbers')
    pct = Q.tclosure(task, 'pct')
    tol = Q.tclosure(task, 'ACID_REL_TOL')
    n = numbers(c)
    titrated = any(d['ph_reads'] > 0 and d['naoh_additions'] > 0 for d in n['detail'].values())
    p = Q.num(n['rep'].get('acetic_acid_percent'))
    q = Q.q_meas_rel(p, pct, tol) if titrated else 0.0
    q = Q.consistency(q, n['ok_g'])                                   # sample_g vs the beaker's balance readings
    return dict(q=q, kind='measurement', parts=dict(truth=pct, reported=p, titrated=titrated, ok_g=n['ok_g'], ok_curve=n['ok_curve']))


def uv_assay(task, c):
    numbers = Q.tclosure(task, 'numbers')
    mgkg = Q.tclosure(task, 'mgkg')
    tol = Q.tclosure(task, 'UV_REL_TOL')
    n = numbers(c)
    u = Q.num(n['rep'].get('unknown_mg_per_kg'))
    q = Q.q_meas_rel(u, mgkg, tol) if n['ok_unk'] else 0.0
    q = Q.consistency(q, n['ok_cs'] and n['ok_cal'])                  # the calibration stock reported as weighed, >= 3 standards read
    return dict(q=q, kind='measurement', parts=dict(truth=mgkg, reported=u, ok_unk=n['ok_unk'], ok_cs=n['ok_cs'], ok_cal=n['ok_cal']))


def sucrose_assay(task, c):
    numbers = Q.tclosure(task, 'numbers')
    pur = Q.tclosure(task, 'pur')
    tol = Q.tclosure(task, 'SUC_ABS_TOL')
    n = numbers(c)
    p = Q.num(n['rep'].get('sucrose_percent'))
    measured = n['pol'] > 0 and n['dm'] > 0
    q = Q.q_meas(None if p is None else p - pur, tol) if measured else 0.0
    q = Q.consistency(q, n['ok_rho'] and n['ok_rot'])                 # reported density / rotation = the DMA / P-4200 readings
    return dict(q=q, kind='measurement', parts=dict(truth=pur, reported=p, measured=measured, ok_rho=n['ok_rho'], ok_rot=n['ok_rot']))


QFNS = {'l4_liquid_identity': liquid_identity, 'l4_kf_water': kf_water, 'l4_acid_assay_ph': acid_assay_ph,
        'l4_uv_assay': uv_assay, 'l4_sucrose_assay': sucrose_assay}

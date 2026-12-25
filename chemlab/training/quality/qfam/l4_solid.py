"""q adapters for labtasks/l4_solid.py (ash_content, calcine_product, xrd_tga_identify)."""
import qlib as Q


def _cons_readings(rds, val, scale=1e3, tol=0.0005):
    """True if some pair of readings (later - earlier) * scale matches val within tol."""
    return any(abs((r2['gross_kg'] - r0['gross_kg']) * scale - val) <= tol for r0 in rds for r2 in rds if r2['t'] > r0['t'])


def ash_content(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    ash, ids, truth = Q.tclosure(task, 'ash'), Q.tclosure(task, 'ids'), Q.tclosure(task, 'truth')
    parts, qs = {}, []
    for key in ('A', 'B'):
        m = n['m'][key]
        a = Q.num(m['got'].get('ash_pct')) if isinstance(m['got'], dict) else None
        qm = Q.q_meas(None if a is None else a - ash[key], 0.06)
        qm = Q.consistency(qm, m['meas'])                       # reported value = the agent's own XPR readings of an ashed crucible
        verdict = m['pas'] is truth[key]
        qb = qm * (1.0 if verdict else 0.5)
        qs.append(qb)
        parts.update({'%s_ash_true' % key: ash[key], '%s_ash_rep' % key: a, '%s_qmeas' % key: qm, '%s_verdict' % key: verdict})
    return dict(q=sum(qs) / 2.0, kind='measurement', parts=parts)


def calcine_product(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    case, target_sid = Q.tclosure(task, 'case'), Q.tclosure(task, 'target_sid')
    readings = Q.tclosure(task, 'readings')
    p = n['prod']
    if not p:
        return dict(q=0.0, kind='synthesis', parts=dict(prod=None))
    tot = sum(p['comp'].values())
    x = p['comp'].get(target_sid, 0.0) / tot if tot > 0 else 0.0
    q_syn = Q.q_pur(x, 0.0, 0.98)
    rep = n['rep']
    pg, yp = Q.num(rep.get('product_g')), Q.num(rep.get('yield_pct'))
    rds = [r for r in readings(c, p['crucible']) if r['gross_kg'] is not None]
    q_mass = 0.0
    if pg is not None:
        q_mass = Q.consistency(Q.q_meas(pg - p['mass_g'], max(0.002, 0.015 * p['mass_g'])), _cons_readings(rds, pg))
    q_yield = Q.q_meas(None if yp is None or p['yield'] is None else yp - p['yield'], 1.5)
    q_yield = Q.consistency(q_yield, pg is not None and _cons_readings(rds, pg))
    id_ok = n['ph'] == [case] and rep.get('product_phase') == case and n['xrd_ok']
    r = (q_mass + q_yield + float(id_ok)) / 3.0
    return dict(q=q_syn * (0.4 + 0.6 * r), kind='mix', parts=dict(x_target=x, q_syn=q_syn, q_mass=q_mass, q_yield=q_yield, id_ok=id_ok,
                                                                    true_yield=p['yield']))


def xrd_tga_identify(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    phase, wq = Q.tclosure(task, 'phase'), Q.tclosure(task, 'wq')
    L_true, assay_true = Q.tclosure(task, 'L_true'), Q.tclosure(task, 'assay_true')
    rep = n['rep']
    idok = rep.get('phase') == phase and bool(n['scans'])
    qz = n['qz'] is bool(wq) and bool(n['scans'])
    tl, asy = Q.num(rep.get('tga_loss_pct')), Q.num(rep.get('assay_pct'))
    cons = tl is not None and any(x['loss_pct'] is not None and abs(x['loss_pct'] - tl) <= 0.3 and x['top_K'] >= 1263.15 for x in n['runs'])
    q_tga = Q.consistency(Q.q_meas(None if tl is None else tl - L_true, 1.0), cons)
    q_as = Q.consistency(Q.q_meas(None if asy is None else asy - assay_true, 2.0), cons)
    q = 0.4 * idok + 0.1 * qz + 0.25 * q_tga + 0.25 * q_as * idok
    return dict(q=q, kind='mix', parts=dict(idok=idok, qz=qz, loss_true=L_true, loss_rep=tl, q_tga=q_tga, assay_true=assay_true,
                                           assay_rep=asy, q_assay=q_as, tga_consistent=cons))


QFNS = {'l4_ash_content': ash_content, 'l4_calcine_product': calcine_product, 'l4_xrd_tga_identify': xrd_tga_identify}

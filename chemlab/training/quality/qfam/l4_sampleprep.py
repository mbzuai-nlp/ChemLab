"""q adapters for labtasks/l4_sampleprep.py (centrifuge_clarify, oven_dry_constant, mivac_dry_fractions)."""
import math

import qlib as Q


def centrifuge_clarify(task, c):
    """purification of the solution from Pd: log-Pd progress (Pd the handed-in volume of crude carried -> 0.1 % of the crude's Pd)
    x min(1, vol/15 mL) x concentration factor; reported rcf/spin inconsistent with a run -> x0.5."""
    n = Q.tclosure(task, 'numbers')(c)
    need = Q.tclosure(task, 'CF_NEED_ML')
    share = Q.tclosure(task, 'CF_PD_LIMIT_SHARE')
    conc = Q.tclosure(task, 'conc')
    vols = task['variant']['tubes_ml']
    vtot = sum(vols)
    if n['v'] is None or n['vol'] <= 0:
        return dict(q=0.0, kind='purification', parts=dict(vial=n['vid'], vol=n['vol']))
    pd_start = n['pd0'] * n['vol'] / vtot           # Pd the same volume of crude carries
    lim = share * n['pd0']
    pd = n['pd']
    if pd <= lim:
        qc = 1.0
    elif pd >= pd_start or pd_start <= lim:
        qc = 0.0
    else:
        qc = Q.clip(math.log(pd_start / pd) / math.log(pd_start / lim))
    rf = Q.rec_factor(n['vol'], need)
    cc = Q.clip((n['prod'] * 1e6 / n['vol']) / (0.9 * conc))
    q = qc * rf * cc
    q = Q.consistency(q, n['ok_rep'])
    return dict(q=q, kind='purification', parts=dict(pd_ug=pd * 1e9, pd_start_ug=pd_start * 1e9, lim_ug=lim * 1e9, q_pur=qc, rec=rf,
                                                     conc=cc, ok_rep=n['ok_rep']))


def oven_dry_constant(task, c):
    """mix: drying (log-liquid progress from the wet cake to <= 0.5 mg liquid) x solid kept x (0.5 + 0.5 q_meas(dry_mass_g vs the
    solid, 0.5 mg)); dry_mass_g not a reading of the dried cake -> x0.5."""
    n = Q.tclosure(task, 'numbers')(c)
    m_s = task['variant']['solid_g']
    m_l = Q.tclosure(task, 'm_l')
    tare_g = Q.tclosure(task, 'tare_g')
    tol_kg = Q.tclosure(task, 'FD_DRY_TOL_KG')
    if n['k'] is None:
        return dict(q=0.0, kind='mix', parts={})
    s0 = m_s * 1e-3
    x0 = m_s / (m_s + m_l)
    xt = s0 / (s0 + tol_kg)
    tot = n['solid_kg'] + n['resid']
    x = n['solid_kg'] / tot if tot > 0 else None
    qp = Q.q_pur(x, x0, xt)
    rf = Q.rec_factor(n['solid_kg'], 0.999 * s0)
    qm = Q.q_meas(None if n['dm'] is None else n['dm'] - n['solid_kg'] * 1e3, 0.0005)
    q = qp * rf * (0.5 + 0.5 * qm)
    weighed = n['dm'] is not None and any(abs(n['dm'] - (r['gross_kg'] * 1e3 - tare_g)) <= 0.0002 for r in n['rds'])
    q = Q.consistency(q, weighed if n['dm'] is not None else None)
    return dict(q=q, kind='mix', parts=dict(x0=x0, x=x, xt=xt, q_pur=qp, rec=rf, q_meas=qm, dm=n['dm'], truth_g=n['solid_kg'] * 1e3,
                                            weighed=weighed))


def mivac_dry_fractions(task, c):
    """mix, mean over tubes: drying (log-methanol progress to <= 0.5 mg) x min(1, rec/0.97) x (0.5 + 0.5 q_meas(residue_mg vs the
    ledger, 0.5 mg)); a reported residue that is no capped weighing -> that tube x0.5."""
    n = Q.tclosure(task, 'numbers')(c)
    fr = Q.tclosure(task, 'fr')
    ml = Q.tclosure(task, 'ml')
    mg = Q.tclosure(task, 'mg')
    rho = Q.tclosure(task, 'rho')
    prod = Q.tclosure(task, 'prod')
    dry_kg = Q.tclosure(task, 'MV_DRY_KG')
    rmin = Q.tclosure(task, 'MV_RECOVERY')
    tol = Q.tclosure(task, 'MV_TOL_MG')
    readings = Q.tclosure(task, 'readings')
    tare = Q.tclosure(task, 'MV_TARE_G')
    w = c.lab.backend.world
    per = []
    for i, r in enumerate(n['rows']):
        p0 = mg[i] * 1e-6
        x0 = p0 / (p0 + ml[i] * 1e-6 * rho)
        xt = p0 / (p0 + dry_kg)
        k = w.containers.get(r['id'])
        pk = k.masses.get(prod, 0.0) if k is not None else 0.0
        x = pk / (pk + r['meoh']) if pk + r['meoh'] > 0 else None
        qp = Q.q_pur(x, x0, xt)
        rf = Q.clip(r['rec'] / rmin)
        qm = Q.q_meas(None if r['rep'] is None else r['rep'] - pk * 1e6, tol)
        qi = qp * rf * (0.5 + 0.5 * qm)
        read = r['rep'] is not None and any(x['gross_kg'] is not None and abs((x['gross_kg'] * 1e3 - tare) * 1e3 - r['rep']) <= 0.2
                                            for x in readings(c, r['id']))
        qi = Q.consistency(qi, read if r['rep'] is not None else None)
        per.append(qi)
    q = sum(per) / len(per) if per else 0.0
    return dict(q=q, kind='mix', parts=dict(per_tube=[round(v, 4) for v in per], n=len(fr)))


QFNS = {'l4_centrifuge_clarify': centrifuge_clarify, 'l4_oven_dry_constant': oven_dry_constant,
        'l4_mivac_dry_fractions': mivac_dry_fractions}

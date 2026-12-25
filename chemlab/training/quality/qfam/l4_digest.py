"""q adapters for labtasks/l4_digest.py: all five are 'weigh, digest, measure' tasks -> measurement of the reported content vs the
weighed portion's ledger truth (task's own tolerance) x consistency, plus a small sample-mass term."""
import qlib as Q


def _sample_q(task, c, g, best, key):
    readings = Q.tclosure(task, 'readings')
    if g is None or best.get('sample_g') is None:
        return 0.0
    nrd = len([r for r in readings(c, best[key]) if r['gross_kg'] is not None]) if best.get(key) else 0
    return Q.consistency(Q.q_meas(g - best['sample_g'], 0.002), nrd >= 2)


def acid_insoluble(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    b = n['best']
    tp = b.get('truth_pct')
    tol = max(Q.tclosure(task, 'INS_REL_TOL') * tp, Q.tclosure(task, 'INS_ABS_TOL_PCT')) if tp is not None else None
    qm = Q.q_meas(None if n['pct'] is None or tp is None else n['pct'] - tp, tol)
    qm = Q.consistency(qm, b.get('n_readings', 0) >= 2 and b.get('n_after', 0) >= 1)
    qs = _sample_q(task, c, n['sg'], b, 'tube')
    return dict(q=0.85 * qm + 0.15 * qs, kind='measurement', parts=dict(truth_pct=tp, rep_pct=n['pct'], tol=tol, q_main=qm, q_sample=qs))


def uv_organic_sulfur(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    s_org, so4 = Q.tclosure(task, 's_org'), Q.tclosure(task, 'so4')
    tol = max(Q.tclosure(task, 'UVS_REL_TOL') * s_org, Q.tclosure(task, 'UVS_ABS_TOL'))
    org, before = Q.num(n['rep'].get('organic_sulfur_mg_l')), Q.num(n['rep'].get('sulfate_before_mg_l'))
    qo = Q.consistency(Q.q_meas(None if org is None else org - s_org, tol), n['n_before'] >= 1 and n['n_after'] >= 1)
    qb = Q.consistency(Q.q_meas(None if before is None else before - so4, Q.tclosure(task, 'UVS_SO4_REL_TOL') * so4), n['n_before'] >= 1)
    if not (n['n_before'] or n['n_after']):
        qo = qb = 0.0                                            # no IC injection of the sample: a guess
    return dict(q=0.75 * qo + 0.25 * qb, kind='measurement', parts=dict(s_org=s_org, org_rep=org, q_org=qo, so4=so4, so4_rep=before, q_so4=qb))


def mw_sulfur_ic(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    b = n['best']
    tp = b.get('truth_pct')
    tol = Q.tclosure(task, 'MWS_REL_TOL') * tp if tp else None
    qm = Q.consistency(Q.q_meas(None if n['pct'] is None or tp is None else n['pct'] - tp, tol), n['n_inj'] >= 1)
    qs = _sample_q(task, c, n['g'], b, 'vial')
    return dict(q=0.85 * qm + 0.15 * qs, kind='measurement', parts=dict(truth_pct=tp, rep_pct=n['pct'], q_main=qm, q_sample=qs))


def hydrolysis_fat(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    readings = Q.tclosure(task, 'readings')
    b = n['best']
    tp = b.get('truth_pct')
    tol = Q.tclosure(task, 'HXF_REL_TOL') * tp if tp else None
    n_rd = len([r for r in readings(c, n['tube']) if r['gross_kg'] is not None]) if n['tube'] else 0
    qm = Q.consistency(Q.q_meas(None if n['pct'] is None or tp is None else n['pct'] - tp, tol), n_rd >= 2)
    g = Q.num(n['rep'].get('sample_g'))
    qs = Q.q_meas(None if g is None or b.get('sample_g') is None else g - b['sample_g'], 0.002)
    return dict(q=0.85 * qm + 0.15 * qs, kind='measurement', parts=dict(truth_pct=tp, rep_pct=n['pct'], q_main=qm, q_sample=qs, n_rd=n_rd))


def pd_residue(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    b = n['best']
    tv = b.get('truth')
    tol = Q.tclosure(task, 'PD_REL_TOL') * tv if tv else None
    qm = Q.consistency(Q.q_meas(None if n['v'] is None or tv is None else n['v'] - tv, tol), n['n_quant'] >= 1)
    qs = _sample_q(task, c, Q.num(n['rep'].get('sample_g')), b, 'vial')
    return dict(q=0.85 * qm + 0.15 * qs, kind='measurement', parts=dict(truth=tv, rep=n['v'], q_main=qm, q_sample=qs, n_quant=n['n_quant']))


QFNS = {'l4_acid_insoluble': acid_insoluble, 'l4_uv_organic_sulfur': uv_organic_sulfur, 'l4_mw_sulfur_ic': mw_sulfur_ic,
        'l4_hydrolysis_fat': hydrolysis_fat, 'l4_pd_residue': pd_residue}

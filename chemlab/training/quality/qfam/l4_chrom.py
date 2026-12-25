"""q adapters for labtasks/l4_chrom.py (all 9 templates).  Each grades the objects the task's own numbers() grades (pulled via
qlib.tclosure); the reported value is compared with the truth at the checker's own tolerance; the prescribed calibration /
method (the checker's gate) acts as the consistency factor (x0.5 when missing)."""
import qlib as Q
from chemlab.labtasks import l4_chrom as M


def _n(task, c):
    return Q.tclosure(task, 'numbers')(c)


def _v(task, name):
    return Q.tclosure(task, name)


def _none(kind, why):
    return dict(q=0.0, kind=kind, parts=dict(gate=why))


def hplc_caffeine_assay(task, c):
    n = _n(task, c)
    if not n['rep'] or not n['n_unk']:
        return _none('measurement', 'no report / no run of the unknown')
    mgkg = _v(task, 'mgkg')
    u = Q.num(n['rep'].get('unknown_mg_per_kg'))
    qm = Q.q_meas_rel(u, mgkg, M.CAF_REL_TOL) if n['ok_unk'] else 0.0
    q = Q.consistency(qm, n['ok_cal'])
    return dict(q=q, kind='measurement', parts=dict(rep=u, truth=mgkg, q_meas=qm, ok_unk=n['ok_unk'], ok_cal=n['ok_cal'], ok_cs=n['ok_cs']))


def ic_water_anions(task, c):
    from chemlab.world.bridges_chromatography import ic_retention
    n = _n(task, c)
    if not n['rep'] or not n['n_smp']:
        return _none('measurement', 'no report / no run of the sample')
    truth, smp = _v(task, 'truth'), _v(task, 'smp')
    w = c.lab.backend.world
    runs = [r for r in M.ic_runs(w) if r.get('container') and M.C.derived_from(w, r['container'], smp, before=r['t'])]
    ions = {'chloride': 'cl_anion1', 'nitrate': 'no3_anion1', 'sulfate': 'so4_2_anion2'}

    def eluted(r, ion):
        m = r.get('method') or {}
        rv = ic_retention(ion, M._f(m.get('eluent_mol_m3')) or 10.0)
        flow = M._f(m.get('flow_m3_s')) or 1.6667e-8
        return rv is not None and (M._f(r.get('elapsed_s')) or 0.0) >= rv[0] / flow * (1 + 4 * rv[1])
    per = {}
    for a, t in truth.items():
        seen = any(eluted(r, ions[a]) for r in runs)
        per[a] = Q.q_meas_rel(Q.num(n['rep'].get('%s_mg_l' % a)), t, M.IC_REL_TOL) if seen else 0.0
    qm = sum(per.values()) / len(per)
    q = Q.consistency(qm, n['cal'])
    return dict(q=q, kind='measurement', parts=dict(cal=n['cal'], **{'q_' + a: v for a, v in per.items()}))


def hs_residual_solvent(task, c):
    n = _n(task, c)
    if not n['rep'] or not n['n_s']:
        return _none('mix', 'no report / no sample injection')
    ppm = _v(task, 'ppm')
    v = Q.num(n['rep'].get('solvent_ppm'))
    q_ppm = Q.q_meas_rel(v, ppm, M.RS_REL_TOL) if n['n_t'] else 0.0
    q = Q.consistency((0.6 * q_ppm + 0.3 * bool(n['ok_dec'])) / 0.9, n['ok_method'])
    return dict(q=q, kind='mix', parts=dict(rep=v, truth=ppm, q_ppm=q_ppm, ok_dec=n['ok_dec'], ok_method=n['ok_method']))


def hplc_hydrolysis_kinetics(task, c):
    n = _n(task, c)
    if not n['rep'] or not n['n']:
        return _none('measurement', 'no report / no aliquot measured')
    k = Q.num(n['rep'].get('k_per_s'))
    qm = Q.q_meas_rel(k, n['k_true'], M.KIN_REL_TOL) if n['k_true'] and n['k_true'] > 0 else 0.0
    cover = min(1.0, n['n'] / 4.0)
    # the reported half-life (derived from k by arithmetic) wrong -> half, like an unbacked reported value
    q = Q.consistency(qm * cover, n['held'] and n['ok_T'] and n['ok_hl'])
    return dict(q=q, kind='measurement', parts=dict(k=k, k_true=n['k_true'], q_meas=qm, n_aliquots=n['n'], held=n['held'],
                                                    ok_T=n['ok_T'], t_eff=n['t_eff'], ok_hl=n['ok_hl']))


def ce_benzoate_addition(task, c):
    n = _n(task, c)
    if not n['rep'] or not (n['n_unsp'] or n['n_sp']):
        return _none('mix', 'no report / no CE run of the drink')
    mg_l = _v(task, 'mg_l')
    rep = n['rep']
    q_v = Q.q_meas_rel(Q.num(rep.get('benzoic_acid_mg_l')), mg_l, M.CE_REL_TOL)
    q_kg = Q.q_meas_rel(Q.num(rep.get('benzoic_acid_mg_kg')), n['truth_kg'], M.CE_REL_TOL) if n['n_dma'] and n['truth_kg'] else 0.0
    dec = bool(n['ok_dec'] and n['n_unsp'] >= 1)
    q = Q.consistency((0.5 * q_v + 0.2 * q_kg + 0.2 * dec) / 0.9, n['n_sp'] >= 2 and n['n_unsp'] >= 1)
    return dict(q=q, kind='mix', parts=dict(rep=rep.get('benzoic_acid_mg_l'), truth=mg_l, q_v=q_v, q_kg=q_kg, dec=dec,
                                            n_unsp=n['n_unsp'], n_sp=n['n_sp']))


def ims_ethyl_acetate(task, c):
    n = _n(task, c)
    if not n['rep'] or not n['n_w']:
        return _none('measurement', 'no report / no run of the wine')
    mg_l = _v(task, 'mg_l')
    v = Q.num(n['rep'].get('ethyl_acetate_mg_l'))
    qm = Q.q_meas_rel(v, mg_l, M.IMS_REL_TOL)
    q = Q.consistency(qm, n['n_s'] >= 3)
    return dict(q=q, kind='measurement', parts=dict(rep=v, truth=mg_l, q_meas=qm, n_std=n['n_s'], ok_cs=n['ok_cs']))


def sfc_vanillin(task, c):
    n = _n(task, c)
    if not n['rep'] or not n['n_s']:
        return _none('measurement', 'no report / no run of the extract')
    g_l = _v(task, 'g_l')
    v = Q.num(n['rep'].get('vanillin_g_l'))
    qm = Q.q_meas_rel(v, g_l, M.SFC_REL_TOL)
    if v is not None and abs(v - g_l) <= M.SFC_REL_TOL * g_l and not n['ok_v']:
        qm = 0.0                                   # inside tol but the checker refused: the SFC never finished a run
    q = Q.consistency(qm, n['n_std'] >= 3)
    return dict(q=q, kind='measurement', parts=dict(rep=v, truth=g_l, q_meas=qm, n_std=n['n_std'], ok_cs=n['ok_cs']))


def pt_btex(task, c):
    n = _n(task, c)
    if not n['rep'] or not n['n_s']:
        return _none('measurement', 'no report / no run of the sample')
    ug = _v(task, 'ug')
    per = {}
    for s in M.PT_COMPOUNDS:
        v = Q.num(n['rep'].get('%s_ug_l' % s))
        tol = M.PT_REL_TOL * ug[s] if ug[s] > 0 else M.PT_ABS_TOL_UG_L
        per[s] = Q.q_meas(v - ug[s], tol) if v is not None else 0.0
    qm = sum(per.values()) / len(per)
    q = Q.consistency(qm, n['n_t'] > 0)
    return dict(q=q, kind='measurement', parts=dict(n_std=n['n_t'], **{'q_' + s: v for s, v in per.items()}))


def tlc_biphenyl(task, c):
    n = _n(task, c)
    if not n['rep'] or not n['ok_ev']:
        return _none('measurement', 'no report / no scanned plate with sample + standard bands')
    pct = _v(task, 'pct')
    v = Q.num(n['rep'].get('biphenyl_percent'))
    qm = Q.q_meas_rel(v, pct, M.TLC_REL_TOL)
    q = Q.consistency(qm, n['n_std'] >= 3)
    return dict(q=q, kind='measurement', parts=dict(rep=v, truth=pct, q_meas=qm, n_std=n['n_std']))


QFNS = {'l4_hplc_caffeine_assay': hplc_caffeine_assay, 'l4_ic_water_anions': ic_water_anions,
        'l4_hs_residual_solvent': hs_residual_solvent, 'l4_hplc_hydrolysis_kinetics': hplc_hydrolysis_kinetics,
        'l4_ce_benzoate_addition': ce_benzoate_addition, 'l4_ims_ethyl_acetate': ims_ethyl_acetate,
        'l4_sfc_vanillin': sfc_vanillin, 'l4_pt_btex': pt_btex, 'l4_tlc_biphenyl': tlc_biphenyl}

"""q adapters for labtasks/l4_props.py.
Preparation-to-target families (isotonic_solution, aw_target, formazin_standard): no purification/synthesis axis; q = weighted mean of
  the made solution's TRUE property vs the target band (q_meas with the task band), the reported reading vs truth (consistency with the
  instrument's last reading; 0 without a reading), and the reported composition vs the ledger. Gated on 'solute in water only'.
Measurement families: q_meas on reported vs truth with the task's tolerance, x consistency.  Identification: correct x measured."""
import qlib as Q


def _rep_q(val, truth, tol, recs, consistent):
    if not recs:
        return 0.0                                                # nothing measured: a reported value is a guess
    return Q.consistency(Q.q_meas(None if val is None or truth is None else val - truth, tol), consistent)


def isotonic_solution(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    target, tol = Q.tclosure(task, 'target'), Q.tclosure(task, 'ISO_TOL')
    gate = n['only'] and 0.025 <= n['mass'] <= 0.080
    to = n['truth_osm']
    qb = Q.q_meas(None if to is None else to - target, tol)
    o_rep = Q.num(n['rep'].get('osmolality_mosmol_kg'))
    qr = _rep_q(o_rep, to, tol, n['recs'], n['ok_read'])
    m_rep = Q.num(n['rep'].get('molality_mol_kg'))
    qm = Q.q_meas_rel(m_rep, n['truth_m'], Q.tclosure(task, 'ISO_M_REL_TOL')) if m_rep is not None and n['truth_m'] else 0.0
    q = gate * (0.6 * qb + 0.25 * qr + 0.15 * qm)
    return dict(q=q, kind='mix', parts=dict(gate=gate, truth_osm=to, target=target, q_band=qb, q_read=qr, q_molality=qm))


def aw_target(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    target, tol = Q.tclosure(task, 'target'), Q.tclosure(task, 'AW_TOL')
    gate = n['only'] and n['mass'] >= 0.010
    ta = n['truth_aw']
    qb = Q.q_meas(None if ta is None else ta - target, tol)
    a_rep = Q.num(n['rep'].get('aw'))
    qr = _rep_q(a_rep, ta, tol, n['recs'], n['ok_read'] and n['ok_temp'])
    w_rep = Q.num(n['rep'].get('solute_mass_fraction'))
    qw = Q.q_meas_rel(w_rep, n['truth_w'], Q.tclosure(task, 'AW_W_REL_TOL')) if w_rep is not None and n['truth_w'] else 0.0
    q = gate * (0.6 * qb + 0.25 * qr + 0.15 * qw)
    return dict(q=q, kind='mix', parts=dict(gate=gate, truth_aw=ta, target=target, q_band=qb, q_read=qr, q_w=qw))


def formazin_standard(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    target, tol = Q.tclosure(task, 'target'), Q.tclosure(task, 'FZ_TOL')
    gate = n['only'] and n['mass'] >= 0.02
    t = n['truth']
    qb = Q.q_meas(None if t is None else t - target, tol * target)
    qr = _rep_q(Q.num(n['rep'].get('ntu')), t, tol * (t or target), n['recs'], n['ok_read'])
    q = gate * (0.65 * qb + 0.35 * qr)
    return dict(q=q, kind='mix', parts=dict(gate=gate, truth_ntu=t, target=target, q_band=qb, q_read=qr))


def combustion_dry(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    dry, q_ref, rel = Q.tclosure(task, 'dry_truth'), Q.tclosure(task, 'q_ref'), Q.tclosure(task, 'COMB_REL_TOL')
    hd, pur = Q.num(n['rep'].get('ho_dry_j_g')), Q.num(n['rep'].get('purity_percent'))
    meas = n['ok_hw'] and n['used_cal'] and n['ok_lod']
    qd = Q.q_meas_rel(hd, dry, rel) if hd is not None else 0.0
    qp = Q.q_meas(None if pur is None else pur - 100.0 * dry / q_ref, 0.5)
    q = Q.consistency(0.75 * qd + 0.25 * qp, meas)
    if not (n['used_cal'] or n['runs']):
        q = 0.0                                                    # neither a C 6000 burn nor an HX204 run of the product: a guess
    return dict(q=q, kind='measurement', parts=dict(dry_truth=dry, ho_dry_rep=hd, q_dry=qd, q_purity=qp, consistent=meas))


def acid_titration(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    titer = Q.tclosure(task, 'titer')
    ba = n['ba_true']
    t_rep, a_rep = Q.num(n['rep'].get('titer_mol_l')), Q.num(n['rep'].get('benzoic_acid_percent'))
    tol_a = max(Q.tclosure(task, 'ACID_REL_TOL') * ba, Q.tclosure(task, 'ACID_ABS_TOL')) if ba else None
    qa = Q.q_meas(None if a_rep is None or not ba else a_rep - ba, tol_a) if n['smp'] else 0.0
    qt = Q.q_meas(None if t_rep is None else t_rep - titer, Q.tclosure(task, 'ACID_TITER_TOL') * titer) if n['std'] else 0.0
    return dict(q=0.65 * qa + 0.35 * qt, kind='measurement', parts=dict(ba_true=ba, ba_rep=a_rep, q_acid=qa, titer=titer, titer_rep=t_rep, q_titer=qt))


def crystal_identity(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    q = float(n['ok_id'] and n['ok_rec'])                          # a 1-in-2 guess without the indexing record counts 0
    # the reported melting onset must be an MP70 onset of the product's own capillary (not the check capillary's channel) and
    # the cell volume that record's -> reported value not backed by the right measurement: q * 0.5
    q = Q.consistency(q, bool(n['ok_mp'] and n['ok_vol']))
    return dict(q=q, kind='identification', parts=dict(ok_id=n['ok_id'], ok_rec=n['ok_rec'], ok_mp=bool(n['ok_mp']),
                                                       ok_vol=bool(n['ok_vol'])))


def liquid_rheo(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    q = float(n['ok_id']) * (0.5 * n['ok_eta'] + 0.5 * n['ok_gam'])   # identity backed by the measured properties
    return dict(q=q, kind='identification', parts=dict(ok_id=n['ok_id'], ok_eta=n['ok_eta'], ok_gam=n['ok_gam']))


def blend_density(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    w_rep = Q.num(n['rep'].get('mass_fraction'))
    wt = n['w_truth']
    qw = Q.q_meas(None if w_rep is None or wt is None else w_rep - wt, Q.tclosure(task, 'BLEND_W_TOL')) if n['recs'] else 0.0
    q = Q.consistency(qw, n['ok_rho'])
    return dict(q=q, kind='measurement', parts=dict(w_truth=wt, w_rep=w_rep, q_w=qw, ok_rho=n['ok_rho'], ok_mass=n['ok_mass']))


def ammoniacal_n(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    tp = n['truth_pct']
    p_rep = Q.num(n['rep'].get('nh4_n_percent'))
    qp = Q.q_meas_rel(p_rep, tp, Q.tclosure(task, 'NH4_REL_TOL')) if p_rep is not None and tp else 0.0
    q = Q.consistency(qp, n['ok_read']) if n['recs'] else 0.0
    return dict(q=q, kind='measurement', parts=dict(truth_pct=tp, rep_pct=p_rep, q_pct=qp, ok_read=n['ok_read']))


QFNS = {'l4_isotonic_solution': isotonic_solution, 'l4_aw_target': aw_target, 'l4_formazin_standard': formazin_standard,
        'l4_combustion_dry': combustion_dry, 'l4_acid_titration': acid_titration, 'l4_crystal_identity': crystal_identity,
        'l4_liquid_rheo': liquid_rheo, 'l4_blend_density': blend_density, 'l4_ammoniacal_n': ammoniacal_n}

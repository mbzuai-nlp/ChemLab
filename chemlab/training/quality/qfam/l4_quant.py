"""q adapters for labtasks/l4_quant.py (quantitative / elemental).  All pull the task's own numbers() and closure truth."""
import qlib as Q
from chemlab.labtasks import l4_quant as M


def _n(task, c):
    return Q.tclosure(task, 'numbers')(c)


def toc_water(task, c):
    """measurement: TOC vs truth, tol 6 % rel; x0.5 unless the sample was measured in the mode its matrix needs; 0 without a sample run."""
    n = _n(task, c)
    truth = Q.tclosure(task, 'truth')
    v = Q.num(n['rep'].get('toc_mg_c_per_l'))
    qm = Q.q_meas_rel(v, truth.get('toc'), M.TOC_REL_TOL)
    q = Q.consistency(qm, n['right_mode']) if n['samples'] >= 1 else 0.0
    return dict(q=q, kind='measurement', parts=dict(v=v, truth=truth.get('toc'), q_meas=qm, right_mode=n['right_mode']))


def icp_wastewater(task, c):
    """measurement: mean of Cu / Zn q_meas_rel (5 %); x0.5 unless a sample was quantified inside the calibration; 0 without a sample run."""
    n = _n(task, c)
    truth = Q.tclosure(task, 'truth')
    qc = Q.q_meas_rel(Q.num(n['rep'].get('cu_mg_per_l')), truth.get('cu'), M.ICP_REL_TOL)
    qz = Q.q_meas_rel(Q.num(n['rep'].get('zn_mg_per_l')), truth.get('zn'), M.ICP_REL_TOL)
    q = Q.consistency(0.5 * (qc + qz), n['quantified'] >= 1) if n['samples'] >= 1 else 0.0
    return dict(q=q, kind='measurement', parts=dict(q_cu=qc, q_zn=qz, quantified=n['quantified']))


def exact_mass_confirm(task, c):
    """identification: identity and identity_confirmed both right (0/1); x0.5 unless the [M+H]+ was reported from the calibrated axis
    within 3 ppm; 0 without a sample infusion."""
    n = _n(task, c)
    ident = bool(n['ok_id'] and n['ok_conf'])
    q = Q.consistency(float(ident), n['ok_mz']) if n['samples'] >= 1 else 0.0
    return dict(q=q, kind='identification', parts=dict(ok_id=n['ok_id'], ok_conf=n['ok_conf'], ok_mz=n['ok_mz'], ok_mp=n['ok_mp']))


def hg_water(task, c):
    """measurement: Hg ug/L vs truth, tol 8 % rel; x0.5 unless a boat was quantified (weight entered); 0 without a sample boat."""
    n = _n(task, c)
    truth = Q.tclosure(task, 'truth')
    v = Q.num(n['rep'].get('hg_ug_per_l'))
    qm = Q.q_meas_rel(v, truth.get('hg_ug_l'), M.HG_REL_TOL)
    q = Q.consistency(qm, n['quantified'] >= 1) if n['samples'] >= 1 else 0.0
    return dict(q=q, kind='measurement', parts=dict(v=v, truth=truth.get('hg_ug_l'), q_meas=qm, quantified=n['quantified']))


def aox_water(task, c):
    """measurement: AOX ug Cl/L vs truth, tol 8 % rel; 0 without a sample run (no separate reading-consistency check exists)."""
    n = _n(task, c)
    truth = Q.tclosure(task, 'truth')
    v = Q.num(n['rep'].get('aox_ug_cl_per_l'))
    qm = Q.q_meas_rel(v, truth.get('aox_ug_l'), M.AOX_REL_TOL)
    q = qm if n['samples'] >= 1 else 0.0
    return dict(q=q, kind='measurement', parts=dict(v=v, truth=truth.get('aox_ug_l'), q_meas=qm, ok_ph=n['ok_ph'], ok_df=n['ok_df']))


QFNS = {'l4_toc_water': toc_water, 'l4_icp_wastewater': icp_wastewater, 'l4_exact_mass_confirm': exact_mass_confirm,
        'l4_hg_water': hg_water, 'l4_aox_water': aox_water}

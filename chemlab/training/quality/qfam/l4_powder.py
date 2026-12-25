"""q adapters for labtasks/l4_powder.py."""
import qlib as Q


def kbr_ir_identify(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    ok = bool(n['ok_id'] and n['recs'])          # identity right AND backed by an FT-IR record of a disc of the unknown
    return dict(q=1.0 if ok else 0.0, kind='identification', parts=dict(ok_id=n['ok_id'], recs=len(n['recs']), ok_band=n['ok_band']))


def fusion_loi(task, c):
    """mix: LOI measured (reported vs the crucible's true vented mass / sample, tol 1 %% absolute) and identity (0/1);
    q = 0.5 q_meas + 0.5 identity, x0.5 if loi_pct is not from the agent's own XPR readings."""
    n = Q.tclosure(task, 'numbers')(c)
    if not n['fused']:
        return dict(q=0.0, kind='mix', parts=dict(gate=False))
    a = Q.num(n['rep'].get('loi_pct'))
    qm = Q.q_meas(None if (a is None or n['true_loi'] is None) else a - n['true_loi'], 1.0)
    q = Q.consistency(0.5 * qm + 0.5 * bool(n['ok_id']), n['meas'])
    return dict(q=q, kind='mix', parts=dict(loi=a, true_loi=n['true_loi'], q_meas=qm, ok_id=n['ok_id'], meas=n['meas']))


def mill_sieve(task, c):
    """measurement of passing_250_pct against the sieve record (tol 2 points), times (0.5 + 0.5 verdict right).
    Gates as score(): ground by the SOP, a sieve analysis.  Fractions not weighed (>= 5 readings) -> x0.5."""
    n = Q.tclosure(task, 'numbers')(c)
    if not n['sop'] or not n['last']:
        return dict(q=0.0, kind='measurement', parts=dict(gate=False, sop=bool(n['sop'])))
    got = Q.num(n['rep'].get('passing_250_pct'))
    qm = Q.q_meas(None if got is None else got - n['last']['pass250'], 2.0)
    q = Q.consistency(qm * (0.5 + 0.5 * bool(n['ok_meets'])), n['weighed'] >= 5)
    return dict(q=q, kind='measurement', parts=dict(got=got, truth=n['last']['pass250'], q_meas=qm, ok_meets=n['ok_meets'],
                                                    weighed=n['weighed']))


def divide_assay(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    pct = Q.tclosure(task, 'pct')
    if not n['fired']:
        return dict(q=0.0, kind='measurement', parts=dict(gate=False))
    qm = Q.q_meas_rel(n['got'], pct, Q.tclosure(task, 'DA_TOL_REL'))
    q = Q.consistency(qm, n['meas'])
    return dict(q=q, kind='measurement', parts=dict(got=n['got'], truth=pct, q_meas=qm, meas=n['meas'], divided=n['divided'],
                                                    ground=n['ground']))


QFNS = {'l4_kbr_ir_identify': kbr_ir_identify, 'l4_fusion_loi': fusion_loi, 'l4_mill_sieve': mill_sieve, 'l4_divide_assay': divide_assay}

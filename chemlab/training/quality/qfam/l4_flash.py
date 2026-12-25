"""q adapter for labtasks/l4_flash.py (flash_isolate)."""
import qlib as Q


def flash(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    m_prod, m_imp = task['variant']['product_mg'], task['variant']['impurity_mg']
    rec_req, xt = Q.tclosure(task, 'PASS_RECOVERY'), Q.tclosure(task, 'PASS_PURITY')
    x0 = m_prod / (m_prod + m_imp)                       # crude purity on the solute basis (the loading solvent is not counted)
    if n['cont'] is None:
        return dict(q=0.0, kind='purification', parts=dict(x0=x0, x=None))
    qp = Q.q_pur(n['purity'], x0, xt)                    # x: product / everything in the container (solvent counts as impurity)
    rf = Q.rec_factor(n['recovery'], rec_req)
    q = Q.consistency(qp * rf, n['ok_mass'])             # reported product mass = balance readings and ledger
    return dict(q=q, kind='purification', parts=dict(x0=x0, x=n['purity'], xt=xt, q_pur=qp, rec=n['recovery'], rf=rf,
                                                      ok_mass=n['ok_mass'], solvent_mg=n['solvent'] * 1e6))


QFNS = {'l4_flash_isolate': flash}

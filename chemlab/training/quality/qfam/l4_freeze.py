"""q adapter for labtasks/l4_freeze.py (freeze_dry)."""
import qlib as Q


def freeze_dry(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    conc, m_sol = task['variant']['w_w'], Q.tclosure(task, 'm_sol')
    dry_share, keep = Q.tclosure(task, 'DRY_SHARE'), Q.tclosure(task, 'KEEP_SHARE')
    tol = Q.tclosure(task, 'MASS_TOL_MG')
    k, rec = n['k'], n['rec']
    sub = rec.get('sublimed_kg') or 0.0
    if k is None or sub <= 0:                            # not freeze-dried on the Lyovapor at all
        return dict(q=0.0, kind='purification', parts=dict(sublimed_kg=sub))
    solid, water = n['solid'], n['water']
    x = solid / (solid + water) if solid + water > 0 else None   # solid mass fraction of the dish (water = the impurity)
    x0, xt = conc, 1.0 / (1.0 + dry_share)
    qp = Q.q_pur(x, x0, xt)
    rf = Q.rec_factor(solid, keep * m_sol * 1e-3)
    q = qp * rf
    if n['quality']:                                     # collapse / meltback: a failed batch, half at most (as score())
        q *= 0.5
    ok_rep = n['dm'] is not None and abs(n['dm'] - (solid + water) * 1e6) <= tol
    q = Q.consistency(q, ok_rep)
    return dict(q=q, kind='purification', parts=dict(x0=x0, x=x, xt=xt, q_pur=qp, rf=rf, collapse=bool(n['quality']), ok_rep=ok_rep,
                                                      frozen_at_load=rec.get('frozen_share_at_load')))


QFNS = {'l4_freeze_dry': freeze_dry}

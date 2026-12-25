"""q adapter for labtasks/l4_hydrogenation.py (hcube_hydrogenation)."""
import qlib as Q


def hcube(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    target = Q.tclosure(task, 'target')
    vol_req = Q.tclosure(task, 'PRODUCT_ML')
    if n['prod'] is None or not n['runs']:
        return dict(q=0.0, kind='synthesis', parts=dict(x=None))
    xt = n['x_true']
    # conversion on the log-(1-x) scale from the feed (x0 = 0) to the target, times the amount handed in
    q_conv = Q.q_pur(None if xt is None else xt / 100.0, 0.0, target / 100.0)
    q_vol = Q.rec_factor(n['ml'], vol_req)
    g, rx = n['gc_final'], Q.num(n['rep'].get('conversion_percent'))
    ok_rep = g is not None and rx is not None and abs(rx - g['area_true']) <= 1.0     # reported = a GC run of the finished product
    q = Q.consistency(q_conv * q_vol, ok_rep)
    return dict(q=q, kind='synthesis', parts=dict(x_true=xt, target=target, q_conv=q_conv, ml=n['ml'], q_vol=q_vol, ok_rep=ok_rep,
                                                   ok_solvent=(n.get('lines') or {}).get('ok_solvent')))


QFNS = {'l4_hcube_hydrogenation': hcube}

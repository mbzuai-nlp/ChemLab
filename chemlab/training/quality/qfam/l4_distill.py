"""q adapters for labtasks/l4_distill.py (example; other families to be filled)."""
import qlib as Q


def fractionate(task, c):
    numbers = Q.tclosure(task, 'numbers')
    n = numbers(c)
    x0 = Q.tclosure(task, 'x0')
    spec = Q.tclosure(task, 'spec')
    charge = Q.tclosure(task, 'charge')
    light = Q.tclosure(task, 'light')
    rec_req = Q.tclosure(task, 'FR_RECOVERY') * charge[light]
    xt = (spec - 1.0) / 100.0
    qp = Q.q_pur(n['mp'] if n['k'] is not None else None, x0, xt)
    rf = Q.rec_factor(n['got'], rec_req)
    q = qp * rf
    # the hand-in: a report naming the receiver, a GC run of it; reported area must match the GC run
    if n['k'] is None:
        q = 0.0
    q = Q.consistency(q, n['ok_rep'] if n['areas'] else False)
    if not n['ok_pot']:
        q = 0.0
    return dict(q=q, kind='purification', parts=dict(x0=x0, x=n['mp'], xt=xt, q_pur=qp, rec=rf, ok_rep=n['ok_rep']))


QFNS = {'l4_distill_fractionate': fractionate}


def azeotrope(task, c):
    """mix: purification of the handed-in receiver (truth wt%% from feed to the strength the checker asks) + its strength measured
    (reported wt%% vs truth, the checker's 1 %% tolerance) + the reachability verdict.  Weighted like score(): 0.3 verdict, 0.3 purity,
    0.4 measurement; DMA reading / table conversion mismatch -> x0.5.  Gate as score(): a receiver and a DMA reading of it."""
    n = Q.tclosure(task, 'numbers')(c)
    feed_wt = Q.tclosure(task, 'feed_wt')
    target = Q.tclosure(task, 'target')
    if n['k'] is None or not n['reads']:
        return dict(q=0.0, kind='mix', parts=dict(gate=False))
    t = n['truth']
    qp = Q.q_pur(None if t is None else t / 100.0, feed_wt / 100.0, target / 100.0)
    qm = Q.q_meas(None if (t is None or n['wt'] is None) else n['wt'] - t, 1.0)
    qm = Q.consistency(qm, n['ok_rho'] and n['ok_w'])
    q = 0.3 * bool(n['ok_flag']) + 0.3 * qp + 0.4 * qm
    return dict(q=q, kind='mix', parts=dict(x0=feed_wt, truth_wt=t, target=target, q_pur=qp, q_meas=qm, flag=n['ok_flag'],
                                            ok_rho=n['ok_rho'], ok_w=n['ok_w']))


def kdl_purify(task, c):
    n = Q.tclosure(task, 'numbers')(c)
    feed = Q.tclosure(task, 'feed')
    prod = Q.tclosure(task, 'prod')
    x0 = Q.tclosure(task, 'x0')
    xt = Q.tclosure(task, 'pur_target')
    if n['cid'] is None or not n['areas']:
        return dict(q=0.0, kind='purification', parts=dict(gate=False))
    qp = Q.q_pur(n['mp'], x0, xt)
    rf = Q.rec_factor(n['got'], Q.tclosure(task, 'KP_YIELD') * feed[prod])
    q = Q.consistency(qp * rf, n['ok_rep'])
    return dict(q=q, kind='purification', parts=dict(x0=x0, x=n['mp'], xt=xt, q_pur=qp, rec=rf, ok_rep=n['ok_rep']))


QFNS.update({'l4_distill_azeotrope': azeotrope, 'l4_distill_kdl_purify': kdl_purify})

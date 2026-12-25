"""q adapter for labtasks/l4_extraction.py (acid_base_extraction)."""
import qlib as Q


def acid_base(task, c):
    numbers = Q.tclosure(task, 'numbers')
    n = numbers(c)
    m_acid, m_neut = Q.tclosure(task, 'm_acid'), Q.tclosure(task, 'm_neut')
    rec_min = Q.tclosure(task, 'ACID_RECOVERY_MIN')
    left_max = Q.tclosure(task, 'ACID_LEFT_MAX')
    neut_min = Q.tclosure(task, 'NEUTRAL_MIN')
    # product 1: solid benzoic acid in the acidified extract (true ledger solid phase) -> recovery only
    q_rec = Q.rec_factor(n['rec'], rec_min)
    # product 2: the washed organic layer -> purification of biphenyl vs benzoic acid on the solute basis
    g_neut, g_acid = n['neut'] * m_neut, n['acid_left'] * m_acid
    x = g_neut / (g_neut + g_acid) if (g_neut + g_acid) > 0 else None
    x0 = m_neut / (m_neut + m_acid)
    xt = m_neut / (m_neut + left_max * m_acid)
    q_org = Q.q_pur(x, x0, xt) * Q.rec_factor(n['neut'], neut_min) if n['org'] is not None else 0.0
    q = 0.5 * q_rec + 0.5 * q_org
    return dict(q=q, kind='purification', parts=dict(rec=n['rec'], q_rec=q_rec, x_org=x, x0=x0, xt=xt, neut=n['neut'],
                                                      acid_left=n['acid_left'], q_org=q_org, ph=n['ph']))


QFNS = {'l4_acid_base_extraction': acid_base}

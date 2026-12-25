"""q adapters for labtasks/l4_sep.py (SPE, SFE, ED, CPC, PSE)."""
import math

import qlib as Q


def _f(v):
    return Q.num(v)


def spe_cleanup_gc(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    truth, TOL = T('truth'), T('SPE_TOL')
    if not n['rep'] or n['raw'] or not n['runs']:          # raw aqueous sample on the GC (lab rule) or no SPE run
        return dict(q=0.0, kind='measurement', parts=dict(runs=n['runs'], raw=n['raw']))
    q = Q.q_meas_rel(n['conc'], truth['mg_per_l'], TOL)
    q = Q.consistency(q, n['ok_ae'] and n['ok_as'])       # areas not those of the agent's GC runs -> half
    return dict(q=q, kind='measurement', parts=dict(conc=n['conc'], truth=truth['mg_per_l'], ok_ae=n['ok_ae'], ok_as=n['ok_as'],
                                                    recovery=n['recovery']))


def sfe_caffeine(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    EXH = T('SFE_EXHAUST')
    rep = n['rep']
    if not rep or not n['runs'] or n['left_frac'] is None:
        return dict(q=0.0, kind='mix', parts=dict(runs=n['runs']))
    # extraction: log progress of the caffeine left in the sample from 1 (nothing extracted) to SFE_EXHAUST
    lf = max(n['left_frac'], 1e-12)
    q_ex = 1.0 if lf <= EXH else Q.clip(math.log(1.0 / lf) / math.log(1.0 / EXH))
    mg, sg, pc = _f(rep.get('caffeine_mg')), _f(rep.get('sample_g')), _f(rep.get('caffeine_percent'))
    dmg = n['delivered_mg']
    q_mg = Q.q_meas(None if mg is None else mg - dmg, max(0.5, 0.01 * dmg)) if dmg > 0 else 0.0
    q_s = Q.q_meas(None if sg is None else sg - n['sample_g'], 0.002) if (n['sample_g'] and n['weighed']) else 0.0
    pct_true = dmg / (n['sample_g'] * 1000) * 100 if n['sample_g'] else None
    q_p = Q.q_meas_rel(pc, pct_true, 0.01) if pct_true else 0.0
    q_meas = 0.6 * q_mg + 0.2 * q_s + 0.2 * q_p
    q = q_ex * q_meas
    q = Q.consistency(q, n['ok_rule'])     # exhaustion not shown by the stopping rule (last run < 1 % of the total) -> half
    return dict(q=q, kind='mix', parts=dict(q_ex=q_ex, left_frac=n['left_frac'], q_mg=q_mg, q_s=q_s, q_p=q_p, ok_rule=n['ok_rule']))


def ed_desalt(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    f = T('f')
    if not n['rep'] or not n['runs'] or n['ratio'] is None:
        return dict(q=0.0, kind='purification', parts=dict(runs=n['runs']))
    r = max(n['ratio'], 1e-12)
    if r >= 1.0:
        q_d = 0.0
    elif r > f:
        q_d = Q.clip(math.log(1.0 / r) / math.log(1.0 / f))              # log progress of the salt removal 1 -> f
    elif r >= 0.5 * f:
        q_d = 1.0
    else:
        q_d = Q.clip(1.0 - math.log(0.5 * f / r) / math.log(2.0))         # over-desalted: 0 at a quarter of the target
    sf, cf = n['sucrose_frac'] or 0.0, n['conc_frac'] or 0.0
    q_suc = Q.clip(sf / 0.98) * (1.0 if 0.98 <= cf <= 1.05 else Q.clip(1.0 - max(0.98 - cf, cf - 1.05) / 0.10))
    q = q_d * q_suc
    # reported conductances not the 914 readings -> half; also remaining_percent (final / initial x 100, derived
    # by arithmetic) wrong -> half
    q = Q.consistency(q, n['ok_i'] and n['ok_f'] and bool(n['ok_p']))
    return dict(q=q, kind='purification', parts=dict(ratio=n['ratio'], f=f, q_desalt=q_d, q_sucrose=q_suc, ok_i=n['ok_i'], ok_f=n['ok_f'],
                                                     ok_p=bool(n['ok_p'])))


def cpc_isolate(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    x0, PUR, REC = T('x0'), T('CPC_PURITY'), T('CPC_RECOVERY')
    if not n['rep'] or not n['runs']:
        return dict(q=0.0, kind='purification', parts=dict(runs=n['runs']))
    qp = Q.q_pur(n['purity'], x0, PUR)
    rf = Q.rec_factor(n['recovery'], REC)
    q = qp * rf
    q = Q.consistency(q, n['ok_mg'] and n['ok_gc'])   # product_mg off the truth, or the cut tube's GC result not the agent's -> half
    return dict(q=q, kind='purification', parts=dict(x0=x0, x=n['purity'], xt=PUR, q_pur=qp, rec=rf, ok_mg=n['ok_mg'], ok_gc=n['ok_gc']))


def pse_gc(task, c):
    T = lambda k: Q.tclosure(task, k)
    n = T('numbers')(c)
    TOL = T('PSE_TOL')
    if not n['rep'] or not n['regs'] or not n['truth']:
        return dict(q=0.0, kind='measurement', parts=dict(regs=n['regs']))
    q = Q.q_meas_rel(_f(n['rep'].get('mg_per_kg')), n['truth'], TOL)
    q = Q.consistency(q, n['ok_ae'] and n['ok_as'] and n['ok_v'])
    return dict(q=q, kind='measurement', parts=dict(got=_f(n['rep'].get('mg_per_kg')), truth=n['truth'], ok_ae=n['ok_ae'],
                                                    ok_as=n['ok_as'], ok_v=n['ok_v']))


QFNS = {'l4_spe_cleanup_gc': spe_cleanup_gc, 'l4_sfe_caffeine': sfe_caffeine, 'l4_ed_desalt': ed_desalt,
        'l4_cpc_isolate': cpc_isolate, 'l4_pse_gc': pse_gc}

"""q adapters for labtasks/l4_form.py (formulation: product-property targets).

Shared conventions of the form / gas / microwave adapters:
  * property target (size, composition, dose ...): q_meas / q_meas_rel on the TRUE property vs the target with the task's own tolerance
    (1 inside, linear to 0 at 3x tol)
  * amount handed in: x min(1, amount / required)
  * a prescribed process condition violated (temperature window, inlet, method flow ...): x 0.5
  * not at the hand-in place: x 0.5
  * reported values not matching the instrument readings / ledger: qlib.consistency (x 0.5)
"""
import qlib as Q


def _t(task, name):
    return Q.tclosure(task, name)


def np_size_target(task, c):
    n = _t(task, 'numbers')(c)
    target, tol, need = _t(task, 'target'), _t(task, 'NP_TOL'), _t(task, 'NP_NEED_ML')
    qs = Q.q_meas_rel(n['z_true'], target, tol) if n['z_true'] is not None else 0.0
    amt = Q.rec_factor(n['vol'], need)
    cond = 1.0 if n['ok_tfr'] else 0.5
    place = 1.0 if n['placed'] else 0.5
    q = qs * amt * cond * place
    q = Q.consistency(q, bool(n['good']) and n['ok_rep'] and n['ok_cond'])
    return dict(q=q, kind='synthesis(property)', parts=dict(z_true=n['z_true'], target=target, q_size=qs, amount=amt, cond=cond,
                                                           placed=n['placed'], ok_rep=n['ok_rep'], ok_cond=n['ok_cond']))


def hme_blend(task, c):
    n = _t(task, 'numbers')(c)
    x, tol, need_g = _t(task, 'x'), _t(task, 'HME_FRACTION_TOL'), _t(task, 'need_g')
    qc = Q.q_meas(n['frac'] - x, tol) if n['frac'] is not None else 0.0
    amt = Q.rec_factor(n['tot'], need_g * 1e-3)
    cond = 1.0 if n['win'] else 0.5
    place = 1.0 if n['placed'] else 0.5
    q = qc * amt * cond * place
    q = Q.consistency(q, n['ok_w'] and n['ok_rep_frac'] and n['ok_bc'])
    return dict(q=q, kind='synthesis(composition)', parts=dict(frac=n['frac'], x=x, q_comp=qc, amount=amt, win=n['win'], placed=n['placed'],
                                                              ok_w=n['ok_w'], ok_rep_frac=n['ok_rep_frac'], ok_bc=n['ok_bc']))


def spray_dry_yield(task, c):
    n = _t(task, 'numbers')(c)
    ymin = _t(task, 'min_yield')
    qy = Q.rec_factor(n['true_yield'], ymin) if n['prod'] > 0 else 0.0
    cond = 1.0 if n['ok_inlet'] else 0.5
    place = 1.0 if n['placed'] else 0.5
    q = qy * cond * place
    q = Q.consistency(q, n['ok_prod'] and n['ok_solid'] and n['ok_yield'])
    return dict(q=q, kind='synthesis(yield)', parts=dict(true_yield=n['true_yield'], min_yield=ymin, q_yield=qy, ok_inlet=n['ok_inlet'],
                                                        placed=n['placed'], ok_prod=n['ok_prod'], ok_solid=n['ok_solid'], ok_yield=n['ok_yield']))


def granulate_size(task, c):
    n = _t(task, 'numbers')(c)
    target, tol, batch = _t(task, 'target_um'), _t(task, 'GR_TOL'), _t(task, 'batch')
    qs = Q.q_meas_rel(n['d_true'], target, tol) if n['d_true'] is not None and n['made'] > 0 else 0.0
    amt = Q.rec_factor(n['made'], 0.6 * batch * 1e-3)
    cond = 1.0 if n['dry'] else 0.5
    place = 1.0 if n['placed'] else 0.5
    q = qs * amt * cond * place
    q = Q.consistency(q, n['ok_rep'] and n['ok_w'])
    return dict(q=q, kind='synthesis(property)', parts=dict(d_true=n['d_true'], target=target, q_size=qs, amount=amt, dry=n['dry'],
                                                           placed=n['placed'], ok_rep=n['ok_rep'], ok_w=n['ok_w']))


QFNS = {'l4_np_size_target': np_size_target, 'l4_hme_blend': hme_blend, 'l4_spray_dry_yield': spray_dry_yield,
        'l4_granulate_size': granulate_size}

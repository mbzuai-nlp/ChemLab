"""q adapters for labtasks/l4_workflows.py (12 templates).  Every adapter calls the task's own numbers() (via qlib.tclosure) so q is
graded on exactly the objects the checker grades."""
import qlib as Q


def _n(task, c):
    return Q.tclosure(task, 'numbers')(c)


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 1.0


# ---------------------------------------------------------------- identification
def identify_solid(task, c):
    w, rep, meas, read, bands, ok_id, ok_mp, ok_ir, ev = _n(task, c)
    q = float(bool(ok_id)) * ev                      # right name, backed by MP70 + FT-IR of the unknown (0.5 each)
    q = Q.consistency(q, bool(ok_mp and ok_ir))      # reported onset / band = the instrument's readings
    return dict(q=q, kind='identification', parts=dict(ok_id=ok_id, evidence=ev, ok_mp=ok_mp, ok_ir=ok_ir))


def identify_liquid(task, c):
    w, rep, ok_id, ok_gc, bands, rtu, rtr, ref, ref_ok, ev = _n(task, c)
    q = float(bool(ok_id)) * ev                      # right name, backed by FT-IR + a GC run of the unknown
    q = Q.consistency(q, bool(ok_gc))                # reported retention times = the GC runs (unknown and the right stock)
    return dict(q=q, kind='identification', parts=dict(ok_id=ok_id, evidence=ev, ok_gc=ok_gc, ref_ok=ref_ok))


# ---------------------------------------------------------------- measurement
def loss_on_drying(task, c):
    w, rep, lod, true_lod, ok_lod, ok_dry, left, ok_cm, rds, ok_vac, ok_oven = _n(task, c)
    tare_g = Q.tclosure(task, 'tare_g')
    qm = Q.q_meas(None if lod is None else lod - true_lod, 0.3)
    dm = Q.num(rep.get('dry_mass_g'))
    shown = dm is not None and any(abs(dm + tare_g - r['gross_kg'] * 1e3) <= 0.0002 for r in rds)   # a post-drying balance reading
    q = Q.consistency(qm, shown)
    return dict(q=q, kind='measurement', parts=dict(lod=lod, true_lod=true_lod, q_meas=qm, shown=shown, ok_oven=ok_oven[0]))


def gc_rrf_assay(task, c):
    w, rep, cal, cal_runs, s_runs, weighed, rrf, ok_rrf, pct, ok_pct, ok_meth = _n(task, c)
    frac, rrf_true = Q.tclosure(task, 'frac'), Q.tclosure(task, 'rrf_true')
    if not (cal_runs and s_runs):                     # nothing measured on the GC: the numbers can only be remembered
        return dict(q=0.0, kind='measurement', parts=dict(cal_runs=len(cal_runs), s_runs=len(s_runs)))
    q_pct = Q.q_meas(None if pct is None else pct - 100 * frac, 1.0)
    q_rrf = Q.q_meas_rel(rrf, rrf_true, 0.03)
    q = Q.consistency(0.75 * q_pct + 0.25 * q_rrf, bool(weighed))   # calibration masses = balance readings matching the vial
    return dict(q=q, kind='measurement', parts=dict(pct=pct, truth=100 * frac, q_pct=q_pct, rrf=rrf, rrf_true=rrf_true, q_rrf=q_rrf,
                                                     weighed=weighed, same_method=ok_meth[0]))


def evaporation_loss(task, c):
    w, rep, before, after, heated, long_enough, true_loss, ok_loss, vented, need, ok_dec, ok_lim, lim, st = _n(task, c)
    if not ok_lim:                                    # the hotplate safety-limit rule broken: score() gives 0, so does q
        return dict(q=0.0, kind='mix', parts=dict(ok_lim=False))
    proc = bool(heated and long_enough and st[0])     # the step as specified (set point, time, stirring): else the loss means nothing
    if not proc:
        return dict(q=0.0, kind='mix', parts=dict(proc=False))
    # TRUTH = the ledger: all water that left the beaker (vented, g) over the charge (g).  The balance-reading difference the checker
    # uses (true_loss) is the agent's own measurement, kept in parts for comparison.
    charge = task['variant']['water_g']
    lg, lp = Q.num(rep.get('loss_g')), Q.num(rep.get('loss_percent'))
    q_g = Q.q_meas(None if lg is None else lg - vented, 0.002)
    q_p = Q.q_meas(None if lp is None else lp - 100 * vented / charge, 0.1)
    need_true = 100 * vented / charge > Q.tclosure(task, 'EVAP_REFLUX_PCT')
    q_dec = float(rep.get('reflux_needed') is need_true and bool(after))
    q = 0.5 * min(q_g, q_p) + 0.5 * q_dec
    return dict(q=q, kind='mix', parts=dict(loss_g=lg, ledger_loss_g=vented, readings_loss_g=true_loss, q_g=q_g, q_p=q_p,
                                             need_true=need_true, ok_dec_checker=ok_dec))


# ---------------------------------------------------------------- mixes
def wet_standard(task, c):
    w, rep, ok_set, rw, errs, ok_pct, weighed, dried, home, truth, ovens = _n(task, c)
    vials, wet = Q.tclosure(task, 'vials'), Q.tclosure(task, 'wet')
    if rw is None:
        return dict(q=0.0, kind='mix', parts=dict(report=False))
    right = _mean(float(weighed[v] and ((v in rw) == (v in wet))) for v in vials)
    meas = _mean(float(weighed[v]) * Q.q_meas(errs[v], 0.05) for v in vials)
    fix = _mean(float(dried[v] and ovens[v][0]) for v in wet)            # 1 when no vial was wet
    q = (0.4 * right + 0.6 * meas) * (0.5 + 0.5 * fix)
    return dict(q=q, kind='mix', parts=dict(right=right, meas=meas, dried=fix, errs=errs))


def dry_and_melt(task, c):
    w, rep, solid_true, ok_dry, ok_cm, rds, after, meas, ok_mp, ok_dec, need, ok_oven = _n(task, c)
    tare_g, pid, masses = Q.tclosure(task, 'tare_g'), Q.tclosure(task, 'pid'), Q.tclosure(task, 'masses')
    k = w.containers[pid]
    solid = sum(m for s, m in k.masses.items() if s != 'water')
    water = k.mass('water')
    s0 = sum(m for s, m in masses.items() if s != 'water')
    x = solid / (solid + water) if solid + water > 0 else None
    x0 = s0 / (s0 + masses['water'])
    xt = solid / (solid + 0.5e-6) if solid > 0 else 1.0              # the checker's dry line: < 0.5 mg water left
    q_dry = Q.q_pur(x, x0, xt) if water >= 0.5e-6 else (1.0 if solid > 0 else 0.0)
    dm = Q.num(rep.get('dry_mass_g'))
    shown = dm is not None and any(abs(dm + tare_g - r['gross_kg'] * 1e3) <= 0.0002 for r in rds)
    q_dm = Q.consistency(Q.q_meas(None if dm is None else dm - solid_true, 0.001), shown)
    q = 0.25 * q_dm + 0.2 * q_dry + 0.25 * float(bool(ok_mp)) + 0.3 * float(bool(ok_dec and after))
    return dict(q=q, kind='mix', parts=dict(q_dm=q_dm, shown=shown, q_dry=q_dry, x=x, x0=x0, ok_mp=bool(ok_mp), ok_dec=bool(ok_dec and after)))


def reagent_qc(task, c):
    from chemlab.labtasks.l4_workflows import area_percent
    w, rep, measured, ok_pur, bands, ok_id, ok_rel, where_ok, rel_truth = _n(task, c)
    bid = Q.tclosure(task, 'bid')
    content = task['variant']['content']
    if not rep:
        return dict(q=0.0, kind='mix', parts=dict(report=False))
    ap = area_percent(w.containers[bid].masses, content)               # true main-peak area % of the bottle
    p = Q.num(rep.get('purity_area_percent'))
    q_p = Q.consistency(Q.q_meas(None if p is None else p - ap, 0.2), bool(ok_pur))
    q = 0.4 * float(bool(ok_rel)) + 0.3 * float(bool(ok_id)) + 0.3 * q_p
    return dict(q=q, kind='mix', parts=dict(ok_rel=ok_rel, ok_id=ok_id, purity=p, truth=ap, q_p=q_p, where_ok=where_ok))


def mp_standard_check(task, c):
    w, rep, meas, refs, ok_mp, ok_verdict, ok_loss, where, ok_oven, ev = _n(task, c)
    case, water = task['variant']['case'], task['variant']['water_g']
    stock = Q.tclosure(task, 'MPS_STOCK')
    from chemlab.labtasks.l4_workflows import readings
    if not ev:                                        # the stock's capillary never measured and read: a guess
        return dict(q=0.0, kind='mix', parts=dict(evidence=False))
    loss = Q.num(rep.get('mass_loss_g'))
    n_rd = len(readings(c, stock))
    gate = {'wet': n_rd >= 1 and w.containers[stock].mass('water') < 50e-6, 'contaminated': n_rd >= 2}.get(case, True)
    q_loss = float(gate) * Q.q_meas(None if loss is None else loss - (water if case == 'wet' else 0.0), 0.12)
    q = Q.consistency(0.6 * float(bool(ok_verdict)) + 0.4 * q_loss, bool(ok_mp))
    return dict(q=q, kind='mix', parts=dict(verdict=ok_verdict, loss=loss, truth_g=water, q_loss=q_loss, ok_mp=bool(ok_mp)))


def _stop_q(x_end, target):
    """synthesis to a stop window [target-3, target+15]: rising to 1 at target-3, falling to 0 ten points above the window."""
    lo, hi = target - 3.0, target + 15.0
    if x_end is None:
        return 0.0
    if x_end < lo:
        return Q.clip(x_end / lo)
    if x_end <= hi:
        return 1.0
    return Q.clip(1.0 - (x_end - hi) / 10.0)


def _monitor(task, c, rep_tol):
    w, rep, x_end, reads, conv, ok_stop, last, ok_rep, ok_min, ok_sash, homes, vial, t_off, x = _n(task, c)
    target = Q.tclosure(task, 'target')
    if not ok_sash:                                   # acids opened under a low sash (or sash left open): score() gives 0
        return dict(q=0.0, kind='mix', parts=dict(ok_sash=False, x_end=x_end))
    q_syn = _stop_q(x_end if t_off is not None else None, target) * (1.0 if x['ok_amt'] else 0.5) * (1.0 if x['ok_cond'] else 0.5)
    key = 'conversion_percent' if 'conversion_percent' in rep or 'ester_area_percent' not in rep else 'ester_area_percent'
    rv = Q.num(rep.get(key))
    q_m = Q.q_meas(None if (rv is None or last is None) else rv - conv[last], rep_tol)
    q = 0.6 * q_syn + 0.4 * q_m
    return dict(q=q, kind='mix', parts=dict(x_end=x_end, target=target, heat_off=t_off is not None, q_syn=q_syn, ok_amt=x['ok_amt'],
                                             ok_cond=x['ok_cond'], reported=rv, last_truth=None if last is None else conv[last], q_m=q_m))


def esterification_monitor(task, c):
    return _monitor(task, c, 4.0)


def reaction_monitor_gc(task, c):
    return _monitor(task, c, 3.0)


def quantos_head_swap(task, c):
    w, rep, got, ok_amt, tot, ok_dosed, ok_xpr, ok_heads, tidy, booked = _n(task, c)
    target_mg, solid, qvial = Q.tclosure(task, 'target_mg'), Q.tclosure(task, 'solid'), Q.tclosure(task, 'qvial')
    qs_tol = Q.tclosure(task, 'QS_TOL')
    clean = set(w.containers[qvial].masses) <= {solid}
    q_dose = Q.q_meas(got - target_mg, target_mg * qs_tol) * float(clean and bool(booked))   # true dose vs target, +-1 %
    xm = Q.num(rep.get('xpr_mg'))
    q_x = Q.consistency(Q.q_meas(None if xm is None else xm - got, 0.5), bool(ok_xpr and ok_dosed))
    q = 0.7 * q_dose + 0.3 * q_x
    return dict(q=q, kind='mix', parts=dict(got_mg=got, target_mg=target_mg, q_dose=q_dose, xpr_mg=xm, q_x=q_x, ok_heads=ok_heads))


QFNS = {
    'l4_identify_solid': identify_solid,
    'l4_identify_liquid': identify_liquid,
    'l4_loss_on_drying': loss_on_drying,
    'l4_wet_standard': wet_standard,
    'l4_dry_and_melt': dry_and_melt,
    'l4_reagent_qc': reagent_qc,
    'l4_gc_rrf_assay': gc_rrf_assay,
    'l4_mp_standard_check': mp_standard_check,
    'l4_evaporation_loss': evaporation_loss,
    'l4_esterification_monitor': esterification_monitor,
    'l4_quantos_head_swap': quantos_head_swap,
    'l4_reaction_monitor_gc': reaction_monitor_gc,
}

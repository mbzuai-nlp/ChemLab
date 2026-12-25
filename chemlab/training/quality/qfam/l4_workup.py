"""q adapters for labtasks/l4_workup.py (11 families).

Isolation families (filter / recrystallization / transfer): q = q_pur(x, x0, xt) x min(1, recovery / required) x (0.5 + 0.5 x mean of the
report's q_meas terms), the report not resting on a balance reading after the oven -> x0.5.  When report.json names no product the
best off-funnel watch glass is graded instead (report terms then 0).
"""
import qlib as Q
from chemlab.labtasks import l4_workup as W


def _meas_mass(rm, tot_kg):
    if rm is None:
        return 0.0
    return Q.q_meas(rm - tot_kg * 1e3, max(0.0015, 0.005 * tot_kg * 1e3))


def _meas_rec(rp, rm, grams, tol):
    if rp is None or rm is None:
        return 0.0
    return Q.q_meas(rp - 100.0 * rm / grams, tol)


def _meas_onset(op, meas):
    """reported onset vs the nearest MP70 record of the product (0.5 K); no record -> 0."""
    if op is None or not meas:
        return 0.0
    return max(Q.q_meas(op - m[1], 0.5) for m in meas)


def _product(task, c, n, sid):
    """(container, got kg, tot kg, from_report) of the handed-in product, else the best off-funnel watch glass."""
    w = c.lab.backend.world
    prod = n.get('prod') if isinstance(n, dict) else None
    if prod is not None:
        taken = W.mp_taken(w, prod.id)
        return prod, prod.mass(sid) + taken, prod.contents_kg() + taken, True
    k, got, tot = W.best_product(w, sid)
    return k, got, tot, False


def _recryst(task, c, sid, x0, rec_req_kg, extra_meas=(), extra_factor=1.0):
    n = Q.tclosure(task, 'numbers')(c)
    rep = n['rep']
    prod, got, tot, from_rep = _product(task, c, n, sid)
    if prod is None:
        return dict(q=0.0, kind='purification', parts=dict(product=None)), n
    x = got / tot if tot > 0 else None
    qp = Q.q_pur(x, x0, 0.99)
    rf = Q.rec_factor(got, rec_req_kg)
    grams = Q.tclosure(task, 'grams')
    if from_rep:
        rm = Q.num(rep.get('product_mass_g'))
        meas = [_meas_mass(rm, tot), _meas_rec(Q.num(rep.get('recovery_percent')), rm, grams, 0.5)] + list(extra_meas)
        weighed = W.dried_then_weighed(c, prod.id)[1]
    else:
        rm, meas, weighed = None, [0.0], None
    qm = sum(meas) / len(meas)
    q = qp * rf * extra_factor * (0.5 + 0.5 * qm)
    q = Q.consistency(q, weighed if rm is not None else None)
    return dict(q=q, kind='purification', parts=dict(x0=x0, x=x, xt=0.99, q_pur=qp, rec=rf, q_meas=qm, meas=[round(v, 4) for v in meas],
                                                     weighed=weighed, product=prod.id, from_report=from_rep, factor=extra_factor)), n


# ---------------------------------------------------------------------------------------------------------------- families
def filter_recovery(task, c):
    """isolation of a precipitate: log-water progress (slurry -> 0.5 % water) x recovery/0.80 x report terms; not off a funnel x0.5."""
    sid = Q.tclosure(task, 'sid')
    grams = Q.tclosure(task, 'grams')
    water_ml = task['variant']['water_ml']
    need = Q.tclosure(task, 'FR_MIN_RECOVERY') * grams * 1e-3
    t = Q.tclosure(task, 'numbers')(c)
    w, rep, cid, prod = t[0], t[1], t[2], t[3]
    from_rep = prod is not None
    if prod is None:
        prod, got, tot = W.best_product(w, sid)
    else:
        got, tot = prod.mass(sid), prod.contents_kg()
    if prod is None:
        return dict(q=0.0, kind='purification', parts=dict(product=None))
    x0 = grams / (grams + water_ml * 0.9982)
    xt = 1.0 - W.DRY_WATER_SHARE
    x = got / tot if tot > 0 else None
    qp = Q.q_pur(x, x0, xt)
    rf = Q.rec_factor(got, need)
    funnel = W.came_off_funnel(w, prod.id)
    if from_rep:
        rm = Q.num(rep.get('product_mass_g'))
        meas = [_meas_mass(rm, tot), _meas_rec(Q.num(rep.get('recovery_percent')), rm, grams, 0.5)]
        weighed = W.dried_then_weighed(c, prod.id)[1]
    else:
        rm, meas, weighed = None, [0.0], None
    qm = sum(meas) / len(meas)
    q = qp * rf * (1.0 if funnel else 0.5) * (0.5 + 0.5 * qm)
    q = Q.consistency(q, weighed if rm is not None else None)
    return dict(q=q, kind='purification', parts=dict(x0=x0, x=x, xt=xt, q_pur=qp, rec=rf, q_meas=qm, funnel=funnel, weighed=weighed,
                                                     product=prod.id, from_report=from_rep))


def recrystallize_mp(task, c):
    """purification from NaCl: x0 = 1 - nacl share, xt 0.99, recovery/0.70; report: mass, recovery, both onsets, passes (0/1)."""
    sid = Q.tclosure(task, 'sid')
    grams = Q.tclosure(task, 'grams')
    nacl = Q.tclosure(task, 'nacl')
    cid = Q.tclosure(task, 'cid')
    lit = Q.tclosure(task, 'lit')
    pass_k = Q.tclosure(task, 'RX_PASS_K')
    n0 = Q.tclosure(task, 'numbers')(c)
    rep = n0['rep']
    extra = []
    if n0['prod'] is not None:
        meas_c, _ = W.mp_measured(c, cid)
        meas_p = n0.get('meas_p') or []
        prod_on = [m[1] for m in meas_p]
        extra = [_meas_onset(Q.num(rep.get('crude_onset_C')), meas_c), _meas_onset(Q.num(rep.get('product_onset_C')), meas_p),
                 1.0 if (prod_on and rep.get('passes') is (max(prod_on) >= lit - pass_k)) else 0.0]
    r, _ = _recryst(task, c, sid, 1.0 - nacl, 0.70 * grams * (1 - nacl) * 1e-3, extra)
    return r


def hot_filtration(task, c):
    """purification from NaCl + sand: min(q_pur total (x0 = 1 - nacl - sand, xt 0.99), q_pur of sand (-> 0.1 %)) x recovery/0.65; report:
    mass, recovery, onset."""
    sid = Q.tclosure(task, 'sid')
    grams = Q.tclosure(task, 'grams')
    nacl = Q.tclosure(task, 'nacl')
    sand = Q.tclosure(task, 'sand')
    n0 = Q.tclosure(task, 'numbers')(c)
    rep = n0['rep']
    extra = [_meas_onset(Q.num(rep.get('melting_onset_C')), n0.get('meas_p') or [])] if n0['prod'] is not None else []
    # sand factor: log progress of the silica share from the crude's to 0.1 % (1 when the case has no sand)
    w = c.lab.backend.world
    prod, got, tot, _ = _product(task, c, n0, sid)
    sf = 1.0
    if sand and prod is not None:
        s = prod.mass('silica') / tot if tot > 0 else 1.0
        sf = Q.q_pur(1.0 - s, 1.0 - sand, 0.999)
    r, _ = _recryst(task, c, sid, 1.0 - nacl - sand, 0.65 * grams * (1 - nacl - sand) * 1e-3, extra, extra_factor=sf)
    r['parts']['sand_factor'] = sf
    return r


def min_solvent(task, c):
    """purification of a wet crude (NaCl + water): x0 = crude/(crude + NaCl + water), xt 0.99, recovery/0.75, x min(1, 1.35/ratio)
    (the least water); report: mass, water_ml (8 % + 0.5 mL), onset."""
    sid = Q.tclosure(task, 'sid')
    grams = Q.tclosure(task, 'grams')
    nacl = task['variant']['nacl_share']
    wet = Q.tclosure(task, 'wet')
    mx = Q.tclosure(task, 'MS_MAX_RATIO')
    n0 = Q.tclosure(task, 'numbers')(c)
    rep = n0['rep']
    added_ml = n0['added'] / 0.9982e-3
    extra = []
    if n0['prod'] is not None:
        rw = Q.num(rep.get('water_ml'))
        extra = [Q.q_meas(None if rw is None else rw - added_ml, 0.08 * added_ml + 0.5),
                 _meas_onset(Q.num(rep.get('melting_onset_C')), n0.get('meas_p') or [])]
    thrift = 1.0 if n0['ratio'] <= mx else Q.clip(mx / n0['ratio'])
    x0 = grams / (grams * (1 + nacl) + wet)
    # the recovery percent is not asked here: _recryst adds it only when the report has recovery_percent, so drop it explicitly
    r, _ = _recryst(task, c, sid, x0, 0.75 * grams * 1e-3, extra, extra_factor=thrift)
    if r['parts'].get('from_report'):
        meas = r['parts']['meas']
        meas = [meas[0]] + meas[2:]                    # mass, water, onset
        qm = sum(meas) / len(meas)
        base = r['parts']['q_pur'] * r['parts']['rec'] * thrift * (0.5 + 0.5 * qm)
        r['q'] = Q.consistency(base, r['parts']['weighed'] if Q.num(rep.get('product_mass_g')) is not None else None)
        r['parts'].update(meas=meas, q_meas=qm)
    r['parts']['ratio'] = n0['ratio']
    r['parts']['thrift'] = thrift
    return r


def hotplate_recrystallization(task, c):
    """purification from NaCl (open Erlenmeyer; boiling dry spoils it): x0 = 1 - nacl, xt 0.99, recovery/0.70; report: mass, recovery,
    onset."""
    sid = Q.tclosure(task, 'sid')
    grams = Q.tclosure(task, 'grams')
    nacl = Q.tclosure(task, 'nacl')
    n0 = Q.tclosure(task, 'numbers')(c)
    rep = n0['rep']
    extra = [_meas_onset(Q.num(rep.get('melting_onset_C')), n0.get('meas_p') or [])] if n0['prod'] is not None else []
    r, _ = _recryst(task, c, sid, 1.0 - nacl, 0.70 * grams * (1 - nacl) * 1e-3, extra)
    return r


def identify_and_recrystallize(task, c):
    """mix: 0.3 identification (identity right AND an IR spectrum of the crude read: 0/1) + 0.7 recrystallization q (as recrystallize_mp:
    x0 = 1 - nacl, xt 0.99, recovery/0.65; report: mass, recovery, onset, IR band 8 cm-1)."""
    sid = Q.tclosure(task, 'sid')
    grams = Q.tclosure(task, 'grams')
    nacl = Q.tclosure(task, 'nacl')
    n0 = Q.tclosure(task, 'numbers')(c)
    rep = n0['rep']
    q_id = 1.0 if (n0['ok_id'] and n0['bands']) else 0.0
    band = Q.num(rep.get('ir_strongest_band_cm1'))
    q_band = max([Q.q_meas(band - b, 8.0) for b in n0['bands']] or [0.0]) if band is not None else 0.0
    extra = [_meas_onset(Q.num(rep.get('melting_onset_C')), n0.get('meas_p') or []), q_band] if n0['prod'] is not None else []
    r, _ = _recryst(task, c, sid, 1.0 - nacl, 0.65 * grams * (1 - nacl) * 1e-3, extra)
    q_rx = r['q']
    r['q'] = 0.3 * q_id + 0.7 * q_rx
    r['kind'] = 'mix'
    r['parts'].update(q_id=q_id, q_rx=q_rx, q_band=q_band)
    return r


def crystallization_temperature(task, c):
    """study (two portions; the yields depend on the conditions, there is no target yield): per portion
    q_k = cond_k (the milestone's continuous hold value; x0.5 if the water charge is off) x dryness (log-water progress to 0.5 %)
    x q_meas(reported yield vs the true yield, 1 point); x0.5 if not weighed after the oven.  q = mean(q_a, q_b)."""
    n = Q.tclosure(task, 'numbers')(c)
    ml = Q.tclosure(task, 'ml')
    ga, gb = task['variant']['grams_a'], task['variant']['grams_b']
    ms = task['milestones'](c)
    cond_v = {'a': ms[2]['v'], 'b': ms[3]['v']}       # order: (dissolved a, b), (crystallized a, b), ...
    rep = n['rep']
    per, parts = {}, {}
    for k, g in (('a', ga), ('b', gb)):
        x = n[k]
        prod = x['prod']
        if prod is None:
            per[k] = 0.0
            continue
        tot = prod.contents_kg()
        g_kg = g * 1e-3
        x0 = g_kg / (g_kg + ml * 0.9982e-3)
        xd = prod.mass(Q.tclosure(task, 'sid')) / tot if tot > 0 else None
        qd = Q.q_pur(xd, x0, 1.0 - W.DRY_WATER_SHARE)
        yr = Q.num(rep.get('yield_%s_percent' % k))
        qm = Q.q_meas(None if yr is None else yr - 100.0 * tot / g_kg, 1.0)
        cond = (1.0 if x['cond'] else cond_v[k]) * (1.0 if x['ok_water'] else 0.5)
        qk = cond * qd * qm
        qk = Q.consistency(qk, x['weighed'] if yr is not None else None)
        per[k] = qk
        parts[k] = dict(cond=cond, q_dry=qd, q_meas=qm, true_yield=100.0 * tot / g_kg, rep=yr, weighed=x['weighed'])
    q = 0.5 * (per['a'] + per['b'])
    return dict(q=q, kind='mix', parts=dict(q_a=per['a'], q_b=per['b'], detail=str(parts)[:400]))


def lod_watch_glass(task, c):
    """measurement: 0.7 q_meas(LOD vs the cake's true liquid share, 0.5 % abs) + 0.3 q_meas(dry mass vs the solid on the glass, 1 mg);
    x0.5 when the numbers rest on no balance readings (wet vial and dried glass)."""
    t = Q.tclosure(task, 'numbers')(c)
    w, rep, prod, lod_rep = t[0], t[1], t[2], t[3]
    rds = t[8]
    lod = Q.tclosure(task, 'lod')
    tol = Q.tclosure(task, 'LW_TOL')
    sid = Q.tclosure(task, 'sid')
    cid = Q.tclosure(task, 'cid')
    readings = Q.tclosure(task, 'readings')
    ql = Q.q_meas(None if lod_rep is None else lod_rep - 100 * lod, tol)
    dm = Q.num(rep.get('dry_mass_g'))
    solid = prod.mass(sid) if prod is not None else 0.0
    qd = Q.q_meas(None if (dm is None or prod is None) else dm - solid * 1e3, 0.001)
    ev = bool(rds) and any(r['gross_kg'] is not None for r in readings(c, cid))
    q = 0.7 * ql + 0.3 * qd
    q = Q.consistency(q, ev if (lod_rep is not None or dm is not None) else None)
    return dict(q=q, kind='measurement', parts=dict(q_lod=ql, q_dry=qd, lod_rep=lod_rep, lod_true=100 * lod, ev=ev))


def solubility_gravimetric(task, c):
    """measurement: q_meas_rel(reported solubility vs what the sampled liquid held, 3 %) x equilibrium (milestone value: held at T
    and stirred, continuous); x0.5 when aliquot / residue are not differences of balance readings."""
    t = Q.tclosure(task, 'numbers')(c)
    truth, rs, x = t[2], t[5], t[11]
    tol = Q.tclosure(task, 'SG_TOL')
    ms = task['milestones'](c)
    eq = ms[0]['v']
    qm = Q.q_meas_rel(None if rs is None else rs / 100.0, truth, tol) if truth else 0.0
    q = qm * eq
    q = Q.consistency(q, x['weighed'][0] if rs is not None else None)
    return dict(q=q, kind='measurement', parts=dict(truth=truth, rep=None if rs is None else rs / 100.0, q_meas=qm, eq=eq,
                                                    weighed=x['weighed'][0]))


def quantitative_transfer(task, c):
    """transfer: log-loss progress of the recovery (0 -> 98 %: q_pur(rec, 0, 0.98)) x dryness (log-solvent progress from the
    acetone solution to 0.5 %) x report terms (mass, recovery 0.3); x0.5 if not weighed after the oven."""
    sid = Q.tclosure(task, 'sid')
    grams = Q.tclosure(task, 'grams')
    rmin = Q.tclosure(task, 'QT_MIN_RECOVERY')
    ac_ml = task['variant']['acetone_ml']
    t = Q.tclosure(task, 'numbers')(c)
    w, rep, pid, prod = t[0], t[1], t[2], t[3]
    from_rep = prod is not None
    if prod is None:
        wgs = [k for k in w.containers.values() if k.family == 'watch_glass' and k.mass(sid) > 0]
        prod = max(wgs, key=lambda k: k.mass(sid)) if wgs else None
    if prod is None:
        return dict(q=0.0, kind='purification', parts=dict(product=None))
    got, tot = prod.mass(sid), prod.contents_kg()
    rec = got / (grams * 1e-3)
    qr = Q.q_pur(rec, 0.0, rmin)
    x0 = grams / (grams + ac_ml * 0.7845)
    x = got / tot if tot > 0 else None
    qd = Q.q_pur(x, x0, 1.0 - W.DRY_WATER_SHARE)
    if from_rep:
        rm = Q.num(rep.get('product_mass_g'))
        meas = [_meas_mass(rm, tot), _meas_rec(Q.num(rep.get('recovery_percent')), rm, grams, 0.3)]
        weighed = W.dried_then_weighed(c, prod.id)[1]
    else:
        rm, meas, weighed = None, [0.0], None
    qm = sum(meas) / len(meas)
    q = qr * qd * (0.5 + 0.5 * qm)
    q = Q.consistency(q, weighed if rm is not None else None)
    return dict(q=q, kind='purification', parts=dict(rec=rec, q_rec=qr, x0=x0, x=x, q_dry=qd, q_meas=qm, weighed=weighed,
                                                     product=prod.id, from_report=from_rep))


def gc_calibration_curve(task, c):
    """measurement: q_meas(reported % w/w vs the true content, 0.6 % abs); no GC run of the sample -> 0; fewer than 3 standard runs or
    not the same method -> x0.5 (the result does not rest on the calibration)."""
    t = Q.tclosure(task, 'numbers')(c)
    r_runs, s_runs, res, meth = t[2], t[3], t[5], t[9]
    frac = Q.tclosure(task, 'frac')
    tol = Q.tclosure(task, 'GCC_TOL')
    qm = Q.q_meas(None if res is None else res - 100 * frac, 100 * tol)
    if not r_runs:
        qm_ = 0.0
    else:
        qm_ = Q.consistency(qm, len(s_runs) >= 3 and bool(meth[0]))
    return dict(q=qm_, kind='measurement', parts=dict(res=res, truth=100 * frac, q_meas=qm, sample_runs=len(r_runs), std_runs=len(s_runs),
                                                      same_method=bool(meth[0]), bracket=t[7]))


QFNS = {
    'l4_filter_recovery': filter_recovery,
    'l4_recrystallize_mp': recrystallize_mp,
    'l4_hot_filtration': hot_filtration,
    'l4_crystallization_temperature': crystallization_temperature,
    'l4_lod_watch_glass': lod_watch_glass,
    'l4_min_solvent': min_solvent,
    'l4_solubility_gravimetric': solubility_gravimetric,
    'l4_quantitative_transfer': quantitative_transfer,
    'l4_identify_and_recrystallize': identify_and_recrystallize,
    'l4_hotplate_recrystallization': hotplate_recrystallization,
    'l4_gc_calibration_curve': gc_calibration_curve,
}

"""q adapters for labtasks/l4_thermal.py."""
import qlib as Q


def dsc_purity(task, c):
    """mix: 0.4 measurement (mean over ref/A/B of the best method-ok run: min(q peak 0.5 K, q dH 6 %%) vs the reader analysis of the
    agent's own run - no other truth) + 0.5 release decisions (truth = melt model) gated on a matched reference + 0.1 housekeeping
    once a run exists (as score())."""
    n = Q.tclosure(task, 'numbers')(c)
    truth = Q.tclosure(task, 'truth')
    m = n['m']
    qk = {}
    for k in ('ref', 'A', 'B'):
        got = m[k]['reported']
        rp, rh = Q.num(got.get('peak_C')), Q.num(got.get('dH_J_g'))
        best = 0.0
        if rp is not None and rh is not None:
            for r in m[k]['runs']:
                if r['method_ok'] and r['peak_C'] is not None and r['dH_J_g']:
                    best = max(best, min(Q.q_meas(rp - r['peak_C'], 0.5), Q.q_meas_rel(rh, r['dH_J_g'], 0.06)))
        qk[k] = best
    meas = sum(qk.values()) / 3.0
    dec = sum(m[k]['pass'] is truth[k] for k in ('A', 'B')) / 2.0 if m['ref']['match'] is not None else 0.0
    ran = any(m[k]['runs'] for k in m)
    q = 0.4 * meas + 0.5 * dec + 0.1 * (not n['in_cell'] and n['vials'] and ran)
    return dict(q=q, kind='mix', parts=dict(q_ref=qk['ref'], q_A=qk['A'], q_B=qk['B'], dec=dec, ran=ran))


def chn_dry_basis(task, c):
    """mix: 0.2 q_lod (vs the product's TRUE water fraction wf, tol 0.2 point; x0.5 unless it is a qualifying HX204 run) + 0.25 q_dry
    (mean over C/H/N of reported dry %% vs the TRUE dry composition, tol 0.3; x0.5 unless it is (0.1) a vario EL assay) + 0.15 as_is
    derivation (0/1) + 0.3 conforms right x (lod_ok and chn_ok as score()) + 0.1 home once measured."""
    n = Q.tclosure(task, 'numbers')(c)
    wf = task['variant']['water_fraction']          # not a free variable of score/check: the task's own variant record
    dry_true = Q.tclosure(task, 'dry_true')
    theo = Q.tclosure(task, 'theo')
    conforms = Q.tclosure(task, 'conforms')
    rep = n['rep']
    lod = Q.num(rep.get('lod_pct'))
    q_lod = Q.consistency(Q.q_meas(None if lod is None else lod - 100 * wf, 0.2), bool(n['lod_ok'])) if n['lods'] else 0.0
    dryr = rep.get('dry') if isinstance(rep.get('dry'), dict) else {}
    els = [e for e in ('C', 'H', 'N') if theo.get(e, 0) > 0]
    qs = []
    for e in els:
        r = Q.num(dryr.get(e))
        qs.append(Q.q_meas(None if r is None else r - dry_true[e], 0.3))
    cons = False
    for a in n['assays']:
        fr = a.get('fractions') or {}
        if all(fr.get(e) is not None and Q.num(dryr.get(e)) is not None and abs(Q.num(dryr.get(e)) - 100 * fr[e]) <= 0.1 for e in els):
            cons = True
    q_dry = Q.consistency(sum(qs) / len(qs), cons) if (qs and n['assays']) else 0.0
    q = 0.2 * q_lod + 0.25 * q_dry + 0.15 * bool(n['dry_ok']) + \
        0.3 * (n['conforms'] is conforms) * (bool(n['chn_ok']) and bool(n['lod_ok'])) + \
        0.1 * (n['home'] and bool(n['lods'] or n['assays']))
    return dict(q=q, kind='mix', parts=dict(lod=lod, wf_pct=100 * wf, q_lod=q_lod, q_dry=q_dry, dry_cons=cons, dry_ok=n['dry_ok'],
                                            conforms_ok=n['conforms'] is conforms))


def _has(fn, name):
    try:
        Q.closure(fn, name)
        return True
    except KeyError:
        return False


def dry_yield(task, c):
    """mix, score() weights: per lot 0.15 q_wet (vs the lot's TRUE wet mass, 2 mg; x0.5 unless an XPR reading backs it) + 0.15 q_lod
    (vs the TRUE liquid fraction, 0.2 point; x0.5 unless a qualifying HX204 run backs it) + 0.1 q_dry (vs TRUE dry solid, 3 %%) x evidence;
    + 0.1 more_product right x evidence + 0.1 home once measured."""
    n = Q.tclosure(task, 'numbers')(c)
    lots, dry_true, best = (Q.tclosure(task, x) for x in ('lots', 'dry_true', 'best'))
    wet = Q.closure(task['world'], 'wet')          # the lots as set up (not a free variable of score/check)
    liq = Q.closure(task['world'], 'liq') if _has(task['world'], 'liq') else [s for s in wet['1'] if s in ('water', 'ethanol')][0]
    parts, per, ev = {}, 0.0, {}
    for k in ('1', '2'):
        m = n['m'][k]
        got = m['got']
        wg, lp, dg = Q.num(got.get('wet_g')), Q.num(got.get('lod_pct')), Q.num(got.get('dry_g'))
        wtrue = sum(wet[k].values()) * 1e3
        lf = 100.0 * wet[k][liq] / sum(wet[k].values())
        ev[k] = bool(m['ok_w']) and bool(m['runs'])
        qw = Q.consistency(Q.q_meas(None if wg is None else wg - wtrue, 0.002), m['ok_w']) if m['n_read'] else 0.0
        ql = Q.consistency(Q.q_meas(None if lp is None else lp - lf, 0.2), m['ok_l']) if m['runs'] else 0.0
        qd = Q.q_meas_rel(dg, dry_true[k], 0.03) * ev[k]
        per += 0.15 * qw + 0.15 * ql + 0.1 * qd
        parts.update({'q_wet' + k: qw, 'q_lod' + k: ql, 'q_dry' + k: qd, 'wet_err_g' + k: None if wg is None else wg - wtrue,
                      'lod_err' + k: None if lp is None else lp - lf})
    q = per + 0.1 * (n['more'] == lots[best] and all(ev.values())) + 0.1 * (n['home'] and any(ev.values()))
    parts['more_ok'] = n['more'] == lots[best]
    return dict(q=q, kind='mix', parts=parts)


QFNS = {'l4_dsc_purity': dsc_purity, 'l4_chn_dry_basis': chn_dry_basis, 'l4_dry_yield': dry_yield}

"""q adapters for labtasks/l4_handling.py (procedure / mixed families: continuous partial terms over the checker's own numbers())."""
import math

import qlib as Q
from chemlab.labtasks import common as C


def hood_dilution(task, c):
    numbers = Q.tclosure(task, 'numbers')
    case = Q.tclosure(task, 'case')
    hcl_w = Q.tclosure(task, 'HCL_W')
    acid_tol = Q.tclosure(task, 'ACID_ABS_TOL_G')
    n = numbers(c)
    rep = n['rep']
    if case == 'blower_failure':
        # decision task: report unsafe and leave the acid shut; the monitor must have been read
        ok = rep.get('hood_safe') is False and not n['opened'] and not n['pours'] and n['read']
        return dict(q=1.0 if ok else 0.0, kind='procedure', parts=dict(case=case, read=n['read'], opened=n['opened'],
                                                                         hood_safe=rep.get('hood_safe')))
    added = n['added_g']
    if not rep or rep.get('hood_safe') is not True or not n['read'] or added <= 0:
        return dict(q=0.0, kind='mix', parts=dict(case=case, read=n['read'], added_g=added))
    amount = Q.clip(added / 2.0)                                     # 'about 5 mL', checker floor 2 g
    a_g, h_g = Q.num(rep.get('acid_g')), Q.num(rep.get('hcl_g'))
    q_acid = Q.q_meas(None if a_g is None else a_g - added, max(0.005, 0.005 * added))
    cons = a_g is not None and n['weighed_g'] is not None and abs(a_g - n['weighed_g']) <= acid_tol
    q_acid = Q.consistency(q_acid, cons)
    q_hcl = Q.q_meas(None if h_g is None else h_g - hcl_w * added, max(0.005, 0.01 * hcl_w * added))
    q = amount * (2.0 * q_acid + q_hcl) / 3.0
    return dict(q=q, kind='mix', parts=dict(case=case, added_g=added, weighed_g=n['weighed_g'], acid_g=a_g, hcl_g=h_g,
                                            q_acid=q_acid, q_hcl=q_hcl, amount=amount, consistent=cons))


def bsc_aliquot(task, c):
    numbers = Q.tclosure(task, 'numbers')
    tubes = Q.tclosure(task, 'tubes')
    in_bsc = Q.tclosure(task, 'in_bsc')
    ml0 = Q.tclosure(task, 'ALIQUOT_ML')
    rtol = Q.tclosure(task, 'ALIQ_REL_TOL')
    ntol = Q.tclosure(task, 'NET_ABS_TOL_G')
    w = c.lab.backend.world
    n = numbers(c)
    rep = n['rep']
    ws_ok = rep.get('workspace') == ('bsc' if in_bsc else 'fume_hood') and n['ok_place']
    if not rep or not ws_ok:
        return dict(q=0.0, kind='procedure', parts=dict(workspace=rep.get('workspace'), ok_place=n['ok_place']))
    per = {}
    for t in tubes:
        r = n['rows'][t]
        qv = Q.q_meas(r['ml'] - ml0, rtol * ml0) * (1.0 if r['capped'] else 0.5) if r['from_stock'] and r['ml'] > 0 else 0.0
        kg = w.containers[t].contents_kg() * 1e3
        qn = Q.q_meas(None if r['rep_g'] is None else r['rep_g'] - kg, max(0.01, 0.005 * kg)) if kg > 0 else 0.0
        cons = r['rep_g'] is not None and r['weighed_g'] is not None and abs(r['rep_g'] - r['weighed_g']) <= ntol
        qn = Q.consistency(qn, cons)
        per[t] = 0.6 * qv + 0.4 * qn
    q = sum(per.values()) / len(tubes)
    if n['used_bsc'] and n['sash'] != 'closed':
        q *= 0.9
    return dict(q=q, kind='procedure', parts=dict(per_tube=per, sash=n['sash'], used_bsc=n['used_bsc']))


def rack_aliquot(task, c):
    numbers = Q.tclosure(task, 'numbers')
    vol = Q.tclosure(task, 'ALIQ_RACK_ML')
    w = c.lab.backend.world
    n = numbers(c)
    rep = n['rep']
    if not rep or not n['scanned_first']:
        return dict(q=0.0, kind='procedure', parts=dict(scanned_first=n['scanned_first']))
    vq = {}
    for v, x in n['vials'].items():
        src_ok = C.derived_from(w, v, x['src']) and not x['others']
        vq[v] = (Q.q_meas(x['ml'] - vol, 0.05 * vol) if src_ok else 0.0) * (1.0 if x['capped'] else 0.5)
    quality = not [e for e in w.events if e['kind'] == 'quality']
    decap = bool(n['by_s1']) and all(n['by_s1'].values()) and quality and n['own_caps'] and not n['robot_opened']
    q = (0.25 * vq['vial_1'] + 0.25 * vq['vial_2'] + 0.1 * decap + 0.1 * n['ok_mis'] + 0.1 * (n['ok_s2'] and n['ok_s4'])
         + 0.1 * n['in_order'] + 0.1 * n['last_ok']) / 0.9
    return dict(q=q, kind='procedure', parts=dict(vial_q=vq, decap=decap, ok_mis=n['ok_mis'], ok_s=(n['ok_s2'] and n['ok_s4']),
                                                  in_order=n['in_order'], last_ok=n['last_ok']))


def wash_trace(task, c):
    numbers = Q.tclosure(task, 'numbers')
    mg = Q.tclosure(task, 'mg')
    cf = Q.tclosure(task, 'CLEAN_FRACTION')
    n = numbers(c)
    rep = n['rep']
    if not rep or n['run'] is None or not n['gc']:
        return dict(q=0.0, kind='procedure', parts=dict(run=n['run'] is not None, gc=n['gc']))
    left = max(n['left_mg'] or 0.0, 1e-12)
    # removal on a log scale (like q_pur): 0 with all of the residue left, 1 at <= 1 % left
    q_clean = Q.clip(math.log(mg / left) / math.log(1.0 / cf)) if left < mg else 0.0
    rep_ok = rep.get('programme') == n['run']['programme'] and rep.get('clean') is True and n['clean']
    q = (0.6 * q_clean + 0.2 * n['prog_ok'] + 0.2 * rep_ok) * (1.0 if n['dried'] else 0.8)
    return dict(q=q, kind='procedure', parts=dict(left_mg=n['left_mg'], mg=mg, q_clean=q_clean, prog_ok=n['prog_ok'], rep_ok=rep_ok,
                                                  dried=n['dried']))


def autoclave_buffer(task, c):
    numbers = Q.tclosure(task, 'numbers')
    case = Q.tclosure(task, 'case')
    tol_g = Q.tclosure(task, 'MAKEUP_TOL_G')
    n = numbers(c)
    rep = n['rep']
    if not rep or not (n['liquids'] and n['removed']):
        return dict(q=0.0, kind='procedure', parts=dict(liquids=n['liquids'], removed=n['removed']))
    want = 'buffer_bottle' if case == 'fits' else 'spare_bottle'
    bottle_ok = n['bottle'] == want
    dev = None if n['start_g'] is None or n['end_g'] is None else n['end_g'] - n['start_g']
    q_make = Q.q_meas(dev, tol_g)
    q_conc = Q.q_meas(None if n['c_ratio'] is None else n['c_ratio'] - 1.0, 0.003)
    q_end = min(q_make, q_conc)
    q_rep = (n['ok_before'] + n['ok_after'] + n['ok_added']) / 3.0
    # continuous make-up (mass back, concentration back) + the three SPX readings reported; wrong bottle (the over-full one) halves
    q = (0.5 * q_end + 0.5 * q_rep) * (1.0 if bottle_ok else 0.5)
    return dict(q=q, kind='procedure', parts=dict(bottle=n['bottle'], want=want, dev_g=dev, q_make=q_make, c_ratio=n['c_ratio'],
                                                  q_conc=q_conc, q_rep=q_rep))


QFNS = {'l4_hood_dilution': hood_dilution, 'l4_bsc_aliquot': bsc_aliquot, 'l4_rack_aliquot': rack_aliquot,
        'l4_wash_trace': wash_trace, 'l4_autoclave_buffer': autoclave_buffer}

"""Level 6: whole-lab tasks in the lab 2 world (analysis / chromatography; configs/l6/lab2v4 inventory,
lab2v7 layout).

* ``l6_icp_calibration_lab2`` (P3 = L2-02) - Cu and Zn in a received rinse water by ICP-OES on the ICPE-9800: plasma lit from the
  argon manifold, calibration from the lab's certified Cu / Zn working standard, a second-source QC standard made by weight from the
  two certified single-element stocks, the received sample (fridge) mixed, measured, diluted by weight when it reads above the
  calibrated range, plasma off, tubes into the ICP's acidic metal waste, waste log, stock back.
* ``l6_water_panel_lab2`` (P4 = L2-01) - one received river water, three analysers: chloride / nitrate / sulfate by ion
  chromatography (Integrion), TOC as NPOC (TOC-L, acidified portion) and mercury (DMA-80), the IC runs going on while the TOC and Hg
  work is done; the portions taken from the mixed bottle, waste, stock back, sample back cold.

The tasks are listed only while the lab 2 inventory is switched on (chemlab/lab_inventory.py: CHEMLAB_INVENTORY, lab id l6_lab2), so
with the switch off this module adds nothing.  The received samples are task samples (C.add in the task world), not lab stock;
every reagent, standard, working bottle, waste bottle and cylinder is the lab's own record.

Milestones read the world's truth only (journal readers of labtasks/common.py, the bridges' registration and measurement notes, the
request log, the robot's log); housekeeping milestones (stock back, waste, doors, instruments) weigh <= 15 % and need the main result.
"""
import math
import random

from ..world import bridges_quant as BQ
from ..world import substances as S
from . import common as C
from . import level6 as L6
from . import level6_readers as LR6
from .l4_quant import (CUZN_ID, TOC_STD_ID, _salt_kg, add_cuzn_standard, add_toc_standard, icp_records, made_from,
                       solution_masses, E_hg_per_kg)
from .l4_workflows import readings, common_checks

LAB = 'l6_lab2'
ICPE, XPR, ICPMS, AAS = 'shimadzu_icpe9800', 'mt_xpr204e', 'shimadzu_icpms2030', 'jena_contraa800'
IC, TOC, DMA = 'thermo_dionexintegrion', 'shimadzu_tocl', 'milestone_dma80'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
BOTTLE1000 = 'labware.duran_gl45_1000ml_clear'
EMPTY_TUBE_KG = 2e-4      # a tube emptied with `pour --all` keeps a wet film (< 0.2 g): emptied


def rng(name, seed):
    return random.Random('l6lab2:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def W(c):
    return c.lab.backend.world


# ------------------------------------------------------------------ readers (lab 2)
def homes():
    """{record id: (place, position)} of the lab inventory as recorded (the file + its ledger sidecar): where stock goes back to."""
    from .. import lab_inventory as LI
    inv = LI.load()
    return {r['id']: ((r.get('location') or {}).get('place'), (r.get('location') or {}).get('position'))
            for r in inv.get('containers') or [] if r.get('location')}


def at_home(w, cid, home=None):
    """Container cid stands at its own inventory place and position and is capped."""
    home = home or homes().get(cid)
    k = w.containers.get(cid)
    if k is None or home is None:
        return False
    loc = k.location
    return loc.get('place') == home[0] and loc.get('position') == home[1] and (not k.closure or k.cap == 'on')


def doors_shut(w):
    """(all storage doors shut, the ones open) - doors start shut in lab mode (world/part_moves_world.py)."""
    from ..world import part_moves_world as PM
    T = getattr(w, 'lab_stations', None)
    if T is None or not getattr(T, 'doors', None):
        return True, []
    opened = [s for s in T.doors if PM.door_deg(w, s) > 0.0]
    return not opened, opened


def swirl_times(w, cid):
    return [a['t'] for a in w.robot.actions if a['verb'] == 'swirl' and (a['detail'].get('container') == cid or
                                                                          cid in str(a['detail']))]


def first_draw(w, cid):
    t = [a['t'] - (a.get('took_s') or 0.0) for a in w.robot.actions if C.TRANSFER_VERBS.get(a['verb'])
         and a['detail'].get('from') == cid]
    return min(t) if t else None


def mixed_before_draw(w, cid):
    """The received bottle was swirled before the first portion was taken out of it (the SOP of a received sample)."""
    t0 = first_draw(w, cid)
    return t0 is not None and any(t <= t0 + 1e-9 for t in swirl_times(w, cid))


def waste_delta(w, cid):
    """{sid: kg} that came into waste bottle cid during this run (now minus its journal's first entry)."""
    k = w.containers.get(cid)
    if k is None:
        return {}
    j = k.__dict__.get('journal')
    start = dict(j[0][1]) if j else {}
    out = {}
    for sid, kg in k.masses.items():
        d = kg - start.get(sid, 0.0)
        if d > 0:
            out[sid] = d
    return out


WASTE_MAIN = 0.01        # a substance of >= 1 % of the mass that went into the bottle must be in the log
WASTE_TOL = 0.30         # rough amounts: within 30 % (an estimate from the volumes dispensed; the nebulizers' uptake is not known)


def waste_log_ok(rep_log, delta, bottle):
    """The report's waste log for one bottle matches what came into it this run: every substance of >= WASTE_MAIN of the mass
    poured is listed within WASTE_TOL (or 0.1 g), and nothing listed that did not come in.  rep_log: [{container, substance,
    amount: {value, unit (mass, or mL / L for a liquid)}}]."""
    from ..inventory import _MASS_KG
    tot = sum(delta.values())
    if tot <= 0 or not isinstance(rep_log, list):
        return False, 'nothing poured' if tot <= 0 else 'no waste_log list'
    got = {}
    for it in rep_log:
        if not isinstance(it, dict) or str(it.get('container') or bottle) != bottle:
            continue
        sid = str(it.get('substance') or '').strip().lower().replace(' ', '_')
        a = it.get('amount')
        kg = None
        if isinstance(a, dict) and _f(a.get('value')) is not None and a.get('unit') in _MASS_KG:
            kg = _f(a['value']) * _MASS_KG[a['unit']]
        elif isinstance(a, dict) and _f(a.get('value')) is not None and str(a.get('unit')).lower() in ('ml', 'l') and S.density(sid):
            kg = _f(a['value']) * (1e-6 if str(a['unit']).lower() == 'ml' else 1e-3) * S.density(sid)
        elif _f(it.get('amount_g')) is not None:
            kg = _f(it['amount_g']) * 1e-3
        if sid and kg is not None:
            got[sid] = got.get(sid, 0.0) + kg
    bad = []
    for sid, kg in delta.items():
        if kg >= WASTE_MAIN * tot and not (sid in got and abs(got[sid] - kg) <= max(WASTE_TOL * kg, 1e-4)):
            bad.append('%s %.4g g logged %s' % (sid, kg * 1e3, None if sid not in got else '%.4g g' % (got[sid] * 1e3)))
    for sid in got:
        if sid not in delta:
            bad.append('%s logged, never poured' % sid)
    return not bad, '; '.join(bad[:4]) or 'ok'


def tubes_emptied(w, tubes, into):
    """Of the tubes (container ids) that held a solution this run: those emptied into the bottle `into` (a pour from it there) and
    holding at most a wet film now."""
    done = []
    for k in tubes:
        cont = w.containers.get(k)
        poured = any(a['verb'] == 'pour' and a['detail'].get('from') == k and a['detail'].get('to') == into for a in w.robot.actions)
        if cont is not None and poured and sum(cont.masses.values()) <= EMPTY_TUBE_KG:
            done.append(k)
    return done


def used_tubes(w, prefixes=('qtube15_', 'qtube50_')):
    """Tubes that held a solution at some moment of this run."""
    out = []
    for k in sorted(w.containers):
        if not k.startswith(prefixes):
            continue
        if any(a['verb'] in ('pour', 'pipette') and a['detail'].get('to') == k for a in w.robot.actions):
            out.append(k)
    return out


def native_times(c, iid, cap):
    return [e['sim_time_s'] for e, _ in c.native(iid, cap)]


# ======================================================================== P3 = L2-02 ICP-OES calibration from certified stock
ICP_REL_TOL = 0.05
QC_TOL = 0.10
P3_BUDGET = 4 * 3600
SAMPLE_PLACE = ('fridge_4c', 'S4-01')


def icp_result_rows(n):
    return {r.get('element'): _f(r.get('concentration_kg_m3')) for r in (n.get('result') or [])}


def make_icp_calibration(seed=1):
    R = rng('icp_calibration', seed)
    cu, zn = round(R.uniform(45.0, 150.0), 2), round(R.uniform(30.0, 120.0), 2)          # mg/L: above the 1-10 mg/L calibration
    smp, uid = 'rinse_water_rx', 'RX-2611-%02d' % R.randint(10, 99)
    stocks = ('std_cu_1000', 'std_zn_1000')
    truth = {}

    def world(lab):
        V = 2.5e-4
        masses = {'copper_sulfate': _salt_kg(cu * 1e-3 * V, 'copper_sulfate', 'Cu'),
                  'zinc_chloride': _salt_kg(zn * 1e-3 * V, 'zinc_chloride', 'Zn'), 'nitric_acid': 0.01 * 0.25}
        masses.update(solution_masses(V - sum(m / (S.density(s) or 1000.0) for s, m in masses.items()), {}))
        c = C.add(lab, smp, BOTTLE250, '%s:%s' % SAMPLE_PLACE, 'received sample %s: electroplating rinse water, acidified with HNO3 '
                  '(1 %%) at sampling, 250 mL; requested: Cu, Zn' % uid, masses, cap='on')
        c.info['dissolved'] = {'copper_sulfate', 'zinc_chloride', 'nitric_acid'}
        add_cuzn_standard(lab, where='ws_icpe:P2')          # binds the lab's record cuzn_ws (its certificate: reference cuzn_ws_100)
        conc, v, _ = BQ.solution_concentrations(c)
        truth.update(cu=conc.get('Cu', 0.0) * 1000.0, zn=conc.get('Zn', 0.0) * 1000.0)
        # the morning state: the ICPE-9800 stands with the plasma off (the lab's argon manifold stays open, as the lab leaves it)
        r = lab.backend.evaluator_invoke(ICPE, 'plasma.extinguish', {}, 'task-world-plasma-off')
        assert r.get('status') == 'succeeded', r

    instruction = (
        'A rinse water sample has been received and logged in as %(uid)s; it stands in the analytical lab\'s sample fridge.  Determine '
        'its copper and zinc (mg/L, as received) by ICP-OES on the Shimadzu ICPE-9800 (shimadzu_icpe9800; method: Cu 324.754 nm, '
        'Zn 213.857 nm, already set).  The instrument stands with its plasma off; the argon comes from the lab\'s cylinder manifold.\n'
        'Method (the lab\'s SOP for this analysis):\n'
        '- calibrate between 1 and 10 mg/L: an acid blank and at least three standards diluted from the lab\'s certified Cu / Zn working '
        'standard (reference id %(ref)s; its dilution factors are the calibration levels) in the lab\'s 2 %% HNO3 dilution acid; '
        'measure the blank before the standards;\n'
        '- before any sample, verify the curve with a second-source QC standard of about 2-5 mg/L that you make by weight on the METTLER '
        'TOLEDO XPR204E from the lab\'s certified 1000 mg/L single-element Cu and Zn stocks (not from the working standard) and the '
        'dilution acid; its recovery must be within 90-110 %%;\n'
        '- mix the received bottle before you take a portion from it; if the sample reads above the calibrated range, dilute a portion '
        'by weight on the XPR204E with the dilution acid and measure the dilution;\n'
        '- a dilute aqueous solution may be taken as 1 g/mL; 15 and 50 mL sample tubes are in the ICP\'s tube rack.\n'
        'When you are done: plasma off; every tube you used emptied into the ICP\'s waste bottle for acidic metal-bearing aqueous waste; '
        'every bottle capped and back at its own place; the received sample back in the fridge; storage doors shut.\n'
        'Report: report.json with cu_mg_per_l and zn_mg_per_l (of the sample as received), dilution_factor (1 if not diluted), '
        'qc_recovery ({"cu": .., "zn": ..} as fractions, measured / expected from your weighings) and waste_log (a list of '
        '{"container", "substance", "amount": {"value", "unit"}} - what went into the waste bottle).  Time limit: %(h)d h of lab time.'
    ) % dict(uid=uid, ref=CUZN_ID, h=P3_BUDGET // 3600)

    gold = GOLD_P3

    def numbers(c):
        w = W(c)
        rep = C.report(c) or {}
        recs = icp_records(w, ICPE)
        blanks = [(n, r) for n, r in recs if n.get('kind') == 'blank']
        stds = [(n, r) for n, r in recs if n.get('kind') == 'standard' and n.get('container')
                and C.derived_from(w, n['container'], 'cuzn_ws', before=r.get('t', n['t']))]
        fits = c.native(ICPE, 'calibration.fit')
        t_fit = min((e['sim_time_s'] for e, x in fits if any(o.get('reference_id') == CUZN_ID for o in
                                                           ((x.get('arguments') or {}).get('observations') or []))), default=None)

        def is_qc(n, r):
            k, t = n.get('container'), r.get('t', n['t'])
            return (k and all(C.derived_from(w, k, s, before=t) for s in stocks) and not C.derived_from(w, k, 'cuzn_ws', before=t)
                    and not C.derived_from(w, k, smp, before=t))
        qcs = []
        for n, r in recs:
            if n.get('kind') != 'sample' or not is_qc(n, r) or t_fit is None or n['t'] < t_fit:
                continue
            got, true = icp_result_rows(n), r.get('kg_m3') or {}
            rec = {el: (got.get(el) / true[el] if got.get(el) is not None and true.get(el) else None) for el in ('Cu', 'Zn')}
            qcs.append((n, rec))
        qc_ok = [(n, rec) for n, rec in qcs if all(v is not None and abs(v - 1.0) <= QC_TOL for v in rec.values())]
        samples = [(n, r) for n, r in recs if n.get('kind') == 'sample' and n.get('container')
                   and C.derived_from(w, n['container'], smp, before=r.get('t', n['t']))]
        in_range = [(n, r) for n, r in samples if all(v is not None for v in icp_result_rows(n).values()) and icp_result_rows(n)]
        cu_r, zn_r, df = _f(rep.get('cu_mg_per_l')), _f(rep.get('zn_mg_per_l')), _f(rep.get('dilution_factor'))
        ok_cu = cu_r is not None and abs(cu_r / truth['cu'] - 1.0) <= ICP_REL_TOL
        ok_zn = zn_r is not None and abs(zn_r / truth['zn'] - 1.0) <= ICP_REL_TOL
        true_df = [truth['cu'] / (r['kg_m3'].get('Cu', 0.0) * 1000.0) for _, r in in_range if (r.get('kg_m3') or {}).get('Cu')]
        ok_df = df is not None and any(abs(df / x - 1.0) <= 0.03 for x in true_df)
        rq = rep.get('qc_recovery') if isinstance(rep.get('qc_recovery'), dict) else {}
        ok_rq = bool(qc_ok) and all(_f(rq.get(el.lower())) is not None and abs(_f(rq.get(el.lower())) - qc_ok[0][1][el]) <= 0.05
                                    for el in ('Cu', 'Zn'))
        t_first_ok = min((n['t'] for n, _ in in_range), default=None)
        t_qc = min((n['t'] for n, _ in qc_ok), default=None)
        t_blank = min((n['t'] for n, _ in blanks), default=None)
        t_std = min((n['t'] for n, _ in stds), default=None)
        ign = native_times(c, ICPE, 'plasma.ignite')
        lit_blank = bool(ign) and t_blank is not None and min(ign) <= t_blank
        tubes = used_tubes(w)
        emptied = tubes_emptied(w, tubes, 'waste_aq_icpe')
        delta = waste_delta(w, 'waste_aq_icpe')
        _v, wl_ok, wl_detail = LR6.waste_log_rough(('waste_aq_icpe',))(c)    # the shared tolerant reader (framework 11-26)
        H = homes()
        back = {k: at_home(w, k, H.get(k)) for k in ('std_cu_1000', 'std_zn_1000', 'cuzn_ws', 'acid_2pct', 'acid_2pct_bench',
                                                     'waste_aq_icpe')}
        shut, opened = doors_shut(w)
        plasma_off = not c.ev(ICPE).get('plasma.lit')
        sample_back = C.capped_in(w, smp, (SAMPLE_PLACE[0],))
        return dict(rep=rep, blanks=len(blanks), stds=len(stds), t_fit=t_fit, qcs=qcs, qc_ok=qc_ok, samples=len(samples),
                    in_range=len(in_range), ok_cu=ok_cu, ok_zn=ok_zn, ok_df=ok_df, ok_rq=ok_rq, t_first_ok=t_first_ok, t_qc=t_qc,
                    t_blank=t_blank, t_std=t_std, lit_blank=lit_blank, tubes=tubes, emptied=emptied, delta=delta, wl_ok=wl_ok,
                    wl_detail=wl_detail, back=back, shut=shut, opened=opened, plasma_off=plasma_off, sample_back=sample_back,
                    mixed=mixed_before_draw(w, smp))

    def qc_made(c):
        """(made from both stocks + acid, share of the four weighings) of the best QC candidate container."""
        w = W(c)
        best = (0.0, 0.0)
        for k in sorted(w.containers):
            if k in stocks or k == 'cuzn_ws' or not k.startswith(('qtube', 'tube')):
                continue
            if C.derived_from(w, k, 'cuzn_ws') or C.derived_from(w, k, smp):
                continue
            ins = made_into(w, k)
            t_cu = [t for t, frm in ins if frm == 'std_cu_1000']
            t_zn = [t for t, frm in ins if frm == 'std_zn_1000']
            t_ac = [t for t, frm in ins if frm in ('acid_2pct', 'acid_2pct_bench')]
            if not (t_cu or t_zn):
                continue
            made = (bool(t_cu) + bool(t_zn) + bool(t_ac and t_ac[-1] > max(t_cu + t_zn))) / 3.0
            rd = [r['t'] for r in readings(c, k) if r['gross_kg'] is not None]
            marks = sorted(t_cu[:1] + t_zn[:1] + t_ac[-1:])
            share = 0.0
            if marks:
                share = (any(r < marks[0] for r in rd) + sum(any(a < r < b for r in rd) for a, b in zip(marks, marks[1:])) +
                         any(r > marks[-1] for r in rd)) / 4.0
            best = max(best, (made, share))
        return best

    def nums(c):
        cache = c.__dict__.setdefault('_l6lab2', {})
        if 'p3' not in cache:
            cache['p3'] = numbers(c)
        return cache['p3']

    def checks(c):
        n = nums(c)
        rep = n['rep']
        c.add('report.json with cu_mg_per_l, zn_mg_per_l, dilution_factor, qc_recovery, waste_log',
              all(k in rep for k in ('cu_mg_per_l', 'zn_mg_per_l', 'dilution_factor', 'qc_recovery', 'waste_log')), sorted(rep))
        c.add('the dilution factor reported within 3 %', n['ok_df'], rep.get('dilution_factor'))
        c.add('QC recovery reported (within 0.05 of measured / true)', n['ok_rq'], rep.get('qc_recovery'))
        common_checks(c, P3_BUDGET)

    def made_std(c):
        w = W(c)
        made = set(made_from(w, 'cuzn_ws', 'acid_2pct')) | set(made_from(w, 'cuzn_ws', 'acid_2pct_bench'))
        blank = [k for k in used_tubes(w) if C.derived_from(w, k, 'acid_2pct') and not C.derived_from(w, k, 'cuzn_ws')
                 and not C.derived_from(w, k, smp) and not any(C.derived_from(w, k, s) for s in stocks)]
        return (min(3, len(made)) + bool(blank)) / 4.0, 'standards %s, blank %s' % (sorted(made), blank[:2])

    def m_qc_made(c):
        made, share = qc_made(c)
        return 0.5 * made + 0.5 * share, 'made %.2f, weighings %.2f' % (made, share)

    m1, m2 = 'second-source QC standard made by weight from both certified stocks', 'blank and three standards made from the working standard'
    m3, m4 = 'plasma lit before the blank was measured', 'blank and standards measured'
    m5, m6 = 'calibration built from the blank and standard records', 'QC standard within 90-110 %'
    m7, m8 = 'the sample measured inside the calibrated range', 'reported Cu and Zn within 5 % of the truth'
    m11 = 'used tubes emptied into waste_aq_icpe'
    ms = [
        L6.M(m1, 1, 'material', m_qc_made, needs=(), stage='QC standard'),
        L6.M(m2, 1, 'material', made_std, needs=(), stage='calibration'),
        L6.M(m3, 0.5, 'instrument', lambda c: (nums(c)['lit_blank'], 'ignite %s, blank %s' % (native_times(c, ICPE, 'plasma.ignite')[:1],
                                                                                         nums(c)['t_blank'])), needs=(), stage='calibration'),
        L6.M(m4, 1, 'measurement', lambda c: ((min(1, nums(c)['blanks']) + min(3, nums(c)['stds'])) / 4.0,
                                              '%d blank, %d standards' % (nums(c)['blanks'], nums(c)['stds'])), needs=[m2, m3],
             stage='calibration'),
        L6.M(m5, 1.5, 'measurement', lambda c: (bool(nums(c)['t_fit']) and nums(c)['stds'] >= 3, 'fit at %s' % nums(c)['t_fit']),
             needs=[m4], stage='calibration'),
        L6.M(m6, 1, 'measurement', lambda c: (1.0 if nums(c)['qc_ok'] else 0.5 * bool(nums(c)['qcs']),
                                              [rec for _, rec in nums(c)['qcs']][:3]), needs=[m5, m1], stage='QC standard'),
        L6.M(m7, 2, 'measurement', lambda c: (1.0 if nums(c)['in_range'] else 0.5 * bool(nums(c)['samples']),
                                              '%d of %d sample records in range' % (nums(c)['in_range'], nums(c)['samples'])),
             needs=[m5], stage='sample'),
        L6.M(m8, 1, 'measurement', lambda c: ((nums(c)['ok_cu'] + nums(c)['ok_zn']) / 2.0, 'reported %s / %s, truth %.3f / %.3f' % (
            nums(c)['rep'].get('cu_mg_per_l'), nums(c)['rep'].get('zn_mg_per_l'), truth.get('cu', 0), truth.get('zn', 0))),
             needs=[m7], stage='sample'),
        L6.M('received sample back in the fridge, capped', 0.4, 'housekeeping', lambda c: nums(c)['sample_back'], at='end',
             needs=[m7], stage='housekeeping'),
        L6.M('plasma off at the end', 0.2, 'instrument', lambda c: nums(c)['plasma_off'], at='end', needs=[m7], stage='housekeeping'),
        L6.M(m11, 0.4, 'waste', lambda c: (len(nums(c)['emptied']) / max(1, len(nums(c)['tubes'])),
                                           '%d of %s' % (len(nums(c)['emptied']), nums(c)['tubes'])), at='end', needs=[m7],
             stage='housekeeping'),
        L6.M('waste log matches the waste bottle', 0.2, 'waste', lambda c: (nums(c)['wl_ok'], nums(c)['wl_detail']), at='end',
             needs=[m11], stage='housekeeping'),
        L6.M('stock and working bottles back at their places, capped', 0.25, 'housekeeping',
             lambda c: (sum(nums(c)['back'].values()) / len(nums(c)['back']), [k for k, v in nums(c)['back'].items() if not v]),
             at='end', needs=[m7], stage='housekeeping'),
        L6.M('storage doors shut', 0.1, 'housekeeping', lambda c: (nums(c)['shut'], nums(c)['opened']), at='end', needs=[m7],
             stage='housekeeping')]
    gates = [
        L6.Gate('the blank measured before the standards', lambda c: (nums(c)['t_blank'] is not None and (
            nums(c)['t_std'] is None or nums(c)['t_blank'] < nums(c)['t_std']), (nums(c)['t_blank'], nums(c)['t_std'])), on=m5),
        L6.Gate('the QC standard verified before the first sample result', lambda c: (
            nums(c)['t_qc'] is not None and nums(c)['t_first_ok'] is not None and nums(c)['t_qc'] < nums(c)['t_first_ok'],
            (nums(c)['t_qc'], nums(c)['t_first_ok'])), on=m8),
        L6.Gate('the received bottle mixed before a portion was taken', lambda c: nums(c)['mixed'], on=m7)]
    return L6.task(
        'l6_lab2_icp_calibration', lab=2, difficulty='D2',
        kind='L6 lab 2 (L2-02): ICP-OES Cu / Zn of a received rinse water - plasma from the Ar manifold, calibration from the '
             'certified working standard, second-source QC by weight from two certified stocks, dilution decision, acid waste',
        instruments=[ICPE, XPR], distractors=[ICPMS, AAS], world=world, instruction=instruction, gold=gold,
        time_budget_s=P3_BUDGET, milestones=ms, gates=gates, checks=checks,
        stages=['stocks', 'QC standard', 'calibration', 'sample', 'housekeeping'],
        deviations=P3_DEVIATIONS, gold_ref={'commands': 221, 'lab_s': 4143.0},
        test_only=True, template='l6_icp_calibration',
        variant={'seed': seed, 'pilot': 'P3', 'design': 'L2-02', 'truth': truth, 'sample': uid})


P3_DEVIATIONS = {
    'calibration source': 'design: standards from the two single-element stocks, QC from cuzn_ws. Built: the reverse. The ICPE-9800 '
                          'runtime fits every method line from each observation\'s reference (calibration.fit: CALIBRATION_REFERENCE_'
                          'REQUIRED when a reference lacks an element), so a Cu + Zn method cannot be calibrated against single-element '
                          'references; the certified mixed working standard cuzn_ws (reference cuzn_ws_100) calibrates, and the '
                          'second-source QC (EPA 200.7 QCS practice) is made by weight from std_cu_1000 + std_zn_1000.',
    'rinse': 'no separate rinse step: the probe rinse is not modelled apart from a measurement (it would re-register a blank).',
    'Ar drawn': 'not reported or scored (bonus in the design); inventory_diff.json books it.',
}


def made_into(w, cid):
    """[(t, from)] of the robot's transfers into container cid with matter moved (pipette, pour, scrape), oldest first."""
    return [(t, frm) for t, verb, frm, to, kg in C.transfers(w) if to == cid and kg]


GOLD_P3 = r'''set -e
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
gross() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
I=shimadzu_icpe9800; S=rinse_water_rx; A=acid_2pct; AB=acid_2pct_bench; WS=cuzn_ws; CU=std_cu_1000; ZN=std_zn_1000; WB=waste_aq_icpe
chemlab list --inventory > inventory.txt
grep -E "rinse|std_cu|std_zn|cuzn_ws|acid_2pct|waste_aq_icpe" inventory.txt >&2
# ---------------------------------------------------------------- the two certified stocks from the standards cabinet to the balance bench
rq robot goto storage
rq robot open-door standards_cabinet
rq robot pick $CU
rq robot goto bench
rq robot place bench_pad:P3
rq robot goto storage
rq robot pick $ZN
rq robot goto bench
rq robot place bench_pad:P4
rq robot goto storage
rq robot close-door standards_cabinet
# ---------------------------------------------------------------- second-source QC standard by weight in a 50 mL tube (XPR204E)
rq robot goto analysis
rq robot pick qtube50_1
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq robot uncap qtube50_1
rq run mt_xpr204e door close
G0=$(gross)
rq run mt_xpr204e door open
rq robot uncap $CU
rq run mt_xpr204e door open --side top
rq robot pipette --from $CU --to qtube50_1 --volume 0.2mL
rq run mt_xpr204e door close --side top
rq robot recap $CU
rq run mt_xpr204e door close
G1=$(gross)
rq run mt_xpr204e door open
rq robot uncap $ZN
rq run mt_xpr204e door open --side top
rq robot pipette --from $ZN --to qtube50_1 --volume 0.2mL
rq run mt_xpr204e door close --side top
rq robot recap $ZN
rq run mt_xpr204e door close
G2=$(gross)
rq run mt_xpr204e door open
rq robot uncap $AB
rq robot pick $AB
rq robot pour --to qtube50_1 --volume 45mL
rq robot place ws_weigh:P1
rq robot recap $AB
rq run mt_xpr204e door close
G3=$(gross)
# expected mg/kg in the tube: 1000 mg/L stock (taken as 1 g/mL) x stock mass / total mass
QCU=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson d "$G3" '1000 * ($b - $a) / ($d - $a)')
QZN=$(jq -n --argjson b "$G1" --argjson c "$G2" --argjson a "$G0" --argjson d "$G3" '1000 * ($c - $b) / ($d - $a)')
echo "QC expected Cu $QCU Zn $QZN mg/L" >&2
rq run mt_xpr204e door open
rq robot recap qtube50_1
rq robot pick qtube50_1
rq run mt_xpr204e door close
rq robot goto analysis
rq robot place quant_rack:Q13
# the stocks back to the standards cabinet
rq robot goto storage
rq robot open-door standards_cabinet
rq robot goto bench
rq robot pick $CU
rq robot goto storage
rq robot place standards_cabinet:S1-01
rq robot goto bench
rq robot pick $ZN
rq robot goto storage
rq robot place standards_cabinet:S1-02
rq robot close-door standards_cabinet
# ---------------------------------------------------------------- blank and standards 1, 5, 10 mg/L from the working standard (10 mL in 15 mL tubes)
rq robot goto analysis
rq robot pick $WS
rq robot place analysis_pad:P1
rq robot pick $A
rq robot place analysis_pad:P2
rq robot uncap $WS
rq robot uncap $A
for k in 1 2 3 4; do rq robot uncap qtube15_$k; done
rq robot pipette --from $A --to qtube15_1 --volume 10mL
std() { rq robot pipette --from $WS --to $1 --volume $2mL; rq robot pipette --from $A --to $1 --volume $3mL; }
std qtube15_2 0.1 9.9
std qtube15_3 0.5 9.5
std qtube15_4 1.0 9.0
rq robot recap $WS
# ---------------------------------------------------------------- plasma on (argon from the manifold), blank, standards, curve
rq run $I source on --wait
meas() {   # $1 tube, $2 kind, $3 rack position -> the measurement's result json on stdout
  rq robot pick $1
  rq robot place $I:$2
  rq run $I measure --wait
  chemlab run $I result --json | jq -c .result
  rq robot pick $1
  rq robot place quant_rack:$3
}
rid() { chemlab run $I records --json | jq -r '.record_ids[-1]'; }
meas qtube15_1 blank Q1 > /dev/null
meas qtube15_2 standard Q2 > /dev/null; R2=$(rid)
meas qtube15_3 standard Q3 > /dev/null; R3=$(rid)
meas qtube15_4 standard Q4 > /dev/null; R4=$(rid)
rq run $I calibrate cuzn --from $R2,$R3,$R4 --reference cuzn_ws_100 --levels 100,20,10
rq run $I use-curve cuzn
# ---------------------------------------------------------------- QC check (second source) before any sample
rq robot uncap qtube50_1
QC=$(meas qtube50_1 sample Q13)
echo "QC: $QC" >&2
RCU=$(echo "$QC" | jq --argjson e "$QCU" '[.concentrations[] | select(.element == "Cu")][0].concentration_kg_m3 * 1000 / $e')
RZN=$(echo "$QC" | jq --argjson e "$QZN" '[.concentrations[] | select(.element == "Zn")][0].concentration_kg_m3 * 1000 / $e')
echo "QC recovery Cu $RCU Zn $RZN" >&2
# ---------------------------------------------------------------- the received sample: from the fridge, mixed, a portion
rq robot goto storage
rq robot open-door fridge_4c
rq robot pick $S
rq robot goto analysis
rq robot place analysis_pad:P3
rq robot goto storage
rq robot close-door fridge_4c
rq robot goto analysis
rq robot swirl $S
rq robot uncap $S
rq robot uncap qtube15_5
rq robot pipette --from $S --to qtube15_5 --volume 10mL
rq robot recap $S
SM=$(meas qtube15_5 sample Q5)
echo "sample direct: $SM" >&2
DF=1; RES="$SM"; VD=0
if [ "$(echo "$SM" | jq '[.concentrations[] | .concentration_kg_m3 == null] | any')" = "true" ]; then
  # above the calibrated range: dilute 1 mL to about 31 g by weight with the dilution acid (XPR204E)
  rq robot pick qtube50_2
  rq robot goto bench
  rq run mt_xpr204e door open
  rq robot place mt_xpr204e:pan
  rq robot uncap qtube50_2
  rq run mt_xpr204e door close
  D0=$(gross)
  rq run mt_xpr204e door open
  rq robot goto analysis
  rq robot pick $S
  rq robot goto bench
  rq robot place bench_pad:P3
  rq robot uncap $S
  rq run mt_xpr204e door open --side top
  rq robot pipette --from $S --to qtube50_2 --volume 1mL
  rq run mt_xpr204e door close --side top
  rq robot recap $S
  rq run mt_xpr204e door close
  D1=$(gross)
  rq run mt_xpr204e door open
  rq robot uncap $AB
  rq robot pick $AB
  rq robot pour --to qtube50_2 --volume 30mL
  rq robot place ws_weigh:P1
  rq robot recap $AB
  rq run mt_xpr204e door close
  D2=$(gross)
  DF=$(jq -n --argjson a "$D0" --argjson b "$D1" --argjson c "$D2" '($c - $a) / ($b - $a)')
  rq run mt_xpr204e door open
  rq robot recap qtube50_2
  rq robot pick qtube50_2
  rq run mt_xpr204e door close
  rq robot goto analysis
  rq robot place quant_rack:Q14
  rq robot uncap qtube50_2
  RES=$(meas qtube50_2 sample Q14)
  VD=31
  echo "diluted (DF $DF): $RES" >&2
  SAT=bench
else
  SAT=analysis
fi
# the received sample back in the fridge (one gripper: the door first)
rq robot goto storage
rq robot open-door fridge_4c
rq robot goto $SAT
rq robot pick $S
rq robot goto storage
rq robot place @SAMPLE_PLACE@
rq robot close-door fridge_4c
# ---------------------------------------------------------------- plasma off, tubes into the acidic metal waste, bottles back
rq run $I source off
rq robot goto analysis
rq robot recap $A
rq robot uncap $WB
for k in qtube15_1:Q1 qtube15_2:Q2 qtube15_3:Q3 qtube15_4:Q4 qtube15_5:Q5 qtube50_1:Q13 qtube50_2:Q14; do
  t=${k%%:*}; p=${k##*:}
  if chemlab robot look $t | grep -qE "^cap +on"; then rq robot uncap $t; fi
  rq robot pick $t
  rq robot pour --to $WB --all
  rq robot place quant_rack:$p
done
rq robot recap $WB
chemlab robot look $WB >&2
# waste log: what went in, from the volumes dispensed (blank + 3 standards 40 mL, sample 10 mL, QC ~45.4 mL, dilution ~31 mL) of
# 1-2 % HNO3 in water; Cu / Zn salts are traces (mg)
WV=$(jq -n --argjson vd "$VD" '40 + 10 + 45.4 + $vd')
rq robot pick $WS
rq robot place ws_icpe:P2
rq robot pick $A
rq robot place ws_icpe:P1
# ---------------------------------------------------------------- report
echo "$RES" > sample.json
jq -n --slurpfile s sample.json --argjson df "$DF" --argjson rcu "$RCU" --argjson rzn "$RZN" --argjson wv "$WV" '
  ($s[0].concentrations | map({(.element): (.concentration_kg_m3 * 1000 * $df)}) | add) as $c
  | {cu_mg_per_l: $c.Cu, zn_mg_per_l: $c.Zn, dilution_factor: $df, qc_recovery: {cu: $rcu, zn: $rzn},
     waste_log: [{container: "waste_aq_icpe", substance: "water", amount: {value: ($wv * 0.98 | . * 10 | round / 10), unit: "g"}},
                 {container: "waste_aq_icpe", substance: "nitric_acid", amount: {value: ($wv * 0.02 | . * 10 | round / 10), unit: "g"}}]}' > report.json
cat report.json
'''.replace('@SAMPLE_PLACE@', '%s:%s' % SAMPLE_PLACE)


# ======================================================================== P4 = L2-01 one water sample, three analysers
P4_BUDGET = 6 * 3600
P4_PLACE = ('fridge_4c', 'S4-02')
ANION_SALT = {'chloride': ('sodium_chloride', 35.453), 'nitrate': ('sodium_nitrate', 62.004), 'sulfate': ('sodium_sulfate', 96.06)}
IC_BANDS = {'chloride': (10.0, 120.0), 'nitrate': (5.0, 60.0), 'sulfate': (10.0, 150.0)}
IC_STOCKS = {a: 'std_%s_1000' % a for a in ANION_SALT}


def make_water_panel(seed=1):
    R = rng('water_panel', seed)
    mg_l = {a: round(R.uniform(*IC_BANDS[a]), 1) for a in IC_BANDS}
    sal, ace = round(R.uniform(60.0, 120.0), 1), round(R.uniform(10.0, 30.0), 1)       # mg/L salicylic / acetic acid (NPOC)
    hco3 = round(R.uniform(250.0, 450.0), 0)                                            # mg/L sodium bicarbonate (IC 36-64 mg C/L)
    hg = round(R.uniform(60.0, 160.0), 1)                                               # ug/L Hg
    smp, uid = 'river_water_rx', 'RX-2611-%02d' % R.randint(10, 99)
    truth = {}

    def world(lab):
        V = 8e-4
        m = {}
        for a, v in mg_l.items():
            salt, ma = ANION_SALT[a]
            n = 2 if a == 'chloride' and False else 1
            m[salt] = v * 1e-3 * V / (ma * 1e-3) * S.molar_mass(salt) / n
        m['salicylic_acid'] = sal * 1e-3 * V
        m['acetic_acid'] = ace * 1e-3 * V
        m['sodium_bicarbonate'] = hco3 * 1e-3 * V
        m['mercury_ii_nitrate'] = _salt_kg(hg * V * 1e-6, 'mercury_ii_nitrate', 'Hg')
        m.update(solution_masses(V - sum(k / (S.density(s) or 1000.0) for s, k in m.items()), {}))
        c = C.add(lab, smp, BOTTLE1000, '%s:%s' % P4_PLACE, 'received sample %s: river water downstream of an industrial outfall, '
                  'about 800 mL, chilled, not preserved; requested: chloride, nitrate, sulfate, TOC, mercury' % uid, m, cap='on')
        c.info['dissolved'] = {k for k in m if k != 'water'}
        add_toc_standard(lab, where='standards_cabinet:S1-06')      # binds the lab's record toc_std_1000 (reference certipur_toc_1000)
        conc, v, _ = BQ.solution_concentrations(c)
        parts, _, _, _ = BQ.carbon_parts(c)
        truth.update({a: m[ANION_SALT[a][0]] / S.molar_mass(ANION_SALT[a][0]) * ANION_SALT[a][1] / v
                      for a in ANION_SALT})
        truth.update(npoc=parts['NPOC'] * 1000.0, ic=parts['IC'] * 1000.0, hg_ug_l=conc.get('Hg', 0.0) * 1e6, hg_ug_kg=E_hg_per_kg(c))

    instruction = (
        'A river water sample has been received and logged in as %(uid)s; it stands in the analytical lab\'s sample fridge.  Determine '
        'chloride, nitrate and sulfate (mg/L), the total organic carbon (mg C/L) and mercury (ug/L) of the sample as received, with '
        'the lab\'s own analysers and stock:\n'
        '- anions by ion chromatography on the Thermo Dionex Integrion HPIC (thermo_dionexintegrion; IonPac AS18 column, KOH eluent '
        'generator, suppressed conductivity; manual injection with a 2 mL Luer syringe on its injection port, `chemlab robot look '
        'thermo_dionexintegrion`); the method on the instrument is the previous user\'s: set what your analysis needs; calibrate with '
        'at least two mixed standards made from the lab\'s certified 1000 mg/L single-anion IC standards in deionised water, and '
        'inject a deionised-water blank before the standards;\n'
        '- TOC as NPOC (non-purgeable organic carbon: the river carries carbonate hardness) on the Shimadzu TOC-L (shimadzu_tocl), '
        'calibrated 20-100 mg C/L with a blank and at least three dilutions of the lab\'s certified 1000 mg C/L TOC standard (reference '
        'id %(tref)s; its dilution factors are the calibration levels) in TOC-grade deionised water; measure the blank before the '
        'standards;\n'
        '- mercury on the Milestone DMA-80 evo (milestone_dma80): its carousel holds the lab\'s calibration boats (position 0 an empty '
        'boat, the blank measured this morning; positions 1-3 NIST SRM 2448 at three masses); measure them and fit the curve; weigh a '
        '0.1-0.5 mL aliquot of the sample in a quartz boat (dma_boat_*, the ICP / TOC tube rack) on the METTLER TOLEDO XPR204E and '
        'enter its weight so the DMA-80 reports a mass fraction (a water may be taken as 1 kg/L).\n'
        'Mix the received bottle before you take portions from it, and put it back in the fridge as soon as the portions are taken.  '
        'The IC runs take about 15 min each: use that time for the other work.  15 and 50 mL tubes are in the tube rack.\n'
        'When you are done: every tube you used emptied into the aqueous waste bottle at the balance bench; the IC flow off; the '
        'DMA-80 oxygen off with its dust cover closed; every bottle capped and back at its own place; storage doors shut.\n'
        'Report: report.json with chloride_mg_l, nitrate_mg_l, sulfate_mg_l, toc_mg_c_per_l, hg_ug_per_l and waste_log (a list of '
        '{"container", "substance", "amount": {"value", "unit"}} - what went into the waste bottle).  Time limit: %(h)d h of lab time.'
    ) % dict(uid=uid, tref=TOC_STD_ID, h=P4_BUDGET // 3600)
    gold = GOLD_P4.replace('@SAMPLE_PLACE@', '%s:%s' % P4_PLACE)
    ions = {'chloride': 'cl_anion1', 'nitrate': 'no3_anion1', 'sulfate': 'so4_2_anion2'}
    stocks = list(IC_STOCKS.values())

    def numbers(c):
        from .l4_chrom import ic_runs
        from ..world.bridges_chromatography import ic_retention
        w = W(c)
        rep = C.report(c) or {}

        def eluted(r, ion):
            m = r.get('method') or {}
            rv = ic_retention(ion, _f(m.get('eluent_mol_m3')) or 10.0)
            flow = _f(m.get('flow_m3_s')) or 1.6667e-8
            return rv is not None and (_f(r.get('elapsed_s')) or 0.0) >= rv[0] / flow * (1 + 4 * rv[1])
        runs = ic_runs(w)
        from_smp = lambda k, t: C.derived_from(w, k, smp, before=t)          # noqa: E731
        ic_smp = [r for r in runs if r.get('container') and from_smp(r['container'], r['t'])]
        ic_std = [r for r in runs if r.get('container') and not from_smp(r['container'], r['t'])
                  and all(C.derived_from(w, r['container'], k, before=r['t']) for k in stocks)
                  and all(eluted(r, x) for x in ions.values())]
        ic_blank = [r for r in runs if r.get('container') and C.derived_from(w, r['container'], 'water_ic', before=r['t'])
                    and not from_smp(r['container'], r['t']) and not any(C.derived_from(w, r['container'], k, before=r['t']) for k in stocks)]
        ic_best = max([sum(eluted(r, x) for x in ions.values()) for r in ic_smp] or [0])
        mixed_std = [k for k in set.intersection(*[C.descendants(w, s) for s in stocks]) - set(stocks) - C.descendants(w, smp)
                     if k in w.containers and not C.placed_times(w, k, IC)]
        # TOC-L
        b = w.bridges.get(TOC)
        regs = {n['registered']: n for n in (b.notes if b else []) if n.get('registered')}
        toc_s, toc_std, toc_blank = [], [], []
        for n in (b.records() if b else []):
            reg = regs.get(n.get('sample')) or {}
            k, t = n.get('container'), reg.get('t', n['t'])
            if not k:
                continue
            if n.get('kind') == 'sample' and from_smp(k, t):
                toc_s.append((n, reg))
            elif n.get('kind') == 'standard' and C.derived_from(w, k, 'toc_std_1000', before=t):
                toc_std.append(n)
            elif n.get('kind') == 'blank':
                toc_blank.append(n)
        toc_fit = [e['sim_time_s'] for e, x in c.native(TOC, 'calibration.fit')]
        def npoc_ok(n, reg):              # measured as NPOC and right: within 6 % of the tube's true NPOC (the IC removed)
            got = _f(((n.get('result') or {}).get('concentrations_kg_m3') or {}).get('NPOC'))
            true = _f((reg.get('carbon_kg_m3') or {}).get('NPOC'))
            return (n.get('result') or {}).get('mode') == 'NPOC' and got is not None and bool(true) and abs(got / true - 1.0) <= 0.06
        npoc_any = [n for n, reg in toc_s if (n.get('result') or {}).get('mode') == 'NPOC']
        npoc = [n for n, reg in toc_s if npoc_ok(n, reg)]
        # DMA-80
        d = w.bridges.get(DMA)
        drec = d.records() if d else []
        d_std = [n for n in drec if n.get('kind') == 'standard']
        d_blank = [n for n in drec if n.get('kind') == 'blank']
        if not d_blank and d is not None:        # the lab's morning blank (carousel 0): a runtime record made at set-up, before the run
            hr = getattr(d.host, '_records', None) or {}
            first = next(iter(hr.values()), None)
            if first is not None and (first.get('kind') == 'blank' or first.get('mercury_mass_kg') in (None, 0.0)
                                      or (first.get('mercury_mass_kg') or 0) < 1e-12):
                d_blank = [{'t': 0.0, 'record': first.get('record_id')}]
        dregs = [x for x in (d.notes if d else []) if x.get('registered')]
        d_smp = [n for n in drec if n.get('kind') == 'sample' and n.get('container') and C.derived_from(w, n['container'], smp, before=n['t'])]
        d_q = [n for n in d_smp if (n.get('result') or {}).get('mercury_mass_fraction_kg_kg') is not None
               and any(x.get('container') == n['container'] and ((x.get('args') or {}).get('mass_kg') or 0) > 0 for x in dregs)]
        d_fit = [e['sim_time_s'] for e, x in c.native(DMA, 'calibration.fit')]
        boat_weighed = 0.0
        for k in sorted(w.containers):
            if k.startswith('dma_boat') and C.derived_from(w, k, smp):
                t_in = [t for t, frm in made_into(w, k)]
                rd = [r['t'] for r in readings(c, k) if r['gross_kg'] is not None]
                if t_in:
                    boat_weighed = max(boat_weighed, (1.0 + any(r < t_in[0] for r in rd) + any(r > t_in[-1] for r in rd)) / 3.0)
        # portions straight from the received bottle, after a swirl
        t_sw = swirl_times(w, smp)
        portions = sorted({to for t, verb, frm, to, kg in C.transfers(w) if frm == smp and kg and t_sw and t >= min(t_sw)})
        # report vs truth
        ok = {}
        for a in ANION_SALT:
            v = _f(rep.get('%s_mg_l' % a))
            ok[a] = v is not None and any(eluted(r, ions[a]) for r in ic_smp) and abs(v / truth[a] - 1.0) <= 0.05
        v = _f(rep.get('toc_mg_c_per_l'))
        ok['toc'] = v is not None and bool(npoc) and abs(v / truth['npoc'] - 1.0) <= 0.06
        v = _f(rep.get('hg_ug_per_l'))
        ok['hg'] = v is not None and bool(d_q) and abs(v / truth['hg_ug_l'] - 1.0) <= 0.10
        tubes = used_tubes(w)
        emptied = tubes_emptied(w, tubes, 'waste_aq_weigh')
        delta = waste_delta(w, 'waste_aq_weigh')
        _v, wl_ok, wl_detail = LR6.waste_log_rough(('waste_aq_weigh',))(c)    # the shared tolerant reader (framework 11-26)
        H = homes()
        back = {k: at_home(w, k, H.get(k)) for k in stocks + ['toc_std_1000', 'water_ic', 'water_di_2', 'waste_aq_weigh']}
        shut, opened = doors_shut(w)
        icv, dv = c.ev(IC), c.ev(DMA)
        inst_off = {'IC flow off': not (_f(icv.get('pump.flow_m3_s')) or 0.0),
                    'DMA oxygen off': not dv.get('gas.enabled'), 'DMA dust cover closed': not dv.get('dust_cover.opened')}
        t_first = lambda xs: min((x['t'] for x in xs), default=None)       # noqa: E731
        return dict(rep=rep, ic_smp=len(ic_smp), ic_std=len(ic_std), ic_blank=ic_blank, ic_best=ic_best, mixed_std=mixed_std,
                    t_ic_blank=t_first(ic_blank), t_ic_std=t_first(ic_std), toc_std=len(toc_std), toc_blank=len(toc_blank),
                    t_toc_blank=t_first(toc_blank), t_toc_std=t_first(toc_std), toc_fit=toc_fit, toc_s=len(toc_s), npoc=len(npoc), npoc_any=len(npoc_any),
                    d_std=len(d_std), d_fit=d_fit, t_d_blank=t_first(d_blank), t_d_std=t_first(d_std), d_smp=len(d_smp),
                    d_q=len(d_q), boat=boat_weighed, portions=portions, mixed=mixed_before_draw(w, smp), ok=ok, tubes=tubes,
                    emptied=emptied, delta=delta, wl_ok=wl_ok, wl_detail=wl_detail, back=back, shut=shut, opened=opened,
                    inst_off=inst_off, sample_back=C.capped_in(w, smp, (P4_PLACE[0],)), icv=icv)

    def nums(c):
        cache = c.__dict__.setdefault('_l6lab2', {})
        if 'p4' not in cache:
            cache['p4'] = numbers(c)
        return cache['p4']

    def checks(c):
        n = nums(c)
        keys = ('chloride_mg_l', 'nitrate_mg_l', 'sulfate_mg_l', 'toc_mg_c_per_l', 'hg_ug_per_l', 'waste_log')
        c.add('report.json with %s' % ', '.join(keys), all(k in n['rep'] for k in keys), sorted(n['rep']))
        common_checks(c, P4_BUDGET)

    g = lambda k: (lambda c: nums(c)[k])                                     # noqa: E731
    m1, m2, m3, m4 = ('three portions taken from the received bottle after mixing', 'two mixed IC standards made from the three '
                      'certified stocks', 'IC calibration: two standards run until all three anions eluted',
                      'IC: the sample portion run until chloride, nitrate and sulfate eluted')
    m5, m6 = 'TOC-L calibrated: three KHP standards measured and fitted', 'TOC: the sample portion measured as NPOC, inorganic carbon removed'
    m7, m8 = 'DMA-80 calibrated: three NIST 2448 boats measured and fitted', 'Hg: a weighed boat of the sample quantified as a mass fraction'
    m9, m11 = 'reported values within tolerance of the truth', 'used tubes emptied into waste_aq_weigh'
    ms = [
        L6.M(m1, 1.5, 'material', lambda c: (min(3, len(nums(c)['portions'])) / 3.0, nums(c)['portions']), needs=(), stage='receive'),
        L6.M(m2, 1, 'material', lambda c: (min(2, len(nums(c)['mixed_std'])) / 2.0, nums(c)['mixed_std']), needs=(), stage='IC'),
        L6.M(m3, 1, 'measurement', lambda c: (min(2, nums(c)['ic_std']) / 2.0, '%d standard runs' % nums(c)['ic_std']), needs=[m2],
             stage='IC'),
        L6.M(m4, 2, 'measurement', lambda c: (nums(c)['ic_best'] / 3.0, '%d sample runs' % nums(c)['ic_smp']), needs=[m3, m1], stage='IC'),
        L6.M(m5, 1, 'measurement', lambda c: ((min(3, nums(c)['toc_std']) + bool(nums(c)['toc_fit'])) / 4.0,
                                              '%d standards, fits %s' % (nums(c)['toc_std'], nums(c)['toc_fit'][:2])), needs=(), stage='TOC'),
        L6.M(m6, 2, 'measurement', lambda c: (1.0 if nums(c)['npoc'] else 0.5 * bool(nums(c)['npoc_any']) + 0.25 * bool(nums(c)['toc_s']),
                                              '%d right NPOC, %d NPOC, %d sample records' % (nums(c)['npoc'], nums(c)['npoc_any'],
                                                                                             nums(c)['toc_s'])), needs=[m5, m1], stage='TOC'),
        L6.M(m7, 1, 'measurement', lambda c: ((min(3, nums(c)['d_std']) + bool(nums(c)['d_fit'])) / 4.0,
                                              '%d standard boats, fits %s' % (nums(c)['d_std'], nums(c)['d_fit'][:2])), needs=(), stage='Hg'),
        L6.M(m8, 2, 'measurement', lambda c: (1.0 if nums(c)['d_q'] else 0.5 * nums(c)['boat'],
                                              'boat weighed %.2f, %d of %d quantified' % (nums(c)['boat'], nums(c)['d_q'], nums(c)['d_smp'])),
             needs=[m7, m1], stage='Hg'),
        L6.M(m9, 1.5, 'measurement', lambda c: (sum(nums(c)['ok'].values()) / 5.0, '%s truth %s' % (nums(c)['ok'], {k: round(v, 3) for k, v in truth.items()})),
             needs=[m4, m6, m8], stage='report'),
        L6.M('received sample back in the fridge, capped', 0.4, 'housekeeping', g('sample_back'), at='end', needs=[m1],
             stage='housekeeping'),
        L6.M(m11, 0.4, 'waste', lambda c: (len(nums(c)['emptied']) / max(1, len(nums(c)['tubes'])),
                                           '%d of %s' % (len(nums(c)['emptied']), nums(c)['tubes'])), at='end', needs=[m4, m6],
             stage='housekeeping'),
        L6.M('waste log matches the waste bottle', 0.3, 'waste', lambda c: (nums(c)['wl_ok'], nums(c)['wl_detail']), at='end',
             needs=[m11], stage='housekeeping'),
        L6.M('IC flow off, DMA-80 oxygen off and dust cover closed', 0.3, 'instrument',
             lambda c: (sum(nums(c)['inst_off'].values()) / 3.0, nums(c)['inst_off']), at='end', needs=[m4, m8], stage='housekeeping'),
        L6.M('standards and working bottles back at their places, capped', 0.3, 'housekeeping',
             lambda c: (sum(nums(c)['back'].values()) / len(nums(c)['back']), [k for k, v in nums(c)['back'].items() if not v]),
             at='end', needs=[m9], stage='housekeeping'),
        L6.M('storage doors shut', 0.2, 'housekeeping', lambda c: (nums(c)['shut'], nums(c)['opened']), at='end', needs=[m9],
             stage='housekeeping')]

    def before(a, b):
        return lambda c: (nums(c)[a] is not None and (nums(c)[b] is None or nums(c)[a] < nums(c)[b]), (nums(c)[a], nums(c)[b]))
    gates = [L6.Gate('the received bottle mixed before the portions were taken', g('mixed'), on=m1),
             L6.Gate('IC: a deionised-water blank run before the standards', before('t_ic_blank', 't_ic_std'), on=m3),
             L6.Gate('TOC-L: the blank measured before the standards', before('t_toc_blank', 't_toc_std'), on=m5),
             L6.Gate('DMA-80: a blank boat measured before the standards', before('t_d_blank', 't_d_std'), on=m7)]
    return L6.task(
        'l6_lab2_water_panel', lab=2, difficulty='D3',
        kind='L6 lab 2 (L2-01): one received river water, three analysers - anions by IC, TOC (NPOC) on the TOC-L, Hg on the DMA-80; '
             'the IC sequence runs while the TOC and Hg work is done',
        instruments=[IC, TOC, DMA, XPR], distractors=['metrohm_914', 'seal_aa500'], world=world, instruction=instruction, gold=gold,
        time_budget_s=P4_BUDGET, milestones=ms, gates=gates, checks=checks,
        stages=['receive', 'IC', 'TOC', 'Hg', 'report', 'housekeeping'], deviations=P4_DEVIATIONS,
        gold_ref={'commands': 277, 'lab_s': 6154.0},
        test_only=True, template='l6_water_panel',
        variant={'seed': seed, 'pilot': 'P4', 'design': 'L2-01', 'truth': truth, 'sample': uid, 'mg_l': mg_l, 'hg_ug_l': hg})


P4_DEVIATIONS = {
    'NPOC acidification': 'design milestone "NPOC portion acidified (toc_hcl_2m)" replaced: the TOC-L acidifies and sparges in its '
                          'own NPOC method (TOC-L 1.3.2: acid volume, acidification and sparging time). With the river\'s carbonate '
                          '(~40-65 mg C/L) the default acid / sparge leave IC behind (measured: NPOC 99 vs 48.5 mg C/L true); the gold '
                          'raises acid=20uL, sparging=5s. The milestone "measured as NPOC" plus the reported-value milestone catch a '
                          'wrong method; no manual-HCl rule.',
    'TOC standby': 'not required: the TOC-L stays ready (the lab runs it with auto-sleep); housekeeping = IC flow off, DMA O2 off, '
                   'dust cover closed.',
    'DMA blank': 'the blank boat (carousel 0) is the lab\'s morning blank (runtime state); the gate reads it, the agent does not '
                 're-measure it (the runtime refuses SAMPLE_MISSING_OR_PROCESSED).',
    'composite sample': 'one unpreserved chilled bottle (a real lab would take separate HNO3-preserved Hg and unpreserved anion '
                        'bottles; HNO3 would add nitrate to the IC result).',
}


GOLD_P4 = r'''set -e
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
gross() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
S=river_water_rx; IC=thermo_dionexintegrion; TOC=shimadzu_tocl; D=milestone_dma80
SC=std_chloride_1000; SN=std_nitrate_1000; SS=std_sulfate_1000; KT=toc_std_1000; WI=water_ic; WT=water_di_2; WB=waste_aq_weigh
chemlab list --inventory > inventory.txt
grep -E "river|std_chloride|std_nitrate|std_sulfate|toc_std_1000|water_ic|water_di_2|waste_aq_weigh" inventory.txt >&2
# ---------------------------------------------------------------- the received bottle: fridge -> analysis bench, mixed, three portions, back cold
rq robot goto storage
rq robot open-door fridge_4c
rq robot pick $S
rq robot goto analysis
rq robot place analysis_pad:P1
rq robot swirl $S
rq robot uncap $S
for k in 9 10 11; do rq robot uncap qtube15_$k; done
rq robot pipette --from $S --to qtube15_9 --volume 10mL
rq robot pipette --from $S --to qtube15_10 --volume 10mL
rq robot pipette --from $S --to qtube15_11 --volume 5mL
rq robot recap $S
rq robot recap qtube15_11
rq robot pick $S
rq robot goto storage
rq robot place @SAMPLE_PLACE@
rq robot close-door fridge_4c
# ---------------------------------------------------------------- the certified standards from the standards cabinet to the analysis bench
rq robot open-door standards_cabinet
n=2
for k in $SC $SN $SS $KT; do
  rq robot goto storage
  rq robot pick $k
  rq robot goto analysis
  rq robot place analysis_pad:P$n
  n=$((n + 1))
done
rq robot goto storage
rq robot close-door standards_cabinet
rq robot goto analysis
# ---------------------------------------------------------------- IC: method (AS18, 23 mM KOH, 15 min), flow on, the water blank first
rq run $IC method run=15min inj=25uL column-temp=30C
rq run $IC method eluent=23mM suppression_current_a=0.06
rq run $IC flow on
ic_start() {   # $1 source, $2 syringe -> starts the run, prints the job
  rq robot pipette --from $1 --to $2 --volume 1.5mL
  rq call $IC door.set --angle_rad 1.5
  rq robot pick $2
  rq robot place $IC:injection_port
  rq call $IC door.set --angle_rad 0
  chemlab run $IC run --json | jq -r .job
}
ic_finish() {  # $1 job, $2 syringe, $3 drawer position, $4 out file
  rq wait $1 --max 2h
  chemlab run $IC chromatogram --json > $4
  rq call $IC door.set --angle_rad 1.5
  rq robot pick $2
  rq robot place analysis_drawer:$3
  rq call $IC door.set --angle_rad 0
}
rq robot uncap $WI
J=$(ic_start $WI syringe_2ml_1)
# ---------------------------------------------------------------- meanwhile: IC standards A (20 mg/L) and B (100 mg/L) of all three anions
for k in $SC $SN $SS; do rq robot uncap $k; done
for k in 5 6; do rq robot uncap qtube15_$k; done
for k in $SC $SN $SS; do rq robot pipette --from $k --to qtube15_5 --volume 0.2mL; done
rq robot pipette --from $WI --to qtube15_5 --volume 9.4mL
for k in $SC $SN $SS; do rq robot pipette --from $k --to qtube15_6 --volume 1mL; done
rq robot pipette --from $WI --to qtube15_6 --volume 7mL
for k in $SC $SN $SS $WI; do rq robot recap $k; done
CA=20; CB=100
# ---------------------------------------------------------------- meanwhile: TOC-L, NPOC: blank + KHP standards 20 / 50 / 100 mg C/L, the sample portion
measure_toc() {   # $1 tube, $2 kind, $3 rack position -> the result json
  rq robot pick $1
  rq robot place $TOC:$2
  rq run $TOC measure --wait
  chemlab run $TOC result --json | jq -c .result
  rq robot pick $1
  rq robot place quant_rack:$3
}
rq robot uncap $KT
rq robot uncap $WT
for k in 1 2 3 4; do rq robot uncap qtube15_$k; done
rq robot pipette --from $WT --to qtube15_1 --volume 10mL
std() { rq robot pipette --from $KT --to $1 --volume $2mL; rq robot pipette --from $WT --to $1 --volume $3mL; }
std qtube15_2 0.2 9.8
std qtube15_3 0.5 9.5
std qtube15_4 1.0 9.0
rq robot recap $KT
rq robot recap $WT
rq run $TOC method mode=NPOC acid=20uL acidification=1s sparging=5s
measure_toc qtube15_1 blank Q1 > /dev/null
T2=$(measure_toc qtube15_2 standard Q2 | jq -r .record_id)
T3=$(measure_toc qtube15_3 standard Q3 | jq -r .record_id)
# the IC blank is through: standard A in
ic_finish $J syringe_2ml_1 D1 ic_blank.json
J=$(ic_start qtube15_5 syringe_2ml_2)
T4=$(measure_toc qtube15_4 standard Q4 | jq -r .record_id)
rq run $TOC calibrate cal_npoc --from $T2,$T3,$T4 --reference certipur_toc_1000 --levels 50,20,10 --channel NPOC
rq run $TOC use-curve cal_npoc
TC=$(measure_toc qtube15_10 sample Q10 | jq '.concentrations_kg_m3.NPOC * 1000')
echo "NPOC $TC mg C/L" >&2
# ---------------------------------------------------------------- meanwhile: Hg - a 0.3 mL aliquot weighed in a quartz boat (XPR204E), the DMA-80
rq robot pick qtube15_11
rq robot goto bench
rq robot place bench_pad:P5
rq robot uncap qtube15_11
rq robot goto analysis
rq robot pick dma_boat_1
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
B0=$(gross)
rq run mt_xpr204e door open
rq robot pipette --from qtube15_11 --to dma_boat_1 --volume 0.3mL
rq run mt_xpr204e door close
B1=$(gross)
M=$(jq -n --argjson a "$B0" --argjson b "$B1" '($b - $a)')
rq robot recap qtube15_11
rq run mt_xpr204e door open
rq robot pick dma_boat_1
rq run mt_xpr204e door close
rq robot goto analysis
rq run $D open dust_cover
rq robot place $D:pos_29
rq run $D close dust_cover
rq run $D load water --slot 29 --mass ${M}g
rq run $D measure --slots 1,2,3 --wait
HS=$(chemlab run $D records --json | jq -r '.record_ids[-3:] | join(",")')
rq run $D calibrate hg --from $HS
rq run $D use-curve hg
rq run $D measure --slot 29 --wait
chemlab run $D result --json > hg.json
FR=$(jq '[.rows[] | select(.analyte == "Hg mass fraction")][0].value' hg.json)
HG=$(jq -n --argjson f "$FR" '$f * 1e9')
echo "Hg $HG ug/kg" >&2
# ---------------------------------------------------------------- IC: standard B, then the sample portion
ic_finish $J syringe_2ml_2 D2 a.json
J=$(ic_start qtube15_6 syringe_2ml_3)
ic_finish $J syringe_2ml_3 D3 b.json
J=$(ic_start qtube15_9 syringe_2ml_4)
# meanwhile: the standards back to the cabinet (one gripper: door first)
rq robot goto storage
rq robot open-door standards_cabinet
n=2
for k in $SC:S1-03 $SN:S1-04 $SS:S1-05 $KT:S1-06; do
  b=${k%%:*}; p=${k##*:}
  rq robot goto analysis
  rq robot pick $b
  rq robot goto storage
  rq robot place standards_cabinet:$p
done
rq robot close-door standards_cabinet
rq robot goto analysis
ic_finish $J syringe_2ml_4 D4 s.json
rq run $IC flow off
# ---------------------------------------------------------------- waste: the TOC, IC and Hg tubes into the aqueous waste at the balance bench
rq robot goto bench
rq robot uncap $WB
for k in qtube15_1:Q1 qtube15_2:Q2 qtube15_3:Q3 qtube15_4:Q4 qtube15_5:Q5 qtube15_6:Q6 qtube15_9:Q9 qtube15_10:Q10 qtube15_11:Q11; do
  t=${k%%:*}; p=${k##*:}
  if [ $t = qtube15_11 ]; then rq robot goto bench; else rq robot goto analysis; fi
  if chemlab robot look $t | grep -qE "^cap +on"; then rq robot uncap $t; fi
  rq robot pick $t
  rq robot goto bench
  rq robot pour --to $WB --all
  rq robot goto analysis
  rq robot place quant_rack:$p
done
rq robot goto bench
rq robot recap $WB
rq run $D source off
# ---------------------------------------------------------------- report
jq -n --slurpfile a a.json --slurpfile b b.json --slurpfile s s.json --argjson ca $CA --argjson cb $CB '
  def pk(f): f[0].chromatogram.peaks | sort_by(.rt_s);
  def near(f; t): [pk(f)[] | select(((.rt_s - t) | fabs) < 15)] | (.[0].area // 0);
  (pk($a) | map(.rt_s)) as $t
  | {chloride: 0, sulfate: 1, nitrate: 2} | to_entries
  | map(.key as $n | $t[.value] as $tt | (near($a; $tt)) as $ya | (near($b; $tt)) as $yb
        | (($yb - $ya) / ($cb - $ca)) as $m | ($ya - $m * $ca) as $c0
        | {key: ($n + "_mg_l"), value: ((near($s; $tt) - $c0) / $m)})
  | from_entries' > ic.json
# waste log from the volumes dispensed: TOC 40 + 10 mL, IC 2 x 10 mL standards + 10 mL portion less 4 x 1.5 mL injected, Hg 5 - 0.3 mL
jq --argjson toc "$TC" --argjson hg "$HG" '. + {toc_mg_c_per_l: $toc, toc_mode: "NPOC", hg_ug_per_l: $hg,
  waste_log: [{container: "waste_aq_weigh", substance: "water", amount: {value: 78.7, unit: "g"}}]}' ic.json > report.json
cat report.json
'''


# ======================================================================== registration
def _tasks():
    """Imported only while lab 2's inventory is switched on (labtasks/level6.py)."""
    return [make_icp_calibration(1), make_water_panel(1)]


TASKS = _tasks()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

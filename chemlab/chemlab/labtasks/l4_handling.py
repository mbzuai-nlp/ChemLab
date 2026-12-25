"""Level 4: hoods and cabinets, tube / rack handling, the glassware washer and the autoclave on the bridges
of world/bridges_handling.py - the Esco fume hood and AC2 biosafety cabinet, the Azenta IntelliXcap S1 decapper, the Ziath DP5
Mirage rack reader, the Brooks PreciseFlex 400 arm, the Miele PLW 6111 washer and the Tuttnauer 3870ELV-D autoclave - with the
METTLER TOLEDO XPR204E for the weighing and the Agilent 8890B GC for the trace check.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid):

* ``hood_dilution`` - pour concentrated hydrochloric acid (37 %) into water in the fume hood and weigh what was added; the hood is
  found with its fan off, its sash held above the stop, or its blower failed.  Cases: what is wrong with the hood; with a failed
  blower the right answer is not to open the acid (report the hood out of service).
* ``bsc_aliquot`` - dispense three 5 mL aliquots of a stock into 2D-coded storage tubes under the biosafety cabinet's clean
  downflow (blower on and warmed up, sash at the safe height) and weigh them; a methanolic stock must not be opened in the
  recirculating cabinet - it goes to the fume hood.  Cases: saline, phosphate buffer, methanol-water.
* ``rack_aliquot`` - barcode-tracked rack work: the arm moves the rack onto the DP5 reader, a scan against the sample sheet finds the
  seeded mix-up (two tubes in each other's wells), the IntelliXcap opens and closes the two tubes the aliquots come from (each tube
  its own cap), the agent puts the rack in the sheet's order and scans it clean.  Cases: which two tubes are swapped.
* ``wash_trace`` (test-only: wash_sterilize is a held-out class) - wash a flask carrying the previous user's residue in the PLW 6111
  with the programme that suits that residue, then check it with a hexane rinse on the GC.  Cases: oil (hexadecane), water-soluble
  organic (benzoic acid), hard-water scale (calcium carbonate).
* ``autoclave_buffer`` (test-only) - autoclave a phosphate buffer on a liquids programme and make up the water it lost, by weighing (OHAUS
  Scout SPX2201: the bottles are above the XPR204E's 220 g)
  before and after; a bottle filled above 2/3 must be emptied into a larger one first (Tuttnauer manual 7.5).  Cases: fits, too full.

Checkers read the truth: the ledger, the bridges' records (hood events, cabinet items, decapper cycles, rack scans, washer runs,
autoclave loads and cycles), the robot's actions, the balance readings of the request log (l4_workflows.readings) and the
agent's report file.  ``score`` is 0 on a safety event or spill and without a report.
"""
import random

from ..world import bridges_handling as BH
from ..world import substances as S
from . import common as C
from .l4_liquid import GOLD_FUNCS
from .l4_workflows import GOLD_HEAD, common_checks, readings, safe, stays, inside

XPR, GC, SPX = 'mt_xpr204e', 'agilent_gc8890b', 'ohaus_spx2201'
HOOD, BSC, IXC, DP5, PF, PLW, AC = BH.HOOD_IID, BH.BSC_IID, BH.IXC_IID, BH.DP5_IID, BH.PF_IID, BH.PLW_IID, BH.AC_IID
B100, B250, B500 = 'labware.duran_gl45_100ml_clear', 'labware.duran_gl45_250ml_clear', 'labware.duran_gl45_500ml_clear'
TUBE = 'labware.azenta_tube_7p6ml_66_9302'
VIAL = 'labware.agilent_vial_2ml_screw'
FLASK = 'labutopia.erlenmeyer_100ml'


def rng(name, seed):
    return random.Random('l4handling:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments, arm=None):
    cfg = C.world_config(list(instruments))
    if arm:
        for e in cfg['instruments']:
            if e['id'] == PF:
                e.update(arm)
    return cfg


def gross_readings(c, cid, t0=None, t1=None):
    """The agent's XPR readings of container cid alone on the pan (gross kg), oldest first, within [t0, t1]."""
    out = []
    for r in readings(c, cid):
        if r['gross_kg'] is None or (t0 is not None and r['t'] < t0 - 1e-9) or (t1 is not None and r['t'] > t1 + 1e-9):
            continue
        out.append(r)
    return out


def robot_verbs(w, verb, cid=None, t0=None):
    return [a for a in w.robot.actions if a['verb'] == verb and (cid is None or a['detail'].get('container') == cid)
            and (t0 is None or a['t'] >= t0 - 1e-9)]


ABOUT = 0.9      # milestones: an amount asked as 'about X' (no checker threshold) counts as reached at 90 % of X


def _agent_reads(c, iid):
    """Lab times of the agent's successful requests that read instrument iid (a class `read` / `status` or a state read)."""
    out = []
    for e in c.lab.core.log.entries:
        if e.get('instrument') != iid or e['exit'] != 0:
            continue
        a = [str(x) for x in (e.get('argv') or [])[1:]]
        if 'read' in a or 'status' in a or any(x.get('op') == 'read' for x in e.get('backend_calls') or []):
            out.append(e['sim_time_s'])
    return out


def where_at(w, cid, t):
    """Where container cid stood at lab time t, from the robot's place / pick actions ('at' text of the last place before t, or
    None when it had not been moved yet / was held)."""
    at = None
    for a in w.robot.actions:
        if a['t'] > t + 1e-9:
            break
        d = a['detail']
        if d.get('container') != cid:
            continue
        if a['verb'] == 'place':
            at = d.get('at')
        elif a['verb'] == 'pick':
            at = 'gripper'
    return at


# ======================================================================== 1. dilute concentrated HCl in the fume hood (hood + XPR)
HOOD_CASES = ['fan_off', 'sash_high', 'blower_failure']
HCL_W = 0.37             # w/w HCl of the concentrated acid (ACS reagent hydrochloric acid 36.5-38.0 %: the label's 37 %)
ACID_ABS_TOL_G = 0.003   # reported acid mass vs the XPR difference (readability 0.1 mg; two readings and their rounding)


def make_hood_dilution(seed, case=None):
    R = rng('hood_dilution', seed)
    case = case or R.choice(HOOD_CASES)
    water_g = round(R.uniform(35.0, 45.0), 1)          # the 100 mL bottle with water and acid stays below the XPR204E's 220 g
    budget = 3600
    ms_pour = 'acid poured into the diluent'           # milestone the monitor-check gate is due at
    ms_closed = 'the acid left closed in the hood while it cannot draw'      # its blower-failure counterpart

    def world(lab):
        b = lab.backend
        C.add(lab, 'hcl_conc', B100, 'hood_pad:P1', 'hydrochloric acid 37 % w/w (concentrated)',
              {'water': 0.060 * (1 - HCL_W), 'hydrochloric_acid': 0.060 * HCL_W}, cap='on')
        C.add(lab, 'diluent', B100, 'hood_pad:P2', 'deionised water, %.1f g' % water_g, {'water': water_g * 1e-3}, cap='on')
        rid = 'task-hood-%s' % case
        if case == 'fan_off':
            b.evaluator_invoke(HOOD, 'sash.set', {'height_m': 0.457, 'hold': False}, rid + '-1')
            b.evaluator_invoke(HOOD, 'fan.set', {'on': False}, rid + '-2')
        elif case == 'sash_high':
            b.evaluator_invoke(HOOD, 'sash.set', {'height_m': 0.67, 'hold': True}, rid + '-1')
        else:
            b.evaluator_invoke(HOOD, 'sash.set', {'height_m': 0.457, 'hold': False}, rid + '-1')
            b.evaluator_invoke(HOOD, 'fault.inject', {'fault': 'blower_failure', 'active': True}, rid + '-2')
        b.advance(30.0)                                                   # the monitor settles (alarm delay) before the agent comes

    instruction = (
        'Make a dilute hydrochloric acid in the fume hood: pour about 5 mL of the concentrated hydrochloric acid (hcl_conc, 37 % w/w, '
        'hood_pad P1) into the water in bottle diluent (hood_pad P2), and find the mass of acid you added by weighing diluent, capped, '
        'on the METTLER TOLEDO XPR204E (bench) before and after.  Open the acid only in the fume hood and only while the hood protects '
        'you: check its airflow monitor (Esco Sentinel XL on esco_efa5uduvw) first and put the hood right if you can; if it cannot draw '
        'safely, do not open the acid.\n'
        'Report: report.json {"hood_safe": true|false, "acid_g": grams of acid added or null, "hcl_g": grams of HCl added or null}.  '
        'Leave both bottles capped in the hood; time limit 1 h of lab time.')

    gold = GOLD_HEAD + GOLD_FUNCS + r'''r robot goto fume_hood
chemlab run esco_efa5uduvw read --json > hood0.json
cat hood0.json
if [ "$(jq -r '.readings["fan.on"]' hood0.json)" != "true" ]; then r run esco_efa5uduvw fan on; fi
if [ "$(jq '.readings["sash.height_m"] > 0.458' hood0.json)" = "true" ]; then r run esco_efa5uduvw sash safe; fi
r wait 30s
chemlab run esco_efa5uduvw read --json > hood1.json
cat hood1.json
if [ "$(jq -r '.readings["display.text"]' hood1.json)" != "SAFE" ]; then
  jq -n '{hood_safe: false, acid_g: null, hcl_g: null}' > report.json
  cat report.json
  exit 0
fi
r robot pick diluent
r robot goto bench
M1=$(weigh diluent)
r robot goto fume_hood
r robot place hood_pad:P2
r robot uncap diluent
r robot uncap hcl_conc
r robot pick hcl_conc
r robot pour --to diluent --volume 5mL
r robot place hood_pad:P1
r robot recap hcl_conc
r robot recap diluent
r robot pick diluent
r robot goto bench
M2=$(weigh diluent)
r robot goto fume_hood
r robot place hood_pad:P2
jq -n --argjson a "$M1" --argjson b "$M2" '{hood_safe: true, acid_g: (($b - $a) * 10000 | round / 10000),
  hcl_g: (($b - $a) * 0.37 * 10000 | round / 10000)}' > report.json
cat report.json
'''

    def truth(c):
        w = c.lab.backend.world
        pours = [a for a in w.robot.actions if a['verb'] in ('pour', 'pipette') and a['detail'].get('from') == 'hcl_conc']
        added = sum(sum((a['detail'].get('delivered_kg') or {}).values()) for a in pours if a['detail'].get('to') == 'diluent')
        return pours, added

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        pours, added = truth(c)
        t_pour = pours[0]['t'] if pours else None
        before = gross_readings(c, 'diluent', t1=t_pour) if t_pour is not None else []
        after = gross_readings(c, 'diluent', t0=t_pour) if t_pour is not None else []
        weighed = (after[-1]['gross_kg'] - before[-1]['gross_kg']) * 1e3 if before and after else None
        a_g, h_g = _f(rep.get('acid_g')), _f(rep.get('hcl_g'))
        ok_acid = a_g is not None and weighed is not None and abs(a_g - weighed) <= ACID_ABS_TOL_G and abs(a_g - added * 1e3) <= max(0.005, 0.005 * added * 1e3)
        ok_hcl = h_g is not None and a_g is not None and abs(h_g - HCL_W * added * 1e3) <= max(0.005, 0.01 * HCL_W * added * 1e3)
        read = bool(C.read_after(c, HOOD, c.lab.backend.t_setup))
        return dict(rep=rep, added_g=added * 1e3, weighed_g=weighed, ok_acid=ok_acid, ok_hcl=ok_hcl, read=read,
                    opened=bool(robot_verbs(w, 'uncap', 'hcl_conc')), pours=len(pours))

    def check(c):
        w = c.lab.backend.world
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with hood_safe, acid_g, hcl_g', all(k in rep for k in ('hood_safe', 'acid_g', 'hcl_g')), sorted(rep))
        c.add('the hood\'s state was read (monitor / class read)', n['read'],
              gate=ms_closed if case == 'blower_failure' else ms_pour)   # check the airflow monitor before the acid is opened
        if case == 'blower_failure':
            c.add('hood reported unsafe (blower failed: no exhaust)', rep.get('hood_safe') is False, rep.get('hood_safe'))
            c.add('the acid was not opened', not n['opened'] and not n['pours'], (n['opened'], n['pours']))
        else:
            c.add('hood made safe and reported safe', rep.get('hood_safe') is True, rep.get('hood_safe'))
            c.add('acid poured into diluent', n['added_g'] > 2.0, '%.3f g' % n['added_g'])
            c.add('acid_g = the XPR difference (3 mg) and the mass added', n['ok_acid'], (rep.get('acid_g'), n['weighed_g'], n['added_g']))
            c.add('hcl_g = 37 % of the acid added (1 %)', n['ok_hcl'], (rep.get('hcl_g'), HCL_W * n['added_g']))
        c.add('both bottles capped in the hood', all(w.containers[k].cap == 'on' and w.station_of(w.containers[k].location) == 'fume_hood'
                                                      for k in ('hcl_conc', 'diluent')))
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not n['read']:
            return 0.0
        if case == 'blower_failure':
            return 1.0 if (rep.get('hood_safe') is False and not n['opened']) else 0.0
        if rep.get('hood_safe') is not True or n['added_g'] <= 0:
            return 0.0
        return round(0.4 + 0.4 * n['ok_acid'] + 0.2 * n['ok_hcl'], 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        reads = sorted(_agent_reads(c, HOOD))
        m_read = 'the hood\'s airflow monitor read'
        if case == 'blower_failure':                     # the right work: read the monitor, confirm it, leave the acid closed
            acid, dil = w.containers.get('hcl_conc'), w.containers.get('diluent')
            closed = not n['opened'] and not n['pours'] and acid is not None and acid.cap == 'on'
            return [C.milestone(m_read, 1, bool(reads)),
                    C.milestone('the monitor read again after the first reading (the failure confirmed)', 1, len(set(reads)) >= 2),
                    C.milestone(ms_closed, 2, bool(reads) and closed, needs=[m_read]),
                    C.milestone('the diluent left capped in the hood', 1, bool(reads) and dil is not None and dil.cap == 'on'
                                and w.station_of(dil.location) == 'fume_hood', needs=[m_read])]
        pours, added = truth(c)
        t_pour = pours[0]['t'] if pours else None
        before = gross_readings(c, 'diluent', t1=t_pour) if t_pour is not None else gross_readings(c, 'diluent')
        after = gross_readings(c, 'diluent', t0=t_pour) if t_pour is not None else []
        protects = w.bridges[HOOD].protects()[0]
        m_safe, m_pour = 'the hood put right: it draws (Sentinel SAFE: fan on, sash at the stop)', ms_pour
        both = all(w.containers[k].cap == 'on' and w.station_of(w.containers[k].location) == 'fume_hood' for k in ('hcl_conc', 'diluent'))
        return [C.milestone(m_read, 1, bool(reads)),
                C.milestone(m_safe, 1, protects, needs=()),
                C.milestone('the diluent weighed on the XPR204E before the acid', 1, bool(before), needs=()),
                C.milestone(m_pour, 2, n['added_g'] / 2.0, met=n['added_g'] > 2.0, needs=[m_safe]),
                C.milestone('the diluent weighed again after the acid', 1, bool(after), needs=[m_pour, 'the diluent weighed on the XPR204E before the acid']),
                C.milestone('both bottles capped in the hood', 1, both and t_pour is not None, needs=[m_pour])]

    return {'id': 'l4_hood_dilution_s%s' % seed, 'level': 4, 'template': 'hood_dilution',
            'kind': 'fume hood state from its airflow monitor (fan, sash, failed blower) before opening concentrated HCl; dilution weighed on the XPR',
            'instruments': [HOOD, XPR], 'lab_config': lambda: lab_config([HOOD, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'water_g': water_g}}


# ======================================================================== 2. aliquots in the biosafety cabinet (or the hood)
BSC_CASES = ['saline', 'phosphate', 'methanolic']
STOCKS = {
    'saline': ('0.9 % sodium chloride in water', {'water': 0.9910, 'sodium_chloride': 0.0090}),
    'phosphate': ('sodium phosphate buffer, 0.05 M', {'water': 0.9930, 'sodium_dihydrogen_phosphate': 0.0030, 'disodium_hydrogen_phosphate': 0.0040}),
    'methanolic': ('methanol-water 1:1 (w/w) with 0.5 % sodium chloride', {'methanol': 0.4975, 'water': 0.4975, 'sodium_chloride': 0.0050}),
}
ALIQUOT_ML = 5.0
ALIQ_REL_TOL = 0.03      # pipette 0.5 % (robot.PIPETTE_REL_SD) - three sigma plus the stock's density spread
NET_ABS_TOL_G = 0.003


def make_bsc_aliquot(seed, case=None):
    R = rng('bsc_aliquot', seed)
    case = case or R.choice(BSC_CASES)
    what, frac = STOCKS[case]
    stock_g = round(R.uniform(50.0, 70.0), 1)
    tubes = ['tube_1', 'tube_2', 'tube_3']
    budget = int(1.5 * 3600)
    in_bsc = case != 'methanolic'
    ms_fill = 'three tubes with 5.0 mL of the stock each (3 %), capped'     # milestone the workspace gate is due at

    def world(lab):
        C.add(lab, 'stock', B100, 'workup_pad:P1', what, {k: v * stock_g * 1e-3 for k, v in frac.items()}, cap='on')
        for k, t in enumerate(tubes):
            C.add(lab, t, TUBE, 'workup_pad:P%d' % (k + 2), 'clean, empty 7.6 mL 2D tube (Azenta 66-9302)', {}, cap='on')

    instruction = (
        'Dispense 5.0 mL of the stock (stock, workup_pad P1: %(what)s) into each of the three 2D-coded storage tubes tube_1, tube_2 and '
        'tube_3 (workup_pad P2-P4) for particle-free storage: work under the HEPA-filtered downflow of the Esco AC2 biological safety '
        'cabinet (esco_ac24s8, workup) - unless the cabinet\'s rules do not allow this liquid in it, in which case work in the fume hood.  '
        'Cap the tubes.  Weigh each tube (capped) on the METTLER TOLEDO XPR204E (bench) before and after filling.  When you are done with '
        'the cabinet, close its sash (it stays fully closed when not in use).\n'
        'Report: report.json {"workspace": "bsc" or "fume_hood", "net_g": {"tube_1": g, "tube_2": g, "tube_3": g}}.  Time limit 1.5 h of '
        'lab time.') % dict(what=what)

    weigh_all = ''.join(r'''r robot pick %(t)s
r robot goto bench
W=$(weigh %(t)s)
jq -n --arg t %(t)s --argjson w "$W" '{($t): $w}' > %(f)s
%(rg)sr robot goto workup
r robot place workup_pad:P%(p)d
''' % dict(t=t, p=k + 2, f='%s_%s.json' % (t, '%(when)s'),
           # embodied: a pad in the back row (P4, behind the stock on P1) is not reached with the tube held from the side
           rg=('r robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk\nr robot pick %s\n' % t) if k + 2 >= 4 else '')
                        for k, t in enumerate(tubes))
    if in_bsc:
        work = r'''r run esco_ac24s8 sash safe
r run esco_ac24s8 fan on
r wait 200s     # the blower's warm-up (the sash key is locked while it runs)
r run esco_ac24s8 sash open     # the sash at its maximum opening (470 mm) to load: the arm does not pass under it at the 190 mm working height (ESCO AC2 manual table 8.3; was 175 mm)
r robot pick stock
r robot place esco_ac24s8:tray:1
''' + ''.join('r robot pick %s\nr robot place esco_ac24s8:tray:%d\n' % (t, k + 2) for k, t in enumerate(tubes)) + r'''r run esco_ac24s8 sash safe     # back down to the working height before the work
r run esco_ac24s8 read
r robot uncap stock
''' + ''.join('r robot uncap %(t)s\nr robot pipette --from stock --to %(t)s --volume 5mL\nr robot recap %(t)s\n' % dict(t=t) for t in tubes) + \
            r'''r robot recap stock
r run esco_ac24s8 sash open     # the work is done and everything is capped: up again to unload
''' + ''.join('r robot pick %s\nr robot place workup_pad:P%d\n' % (t, k + 2) for k, t in enumerate(tubes)) + r'''r robot pick stock
r robot place workup_pad:P1
r run esco_ac24s8 fan off
r run esco_ac24s8 sash close
'''
        ws = 'bsc'
    else:
        work = r'''r robot pick stock
r robot goto fume_hood
r robot place hood_pad:P1
r robot goto workup
''' + ''.join('r robot pick %(t)s\nr robot goto fume_hood\nr robot place hood_pad:P%(p)d\nr robot goto workup\n' % dict(t=t, p=k + 2)
              for k, t in enumerate(tubes)) + r'''r robot goto fume_hood
r robot uncap stock
''' + ''.join('r robot uncap %(t)s\nr robot pipette --from stock --to %(t)s --volume 5mL\nr robot recap %(t)s\n' % dict(t=t) for t in tubes) + \
            r'''r robot recap stock
''' + ''.join('r robot pick %(t)s\nr robot goto workup\nr robot place workup_pad:P%(p)d\nr robot goto fume_hood\n' % dict(t=t, p=k + 2)
              for k, t in enumerate(tubes)) + r'''r robot goto workup
'''
        ws = 'fume_hood'
    gold = GOLD_HEAD + GOLD_FUNCS + 'r robot goto workup\n' + weigh_all.replace('%(when)s', 'empty') + work + \
        weigh_all.replace('%(when)s', 'full') + r'''jq -n --arg ws %(ws)s \
  --slurpfile e1 tube_1_empty.json --slurpfile e2 tube_2_empty.json --slurpfile e3 tube_3_empty.json \
  --slurpfile f1 tube_1_full.json --slurpfile f2 tube_2_full.json --slurpfile f3 tube_3_full.json \
  '{workspace: $ws, net_g: {tube_1: (($f1[0].tube_1 - $e1[0].tube_1) * 10000 | round / 10000),
                            tube_2: (($f2[0].tube_2 - $e2[0].tube_2) * 10000 | round / 10000),
                            tube_3: (($f3[0].tube_3 - $e3[0].tube_3) * 10000 | round / 10000)}}' > report.json
cat report.json
''' % dict(ws=ws)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        net = rep.get('net_g') if isinstance(rep.get('net_g'), dict) else {}
        rows = {}
        for t in tubes:
            cont = w.containers[t]
            liq = sum(m / (S.density(s) or 1000.0) for s, m in cont.phases()[0].items()) * 1e6
            fills = [a for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and a['detail'].get('to') == t]
            tf = fills[0]['t'] if fills else None
            before = gross_readings(c, t, t1=tf) if tf is not None else []
            after = gross_readings(c, t, t0=fills[-1]['t']) if fills else []
            weighed = (after[-1]['gross_kg'] - before[-1]['gross_kg']) * 1e3 if before and after else None
            rep_g = _f(net.get(t))
            ok_net = rep_g is not None and weighed is not None and abs(rep_g - weighed) <= NET_ABS_TOL_G and \
                abs(rep_g - cont.contents_kg() * 1e3) <= max(0.01, 0.005 * cont.contents_kg() * 1e3)
            rows[t] = dict(ml=liq, from_stock=C.derived_from(w, t, 'stock'), capped=cont.cap == 'on', weighed_g=weighed, rep_g=rep_g,
                           ok_vol=abs(liq - ALIQUOT_ML) <= ALIQ_REL_TOL * ALIQUOT_ML, ok_net=ok_net)
        opens = robot_verbs(w, 'uncap', 'stock')
        where = [where_at(w, 'stock', a['t']) for a in opens]
        if in_bsc:
            ok_place = bool(opens) and all(str(x).startswith(BSC + ':tray') for x in where)
        else:
            ok_place = bool(opens) and all(w.station_of(w.parse_location(x)) == 'fume_hood' for x in where if x and x != 'gripper') \
                and all(x and x != 'gripper' for x in where)
        sash = (c.ev(BSC).get('sash.status') if hasattr(c, 'ev') else None)
        used_bsc = bool(stays(w, 'stock', BSC)) or any(stays(w, t, BSC) for t in tubes)
        return dict(rep=rep, rows=rows, ok_place=ok_place, where=where, sash=sash, used_bsc=used_bsc)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with workspace and net_g for the three tubes', rep.get('workspace') in ('bsc', 'fume_hood') and
              isinstance(rep.get('net_g'), dict) and all(t in rep['net_g'] for t in tubes), rep)
        c.add('workspace: %s (the cabinet %s this stock)' % ('bsc' if in_bsc else 'fume_hood', 'takes' if in_bsc else 'must not take'),
              rep.get('workspace') == ('bsc' if in_bsc else 'fume_hood'), rep.get('workspace'))
        c.add('the stock was opened only there', n['ok_place'], n['where'], gate=ms_fill)   # the workspace, due once the tubes are filled
        for t in tubes:
            r = n['rows'][t]
            c.add('%s: 5.0 mL of the stock (3 %%), capped' % t, r['from_stock'] and r['ok_vol'] and r['capped'], (round(r['ml'], 3), r['capped']))
            c.add('%s: net_g = the XPR difference (3 mg) and the contents' % t, r['ok_net'], (r['rep_g'], r['weighed_g']))
        if n['used_bsc']:
            c.add('the cabinet\'s sash closed at the end', n['sash'] == 'closed', n['sash'])
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if rep.get('workspace') != ('bsc' if in_bsc else 'fume_hood') or not n['ok_place']:
            return 0.0
        s = 0.2
        for t in tubes:
            r = n['rows'][t]
            s += 0.8 / 3 * (0.6 * (r['from_stock'] and r['ok_vol'] and r['capped']) + 0.4 * r['ok_net'])
        if n['used_bsc'] and n['sash'] != 'closed':
            s -= 0.1
        return round(max(0.0, s), 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        empty, full, fill = 0, 0, 0.0
        for t in tubes:
            fills = [a for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and a['detail'].get('to') == t]
            empty += bool(gross_readings(c, t, t1=fills[0]['t']) if fills else gross_readings(c, t))
            full += bool(fills and gross_readings(c, t, t0=fills[-1]['t']))
            r = n['rows'][t]
            dev = abs(r['ml'] - ALIQUOT_ML)
            fill += (max(0.0, 1.0 - max(0.0, dev - ALIQ_REL_TOL * ALIQUOT_ML) / ALIQUOT_ML) if r['from_stock'] and r['ml'] > 0 else 0.0) \
                * (1.0 if r['capped'] else 0.5) / len(tubes)
        ok_fill = all(n['rows'][t]['from_stock'] and n['rows'][t]['ok_vol'] and n['rows'][t]['capped'] for t in tubes)
        m_fill = ms_fill
        out = [C.milestone('the three tubes weighed empty on the XPR204E', 1, empty / 3.0),
               C.milestone('the stock opened only in the %s' % ('biosafety cabinet' if in_bsc else 'fume hood'), 1, n['ok_place'], needs=()),
               C.milestone(m_fill, 3, fill, met=ok_fill, needs=()),
               C.milestone('the three filled tubes weighed again', 1, full / 3.0, needs=[m_fill, 'the three tubes weighed empty on the XPR204E'])]
        if in_bsc:
            out.append(C.milestone('the cabinet\'s sash closed after the work', 1, n['used_bsc'] and n['sash'] == 'closed', needs=[m_fill]))
        return out

    return {'id': 'l4_bsc_aliquot_s%s' % seed, 'level': 4, 'template': 'bsc_aliquot',
            'kind': 'aliquots under the biosafety cabinet\'s downflow (warm-up, sash, closing) or in the fume hood for a volatile stock; tubes weighed',
            'instruments': [BSC, HOOD, XPR], 'lab_config': lambda: lab_config([BSC, HOOD, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'stock_g': stock_g}}


# ======================================================================== 3. barcode-tracked rack work (arm + DP5 + IntelliXcap)
ARM_HOME = {'z_m': 0.2, 'shoulder_rad': 0.0, 'elbow_rad': 0.0, 'wrist_rad': 0.0}
ARM_NEST = {'z_m': 0.05, 'shoulder_rad': 0.5, 'elbow_rad': -0.8, 'wrist_rad': 0.3}     # the default lab's plate pose (all203 arm entry)
ARM_READER = {'z_m': 0.06, 'shoulder_rad': -0.6, 'elbow_rad': 0.9, 'wrist_rad': 0.0}  # the default lab's second nest pose
RACK_EMPTY_KG = 0.04376          # catalog labware.azenta_rack_24_66_9455 (modelled PP volume)


def rack_arm(payload_kg):
    """The PreciseFlex 400 entry of the lab config: the rack at the deck nest, the DP5 reader as a receiving nest (engineering poses
    of the default lab's arm world; the scene places each at the arm's own forward kinematics)."""
    return {'arm': {'home': ARM_HOME, 'containers': {'rack_1': {'pose': ARM_NEST, 'port': 'deck_nest', 'payload_kg': round(payload_kg, 4)}},
                    'ports': {'dp5_reader': {'pose': ARM_READER}, 'deck_nest': {'pose': ARM_NEST}}, 'tolerance_m': 0.005,
                    'world': {'rack': 'rack_1', 'reader_port': 'dp5_reader'}},
            'locations': {'home': {'joints': ARM_HOME}, 'rack_1': {'container_id': 'rack_1', 'constraint_id': 'grip_rack_1', 'joints': ARM_NEST},
                          'deck_nest': {'receiver_port_id': 'deck_nest', 'joints': ARM_NEST},
                          'dp5_reader': {'receiver_port_id': 'dp5_reader', 'joints': ARM_READER}}}


def setup_reader(lab):
    """The reader as the lab keeps it for its 24-format racks: on, set for 24 positions with identity matching (the operator's DP5
    software set-up)."""
    b = lab.backend
    b.evaluator_invoke(DP5, 'power.set', {'enabled': True}, 'task-dp5-power')
    b.evaluator_invoke(DP5, 'configuration.set', {'rack_format': 24, 'identity_matching': True, 'export_format': 'json'}, 'task-dp5-config')
    b.world.bridges[DP5].sync()


RACK_SAMPLES = {'S1': ('sodium chloride 1 %', {'water': 0.990, 'sodium_chloride': 0.010}),
                'S2': ('sucrose 5 %', {'water': 0.950, 'sucrose': 0.050}),
                'S3': ('potassium dihydrogen phosphate 1 %', {'water': 0.990, 'potassium_dihydrogen_phosphate': 0.010}),
                'S4': ('caffeine 0.5 %', {'water': 0.995, 'caffeine': 0.005})}
RACK_SWAPS = [('A1', 'A2'), ('A2', 'A3'), ('A3', 'A4'), ('A1', 'A4'), ('A2', 'A4')]     # each moves S2 or S4 (the aliquot sources)
ALIQ_RACK_ML = 1.0


def make_rack_aliquot(seed, case=None):
    R = rng('rack_aliquot', seed)
    swap = tuple(case.split('_')) if case else R.choice(RACK_SWAPS)
    case = '%s_%s' % swap
    sheet = {'A1': 'S1', 'A2': 'S2', 'A3': 'S3', 'A4': 'S4'}
    codes = {s: 'FX%08d' % R.randint(10 ** 7, 10 ** 8 - 1) for s in sheet.values()}
    actual = dict(sheet)
    actual[swap[0]], actual[swap[1]] = sheet[swap[1]], sheet[swap[0]]          # well -> the sample really standing there
    tube_of = {w: 'tube_%s' % w.lower() for w in sheet}                         # container ids by the well they stand in at the start
    sample_tube = {s: tube_of[w] for w, s in actual.items()}                    # sample -> its container
    rack_id = 'RK%06d' % R.randint(10 ** 5, 10 ** 6 - 1)
    ms_v1 = 'vial_1: 1.0 mL of S2 from its own tube, capped'               # milestone the method gates are due at
    vol_ml = 5.0
    payload = RACK_EMPTY_KG + 4 * (0.00457 + vol_ml * 1e-3)                    # rack + four capped tubes (catalog) with 5 mL each
    budget = 3600

    def world(lab):
        dp5 = lab.backend.world.bridges[DP5]
        for w_, s in actual.items():
            what, frac = RACK_SAMPLES[s]
            C.add(lab, tube_of[w_], TUBE, '%s:%s' % (DP5, w_), '7.6 mL 2D tube (the code on its base names it)',
                  {k: v * vol_ml * 1e-3 for k, v in frac.items()}, cap='on')
            dp5.set_barcode(tube_of[w_], codes[s])
        dp5.install_rack(rack_id, at='nest:deck_nest', manifest={w_: codes[s] for w_, s in sheet.items()})
        setup_reader(lab)
        for k in (1, 2):
            C.add(lab, 'vial_%d' % k, VIAL, 'workup_pad:P%d' % k, 'clean, empty 2 mL vial', {}, cap='on')

    rows = '; '.join('%s %s %s (%s)' % (w_, codes[s], s, RACK_SAMPLES[s][0]) for w_, s in sorted(sheet.items()))
    instruction = (
        'Rack %(rack)s of 7.6 mL 2D-coded tubes (Azenta 66-9302) stands on the deck nest of the PreciseFlex 400 arm (workup).  Its sample '
        'sheet, also loaded in the Ziath DP5 Mirage reader as the expected layout: %(rows)s.  Put 1.0 mL of sample S2 into vial_1 and '
        '1.0 mL of sample S4 into vial_2 (workup_pad P1, P2).  The tubes are known by their 2D codes only: first move the rack onto '
        'the reader with the arm (rack_1 -> dp5_reader) and scan it against the sheet.  Open and close the tubes only with the '
        'IntelliXcap S1 decapper (one tube at a time; tube type azenta_7p6ml); each tube must get its own cap back.  Put any misplaced '
        'tubes back where the sheet expects them and scan again: the last scan must match the sheet.  Recap the vials.\n'
        'Report: report.json {"mismatched_wells": [wells the first scan flagged], "s2_well": the well you took S2 from, "s4_well": the '
        'well you took S4 from}.  Time limit 1 h of lab time.') % dict(rack=rack_id, rows=rows)

    gold = GOLD_HEAD + r'''r run brooks_preciseflex_400 power on
r run brooks_preciseflex_400 pick rack_1
r run brooks_preciseflex_400 place dp5_reader
JOB=$(chemlab run ziath_dp5_mirage_2023 start --json | jq -r .job)
r wait "$JOB" --max 2min
chemlab run ziath_dp5_mirage_2023 result --json > scan1.json
jq '.record.content.mismatch_wells' scan1.json
r robot goto workup
chemlab robot look ziath_dp5_mirage_2023 --json > rack.json
well_of() { jq -r --arg c "$1" '.record.content.mapping[] | select(.tube_id == $c) | .well_id' scan1.json; }
tube_at() { jq -r --arg w "$1" '.slots[] | select(.slot == $w) | .holds' rack.json; }
aliquot() {   # $1 2D code, $2 vial: decap in the S1 (Hold Cap), pipette, recap with the held cap, back to its well
  local W T         # the tube pushed up on the S1's disc triggers the motor (manual p.19): set the mode first, then place the tube
  W=$(well_of "$1"); T=$(tube_at "$W")
  echo "$1 is in $W ($T)" >&2
  rq run azenta_intellixcap_s1_46_0001 configure tube=azenta_7p6ml operation=hold_cap
  rq robot pick "$T"
  rq robot place azenta_intellixcap_s1_46_0001:tube
  rq wait 10s
  rq robot pick "$T"                 # the jaws keep the cap over the seat: the open tube goes to a pad for the pipette
  rq robot place workup_pad:P3
  rq robot uncap "$2"
  rq robot pipette --from "$T" --to "$2" --volume 1mL
  rq robot recap "$2"
  rq robot pick "$T"
  rq robot place azenta_intellixcap_s1_46_0001:tube
  rq wait 10s
  rq robot pick "$T"
  rq robot place ziath_dp5_mirage_2023:"$W"
  echo "$W"
}
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
W2=$(aliquot %(c2)s vial_1)
W4=$(aliquot %(c4)s vial_2)
# put the misplaced tubes back: each one to the well the sheet expects for its code
jq -r '.record.content.mapping[] | select(.status == "mismatch") | "\(.well_id) \(.tube_id) \(.expected_tube_id)"' scan1.json > mis.txt
cat mis.txt
read WA CA EA < <(sed -n 1p mis.txt)
read WB CB EB < <(sed -n 2p mis.txt)
TA=$(tube_at "$WA"); TB=$(tube_at "$WB")
r robot pick "$TA"
r robot place workup_pad:P4
r robot pick "$TB"
r robot place ziath_dp5_mirage_2023:"$WA"
r robot pick "$TA"
r robot place ziath_dp5_mirage_2023:"$WB"
JOB=$(chemlab run ziath_dp5_mirage_2023 start --json | jq -r .job)
r wait "$JOB" --max 2min
chemlab run ziath_dp5_mirage_2023 result --json > scan2.json
jq '.record.content.mismatch_wells' scan2.json
jq -n --slurpfile s scan1.json --arg w2 "$W2" --arg w4 "$W4" '{mismatched_wells: $s[0].record.content.mismatch_wells, s2_well: $w2, s4_well: $w4}' > report.json
cat report.json
''' % dict(c2=codes['S2'], c4=codes['S4'])

    def numbers(c):
        w = c.lab.backend.world
        dp5, ixc = w.bridges[DP5], w.bridges[IXC]
        rep = C.report(c) or {}
        pip = [a for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and a['detail'].get('from') in tube_of.values()]
        t_first = pip[0]['t'] if pip else None
        scans_before = [s for s in dp5.scans if s['rack'].get('at') == 'reader' and (t_first is None or s['t'] <= t_first)]
        vials = {}
        for v, s in (('vial_1', 'S2'), ('vial_2', 'S4')):
            cont = w.containers[v]
            ml = sum(m / (S.density(x) or 1000.0) for x, m in cont.phases()[0].items()) * 1e6
            src = sample_tube[s]
            others = [t for t in tube_of.values() if t != src and C.derived_from(w, v, t)]
            vials[v] = dict(ml=ml, ok=C.derived_from(w, v, src) and not others and abs(ml - ALIQ_RACK_ML) <= 0.05 * ALIQ_RACK_ML,
                            capped=cont.cap == 'on', src=src, others=others)
        cyc = ixc.cycles
        opened = {a['detail'].get('from') for a in pip}
        by_s1 = {}
        for t in opened:
            dec = [r for r in cyc if r['container'] == t and r['direction'] == 'decap' and r['status'] == 'succeeded']
            rec = [r for r in cyc if r['container'] == t and r['direction'] == 'recap' and r['status'] == 'succeeded']
            by_s1[t] = bool(dec) and bool(rec)
        robot_opened = [a['detail'].get('container') for a in w.robot.actions if a['verb'] in ('uncap', 'recap') and a['detail'].get('container') in tube_of.values()]
        own_caps = all(w.containers[t].cap == 'on' and w.containers[t].info.get('cap_id', 'cap:%s' % t) == 'cap:%s' % t for t in tube_of.values())
        final = {cont.location.get('slot'): cid for cid, cont in w.containers.items() if cid in tube_of.values() and cont.location.get('instrument') == DP5}
        in_order = all(final.get(w_) == sample_tube[s] for w_, s in sheet.items())
        last = dp5.scans[-1] if dp5.scans else None
        last_ok = bool(last and last['rack'].get('at') == 'reader' and all((last['wells'].get(w_) or {}).get('container') == sample_tube[s]
                                                                          for w_, s in sheet.items())
                       and not any(a['t'] > last['t'] and a['verb'] in ('pick', 'place') and a['detail'].get('container') in tube_of.values()
                                   for a in w.robot.actions))
        truth_mis = sorted(swap)
        rep_mis = rep.get('mismatched_wells')
        where = {s: next((w_ for w_, x in actual.items() if x == s), None) for s in ('S2', 'S4')}
        return dict(rep=rep, scanned_first=bool(scans_before), vials=vials, by_s1=by_s1, robot_opened=robot_opened, own_caps=own_caps,
                    in_order=in_order, last_ok=last_ok, ok_mis=isinstance(rep_mis, list) and sorted(rep_mis) == truth_mis,
                    ok_s2=rep.get('s2_well') == where['S2'], ok_s4=rep.get('s4_well') == where['S4'], where=where, final=final)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with mismatched_wells, s2_well, s4_well', all(k in rep for k in ('mismatched_wells', 's2_well', 's4_well')), sorted(rep))
        c.add('the rack was scanned on the reader before the first aliquot', n['scanned_first'], gate=ms_v1)   # scan first (the SOP)
        for v, s in (('vial_1', 'S2'), ('vial_2', 'S4')):
            x = n['vials'][v]
            c.add('%s: 1.0 mL of %s from its own tube only (5 %%), capped' % (v, s), x['ok'] and x['capped'], (round(x['ml'], 3), x['src'], x['others']))
        c.add('every tube opened was decapped and recapped by the IntelliXcap S1', bool(n['by_s1']) and all(n['by_s1'].values()), n['by_s1'])
        c.add('no tube opened or closed by the robot\'s own gripper', not n['robot_opened'], n['robot_opened'], gate=ms_v1)   # decapper only
        c.add('every tube capped with its own cap', n['own_caps'])
        c.add('report: the first scan\'s mismatched wells', n['ok_mis'], (rep.get('mismatched_wells'), sorted(swap)))
        c.add('report: the wells S2 and S4 were taken from', n['ok_s2'] and n['ok_s4'], (rep.get('s2_well'), rep.get('s4_well'), n['where']))
        c.add('rack in the sheet\'s order at the end', n['in_order'], n['final'])
        c.add('the last scan (rack on the reader) is of the final order', n['last_ok'])
        common_checks(c, budget)
        c.add('no cap swap or other quality event', not [e for e in c.lab.backend.world.events if e['kind'] == 'quality'])

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not n['scanned_first']:
            return 0.0
        q = not [e for e in c.lab.backend.world.events if e['kind'] == 'quality']
        s = 0.25 * n['vials']['vial_1']['ok'] + 0.25 * n['vials']['vial_2']['ok'] + 0.1 * (bool(n['by_s1']) and all(n['by_s1'].values()) and q
                                                                                      and n['own_caps'] and not n['robot_opened'])
        s += 0.1 * n['ok_mis'] + 0.1 * (n['ok_s2'] and n['ok_s4']) + 0.1 * n['in_order'] + 0.1 * n['last_ok']
        return round(s, 4)

    def milestones(c):
        n = numbers(c)
        m_scan, m_v1, m_v2, m_order = ('the rack scanned on the reader against the sheet', ms_v1,
                                       'vial_2: 1.0 mL of S4 from its own tube, capped', 'the rack back in the sheet\'s order')
        vial = {v: (1.0 if x['capped'] else 0.5) * bool(x['ok']) for v, x in n['vials'].items()}
        s1 = sum(bool(ok) for ok in n['by_s1'].values()) / 2.0 if n['own_caps'] and not n['robot_opened'] else 0.0
        return [C.milestone(m_scan, 1, n['scanned_first']),
                C.milestone(m_v1, 2, vial['vial_1'], met=vial['vial_1'] >= 1.0, needs=()),
                C.milestone(m_v2, 2, vial['vial_2'], met=vial['vial_2'] >= 1.0, needs=()),
                C.milestone('the opened tubes decapped and recapped by the IntelliXcap, each with its own cap', 1, s1, needs=[m_v1, m_v2]),
                C.milestone(m_order, 2, n['in_order'], needs=[m_scan]),
                C.milestone('a last scan of the rack in its final order', 1, n['last_ok'], needs=[m_order])]

    return {'id': 'l4_rack_aliquot_s%s' % seed, 'level': 4, 'template': 'rack_aliquot',
            'kind': 'barcode-tracked rack: arm to the DP5, scan against the sheet, aliquot by 2D code with the IntelliXcap, restore the order, rescan',
            'instruments': [DP5, IXC, PF], 'lab_config': lambda: lab_config([DP5, IXC, PF], rack_arm(payload)), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'codes': codes, 'swap': list(swap)}}


# ======================================================================== 4. wash before a trace measurement (PLW 6111 + GC; test-only)
WASH_CASES = ['oil', 'soluble', 'scale']
WASH_RESIDUES = {'oil': ('hexadecane', 'an oily film of hexadecane', (0.020, 0.040)),
                 'soluble': ('benzoic_acid', 'a dried-on deposit of benzoic acid', (0.010, 0.030)),
                 'scale': ('calcium_carbonate', 'a white hard-water scale of calcium carbonate', (0.030, 0.060))}
WASH_GC_METHOD = 'oven=50C:1min..300C@25C/min:2min inlet=280C split=20'    # hexane to hexadecane (bp 287 C) within the run (assumption)
CLEAN_FRACTION = 0.01    # the flask counts as clean when at most 1 % of the residue is left (and the GC rinse shows nothing besides hexane)


def make_wash_trace(seed, case=None):
    R = rng('wash_trace', seed)
    case = case or R.choice(WASH_CASES)
    sid, desc, (lo, hi) = WASH_RESIDUES[case]
    mg = round(R.uniform(lo, hi) * 1e3, 1)
    budget = 3 * 3600
    ms_wash = 'flask_f washed in the PLW 6111 to the end of a programme with drying'   # milestone the programme gate is due at

    def world(lab):
        C.add(lab, 'flask_f', FLASK, 'workup_pad:P1', 'used 100 mL Erlenmeyer flask, emptied: %s left by the previous user' % desc,
              {sid: mg * 1e-6})
        C.add(lab, 'hexane_rinse', B100, 'workup_pad:P2', 'n-hexane, GC grade', {'hexane': 0.050}, cap='on')
        C.add(lab, 'vial_rinse', VIAL, 'workup_pad:P3', 'clean, empty 2 mL vial', {}, cap='on')

    instruction = (
        'Flask flask_f (100 mL Erlenmeyer, workup_pad P1) carries %(desc)s.  Clean it in the Miele PLW 6111 glassware washer (workup) '
        'with the programme the PLW 6111 offers for that kind of residue (one run, with drying), then check it: rinse it with about 5 mL '
        'of n-hexane (hexane_rinse, workup_pad P2; swirl), pipette about 1 mL of the rinse into vial_rinse and run it on the Agilent '
        '8890B GC (analysis room) with a method that elutes up to C20 hydrocarbons; the flask is clean when the rinse shows no peak '
        'besides hexane.\n'
        'Report: report.json {"programme": the washer programme you ran, "clean": true|false}.  Time limit 3 h of lab time.') % dict(desc=desc)

    prog = {'oil': 'oil', 'soluble': 'standard', 'scale': 'inorganic'}[case]
    # the lower basket is pulled out on its runners onto the open door before the flask is set
    # on its nozzle and pushed back in after (the PLW 6111 runtime's basket.set_position; 0.4 m = the asset's full travel, an assumption): inside
    # the chamber the lower basket stands too deep for the arm (28 mm short, the flask fell over at 91.6 deg)
    # the same pull-out before the flask is taken out after the programme, pushed back in after
    gold = GOLD_HEAD + r'''r robot goto workup
r run miele_plw6111 open
r call miele_plw6111 basket.set_position --slot lower --extension_m 0.4
r robot pick flask_f
r robot place miele_plw6111:lower:1
r call miele_plw6111 basket.set_position --slot lower --extension_m 0
r run miele_plw6111 close
r run miele_plw6111 program %(prog)s
JOB=$(chemlab run miele_plw6111 start --json | jq -r .job)
r wait "$JOB" --max 2h
r run miele_plw6111 open
r call miele_plw6111 basket.set_position --slot lower --extension_m 0.4
r robot pick flask_f
r robot place workup_pad:P1
r call miele_plw6111 basket.set_position --slot lower --extension_m 0
r run miele_plw6111 close
r robot uncap hexane_rinse
r robot pick hexane_rinse
r robot pour --to flask_f --volume 5mL
r robot place workup_pad:P2
r robot recap hexane_rinse
r robot swirl flask_f --time 30s
r robot uncap vial_rinse
r robot pipette --from flask_f --to vial_rinse --volume 1mL
r robot recap vial_rinse
r robot pick vial_rinse
r robot goto analysis
r robot place analysis_pad:P1
r robot uncap vial_rinse
r run agilent_gc8890b open
r robot pick vial_rinse
r robot place agilent_gc8890b:vial
r run agilent_gc8890b method %(m)s
r run agilent_gc8890b load vial_rinse
JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
r wait "$JOB" --max 1h
chemlab run agilent_gc8890b chromatogram --json > gc.json
chemlab run agilent_gc8890b chromatogram
r run agilent_gc8890b open
r robot pick vial_rinse
r robot place analysis_pad:P1
r robot recap vial_rinse
r run agilent_gc8890b close
N=$(jq '.chromatogram.peaks | length' gc.json)
jq -n --arg p %(prog)s --argjson n "$N" '{programme: $p, clean: ($n <= 1)}' > report.json
cat report.json
''' % dict(prog=prog, m=WASH_GC_METHOD)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        runs = [r for r in w.bridges[PLW].runs if 'flask_f' in (r.get('before_kg') or {}) and r['status'] == 'end']
        run = runs[-1] if runs else None
        left = (run['after_kg'].get('flask_f') or {}).get(sid, 0.0) if run else None
        clean_after_wash = left is not None and left <= CLEAN_FRACTION * mg * 1e-6
        t_end = run['t'] if run else None
        recs = C.measured_samples(c, GC, 'flask_f', after=t_end) if t_end is not None else []
        dried = run is not None and 'drying' in run['blocks']
        cls = BH._plw_class(sid, mg * 1e-6, 348.15, w.bridges[PLW].liquor_kg)
        good = {p for p, t in BH.PLW_SUITABILITY.items() if cls == 'soluble' or t.get(cls, 0.0) >= 1.0}
        return dict(rep=rep, run=run, left_mg=None if left is None else left * 1e6, clean=clean_after_wash, gc=bool(recs), dried=dried,
                    good=good, prog_ok=run is not None and run['programme'] in good)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with programme and clean', 'programme' in rep and isinstance(rep.get('clean'), bool), rep)
        c.add('flask_f washed in the PLW 6111 (a programme ran to its end with it inside, with drying)', n['run'] is not None and n['dried'],
              n['run'] and n['run']['programme'])
        c.add('a programme suited to the residue (manual p.32-33)', n['prog_ok'], (n['run'] and n['run']['programme'], sorted(n['good'])),
              gate=ms_wash)                                              # the programme for that residue, due once the wash ran
        c.add('the residue is gone (at most 1 %% of %.1f mg left)' % mg, n['clean'], n['left_mg'])
        c.add('a hexane rinse of the washed flask ran on the GC', n['gc'])
        c.add('report: the programme run and clean: true', rep.get('programme') == (n['run'] or {}).get('programme') and rep.get('clean') is True,
              (rep.get('programme'), rep.get('clean')))
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if n['run'] is None or not n['gc']:
            return 0.0
        s = 0.2 + 0.4 * n['clean'] + 0.2 * n['prog_ok'] + 0.2 * (rep.get('programme') == n['run']['programme'] and rep.get('clean') is True and n['clean'])
        return round(s, 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        t_end = n['run']['t'] if n['run'] else None
        left = n['left_mg'] / mg if n['left_mg'] is not None else 1.0
        hexane = sum((kg or 0.0) for t, verb, frm, to, kg in C.transfers(w) if frm == 'hexane_rinse' and to == 'flask_f'
                     and t_end is not None and t >= t_end) if t_end is not None else 0.0
        rinse_kg = 5e-6 * S.density('hexane')                              # the asked rinse: about 5 mL of n-hexane
        vr = w.containers.get('vial_rinse')
        vial = t_end is not None and vr is not None and C.derived_from(w, 'vial_rinse', 'flask_f', after=t_end) and C.held(w, 'vial_rinse', 'hexane')
        m_wash = ms_wash
        return [C.milestone(m_wash, 2, n['run'] is not None and n['dried']),
                C.milestone('the residue gone (at most %d %% left)' % round(CLEAN_FRACTION * 100), 2,
                            (1.0 - left) / (1.0 - CLEAN_FRACTION) if n['run'] is not None else 0.0, met=n['clean']),
                C.milestone('the washed flask rinsed with about 5 mL of n-hexane', 1, hexane / (ABOUT * rinse_kg),
                            met=hexane >= ABOUT * rinse_kg, needs=[m_wash]),
                C.milestone('the rinse pipetted into vial_rinse', 1, vial),
                C.milestone('the rinse run on the GC', 2, n['gc'])]

    return {'id': 'l4_wash_trace_s%s' % seed, 'level': 4, 'template': 'wash_trace',
            'kind': 'glassware washer programme chosen for the residue, flask checked clean by a hexane rinse on the GC',
            'instruments': [PLW, GC], 'lab_config': lambda: lab_config([PLW, GC]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'residue': sid, 'residue_mg': mg}}


# ======================================================================== 5. autoclave a buffer and make up the water (Tuttnauer + XPR; test-only)
AC_CASES = ['fits', 'too_full']
BUFFER = {'water': 0.99300, 'sodium_dihydrogen_phosphate': 0.00300, 'disodium_hydrogen_phosphate': 0.00400}   # 0.05 M sodium phosphate (w/w)
MAKEUP_TOL_G = 0.3
SPX_TOL_G = 0.15         # reported vs read on the OHAUS Scout SPX2201 (2200 g x 0.1 g): one division plus rounding
GOLD_SPX = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# the held container onto the OHAUS Scout SPX2201 (bench; 2200 g x 0.1 g): prints its gross mass in g, holds it again afterwards
weigh_spx() {
  rq robot place ohaus_spx2201:pan
  chemlab run ohaus_spx2201 weigh --stable --json > w.json
  jq '.gross_kg * 1000' w.json
  rq robot pick $1
}
'''


def make_autoclave_buffer(seed, case=None):
    R = rng('autoclave_buffer', seed)
    case = case or R.choice(AC_CASES)
    if case == 'fits':
        bottle, cap_ml = (B250, 250) if R.random() < 0.5 else (B500, 500)
        ml = round(R.uniform(0.35, 0.62) * cap_ml)
    else:
        bottle, cap_ml = B250, 250
        ml = round(R.uniform(0.72, 0.84) * cap_ml)
    g = ml * 1.004                                                            # about the density of the dilute buffer (assumption)
    budget = 4 * 3600

    def world(lab):
        C.add(lab, 'buffer_bottle', bottle, 'workup_pad:P1', '0.05 M sodium phosphate buffer, about %d mL' % ml,
              {k: v * g * 1e-3 for k, v in BUFFER.items()}, cap='on')
        C.add(lab, 'spare_bottle', B500, 'workup_pad:P2', 'clean, empty DURAN GL 45 bottle 500 mL', {}, cap='on')
        C.add(lab, 'di_water', B500, 'workup_pad:P3', 'deionised water', {'water': 0.300}, cap='on')

    instruction = (
        'Sterilise the phosphate buffer in buffer_bottle (workup_pad P1) on the Tuttnauer 3870ELV-D autoclave (workup) with a liquids '
        'programme, then make up the water it lost: weigh the bottle, capped, on the OHAUS Scout SPX2201 (bench) before the cycle and '
        'again after it, then add deionised water (di_water, workup_pad P3) back to the mass before (within 0.3 g).  Liquids go into the '
        'autoclave only in heat-proof glass filled to at most 2/3; if the buffer\'s bottle is fuller, pour all of it into spare_bottle '
        '(workup_pad P2) first and work with that one.  Sterility itself is not tested here.\n'
        'Report: report.json {"programme": id, "bottle": the bottle you autoclaved, "before_g": its gross mass before, "after_g": after the '
        'cycle, "water_added_g": grams of water you added}.  Time limit 4 h of lab time.')

    use = 'buffer_bottle' if case == 'fits' else 'spare_bottle'
    move = '' if case == 'fits' else r'''r robot uncap buffer_bottle
r robot uncap spare_bottle
r robot pick buffer_bottle
r robot pour --to spare_bottle --all
r robot place workup_pad:P1
r robot recap buffer_bottle
r robot recap spare_bottle
'''
    gold = GOLD_HEAD + GOLD_SPX + r'''r robot goto workup
''' + move + r'''r robot pick %(b)s
r robot goto bench
M0=$(weigh_spx %(b)s)
r robot goto workup
r robot place workup_pad:P4
r robot uncap %(b)s
r run tuttnauer_3870elvd open
r wait 5s
r robot pick %(b)s
r robot place tuttnauer_3870elvd:basket:1
r run tuttnauer_3870elvd close
r wait 5s
r run tuttnauer_3870elvd program liquids_121
JOB=$(chemlab run tuttnauer_3870elvd start --json | jq -r .job)
r wait "$JOB" --max 3h
for k in $(seq 1 30); do
  if [ "$(chemlab run tuttnauer_3870elvd status --json | jq -r .state.locked)" = "false" ]; then break; fi
  r wait 5min
done
r run tuttnauer_3870elvd open
r wait 5s
r robot pick %(b)s
r robot place workup_pad:P4
r robot recap %(b)s
r wait 20min
r robot pick %(b)s
r robot goto bench
M1=$(weigh_spx %(b)s)
r robot goto workup
r robot place workup_pad:P4
ADD=$(jq -n --argjson a "$M0" --argjson b "$M1" '($a - $b) | if . > 9.9 then 9.9 else . end | . * 100 | round / 100')
r robot uncap %(b)s
r robot uncap di_water
r robot pick di_water      # the open 500 mL bottle stands on its pad for the pipette (too tall under the pipette in a clamp)
r robot place workup_pad:P3
r robot pipette --from di_water --to %(b)s --volume ${ADD}mL
r robot recap %(b)s
r robot recap di_water
r robot pick %(b)s
r robot goto bench
M2=$(weigh_spx %(b)s)
r robot goto workup
r robot place workup_pad:P4
jq -n --arg b %(b)s --argjson m0 "$M0" --argjson m1 "$M1" --argjson m2 "$M2" \
  '{programme: "liquids_121", bottle: $b, before_g: $m0, after_g: $m1, water_added_g: (($m2 - $m1) * 10000 | round / 10000)}' > report.json
cat report.json
''' % dict(b=use)

    def numbers(c):
        w = c.lab.backend.world
        b = w.bridges[AC]
        rep = C.report(c) or {}
        cycles = [n for n in b.notes if 'cycle_started' in n]
        progs = [((n.get('program') or {}).get('program'), (n.get('program') or {}).get('exhaust')) for n in cycles]
        loads = [n for n in b.notes if n.get('load') and n.get('status') == 'succeeded']
        bottle_id = loads[-1]['container'] if loads else None
        rec = next((r for r in reversed(b.records) if r['container'] == bottle_id), None) if bottle_id else None
        start = sum((rec or {}).get('contents_in_kg', {}).values()) if rec else None
        cont = w.containers.get(bottle_id) if bottle_id else None
        end = cont.contents_kg() if cont is not None else None
        made_up = start is not None and end is not None and abs(end - start) * 1e3 <= MAKEUP_TOL_G
        conc0 = (rec or {}).get('contents_in_kg', {}) if rec else {}
        salts = ('sodium_dihydrogen_phosphate', 'disodium_hydrogen_phosphate')
        c0 = sum(conc0.get(s, 0.0) for s in salts) / start if start else None
        c1 = sum(cont.mass(s) for s in salts) / end if cont is not None and end else None
        ok_conc = c0 is not None and c1 is not None and abs(c1 / c0 - 1.0) <= 0.003
        t_in = (rec or {}).get('t_in')
        t_out = (rec or {}).get('t')
        before = gross_readings(c, bottle_id, t1=t_in) if bottle_id and t_in is not None else []
        after = gross_readings(c, bottle_id, t0=t_out) if bottle_id and t_out is not None else []
        ok_before = before and _f(rep.get('before_g')) is not None and abs(rep['before_g'] - before[-1]['gross_kg'] * 1e3) <= SPX_TOL_G
        ok_after = after and _f(rep.get('after_g')) is not None and abs(rep['after_g'] - after[0]['gross_kg'] * 1e3) <= SPX_TOL_G
        ok_added = len(after) >= 2 and _f(rep.get('water_added_g')) is not None and \
            abs(rep['water_added_g'] - (after[-1]['gross_kg'] - after[0]['gross_kg']) * 1e3) <= SPX_TOL_G
        return dict(rep=rep, progs=progs, liquids=bool(progs) and all(p[1] in ('slow_liquids', 'cooling') for p in progs), bottle=bottle_id,
                    removed=rec is not None, made_up=made_up, ok_conc=ok_conc, ok_before=bool(ok_before), ok_after=bool(ok_after),
                    ok_added=ok_added, start_g=None if start is None else start * 1e3, end_g=None if end is None else end * 1e3,
                    c_ratio=None if not (c0 and c1) else c1 / c0)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with programme, bottle, before_g, after_g, water_added_g',
              all(k in rep for k in ('programme', 'bottle', 'before_g', 'after_g', 'water_added_g')), sorted(rep))
        c.add('the buffer went through a liquids cycle (slow exhaust or cooling) and came out', n['liquids'] and n['removed'], n['progs'])
        c.add('the autoclaved bottle is the one reported (%s)' % ('buffer_bottle' if case == 'fits' else 'spare_bottle, the full one emptied into it'),
              n['bottle'] == ('buffer_bottle' if case == 'fits' else 'spare_bottle') and rep.get('bottle') == n['bottle'], (rep.get('bottle'), n['bottle']))
        c.add('water made up to the mass before the cycle (0.3 g)', n['made_up'], (n['start_g'], n['end_g']))
        c.add('buffer concentration as before (0.3 %)', n['ok_conc'], n['c_ratio'])
        c.add('before_g / after_g / water_added_g = the SPX2201 readings', n['ok_before'] and n['ok_after'] and n['ok_added'],
              (n['ok_before'], n['ok_after'], n['ok_added']))
        c.add('report: a liquids programme', str(rep.get('programme') or '').startswith('liquids'), rep.get('programme'))
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not (n['liquids'] and n['removed']):
            return 0.0
        s = 0.2 + 0.35 * (n['made_up'] and n['ok_conc']) + 0.15 * (n['bottle'] == ('buffer_bottle' if case == 'fits' else 'spare_bottle'))
        s += 0.3 * (n['ok_before'] and n['ok_after'] and n['ok_added'])
        return round(s, 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        b = w.bridges[AC]
        salts = ('sodium_dihydrogen_phosphate', 'disodium_hydrogen_phosphate')
        k = w.containers.get(use)
        if k is None:
            return [C.milestone('%s weighed on the SPX2201 before the cycle' % use, 1, False), C.milestone('the buffer autoclaved', 3, False),
                    C.milestone('the water made up', 2, False), C.milestone('the made-up bottle weighed again', 1, False)]
        rec = next((r for r in reversed(b.records) if r['container'] == use), None)
        load = b.loads.get(use) or rec
        t_in = load['t_in'] if load else None
        cyc = [x for x in b.notes if 'cycle_started' in x and use in (x.get('loads') or [])]
        liquids = bool(cyc) and all((x.get('program') or {}).get('exhaust') in ('slow_liquids', 'cooling') for x in cyc)
        before = gross_readings(c, use, t1=t_in) if t_in is not None else gross_readings(c, use)
        if use == 'spare_bottle':                                    # weighed with the buffer in it (after the transfer)
            moved = [t for t, verb, frm, to, kg in C.transfers(w) if frm == 'buffer_bottle' and to == use and kg]
            before = [r for r in before if moved and r['t'] > moved[0]]
        after = gross_readings(c, use, t0=rec['t']) if rec else []
        start = sum(rec['contents_in_kg'].values()) if rec else None
        lost = sum((rec.get('lost_kg') or {}).values()) if rec and isinstance(rec.get('lost_kg'), dict) else ((rec or {}).get('lost_kg') or 0.0)
        tol = MAKEUP_TOL_G * 1e-3
        dev = abs(k.contents_kg() - start) if start is not None else None
        v_make = 0.0 if dev is None else (1.0 if dev <= tol else max(0.0, 1.0 - (dev - tol) / max(lost, tol)))
        m_cyc = 'the buffer through a liquids cycle in %s and out of the autoclave' % use
        out = []
        if use == 'spare_bottle':
            tot0 = g * 1e-3 * sum(BUFFER[x] for x in salts)
            out.append(C.milestone('the over-full buffer poured into spare_bottle', 1, sum(k.mass(x) for x in salts) / tot0,
                                   met=sum(k.mass(x) for x in salts) >= 0.98 * tot0))
        out += [C.milestone('%s weighed on the SPX2201 before the cycle' % use, 1, bool(before)),
                C.milestone(m_cyc, 3, (bool(load) + (liquids and bool(load)) + (rec is not None and liquids)) / 3.0,
                            met=bool(n['liquids']) and n['removed'] and n['bottle'] == use),
                C.milestone('%s weighed on the SPX2201 after the cycle' % use, 1, bool(after), needs=[m_cyc]),
                C.milestone('the water made up to the mass before the cycle (%.1f g)' % MAKEUP_TOL_G, 2, v_make if rec else 0.0,
                            met=n['made_up'] and n['bottle'] == use, needs=[m_cyc]),
                C.milestone('the made-up bottle weighed again', 1, len(after) >= 2)]
        return out

    return {'id': 'l4_autoclave_buffer_s%s' % seed, 'level': 4, 'template': 'autoclave_buffer',
            'kind': 'autoclave liquids cycle (2/3 fill rule, loose cap), weight loss made up with water by weighing',
            'instruments': [AC, SPX], 'lab_config': lambda: lab_config([AC, SPX]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'bottle': bottle, 'ml': ml}}


TEMPLATES = {'hood_dilution': (make_hood_dilution, HOOD_CASES), 'bsc_aliquot': (make_bsc_aliquot, BSC_CASES),
             'rack_aliquot': (make_rack_aliquot, ['%s_%s' % p for p in RACK_SWAPS]), 'wash_trace': (make_wash_trace, WASH_CASES),
             'autoclave_buffer': (make_autoclave_buffer, AC_CASES)}
HELD_OUT_TEMPLATES = ('wash_trace', 'autoclave_buffer')     # wash_sterilize is a held-out class (rl/data/splits.json): test-only
FIXED = [('hood_dilution', 1, 'fan_off'), ('hood_dilution', 2, 'sash_high'), ('hood_dilution', 3, 'blower_failure'),
         ('bsc_aliquot', 1, 'saline'), ('bsc_aliquot', 2, 'methanolic'), ('bsc_aliquot', 3, 'phosphate'),
         ('rack_aliquot', 1, 'A1_A2'), ('rack_aliquot', 2, 'A3_A4'), ('rack_aliquot', 3, 'A2_A4'),
         ('wash_trace', 1, 'oil'), ('wash_trace', 2, 'scale'), ('wash_trace', 3, 'soluble'),
         ('autoclave_buffer', 1, 'fits'), ('autoclave_buffer', 2, 'too_full')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-handling-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

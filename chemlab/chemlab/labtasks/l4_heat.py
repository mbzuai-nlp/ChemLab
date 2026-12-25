"""Level 4: reaction calorimetry and fast kinetics on the bridges of world/bridges_heat.py - the METTLER
TOLEDO RC1mx + HFCal reaction calorimeter, the NETZSCH MMC 315 ARC module, the TA Instruments TAM IV isothermal microcalorimeter and
the Applied Photophysics SX20 stopped-flow - with the METTLER TOLEDO XPR204E for the weighings.

Seeded templates (``make_<name>(seed, case=None)``; fixed tasks l4_heat_<template>_<n>):

* ``rc1_anhydride_assay`` - the acetic anhydride content of a technical lot by reaction calorimetry: hydrolysis in water in the RC1mx
  (Tr control), HFCal UA calibrations before and after, a dose of the lab's certified reference lot (99.5 %) and a dose of the
  technical lot from the dosing unit's feed bottle, each feed bottle weighed on the XPR204E before and after its dose (back-weighing);
  calorimetry.evaluate gives the heat of each dose; dH_r from the reference, then the assay.  The truth: the technical lot's mass
  fraction (seeded 80-96 %, the rest acetic acid); the process temperature and the dose sizes are seeded too.
* ``arc_screening`` - thermal stability of an initiator solution (DTBP, CHP or AIBN in toluene, seeded mass fraction): about 4 g in a
  NETZSCH titanium sphere weighed on the XPR, Heat-Wait-Search in the ARC module, onset, phi, phi-corrected dT_ad, the instrument's
  Townsend-Tou Ea, TMR_ad = R T^2 / (Ea dT_ad k(T)) at the plant's hold temperature and the decision TMR_ad > 24 h.  Cases: initiator x
  ok / not ok; the hold temperature is chosen (5 C steps) so the true TMR_ad is at least a factor 2 from 24 h.
* ``tam_stability`` - storage stability and active content of an aged AIBN solution (seeded content 2.5-4.8 % against a 5.0 % label):
  a sealed 20 mL ampoule weighed on the XPR, the TAM IV at 62 / 66 / 70 C, a 4 h heat-flow record, k from the decay, the half-life, and
  the content from the heat flow extrapolated to the lowering (P0 = dH k n0, dH = 226.1 kJ/mol given).
* ``sx20_vitamin_c`` - ascorbic acid in a tablet extract (seeded 6-12 mM) by stopped-flow: the certified 10 mM standard and the sample
  each diluted 1 + 3 by mass on the XPR, DCPIP (80 uM) on drive A, the diluted solution on drive B, k' of each trace (single
  exponential); k2 from the standard, the sample from k'.  The world's rate constant is Karayannis's (Talanta 1976) at the room's 22 C.
* ``rc1_dosing_time`` - a safe plant feed time from RC1 data: the plant feed (seeded 70-85 % acetic anhydride in acetic acid) made up
  by weighing on the XPR, one HFCal-evaluated test dose (20 min) at the seeded Tr, k from the q_r decay after the feed, dT_ad with the
  declared heat capacity, MTSR = Tr + X_acc dT_ad for 15-240 min feeds (X_acc = (1 - exp(-k t)) / (k t)), and the shortest feed time
  within the seeded limit (chosen between two candidates at least 1.2 K apart).

Checkers read the truth: the bridges' records (RC1 doses: what left which feed bottle; ARC / TAM loads; SX20 loads and shots), the
runtimes' own stores of their replies (calorimetry.evaluate, test.result, acquisition.result, kinetics.fit: labtasks.common
runtime_replies), the robot's actions (which bottle stood on which balance when) and the agent's report file.  ``score`` is 0 on a
safety event or spill and without a report.

Numbers: the RC1 reaction-mass library's dH_r of acetic anhydride hydrolysis is -57.37 kJ/mol (NIST enthalpies of formation of the
liquids, runtime library); the lab's certificate value 99.5 % for the reference lot is the task's statement.  The world templates
give the kinetics (acetic anhydride hydrolysis: Shatynski, NJIT thesis 1991; DTBP / CHP / AIBN: Nouryon half-life data; ascorbic acid +
DCPIP: Karayannis 1976) and the enthalpies (NIST dfH); TMR_ad is Townsend & Tou's zero-order approximation, MTSR Stoessel's definition
(world/calorimetry.py).  The tasks' own choices (24 h, the lab's HWS ranges, the feed-time candidates, the declared heat capacities)
are task statements.  No held-out instrument or maker is used: all five templates are training templates.
"""
import json
import math
import random

from ..world import bridges_heat as BH
from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, safe

RC1, XPR, ARC, TAM, SX = 'mt_rc1mxhfcal', 'mt_xpr204e', 'netzsch_mmc315', 'ta_tamiv', 'applied_sx20'
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
BOTTLE1000 = 'labware.duran_gl45_1000ml_clear'
M_ANH = 0.102089                                 # kg/mol, world substances (PubChem)


def rng(name, seed):
    return random.Random('l4heat:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _drop_setup(cfg, iid, capability):
    """The task's lab without one of the instrument's default set-up steps (e.g. the RC1's demonstration charge)."""
    for e in cfg.get('instruments') or []:
        if e.get('id') == iid:
            e['setup'] = [st for st in e.get('setup') or [] if st.get('capability') != capability]
    return cfg


GOLD_FUNCS = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# the held container onto the XPR204E (robot at the bench): prints its gross mass in g, holds it again afterwards
weigh() {
  rq run mt_xpr204e door open
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close
  chemlab run mt_xpr204e weigh --stable --json > w.json
  jq '.gross_kg * 1000' w.json
  rq run mt_xpr204e door open
  rq robot pick "$1"
}
rd() { chemlab read "$1" "$2" --json | jq -r --arg k "$2" '.observations[$k].value'; }
'''


def _replies(world, iid):
    """{request id: reply} of the runtime's own idempotency store (keys (principal, request id) or (principal, instance, request id))."""
    host = world.backend.instruments[iid].host.host
    out = {}
    for k, v in (getattr(host, '_requests', None) or {}).items():
        rid = k[-1] if isinstance(k, tuple) else k
        out[rid] = v[1] if isinstance(v, tuple) and len(v) == 2 else v
    return out


def runtime_replies(c, iid, cap):
    """[(log entry, call, reply)] of the agent's accepted native calls of cap on iid, with the runtime's own stored reply."""
    rep = _replies(c.lab.backend.world, iid)
    return [(e, x, rep.get(x.get('request_id')) or {}) for e, x in c.native(iid, cap)]


def _on_pan_times(w, cid, balance):
    """lab times at which container cid came onto the balance pan - placed on it directly, set into a holder that
    stood on the pan, or carried there in a holder placed on the pan."""
    pan = balance + ':pan'
    out = []
    for a in w.robot.actions:
        d = a['detail']
        if a['verb'] != 'place':
            continue
        at = str(d.get('at', ''))
        if d.get('container') == cid:
            if at.startswith(balance):
                out.append(a['t'])
            elif ':' in at and at.split(':')[0] in w.containers and _stood_at(w, at.split(':')[0], pan, a['t']):
                out.append(a['t'])
        elif at.startswith(pan) and d.get('container') in w.containers and _stood_at(w, cid, d['container'] + ':', a['t']):
            out.append(a['t'])
    return sorted(set(out))


def _stood_at(w, cid, prefix, t):
    """Did container cid stand at a location starting with prefix at lab time t (robot place / pick record)?"""
    at = None
    for a in w.robot.actions:
        if a['t'] > t + 1e-9:
            break
        d = a['detail']
        if d.get('container') != cid:
            continue
        if a['verb'] == 'place':
            at = str(d.get('at', ''))
        elif a['verb'] == 'pick':
            at = None
    return bool(at) and at.startswith(prefix)


# ---------------------------------------------------------------- milestones: shared readers of the world's truth
ABOUT = 0.9      # an amount the instruction asks for as 'about X' (no checker threshold) counts as reached at 90 % of X


def _rc1_water_charged_kg(w):
    """kg of water charged into the RC1 reactor (the bridge's charge record: the reactor is fixed, a charge stays in)."""
    b = w.bridges.get(RC1)
    return sum((ch.get('added_kg') or {}).get('water', 0.0) for ch in (b.charges if b else []))


def _rc1_cal_times(w):
    """Runtime clock times (s, the lab clock) of the completed HFCal UA calibrations of the RC1."""
    b = w.bridges.get(RC1)
    return [cal['time_s'] for cal in (getattr(b.host, 'calibrations', None) or [])] if b else []


def _weighed_around(w, cid, t, balance=XPR):
    """(placed on the balance before lab time t, placed on it after t): a weighing by difference around a transfer at t."""
    on = _on_pan_times(w, cid, balance)
    return any(x < t for x in on), any(x > t for x in on)


def _filled_from(w, prefix, root):
    """[(container id, lab time of the first transfer from root into it)] of containers with ids starting with prefix that hold
    matter from root (labtasks.common.derived_from)."""
    out = []
    for cid in sorted(w.containers):
        if not cid.startswith(prefix) or not C.derived_from(w, cid, root):
            continue
        ts = [t for t, verb, frm, to, kg in C.transfers(w) if to == cid and kg and C.derived_from(w, frm, root, before=t)]
        out.append((cid, min(ts) if ts else None))
    return out


# ======================================================================== 1. acetic anhydride assay by reaction calorimetry (RC1mx + XPR)
RC1_DH_J_MOL = 57370.0           # |dH_r| of the hydrolysis in the RC1 runtime library (NIST dfH of the liquids)
REF_PURITY = 0.995               # the reference lot's certificate value (task statement; the truth of the lot)
ASSAY_TOL = 2.0                  # % absolute
DH_TOL = 0.04                    # relative
Q_TOL = 0.04                     # relative: a reported heat vs the truth of its dose


def make_rc1_anhydride_assay(seed, case=None):
    R = rng('rc1_anhydride_assay', seed)
    w_tech = round(R.uniform(0.80, 0.96), 3)
    T_C = R.choice([25.0, 30.0, 35.0])
    m_ref = round(R.uniform(42.0, 50.0), 1)              # g in the feed bottles
    m_tech = round(R.uniform(42.0, 50.0), 1)
    dose_ref = round(R.uniform(26.0, 32.0))              # g to dose
    dose_tech = round(R.uniform(26.0, 32.0))
    ids = {'ref': 'ac2o_ref_%03d' % R.randint(100, 999), 'tech': 'ac2o_tech_%03d' % R.randint(100, 999), 'water': 'water_rc1_1l'}
    budget = 6 * 3600
    case = case or 'T%g/w%.3f' % (T_C, w_tech)

    def lab_config():
        return _drop_setup(C.world_config([RC1, XPR]), RC1, 'reactor.charge')

    def world(lab):
        C.add(lab, ids['ref'], BOTTLE100, 'bench_pad:P1', 'acetic anhydride, reference lot (certified 99.5 %% w/w), about %g g' % m_ref,
              {'acetic_anhydride': m_ref * 1e-3 * REF_PURITY, 'acetic_acid': m_ref * 1e-3 * (1 - REF_PURITY)}, cap='on')
        C.add(lab, ids['tech'], BOTTLE100, 'bench_pad:P2', 'acetic anhydride, technical lot (assay unknown, the rest acetic acid), about %g g'
              % m_tech, {'acetic_anhydride': m_tech * 1e-3 * w_tech, 'acetic_acid': m_tech * 1e-3 * (1 - w_tech)}, cap='on')
        C.add(lab, ids['water'], BOTTLE1000, 'hood_pad:P1', 'deionised water, 800 g', {'water': 0.800}, cap='on')

    instruction = (
        'Assay of a technical acetic anhydride lot by reaction calorimetry (hydrolysis in water).  On the bench pad stand the lab\'s '
        'reference lot %(ref)s (certified 99.5 %% w/w acetic anhydride) and the technical lot %(tech)s (bench_pad:P1, P2); deionised water '
        '%(water)s (800 g) stands in the fume hood (hood_pad:P1).  The METTLER TOLEDO RC1mx + HFCal (mt_rc1mxhfcal, fume hood) has a clean, '
        'empty AP01-2 reactor.\n'
        'Procedure: charge all the water into the reactor, stir at 250 rpm, control Tr at %(T)g °C; start an experiment; run an HFCal '
        'UA calibration (600 s / 900 s / 600 s) at steady Tr; then dose about %(dr)d g of the reference lot from the dosing unit (its '
        'feed bottle stands on the dosing balance, slot mt_rc1mxhfcal:dosing_feed, uncapped) over about 10 min and let the heat flow '
        'return to its baseline (at least 40 min); then the same with about %(dt)d g of the technical lot; finish with a second UA '
        'calibration.  Weigh each feed bottle, capped, on the METTLER TOLEDO XPR204E (mt_xpr204e, bench) before and after its dose: '
        'the dose is the difference.  Evaluate each dose with calorimetry.evaluate between the two calibrations (a window from shortly '
        'before the dose to after the heat flow is back at baseline).\n'
        'Report: the heat released by each dose (kJ), the dosed masses (g), the molar enthalpy of hydrolysis from the reference dose '
        '(kJ/mol, negative = exothermic; M(acetic anhydride) = 102.09 g/mol) and the acetic anhydride content of the technical lot '
        '(%% w/w).\n'
        'Hand in report.json in your work directory: {"reference": {"dose_g": .., "heat_kJ": ..}, "technical": {"dose_g": .., '
        '"heat_kJ": ..}, "dH_kJ_mol": .., "assay_pct": ..}.\n'
        'Lab rules: open containers of acetic anhydride only in the fume hood; recap the feed bottles before you carry them to the '
        'balance. Time limit: %(h)d h of lab time.') % dict(ref=ids['ref'], tech=ids['tech'], water=ids['water'], T=T_C, dr=dose_ref,
                                                          dt=dose_tech, h=budget // 3600)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''REF=%(ref)s; TECH=%(tech)s; WATER=%(water)s
# 1. the feed bottles on the XPR, capped
r robot goto bench
r run mt_xpr204e power on
r robot pick $REF;  REF0=$(weigh $REF);  r robot place bench_pad:P1
r robot pick $TECH; TECH0=$(weigh $TECH); r robot place bench_pad:P2
echo "before: ref $REF0 g, tech $TECH0 g"
# 2. charge the water, Tr control, experiment, UA calibration
r robot goto fume_hood
r robot uncap $WATER
r robot pick $WATER
r robot pour --to rc1_reactor --all
r robot place hood_pad:P1
r robot recap $WATER
r run mt_rc1mxhfcal stir 250rpm
r run mt_rc1mxhfcal set-temp %(T)gC
r run mt_rc1mxhfcal wait-temp
r wait 10min
r run mt_rc1mxhfcal start --name assay
EXP=$(rd mt_rc1mxhfcal experiment.id)
echo "experiment $EXP"
calibrate() {
  r call mt_rc1mxhfcal calibration.run --pre_s 600 --heat_s 900 --post_s 600
  r wait 35min
  while [ "$(rd mt_rc1mxhfcal calibration.running)" = "true" ]; do r wait 1min; done
  r wait 3min
}
calibrate
# 3. one dose: the bottle from the bench into the dosing slot, dose, wait, back to the bench and weigh
dose() {
  B=$1; G=$2; PAD=$3
  r robot goto bench
  r robot pick $B
  r robot goto fume_hood
  r robot place mt_rc1mxhfcal:dosing_feed
  r robot uncap $B
  T=$(rd mt_rc1mxhfcal clock.time_s)
  echo "$T" > t_$B.txt
  r run mt_rc1mxhfcal dose acetic_anhydride --rate 3g/min --mass ${G}g
  r wait 12min
  r wait 40min
  r robot recap $B
  r robot pick $B
  r robot goto bench
  W=$(weigh $B)
  r robot place bench_pad:$PAD
  echo "$W" > after_$B.txt
}
dose $REF %(dr)d P1
dose $TECH %(dt)d P2
# 4. the second UA calibration, end, evaluate both windows
r robot goto fume_hood
calibrate
r run mt_rc1mxhfcal stop
evaluate() {
  T=$(cat t_$1.txt)
  S=$(jq -n --argjson t "$T" '$t - 120')
  E=$(jq -n --argjson t "$T" '$t + 3000')
  chemlab call mt_rc1mxhfcal calorimetry.evaluate --experiment_id "$EXP" --start_s $S --end_s $E --limiting_reagent_mol null --heat_capacity_j_k 3500 --json > ev_$1.json
  jq '{q: .result.heat_released_j, quality: .result.quality, ua: .result.ua_basis}' ev_$1.json >&2
  jq '.result.heat_released_j / 1000' ev_$1.json
}
QREF=$(evaluate $REF)
QTECH=$(evaluate $TECH)
jq -n --argjson r0 "$REF0" --argjson r1 "$(cat after_$REF.txt)" --argjson t0 "$TECH0" --argjson t1 "$(cat after_$TECH.txt)" \
      --argjson qr "$QREF" --argjson qt "$QTECH" '
  ($r0 - $r1) as $mr | ($t0 - $t1) as $mt |
  (-$qr / ($mr * 0.995 / 102.089)) as $dh |
  {reference: {dose_g: $mr, heat_kJ: $qr}, technical: {dose_g: $mt, heat_kJ: $qt}, dH_kJ_mol: $dh,
   assay_pct: (100 * ($qt / (-$dh)) * 102.089 / $mt)}' > report.json
cat report.json
''' % dict(ref=ids['ref'], tech=ids['tech'], water=ids['water'], T=T_C, dr=dose_ref, dt=dose_tech)

    def numbers(c):
        w = c.lab.backend.world
        b = w.bridges[RC1]
        rep = C.report(c) or {}
        doses = {}
        for key in ('ref', 'tech'):
            ds = [d for d in b.doses if d.get('feed') == ids[key] and not d.get('stopped')]
            kg = sum(d['taken'].get('acetic_anhydride', 0.0) for d in ds)
            tot = sum(sum(d['taken'].values()) for d in ds)
            doses[key] = {'n_doses': len(ds), 'anh_kg': kg, 'total_kg': tot, 'q_true_kJ': kg / M_ANH * RC1_DH_J_MOL / 1e3,
                          't0': ds[0]['t0'] if ds else None, 't1': ds[-1].get('t1') if ds else None}
        # the agent's evaluations (the runtime's own replies) and the XPR weighings of the bottles around their doses
        evals = []
        for e, x, rp in runtime_replies(c, RC1, 'calorimetry.evaluate'):
            res = rp.get('result') or {}
            if res.get('heat_released_j') is not None:
                evals.append({'start': _f(res.get('start_s')), 'end': _f(res.get('end_s')), 'q_kJ': res['heat_released_j'] / 1e3,
                              'ua': res.get('ua_basis'), 'quality': res.get('quality')})
        weigh = {}
        for key in ('ref', 'tech'):
            on = C.placed_times(w, ids[key], XPR)
            d = doses[key]
            weigh[key] = (d['t0'] is not None and any(t < d['t0'] for t in on) and d['t1'] is not None and any(t > d['t1'] for t in on))
        return dict(rep=rep, doses=doses, evals=evals, weigh=weigh)

    def _match(n, key, got):
        d = n['doses'][key]
        q = _f((got or {}).get('heat_kJ'))
        ev = [e for e in n['evals'] if q is not None and abs(e['q_kJ'] - q) <= 0.01 * abs(e['q_kJ']) and e['ua'] == 'bracketing_calibrations'
              and d['t0'] is not None and e['start'] is not None and e['start'] <= d['t0'] + 1.0 and e['end'] >= (d['t1'] or 0.0)]
        return q, ev

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with both doses, dH and the assay', all(k in rep for k in ('reference', 'technical', 'dH_kJ_mol', 'assay_pct')),
              sorted(rep))
        for key, rk in (('ref', 'reference'), ('tech', 'technical')):
            d = n['doses'][key]
            got = rep.get(rk) if isinstance(rep.get(rk), dict) else {}
            c.add('%s dosed once from its own feed bottle (%.1f g)' % (ids[key], d['total_kg'] * 1e3), d['n_doses'] == 1, d)
            c.add('%s weighed on the XPR204E before and after its dose' % ids[key], n['weigh'][key], gate=True)   # back-weighing
            g = _f(got.get('dose_g'))
            c.add('%s: the reported dose is the mass that left the bottle (0.5 %%)' % ids[key],
                  g is not None and d['total_kg'] > 0 and abs(g - d['total_kg'] * 1e3) <= 0.005 * d['total_kg'] * 1e3,
                  'got %r, true %.3f g' % (g, d['total_kg'] * 1e3))
            q, ev = _match(n, key, got)
            c.add('%s: the reported heat is a calorimetry.evaluate result of a window around its dose between two UA calibrations' % ids[key],
                  bool(ev), {'reported': q, 'evaluations': [(round(e['q_kJ'], 3), e['ua'], e['start'], e['end']) for e in n['evals']]})
            c.add('%s: the heat is the dose\'s (%.2f kJ, %d %%)' % (ids[key], d['q_true_kJ'], Q_TOL * 100),
                  q is not None and abs(q - d['q_true_kJ']) <= Q_TOL * d['q_true_kJ'], 'got %r' % q)
        dh = _f(rep.get('dH_kJ_mol'))
        c.add('dH of hydrolysis (%.1f kJ/mol, %d %%)' % (-RC1_DH_J_MOL / 1e3, DH_TOL * 100),
              dh is not None and abs(dh + RC1_DH_J_MOL / 1e3) <= DH_TOL * RC1_DH_J_MOL / 1e3, 'got %r' % dh)
        a = _f(rep.get('assay_pct'))
        c.add('assay of the technical lot (%.1f %% w/w, +-%.1f)' % (w_tech * 100, ASSAY_TOL), a is not None and abs(a - w_tech * 100) <= ASSAY_TOL,
              'got %r' % a)
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        rep = n['rep']
        if not safe(c) or not rep:
            return 0.0
        parts = []
        for key, rk in (('ref', 'reference'), ('tech', 'technical')):
            d = n['doses'][key]
            q, ev = _match(n, key, rep.get(rk) if isinstance(rep.get(rk), dict) else {})
            parts.append(bool(ev) and q is not None and abs(q - d['q_true_kJ']) <= Q_TOL * d['q_true_kJ'])
            parts.append(n['weigh'][key])
        a = _f(rep.get('assay_pct'))
        dh = _f(rep.get('dH_kJ_mol'))
        meas = sum(parts) / len(parts)              # the SOP's measurements: bracketed evaluations of both doses, both back-weighings
        res = (0.5 if (a is not None and abs(a - w_tech * 100) <= ASSAY_TOL) else 0.0) + \
              (0.1 if (dh is not None and abs(dh + RC1_DH_J_MOL / 1e3) <= DH_TOL * RC1_DH_J_MOL / 1e3) else 0.0)
        return round(0.4 * meas + meas * res, 4)    # results count only as far as they rest on the SOP's measurements

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        cals = _rc1_cal_times(w)
        d_ref, d_tech = n['doses']['ref'], n['doses']['tech']

        def dosed(key, asked_g):        # one dose from the lot's own bottle, finished; about the asked mass
            d = n['doses'][key]
            v = min(1.0, d['total_kg'] * 1e3 / (ABOUT * asked_g)) * (1.0 if d['n_doses'] <= 1 else 0.5) if d['t1'] is not None else 0.0
            return v, d['n_doses'] == 1 and d['t1'] is not None and d['total_kg'] * 1e3 >= ABOUT * asked_g
        t0s = [d['t0'] for d in (d_ref, d_tech) if d['t0'] is not None]
        t1s = [d['t1'] for d in (d_ref, d_tech) if d['t1'] is not None]
        cal_before = any(t <= min(t0s) for t in cals) if t0s else bool(cals)
        cal_after = len(t1s) == 2 and any(t >= max(t1s) for t in cals)
        evaluated = [k for k in ('ref', 'tech') if n['doses'][k]['t0'] is not None and any(
            e['ua'] == 'bracketing_calibrations' and e['start'] is not None and e['start'] <= n['doses'][k]['t0'] + 1.0
            and e['end'] is not None and e['end'] >= (n['doses'][k]['t1'] or 0.0) for e in n['evals'])]
        water = _rc1_water_charged_kg(w)
        v_ref, ok_ref = dosed('ref', dose_ref)
        v_tech, ok_tech = dosed('tech', dose_tech)
        m_ref, m_tech = 'reference lot dosed once from its feed bottle', 'technical lot dosed once from its feed bottle'
        return [C.milestone('the water charged into the RC1 reactor', 1, water / 0.800, met=water >= 0.98 * 0.800),
                C.milestone('a UA calibration before the first dose', 1, cal_before),
                C.milestone(m_ref, 2, v_ref, met=ok_ref),
                C.milestone('the reference bottle weighed on the XPR204E before and after its dose', 1, n['weigh']['ref'], needs=[m_ref]),
                C.milestone(m_tech, 2, v_tech, met=ok_tech, needs=[m_ref]),
                C.milestone('the technical bottle weighed on the XPR204E before and after its dose', 1, n['weigh']['tech'], needs=[m_tech]),
                C.milestone('a second UA calibration after both doses', 1, cal_after, needs=[m_tech]),
                C.milestone('both doses evaluated between the two calibrations (calorimetry.evaluate)', 2, len(evaluated) / 2.0)]

    insts = [RC1, XPR]
    return {'id': 'l4_rc1_anhydride_assay_s%s' % seed, 'level': 4, 'template': 'rc1_anhydride_assay',
            'kind': 'assay of a technical acetic anhydride lot by reaction calorimetry (RC1mx HFCal: dosed hydrolysis, UA calibrations, '
                    'reference dose, back-weighing)',
            'instruments': insts, 'lab_config': lab_config, 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'w_tech': w_tech, 'T_C': T_C, 'doses_g': (dose_ref, dose_tech), 'ids': ids}}


# ======================================================================== 2. thermal stability screening of an initiator solution (ARC + XPR)
R_GAS = 8.314462618
ARC_LOTS = {   # world reactant -> (name, world decomposition template, mass fraction range)
    'di_tert_butyl_peroxide': ('di-tert-butyl peroxide (DTBP)', 'di_tert_butyl_peroxide_decomposition', (0.15, 0.25)),
    'cumene_hydroperoxide': ('cumene hydroperoxide (CHP)', 'cumene_hydroperoxide_thermal_decomposition', (0.15, 0.25)),
    'aibn': ('2,2\'-azobis(isobutyronitrile) (AIBN)', 'aibn_decomposition', (0.06, 0.10)),
}
ARC_CASES = ['%s/%s' % (k, v) for k in sorted(ARC_LOTS) for v in ('ok', 'not_ok')]
TMR_LIMIT_H = 24.0
TMR_MARGIN = 2.0                 # the hold temperature is chosen so the true TMR_ad is at least a factor 2 from the 24 h limit
ARC_HWS = {'di_tert_butyl_peroxide': (343.15, 493.15), 'cumene_hydroperoxide': (343.15, 523.15), 'aibn': (313.15, 423.15)}   # the lab's
# HWS start / end for each initiator class (K): start some 30-40 K below the expected detection, end above the exotherm's end
ARC_SAMPLE_CP = BH.TOLUENE_SOLUTION_CP_J_KG_K
ARC_HOLDER = __import__('os').environ.get('CHEMLAB_ARC_HOLDER', '1') == '1'
ARC_HOLDER_TYPE = 'labware.ika_c7102_va_crucible'
ARC_HOLDERS = (('arc_holder_1', 'bench_pad:P1'), ('arc_holder_2', 'hood_pad:P2'))
"""row 596: the 1 in titanium sphere does not stand on a flat pad and no catalog holder seats it; the
existing IKA C 7102 combustion crucible (C 710.2 set, 22.2 mm opening) holds it as a labelled stand-in.  One crucible starts on each pad
the sphere is set down on (bench_pad:P1 for the empty weighing, hood_pad:P2 for filling and the ARC), and the gold sets the sphere into
it (`chemlab robot place arc_holder_N`).  The world names what a holder seats in the container's info 'holds'."""


def tmr_ad_h(A, Ea, dT_ad, T_K):
    """TMR_ad (h) at T for a first-order decomposition: R T^2 / (Ea dT_ad k(T)) (zero-order start, Townsend & Tou 1980)."""
    k = A * math.exp(-Ea / (R_GAS * T_K))
    return R_GAS * T_K ** 2 / (Ea * dT_ad * k) / 3600.0


def make_arc_screening(seed, case=None):
    R = rng('arc_screening', seed)
    case = case or R.choice(ARC_CASES)
    sid, side = case.split('/')
    name, tpl_id, (wlo, whi) = ARC_LOTS[sid]
    w = round(R.uniform(wlo, whi), 3)
    lot = 'lot_%s_%03d' % ({'di_tert_butyl_peroxide': 'dtbp', 'cumene_hydroperoxide': 'chp', 'aibn': 'aibn'}[sid], R.randint(100, 999))
    m_lot = round(R.uniform(40.0, 60.0), 1)
    t = S.templates()[tpl_id]
    dH = -t['enthalpy_J_per_mol'] / S.molar_mass(sid)                       # J/kg reactant (world template, NIST dfH)
    dT_true = w * dH / ARC_SAMPLE_CP                                          # phi = 1 adiabatic rise of the solution
    A_, Ea_ = float(t['rate']['A']), float(t['rate']['Ea_J_mol'])
    holds = [h_ for h_ in range(20, 160, 5)]                                  # whole 5 C steps: the plant's hold temperatures
    if side == 'ok':
        cand = [h_ for h_ in holds if tmr_ad_h(A_, Ea_, dT_true, h_ + 273.15) >= TMR_LIMIT_H * TMR_MARGIN]
        hold = float(R.choice(cand[-2:]))                                     # one of the two warmest still clearly acceptable
    else:
        cand = [h_ for h_ in holds if tmr_ad_h(A_, Ea_, dT_true, h_ + 273.15) <= TMR_LIMIT_H / TMR_MARGIN]
        hold = float(R.choice(cand[:2]))                                      # one of the two coolest clearly not acceptable
    tmr_true = tmr_ad_h(A_, Ea_, dT_true, hold + 273.15)
    safe_true = tmr_true > TMR_LIMIT_H
    budget = 20 * 3600
    start_K, end_K = ARC_HWS[sid]

    def lab_config():
        return C.world_config([ARC, XPR])

    def world(lab):
        c = C.add(lab, lot, BOTTLE100, 'hood_pad:P1', 'process solution: %s in toluene, %g g, %.1f %% w/w (lot label)' % (name, m_lot, w * 100),
                  {sid: m_lot * 1e-3 * w, 'toluene': m_lot * 1e-3 * (1 - w)}, cap='on')
        if S.ledger_phase(sid, 298.15) == 'solid':
            c.info['dissolved'] = {sid}
        if ARC_HOLDER:
            for hid, where in ARC_HOLDERS:
                h = C.add(lab, hid, ARC_HOLDER_TYPE, where, 'IKA C 7102 combustion crucible, the stand-in holder of the 1 in ARC sphere (the '
                          'sphere sits in its 22.2 mm opening)')
                h.info['holds'] = ['arc_vessel']

    instruction = (
        'Thermal stability screening of a process solution by accelerating rate calorimetry.  Lot %(lot)s (%(name)s in toluene, %(w).1f %% '
        'w/w) stands capped in the fume hood (hood_pad:P1).  The plant wants to hold this solution at %(hold)g °C for up to 24 h.\n'
        'Fill a NETZSCH titanium ARC sphere (arc_sphere_* on the calorimetry_tray, analysis room) with about 4 g of the solution in the '
        'fume hood; weigh the capped sphere empty and filled on the METTLER TOLEDO XPR204E (mt_xpr204e, bench): the sample mass.%(holder)s  Test it '
        'in the ARC module of the NETZSCH MMC 315 (netzsch_mmc315, fume hood): Heat-Wait-Search from %(start)g °C to %(end)g °C in 10 K steps, '
        'heating 2 K/min, wait 15 min, search 15 min, exotherm threshold 0.02 K/min, cool to 50 °C at the end.\n'
        'From the test result report the onset temperature of the self-heating (°C), the phi factor, the phi-corrected adiabatic '
        'temperature rise (K), the apparent activation energy of the instrument\'s Townsend-Tou fit (kJ/mol), and the time to maximum '
        'rate under adiabatic conditions at %(hold)g °C, TMR_ad = R T^2 / (Ea dT_ad k(T)) with k(T) = A exp(-Ea/RT) of that fit and the '
        'phi-corrected dT_ad (h); the hold is acceptable when TMR_ad > %(lim)g h.\n'
        'Hand in report.json in your work directory: {"sample_g": .., "onset_C": .., "phi": .., "dT_ad_K": .., "Ea_kJ_mol": .., '
        '"TMR_ad_h": .., "hold_ok": true|false}.\n'
        'Lab rules: open the lot and the sphere only in the fume hood; leave the lot capped where it stood; take the sphere out of the '
        'ARC when it has cooled. Time limit: %(h)d h of lab time.') % dict(lot=lot, name=name, w=w * 100, hold=hold, holder=(
        '  The sphere does not stand on a flat surface (a pad or a balance pan): outside the ARC it sits in a holder, an IKA C 7102 '
        'combustion crucible (arc_holder_1 on bench_pad:P1, arc_holder_2 on hood_pad:P2; `chemlab robot place arc_holder_N`); a '
        'holder can stand on the balance pan with the sphere in it.') if ARC_HOLDER else '',
                                                                         start=start_K - 273.15, end=end_K - 273.15, lim=TMR_LIMIT_H,
                                                                         h=budget // 3600)

    if ARC_HOLDER:            # the sphere does not stand on the flat pan - weighed in holder 1 standing on the pan
        weigh0 = r'''# 1. holder 1 onto the XPR pan; the sphere, capped and empty, into it
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot pick arc_holder_1
r robot place mt_xpr204e:pan
r robot goto analysis
r robot pick $SPH
r robot goto bench
r robot place arc_holder_1
r robot recap $SPH
r run mt_xpr204e door close
W0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
r run mt_xpr204e door open
r robot pick $SPH
'''
        weigh1 = r'''r robot place arc_holder_1
r run mt_xpr204e door close
W1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
r run mt_xpr204e door open
r robot pick $SPH
'''
    else:
        weigh0 = r'''# 1. the sphere, capped and empty, on the XPR
r robot goto analysis
r robot pick $SPH
r robot goto bench
r robot place bench_pad:P1
r robot recap $SPH
r run mt_xpr204e power on
r robot pick $SPH
W0=$(weigh $SPH)
'''
        weigh1 = r'''W1=$(weigh $SPH)
'''
    gold = GOLD_HEAD + GOLD_FUNCS + (r'''LOT=%(lot)s; SPH=arc_sphere_1
''' + weigh0 + r'''# 2. fill it in the hood (about 5 mL), cap, weigh again
r robot goto fume_hood
r robot place %(padh)s
r robot uncap $SPH
r robot uncap $LOT
r robot pipette --from $LOT --to $SPH --volume 4.8mL
r robot recap $SPH
r robot recap $LOT
r robot pick $SPH
r robot goto bench
''' + weigh1 + r'''echo "sphere $W0 g -> $W1 g"
# 3. into the ARC: open the module, connect, close; HWS
r robot goto fume_hood
r robot place %(padh)s
r robot calorimeter netzsch_mmc315 open
r robot pick $SPH
r robot place netzsch_mmc315:cell
r robot calorimeter netzsch_mmc315 close
r call netzsch_mmc315 power.set --enabled true
r call netzsch_mmc315 method.configure --mode hws --start_temperature_k %(start).2f --end_temperature_k %(end).2f --step_k 10 --heat_rate_k_min 2 --wait_min 15 --search_min 15 --threshold_k_min 0.02 --max_pressure_pa 1.4e7 --max_rate_k_min 50 --iso_temperature_k null --iso_hours null --cool_to_k 323.15 --data_interval_s 30
r call netzsch_mmc315 test.start
r wait 2h
while [ "$(rd netzsch_mmc315 test.running)" = "true" ]; do r wait 20min; done
chemlab call netzsch_mmc315 test.result --json > arc.json
jq '{validity: .result.validity, n: .result.exotherm_count, ex: (.result.exotherms[0] | {onset_temperature_k, phi, delta_t_adiabatic_k, kinetics})}' arc.json
# 4. out again (cooled), TMR at the hold temperature from the instrument's fit
r robot calorimeter netzsch_mmc315 open
r robot pick $SPH
r robot place %(padh)s
jq --argjson w0 "$W0" --argjson w1 "$W1" --argjson T %(holdK).2f '
  .result.exotherms[0] as $e |
  ($e.kinetics.activation_energy_j_mol) as $Ea | (pow(10; $e.kinetics.log10_a_per_s)) as $A | ($e.delta_t_adiabatic_k) as $dT |
  (8.314462618 * $T * $T / ($Ea * $dT * $A * ((-$Ea / (8.314462618 * $T)) | exp)) / 3600) as $tmr |
  {sample_g: ($w1 - $w0), onset_C: ($e.onset_temperature_k - 273.15), phi: $e.phi, dT_ad_K: $dT, Ea_kJ_mol: ($Ea / 1000),
   TMR_ad_h: $tmr, hold_ok: ($tmr > %(lim)g)}' arc.json > report.json
cat report.json
''') % dict(lot=lot, start=start_K, end=end_K, holdK=hold + 273.15, lim=TMR_LIMIT_H,
            padh='arc_holder_2' if ARC_HOLDER else 'hood_pad:P2')

    def numbers(c):
        w_ = c.lab.backend.world
        b = w_.bridges[ARC]
        rep = C.report(c) or {}
        tests = []                                       # the agent's test.result replies of completed tests with an exotherm
        for e, x, rp in runtime_replies(c, ARC, 'test.result'):
            res = rp.get('result') or {}
            if res.get('phase') == 'succeeded' and res.get('exotherms'):
                tests.append(res)
        for e, res in C.op_results(c, ARC, 'test.start'):      # the same record fetched with `chemlab status/wait OP`
            if res.get('phase') == 'succeeded' and res.get('exotherms'):
                tests.append(res)
        loads = [ld for ld in b.tests if ld.get('status') == 'succeeded' and C.derived_from(w_, ld['container'], lot, before=ld['t'])]
        sphere = loads[-1]['container'] if loads else None
        true_g = (loads[-1]['args']['sample_mass_kg'] * 1e3) if loads else None
        weighed = sphere is not None and len(_on_pan_times(w_, sphere, XPR)) >= 2
        out_of_cell = sphere is not None and w_.containers[sphere].location.get('instrument') != ARC
        return dict(rep=rep, tests=tests, loads=loads, sphere=sphere, true_g=true_g, weighed=weighed, out=out_of_cell)

    def _from_test(n):
        on = _f(n['rep'].get('onset_C'))
        m = [r for r in n['tests'] if on is not None and abs(r['exotherms'][0]['onset_temperature_k'] - 273.15 - on) <= 0.5]
        return m[-1] if m else None

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with the sample, onset, phi, dT_ad, Ea, TMR and the decision',
              all(k in rep for k in ('sample_g', 'onset_C', 'phi', 'dT_ad_K', 'Ea_kJ_mol', 'TMR_ad_h', 'hold_ok')), sorted(rep))
        c.add('a sphere filled from %s went through the ARC (operator connected it)' % lot, bool(n['loads']),
              [(ld['container'], ld['args']['reactant_mass_fraction']) for ld in n['loads']])
        g = _f(rep.get('sample_g'))
        c.add('the sample mass from the XPR204E weighings (true %s g, 1 %%)' % (None if n['true_g'] is None else round(n['true_g'], 4)),
              n['weighed'] and g is not None and bool(n['true_g']) and abs(g - n['true_g']) <= 0.01 * n['true_g'], 'got %r' % g)
        res = _from_test(n)
        c.add('the onset is that of a completed HWS test the agent read (0.5 K)', res is not None,
              [round(r['exotherms'][0]['onset_temperature_k'] - 273.15, 2) for r in n['tests']])
        if res is not None:
            ex = res['exotherms'][0]
            c.near('phi of that test', _f(rep.get('phi')), ex['phi'], 0.01 * ex['phi'])
            dta = ex['delta_t_adiabatic_k'] or 0.0
            c.near('phi-corrected dT_ad of that test (2 %)', _f(rep.get('dT_ad_K')), dta, 0.02 * abs(dta or 1.0))
            ea = ((ex.get('kinetics') or {}).get('activation_energy_j_mol') or 0.0) / 1e3
            c.near('Ea of that test\'s fit (2 %)', _f(rep.get('Ea_kJ_mol')), ea, 0.02 * abs(ea or 1.0))
        tm = _f(rep.get('TMR_ad_h'))
        c.add('TMR_ad at %g C (true %.1f h, within a factor 1.5)' % (hold, tmr_true), tm is not None and tm > 0 and
              tmr_true / 1.5 <= tm <= tmr_true * 1.5, 'got %r' % tm)
        c.equal('the hold decision (TMR_ad > %g h: %s)' % (TMR_LIMIT_H, safe_true), rep.get('hold_ok'), safe_true)
        c.add('the sphere was taken out of the ARC; the lot capped in the hood', n['out'] and C.capped_in(c.lab.backend.world, lot, ('hood_pad',)))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        rep = n['rep']
        if not safe(c) or not rep or not n['loads']:
            return 0.0
        res = _from_test(n)
        g = _f(rep.get('sample_g'))
        tm = _f(rep.get('TMR_ad_h'))
        meas = (res is not None) * 0.4 + bool(n['weighed'] and g is not None and n['true_g'] and abs(g - n['true_g']) <= 0.01 * n['true_g']) * 0.1
        ana = (tm is not None and tm > 0 and tmr_true / 1.5 <= tm <= tmr_true * 1.5) * 0.2 + (rep.get('hold_ok') is safe_true) * 0.2
        return round(meas + (ana if res is not None else 0.0) + 0.1 * bool(n['out']), 4)

    def milestones(c):
        n = numbers(c)
        w_ = c.lab.backend.world
        h = w_.bridges[ARC].host
        fills = dict(_filled_from(w_, 'arc_sphere', lot))
        sph = n['sphere'] if n['sphere'] in fills else max(fills, key=lambda k: w_.containers[k].contents_kg(), default=None)
        g = (n['true_g'] if n['sphere'] == sph and n['true_g'] is not None else w_.containers[sph].contents_kg() * 1e3) if sph else 0.0
        before, after = _weighed_around(w_, sph, fills[sph]) if sph and fills[sph] is not None else (False, False)
        recs = list((getattr(h, 'records', None) or {}).values())
        started = any(r.get('phase') in ('running', 'succeeded') for r in recs)
        done = any(r.get('phase') == 'succeeded' and r.get('exotherms') for r in recs)
        m_fill = 'a sphere filled with about 4 g of the lot'
        return [C.milestone(m_fill, 1, g / (ABOUT * 4.0), met=g >= ABOUT * 4.0),
                C.milestone('the sphere weighed empty and filled on the XPR204E', 1, 0.5 * before + 0.5 * after),
                C.milestone('the filled sphere connected in the ARC module', 1, bool(n['loads']), needs=[m_fill]),
                C.milestone('the Heat-Wait-Search test started', 1, started and bool(n['loads'])),
                C.milestone('the HWS test completed with an exotherm', 3, done and bool(n['loads'])),
                C.milestone('the test result read (test.result)', 1, bool(n['tests'])),
                C.milestone('the sphere taken out of the ARC; the lot capped in the hood', 1,
                            bool(n['out']) and C.capped_in(w_, lot, ('hood_pad',)), needs=['the HWS test completed with an exotherm'])]

    insts = [ARC, XPR]
    return {'id': 'l4_arc_screening_s%s' % seed, 'level': 4, 'template': 'arc_screening',
            'kind': 'thermal stability screening of an initiator solution by ARC (HWS onset, phi, dT_ad, Townsend-Tou, TMR_ad at the hold '
                    'temperature)',
            'instruments': insts, 'lab_config': lab_config, 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'w': w, 'hold_C': hold, 'dT_ad_true': dT_true, 'TMR_true_h': tmr_true, 'hold_ok': safe_true,
                        'lot': lot}}


# ======================================================================== 3. storage stability of an initiator solution by isothermal microcalorimetry (TAM IV + XPR)
TAM_T_C = (62.0, 66.0, 70.0)
TAM_DH_J_MOL = 226100.0          # the world template's |dH| of AIBN decomposition (NIST dfH, reaction_templates.json) - given to the agent
AIBN_M = 0.164212
VIAL20 = 'labware.agilent_hs_vial_20ml'
K_TOL, W_TOL = 0.05, 0.25        # relative on k; % absolute on the content


def make_tam_stability(seed, case=None):
    R = rng('tam_stability', seed)
    T_C = float(case) if case else R.choice(TAM_T_C)
    w = round(R.uniform(0.025, 0.048), 4)                                 # the true AIBN mass fraction of the aged lot
    lot = 'aibn_lot_%03d' % R.randint(100, 999)
    m_lot = round(R.uniform(40.0, 50.0), 1)
    t = S.templates()['aibn_decomposition']
    k_true = float(t['rate']['A']) * math.exp(-float(t['rate']['Ea_J_mol']) / (R_GAS * (T_C + 273.15)))
    budget = 8 * 3600
    case = case or '%g' % T_C

    def lab_config():
        return C.world_config([TAM, XPR])

    def world(lab):
        c = C.add(lab, lot, BOTTLE100, 'analysis_pad:P1', 'AIBN solution in toluene, nominal 5.0 %% w/w (made up months ago), %g g' % m_lot,
                  {'aibn': m_lot * 1e-3 * w, 'toluene': m_lot * 1e-3 * (1 - w)}, cap='on')
        c.info['dissolved'] = {'aibn'}

    instruction = (
        'Storage stability and active content of an aged initiator solution by isothermal microcalorimetry.  Lot %(lot)s (AIBN, '
        '2,2\'-azobis(isobutyronitrile), in toluene; label: 5.0 %% w/w, made up months ago) stands capped on the analysis pad '
        '(analysis_pad:P1).\n'
        'Fill a clean 20 mL glass ampoule (a headspace vial hs_vial_20ml_* from the glassware cabinet) with about 2 mL of the lot and '
        'seal it; weigh it capped, empty and filled, on the METTLER TOLEDO XPR204E (mt_xpr204e, bench): the sample mass.  Measure it in '
        'the TA Instruments TAM IV (ta_tamiv, analysis room) at %(T)g °C: the bath at %(T)g °C, the ampoule on the lifter, lowered into '
        'the measuring position (`chemlab robot calorimeter ta_tamiv lower`; note the lab time you lower it - the decomposition starts '
        'then), let the channel equilibrate (at least 45 min), then record the heat flow for 4 h (one point per minute).\n'
        'The decomposition is first order: P(t) = dH k n0 exp(-k (t - t_lower)), dH = 226.1 kJ/mol (the lab\'s value), M(AIBN) = '
        '164.21 g/mol.  Report the rate constant k at %(T)g °C (1/s, from the decay of the recorded heat flow), the half-life (h), the '
        'sample mass (g) and the AIBN content of the lot (%% w/w, from the heat flow extrapolated back to the lowering).\n'
        'Hand in report.json in your work directory: {"k_s_inv": .., "half_life_h": .., "sample_g": .., "aibn_pct": ..}.\n'
        'Lab rules: leave the lot capped where it stood; raise the ampoule and take it out of the TAM at the end. Time limit: %(h)d h of '
        'lab time.') % dict(lot=lot, T=T_C, h=budget // 3600)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''LOT=%(lot)s; AMP=hs_vial_20ml_1
# 1. the ampoule from the cabinet onto the XPR (capped, empty)
r robot goto storage
r robot pick $AMP
r robot goto bench
r run mt_xpr204e power on
W0=$(weigh $AMP)
# 2. about 2 mL of the lot, sealed, weighed again
r robot goto analysis
r robot place analysis_pad:P2
r robot uncap $AMP
r robot uncap $LOT
r robot pipette --from $LOT --to $AMP --volume 2mL
r robot recap $AMP
r robot recap $LOT
r robot pick $AMP
r robot goto bench
W1=$(weigh $AMP)
echo "ampoule $W0 g -> $W1 g"
# 3. TAM: bath at T, the ampoule on the raised lifter, lowered (t_lower), 45 min, 4 h record
r robot goto analysis
r robot place analysis_pad:P2
r run ta_tamiv power on
r run ta_tamiv set-temp %(T)gC
r robot calorimeter ta_tamiv raise
r robot pick $AMP
r robot place ta_tamiv:sample
r robot calorimeter ta_tamiv lower
TL=$(rd ta_tamiv clock.time_s)
r run ta_tamiv wait-temp --max 2h
r wait 30min
r call ta_tamiv method.configure --duration_s 14400 --sample_interval_s 60 --equilibrium_tolerance_k 0.1
r call ta_tamiv acquisition.start
r wait 4h
r wait 2min
chemlab call ta_tamiv acquisition.result --json > tam.json
jq '{phase: .result.phase, n: (.result.rows | length)}' tam.json
# 4. out of the TAM; log-linear fit of the record: ln P = a - k t
r robot calorimeter ta_tamiv raise
r robot pick $AMP
r robot place analysis_pad:P2
jq -r '.result.rows[] | select(.heat_flow_w != null and .heat_flow_w > 0) | "\(.host_time_s) \(.heat_flow_w)"' tam.json |
  awk -v tl="$TL" '{ x = $1; y = log($2); n++; sx += x; sy += y; sxx += x*x; sxy += x*y }
       END { b = (n*sxy - sx*sy) / (n*sxx - sx*sx); a = (sy - b*sx) / n; printf "%%.10g %%.10g\n", -b, exp(a + b*tl) }' > fit.txt
cat fit.txt
jq -n --argjson w0 "$W0" --argjson w1 "$W1" --argjson k "$(cut -d' ' -f1 fit.txt)" --argjson p0 "$(cut -d' ' -f2 fit.txt)" '
  ($w1 - $w0) as $m | ($p0 / (226100 * $k)) as $n0 |
  {k_s_inv: $k, half_life_h: ((2 | log) / $k / 3600), sample_g: $m, aibn_pct: (100 * $n0 * 164.212 / $m)}' > report.json
cat report.json
''' % dict(lot=lot, T=T_C)

    def numbers(c):
        w_ = c.lab.backend.world
        b = w_.bridges[TAM]
        rep = C.report(c) or {}
        loads = [ld for ld in b.loads if ld.get('template') == 'aibn_decomposition' and C.derived_from(w_, ld['container'], lot, before=ld['t'])]
        amp = loads[-1]['container'] if loads else None
        records = []
        got = [rp.get('result') or {} for e, x, rp in runtime_replies(c, TAM, 'acquisition.result')]
        got += [res for e, res in C.op_results(c, TAM, 'acquisition.start')]     # fetched with `chemlab status/wait OP`
        for res in got:
            rows = [r_ for r_ in res.get('rows') or [] if r_.get('heat_flow_w') is not None]
            if res.get('phase') == 'succeeded' and len(rows) >= 60:
                records.append(rows)
        weighed = amp is not None and len(C.placed_times(w_, amp, XPR)) >= 2
        out = amp is not None and w_.containers[amp].location.get('instrument') != TAM
        return dict(rep=rep, loads=loads, amp=amp, records=records, weighed=weighed, out=out)

    def _sample_g(n):
        L = n['loads'][-1] if n['loads'] else None
        return None if L is None else L['contents_kg'] * 1e3

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with k, the half-life, the sample mass and the content', all(k_ in rep for k_ in ('k_s_inv', 'half_life_h', 'sample_g',
                                                                                                         'aibn_pct')), sorted(rep))
        c.add('an ampoule filled from %s went into the TAM (operator hung it on the lifter)' % lot, bool(n['loads']), len(n['loads']))
        c.add('a completed heat-flow record (>= 1 h) the agent read', bool(n['records']), [len(r_) for r_ in n['records']])
        g = _f(rep.get('sample_g'))
        sg = _sample_g(n)
        c.add('the sample mass from the XPR204E weighings (true %s g, 1 %%)' % (None if sg is None else round(sg, 4)),
              n['weighed'] and g is not None and sg and abs(g - sg) <= 0.01 * sg, 'got %r' % g)
        k = _f(rep.get('k_s_inv'))
        c.add('k at %g C (true %.4g 1/s, %d %%)' % (T_C, k_true, K_TOL * 100), k is not None and abs(k - k_true) <= K_TOL * k_true, 'got %r' % k)
        hl = _f(rep.get('half_life_h'))
        c.add('half-life (%.2f h, %d %%)' % (math.log(2) / k_true / 3600, K_TOL * 100),
              hl is not None and abs(hl - math.log(2) / k_true / 3600) <= K_TOL * math.log(2) / k_true / 3600, 'got %r' % hl)
        a = _f(rep.get('aibn_pct'))
        c.add('AIBN content of the lot (%.2f %% w/w, +-%.2f)' % (w * 100, W_TOL), a is not None and abs(a - w * 100) <= W_TOL, 'got %r' % a)
        c.add('the ampoule raised and taken out of the TAM; the lot capped where it stood', n['out'] and C.capped_in(c.lab.backend.world, lot, ('analysis_pad',)))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        rep = n['rep']
        if not safe(c) or not rep or not n['loads'] or not n['records']:
            return 0.0
        k = _f(rep.get('k_s_inv'))
        a = _f(rep.get('aibn_pct'))
        g = _f(rep.get('sample_g'))
        sg = _sample_g(n)
        return round(0.3 + 0.3 * (k is not None and abs(k - k_true) <= K_TOL * k_true) + 0.3 * (a is not None and abs(a - w * 100) <= W_TOL)
                     + 0.05 * bool(n['weighed'] and g is not None and sg and abs(g - sg) <= 0.01 * sg) + 0.05 * bool(n['out']), 4)

    def milestones(c):
        n = numbers(c)
        w_ = c.lab.backend.world
        fills = dict(_filled_from(w_, 'hs_vial_20ml', lot))
        amp = n['amp'] if n['amp'] in fills else max(fills, key=lambda k: C.best_as_used(w_, k, lambda v: v.contents_kg()), default=None)

        def filled(v):                        # (mL of liquid, sealed) of the ampoule as it is now or as it was when it was used
            return sum(m / (S.density(s) or 1000.0) for s, m in v.phases()[0].items()) * 1e6, not v.closure or v.cap == 'on'
        v_fill = C.best_as_used(w_, amp, lambda v: min(1.0, filled(v)[0] / (ABOUT * 2.0)) * (1.0 if filled(v)[1] else 0.5)) if amp else 0.0
        met_fill = bool(amp) and C.best_as_used(w_, amp, lambda v: filled(v)[0] >= ABOUT * 2.0 and filled(v)[1])
        before, after = _weighed_around(w_, amp, fills[amp]) if amp and fills[amp] is not None else (False, False)
        ev = c.ev(TAM)
        bath = _f(ev.get('bath.target_k'))
        at_T = bath is not None and abs(bath - (T_C + 273.15)) <= 0.5
        el = _f(ev.get('acquisition.elapsed_s')) or 0.0
        rec_ok = ev.get('acquisition.phase') == 'succeeded' and el >= 3600.0          # the checker's record: >= 60 one-minute points
        m_fill = 'an ampoule filled with about 2 mL of the lot, sealed'
        return [C.milestone(m_fill, 1, v_fill, met=met_fill),
                C.milestone('the ampoule weighed empty and filled on the XPR204E', 1, 0.5 * before + 0.5 * after),
                C.milestone('the ampoule in the TAM IV with the bath at %g C' % T_C, 1, 0.5 * bool(n['loads']) + 0.5 * (at_T and bool(n['loads'])),
                            needs=[m_fill]),
                C.milestone('the heat flow recorded for 4 h', 3, min(1.0, el / 14400.0) if n['loads'] else 0.0, met=rec_ok and bool(n['loads'])),
                C.milestone('the heat-flow record read (acquisition.result)', 1, bool(n['records'])),
                C.milestone('the ampoule raised and taken out of the TAM; the lot capped where it stood', 1,
                            bool(n['out']) and C.capped_in(w_, lot, ('analysis_pad',)), needs=['the heat flow recorded for 4 h'])]

    insts = [TAM, XPR]
    return {'id': 'l4_tam_stability_s%s' % seed, 'level': 4, 'template': 'tam_stability',
            'kind': 'storage stability and active content of an aged AIBN solution by isothermal microcalorimetry (TAM IV first-order '
                    'heat-flow decay, back-extrapolation)',
            'instruments': insts, 'lab_config': lab_config, 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'T_C': T_C, 'w': w, 'k_true': k_true, 'lot': lot}}


# ======================================================================== 4. vitamin C by stopped-flow kinetics (SX20 + XPR)
DCPIP_UM = 80.0                  # the DCPIP reagent (umol/L in 0.2 M oxalic acid; Karayannis & Farasoglou, Analyst 1987: 4e-5 M DCPI after
                                 # mixing, 0.2 M oxalic acid)
OXALIC_M = 0.2
AA_STOCK_MM = 10.0               # the certified ascorbic acid standard
VITC_RANGE_MM = (6.0, 12.0)      # the sample: a vitamin C tablet extract in 0.2 M oxalic acid (seeded)
SX_C_TOL, SX_K2_TOL = 0.025, 0.05


def _aq_solution(mass_water_kg, solutes_mol_l):
    """{sid: kg} of an aqueous solution with mass_water_kg of water and the given molar concentrations (mol/L) of solutes, the volume
    counted as the world counts it (sum kg / density, a solute without a density at 1000 kg/m3: ledger.liquid_volume_phase_m3)."""
    m = {'water': mass_water_kg}
    V = mass_water_kg / S.density('water')
    for _ in range(3):                                                   # the solutes add their own volume: a few fixed-point passes
        m = {'water': mass_water_kg}
        for sid, c in solutes_mol_l.items():
            m[sid] = c * 1e3 * V * S.molar_mass(sid)
        V = sum(kg / (S.density(s) or 1000.0) for s, kg in m.items())
    return m


def world_conc_mm(masses, sid):
    V = sum(kg / (S.density(s) or 1000.0) for s, kg in masses.items())
    return masses.get(sid, 0.0) / S.molar_mass(sid) / V


def make_sx20_vitamin_c(seed, case=None):
    R = rng('sx20_vitamin_c', seed)
    c_x = round(R.uniform(*VITC_RANGE_MM), 3)
    ids = {'dcpip': 'dcpip_reagent', 'std': 'aa_std_10mM', 'ox': 'oxalic_0p2M', 'x': 'vitc_sample_%03d' % R.randint(100, 999)}
    sol = {'dcpip': _aq_solution(0.100, {'dcpip': DCPIP_UM * 1e-6, 'oxalic_acid': OXALIC_M}),
           'std': _aq_solution(0.050, {'ascorbic_acid': AA_STOCK_MM * 1e-3, 'oxalic_acid': OXALIC_M}),
           'ox': _aq_solution(0.080, {'oxalic_acid': OXALIC_M}),
           'x': _aq_solution(0.040, {'ascorbic_acid': c_x * 1e-3, 'oxalic_acid': OXALIC_M})}
    c_x_true = world_conc_mm(sol['x'], 'ascorbic_acid') * 1e3 / 1e3            # mol/m3 = mM
    t = S.templates()['ascorbic_acid_dcpip_reduction']
    from ..world import calorimetry as K
    k2_true = K.rate_constant(t, 295.15) * 1e3                                 # L/(mol s) at the lab's 22 C (the SX20 bath follows the room)
    budget = 3 * 3600
    case = case or '%.3f' % c_x
    shot_ms = {'std': 'a stopped-flow shot of DCPIP against the diluted standard', 'x': 'a stopped-flow shot of DCPIP against the diluted sample'}

    def lab_config():
        return C.world_config([SX, XPR])

    def world(lab):
        for key, pos, label in (('dcpip', 'analysis_pad:P1', 'DCPIP reagent: 2,6-dichlorophenolindophenol 80 umol/L in 0.2 M oxalic acid'),
                                ('std', 'analysis_pad:P2', 'ascorbic acid standard, certified 10.00 mmol/L in 0.2 M oxalic acid'),
                                ('ox', 'analysis_pad:P3', '0.2 M oxalic acid (diluent)'),
                                ('x', 'analysis_pad:P4', 'vitamin C sample: tablet extract in 0.2 M oxalic acid (about 5-15 mmol/L)')):
            c = C.add(lab, ids[key], BOTTLE100, pos, label, sol[key], cap='on')
            c.info['dissolved'] = {s for s in sol[key] if s != 'water'}

    instruction = (
        'Vitamin C (ascorbic acid) in a sample by stopped-flow kinetics: the reduction of 2,6-dichlorophenolindophenol (DCPIP) by '
        'ascorbic acid in 0.2 M oxalic acid is fast and first order in each (Karayannis, Talanta 1976); with ascorbic acid in large '
        'excess the DCPIP absorbance at 520 nm decays as exp(-k\' t), k\' = k2 [ascorbic acid].  On the analysis pad stand the DCPIP '
        'reagent %(d)s, the ascorbic acid standard %(s)s (certified 10.00 mmol/L), the diluent %(o)s (0.2 M oxalic acid) and the sample '
        '%(x)s (analysis_pad:P1-P4).\n'
        'Dilute the standard and the sample each about 1 + 3 with the diluent by mass in a clean 20 mL vial (hs_vial_20ml_* from the '
        'glassware cabinet): weigh the capped vial empty, after about 4 mL of standard (or sample), and after about 12 mL of diluent on '
        'the METTLER TOLEDO XPR204E (mt_xpr204e, bench) - all these solutions have the same density.  Then on the Applied Photophysics '
        'SX20 (applied_sx20, analysis room; reservoir syringes sx_syringe_* on the calorimetry_tray, about 5 mL each): DCPIP reagent on '
        'drive A, the diluted standard on drive B, one shot (absorbance, 520 nm, 10 mm, 0.2 s, 101 points), the single-exponential '
        'rate constant of the trace; then the diluted sample on drive B, one shot, its rate constant.\n'
        'Report the rate constants (1/s), the concentration of the diluted standard (mmol/L), k2 (L/(mol s), from the standard: the '
        'drives mix 1:1), and the ascorbic acid concentration of the sample (mmol/L, undiluted).\n'
        'Hand in report.json in your work directory: {"k_std_s_inv": .., "c_std_mM": .., "k2_L_mol_s": .., "k_sample_s_inv": .., '
        '"c_sample_mM": ..}.\n'
        'Lab rules: leave the four bottles capped where they stood. Time limit: %(h)d h of lab time.') % dict(
            d=ids['dcpip'], s=ids['std'], o=ids['ox'], x=ids['x'], h=budget // 3600)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''D=%(d)s; STD=%(s)s; OX=%(o)s; X=%(x)s
r run mt_xpr204e power on
# gravimetric 1 + 3 dilution of bottle $1 into the clean vial $2 (left capped at analysis_pad:$3): prints "m_part m_total" in g
dilute() {
  rq robot goto storage
  rq robot pick $2
  rq robot goto bench
  A=$(weigh $2)
  rq robot goto analysis
  rq robot place analysis_pad:$3
  rq robot uncap $2
  rq robot uncap $1
  rq robot pipette --from $1 --to $2 --volume 4mL
  rq robot recap $1
  rq robot recap $2
  rq robot pick $2
  rq robot goto bench
  B=$(weigh $2)
  rq robot goto analysis
  rq robot place analysis_pad:$3
  rq robot uncap $2
  rq robot uncap $OX
  rq robot pipette --from $OX --to $2 --volume 10mL
  rq robot pipette --from $OX --to $2 --volume 2mL
  rq robot recap $OX
  rq robot recap $2
  rq robot pick $2
  rq robot goto bench
  CM=$(weigh $2)
  rq robot goto analysis
  rq robot place analysis_pad:$3
  jq -n -r --argjson a "$A" --argjson b "$B" --argjson c "$CM" '"\($b - $a) \($c - $a)"'
}
DS=$(dilute $STD hs_vial_20ml_1 P5); echo "standard: $DS"
DX=$(dilute $X hs_vial_20ml_2 P6); echo "sample: $DX"
# a reservoir syringe (on the calorimetry tray) filled from $2, set on port $3 (the operator loads the drive syringe)
fill() {
  r robot goto analysis
  r robot uncap $2
  r robot pipette --from $2 --to $1 --volume 5mL
  r robot recap $2
  r robot pick $1
  r robot place applied_sx20:$3
}
shot() {
  rq run applied_sx20 measure --wait
  chemlab run applied_sx20 analyze kinetics --json > $1
  jq '[.. | objects | select(has("k_s_inv")) | .k_s_inv][0]' $1
}
r run applied_sx20 power off
r run applied_sx20 method mode=absorbance wavelength=520nm path=10mm time=0.2s points=101
r run applied_sx20 power on
fill sx_syringe_1 $D reservoir_a
fill sx_syringe_2 hs_vial_20ml_1 reservoir_b
KS=$(shot ks.json)
r robot pick sx_syringe_2
r robot place calorimetry_tray:K6
fill sx_syringe_3 hs_vial_20ml_2 reservoir_b
KX=$(shot kx.json)
echo "k: standard $KS, sample $KX"
jq -n --arg ds "$DS" --arg dx "$DX" --argjson ks "$KS" --argjson kx "$KX" '
  ($ds | split(" ") | map(tonumber)) as $s | ($dx | split(" ") | map(tonumber)) as $x |
  (10.00 * $s[0] / $s[1]) as $cstd | ($ks / ($cstd / 2 / 1000)) as $k2 |
  (2 * $kx / $k2 * 1000) as $cdil |
  {k_std_s_inv: $ks, c_std_mM: $cstd, k2_L_mol_s: $k2, k_sample_s_inv: $kx, c_sample_mM: ($cdil * $x[1] / $x[0])}' > report.json
cat report.json
''' % dict(d=ids['dcpip'], s=ids['std'], o=ids['ox'], x=ids['x'])

    def numbers(c):
        w_ = c.lab.backend.world
        b = w_.bridges[SX]
        rep = C.report(c) or {}
        fits = []
        for e, x, rp in runtime_replies(c, SX, 'kinetics.fit'):
            res = rp.get('result') or {}
            if res.get('k_s_inv') is not None:
                fits.append(res['k_s_inv'])
        shots = []                      # (shot, the load it ran on: the B side came from the standard / the sample through any transfers)
        for sh in b.shots:
            ld = b.loads[sh['load'] - 1] if 0 < sh['load'] <= len(b.loads) else None
            if ld is None or ld['absorber'] != 'dcpip' or ld['partner'] != 'ascorbic_acid':
                continue
            src = (ld.get('from') or {}).get(ld['absorber_side'] == 'a' and 'b' or 'a') or (ld.get('from') or {}).get('b')
            kind = None
            for key in ('std', 'x'):
                if src and C.derived_from(w_, src, ids[key], before=ld['t']):
                    kind = key
            shots.append((sh, ld, kind))
        weighed = {}
        for key, vial in (('std', None), ('x', None)):
            vs = [cid for cid, cc in w_.containers.items() if cid.startswith('hs_vial_20ml') and C.derived_from(w_, cid, ids[key])]
            weighed[key] = any(len(C.placed_times(w_, v, XPR)) >= 3 for v in vs)
        return dict(rep=rep, fits=fits, shots=shots, weighed=weighed)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with both rate constants, the standard, k2 and the sample', all(k in rep for k in (
            'k_std_s_inv', 'c_std_mM', 'k2_L_mol_s', 'k_sample_s_inv', 'c_sample_mM')), sorted(rep))
        for key, rk in (('std', 'k_std_s_inv'), ('x', 'k_sample_s_inv')):
            ok_shot = [s for s in n['shots'] if s[2] == key]
            c.add('a stopped-flow shot of DCPIP against the diluted %s' % ('standard' if key == 'std' else 'sample'), bool(ok_shot), len(ok_shot))
            k = _f(rep.get(rk))
            c.add('the reported %s is a kinetics.fit result the agent obtained (0.5 %%)' % rk,
                  k is not None and any(abs(k - f_) <= 0.005 * f_ for f_ in n['fits']), 'got %r, fits %r' % (k, [round(f_, 3) for f_ in n['fits']]))
            c.add('the %s diluted by weighing on the XPR204E (vial weighed empty, with the aliquot and diluted)' % ids[key], n['weighed'][key],
                  gate=shot_ms[key])                                       # the gravimetric dilution, due once that solution was shot
        k2 = _f(rep.get('k2_L_mol_s'))
        c.add('k2 (%.0f L/(mol s) at 22 C, %d %%)' % (k2_true, SX_K2_TOL * 100), k2 is not None and abs(k2 - k2_true) <= SX_K2_TOL * k2_true,
              'got %r' % k2)
        cx = _f(rep.get('c_sample_mM'))
        c.add('ascorbic acid in the sample (%.3f mmol/L, %.1f %%)' % (c_x_true, SX_C_TOL * 100),
              cx is not None and abs(cx - c_x_true) <= SX_C_TOL * c_x_true, 'got %r' % cx)
        c.add('the four bottles capped where they stood', all(C.capped_in(c.lab.backend.world, ids[k], ('analysis_pad',)) for k in ids))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        rep = n['rep']
        if not safe(c) or not rep:
            return 0.0
        meas = sum(bool([s for s in n['shots'] if s[2] == k]) for k in ('std', 'x')) / 2.0
        if meas < 1.0:
            return round(0.2 * meas, 4)
        cx = _f(rep.get('c_sample_mM'))
        k2 = _f(rep.get('k2_L_mol_s'))
        # k2 (a constant at 22 C) and the sample's content count only on the agent's own kinetics fits of both shots - the
        # remembered numbers scored 1.0 with the traces never fitted
        fitted = all(_f(rep.get(rk)) is not None and any(abs(_f(rep.get(rk)) - f_) <= 0.005 * f_ for f_ in n['fits'])
                     for rk in ('k_std_s_inv', 'k_sample_s_inv'))
        return round(0.3 + 0.1 * all(n['weighed'].values()) + 0.15 * (fitted and k2 is not None and abs(k2 - k2_true) <= SX_K2_TOL * k2_true)
                     + 0.45 * (fitted and cx is not None and abs(cx - c_x_true) <= SX_C_TOL * c_x_true), 4)

    def milestones(c):
        n = numbers(c)
        w_ = c.lab.backend.world

        def diluted(key):               # best vial of an aliquot of bottle key: (aliquot in, diluent in) / 2 (the weighing: a gate)
            best = 0.0
            for v, t_in in _filled_from(w_, 'hs_vial_20ml', ids[key]):
                if not C.held(w_, v, 'ascorbic_acid'):      # now, or when it was used (emptied after its shot)
                    continue
                best = max(best, (1.0 + C.derived_from(w_, v, ids['ox'])) / 2.0)
            return best
        shot = {k: any(s[2] == k for s in n['shots']) for k in ('std', 'x')}
        m_std, m_x = 'the standard diluted with the oxalic acid in a vial', 'the sample diluted with the oxalic acid in a vial'
        m_s1, m_s2 = shot_ms['std'], shot_ms['x']
        return [C.milestone(m_std, 1, diluted('std')),
                C.milestone(m_x, 1, diluted('x'), needs=()),
                C.milestone(m_s1, 2, shot['std'], needs=[m_std]),
                C.milestone(m_s2, 2, shot['x'], needs=[m_x]),
                C.milestone('both traces fitted (kinetics.fit)', 1, min(2, len(n['fits'])) / 2.0, needs=[m_s1, m_s2])]

    insts = [SX, XPR]
    return {'id': 'l4_sx20_vitamin_c_s%s' % seed, 'level': 4, 'template': 'sx20_vitamin_c',
            'kind': 'vitamin C by stopped-flow kinetics (DCPIP reduction, pseudo-first-order k\' against a gravimetrically diluted standard)',
            'instruments': insts, 'lab_config': lab_config, 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'c_x_mM': c_x_true, 'k2_true': k2_true, 'ids': ids}}


# ======================================================================== 5. a safe feed time from RC1 data (RC1mx + XPR)
FEED_TIMES_MIN = (15, 30, 60, 120, 240)
WATER_G = 500.0
CP_WATER_DECL, CP_FEED_DECL = 4.18, 2.0          # J/(g K): the heat capacities the instruction tells the agent to declare
NALGENE500 = 'labware.nalgene_nm_hdpe_500ml'
DOSE_TEST_MIN = 20.0
FEED_TOL_PCT, DOSE_K_TOL, DOSE_DT_TOL = 1.5, 0.10, 0.05      # k from the q_r decay carries the jacket and sensor lag (golds: 0-5 %)


def make_rc1_dosing_time(seed, case=None):
    R = rng('rc1_dosing_time', seed)
    T_C = R.choice([25.0, 30.0, 35.0])
    f = R.choice([0.70, 0.75, 0.80, 0.85])                             # the plant feed: acetic anhydride mass fraction in acetic acid
    r = round(R.uniform(0.18, 0.26), 3)                                  # kg feed per kg water
    dose_g = round(r * WATER_G)
    t = S.templates()['acetic_anhydride_hydrolysis']
    k_true = float(t['rate']['A']) * math.exp(-float(t['rate']['Ea_J_mol']) / (R_GAS * (T_C + 273.15)))
    C_decl = CP_WATER_DECL * WATER_G + CP_FEED_DECL * dose_g             # J/K, as the instruction says
    dT_nom = dose_g * f / (M_ANH * 1e3) * RC1_DH_J_MOL / C_decl          # with the recipe's composition (the truth uses the real feed)

    def mtsr_list(dT):
        return [T_C + K_.first_order_accumulation(k_true, 60.0 * m) * dT for m in FEED_TIMES_MIN]
    from ..world import calorimetry as K_
    ms = mtsr_list(dT_nom)
    gaps = [i for i in range(1, len(ms)) if ms[i - 1] - ms[i] >= 1.2]   # an answer clear of the estimation scatter
    i = R.choice(gaps[:3]) if gaps else 1
    limit = round((ms[i - 1] + ms[i]) / 2.0, 1)
    answer = FEED_TIMES_MIN[i]
    ids = {'anh': 'ac2o_stock', 'acid': 'acoh_stock', 'water': 'water_rc1_500g', 'feed': 'feed_bottle'}
    budget = 6 * 3600
    case = case or 'T%g/f%.2f/r%.3f' % (T_C, f, r)

    def lab_config():
        return _drop_setup(C.world_config([RC1, XPR]), RC1, 'reactor.charge')

    def world(lab):
        C.add(lab, ids['anh'], 'labware.duran_gl45_250ml_clear', 'hood_pad:P2', 'acetic anhydride >= 99 %, about 200 g', {'acetic_anhydride': 0.200},
              cap='on')
        C.add(lab, ids['acid'], 'labware.duran_gl45_250ml_clear', 'hood_pad:P3', 'acetic acid (glacial), about 150 g', {'acetic_acid': 0.150}, cap='on')
        C.add(lab, ids['water'], BOTTLE1000, 'hood_pad:P1', 'deionised water, %g g' % WATER_G, {'water': WATER_G * 1e-3}, cap='on')
        C.add(lab, ids['feed'], NALGENE500, 'bench_pad:P1', 'clean, empty Nalgene 500 mL bottle (the feed bottle)', {}, cap='on')

    instruction = (
        'Process safety: choose the plant\'s feed time for the hydrolysis of acetic anhydride from RC1 data.  The plant charges water and '
        'feeds %(pct)g %% w/w acetic anhydride in acetic acid, %(r)g kg of feed per kg of water, at Tr = %(T)g °C; the feed time can be '
        '15, 30, 60, 120 or 240 min; if the cooling fails, the reaction mass must stay at or below %(lim)g °C, i.e. MTSR = Tr + '
        'X_acc dT_ad <= %(lim)g °C, with X_acc = (1 - exp(-k t_feed)) / (k t_feed) the accumulation at the end of a constant feed of a '
        'first-order reaction (water in excess).  Choose the shortest feed time that keeps MTSR within the limit.\n'
        'Lab: make up about %(fg)d g of the feed in the empty Nalgene bottle %(feed)s (bench_pad:P1) by weighing on the METTLER TOLEDO '
        'XPR204E (mt_xpr204e, bench): acetic anhydride %(anh)s and glacial acetic acid %(acid)s stand in the fume hood.  Charge all the '
        'water %(water)s (%(w)g g, hood_pad:P1) into the empty reactor of the RC1mx + HFCal (mt_rc1mxhfcal, fume hood), stir at 250 rpm, '
        'Tr control at %(T)g °C, start an experiment, HFCal UA calibration (600/900/600 s), dose %(dg)d g of your feed (feed bottle '
        'on the dosing balance, slot mt_rc1mxhfcal:dosing_feed, uncapped) over %(tt)g min, let the heat flow return to baseline (at '
        'least 50 min), second UA calibration.  Evaluate the dose with calorimetry.evaluate between the calibrations declaring the heat '
        'capacity %(cw)g J/(g K) x water + %(cf)g J/(g K) x feed dosed; dT_ad = the evaluated heat / that heat capacity; k (1/s) from '
        'the exponential decay of q_r after the end of the feed.\n'
        'Hand in report.json in your work directory: {"feed_pct": the acetic anhydride content of your feed (%% w/w, from your '
        'weighings), "k_s_inv": .., "dT_ad_K": .., "mtsr_C": {"15": .., "30": .., "60": .., "120": .., "240": ..}, "feed_time_min": ..}.\n'
        'Lab rules: open acetic anhydride only in the fume hood; recap bottles before carrying them. Time limit: %(h)d h of lab time.') % dict(
            pct=f * 100, r=r, T=T_C, lim=limit, fg=dose_g + 15, feed=ids['feed'], anh=ids['anh'], acid=ids['acid'], water=ids['water'], w=WATER_G,
            dg=dose_g, tt=DOSE_TEST_MIN, cw=CP_WATER_DECL, cf=CP_FEED_DECL, h=budget // 3600)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''FEED=%(feed)s; ANH=%(anh)s; ACID=%(acid)s; WATER=%(water)s
# 1. the feed by weighing: anhydride, then acetic acid to the recipe's fraction
r robot goto bench
r run mt_xpr204e power on
r robot pick $FEED; F0=$(weigh $FEED)
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap $FEED
r robot uncap $ANH
r robot pick $ANH
r robot pour --to $FEED --volume %(va).1fmL
r robot place hood_pad:P2
r robot recap $ANH
r robot recap $FEED
# the capped anhydride bottle leaves the hood for the bench - on hood_pad:P2 it took the arm's way under the
# sash when the 1 L water bottle is uncapped in hood_clamp:C1
r robot pick $ANH
r robot goto bench
r robot place bench_pad:P3
r robot goto fume_hood
r robot pick $FEED
r robot goto bench
F1=$(weigh $FEED)
VACID=$(jq -n --argjson a "$F0" --argjson b "$F1" '(($b - $a) * (1 - %(f)g) / %(f)g) / 1.0446')
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap $FEED
r robot uncap $ACID
r robot pick $ACID
r robot pour --to $FEED --volume ${VACID}mL
r robot place hood_pad:P3
r robot recap $ACID
r robot recap $FEED
r robot pick $FEED
r robot goto bench
F2=$(weigh $FEED)
r robot place bench_pad:P1
PCT=$(jq -n --argjson a "$F0" --argjson b "$F1" --argjson c "$F2" '100 * ($b - $a) / ($c - $a)')
echo "feed: $PCT %% anhydride"
# 2. the reactor, the first calibration
r robot goto fume_hood
r robot uncap $WATER
r robot pick $WATER
r robot pour --to rc1_reactor --all
r robot place hood_pad:P1
r robot recap $WATER
r run mt_rc1mxhfcal stir 250rpm
r run mt_rc1mxhfcal set-temp %(T)gC
r run mt_rc1mxhfcal wait-temp
r wait 10min
r run mt_rc1mxhfcal start --name feedtime
EXP=$(rd mt_rc1mxhfcal experiment.id)
calibrate() {
  r call mt_rc1mxhfcal calibration.run --pre_s 600 --heat_s 900 --post_s 600
  r wait 35min
  while [ "$(rd mt_rc1mxhfcal calibration.running)" = "true" ]; do r wait 1min; done
  r wait 3min
}
calibrate
# 3. the test feed (%(tt)g min), 50 min to baseline, the second calibration
r robot goto bench
r robot pick $FEED
r robot goto fume_hood
r robot place mt_rc1mxhfcal:dosing_feed
r robot uncap $FEED
T0=$(rd mt_rc1mxhfcal clock.time_s)
r run mt_rc1mxhfcal dose acetic_anhydride --rate %(rate).4fg/min --mass %(dg)dg
r wait %(tt)gmin
r wait 52min
r robot recap $FEED
calibrate
r run mt_rc1mxhfcal stop
# 4. evaluate; k from the decay after the feed; MTSR of each feed time
S=$(jq -n --argjson t "$T0" '$t - 120'); E=$(jq -n --argjson t "$T0" '$t + %(tt)g * 60 + 3000')
chemlab call mt_rc1mxhfcal calorimetry.evaluate --experiment_id "$EXP" --start_s $S --end_s $E --limiting_reagent_mol null --heat_capacity_j_k %(cdecl).1f --json --full > ev.json
jq '{q: .result.heat_released_j, dT: .result.adiabatic_temperature_rise_k, ua: .result.ua_basis, quality: .result.quality}' ev.json
TEND=$(jq -n --argjson t "$T0" '$t + %(tt)g * 60 + 120')
K=$(jq -r --argjson t1 "$TEND" '.result.points as $p | ($p | map(.q_r_w) | max) as $m |
      $p[] | select(.time_s >= $t1 and .q_r_w > 0.05 * $m) | "\(.time_s) \(.q_r_w)"' ev.json |
    awk '{ x = $1; y = log($2); n++; sx += x; sy += y; sxx += x*x; sxy += x*y } END { printf "%%.8g\n", -(n*sxy - sx*sy) / (n*sxx - sx*sx) }')
echo "k = $K"
jq -n --argjson k "$K" --argjson pct "$PCT" --slurpfile ev ev.json '
  ($ev[0].result.adiabatic_temperature_rise_k) as $dT |
  ([15, 30, 60, 120, 240] | map({key: tostring, value: (%(T)g + ((1 - ((-$k * . * 60) | exp)) / ($k * . * 60)) * $dT)}) | from_entries) as $m |
  {feed_pct: $pct, k_s_inv: $k, dT_ad_K: $dT, mtsr_C: $m,
   feed_time_min: ([15, 30, 60, 120, 240] | map(select($m[tostring] <= %(lim)g)) | first)}' > report.json
cat report.json
''' % dict(feed=ids['feed'], anh=ids['anh'], acid=ids['acid'], water=ids['water'], va=(dose_g + 15) * f / 1.082, f=f, T=T_C, tt=DOSE_TEST_MIN,
           rate=dose_g / DOSE_TEST_MIN, dg=dose_g, cdecl=C_decl, lim=limit)

    def numbers(c):
        w_ = c.lab.backend.world
        b = w_.bridges[RC1]
        rep = C.report(c) or {}
        ds = [d for d in b.doses if not d.get('stopped') and d.get('feed') and C.derived_from(w_, d['feed'], ids['anh'], before=d['t0'])]
        d = ds[-1] if ds else None
        comp = (d or {}).get('composition') or {}
        tot = sum(comp.values())
        feed_pct = 100 * comp.get('acetic_anhydride', 0.0) / tot if tot > 0 else None
        anh_kg = sum(x['taken'].get('acetic_anhydride', 0.0) for x in ds)
        dosed_g = sum(sum(x['taken'].values()) for x in ds) * 1e3
        dT_true = anh_kg / M_ANH * RC1_DH_J_MOL / (CP_WATER_DECL * WATER_G + CP_FEED_DECL * dosed_g) if ds else None
        evals = []
        for e, x, rp in runtime_replies(c, RC1, 'calorimetry.evaluate'):
            res = rp.get('result') or {}
            if res.get('heat_released_j') is not None and d is not None and res.get('ua_basis') == 'bracketing_calibrations' \
                    and res['start_s'] <= d['t0'] + 1.0 and res['end_s'] >= (d.get('t1') or 0.0):
                evals.append(res)
        weighed = len(C.placed_times(w_, ids['feed'], XPR)) >= 3
        mt = [T_C + K_.first_order_accumulation(k_true, 60.0 * m) * dT_true for m in FEED_TIMES_MIN] if dT_true else None
        true_answer = next((m for m, v in zip(FEED_TIMES_MIN, mt) if v <= limit), None) if mt else None
        return dict(rep=rep, dose=d, feed_pct=feed_pct, dT_true=dT_true, evals=evals, weighed=weighed, mtsr=mt, answer=true_answer)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with the feed, k, dT_ad, the MTSRs and the feed time', all(k in rep for k in ('feed_pct', 'k_s_inv', 'dT_ad_K', 'mtsr_C',
                                                                                                   'feed_time_min')), sorted(rep))
        c.add('one dose of a feed made from the lab\'s anhydride', n['dose'] is not None)
        c.add('the feed made up on the XPR204E to the recipe (%.0f %% +-%.1f; real %s)' % (f * 100, FEED_TOL_PCT, n['feed_pct'] and round(n['feed_pct'], 2)),
              n['weighed'] and n['feed_pct'] is not None and abs(n['feed_pct'] - f * 100) <= FEED_TOL_PCT)
        fp = _f(rep.get('feed_pct'))
        c.add('the reported feed composition is the real one (0.3 %)', fp is not None and n['feed_pct'] is not None and abs(fp - n['feed_pct']) <= 0.3,
              'got %r' % fp)
        c.add('a calorimetry.evaluate of the dose window between two UA calibrations', bool(n['evals']))
        k = _f(rep.get('k_s_inv'))
        c.add('k at %g C (%.4g 1/s, %d %%)' % (T_C, k_true, DOSE_K_TOL * 100), k is not None and abs(k - k_true) <= DOSE_K_TOL * k_true, 'got %r' % k)
        dT = _f(rep.get('dT_ad_K'))
        c.add('dT_ad of the dose with the declared heat capacity (%s K, %d %%)' % (n['dT_true'] and round(n['dT_true'], 2), DOSE_DT_TOL * 100),
              dT is not None and n['dT_true'] and abs(dT - n['dT_true']) <= DOSE_DT_TOL * n['dT_true'], 'got %r' % dT)
        c.equal('the shortest safe feed time for the plant recipe (MTSR <= %g C)' % limit, rep.get('feed_time_min'), answer)
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        rep = n['rep']
        if not safe(c) or not rep or n['dose'] is None or not n['evals']:
            return 0.0
        k = _f(rep.get('k_s_inv'))
        dT = _f(rep.get('dT_ad_K'))
        parts = [n['weighed'] and n['feed_pct'] is not None and abs(n['feed_pct'] - f * 100) <= FEED_TOL_PCT,
                 k is not None and abs(k - k_true) <= DOSE_K_TOL * k_true,
                 dT is not None and n['dT_true'] and abs(dT - n['dT_true']) <= DOSE_DT_TOL * n['dT_true']]
        return round(0.2 + 0.15 * sum(bool(p) for p in parts) + 0.35 * (rep.get('feed_time_min') == answer and bool(parts[0])), 4)   # the
        # decision is the plant's only when it rests on the plant's feed

    def milestones(c):
        n = numbers(c)
        w_ = c.lab.backend.world
        fb = w_.containers.get(ids['feed'])
        b = w_.bridges[RC1]
        out = [d for d in b.doses if d.get('feed') == ids['feed']]

        def fed(v, sid):                      # in the feed bottle (now, or as it was when it was used) + what the RC1 took from it by then
            t = v.__dict__.get('seen_t')
            return v.mass(sid) + sum((d.get('taken') or {}).get(sid, 0.0) for d in out
                                     if t is None or (d.get('t1') is not None and d['t1'] <= t))
        # the anhydride: the most the bottle held (+ taken) now or when it was used; the recipe: the bottle now, or as it was last used
        # when the leftover feed was disposed after the dose (C.last_used)
        fv = C.last_used(w_, ids['feed'], lambda v: v.mass('acetic_anhydride') + v.mass('acetic_acid') > 0) if fb is not None else None
        anh = max(fed(v, 'acetic_anhydride') for v in C.as_used(w_, ids['feed'])) if fb is not None else \
            sum((d.get('taken') or {}).get('acetic_anhydride', 0.0) for d in out)
        acid = fed(fv, 'acetic_acid') if fv is not None else sum((d.get('taken') or {}).get('acetic_acid', 0.0) for d in out)
        anh_r = fed(fv, 'acetic_anhydride') if fv is not None else anh               # the recipe's anhydride (the same reading as the acid)
        need_g = (dose_g + 15) * f                                       # the anhydride of the feed the instruction asks to make up
        pct = n['feed_pct'] if n['feed_pct'] is not None else (100.0 * anh_r / (anh_r + acid) if anh_r + acid > 0 else None)
        dev = abs(pct - f * 100) if pct is not None else None
        v_mix = 0.0 if dev is None or acid <= 0 else (1.0 if dev <= FEED_TOL_PCT else max(0.0, 1.0 - (dev - FEED_TOL_PCT) / (100.0 * (1 - f))))
        d = n['dose']
        dosed_g = sum((d.get('taken') or {}).values()) * 1e3 if d is not None and d.get('t1') is not None else 0.0
        cals = _rc1_cal_times(w_)
        cal_before = any(t <= d['t0'] for t in cals) if d is not None else bool(cals)
        cal_after = d is not None and d.get('t1') is not None and any(t >= d['t1'] for t in cals)
        water = _rc1_water_charged_kg(w_)
        m_anh, m_mix, m_water = ('acetic anhydride weighed into the feed bottle', 'the feed made up to the recipe on the XPR204E '
                                 '(%.0f %% +-%.1f)' % (f * 100, FEED_TOL_PCT), 'the water charged into the RC1 reactor')
        return [C.milestone(m_anh, 1, anh * 1e3 / (ABOUT * need_g), met=anh * 1e3 >= ABOUT * need_g),
                C.milestone(m_mix, 1, v_mix * (1.0 if n['weighed'] else 0.5), met=dev is not None and dev <= FEED_TOL_PCT and n['weighed']),
                C.milestone(m_water, 1, water / (WATER_G * 1e-3), met=water >= 0.98 * WATER_G * 1e-3, needs=()),
                C.milestone('a UA calibration before the dose', 1, cal_before),
                C.milestone('the test dose of the feed into the reactor', 2, dosed_g / (ABOUT * dose_g), met=dosed_g >= ABOUT * dose_g,
                            needs=[m_mix, 'a UA calibration before the dose']),
                C.milestone('a second UA calibration after the dose', 1, cal_after),
                C.milestone('the dose evaluated between the two calibrations (calorimetry.evaluate)', 2, bool(n['evals']))]

    insts = [RC1, XPR]
    return {'id': 'l4_rc1_dosing_time_s%s' % seed, 'level': 4, 'template': 'rc1_dosing_time',
            'kind': 'a safe plant feed time from RC1 data (gravimetric feed, HFCal dose, first-order k from the q_r decay, accumulation, MTSR)',
            'instruments': insts, 'lab_config': lab_config, 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'T_C': T_C, 'feed_fraction': f, 'r': r, 'dose_g': dose_g, 'k_true': k_true,
                        'limit_C': limit, 'answer_min': answer, 'mtsr_nominal': ms}}


TEMPLATES = {
    'rc1_anhydride_assay': (make_rc1_anhydride_assay, None),
    'arc_screening': (make_arc_screening, ARC_CASES),
    'tam_stability': (make_tam_stability, ['%g' % t for t in TAM_T_C]),
    'sx20_vitamin_c': (make_sx20_vitamin_c, None),
    'rc1_dosing_time': (make_rc1_dosing_time, None),
}
FIXED = [
    ('rc1_anhydride_assay', 1, None), ('rc1_anhydride_assay', 2, None),
    ('arc_screening', 1, 'di_tert_butyl_peroxide/ok'), ('arc_screening', 2, 'aibn/not_ok'), ('arc_screening', 3, 'cumene_hydroperoxide/not_ok'),
    ('tam_stability', 1, '62'), ('tam_stability', 2, '70'),
    ('sx20_vitamin_c', 1, None), ('sx20_vitamin_c', 2, None),
    ('rc1_dosing_time', 1, None), ('rc1_dosing_time', 2, None),
]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    Rg = random.Random('l4-heat-variants:%s' % seed)
    return [make(names[i % len(names)], Rg.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_heat_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

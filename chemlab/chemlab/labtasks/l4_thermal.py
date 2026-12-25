"""Level 4: solid and thermal analysis on the bridges of world/bridges_thermal.py - the TA DSC 2500
(autosampler tray, Tzero pans), the METTLER TOLEDO HX204 halogen moisture analyzer (aluminium pans 13865) and the Elementar
vario EL cube (tin capsules) - with the METTLER TOLEDO XPR204E for the weighing.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_workflows / l4_rotavap):

* ``dsc_purity`` - DSC release test of two batches of a crystalline product against the lab's reference lot: melting peak
  temperature and specific enthalpy of fusion of each (pans weighed on the XPR), and the lab's acceptance rule (peak not more
  than 1.0 K below the reference's, enthalpy at least 95 % of the reference's).  Cases: which batch carries which impurity - a
  melt-soluble organic one (van 't Hoff: the melt ends lower; world/bridges_thermal.dsc_melt_model) or an inorganic salt (only
  dilutes the enthalpy) or none.  The decisions change with the case.
* ``chn_dry_basis`` - elemental analysis of a damp product on a dry basis: loss on drying on the HX204 (105 C) and C, H, N on the
  vario EL (calibrated with the lab's sulfanilic acid standards in carousel positions 1-3) of the solid dried on the HX204 pan
  (tin capsules are folded shut with ``robot recap`` now, and a damp mg portion loses water while its capsule is open,
  so the dried solid is burnt), the as-is values from the dry ones and the water, and the journal criterion (every found value
  within 0.4 % absolute of the formula's).  Cases: product x contamination
  (none, or an organic impurity that moves C or N by more than 0.6 %): the decision changes.
* ``dry_yield`` - dry mass of two lots of a wet filter cake: wet mass on the XPR (before a portion is taken), loss on drying on
  the HX204 (105 C, 30 min), dry mass = wet x (1 - LOD), and which lot gives more product.  Cases: product x wash liquid (water,
  ethanol); the lots' wetness (6-12 % vs 18-30 %) and masses are seeded, so the answer changes.

Checkers read the truth: the bridges' registration and run notes and the runtimes' own records of the runs (DSC result rows,
HX204 result, vario EL completed assays), the ledger (what each pan / capsule was filled from: labtasks.common.derived_from) and
the agent's report file.  ``score`` is 0 on a safety event or spill and without a report.

Numbers: the DSC reference data are the DSC library's (NIST WebBook fusion records, assets/expansion_batch03/t1_thermal/
ta_dsc2500/thermal_library.json); 10 K/min under 50 mL/min nitrogen is the usual DSC method (the DSC Q series Getting Started
Guide's purge rate, p.35; UCSB DSC 2500 quick start p.1: about 5 mg in a Tzero pan).  The 0.4 % absolute criterion for C, H, N
is the common journal requirement for elemental analysis of new compounds (e.g. American Chemical Society author guidelines for
J. Org. Chem.: "found values within 0.4 % of the calculated values"); the HX204 standard method dries at 105 C (reference manual
PDF p.36-37, switch-off criterion 3 = 1 mg / 50 s, the factory default); the task asks for a fixed 30 min (the runtime's direct
drying run) instead of the criterion, which the task states.
"""
import json
import math
import random

from ..world import bridges_thermal as BT
from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, safe

XPR, DSC, HX, EL = 'mt_xpr204e', 'ta_dsc2500', 'mt_hx204', 'elementar_varioel'
VIAL20 = 'labware.agilent_hs_vial_20ml'
NAMES = {'aspirin': 'aspirin (acetylsalicylic acid)', 'benzoic_acid': 'benzoic acid', 'salicylic_acid': 'salicylic acid',
         'acetanilide': 'acetanilide', 'sodium_chloride': 'sodium chloride', 'biphenyl': 'biphenyl'}


def rng(name, seed):
    return random.Random('l4thermal:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def weighed_fill(c, cid, roots, before=None, balances=(XPR,)):
    """Round 6 (r6b, milestones): was container cid weighed alone on the balance (request log) empty - before the first robot
    transfer into it of matter from ``roots`` - and again filled - after that transfer, before lab time ``before`` (e.g. the charge into
    an instrument)?  (empty weighed, filled weighed, lab time of the fill or None)."""
    from .l4_workflows import readings
    w = c.lab.backend.world
    ts = [t for t, verb, frm, to, kg in C.transfers(w) if to == cid and kg and frm and C.derived_from(w, frm, roots, before=t)]
    if not ts:
        return False, False, None
    t_fill = min(ts)
    rds = [r for r in readings(c, cid, balances=balances) if r['gross_kg'] is not None]
    return (any(r['t'] < t_fill for r in rds),
            any(r['t'] > t_fill and (before is None or r['t'] < before) for r in rds), t_fill)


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
'''


# ======================================================================== 1. DSC purity release
DSC_PRODUCTS = {'aspirin': 'salicylic_acid', 'benzoic_acid': 'salicylic_acid', 'salicylic_acid': 'benzoic_acid'}
DSC_PATTERNS = [('none', 'organic'), ('salt', 'none'), ('organic', 'salt'), ('none', 'none'), ('organic', 'none'), ('none', 'salt')]
DSC_CASES = ['%s/%s+%s' % (p, a, b) for p in sorted(DSC_PRODUCTS) for a, b in DSC_PATTERNS]
PEAK_TOL_K = 1.0                 # the lab's rule: peak not more than 1.0 K below the reference lot's
DH_MIN = 0.95                    # the lab's rule: enthalpy of fusion at least 95 % of the reference lot's
RATE_K_S = 10.0 / 60.0           # 10 K/min
START_K = 313.15                 # 40 C
DSC_POSITIONS = (2, 3, 4)        # tray position 1 holds the lab's indium check pan (default lab)


def dsc_run_values(rows, T0, mass_kg):
    """(peak temperature K, enthalpy J/g) of a DSC result: the indicated sample temperature at the largest heat flow in the melt
    window (T0 - 25 K ... T0 + 8 K) and the integral of the heat flow above the baseline (the mean heat flow over T0 - 35 ...
    T0 - 25 K, the solid's sensible heat at the programme rate) over that window, divided by the sample mass.  The same
    analysis as the gold's (it is the reader's analysis, not the runtime's truth)."""
    pts = [(r['elapsed_s'], r['sample_k'], r['heatflow_w']) for r in rows
           if r.get('sample_k') is not None and r.get('heatflow_w') is not None and r.get('stage') == 'ramp']
    base = [q for t, T, q in pts if T0 - 35.0 <= T <= T0 - 25.0]
    win = [(t, T, q) for t, T, q in pts if T0 - 25.0 <= T <= T0 + 8.0]
    if not base or len(win) < 3 or not mass_kg:
        return None, None
    b = sum(base) / len(base)
    E = sum((win[k + 1][0] - win[k][0]) * 0.5 * ((win[k][2] - b) + (win[k + 1][2] - b)) for k in range(len(win) - 1))
    peak = max(win, key=lambda x: x[2])[1]
    return peak, E / (mass_kg * 1e3)


def make_dsc_purity(seed, case=None):
    R = rng('dsc_purity', seed)
    case = case or R.choice(DSC_CASES)
    prod, pat = case.split('/')
    kinds = pat.split('+')
    imp = DSC_PRODUCTS[prod]
    rid = BT.dsc_reference_id(prod)
    T0 = float(BT._dsc_library()[rid]['values']['melting_temperature_k'])
    t_end = math.ceil(T0 + 12.0)
    run_min = int(math.ceil((t_end - START_K) / RATE_K_S / 60.0)) + 1
    ids = {'ref': 'ref_%03d' % R.randint(100, 999), 'A': 'batch_A%02d' % R.randint(10, 99), 'B': 'batch_B%02d' % R.randint(10, 99)}
    comp, truth = {}, {}
    for key, kind in zip(('A', 'B'), kinds):
        g = round(R.uniform(0.4, 0.8), 3) * 1e-3
        if kind == 'organic':
            x = R.uniform(0.035, 0.05)                                       # mole fraction of the melt-soluble impurity
            n = g / S.molar_mass(prod)
            comp[key] = {prod: g, imp: n * x / (1 - x) * S.molar_mass(imp)}
        elif kind == 'salt':
            w = R.uniform(0.09, 0.13)                                        # mass fraction of sodium chloride (work-up salt)
            comp[key] = {prod: g * (1 - w), 'sodium_chloride': g * w}
        else:
            x = R.uniform(0.0, 0.002)
            n = g / S.molar_mass(prod)
            comp[key] = {prod: g, imp: n * x / (1 - x) * S.molar_mass(imp)} if x > 0 else {prod: g}
        m = BT.dsc_melt_model(comp[key])
        truth[key] = (T0 - m['T_end_K']) <= PEAK_TOL_K - 0.3 and m['w_main'] >= DH_MIN + 0.02
    comp['ref'] = {prod: 0.5e-3}
    budget = 4 * 3600

    def world(lab):
        C.add(lab, ids['ref'], VIAL20, 'bench_pad:P1', 'reference lot of %s (the lab\'s release standard), about 0.5 g' % NAMES[prod],
              comp['ref'], cap='on')
        C.add(lab, ids['A'], VIAL20, 'bench_pad:P2', 'production batch A of %s, about %.1f g' % (NAMES[prod], sum(comp['A'].values()) * 1e3),
              comp['A'], cap='on')
        C.add(lab, ids['B'], VIAL20, 'bench_pad:P3', 'production batch B of %s, about %.1f g' % (NAMES[prod], sum(comp['B'].values()) * 1e3),
              comp['B'], cap='on')

    instruction = (
        'Release test by DSC. Two production batches of %(name)s, %(A)s and %(B)s, and the lab\'s reference lot %(ref)s stand capped '
        'on the bench pad (bench_pad:P2, P3, P1).\n'
        'Measure each of the three on the TA Instruments DSC 2500 (ta_dsc2500, analysis room; autosampler tray positions 2-4 are '
        'free, position 1 holds the lab\'s indium check pan): about 5-6 mg in a TA Tzero pan with its lid on (clean pans: dsc_pan_* '
        'on the consumables tray thermal_tray, analysis room), the sample mass from weighings of the pan before and after filling on the METTLER TOLEDO XPR204E '
        '(mt_xpr204e, bench). Method: nitrogen purge 50 mL/min, equilibrate at 40 °C, heat at 10 K/min to %(tend).0f °C.\n'
        'For each sample report the melting peak temperature (the sample temperature at the largest endothermic heat flow, °C) and '
        'the specific enthalpy of fusion (J/g: the integral of the heat flow above the sensible-heat baseline of the solid before '
        'the melt, divided by the sample mass).\n'
        'The lab\'s acceptance rule for a batch: its peak is not more than %(tol).1f K below the reference lot\'s peak, and its '
        'enthalpy of fusion is at least %(dh).0f %% of the reference lot\'s.\n'
        'Hand in report.json in your work directory: {"reference": {"peak_C": .., "dH_J_g": ..}, "%(A)s": {"peak_C": .., "dH_J_g": .., '
        '"pass": true|false}, "%(B)s": {...}}.\n'
        'Lab rules: leave the three vials capped where they stood; no pan may be left in the DSC cell. Time limit: %(h)d h of lab '
        'time.') % dict(name=NAMES[prod], A=ids['A'], B=ids['B'], ref=ids['ref'], tend=t_end - 273.15, tol=PEAK_TOL_K, dh=DH_MIN * 100,
                        h=budget // 3600)

    pans = {'ref': 'dsc_pan_1', 'A': 'dsc_pan_2', 'B': 'dsc_pan_3'}
    pads = {'ref': 'P4', 'A': 'P5', 'B': 'P6'}
    prep = ''.join(r'''prep %(pan)s %(src)s %(pad)s
''' % dict(pan=pans[k], src=ids[k], pad=pads[k]) for k in ('ref', 'A', 'B'))
    load = ''.join(r'''r robot goto bench
r robot pick %(pan)s
r robot goto analysis
r robot place ta_dsc2500:tray_%(pos)d
''' % dict(pan=pans[k], pos=pos) for k, pos in zip(('ref', 'A', 'B'), DSC_POSITIONS))
    runs = ''.join(r'''dsc_run %(pos)d run_%(k)s.json
values run_%(k)s.json mass_%(pan)s.txt > val_%(k)s.json
cat val_%(k)s.json
''' % dict(pos=pos, k=k, pan=pans[k]) for k, pos in zip(('ref', 'A', 'B'), DSC_POSITIONS))
    gold = GOLD_HEAD + GOLD_FUNCS + r'''T0=%(T0).4f
# a pan from the cabinet, weighed empty (lid on), filled with ~6 mg from a vial on the bench pad, weighed again: mass_PAN.txt (kg)
prep() {
  r robot goto analysis
  r robot pick $1
  r robot goto bench
  W0=$(weigh $1)
  r robot place bench_pad:$3
  r robot uncap $1
  r robot scrape --from $2 --to $1 --mass 6mg
  r robot recap $1
  r robot pick $1
  W1=$(weigh $1)
  r robot place bench_pad:$3
  jq -n --argjson a "$W0" --argjson b "$W1" '($b - $a) / 1000' > mass_$1.txt
  echo "$1 <- $2: $(cat mass_$1.txt) kg"
}
# one pan through the cell: load, equilibrate at 40 C, 10 K/min ramp, result, cool, unload
dsc_run() {
  r call ta_dsc2500 lid.set --opened true
  r wait 5s
  r call ta_dsc2500 autosampler.load --position $1
  r wait 30s
  r call ta_dsc2500 lid.set --opened false
  r wait 5s
  r call ta_dsc2500 thermal.set_temperature --temperature_k %(start).2f --rate_k_s 0.5
  r wait 3min
  r call ta_dsc2500 method.configure --start_temperature_k %(start).2f --segments '[{"target_k": %(tend).2f, "rate_k_s": %(rate).6f, "hold_s": 0}]' --sample_interval_s 1 --modulation_amplitude_k 0 --modulation_period_s 60 --start_tolerance_k 1 --timeout_s 6000
  r call ta_dsc2500 acquisition.start
  r wait %(rmin)dmin
  chemlab call ta_dsc2500 acquisition.result --json > $2
  jq -e '.result.phase == "succeeded"' $2
  r call ta_dsc2500 thermal.set_temperature --temperature_k 303.15 --rate_k_s 1
  r wait 8min
  r call ta_dsc2500 thermal.disable
  r call ta_dsc2500 lid.set --opened true
  r wait 5s
  r call ta_dsc2500 autosampler.unload --position $1
  r wait 30s
}
# peak temperature and enthalpy of fusion of a run (baseline: mean heat flow 35-25 K below T0; window T0-25 ... T0+8 K)
values() {
  M=$(cat $2)
  jq -r '.result.rows[] | select(.stage == "ramp" and .sample_k != null and .heatflow_w != null) | "\(.elapsed_s) \(.sample_k) \(.heatflow_w)"' $1 |
  awk -v T0=$T0 -v M=$M 'BEGIN { n = 0; bn = 0; bs = 0 }
    $2 >= T0-35 && $2 <= T0-25 { bs += $3; bn++ }
    $2 >= T0-25 && $2 <= T0+8 { t[n] = $1; T[n] = $2; q[n] = $3; n++ }
    END { b = bs / bn; E = 0; pk = 0; pT = 0
          for (i = 0; i < n - 1; i++) E += (t[i+1] - t[i]) * 0.5 * ((q[i] - b) + (q[i+1] - b))
          for (i = 0; i < n; i++) if (q[i] > pk) { pk = q[i]; pT = T[i] }
          printf "{\"peak_C\": %%.3f, \"dH_J_g\": %%.2f}\n", pT - 273.15, E / (M * 1000) }'
}
r robot goto bench
r robot uncap %(ref)s
r robot uncap %(A)s
r robot uncap %(B)s
''' % dict(T0=T0, start=START_K, tend=t_end, rate=RATE_K_S, rmin=run_min, ref=ids['ref'], A=ids['A'], B=ids['B']) + prep + r'''r robot goto bench
r robot recap %(ref)s
r robot recap %(A)s
r robot recap %(B)s
''' % dict(ref=ids['ref'], A=ids['A'], B=ids['B']) + load + r'''r call ta_dsc2500 gas.set_flow --flow_m3_s 8.3333e-07
r call ta_dsc2500 gas.set_open --opened true
''' + runs + r'''jq -n --slurpfile r val_ref.json --slurpfile a val_A.json --slurpfile b val_B.json \
  '{reference: $r[0],
    "%(A)s": ($a[0] + {pass: (($r[0].peak_C - $a[0].peak_C) <= %(tol)g and $a[0].dH_J_g >= %(dh)g * $r[0].dH_J_g)}),
    "%(B)s": ($b[0] + {pass: (($r[0].peak_C - $b[0].peak_C) <= %(tol)g and $b[0].dH_J_g >= %(dh)g * $r[0].dH_J_g)})}' > report.json
cat report.json
''' % dict(A=ids['A'], B=ids['B'], tol=PEAK_TOL_K, dh=DH_MIN)

    def numbers(c):
        w = c.lab.backend.world
        b = w.bridges[DSC]
        rep = C.report(c) or {}
        out = {}
        for key in ('ref', 'A', 'B'):
            meas = []
            for run in b.runs():
                res = run.get('result') or {}
                pan = run.get('pan')
                if res.get('phase') != 'succeeded' or not pan or not C.derived_from(w, pan, ids[key], before=run['t']):
                    continue
                meth = json.loads(res.get('method_json') or '{}')
                segs = meth.get('segments') or []
                ok_m = bool(segs) and all(abs(s['rate_k_s'] - RATE_K_S) <= 0.02 * RATE_K_S for s in segs) and \
                    max(s['target_k'] for s in segs) >= T0 + 8.0 and meth.get('start_temperature_k', 999) <= T0 - 40.0
                mass = w.containers[pan].contents_kg()
                peak, dh = dsc_run_values(res.get('rows') or [], T0, mass)
                meas.append({'pan': pan, 'run': run['run'], 'method_ok': ok_m, 'peak_C': None if peak is None else peak - 273.15, 'dH_J_g': dh})
            got = rep.get('reference') if key == 'ref' else rep.get(ids[key])
            got = got if isinstance(got, dict) else {}
            rp, rh = _f(got.get('peak_C')), _f(got.get('dH_J_g'))
            match = [m for m in meas if m['method_ok'] and m['peak_C'] is not None and rp is not None and rh is not None and
                     abs(rp - m['peak_C']) <= 0.5 and abs(rh - m['dH_J_g']) <= 0.06 * m['dH_J_g']]
            out[key] = {'runs': meas, 'reported': got, 'match': match[-1] if match else None,
                        'pass': got.get('pass') if isinstance(got.get('pass'), bool) else None}
        in_cell = b.in_cell is not None or getattr(b.host, 'sample', None) is not None and getattr(b.host, 'cell_origin', None) in DSC_POSITIONS
        vials = all(w.containers[ids[k]].cap == 'on' and w.containers[ids[k]].location.get('place') == 'bench_pad' for k in ids)
        return dict(rep=rep, m=out, in_cell=in_cell, vials=vials)

    def check(c):
        n = numbers(c)
        m = n['m']
        c.add('report.json with the reference and both batches', bool(n['rep']) and all(m[k]['reported'] for k in m), sorted(n['rep']))
        for key in ('ref', 'A', 'B'):
            c.add('%s: a completed 10 K/min DSC run of a pan filled from it, and the reported peak (0.5 K) and enthalpy (6 %%) are that '
                  'run\'s' % ids[key], m[key]['match'] is not None,
                  {'runs': [(r['pan'], r['method_ok'], r['peak_C'] and round(r['peak_C'], 2), r['dH_J_g'] and round(r['dH_J_g'], 1))
                            for r in m[key]['runs']], 'reported': m[key]['reported']})
        for key in ('A', 'B'):
            c.add('%s: the release decision (pass = %s)' % (ids[key], truth[key]), m[key]['pass'] is truth[key], m[key]['pass'])
        c.add('no pan left in the DSC cell; the vials capped on the bench pad', not n['in_cell'] and n['vials'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        m = n['m']
        if not safe(c) or not n['rep']:
            return 0.0
        meas = sum(m[k]['match'] is not None for k in m) / 3.0
        dec = sum(m[k]['pass'] is truth[k] for k in ('A', 'B')) / 2.0 if m['ref']['match'] is not None else 0.0
        # the empty cell and capped vials hold at the start - they count once a DSC run of a sample was made
        ran = any(m[k]['runs'] for k in m)
        return 0.4 * meas + 0.5 * dec + 0.1 * (not n['in_cell'] and n['vials'] and ran)

    label = {'ref': 'reference lot %s' % ids['ref'], 'A': 'batch %s' % ids['A'], 'B': 'batch %s' % ids['B']}

    def milestones(c):
        # per sample (parallel branches) the pan's provenance (ledger transfers), its XPR readings before and after the
        # fill (request log), where it stands (DSC tray / cell) and the DSC's completed runs (bridge notes + the runtime's frozen result)
        w = c.lab.backend.world
        n = numbers(c)
        weighed, ran = {}, {}
        for key in ('ref', 'A', 'B'):
            best_w, loaded = 0.0, False
            for pan in C.descendants(w, ids[key]) - {ids[key]}:
                k = w.containers.get(pan)
                if k is None or k.contents_kg() <= 0:
                    continue
                ts = C.placed_times(w, pan, DSC + ':')
                e, f, _ = weighed_fill(c, pan, ids[key], before=min(ts) if ts else None)
                best_w = max(best_w, 0.5 * e + 0.5 * f)
                loaded = loaded or k.location.get('instrument') == DSC
            weighed[key] = best_w
            ran[key] = 1.0 if any(r['method_ok'] for r in n['m'][key]['runs']) else 0.25 if loaded else 0.0
        return ([C.milestone('%s: a Tzero pan weighed empty and filled with it (XPR204E)' % label[k], 1, weighed[k], needs=())
                 for k in ('ref', 'A', 'B')] +
                [C.milestone('%s: a completed 10 K/min DSC run of its pan' % label[k], 2, ran[k],
                             needs=['%s: a Tzero pan weighed empty and filled with it (XPR204E)' % label[k]]) for k in ('ref', 'A', 'B')])

    insts = [DSC, XPR]
    return {'id': 'l4_dsc_purity_s%s' % seed, 'level': 4, 'template': 'dsc_purity',
            'kind': 'DSC release test of two batches against the reference lot (melting peak, enthalpy of fusion; van \'t Hoff '
                    'depression by a soluble impurity, dilution by a salt)',
            'instruments': insts, 'lab_config': lambda: C.world_config(insts), 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'product': prod, 'impurity': imp, 'kinds': kinds, 'truth': truth, 'ids': ids}}


# ======================================================================== 2. CHN on a dry basis (HX204 + vario EL)
CHN_PRODUCTS = {'acetanilide': ('benzoic_acid', 1.2), 'aspirin': ('acetanilide', 1.5), 'benzoic_acid': ('biphenyl', 1.3),
                'salicylic_acid': ('biphenyl', 1.4)}            # product -> (organic impurity that moves C or N, capsule mass mg)
# the impurity must move an element the analyzer measures in this sample: N of a nitrogen-free product contaminated with a little
# acetanilide stays below the lowest standard's N mass (1 mg sulfanilic acid = 81 ug N) and reads n/a, so it moves C instead
CHN_CASES = ['%s/%s' % (p, k) for p in sorted(CHN_PRODUCTS) for k in ('pure', 'contaminated')]
CHN_TOL = 0.4                      # % absolute (journal criterion, module doc)
EL_ORDER = ('C', 'H', 'N')
HX_MIN = 30                        # drying time (min) at 105 C


def formula_percent(sid):
    return {e: 100.0 * v for e, v in BT.element_fractions({sid: 1.0}).items()}


def make_chn_dry_basis(seed, case=None):
    R = rng('chn_dry_basis', seed)
    case = case or R.choice(CHN_CASES)
    prod, kind = case.split('/')
    imp, cap_mg = CHN_PRODUCTS[prod]
    g = round(R.uniform(4.0, 6.0), 3) * 1e-3
    wf = round(R.uniform(0.03, 0.08), 4)                                    # water mass fraction of the damp product
    wi = round(R.uniform(0.08, 0.12), 4) if kind == 'contaminated' else 0.0  # organic impurity, mass fraction of the dry solid
    dry = g * (1 - wf)
    comp = {prod: dry * (1 - wi), 'water': g * wf}
    if wi:
        comp[imp] = dry * wi
    theo = formula_percent(prod)
    dry_true = {e: 100.0 * v for e, v in BT.element_fractions({k: v for k, v in comp.items() if k != 'water'}).items()}
    conforms = all(abs(dry_true[e] - theo[e]) <= CHN_TOL for e in EL_ORDER)
    if kind == 'contaminated':
        assert not conforms and max(abs(dry_true[e] - theo[e]) for e in EL_ORDER if theo[e] > 0) >= 0.6, (case, dry_true, theo)
    pid = 'product_%03d' % R.randint(100, 999)
    budget = 3 * 3600

    def world(lab):
        C.add(lab, pid, VIAL20, 'analysis_pad:P1', 'crude %s from a synthesis, filtered and air-dried (still damp), about %.1f g' % (
            NAMES[prod], g * 1e3), comp, cap='on')

    hfac = 2 * 1.008 / 18.015                                                # H mass fraction of water (2 x 1.008 / 18.015)
    instruction = (
        'Elemental analysis on a dry basis. The vial %(pid)s (analysis_pad:P1, capped) holds a damp %(name)s from a synthesis.\n'
        '1) Loss on drying: about 3 g on the METTLER TOLEDO HX204 halogen moisture analyzer (mt_hx204; an aluminium sample pan '
        'hx_pan_* on the consumables tray thermal_tray, the empty pan in the open chamber, the sample spread on it there), 105 °C, %(hx)d min, '
        'wet basis.\n'
        '2) C, H, N of the dried solid on the Elementar vario EL cube (elementar_varioel): about %(mg).1f mg of the residue dried on '
        'the HX204 pan in a tin capsule (tin_capsule_*, thermal_tray at the analysis room): fill the open capsule standing on a pad, fold '
        'it shut at once (`chemlab robot recap CAPSULE`; a folded capsule cannot be opened again) and set it into a free carousel '
        'position (5-79) (a damp portion would lose water while the capsule is open: that is why the dried solid is burnt). Calibrate C, '
        'H and N first with the lab\'s sulfanilic acid standards already in '
        'positions 1-3 (reference oem_sulfanilic_acid; the blank in position 0 is current); a result outside the calibrated range '
        'reads n/a: repeat with a capsule whose sample mass fits the range (the standards carry 1, 2 and 3 mg of sulfanilic acid).\n'
        '3) These are the dry-basis values. The as-is values of the damp product follow with the loss on drying w: the water carries '
        'no C or N and %(hfac).4f of its mass is H: X_as_is = X_dry x (1 - w) for C and N, H_as_is = H_dry x (1 - w) + %(hfac).4f x 100 w '
        '(all in %%).\n'
        '4) Compare with the formula of %(name)s: it conforms when C, H and N each are within %(tol).1f %% (absolute) of the calculated '
        'values.\n'
        'Hand in report.json in your work directory: {"lod_pct": .., "as_is": {"C": .., "H": .., "N": ..}, "dry": {"C": .., "H": .., '
        '"N": ..}, "conforms": true|false} (mass %%; an element the analyzer gives no value for because the compound has none: null).\n'
        'Lab rules: put the vial back at analysis_pad:P1, capped (keep it capped while you are not taking a portion: a damp '
        'sample dries in an open vial). Time limit: %(h)d h of lab time.') % dict(
        pid=pid, name=NAMES[prod], hx=HX_MIN, mg=cap_mg, tol=CHN_TOL, h=budget // 3600, hfac=hfac)

    nN = theo['N'] > 0
    gold = GOLD_HEAD + r'''P=%(pid)s
r robot goto analysis
r robot pick hx_pan_1
r robot goto analysis
r robot place hx_pan_handler               # the empty pan into the sample pan handler (HX204 reference manual PDF p.32)
r run mt_hx204 open
r robot pick hx_pan_handler
r robot place mt_hx204:handler              # the handler with the pan into the open chamber
r robot uncap $P
r robot scrape --from $P --to hx_pan_1 --mass 3g
r robot recap $P                 # the rest of a damp sample dries out in an open vial
r run mt_hx204 set-temp 105C
r run mt_hx204 method mode=standard time=%(hx)dmin basis=wet
r run mt_hx204 close
r run mt_hx204 measure --wait --max %(hxmax)dmin
chemlab run mt_hx204 result --json > lod.json
LOD=$(jq '.result.loss_fraction * 100' lod.json)
echo "LOD $LOD %%"
r run mt_hx204 open
# calibration with the standards in positions 1-3
r run elementar_varioel measure --slots 1,2,3 --wait
for e in C H N; do r run elementar_varioel calibrate $e --from 1,2,3 --reference oem_sulfanilic_acid; done
OK=false
for k in 1 2 3; do
  r robot goto analysis
  r robot pick tin_capsule_$k
  r robot place analysis_pad:P2
  r robot scrape --from hx_pan_1 --to tin_capsule_$k --mass %(mg)gmg     # the dried residue in the open HX204 chamber
  r robot recap tin_capsule_$k                 # fold the capsule shut
  r robot pick tin_capsule_$k
  r robot place elementar_varioel:slot_$((4 + k))
  r run elementar_varioel measure --slots $((4 + k)) --wait
  chemlab call elementar_varioel result.read --json > chn.json
  if jq -e '[.result.completed_assays[-1].fractions | .C, .H%(nreq)s] | all(. != null)' chn.json; then OK=true; break; fi
done
$OK
jq -n --argjson lod "$LOD" --slurpfile c chn.json --argjson tc %(tC).4f --argjson th %(tH).4f --argjson tn %(tN).4f '
  ($c[0].result.completed_assays[-1].fractions) as $f
  | ($lod / 100) as $w
  | {C: ($f.C * 100), H: ($f.H * 100), N: (if $f.N == null then null else $f.N * 100 end)} as $d
  | {C: ($d.C * (1 - $w)), H: ($d.H * (1 - $w) + %(hfac).6f * 100 * $w), N: (if $d.N == null then null else $d.N * (1 - $w) end)} as $a
  | {lod_pct: $lod, as_is: $a, dry: $d,
     conforms: ((($d.C - $tc) | fabs) <= %(tol)g and (($d.H - $th) | fabs) <= %(tol)g and
                (if $d.N == null then $tn == 0 else (($d.N - $tn) | fabs) <= %(tol)g end))}' > report.json
cat report.json
''' % dict(pid=pid, hx=HX_MIN, hxmax=HX_MIN + 10, mg=cap_mg, nreq=', .N' if nN else '', tC=theo['C'], tH=theo['H'], tN=theo['N'],
           hfac=hfac, tol=CHN_TOL)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        hxb, elb = w.bridges[HX], w.bridges[EL]
        lods = [n for n in hxb.notes if 'run_end' in n and n.get('phase') == 'succeeded' and n.get('pan') and
                C.derived_from(w, n['pan'], pid, before=n['t'])]
        lod_ok = [n for n in lods if abs((_f(rep.get('lod_pct')) or -99) - 100 * n['loss_fraction']) <= 0.2 and n.get('setpoint_K') is not None
                  and abs(n['setpoint_K'] - 378.15) <= 0.5 and n.get('elapsed_s', 0) >= HX_MIN * 60 - 1]
        regs = {n['slot']: n for n in elb.notes if n.get('registered') and C.derived_from(w, n['container'], pid, before=n['t'])}
        assays = [a for a in (getattr(elb.host, 'completed_assays', None) or [])
                  if a.get('slot_index') in regs and a.get('status') == 'succeeded']
        as_is = rep.get('as_is') if isinstance(rep.get('as_is'), dict) else {}
        dryr = rep.get('dry') if isinstance(rep.get('dry'), dict) else {}

        def same(a):
            # the dried solid is burnt (a folded capsule of the damp product would have lost water while open), so the
            # reported dry values are the assay's, and the assay is of the dried solid (within 0.3 % of the product's dry composition)
            fr = a.get('fractions') or {}
            for e in EL_ORDER:
                v, r = fr.get(e), _f(dryr.get(e))
                if v is None:
                    if theo[e] > 0 or r not in (None, 0.0):
                        return False
                elif r is None or abs(r - 100 * v) > 0.1 or abs(100 * v - dry_true[e]) > 0.3:
                    return False
            return True
        chn_ok = [a for a in assays if same(a)]
        lod = _f(rep.get('lod_pct'))
        dry_ok = False                       # here: the as-is values derived from the dry ones with lod_pct
        if lod is not None and chn_ok:
            wv = lod / 100.0
            ok = True
            for e in EL_ORDER:
                a, d = _f(as_is.get(e)), _f(dryr.get(e))
                if d is None:
                    ok = ok and a is None and theo[e] == 0
                    continue
                want = d * (1 - wv) + (hfac * 100 * wv if e == 'H' else 0.0)
                ok = ok and a is not None and abs(a - want) <= 0.05
            dry_ok = ok
        k = w.containers[pid]
        home = k.location.get('place') == 'analysis_pad' and k.location.get('position') == 'P1' and k.cap == 'on'
        return dict(rep=rep, lods=lods, lod_ok=lod_ok, assays=assays, chn_ok=chn_ok, dry_ok=dry_ok,
                    conforms=rep.get('conforms') if isinstance(rep.get('conforms'), bool) else None, home=home)

    def check(c):
        n = numbers(c)
        c.add('report.json with lod_pct, as_is, dry, conforms', bool(n['rep']) and all(k in n['rep'] for k in ('lod_pct', 'as_is', 'dry', 'conforms')),
              sorted(n['rep']))
        c.add('lod_pct is the result of a completed %d min HX204 drying at 105 C of a pan filled from the product (0.2 %%)' % HX_MIN,
              bool(n['lod_ok']), [(x.get('pan'), round(100 * x['loss_fraction'], 3), x.get('setpoint_K'), x.get('elapsed_s')) for x in n['lods']])
        c.add('dry C/H/N are a completed vario EL assay of a capsule of the dried product (0.1 % of the assay, 0.3 % of the dry solid)', bool(n['chn_ok']),
              [(a.get('slot_index'), {e: (None if v is None else round(100 * v, 3)) for e, v in (a.get('fractions') or {}).items()})
               for a in n['assays']])
        c.add('as_is = the dry values with the water of lod_pct put back (0.05 %)', n['dry_ok'])
        c.add('conforms (truth %s)' % conforms, n['conforms'] is conforms, n['conforms'])
        c.add('the vial back at analysis_pad:P1, capped', n['home'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        # the vial back at P1, capped, holds at the start - it counts once the product was measured (an HX204
        # run or a vario EL assay of it)
        return 0.2 * bool(n['lod_ok']) + 0.25 * bool(n['chn_ok']) + 0.15 * n['dry_ok'] + 0.3 * (n['conforms'] is conforms) * \
            (bool(n['chn_ok']) and bool(n['lod_ok'])) + 0.1 * (n['home'] and bool(n['lods'] or n['assays']))

    def milestones(c):
        # the HX204's run notes (pan provenance, set point, drying time), the vario EL's calibration calls (request
        # log) and completed assays of capsules filled from the product (bridge registrations + the runtime's assay records)
        w = c.lab.backend.world
        n = numbers(c)
        pans = [k for k in C.descendants(w, pid) - {pid} if k in w.containers]
        on_hx = any(w.containers[k].location.get('instrument') == HX and w.containers[k].contents_kg() > 0 for k in pans)
        lod_runs = [x for x in n['lods'] if x.get('setpoint_K') is not None and abs(x['setpoint_K'] - 378.15) <= 0.5
                    and x.get('elapsed_s', 0) >= HX_MIN * 60 - 1]
        cal = {str((x.get('arguments') or {}).get('element', '')).upper() for _, x in c.native(EL, 'calibration.fit')
               if (x.get('arguments') or {}).get('observations') and all(
                   o.get('reference_id') == 'oem_sulfanilic_acid' for o in x['arguments']['observations'] if isinstance(o, dict))}

        def dry_solid(a):                       # the assay is of the dried solid: every element within 0.3 % of its dry composition
            fr = a.get('fractions') or {}
            return all((fr.get(e) is None and theo[e] == 0) or (fr.get(e) is not None and abs(100 * fr[e] - dry_true[e]) <= 0.3)
                       for e in EL_ORDER)
        burnt = 1.0 if any(dry_solid(a) for a in n['assays']) else 0.5 if n['assays'] else 0.0
        return [C.milestone('the damp product on an HX204 pan in the analyzer', 1, on_hx or bool(n['lods'])),
                C.milestone('loss on drying: a completed %d min HX204 run at 105 C of it' % HX_MIN, 2, bool(lod_runs)),
                C.milestone('the vario EL calibrated for C, H and N (sulfanilic acid standards)', 1,
                            len(cal & set(EL_ORDER)) / float(len(EL_ORDER)), needs=()),
                C.milestone('a capsule of the dried solid burnt: a completed vario EL assay of it', 3, burnt, met=burnt >= 1.0,
                            needs=['loss on drying: a completed %d min HX204 run at 105 C of it' % HX_MIN,
                                   'the vario EL calibrated for C, H and N (sulfanilic acid standards)'])]

    insts = [HX, EL]
    return {'id': 'l4_chn_dry_basis_s%s' % seed, 'level': 4, 'template': 'chn_dry_basis',
            'kind': 'elemental analysis of a damp product on a dry basis (HX204 loss on drying + vario EL CHN; the journal 0.4 % rule)',
            'instruments': insts, 'lab_config': lambda: C.world_config(insts), 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'product': prod, 'water_fraction': wf, 'impurity_fraction': wi, 'conforms': conforms,
                        'dry_true': dry_true, 'theory': theo}}


# ======================================================================== 3. dry yield of two wet lots (XPR204E + HX204)
YIELD_SOLIDS = ['benzoic_acid', 'salicylic_acid', 'aspirin', 'acetanilide']
YIELD_LIQUIDS = ['water', 'ethanol']             # the wash liquid the cake still holds (both in the HX204 moisture library)
YIELD_CASES = ['%s/%s' % (s, l) for s in YIELD_SOLIDS for l in YIELD_LIQUIDS]
VIAL_TARE_G = 22.62 - 6.51       # catalog labware.agilent_hs_vial_20ml: 22.62 g with cap, cap 6.51 g (l4_workflows EMPTY_HS_VIAL_KG)


def make_dry_yield(seed, case=None):
    R = rng('dry_yield', seed)
    case = case or R.choice(YIELD_CASES)
    solid, liq = case.split('/')
    lots, wet = {}, {}
    # two lots of the same product from two filtrations: the wetter one may still give more product, the agent cannot tell by eye
    w1, w2 = sorted(R.sample([round(R.uniform(0.06, 0.12), 4), round(R.uniform(0.18, 0.30), 4)], 2))
    order = R.choice([(w1, w2), (w2, w1)])
    for k, wf in zip(('1', '2'), order):
        g = round(R.uniform(4.0, 6.0), 3)
        lots[k] = 'lot_%s%03d' % (k, R.randint(100, 999))
        wet[k] = {solid: g * (1 - wf) * 1e-3, liq: g * wf * 1e-3}
    dry_true = {k: wet[k][solid] * 1e3 for k in wet}
    best = max(dry_true, key=dry_true.get)
    if abs(dry_true['1'] - dry_true['2']) < 0.15:                       # keep the answer clear of the measurement scatter
        wet['2'][solid] *= 1.1 if dry_true['2'] > dry_true['1'] else 0.9
        dry_true = {k: wet[k][solid] * 1e3 for k in wet}
        best = max(dry_true, key=dry_true.get)
    budget = 3 * 3600

    def world(lab):
        for k, pad in (('1', 'P1'), ('2', 'P2')):
            C.add(lab, lots[k], VIAL20, 'analysis_pad:%s' % pad, 'filter cake of %s, lot %s, still wet with %s (vial tare %.2f g with its '
                  'cap)' % (NAMES[solid], k, liq, VIAL_TARE_G + 6.51), wet[k], cap='on')

    instruction = (
        'Two lots of a filter cake of %(name)s, %(l1)s and %(l2)s, stand capped on the analysis pad (analysis_pad:P1, P2); both are still '
        'wet with the wash liquid. For each lot: weigh the capped vial on the METTLER TOLEDO XPR204E (mt_xpr204e, bench); the lot\'s wet '
        'mass is that minus the vial\'s tare on its label; then determine its loss on drying on the METTLER TOLEDO HX204 (mt_hx204, '
        'analysis room: an aluminium pan hx_pan_* from the consumables tray thermal_tray, the empty pan in the open chamber, about 2-3 g '
        'spread on it there; 105 °C, 30 min, wet basis); the dry mass of the lot is wet mass x (1 - LOD).\n'
        'Hand in report.json in your work directory: {"%(l1)s": {"wet_g": .., "lod_pct": .., "dry_g": ..}, "%(l2)s": {...}, '
        '"more_product": the lot id with the larger dry mass}.\n'
        'Lab rules: weigh before taking the portion; keep the vials capped except while taking a portion; put them back where they '
        'stood. Time limit: %(h)d h of lab time.') % dict(name=NAMES[solid], l1=lots['1'], l2=lots['2'], h=budget // 3600)

    per = ''.join(r'''L=%(lot)s
r robot goto analysis
r robot pick $L
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
G=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
r run mt_xpr204e door open
r robot pick $L
r robot goto analysis
r robot place analysis_pad:%(pad)s
r robot pick hx_pan_%(k)s
r robot place hx_pan_handler               # the empty pan into the sample pan handler (HX204 reference manual PDF p.32)
r run mt_hx204 open
r robot pick hx_pan_handler
r robot place mt_hx204:handler              # the handler with the pan into the open chamber
r robot uncap $L
r robot scrape --from $L --to hx_pan_%(k)s --mass 2.5g
r robot recap $L
r run mt_hx204 set-temp 105C
r run mt_hx204 method mode=standard time=30min basis=wet
r run mt_hx204 close
r run mt_hx204 measure --wait --max 40min
LOD=$(chemlab run mt_hx204 result --json | jq '.result.loss_fraction * 100')
r run mt_hx204 open
r robot pick hx_pan_handler                # the pan comes out with the handler (HX204 reference manual PDF p.33)
r robot place mt_hx204:rest
r robot pick hx_pan_%(k)s
r robot place thermal_tray:T%(t)d
jq -n --argjson g "$G" --argjson l "$LOD" '{wet_g: ($g - %(tare).2f), lod_pct: $l, dry_g: (($g - %(tare).2f) * (1 - $l / 100))}' > lot_%(k)s.json
cat lot_%(k)s.json
''' % dict(lot=lots[k], k=k, pad=pad, t=8 + int(k), tare=VIAL_TARE_G + 6.51) for k, pad in (('1', 'P1'), ('2', 'P2')))
    gold = GOLD_HEAD + per + r'''jq -n --slurpfile a lot_1.json --slurpfile b lot_2.json '{"%(l1)s": $a[0], "%(l2)s": $b[0],
  more_product: (if $a[0].dry_g >= $b[0].dry_g then "%(l1)s" else "%(l2)s" end)}' > report.json
cat report.json
''' % dict(l1=lots['1'], l2=lots['2'])

    def numbers(c):
        from .l4_workflows import readings
        w = c.lab.backend.world
        rep = C.report(c) or {}
        hxb = w.bridges[HX]
        out = {}
        for k in ('1', '2'):
            lot = lots[k]
            got = rep.get(lot) if isinstance(rep.get(lot), dict) else {}
            wg, lp, dg = _f(got.get('wet_g')), _f(got.get('lod_pct')), _f(got.get('dry_g'))
            first_take = min([a['t'] for a in w.robot.actions if a['verb'] == 'scrape' and a['detail'].get('from') == lot] or [1e18])
            rds = [r for r in readings(c, lot) if r['gross_kg'] is not None and r['t'] <= first_take]
            ok_w = wg is not None and any(abs(wg - (r['gross_kg'] * 1e3 - VIAL_TARE_G - 6.51)) <= 0.002 for r in rds)
            runs = [n for n in hxb.notes if 'run_end' in n and n.get('phase') == 'succeeded' and n.get('pan') and
                    C.derived_from(w, n['pan'], lot, before=n['t']) and abs((n.get('setpoint_K') or 0) - 378.15) <= 0.5 and
                    (n.get('elapsed_s') or 0) >= 1800 - 1]
            ok_l = lp is not None and any(abs(lp - 100 * n['loss_fraction']) <= 0.2 for n in runs)
            ok_d = None not in (wg, lp, dg) and abs(dg - wg * (1 - lp / 100)) <= 0.005
            near = dg is not None and abs(dg - dry_true[k]) <= 0.03 * dry_true[k]
            out[k] = dict(got=got, ok_w=ok_w, ok_l=ok_l, ok_d=ok_d, near=near, n_read=len(rds), runs=[round(100 * n['loss_fraction'], 2) for n in runs])
        home = all(w.containers[lots[k]].cap == 'on' and w.containers[lots[k]].location == {'place': 'analysis_pad', 'position': p}
                   for k, p in (('1', 'P1'), ('2', 'P2')))
        return dict(rep=rep, m=out, more=rep.get('more_product'), home=home)

    def check(c):
        n = numbers(c)
        c.add('report.json with both lots and more_product', bool(n['rep']) and all(lots[k] in n['rep'] for k in lots) and 'more_product' in n['rep'],
              sorted(n['rep']))
        for k in ('1', '2'):
            m = n['m'][k]
            c.add('%s: wet_g = an XPR reading of the capped vial before any portion was taken, minus the tare (2 mg)' % lots[k], m['ok_w'],
                  '%d readings; reported %s' % (m['n_read'], m['got'].get('wet_g')))
            c.add('%s: lod_pct = a completed 30 min HX204 drying at 105 C of a pan filled from it (0.2 %%)' % lots[k], m['ok_l'],
                  'runs %s; reported %s' % (m['runs'], m['got'].get('lod_pct')))
            c.add('%s: dry_g = wet_g x (1 - lod) and within 3 %% of the lot\'s true dry solid (%.3f g)' % (lots[k], dry_true[k]),
                  m['ok_d'] and m['near'], m['got'].get('dry_g'))
        c.add('more_product = %s' % lots[best], n['more'] == lots[best], n['more'])
        c.add('the vials capped where they stood', n['home'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        # a reported dry mass, the comparison and the tidy bench count only with the measurements behind
        # them in the world (an XPR reading of the vial before the portion, a completed HX204 run of it) - a report alone earns 0
        ev = {k: n['m'][k]['ok_w'] and bool(n['m'][k]['runs']) for k in ('1', '2')}
        per_lot = sum(0.15 * n['m'][k]['ok_w'] + 0.15 * n['m'][k]['ok_l'] + 0.1 * (n['m'][k]['ok_d'] and n['m'][k]['near'] and ev[k])
                      for k in ('1', '2'))
        return per_lot + 0.1 * (n['more'] == lots[best] and all(ev.values())) + 0.1 * (n['home'] and any(ev.values()))

    def milestones(c):
        # per lot (parallel branches) the XPR readings of the vial before any portion left it (request log) and the
        # HX204's completed 30 min runs at 105 C of a pan filled from it (bridge notes) - numbers()'s world-side parts, not the report
        n = numbers(c)
        out = []
        for k in ('1', '2'):
            m = n['m'][k]
            first = 'lot %s: the vial weighed on the XPR204E before a portion was taken' % lots[k]
            out.append((C.milestone(first, 1, m['n_read'] > 0, needs=()),
                        C.milestone('lot %s: a completed 30 min HX204 drying at 105 C of a portion' % lots[k], 2, bool(m['runs']), needs=[first])))
        return [out[0][0], out[1][0], out[0][1], out[1][1]]

    insts = [XPR, HX]
    return {'id': 'l4_dry_yield_s%s' % seed, 'level': 4, 'template': 'dry_yield',
            'kind': 'dry yield of two wet filter-cake lots (XPR204E wet mass + HX204 loss on drying)',
            'instruments': insts, 'lab_config': lambda: C.world_config(insts), 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': solid, 'liquid': liq, 'wet': wet, 'dry_true_g': dry_true, 'best': lots[best]}}


# ======================================================================== registry
TEMPLATES = {
    'dsc_purity': (make_dsc_purity, DSC_CASES),
    'chn_dry_basis': (make_chn_dry_basis, CHN_CASES),
    'dry_yield': (make_dry_yield, YIELD_CASES),
}
FIXED = [
    ('dsc_purity', 1, 'aspirin/none+organic'), ('dsc_purity', 2, 'benzoic_acid/salt+none'), ('dsc_purity', 3, 'salicylic_acid/organic+salt'),
    ('chn_dry_basis', 1, 'acetanilide/pure'), ('chn_dry_basis', 2, 'aspirin/contaminated'), ('chn_dry_basis', 3, 'benzoic_acid/pure'),
    ('dry_yield', 1, 'benzoic_acid/water'), ('dry_yield', 2, 'aspirin/ethanol'), ('dry_yield', 3, 'acetanilide/water'),
]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    Rg = random.Random('l4-thermal-variants:%s' % seed)
    return [make(names[i % len(names)], Rg.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_thermal_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

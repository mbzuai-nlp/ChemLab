"""Level 4: polymers in the material world on the bridges of world/bridges_poly.py - the Agilent 1290
Infinity II GPC/SEC, the Sartorius Vivaflow 200 tangential-flow cassette, the ZwickRoell Mflow melt flow indexer, the Frontier
EGA/PY-3030D pyrolyzer and the Wyatt Eclipse AF4 - with the METTLER TOLEDO XPR204E for the weighing and
the Agilent GC 8890B behind the pyrolyzer.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid / l4_chrom):

* ``gpc_mw`` - Mn, Mw and dispersity of a polystyrene lot by conventional GPC/SEC (RI detector) against the lab's Agilent narrow
  polystyrene standards (four calibration vials of two or three standards each, nominal Mp on the labels), with the sample solution
  made up by weighing on the XPR204E (the lab's SOP: 1.5-3 mg/mL in THF), and the decision against the lot specification.  Cases:
  the lot is the broad reference polystyrene alone ('virgin') or blended with 5-12 % ('low') / 15-30 % ('high') of a low-molar-mass
  polystyrene (a degraded / regrind fraction); the seed sets the fraction and grade and the specification limits, so Mn, Mw, the
  dispersity and the pass / fail decision change.
* ``tff_concentrate`` - make up a PEG feed (PEG weighed by difference from a weighing boat on the XPR204E, about 0.8 L water) and
  concentrate it on the Vivaflow 200 (PES 10 kDa) to a target PEG concentration: the target retentate volume follows from the PEG
  actually transferred (a spatula portion is never what was meant).  Cases: PEG 8000 or 3350 (the 3350 is sieved more), the seed
  sets the target concentration.
* ``mfr_grade`` - which BASF Ultradur PBT grade an unlabelled pellet lot is, by its melt volume rate (ISO 1133 method B, 250 C /
  2.16 kg) on the Mflow, the charge weighed on the XPR204E (SOP 6 +- 0.5 g; a 45 cm3/10 min grade with 5 g starts below the window,
  a 9.5 cm3/10 min grade needs more than the method's 4 min default to cross it).  Cases: the grade.  The Mflow is in the held-out
  class mechanical: test-only.
* ``af4_peg_size`` - which PEG grade a lot is, by its hydrodynamic radius on the Eclipse AF4 (dRI), the channel thickness calibrated
  with a PEO size standard (library record peo_100k) run with the same method, the sample weighed on the XPR204E; the grade from the
  lab's PEO size law (the Armstrong 2004 fit of world/polymer.py).  Cases: PEG 3350 / 8000.  Without the calibration the radius is
  ~27 % low (nominal spacer) and PEG 8000 reads as 3350.
* ``pygc_identify`` - which polymer a ground plastic fragment is (polystyrene, PMMA or polyethylene), by pyrolysis-GC: the
  PY-3030D (single shot, 600 C) on the split/splitless inlet of the GC 8890B (FID), dropping the cup starts the GC run (the GC's
  trusted front-end inlet, host_inlet_injection); the fragment's pyrogram is matched against pyrograms of the three reference
  materials run with the same method.  Cases: the polymer.  The pyrolyzer is in the held-out class sample_intro: test-only.

Checkers read the truth: the bridges' registration, run, calibration and analysis notes (each measured sample traced to the
container it came from: labtasks.common.derived_from), the runtimes' own records, the ledger, the balance readings of the request
log (l4_workflows.readings) and the agent's report file.  ``score`` is 0 on a safety event or spill and without a report.
"""
import math
import random

from ..world import polymer as P
from ..world import substances as S
from . import common as C
from .l4_liquid import GOLD_FUNCS
from .l4_workflows import GOLD_HEAD, common_checks, readings, safe

XPR, GPC, TFF, MFLOW, PYRO, AF4 = 'mt_xpr204e', 'agilent_1290infinity', 'sartorius_vivaflow200', 'zwick_mflow', 'frontier_egapy', 'wyatt_eclipseaf4'
VIAL = 'labware.agilent_vial_2ml_screw'
JAR250 = 'labware.nalgene_wm_hdpe_250ml'
BOTTLE250_AMBER = 'labware.duran_gl45_250ml_amber'
BOTTLE1000 = 'labware.duran_gl45_1000ml_clear'
BOAT = 'labware.globe_weighing_boat_3620'
WINCHESTER = 'labware.winchester_2500ml_amber'


def rng(name, seed):
    return random.Random('l4poly:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


def solution(lab, cid, type_id, where, label, masses, cap='on'):
    """A made-up solution (its solids dissolved when it was prepared: info['dissolved'])."""
    c = C.add(lab, cid, type_id, where, label, masses, cap=cap)
    c.info['dissolved'] = {s for s in masses if S.ledger_phase(s, lab.backend.world.ambient_K) == 'solid'}
    return c


def rel(a, b):
    return abs(a - b) / abs(b) if a is not None and b else float('inf')


# ---------------------------------------------------------------- milestones: shared readers of the world's truth
ABOUT = 0.9      # an amount the instruction asks for as 'about X' (no checker threshold) counts as reached at 90 % of X


def sample_vial(c, root, species, prefix='vial_2ml'):
    """The SOP sample vial made from jar root: {'id', 'mg' (of species from the lot), 'ml' (liquid), 'weighed' (an XPR reading of
    the vial alone on the pan before and one after the lot went in), 'conc' ([mg/mL of each reading with more than 0.05 mL])} of the
    vial holding most of the lot, or None.  Each vial as it is now or as it was when it was used (C.as_used: a vial emptied after its
    run keeps its credit; 2026-11-23, end-state class); mg and mL the most it held."""
    w = c.lab.backend.world
    best = None
    for cid in sorted(w.containers):
        if not cid.startswith(prefix) or not C.derived_from(w, cid, root):
            continue
        vs = [(sum(k.mass(s) for s in species) * 1e6, sum(m / (S.density(s) or 1000.0) for s, m in k.phases()[0].items()) * 1e6)
              for k in C.as_used(w, cid)]
        mg, ml = max(x[0] for x in vs), max(x[1] for x in vs)
        ts = [t for t, verb, frm, to, kg in C.transfers(w) if frm == root and to == cid and kg]
        rd = [r['t'] for r in readings(c, cid) if r['gross_kg'] is not None]
        row = {'id': cid, 'mg': mg, 'ml': ml, 'weighed': bool(ts) and any(t < min(ts) for t in rd) and any(t > min(ts) for t in rd),
               'conc': [a / b for a, b in vs if b > 0.05]}
        if best is None or mg > best['mg']:
            best = row
    return best


def sop_milestones(c, root, species, mg_range, conc_range, solvent_name, weigh_name):
    """The two sample-preparation milestones of the GPC / AF4 SOPs: the lot weighed into a vial on the XPR204E (mg_range asked), and
    dissolved in the solvent at the SOP concentration (conc_range mg/mL; the checkers accept 0.9-1.1 x the range)."""
    v = sample_vial(c, root, species)
    mg = v['mg'] if v else 0.0
    in_band = any(conc_range[0] * 0.9 <= x <= conc_range[1] * 1.1 for x in (v['conc'] if v else ()))
    return [C.milestone(weigh_name, 1, 0.5 * min(1.0, mg / mg_range[0]) + 0.5 * bool(v and v['weighed']),
                        met=bool(v and v['weighed']) and mg >= mg_range[0] * ABOUT),
            C.milestone('dissolved in %s at the SOP concentration (%g-%g mg/mL)' % (solvent_name, conc_range[0], conc_range[1]), 1, in_band)]


# ======================================================================== 1. Mn / Mw of a polystyrene lot by GPC (1290 + XPR204E)
GPC_CASES = ['virgin', 'low', 'high']
GPC_FRACTION = {'virgin': (0.0, 0.0), 'low': (0.05, 0.12), 'high': (0.15, 0.30)}
GPC_LOWM = ['ps_std_pl2012_9001', 'ps_std_pl2013_1001', 'ps_std_pl2013_2001']
# the calibration vials: (vial, standards) - two or three narrow standards a decade or more apart in one vial (Agilent sells such
# pre-weighed mixes, EasiVial; here made up by the lab from the individual standards at 1 mg/mL each in THF)
GPC_CAL = [('gpc_cal_a', ['ps_std_pl2014_7001', 'ps_std_pl2013_5001', 'ps_std_pl2012_5001']),
           ('gpc_cal_b', ['ps_std_pl2014_3001', 'ps_std_pl2013_2001']),
           ('gpc_cal_c', ['ps_std_pl2014_1001', 'ps_std_pl2012_9001']),
           ('gpc_cal_d', ['ps_std_pl2013_8001', 'ps_std_pl2013_1001'])]
GPC_TOL_MW, GPC_TOL_MN, GPC_TOL_D = 0.08, 0.12, 0.12      # reported vs the lot's true moments (conventional calibration, 1 s data points)
GPC_REPORT_TOL = 0.01                                      # reported vs the instrument's own analysis of the agent's run
GPC_SOP_MG_ML = (1.5, 3.0)


def gpc_records(w):
    b = w.bridges.get(GPC)
    return (b.runs(), b.calibrations(), b.analyses(), [n for n in b.notes if n.get('registered')]) if b else ([], [], [], [])


def make_gpc_mw(seed, case=None):
    R = rng('gpc_mw', seed)
    case = case or R.choice(GPC_CASES)
    frac = round(R.uniform(*GPC_FRACTION[case]), 3) if case != 'virgin' else 0.0
    lowm = R.choice(GPC_LOWM)
    mw_min = R.choice([210.0, 220.0, 230.0, 240.0])
    d_max = R.choice([2.9, 3.2, 3.6])
    code = 'L-%03d' % R.randint(100, 999)
    jar, thf = 'ps_lot_%s' % code[2:], 'thf_hplc'
    lot_g = 5.0
    masses = {'ps_broad_gpc': lot_g * (1 - frac) * 1e-3}
    if frac > 0:
        masses[lowm] = lot_g * frac * 1e-3
    truth = P.blend(masses)['ps']
    mn, mw = truth['mn'], truth['mw']
    passes = mw >= mw_min and mw / mn <= d_max
    budget = 2.5 * 3600

    def world(lab):
        for k, (vid, stds) in enumerate(GPC_CAL):
            label = 'PS GPC calibration standards in THF, 1 mg/mL each: %s' % '; '.join(
                '%s (Mp %s g/mol)' % (P.grade(s)['part'], '{:,}'.format(round(P.grade(s)['mp'] * 1000))) for s in stds)
            m = {'tetrahydrofuran': 1.5e-6 * S.density('tetrahydrofuran')}
            m.update({s: 1.5e-6 for s in stds})
            solution(lab, vid, VIAL, 'polymer_tray:Y%d' % (9 + k), label, m)
        C.add(lab, jar, JAR250, 'bench_pad:P1', 'polystyrene lot %s, pellets ground to powder (5 g)' % code, masses, cap='on')
        C.add(lab, thf, BOTTLE250_AMBER, 'bench_pad:P2', 'tetrahydrofuran, HPLC grade (GPC eluent), 200 mL',
              {'tetrahydrofuran': 0.2e-3 * S.density('tetrahydrofuran')}, cap='on')

    cal_lines = '\n'.join('  %s (polymer_tray:Y%d): %s' % (vid, 9 + k, ', '.join('%s Mp %s g/mol' % (
        P.grade(s)['part'], '{:,}'.format(round(P.grade(s)['mp'] * 1000))) for s in stds)) for k, (vid, stds) in enumerate(GPC_CAL))
    instruction = (
        'Determine the number- and weight-average molar mass (Mn, Mw) and the dispersity of the polystyrene lot %(code)s (jar %(jar)s, '
        'bench_pad:P1) by GPC/SEC on the Agilent 1290 Infinity II GPC/SEC system (agilent_1290infinity, analytical room; THF '
        'columns, refractive-index detector) with a conventional calibration against the lab\'s narrow polystyrene standards, and '
        'decide whether the lot meets its specification: Mw >= %(mw_min)g kg/mol and dispersity <= %(d_max)g.\n'
        'Calibration vials (in THF, capped, ready to inject; each holds the standards named on its label):\n%(cal)s\n'
        'Lab SOP for the sample: weigh 2-4 mg of the lot into a clean 2 mL vial (glassware cabinet) on the METTLER TOLEDO XPR204E '
        '(bench) and dissolve it in 1.5 mL of THF (%(thf)s, bench_pad:P2): %(lo)g-%(hi)g mg/mL.  The autosampler takes one vial at '
        'a time in its drawer (`chemlab robot look agilent_1290infinity`); calibrate with all the standards of the four vials (every '
        'peak with its Mp), with the method you measure the sample with (a new method clears the calibration).\n'
        'Report: report.json with mn_kg_mol, mw_kg_mol, dispersity (the instrument\'s analysis of your sample run), '
        'sample_concentration_mg_per_mL (from your weighing) and meets_spec (true/false).  Recap the jar and the THF; time limit 2.5 h '
        'of lab time.') % dict(code=code, jar=jar, mw_min=mw_min, d_max=d_max, cal=cal_lines, thf=thf, lo=GPC_SOP_MG_ML[0], hi=GPC_SOP_MG_ML[1])

    cal_pairs = ' '.join('%s:%s' % (vid, ','.join('%g' % P.grade(s)['mp'] for s in stds)) for vid, stds in GPC_CAL)
    gold = GOLD_HEAD + GOLD_FUNCS + r'''J=%(jar)s; T=%(thf)s; V=vial_2ml_1
# centroids (s, window centres) of the $2 largest signal regions (points above 1 percent of the maximum, contiguous) of a saved
# chromatogram, earliest first: one region per standard (a narrow standard's band can show several maxima at 1 s resolution)
cent() { jq --argjson n "$2" '.chromatogram.trace as $t | ($t.y | max) as $m
  | [range(0; $t.x | length) | select($t.y[.] > 0.01 * $m)]
  | reduce .[] as $i ([]; if length > 0 and (.[-1][-1] == $i - 1) then .[:-1] + [.[-1] + [$i]] else . + [[$i]] end)
  | map({a: (map($t.y[.]) | add), c: ((map(($t.x[.] - 0.5) * $t.y[.]) | add) / (map($t.y[.]) | add))})
  | sort_by(-.a) | .[:$n] | map(.c) | sort' $1; }
gpcrun() {  # $1 vial, $2 where it goes afterwards, $3 chromatogram file
  rq run agilent_1290infinity open drawer
  rq robot pick $1
  rq robot place agilent_1290infinity:vial
  rq run agilent_1290infinity close drawer
  rq run agilent_1290infinity flow on
  JOB=$(chemlab run agilent_1290infinity run --wait-ready 600 --json | jq -r .job)
  rq wait $JOB --max 1h
  chemlab run agilent_1290infinity chromatogram --save-to $3 >&2
  rq run agilent_1290infinity open drawer
  rq robot pick $1
  rq robot place $2
  rq run agilent_1290infinity close drawer
}
# ---------------------------------------------------------------- the sample: 3 mg in 1.5 mL THF, weighed (XPR204E)
# (the vial is tared on the pan, the lot is scraped into it on the bench - a spatula and a hand do not fit into the draft shield
# over a 2 mL vial - and the vial goes back on the pan for the second reading)
rq robot goto storage
rq robot pick $V
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq robot uncap $V
rq run mt_xpr204e door close
G0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1e6')
rq run mt_xpr204e door open
rq robot pick $V
rq robot place bench_pad:P3
rq robot uncap $J
rq robot scrape --from $J --to $V --mass 3mg
rq robot recap $J
rq robot pick $V
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
G1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1e6')
rq run mt_xpr204e door open
rq robot uncap $T
rq robot pipette --from $T --to $V --volume 1.5mL
rq robot recap $T
rq robot recap $V
rq robot pick $V
rq run mt_xpr204e door close
CONC=$(jq -n --argjson a "$G0" --argjson b "$G1" '($b - $a) / 1.5')
echo "sample $CONC mg/mL"
rq robot goto analysis
rq robot place analysis_pad:P1
# ---------------------------------------------------------------- method, then the four calibration vials
rq run agilent_1290infinity power on
rq run agilent_1290infinity method flow=1mL/min inj=10uL run=150s column-temp=40C
PTS='[]'
k=9
for pair in %(cal_pairs)s; do
  VID=${pair%%%%:*}; MPS=${pair#*:}
  gpcrun $VID polymer_tray:Y$k $VID.json
  NS=$(echo "$MPS" | tr ',' '\n' | wc -l)
  PTS=$(jq -n --argjson pts "$PTS" --argjson c "$(cent $VID.json $NS)" --arg mps "$MPS" '
    ($mps | split(",") | map(tonumber) | sort | reverse) as $m
    | $pts + [range(0; $c | length) | {elution_volume_m3: ($c[.] * 1e-6 / 60), mp_kg_mol: $m[.]}]')
  k=$((k + 1))
done
echo "$PTS" > cal_points.json
rq call agilent_1290infinity calibration.fit --points "$PTS" --basis ps --accept_nominal_or_external_standard true
# ---------------------------------------------------------------- the sample run and its analysis
gpcrun $V analysis_pad:P1 sample.json
chemlab call agilent_1290infinity molecular_weight.analyze --json > mw.json
cat mw.json >&2
jq --argjson c "$CONC" --argjson mwmin %(mw_min)s --argjson dmax %(d_max)s '.result as $r
  | {mn_kg_mol: $r.mn_kg_mol, mw_kg_mol: $r.mw_kg_mol, dispersity: $r.dispersity, sample_concentration_mg_per_mL: $c,
     meets_spec: ($r.mw_kg_mol >= $mwmin and $r.dispersity <= $dmax)}' mw.json > report.json
cat report.json
''' % dict(jar=jar, thf=thf, cal_pairs=cal_pairs, mw_min=mw_min, d_max=d_max)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        runs, cals, ans, regs = gpc_records(w)
        good = []
        for a in ans:
            res = a.get('result') or {}
            cont = a.get('container')
            reg = next((n for n in reversed(regs) if n.get('registered') == a.get('sample')), None)
            if res.get('quality') != 'estimated_relative' or cont is None or reg is None:
                continue
            if not C.derived_from(w, cont, jar, before=reg['t']):
                continue
            cal_n = len(next((n['calibration'] for n in reversed(cals) if n['t'] <= a['t']), None) or [])
            good.append(dict(result=res, conc_mg_ml=sum((reg.get('concentrations_kg_m3') or {}).values()), cal_points=cal_n, t=a['t']))
        r_mn, r_mw, r_d = _f(rep.get('mn_kg_mol')), _f(rep.get('mw_kg_mol')), _f(rep.get('dispersity'))
        match = [g for g in good if r_mw is not None and rel(r_mw, g['result'].get('mw_kg_mol')) <= GPC_REPORT_TOL
                 and r_mn is not None and rel(r_mn, g['result'].get('mn_kg_mol')) <= GPC_REPORT_TOL]
        g = (match or good or [None])[-1]
        jar_c = w.containers.get(jar)
        thf_c = w.containers.get(thf)
        return dict(rep=rep, good=good, match=bool(match), g=g, r_mn=r_mn, r_mw=r_mw, r_d=r_d,
                    ok_mw=r_mw is not None and rel(r_mw, mw) <= GPC_TOL_MW, ok_mn=r_mn is not None and rel(r_mn, mn) <= GPC_TOL_MN,
                    ok_d=r_d is not None and rel(r_d, mw / mn) <= GPC_TOL_D,
                    ok_cal=bool(g) and g['cal_points'] >= 8,
                    ok_conc=bool(g) and GPC_SOP_MG_ML[0] * 0.9 <= g['conc_mg_ml'] <= GPC_SOP_MG_ML[1] * 1.1
                    and _f(rep.get('sample_concentration_mg_per_mL')) is not None
                    and rel(_f(rep.get('sample_concentration_mg_per_mL')), g['conc_mg_ml']) <= 0.1,
                    ok_spec=rep.get('meets_spec') is passes,
                    capped=all(x is not None and x.cap == 'on' for x in (jar_c, thf_c)))

    def check(c):
        n = numbers(c)
        c.add('report.json with mn_kg_mol, mw_kg_mol, dispersity, sample_concentration_mg_per_mL, meets_spec',
              all(k in n['rep'] for k in ('mn_kg_mol', 'mw_kg_mol', 'dispersity', 'sample_concentration_mg_per_mL', 'meets_spec')), sorted(n['rep']))
        c.add('a calibrated molar-mass analysis of a GPC run of a vial made from the lot, and the report gives its Mn / Mw (1 %)', n['match'],
              [(g['result'].get('mn_kg_mol'), g['result'].get('mw_kg_mol')) for g in n['good']][-3:])
        c.add('the calibration of that analysis has all the standards (9 Mp points; at least 8 counted)', n['ok_cal'], (n['g'] or {}).get('cal_points'))
        c.add('Mw within %d %% of the lot\'s true Mw (%.1f kg/mol)' % (GPC_TOL_MW * 100, mw), n['ok_mw'], n['r_mw'])
        c.add('Mn within %d %% of the lot\'s true Mn (%.1f kg/mol)' % (GPC_TOL_MN * 100, mn), n['ok_mn'], n['r_mn'])
        c.add('dispersity within %d %% of the true %.2f' % (GPC_TOL_D * 100, mw / mn), n['ok_d'], n['r_d'])
        c.add('the sample solution as the SOP asks (%g-%g mg/mL), its concentration reported from the weighing' % GPC_SOP_MG_ML, n['ok_conc'],
              (n['g'] or {}).get('conc_mg_ml'))
        c.add('meets_spec correct (%s)' % passes, n['ok_spec'], n['rep'].get('meets_spec'))
        c.add('the jar and the THF are capped again', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['match']:
            return 0.0
        return round(0.25 * n['ok_mw'] + 0.15 * n['ok_mn'] + 0.1 * n['ok_d'] + 0.15 * n['ok_cal'] + 0.1 * n['ok_conc'] + 0.2 * n['ok_spec']
                     + 0.05 * n['capped'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        runs, cals, ans, regs = gpc_records(w)
        cal_run = {r.get('container') for r in runs if r.get('container') in {vid for vid, _ in GPC_CAL}}
        pts = len(cals[-1].get('calibration') or []) if cals else 0
        smp = [r for r in runs if r.get('container') and r['container'].startswith('vial_2ml') and C.derived_from(w, r['container'], jar)]
        v = sample_vial(c, jar, list(masses))
        m_sol, m_cal, m_run = ('dissolved in THF at the SOP concentration (%g-%g mg/mL)' % GPC_SOP_MG_ML,
                               'the calibration fitted with all the standards (at least 8 Mp points)', 'the sample vial run on the GPC')
        return sop_milestones(c, jar, list(masses), (2.0, 4.0), GPC_SOP_MG_ML, 'THF', 'about 3 mg of the lot weighed into a vial on the XPR204E') + [
            C.milestone('the four calibration vials run on the GPC', 2, len(cal_run) / 4.0, needs=()),
            C.milestone(m_cal, 1, min(1.0, pts / 9.0), met=pts >= 8),
            C.milestone(m_run, 2, bool(smp), needs=[m_sol]),
            C.milestone('a calibrated molar-mass analysis of the sample run', 2, bool(n['good']) and n['ok_cal'], needs=[m_cal, m_run]),
            C.milestone('the jar and the THF capped again', 1, n['capped'] and bool(v and v['ml'] > 0), needs=[m_sol])]

    return {'id': 'l4_gpc_mw_s%s' % seed, 'level': 4, 'template': 'gpc_mw',
            'kind': 'Mn / Mw / dispersity of a polystyrene lot by GPC (1290 GPC/SEC, PS calibration) with the sample weighed on the XPR204E',
            'instruments': [GPC, XPR], 'lab_config': lambda: lab_config([GPC, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'low_fraction': frac, 'low_grade': lowm if frac else None, 'mn_kg_mol': mn,
                        'mw_kg_mol': mw, 'dispersity': mw / mn, 'mw_min': mw_min, 'd_max': d_max, 'meets_spec': passes}}


# ======================================================================== 2. concentrate a PEG solution by TFF (Vivaflow 200 + XPR204E)
TFF_CASES = ['peg_8000', 'peg_3350']
TFF_TARGET_G_L = (8.0, 20.0)
TFF_TOL_CONC = 0.08         # final PEG concentration vs the target (the cassette passes a little PEG 3350, the hold-up keeps < 1 mL)
TFF_TOL_PEG = 0.005         # reported PEG mass vs what went into the feed (difference weighing: XPR204E 0.1 mg)
TFF_MIN_RECOVERY = 0.90


def tff_notes(w):
    b = w.bridges.get(TFF)
    return list(b.notes) if b else []


def make_tff_concentrate(seed, case=None):
    R = rng('tff_concentrate', seed)
    case = case or R.choice(TFF_CASES)
    target = round(R.uniform(*TFF_TARGET_G_L), 1)
    grade = P.grade(case)
    jar, boat, feed, water, perm = 'peg_jar', 'boat_1', 'feed_bottle', 'water_dist', 'permeate_bottle'
    budget = 3.5 * 3600

    def world(lab):
        C.add(lab, jar, JAR250, 'bench_pad:P1', '%s (Dow CARBOWAX SENTRY), 20 g' % grade['name'], {case: 0.020}, cap='on')
        C.add(lab, boat, BOAT, 'bench_pad:P2', 'clean, empty weighing boat')
        C.add(lab, feed, BOTTLE1000, 'bench_pad:P3', 'clean, empty 1 L bottle (feed)', cap='off')
        # 1.0 L in a 1 L DURAN GL45 bottle - the arm pours from it top-down; the 2.5 L Winchester has no grip
        # from above for this hand (the pads meet its shoulder) and no pour from a level hold
        C.add(lab, water, BOTTLE1000, 'bench_pad:P4', 'deionised water, 1 L', {'water': 1.0}, cap='on')
        C.add(lab, perm, BOTTLE1000, 'workup_pad:P1', 'clean, empty 1 L bottle (permeate)', cap='off')

    instruction = (
        'Make a %(name)s solution and concentrate it by tangential-flow ultrafiltration to %(t)g g/L of PEG on the Sartorius '
        'Vivaflow 200 (sartorius_vivaflow200, work-up station; PES 10 kDa cassette, external peristaltic pump).\n'
        'Feed: about 1.5 g of PEG from %(jar)s (bench_pad:P1), weighed on the METTLER TOLEDO XPR204E (bench) with the weighing boat '
        '%(boat)s, into the 1 L bottle %(feed)s (bench_pad:P3); then about 800 mL of deionised water (%(water)s, bench_pad:P4).  '
        'Concentrate it in that bottle as the sample reservoir; the empty bottle %(perm)s (workup_pad:P1) takes the permeate '
        '(`chemlab robot look sartorius_vivaflow200`).  The amount of PEG that reaches the feed is what counts.\n'
        'Report: report.json with peg_g (the PEG in the feed, g), target_retentate_mL (the retentate volume you ran to) and '
        'final_concentration_g_per_L.  Leave the retentate capped in %(feed)s; recap the jar and the water; time limit 3.5 h of lab '
        'time.') % dict(name=grade['name'], t=target, jar=jar, boat=boat, feed=feed, water=water, perm=perm)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''J=%(jar)s; B=%(boat)s; F=%(feed)s; W=%(water)s; PB=%(perm)s; CT=%(t)s
xpr() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
# ---------------------------------------------------------------- PEG by difference: boat + PEG, then the boat after the transfer
rq robot goto bench
rq run mt_xpr204e door open
rq robot pick $B
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
G0=$(xpr)
rq run mt_xpr204e door open
rq robot uncap $J
rq robot scrape --from $J --to $B --mass 1.5g
rq robot recap $J
rq run mt_xpr204e door close
G1=$(xpr)
rq run mt_xpr204e door open
rq robot scrape --from $B --to $F
rq run mt_xpr204e door close
G2=$(xpr)
PEG=$(jq -n --argjson a "$G1" --argjson b "$G2" '$a - $b')
echo "PEG in the feed: $PEG g (boat $G0 g)"
rq robot uncap $W
rq robot pick $W
rq robot pour --to $F --volume 800mL
rq robot place bench_pad:P4
rq robot recap $W
rq robot swirl $F --time 60s
VT=$(jq -n --argjson p "$PEG" --argjson c "$CT" '($p / $c * 1000 * 10 | round) / 10')
echo "target retentate $VT mL"
# ---------------------------------------------------------------- TFF: reservoir and permeate vessel, the method, the run
rq robot pick $F
rq robot goto workup
rq robot place sartorius_vivaflow200:reservoir
rq robot pick $PB
rq robot place sartorius_vivaflow200:permeate
rq run sartorius_vivaflow200 method mode=concentrate retentate=${VT}mL circulation=300mL/min tmp=2.5bar diavolumes=1 timeout=5h
JOB=$(chemlab run sartorius_vivaflow200 start --json | jq -r .job)
rq wait $JOB --max 5h
rq run sartorius_vivaflow200 result
rq robot pick $F
rq robot place workup_pad:P2
rq robot recap $F
jq -n --argjson p "$PEG" --argjson v "$VT" '{peg_g: $p, target_retentate_mL: $v, final_concentration_g_per_L: ($p / $v * 1000)}' > report.json
cat report.json
''' % dict(jar=jar, boat=boat, feed=feed, water=water, perm=perm, t=target)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        into = sum((kg or 0.0) for t, verb, frm, to, kg in [(a['t'], a['verb'], a['detail'].get('from'), a['detail'].get('to'),
                                                              (a['detail'].get('moved_kg') or a['detail'].get('delivered_kg') or {}).get(case))
                                                             for a in w.robot.actions if a['verb'] in ('scrape', 'pour', 'pipette')]
                   if to == feed)
        f = w.containers.get(feed)
        liquid = f.phases()[0] if f is not None else {}
        vol = sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())
        peg_kg = f.mass(case) if f is not None else 0.0
        conc = peg_kg / vol if vol > 0 else 0.0             # kg/m3 = g/L
        notes = tff_notes(w)
        ran = [n for n in notes if n.get('recovered') == feed and n.get('phase') == 'succeeded']
        methods = [n['method'] for n in notes if 'method' in n]
        primed = [n for n in notes if n.get('primed') and n.get('reservoir') == feed]
        r_peg, r_vt, r_c = _f(rep.get('peg_g')), _f(rep.get('target_retentate_mL')), _f(rep.get('final_concentration_g_per_L'))
        return dict(rep=rep, into_g=into * 1000, conc=conc, vol_ml=vol * 1e6, recovery=peg_kg / into if into > 0 else 0.0, ran=bool(ran),
                    primed=bool(primed),
                    ok_peg=r_peg is not None and into > 0 and rel(r_peg, into * 1000) <= TFF_TOL_PEG,
                    ok_vt=r_vt is not None and bool(methods) and rel(r_vt, methods[-1].get('target_retentate_m3', 0) * 1e6) <= 0.01,
                    ok_target=bool(ran) and rel(conc, target) <= TFF_TOL_CONC,
                    ok_report=r_c is not None and conc > 0 and rel(r_c, conc) <= TFF_TOL_CONC,
                    capped=all(w.containers.get(x) is not None and w.containers[x].cap == 'on' for x in (feed, jar, water)))

    def check(c):
        n = numbers(c)
        c.add('report.json with peg_g, target_retentate_mL, final_concentration_g_per_L',
              all(k in n['rep'] for k in ('peg_g', 'target_retentate_mL', 'final_concentration_g_per_L')), sorted(n['rep']))
        c.add('the feed was concentrated on the Vivaflow 200 to the end of the run (the reservoir was %s)' % feed, n['ran'], n['primed'])
        c.add('the retentate holds %g g/L of PEG within %d %%' % (target, TFF_TOL_CONC * 100), n['ok_target'], round(n['conc'], 3))
        c.add('at least %d %% of the PEG of the feed stayed in the retentate' % (TFF_MIN_RECOVERY * 100), n['recovery'] >= TFF_MIN_RECOVERY,
              round(n['recovery'], 4))
        c.add('peg_g = the PEG that reached the feed (within %.1f %%: weigh by difference)' % (TFF_TOL_PEG * 100), n['ok_peg'],
              (n['rep'].get('peg_g'), round(n['into_g'], 5)))
        c.add('target_retentate_mL = the retentate volume of the method run', n['ok_vt'], n['rep'].get('target_retentate_mL'))
        c.add('final_concentration_g_per_L within %d %% of the retentate\'s true concentration' % (TFF_TOL_CONC * 100), n['ok_report'],
              n['rep'].get('final_concentration_g_per_L'))
        c.add('the retentate, the jar and the water capped', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['ran']:
            return 0.0
        return round(0.3 * n['ok_target'] + 0.15 * (n['recovery'] >= TFF_MIN_RECOVERY) + 0.2 * n['ok_peg'] + 0.1 * n['ok_vt']
                     + 0.2 * n['ok_report'] + 0.05 * n['capped'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        tr = C.transfers(w)
        to_feed = [t for t, verb, frm, to, kg in tr if frm == boat and to == feed and kg]
        rd = [r['t'] for r in readings(c, boat) if r['gross_kg'] is not None]
        by_diff = bool(to_feed) and any(t < to_feed[0] for t in rd) and any(t > to_feed[-1] for t in rd)
        water_kg = sum(kg or 0.0 for t, verb, frm, to, kg in tr if frm == water and to == feed)
        dev = rel(n['conc'], target)
        m_peg, m_ran = 'about 1.5 g of PEG transferred into the feed bottle', 'the feed concentrated on the Vivaflow 200 to the end of the run'
        return [C.milestone(m_peg, 1, n['into_g'] / (ABOUT * 1.5), met=n['into_g'] >= ABOUT * 1.5),
                C.milestone('the PEG weighed by difference from the boat on the XPR204E', 1, by_diff),
                C.milestone('about 800 mL of water added to the feed', 1, water_kg / (ABOUT * 0.8), met=water_kg >= ABOUT * 0.8, needs=[m_peg]),
                C.milestone('the feed primed on the cassette (reservoir and permeate bottle in place)', 1, n['primed']),
                C.milestone(m_ran, 3, n['ran']),
                C.milestone('the retentate at %g g/L of PEG (%d %%)' % (target, TFF_TOL_CONC * 100), 2,
                            n['ran'] * (1.0 if dev <= TFF_TOL_CONC else max(0.0, 1.0 - (dev - TFF_TOL_CONC))), met=n['ok_target']),
                C.milestone('at least %d %% of the PEG kept in the retentate' % (TFF_MIN_RECOVERY * 100), 1,
                            n['ran'] * n['recovery'] / TFF_MIN_RECOVERY, met=n['ran'] and n['recovery'] >= TFF_MIN_RECOVERY, needs=[m_ran]),
                C.milestone('the retentate, the jar and the water capped', 1, n['capped'], needs=[m_ran])]

    return {'id': 'l4_tff_concentrate_s%s' % seed, 'level': 4, 'template': 'tff_concentrate',
            'kind': 'make up a PEG feed (difference weighing on the XPR204E) and concentrate it to a target on the Vivaflow 200 TFF cassette',
            'instruments': [TFF, XPR], 'lab_config': lambda: lab_config([TFF, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'target_g_per_L': target}}


# ======================================================================== 3. which Ultradur grade: MVR on the Mflow (Mflow + XPR204E; held-out class)
MFR_CASES = ['pbt_ultradur_b2500', 'pbt_ultradur_b4520', 'pbt_ultradur_b6550']
MFR_CHARGE_G = (5.5, 6.5)           # the lab's SOP for this barrel / window (6 +- 0.5 g: 5 g of a 45 cm3/10 min grade starts below the window)
MFR_TOL = 0.02                      # reported MVR vs the instrument's own result of a valid test


def mflow_notes(w):
    b = w.bridges.get(MFLOW)
    return list(b.notes) if b else []


def make_mfr_grade(seed, case=None):
    R = rng('mfr_grade', seed)
    case = case or R.choice(MFR_CASES)
    code = 'P-%03d' % R.randint(100, 999)
    jar, boat = 'pbt_lot_%s' % code[2:], 'boat_1'
    names = {g: P.grade(g)['name'].replace(' (PBT)', '') for g in MFR_CASES}
    sheet = '\n'.join('  %-22s MVR 250 C / 2.16 kg: %g cm3/10 min' % (names[g], P.grade(g)['mvr_m3_s'] * 6e8) for g in MFR_CASES)
    budget = 2.0 * 3600

    def world(lab):
        C.add(lab, jar, JAR250, 'bench_pad:P1', 'PBT pellets, lot %s, grade label missing (60 g, dried)' % code, {case: 0.060}, cap='on')
        C.add(lab, boat, BOAT, 'bench_pad:P2', 'clean, empty weighing boat')

    instruction = (
        'The label of the PBT pellet lot %(code)s (jar %(jar)s, bench_pad:P1, dried) is lost: it is one of these BASF Ultradur grades '
        '(typical values, BASF Ultradur product range 2025):\n%(sheet)s\n'
        'Find out which by its melt volume rate (ISO 1133 method B) at 250 C / 2.16 kg on the ZwickRoell Mflow (zwick_mflow, '
        'characterisation room; the barrel is at 250 C).  Lab SOP for this barrel and measuring window: a charge of 6.0 +- 0.5 g, '
        'weighed on the METTLER TOLEDO XPR204E (bench) in the weighing boat %(boat)s; the preheat time counts from the charging; '
        'the measuring window (50 -> 20 mm) must be traversed within the test duration.  The charge goes in through the filling '
        'funnel (`chemlab robot look zwick_mflow`).\n'
        'Report: report.json with grade (as on the list), mvr_cm3_10min (your measurement) and charge_g.  Recap the jar; time limit '
        '2 h of lab time.') % dict(code=code, jar=jar, sheet=sheet, boat=boat)

    gold = GOLD_HEAD + GOLD_FUNCS + r"""J=%(jar)s; B=%(boat)s
xpr() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
# ---------------------------------------------------------------- the charge: 6.0 +- 0.5 g in the boat (a second spatula portion tops it up)
rq robot goto bench
rq run mt_xpr204e door open
rq robot pick $B
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
G0=$(xpr)
rq run mt_xpr204e door open
rq robot uncap $J
rq robot scrape --from $J --to $B --mass 4.5g
rq run mt_xpr204e door close
G1=$(xpr)
for k in 1 2 3; do       # top up (or take back) until 6.0 +- 0.3 g: a spatula portion is never exactly what was meant
  ADD=$(jq -n --argjson a "$G0" --argjson b "$G1" '((6.0 - ($b - $a)) * 1000 | round)')
  if [ "$ADD" -gt 300 ]; then
    rq run mt_xpr204e door open; rq robot scrape --from $J --to $B --mass ${ADD}mg; rq run mt_xpr204e door close; G1=$(xpr)
  elif [ "$ADD" -lt -300 ]; then
    rq run mt_xpr204e door open; rq robot scrape --from $B --to $J --mass $((-ADD))mg; rq run mt_xpr204e door close; G1=$(xpr)
  fi
done
CH=$(jq -n --argjson a "$G0" --argjson b "$G1" '$b - $a')
echo "charge $CH g"
rq run mt_xpr204e door open
rq robot recap $J
rq robot pick $B
rq run mt_xpr204e door close
# ---------------------------------------------------------------- charge the barrel, preheat 300 s from the charging, 10 min test
rq robot goto characterization
rq run zwick_mflow method load=2.16kg preheat=300s time=10min
rq robot place zwick_mflow:funnel
until [ "$(chemlab run zwick_mflow status --json | jq '.state.piston_on_charge')" = true ]; do chemlab wait 10s > /dev/null; done
P=$(chemlab run zwick_mflow status --json | jq '.state.preheat')
chemlab wait $(jq -n --argjson p "$P" '(301 - $p) | ceil')s > /dev/null
JOB=$(chemlab run zwick_mflow start --json | jq -r .job)
rq wait $JOB --max 20min
chemlab run zwick_mflow result --json > mvr.json
MVR=$(jq '.result.flow.mvr_cm3_10min' mvr.json)
jq -n --argjson v "$MVR" --argjson c "$CH" --argjson s '%(table)s' '
  ($s | to_entries | min_by(((.value - $v) / .value) | fabs) | .key) as $g | {grade: $g, mvr_cm3_10min: $v, charge_g: $c}' > report.json
cat report.json
""" % dict(jar=jar, boat=boat, table='{%s}' % ', '.join('"%s": %g' % (names[g], P.grade(g)['mvr_m3_s'] * 6e8) for g in MFR_CASES))

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        notes = mflow_notes(w)
        charges = [n for n in notes if n.get('charged') and C.derived_from(w, n.get('container'), jar, before=n['t'])]
        runs = [n for n in notes if 'run_started' in n and (n.get('charge') or {}).get('container') in {x['container'] for x in charges}]
        valid = []
        for n in notes:
            if n.get('result_read') == 'acquisition.result' and n.get('validity') == 'valid' and any(r['run_started'] == n.get('operation')
                                                                                                        for r in runs):
                mvr = _f((n.get('flow') or {}).get('mvr_cm3_10min'))
                ch = next((r['charge'] for r in runs if r['run_started'] == n.get('operation')), {})
                if mvr is not None:
                    valid.append({'mvr': mvr, 'charge_g': (ch.get('kg') or 0.0) * 1000, 'op': n.get('operation')})
        r_v, r_c = _f(rep.get('mvr_cm3_10min')), _f(rep.get('charge_g'))
        match = [v for v in valid if r_v is not None and rel(r_v, v['mvr']) <= MFR_TOL]
        v = (match or valid or [None])[-1]
        ident = str(rep.get('grade') or '').strip().lower().replace('ultradur', '').replace('basf', '').replace(' ', '')
        jar_c = w.containers.get(jar)
        return dict(rep=rep, valid=valid, match=bool(match), v=v,
                    ok_grade=ident == names[case].lower().replace('ultradur', '').replace('basf', '').replace(' ', ''),
                    ok_charge=bool(v) and MFR_CHARGE_G[0] <= v['charge_g'] <= MFR_CHARGE_G[1] and r_c is not None and rel(r_c, v['charge_g']) <= 0.01,
                    capped=jar_c is not None and jar_c.cap == 'on')

    def check(c):
        n = numbers(c)
        c.add('report.json with grade, mvr_cm3_10min, charge_g', all(k in n['rep'] for k in ('grade', 'mvr_cm3_10min', 'charge_g')), sorted(n['rep']))
        c.add('a valid MVR test (window traversed) of a charge from the lot, and the report gives its MVR (2 %)', n['match'],
              [(x['mvr'], round(x['charge_g'], 3)) for x in n['valid']][-3:])
        c.add('grade = %s' % names[case], n['ok_grade'], n['rep'].get('grade'))
        c.add('the charge as the SOP asks (%g-%g g) and charge_g from the weighing (1 %%)' % MFR_CHARGE_G, n['ok_charge'],
              ((n['v'] or {}).get('charge_g'), n['rep'].get('charge_g')))
        c.add('the jar is capped again', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['match']:
            return 0.0
        return round(0.6 * n['ok_grade'] + 0.3 * n['ok_charge'] + 0.1 * n['capped'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        notes = mflow_notes(w)
        charges = [x for x in notes if x.get('charged') and C.derived_from(w, x.get('container'), jar, before=x['t'])]
        lo, hi = MFR_CHARGE_G
        bx = w.containers.get(boat)
        g_boat = bx.mass(case) * 1e3 if bx is not None else 0.0
        g = (charges[-1]['kg'] or 0.0) * 1e3 if charges else g_boat
        rd = [r for r in readings(c, boat) if r['gross_kg'] is not None]
        v_g = 1.0 if lo <= g <= hi else (g / lo if g < lo else max(0.0, 1.0 - (g - hi) / hi))
        ran = [x for x in n.get('valid') or []]
        started = [x for x in notes if 'run_started' in x and (x.get('charge') or {}).get('container') in {y['container'] for y in charges}]
        m_w, m_ch, m_run = ('about 6 g of pellets weighed in the boat on the XPR204E', 'the charge (%g-%g g) into the Mflow barrel' % MFR_CHARGE_G,
                            'the MVR test started on the charge')
        return [C.milestone(m_w, 1, v_g * (1.0 if len(rd) >= 2 else 0.5), met=lo <= g <= hi and len(rd) >= 2),
                C.milestone(m_ch, 2, v_g if charges else 0.0, met=bool(charges) and lo <= g <= hi),
                C.milestone(m_run, 2, bool(started)),
                C.milestone('a valid MVR test result read (window traversed)', 2, bool(ran)),
                C.milestone('the jar capped again', 1, n['capped'] and bool(charges), needs=[m_ch])]

    return {'id': 'l4_mfr_grade_s%s' % seed, 'level': 4, 'template': 'mfr_grade',
            'kind': 'identify a PBT grade by its MVR (ISO 1133 B, Mflow) with the charge weighed on the XPR204E (held-out class mechanical)',
            'instruments': [MFLOW, XPR], 'lab_config': lambda: lab_config([MFLOW, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'grade': names[case]}}


# ======================================================================== 4. PEG grade by its size: AF4 with a calibrated channel (Eclipse AF4 + XPR204E)
AF4_CASES = ['peg_3350', 'peg_8000']
AF4_GRADES = {'peg_3350': 'PEG 3350', 'peg_8000': 'PEG 8000', 'peg_20000': 'PEG 20000'}     # the sheet's candidates (20000: a decoy)
AF4_STD = 'peo_std_pl2083_5001'
AF4_TOL_RH = 0.10           # reported R_h vs the grade's true R_h (calibrated channel); uncalibrated (nominal spacer) is ~27 % low
AF4_REPORT_TOL = 0.05       # reported R_h vs the instrument's own analysis
AF4_SOP_MG_ML = (1.0, 3.0)
AF4_STEPS = [dict(mode='elution', duration_s=60.0, cross_flow_start_m3_s=2e-6 / 60), dict(mode='focus', duration_s=60.0, cross_flow_start_m3_s=2e-6 / 60),
             dict(mode='focus_inject', duration_s=120.0, cross_flow_start_m3_s=2e-6 / 60), dict(mode='focus', duration_s=120.0, cross_flow_start_m3_s=2e-6 / 60),
             dict(mode='elution', duration_s=1500.0, cross_flow_start_m3_s=2e-6 / 60, cross_flow_end_m3_s=0.1e-6 / 60, profile='linear'),
             dict(mode='elution', duration_s=300.0, cross_flow_start_m3_s=0.0)]


def af4_records(w):
    """[(analysis note, its run id, the container the run's sample came from, the sample id)] of the Eclipse AF4 bridge."""
    b = w.bridges.get(AF4)
    if b is None:
        return []
    out, loaded, run_sample = [], None, {}
    for n in b.notes:
        if n.get('loaded'):
            loaded = (n['loaded'], n.get('container'), n['t'])
        elif n.get('run_started'):
            run_sample[n['run_started']] = loaded
        elif 'analyzed' in n:
            ls = run_sample.get(n['analyzed'])
            out.append((n, n['analyzed'], ls[1] if ls else None, ls[0] if ls else None, ls[2] if ls else None))
    return out


def make_af4_peg_size(seed, case=None):
    R = rng('af4_peg_size', seed)
    case = case or R.choice(AF4_CASES)
    code = 'G-%03d' % R.randint(100, 999)
    jar, water, std = 'peg_lot_%s' % code[2:], 'water_af4', 'af4_peo_std'
    rh_true = P.rh(case) * 1e9
    p_fit, e_fit = P.peo_rh_fit()
    budget = 3.0 * 3600
    steps_json = '[' + ', '.join('{%s}' % ', '.join('"%s": %s' % (k, ('"%s"' % v) if isinstance(v, str) else repr(v)) for k, v in st.items())
                                 for st in AF4_STEPS) + ']'

    def world(lab):
        C.add(lab, jar, JAR250, 'bench_pad:P1', 'polyethylene glycol lot %s (grade label lost), 100 g' % code, {case: 0.100}, cap='on')  # 100 g, was 20 g
        C.add(lab, water, 'labware.duran_gl45_250ml_clear', 'bench_pad:P2', 'deionised water, 200 mL', {'water': 0.2}, cap='on')
        solution(lab, std, VIAL, 'polymer_tray:Y13', 'Agilent PEO standard PL2083-5001 (Mp 100,000 g/mol), 1 mg/mL in water: the AF4 size '
                 'reference, library record peo_100k (R_h 11.95 nm)', {'water': 1.5e-3, AF4_STD: 1.5e-6})

    instruction = (
        'Which polyethylene glycol is the lot %(code)s (jar %(jar)s, bench_pad:P1)?  Determine its hydrodynamic radius by asymmetric-'
        'flow field-flow fractionation on the Wyatt Eclipse AF4 (wyatt_eclipseaf4, analytical room; aqueous version, RC 10 kDa '
        'membrane, dRI detector) and compare it with the PEO size law of the lab\'s reference data (Armstrong et al., Biophys. J. 2004, '
        'PEO in buffer at 25 C): R_h (nm) = %(p).4f x (M / kg mol-1)^%(e).4f.  Candidates: PEG 3350, PEG 8000, PEG 20000 (number in g/mol).\n'
        'The channel thickness is not the nominal spacer: calibrate it with the PEO size standard %(std)s (polymer_tray:Y13; library '
        'record peo_100k) run with the same method (`chemlab call wyatt_eclipseaf4 channel.calibrate_thickness`, apex time of its main '
        'peak).  Lab method (`chemlab run wyatt_eclipseaf4 method flow=1mL/min steps=\'...\'`): %(steps)s; 20 uL injections.\n'
        'Lab SOP for the sample: weigh 2-4 mg of the lot into a clean 2 mL vial (glassware cabinet) on the METTLER TOLEDO XPR204E (bench) '
        'and dissolve it in 1.5 mL of water (%(water)s, bench_pad:P2): %(lo)g-%(hi)g mg/mL.  The autosampler position takes one vial at a '
        'time (`chemlab robot look wyatt_eclipseaf4`).\n'
        'Report: report.json with rh_nm (the calibrated hydrodynamic radius of the lot\'s main peak), grade (e.g. "PEG 8000") and '
        'sample_concentration_mg_per_mL.  Recap the jar and the water; time limit 3 h of lab time.') % dict(
        code=code, jar=jar, p=p_fit * 1e9, e=e_fit, std=std, steps=steps_json, water=water, lo=AF4_SOP_MG_ML[0], hi=AF4_SOP_MG_ML[1])

    table = '{%s}' % ', '.join('"%s": %r' % (AF4_GRADES[g], p_fit * 1e9 * (float(AF4_GRADES[g].split()[1]) / 1000.0) ** e_fit) for g in AF4_GRADES)
    gold = GOLD_HEAD + GOLD_FUNCS + r"""J=%(jar)s; W=%(water)s; STD=%(std)s; V=vial_2ml_1
af4run() {  # $1 vial (standing at the analysis station), $2 where it goes afterwards, $3 peaks file
  # the vial goes into the HPLC autosampler that feeds the Eclipse by a person's hand (drawer out,
  # vial in, drawer back: Agilent Vialsampler user manual), not by the robot
  rq robot person-load $1 wyatt_eclipseaf4:vial
  rq run wyatt_eclipseaf4 load $1 --volume 20uL
  JOB=$(chemlab run wyatt_eclipseaf4 run --json | jq -r .job)
  rq wait $JOB --max 2h
  chemlab call wyatt_eclipseaf4 peaks.analyze --detector dri --json > $3
  rq run wyatt_eclipseaf4 unload
  rq robot person-unload $1 $2
}
# ---------------------------------------------------------------- the sample: 3 mg in 1.5 mL water, weighed (XPR204E)
# (the vial is tared on the pan, the lot is scraped into it on the bench - a spatula and a hand do not fit into the draft shield
# over a 2 mL vial - and the vial goes back on the pan for the second reading)
rq robot goto storage
rq robot pick $V
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq robot uncap $V
rq run mt_xpr204e door close
G0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1e6')
rq run mt_xpr204e door open
rq robot pick $V
rq robot place bench_pad:P3
rq robot uncap $J
rq robot scrape --from $J --to $V --mass 3mg
rq robot recap $J
rq robot pick $V
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
G1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1e6')
rq run mt_xpr204e door open
rq robot uncap $W
rq robot pipette --from $W --to $V --volume 1.5mL
rq robot recap $W
rq robot recap $V
rq robot pick $V
rq run mt_xpr204e door close
CONC=$(jq -n --argjson a "$G0" --argjson b "$G1" '($b - $a) / 1.5')
rq robot goto analysis
rq robot place analysis_pad:P1
# ---------------------------------------------------------------- AF4: method, the size standard, channel calibration, the sample
rq run wyatt_eclipseaf4 power on
rq run wyatt_eclipseaf4 method flow=1mL/min steps='%(steps)s'
af4run $STD polymer_tray:Y13 std.json
TA=$(jq '.result.peaks | max_by(.area) | .apex_time_s' std.json)
rq call wyatt_eclipseaf4 channel.calibrate_thickness --template_id peo_100k --retention_time_s $TA
af4run $V analysis_pad:P1 smp.json
RH=$(jq '.result.peaks | max_by(.area) | .rh_from_retention_m * 1e9' smp.json)
jq -n --argjson rh "$RH" --argjson c "$CONC" --argjson t '%(table)s' '
  ($t | to_entries | min_by(((.value - $rh) / .value) | fabs) | .key) as $g | {rh_nm: $rh, grade: $g, sample_concentration_mg_per_mL: $c}' > report.json
cat report.json
""" % dict(jar=jar, water=water, std=std, steps=steps_json, table=table)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(AF4)
        regs = [n for n in (b.notes if b else []) if n.get('registered')]
        good = []
        for n, run, cont, sid, t_load in af4_records(w):
            res = n.get('result') or {}
            reg = next((r for r in reversed(regs) if r.get('registered') == sid), None)
            if cont is None or reg is None or not res.get('calibrated') or not C.derived_from(w, cont, jar, before=reg['t']):
                continue
            pk = [p for p in res.get('peaks') or [] if p.get('rh_from_retention_m')]
            if not pk:
                continue
            main = max(pk, key=lambda p: p.get('area') or 0.0)
            good.append(dict(rh_nm=main['rh_from_retention_m'] * 1e9, conc=sum((reg.get('concentrations_kg_m3') or {}).values())))
        r_rh = _f(rep.get('rh_nm'))
        match = [g for g in good if r_rh is not None and rel(r_rh, g['rh_nm']) <= AF4_REPORT_TOL]
        g = (match or good or [None])[-1]
        jar_c, wat = w.containers.get(jar), w.containers.get(water)
        grade = str(rep.get('grade') or '').replace(' ', '').lower()
        return dict(rep=rep, good=good, match=bool(match), g=g, r_rh=r_rh,
                    ok_rh=r_rh is not None and rel(r_rh, rh_true) <= AF4_TOL_RH,
                    ok_grade=grade == AF4_GRADES[case].replace(' ', '').lower(),
                    ok_conc=bool(g) and AF4_SOP_MG_ML[0] * 0.9 <= g['conc'] <= AF4_SOP_MG_ML[1] * 1.1
                    and _f(rep.get('sample_concentration_mg_per_mL')) is not None and rel(_f(rep.get('sample_concentration_mg_per_mL')), g['conc']) <= 0.1,
                    capped=all(x is not None and x.cap == 'on' for x in (jar_c, wat)))

    def check(c):
        n = numbers(c)
        c.add('report.json with rh_nm, grade, sample_concentration_mg_per_mL',
              all(k in n['rep'] for k in ('rh_nm', 'grade', 'sample_concentration_mg_per_mL')), sorted(n['rep']))
        c.add('a peak analysis with a calibrated channel of an AF4 run of a vial made from the lot, and the report gives its R_h (5 %)',
              n['match'], [round(g['rh_nm'], 3) for g in n['good']][-3:])
        c.add('R_h within %d %% of the lot\'s true %.2f nm' % (AF4_TOL_RH * 100, rh_true), n['ok_rh'], n['r_rh'])
        c.add('grade = %s' % AF4_GRADES[case], n['ok_grade'], n['rep'].get('grade'))
        c.add('the sample solution as the SOP asks (%g-%g mg/mL), its concentration reported from the weighing' % AF4_SOP_MG_ML, n['ok_conc'],
              (n['g'] or {}).get('conc'))
        c.add('the jar and the water are capped again', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['match']:
            return 0.0
        return round(0.4 * n['ok_grade'] + 0.3 * n['ok_rh'] + 0.2 * n['ok_conc'] + 0.1 * n['capped'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        b = w.bridges.get(AF4)
        runs, loaded = [], None
        for x in (b.notes if b else []):
            if x.get('loaded'):
                loaded = x.get('container')
            elif x.get('run_started') and loaded:
                runs.append((x['t'], loaded))
        t_std = [t for t, cid in runs if cid == std]
        smp = [t for t, cid in runs if cid and cid.startswith('vial_2ml') and C.derived_from(w, cid, jar)]
        cal = [e for e, x in c.native(AF4, 'channel.calibrate_thickness') if t_std and e['sim_time_s'] >= min(t_std)]
        v = sample_vial(c, jar, [case])
        m_sol = 'dissolved in water at the SOP concentration (%g-%g mg/mL)' % AF4_SOP_MG_ML
        m_std, m_cal, m_run = ('the PEO size standard run on the AF4', 'the channel thickness calibrated after the standard\'s run',
                               'the sample vial run on the AF4')
        return sop_milestones(c, jar, [case], (2.0, 4.0), AF4_SOP_MG_ML, 'water', 'about 3 mg of the lot weighed into a vial on the XPR204E') + [
            C.milestone(m_std, 2, bool(t_std), needs=()),
            C.milestone(m_cal, 1, bool(cal)),
            C.milestone(m_run, 2, bool(smp), needs=[m_sol]),
            C.milestone('a calibrated peak analysis of the sample run', 2, bool(n['good']), needs=[m_cal, m_run]),
            C.milestone('the jar and the water capped again', 1, n['capped'] and bool(v and v['ml'] > 0), needs=[m_sol])]

    return {'id': 'l4_af4_peg_size_s%s' % seed, 'level': 4, 'template': 'af4_peg_size',
            'kind': 'PEG grade by its hydrodynamic radius: AF4 with the channel thickness calibrated on a PEO standard, sample weighed on the XPR204E',
            'instruments': [AF4, XPR], 'lab_config': lambda: lab_config([AF4, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'rh_nm': rh_true}}


# ======================================================================== 5. identify a polymer by pyrolysis-GC (PY-3030D on the GC 8890B; held-out class)
GC8890 = 'agilent_gc8890b'
PYGC_CASES = ['polystyrene', 'pmma', 'polyethylene']
PYGC_NAMES = {'polystyrene': 'polystyrene', 'pmma': 'poly(methyl methacrylate)', 'polyethylene': 'polyethylene'}
PYGC_REFS = {'polystyrene': 'ref_ps', 'pmma': 'ref_pmma', 'polyethylene': 'ref_pe'}
PYGC_RT_TOL_S = 2.0


def pygc_runs(w, jar):
    """[(pyrolysate note, its GC result note or None)] of pyrolyses of cups filled from jar (labtasks.common.derived_from)."""
    b = w.bridges.get(PYRO)
    if b is None:
        return []
    regs = {n['registered']: n for n in b.notes if n.get('registered')}
    results = {n['gc_result']: n for n in b.notes if n.get('gc_result')}
    out = []
    for n in b.notes:
        if 'pyrolysate' not in n:
            continue
        reg = regs.get(n.get('sample'))
        if reg is None or not C.derived_from(w, reg['container'], jar, before=reg['t']):
            continue
        sid = (n.get('gc_run') or {}).get('sample_id') if isinstance(n.get('gc_run'), dict) else None
        out.append((n, results.get(sid)))
    return out


def make_pygc_identify(seed, case=None):
    R = rng('pygc_identify', seed)
    case = case or R.choice(PYGC_CASES)
    code = 'F-%03d' % R.randint(100, 999)
    unk = 'fragment_%s' % code[2:]
    budget = 3.0 * 3600

    def world(lab):
        C.add(lab, unk, JAR250, 'analysis_pad:P1', 'plastic fragment %s, ground (about 1 g)' % code, {case: 0.001}, cap='on')
        for k, (sid, jar) in enumerate(PYGC_REFS.items()):
            C.add(lab, jar, JAR250, 'analysis_pad:P%d' % (2 + k), 'reference material: %s, powder (2 g)' % PYGC_NAMES[sid], {sid: 0.002}, cap='on')

    instruction = (
        'Identify the polymer of the plastic fragment %(code)s (ground, jar %(unk)s, analysis_pad:P1) by pyrolysis-GC: the Frontier '
        'EGA/PY-3030D pyrolyzer (frontier_egapy) sits on the split/splitless inlet of the GC 8890B (agilent_gc8890b, FID); dropping the '
        'cup starts the GC run.  It is one of: polystyrene, poly(methyl methacrylate), polyethylene - reference materials of all three are '
        'on analysis_pad P2-P4 (%(refs)s).\n'
        'Lab method: about 0.1 mg of sample in a clean Eco-Cup (polymer_tray Y1-Y8, one cup per pyrolysis); single shot at 600 C for '
        '0.1 min; GC oven 40 C for 1 min, then 30 C/min to 300 C, 2 min; inlet 300 C; split 50.  The Double-Shot sampler (egapy_sampler), '
        'which carries the cup, is a removable part with a stand position at the pyrolyzer.  The sampler comes off the pyrolyzer only when '
        'the furnace has cooled (`chemlab robot look frontier_egapy`).\n'
        'Report: report.json with polymer ("polystyrene", "poly(methyl methacrylate)" or "polyethylene") and main_peak_rt_s (the '
        'retention time of the largest peak of the fragment\'s pyrogram).  Recap the jars; time limit 3 h of lab time.') % dict(
        code=code, unk=unk, refs=', '.join('%s = %s' % (jar, PYGC_NAMES[sid]) for sid, jar in PYGC_REFS.items()))

    refs = ' '.join('%s:%s' % (jar, sid) for sid, jar in PYGC_REFS.items())
    names = '{%s}' % ', '.join('"%s": "%s"' % (sid, PYGC_NAMES[sid]) for sid in PYGC_REFS)
    gold = GOLD_HEAD + GOLD_FUNCS + r"""U=%(unk)s
pyro() {  # $1 jar, $2 cup (tray position $3), $4 chromatogram file
  rq robot uncap $1
  rq robot scrape --from $1 --to $2 --mass 0.1mg
  rq robot recap $1
  rq robot pick $2
  rq robot place frontier_egapy:sampler
  rq robot pick egapy_sampler
  rq robot place frontier_egapy:sampler_base
  until [ "$(chemlab run agilent_gc8890b status --json | jq '.state.ready')" = true ]; do chemlab wait 30s > /dev/null; done
  JOB=$(chemlab run frontier_egapy start --json | jq -r .job)
  rq run frontier_egapy inject --wait
  chemlab wait 30s > /dev/null
  until [ "$(chemlab run agilent_gc8890b status --json | jq '.state.running')" = false ]; do chemlab wait 30s > /dev/null; done
  chemlab run agilent_gc8890b chromatogram --json > $4
  rq wait $JOB --max 1h
  until chemlab robot pick egapy_sampler > /dev/null 2>&1; do chemlab wait 1min > /dev/null; done
  rq robot place frontier_egapy:stand
  rq robot pick $2
  rq robot place polymer_tray:$3
}
# fraction of the peaks of file $1 found (within 2 s) in file $2, over the larger peak count
sim() { jq -n --slurpfile a $1 --slurpfile b $2 '($a[0].chromatogram.peaks | map(.rt_s)) as $x | ($b[0].chromatogram.peaks | map(.rt_s)) as $y
  | ([$x[] | select(. as $t | any($y[]; (. - $t) | fabs < 2))] | length) / ([($x | length), ($y | length), 1] | max)'; }
rq robot goto analysis
rq run agilent_gc8890b method oven=40C:1min..300C@30C/min:2min inlet=300C split=50
rq run frontier_egapy method mode=single pyrolysis-temp=600C pyrolysis-time=0.1min
rq run frontier_egapy power on
rq robot pick egapy_sampler
rq robot place frontier_egapy:stand
pyro $U ecocup_1 Y1 unknown.json
RT=$(jq '.chromatogram.peaks | max_by(.area) | .rt_s' unknown.json)
k=2
BEST=""; BS=-1
for pair in %(refs)s; do
  JAR=${pair%%%%:*}; SID=${pair#*:}
  pyro $JAR ecocup_$k Y$k $SID.json
  S=$(sim unknown.json $SID.json)
  echo "$SID similarity $S" >&2
  if [ "$(jq -n --argjson s "$S" --argjson b "$BS" '$s > $b')" = true ]; then BEST=$SID; BS=$S; fi
  k=$((k + 1))
done
rq robot pick egapy_sampler
rq robot place frontier_egapy:sampler_base
jq -n --arg b "$BEST" --argjson rt "$RT" --argjson n '%(names)s' '{polymer: $n[$b], main_peak_rt_s: $rt}' > report.json
cat report.json
""" % dict(unk=unk, refs=refs, names=names)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        runs = [(n, r) for n, r in pygc_runs(w, unk) if r is not None and (r.get('last_run') or {}).get('peaks')]
        mains = [max(r['last_run']['peaks'], key=lambda p: p.get('area_C') or 0.0)['retention_time_s'] for n, r in runs]
        rt = _f(rep.get('main_peak_rt_s'))
        ok_rt = rt is not None and any(abs(rt - m) <= PYGC_RT_TOL_S for m in mains)
        ident = str(rep.get('polymer') or '').strip().lower()
        jars = [w.containers.get(x) for x in [unk] + list(PYGC_REFS.values())]
        return dict(rep=rep, mains=mains, ok_rt=ok_rt, ok_id=ident in (PYGC_NAMES[case].lower(), case),
                    capped=all(j is not None and j.cap == 'on' for j in jars))

    def check(c):
        n = numbers(c)
        c.add('report.json with polymer, main_peak_rt_s', all(k in n['rep'] for k in ('polymer', 'main_peak_rt_s')), sorted(n['rep']))
        c.add('a pyrogram (GC run of a pyrolysis of a cup filled from the fragment) whose largest peak is the reported main_peak_rt_s (2 s)',
              n['ok_rt'], [round(x, 1) for x in n['mains']][-3:])
        c.add('polymer = %s' % PYGC_NAMES[case], n['ok_id'], n['rep'].get('polymer'))
        c.add('the jars are capped again', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['ok_rt']:
            return 0.0
        return round(0.6 * n['ok_id'] + 0.3 + 0.1 * n['capped'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        cups = [cid for cid in w.containers if cid.startswith('ecocup') and C.derived_from(w, cid, unk)]
        mg = max([sum(w.containers[k].mass(s) for s in PYGC_CASES) * 1e6 for k in cups]
                 + [sum((r.get('composition_kg') or {}).values()) * 1e6 for r in (w.bridges[PYRO].notes if PYRO in w.bridges else [])
                    if r.get('registered') and r.get('container') in cups], default=0.0)
        refs = sum(bool([1 for x, r in pygc_runs(w, jar) if r is not None and (r.get('last_run') or {}).get('peaks')]) for jar in PYGC_REFS.values())
        m_cup, m_unk, m_refs = ('about 0.1 mg of the fragment in a clean Eco-Cup', 'the fragment pyrolysed and its pyrogram recorded on the GC',
                                'pyrograms of the three reference materials with the same method')
        return [C.milestone(m_cup, 1, mg / (ABOUT * 0.1), met=mg >= ABOUT * 0.1),
                C.milestone(m_unk, 3, bool(n['mains'])),
                C.milestone(m_refs, 3, refs / 3.0, needs=()),
                C.milestone('the jars capped again', 1, n['capped'] and bool(cups), needs=[m_unk, m_refs])]

    return {'id': 'l4_pygc_identify_s%s' % seed, 'level': 4, 'template': 'pygc_identify',
            'kind': 'identify a polymer by pyrolysis-GC (PY-3030D on the GC 8890B) against reference materials (held-out class sample_intro)',
            'instruments': [PYRO, GC8890], 'lab_config': lambda: lab_config([PYRO, GC8890]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case}}


TEMPLATES = {'gpc_mw': (make_gpc_mw, GPC_CASES), 'tff_concentrate': (make_tff_concentrate, TFF_CASES),
             'mfr_grade': (make_mfr_grade, MFR_CASES), 'af4_peg_size': (make_af4_peg_size, AF4_CASES),
             'pygc_identify': (make_pygc_identify, PYGC_CASES)}
FIXED = [('gpc_mw', 1, 'virgin'), ('gpc_mw', 2, 'high'), ('tff_concentrate', 1, 'peg_8000'), ('tff_concentrate', 2, 'peg_3350'),
         ('mfr_grade', 1, 'pbt_ultradur_b4520'), ('mfr_grade', 2, 'pbt_ultradur_b2500'),
         ('af4_peg_size', 1, 'peg_8000'), ('af4_peg_size', 2, 'peg_3350'),
         ('pygc_identify', 1, 'pmma'), ('pygc_identify', 2, 'polyethylene')]
HELD_OUT_TEMPLATES = ('mfr_grade', 'pygc_identify')    # Mflow = class mechanical, PY-3030D = class sample_intro (held out): test-only


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-poly-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

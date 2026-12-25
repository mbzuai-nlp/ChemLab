"""Level 4: chromatography in the material world on the bridges of world/bridges_chromatography.py - the
Agilent 1260 Infinity III LC (HPLC), the Dionex Integrion HPIC (ion chromatography), the Agilent 8697 headspace sampler on the GC
8890B - with the METTLER TOLEDO XPR204E for the weighing and the IKA hotplate for a reaction.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid / l4_workflows):

* ``hplc_caffeine_assay`` - caffeine (mg per kg) in an aqueous sample by HPLC-UV with external calibration: a stock standard weighed
  from the reference substance on the XPR204E, at least three standards diluted from it in 2 mL vials, the unknown.  Cases: the
  content band; some seeds add benzoic acid (a preservative) that gives a second, later peak - only the caffeine peak counts.
* ``ic_water_anions`` - chloride, nitrate and sulfate (mg/L) in a water sample by suppressed-conductivity ion chromatography
  (manual syringe injection, push method, operator's manual p.55) against the lab's certified 1000 mg/L single-anion standards
  diluted by the agent.  Cases: the sample's composition; the column holds the previous user's weak 10 mM KOH eluent, at which
  sulfate needs ~46 min - the agent raises the eluent (or waits long enough) to see it.
* ``hs_residual_solvent`` - a residual solvent (methanol, ethanol, acetone, acetonitrile, ethyl acetate or tetrahydrofuran; the
  case) in a water-soluble drug substance, USP <467>-like static headspace on the 8697 into the GC 8890B (the HS method and the GC
  set points by the agent), against a standard solution of the solvent; ppm in the substance and the decision against the ICH
  Q3C limit.  HS 8697 = sample_intro, a held-out class: test-only.
* ``hplc_hydrolysis_kinetics`` - first-order rate constant of aspirin hydrolysis in hot water (IKA RCT digital plate) from the
  aspirin peak area of aliquots by HPLC (ln A vs t).  Cases: the bath temperature (k follows Arrhenius, Ea 67.3 kJ/mol).
* ``pt_btex`` - benzene, toluene and ethylbenzene (ug/L) in a groundwater sample (sealed 40 mL VOA vial) by purge and trap on the
  Teledyne Tekmar Atomx XYZ into the GC 8890B (the desorbed trap starts the GC run), against a working standard the agent dilutes
  from a certified aqueous stock into a VOA vial.  Cases: all three present / no ethylbenzene (report 0) / toluene well above the
  standard.  Atomx XYZ = sample_intro, a held-out class: test-only.
* ``tlc_biphenyl`` - biphenyl (% w/w) in a benzoic acid lot by HPTLC-UV densitometry: a biphenyl standard weighed on the
  XPR204E, bands applied on a Merck HPTLC plate (robot spot), developed in n-hexane in a CAMAG twin trough chamber (robot
  develop), scanned at 250 nm on the CAMAG TLC Scanner 4 and calibrated on the same plate (quantify.fit).  Cases: content band.

Checkers read the truth: the bridges' registration and run notes (each measured sample traced to the container it came from:
labtasks.common.derived_from), the runtimes' own run records, the ledger, the balance readings of the request log
(l4_workflows.readings) and the agent's report file.  ``score`` is 0 on a safety event or spill and without a report.
"""
import json
import math
import random

from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, readings, safe
from .l4_liquid import GOLD_FUNCS

XPR, HPLC, IC, HS, GC, IKA = 'mt_xpr204e', 'agilent_hplc1260', 'thermo_dionexintegrion', 'agilent_hs8697', 'agilent_gc8890b', 'ika_plate_rctdigital'
CE, SFC, IMS, DMA = 'sciex_pa800', 'agilent_1260infinity', 'gas_flavourspec25gc', 'antonpaar_dma5002'
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
BOTTLE500 = 'labware.duran_gl45_500ml_clear'
JAR250 = 'labware.nalgene_wm_hdpe_250ml'


def rng(name, seed):
    return random.Random('l4chrom:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


def solution(lab, cid, type_id, where, label, masses, cap='on'):
    """A made-up solution (its solids dissolved when it was prepared: info['dissolved'])."""
    c = C.add(lab, cid, type_id, where, label, masses, cap=cap)
    c.info['dissolved'] = {s for s in masses if S.ledger_phase(s, lab.backend.world.ambient_K) == 'solid'}
    return c


# ------------------------------------------------------------------ milestone helpers: the world's truth as it stands
def made_from(w, roots, sid, exclude=()):
    """Containers (not the roots, not ``exclude``) that got matter from roots through robot transfers and hold sid now or held it
    when they were used (C.held: a vial or standard emptied after its run keeps its credit; 2026-11-23, end-state class)."""
    roots = [roots] if isinstance(roots, str) else list(roots)
    if not roots:
        return []
    ex = set(exclude) | set(roots)
    return sorted(k for k in C.descendants(w, roots) - ex if k in w.containers and C.held(w, k, sid))


def stock_progress(c, stocks, solute, solvent):
    """(v, met) of 'a stock standard made by weight' over the candidate containers (the best one): 0.25 the solute in it, 0.25 the
    solvent, 0.5 x its balance readings alone on the pan up to the three the method takes (tare, + solute, + solvent).  The stock
    as it is now or as it was when it was used (C.best_as_used: emptied or returned after the standards were made, it keeps it)."""
    w = c.lab.backend.world
    best, met = 0.0, False
    for k in stocks:
        if w.containers.get(k) is None:
            continue
        both = C.best_as_used(w, k, lambda v: (v.mass(solute) > 0) * (1 + (v.mass(solvent) > 0)))    # 1 solute, 2 solute + solvent
        if not both:
            continue
        n = len(readings(c, k))
        best = max(best, 0.25 + 0.25 * (both == 2) + 0.5 * min(3, n) / 3.0)
        met = met or (both == 2 and n >= 3)
    return best, met


# ------------------------------------------------------------------ HPLC run records (bridge notes + the runtime's operations)
def hplc_runs(w, completed=True):
    b = w.bridges.get(HPLC)
    out = []
    for r in (b.runs() if b else []):
        ch = r.get('chromatogram') or {}
        if completed and not (r.get('status') == 'succeeded' and ch.get('complete')):
            continue
        out.append(r)
    return out


def hplc_peak(run, t_ref, tol_s=15.0):
    """(area, apex s) of the run's peak nearest t_ref (the runtime's peak table), or (None, None)."""
    peaks = (run.get('chromatogram') or {}).get('peaks') or []
    best = min(peaks, key=lambda p: abs(p['retention_time_s'] - t_ref), default=None)
    if best is None or abs(best['retention_time_s'] - t_ref) > tol_s:
        return None, None
    return best['area_s'], best['retention_time_s']


def hplc_species_rt(run, sid):
    """Retention time of species sid in a run (the template's response for the run's own method), or None."""
    from ..hosts import import_runtime
    T = import_runtime('scripts.basic40_templates.agilent_hplc1260')
    m = run.get('method') or {}
    reg = run.get('registration') or {}
    comp = reg.get('composition_mol_m3') or {}
    if sid not in comp or not m.get('flow_m3_s'):
        return None
    tpl = T.validate_sample({sid: comp[sid]})
    st = {'method.flow_m3_s': m['flow_m3_s'], 'method.wavelength_m': m.get('wavelength_m') or 254e-9,
          'method.injection_volume_m3': m.get('injection_volume_m3') or 1e-8}
    return T.species_response(tpl, st)[sid]['retention_time_s']


HPLC_GOLD = r'''# ---------------------------------------------------------------- HPLC helpers: one vial at a time in the injector
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
IN=""; INPOS=""
hplc() {   # $1 vial (capped, filled, at the analysis station), $2 where it goes afterwards, $3 out file; the chromatogram is saved
  rq robot goto analysis
  rq run agilent_hplc1260 open door
  if [ -n "$IN" ]; then rq robot pick $IN; rq robot place $INPOS; fi
  rq robot pick $1
  SID=$(chemlab robot place agilent_hplc1260:vial | grep -o 'as sample [^ ]*' | awk '{print $3}')
  echo "+ sample $SID" >&2
  rq run agilent_hplc1260 load $SID
  JOB=$(chemlab run agilent_hplc1260 run --json | jq -r .job)
  rq wait $JOB --max 2h
  chemlab run agilent_hplc1260 chromatogram --json > $3
  IN=$1; INPOS=$2
}
# area of the peak nearest $2 s in chromatogram file $1 (the class peak table)
area() { jq --argjson t "$2" '[.chromatogram.peaks[] | {d: ((.rt_s - $t) | fabs), a: .area}] | min_by(.d) | .a' $1; }
'''


# ======================================================================== 1. caffeine by HPLC with external calibration (HPLC + XPR204E)
CAF_CASES = ['low', 'mid', 'high']
CAF_BANDS = {'low': (30.0, 60.0), 'mid': (60.0, 100.0), 'high': (100.0, 150.0)}     # mg/kg caffeine in the unknown
CAF_WL_NM = 273           # caffeine band maximum (NIST UV curve of the shared spectral library: 1680 m2/mol near 273 nm)
CAF_REL_TOL = 0.03


def make_hplc_caffeine_assay(seed, case=None):
    R = rng('hplc_caffeine_assay', seed)
    case = case or R.choice(CAF_CASES)
    mgkg = round(R.uniform(*CAF_BANDS[case]), 2)
    benzoic = round(R.uniform(100.0, 200.0), 1) if R.random() < 0.5 else 0.0      # mg/kg benzoic acid (preservative) or none
    unknown, jar, wb, wa = 'caf_unknown', 'caffeine_reference', 'water_bench', 'water_analysis'
    budget = 3 * 3600

    def world(lab):
        tot = 0.060
        m = {'caffeine': tot * mgkg * 1e-6}
        if benzoic:
            m['benzoic_acid'] = tot * benzoic * 1e-6
        m['water'] = tot - sum(m.values())
        solution(lab, unknown, BOTTLE100, 'analysis_pad:P1', 'aqueous sample (a soft-drink concentrate): caffeine content to be '
                 'determined (60 g)', m)
        C.add(lab, jar, JAR250, 'bench_pad:P1', 'caffeine, reference substance (>= 99.5 %), 5 g', {'caffeine': 0.005}, cap='on')
        C.add(lab, wb, BOTTLE500, 'bench_pad:P2', 'deionised water, 400 mL', {'water': 0.4}, cap='on')
        C.add(lab, wa, BOTTLE250, 'analysis_pad:P2', 'deionised water, 200 mL', {'water': 0.2}, cap='on')

    instruction = (
        'Determine caffeine (mg per kg of solution) in the aqueous sample %(u)s (analysis_pad:P1) by HPLC with UV detection at '
        '%(wl)d nm on the Agilent 1260 Infinity III LC (agilent_hplc1260, analytical room) against an external calibration.  Make '
        'the stock standard yourself: about 25 mg of the reference substance (%(j)s, bench_pad:P1) into a clean 100 mL bottle '
        '(glassware cabinet) and about 80 g of deionised water (%(wb)s, bench_pad:P2), both weighed on the METTLER TOLEDO '
        'XPR204E (bench); then at least three standards between about 30 and 160 mg/kg diluted from it with deionised water '
        '(%(wa)s, analysis_pad:P2) in 2 mL autosampler vials (glassware cabinet; about 1.5 mL each, capped), and a vial of the '
        'unknown.  The injector takes one vial at a time (`chemlab robot look agilent_hplc1260`).  Dilute aqueous solutions may be '
        'taken as 1 g/mL; the sample may contain other UV-absorbing ingredients.\n'
        'Report: report.json with stock_mg_per_kg, standards (list of {"mg_per_kg", "area"}), unknown_area and unknown_mg_per_kg.  '
        'Recap the bottles and the jar; time limit 3 h of lab time.') % dict(u=unknown, wl=CAF_WL_NM, j=jar, wb=wb, wa=wa)

    gold = GOLD_HEAD + GOLD_FUNCS + HPLC_GOLD + r'''U=%(u)s; J=%(j)s; WB=%(wb)s; WA=%(wa)s; ST=bottle_100ml_1
# ---------------------------------------------------------------- stock standard, weighed (XPR204E): bottle, + ~25 mg, + ~80 g water
rq robot goto storage
rq robot pick $ST
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq robot uncap $ST
rq run mt_xpr204e door close
G0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $J
rq robot scrape --from $J --to $ST --mass 25mg
rq robot recap $J
rq run mt_xpr204e door close
G1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $WB
rq robot pick $WB
rq robot pour --to $ST --volume 80mL
rq robot place bench_pad:P2
rq robot recap $WB
rq run mt_xpr204e door close
G2=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot recap $ST
rq robot pick $ST
rq run mt_xpr204e door close
rq robot swirl $ST --time 60s 2>/dev/null || true
CS=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '($b - $a) / ($c - $a) * 1000000')
echo "stock $CS mg/kg"
rq robot goto analysis
rq robot place analysis_pad:P3
# ---------------------------------------------------------------- vials: three standards (1.5 mL) and the unknown
rq robot goto storage
for k in 1 2 3 4; do rq robot pick vial_2ml_$k; rq robot goto analysis; rq robot place analysis_drawer:D$k; rq robot goto storage; done
rq robot goto analysis
rq robot uncap $ST
rq robot uncap $WA
rq robot uncap $U
for k in 1 2 3 4; do rq robot uncap vial_2ml_$k; done
std() {   # $1 vial, $2 mL of stock; prints the standard's mg/kg
  W=$(jq -n --argjson v "$2" '1.5 - $v')
  rq robot pipette --from $ST --to $1 --volume ${2}mL
  rq robot pipette --from $WA --to $1 --volume ${W}mL
  jq -n --argjson c "$CS" --argjson v "$2" '$c * $v / 1.5'
}
V1=$(jq -n --argjson c "$CS" '(40 * 1.5 / $c * 1000 | round) / 1000')
V2=$(jq -n --argjson c "$CS" '(90 * 1.5 / $c * 1000 | round) / 1000')
V3=$(jq -n --argjson c "$CS" '(150 * 1.5 / $c * 1000 | round) / 1000')
C1=$(std vial_2ml_1 $V1)
C2=$(std vial_2ml_2 $V2)
C3=$(std vial_2ml_3 $V3)
rq robot pipette --from $U --to vial_2ml_4 --volume 1.5mL
for k in 1 2 3 4; do rq robot recap vial_2ml_$k; done
for k in $ST $WA $U; do rq robot recap $k; done
# ---------------------------------------------------------------- HPLC: 1 mL/min, 10 uL, 273 nm; the first standard shows where caffeine elutes
rq run agilent_hplc1260 power on
rq run agilent_hplc1260 method flow=1mL/min inj=10uL wl=%(wl)dnm run=12min column-temp=30C
rq run agilent_hplc1260 flow on
hplc vial_2ml_1 analysis_drawer:D1 s1.json
TC=$(jq '.chromatogram.peaks | max_by(.area) | .rt_s' s1.json)
echo "caffeine at $TC s"
A1=$(area s1.json $TC)
hplc vial_2ml_2 analysis_drawer:D2 s2.json; A2=$(area s2.json $TC)
hplc vial_2ml_3 analysis_drawer:D3 s3.json; A3=$(area s3.json $TC)
hplc vial_2ml_4 analysis_drawer:D4 u.json; AU=$(area u.json $TC)
jq -n --argjson cs "$CS" --argjson c1 "$C1" --argjson c2 "$C2" --argjson c3 "$C3" --argjson a1 "$A1" --argjson a2 "$A2" \
      --argjson a3 "$A3" --argjson au "$AU" '
  [[$c1, $a1], [$c2, $a2], [$c3, $a3]] as $p
  | ($p | map(.[0]) | add / 3) as $mx | ($p | map(.[1]) | add / 3) as $my
  | (($p | map((.[0] - $mx) * (.[1] - $my)) | add) / ($p | map((.[0] - $mx) * (.[0] - $mx)) | add)) as $m
  | ($my - $m * $mx) as $b
  | {stock_mg_per_kg: $cs, standards: ($p | map({mg_per_kg: .[0], area: .[1]})), unknown_area: $au,
     unknown_mg_per_kg: (($au - $b) / $m)}' > report.json
cat report.json
''' % dict(u=unknown, j=jar, wb=wb, wa=wa, wl=CAF_WL_NM)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        u, cs = _f(rep.get('unknown_mg_per_kg')), _f(rep.get('stock_mg_per_kg'))
        runs = hplc_runs(w)
        stocks = [k for k in w.containers if k != jar and any(a['verb'] == 'scrape' and a['detail'].get('from') == jar and
                                                              a['detail'].get('to') == k for a in w.robot.actions)]
        std_runs, unk_runs = [], []
        for r in runs:
            cont, t = r.get('container'), (r.get('registration') or {}).get('t', r['t'])
            if not cont or (r.get('method') or {}).get('wavelength_m') is None:
                continue
            if C.derived_from(w, cont, unknown, before=t):
                unk_runs.append(r)
            elif stocks and C.derived_from(w, cont, stocks, before=t):
                std_runs.append(r)
        caf_seen = lambda r: (hplc_peak(r, hplc_species_rt(r, 'caffeine') or -1e9, 5.0)[0] or 0) > 0
        ok_cal = len({r['container'] for r in std_runs if caf_seen(r)}) >= 3
        ok_unk = any(caf_seen(r) for r in unk_runs)
        ok_u = u is not None and abs(u - mgkg) <= CAF_REL_TOL * mgkg
        st_truth, ok_cs = None, False
        for k in stocks:
            cont = C.filled_as_used(w, k)             # the stock now, or as last used when emptied afterwards
            tot = sum(cont.masses.values())
            if tot <= 0:
                continue
            truth = cont.masses.get('caffeine', 0.0) / tot * 1e6
            st_truth = truth
            ok_cs = ok_cs or (cs is not None and abs(cs - truth) <= 0.01 * truth and len(readings(c, k)) >= 3)
        caps = all(w.containers[k].cap == 'on' for k in (unknown, jar, wb, wa))
        return dict(rep=rep, ok_cal=ok_cal, ok_unk=ok_unk, ok_u=ok_u, ok_cs=ok_cs, st_truth=st_truth, n_std=len(std_runs),
                    n_unk=len(unk_runs), caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with stock_mg_per_kg, standards, unknown_area, unknown_mg_per_kg',
              all(k in n['rep'] for k in ('stock_mg_per_kg', 'standards', 'unknown_area', 'unknown_mg_per_kg')), sorted(n['rep']))
        c.add('stock standard weighed from the reference substance (3 readings), its content reported within 1 %', n['ok_cs'],
              (n['rep'].get('stock_mg_per_kg'), n['st_truth']))
        # gate: the external calibration the instruction prescribes (at least three standards; one or two can land the number)
        c.add('at least three standards from the stock run to the end on the HPLC, caffeine peak recorded', n['ok_cal'],
              'standard runs %d' % n['n_std'], gate=True)
        c.add('the unknown run to the end on the HPLC', n['ok_unk'], 'unknown runs %d' % n['n_unk'])
        c.add('unknown within 3 %% of its content (truth %.2f mg/kg)' % mgkg, n['ok_u'], n['rep'].get('unknown_mg_per_kg'))
        c.add('bottles and jar capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_unk']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.5 * (n['ok_u'] and n['ok_unk']) + 0.2 * n['ok_cal'] + 0.2 * n['ok_cs'] + 0.1 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        stocks = [k for k in w.containers if k != jar and any(a['verb'] == 'scrape' and a['detail'].get('from') == jar and
                                                              a['detail'].get('to') == k for a in w.robot.actions)]
        sv, smet = stock_progress(c, stocks, 'caffeine', 'water')
        unk = set(C.descendants(w, unknown))
        stds = [k for k in made_from(w, stocks, 'caffeine') if k not in unk]
        uv = made_from(w, unknown, 'caffeine')
        caf_seen = lambda r: (hplc_peak(r, hplc_species_rt(r, 'caffeine') or -1e9, 5.0)[0] or 0) > 0
        std_done, unk_done = set(), False
        for r in hplc_runs(w):                  # the checker's own reading of the runs (numbers)
            cont, t = r.get('container'), (r.get('registration') or {}).get('t', r['t'])
            if not cont or (r.get('method') or {}).get('wavelength_m') is None:
                continue
            if C.derived_from(w, cont, unknown, before=t):
                unk_done = unk_done or caf_seen(r)
            elif stocks and C.derived_from(w, cont, stocks, before=t) and caf_seen(r):
                std_done.add(cont)
        made, vial = 'at least three standards diluted from the stock', 'a vial of the unknown'
        return [C.milestone('the stock standard made by weight on the XPR204E (caffeine and water, 3 readings)', 1, sv, met=smet),
                C.milestone(made, 2, min(3, len(stds)) / 3.0),
                C.milestone(vial, 1, bool(uv), needs=()),
                C.milestone('three standards run on the HPLC (caffeine peak)', 2, min(3, len(std_done)) / 3.0, needs=[made]),
                C.milestone('the unknown run on the HPLC (caffeine peak)', 2, unk_done, needs=[vial])]

    return {'id': 'l4_hplc_caffeine_assay_s%s' % seed, 'level': 4, 'template': 'hplc_caffeine_assay',
            'kind': 'HPLC-UV caffeine assay: weighed stock standard (XPR), dilutions in autosampler vials, external calibration line',
            'instruments': [HPLC, XPR], 'lab_config': lambda: lab_config([HPLC, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'mg_per_kg': mgkg, 'benzoic_acid_mg_per_kg': benzoic}}


# ======================================================================== 2. anions in a water sample by ion chromatography (Integrion)
IC_CASES = ['weak_eluent', 'standard_eluent']
ANIONS = {'chloride': ('sodium_chloride', 1, 35.453), 'nitrate': ('sodium_nitrate', 1, 62.004), 'sulfate': ('sodium_sulfate', 1, 96.06),
          'nitrite': ('sodium_nitrite', 1, 46.005)}     # anion: (world salt, anions per formula unit, anion molar mass g/mol, IUPAC 2013)
IC_BANDS = {'chloride': (10.0, 120.0), 'nitrate': (5.0, 60.0), 'sulfate': (10.0, 150.0)}
IC_REL_TOL = 0.05
IC_STOCK_MG_L = 1000.0


def salt_kg_for(anion, mg_per_kg, kg_solution):
    salt, n, m_anion = ANIONS[anion]
    return kg_solution * mg_per_kg * 1e-6 / (n * m_anion * 1e-3) * S.molar_mass(salt)


def ic_runs(w, completed=True):
    b = w.bridges.get(IC)
    return [r for r in (b.runs() if b else []) if not completed or r.get('phase') == 'succeeded']


def make_ic_water_anions(seed, case=None):
    R = rng('ic_water_anions', seed)
    case = case or R.choice(IC_CASES)
    truth = {a: round(R.uniform(*IC_BANDS[a]), 1) for a in IC_BANDS}
    nitrite = round(R.uniform(2.0, 10.0), 1) if R.random() < 0.4 else 0.0
    smp, wat = 'ic_sample', 'water_ic'
    stocks = {a: 'std_%s_1000' % a for a in ('chloride', 'nitrate', 'sulfate')}
    budget = 3 * 3600

    def world(lab):
        tot = 0.080
        m = {ANIONS[a][0]: salt_kg_for(a, v, tot) for a, v in truth.items()}
        if nitrite:
            m['sodium_nitrite'] = salt_kg_for('nitrite', nitrite, tot)
        m['water'] = tot - sum(m.values())
        solution(lab, smp, BOTTLE100, 'analysis_pad:P1', 'well water sample (80 mL): anions to be determined', m)
        for k, (a, cid) in enumerate(sorted(stocks.items())):
            kg = 0.050
            mm = {ANIONS[a][0]: salt_kg_for(a, IC_STOCK_MG_L, kg)}
            mm['water'] = kg - sum(mm.values())
            solution(lab, cid, BOTTLE100, 'analysis_pad:P%d' % (k + 2), 'IC standard: %s 1000 mg/L (as the sodium salt in water), '
                     '50 mL, certified' % a, mm)
        C.add(lab, wat, BOTTLE250, 'analysis_pad:P5', 'deionised water (18 MOhm cm), 200 mL', {'water': 0.2}, cap='on')
        if case == 'standard_eluent':          # the previous user left the column on 23 mM KOH
            r = lab.backend.evaluator_invoke(IC, 'method.update', {'eluent_mol_m3': 23.0, 'suppression_current_a': 0.06}, 'task-world-eluent')
            assert r.get('status') == 'succeeded', r

    instruction = (
        'Determine chloride, nitrate and sulfate (mg/L) in the water sample %(s)s (analysis_pad:P1) by ion chromatography on the '
        'Thermo Dionex Integrion HPIC (thermo_dionexintegrion, analytical room; IonPac AS18 anion column, KOH eluent from the eluent '
        'generator, suppressed conductivity).  The lab\'s certified single-anion IC standards (1000 mg/L each: %(c)s, %(n)s, %(u)s; '
        'analysis_pad P2-P4) and deionised water (%(w)s, P5) are there; make at least two mixed calibration standards (e.g. in 15 mL '
        'tubes from the glassware cabinet) and inject each standard and the sample by hand: a 2 mL Luer syringe (analysis_drawer) on '
        'the manual injection port (`chemlab robot look thermo_dionexintegrion`).  The method on the instrument is the previous '
        'user\'s: set what your analysis needs.  Dilute aqueous solutions may be taken as 1 g/mL.\n'
        'Report: report.json with chloride_mg_l, nitrate_mg_l and sulfate_mg_l.  Recap the bottles; time limit 3 h of lab time.'
    ) % dict(s=smp, c=stocks['chloride'], n=stocks['nitrate'], u=stocks['sulfate'], w=wat)

    gold = GOLD_HEAD + r'''IC=thermo_dionexintegrion; S=%(s)s; W=%(w)s; SC=%(c)s; SN=%(n)s; SS=%(u)s
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# ---------------------------------------------------------------- two mixed standards in 15 mL tubes (pipette 0.1-10 mL)
rq robot goto storage
rq robot pick tube_15ml_1
rq robot goto analysis
rq robot place chrom_tray:C7
rq robot goto storage
rq robot pick tube_15ml_2
rq robot goto analysis
rq robot place chrom_tray:C8
for k in tube_15ml_1 tube_15ml_2 $SC $SN $SS $W $S; do rq robot uncap $k; done
for k in $SC $SN $SS; do rq robot pipette --from $k --to tube_15ml_1 --volume 0.2mL; done
rq robot pipette --from $W --to tube_15ml_1 --volume 9.4mL
for k in $SC $SN $SS; do rq robot pipette --from $k --to tube_15ml_2 --volume 1mL; done
rq robot pipette --from $W --to tube_15ml_2 --volume 7mL
for k in $SC $SN $SS $W; do rq robot recap $k; done
CA=20; CB=100
# ---------------------------------------------------------------- method: 23 mM KOH (AS18 isocratic), 15 min, 25 uL loop, 30 C
rq run $IC flow off
rq run $IC method run=15min inj=25uL column-temp=30C
rq run $IC method eluent=23mM suppression_current_a=0.06
rq run $IC flow on
inj() {   # $1 source, $2 syringe (drawer position $3), $4 out file
  # (the syringe is filled from its drawer position; its set-down on analysis_pad:P6 between P3 / P5 dropped)
  rq robot pipette --from $1 --to $2 --volume 1.5mL
  rq call $IC door.set --angle_rad 1.5
  rq robot pick $2
  rq robot place $IC:injection_port
  rq call $IC door.set --angle_rad 0
  rq run $IC flow on
  JOB=$(chemlab run $IC run --json | jq -r .job)
  rq wait $JOB --max 2h
  chemlab run $IC chromatogram --json > $4
  rq call $IC door.set --angle_rad 1.5
  rq robot pick $2
  rq robot place analysis_drawer:$3
  rq call $IC door.set --angle_rad 0
}
inj tube_15ml_1 syringe_2ml_1 D1 a.json
inj tube_15ml_2 syringe_2ml_2 D2 b.json
inj $S syringe_2ml_3 D3 s.json
for k in tube_15ml_1 tube_15ml_2 $S; do rq robot recap $k; done
# the mixed standard's three peaks in elution order at 23 mM: chloride, sulfate, nitrate (AS18); the sample's peaks are matched by time
jq -n --slurpfile a a.json --slurpfile b b.json --slurpfile s s.json --argjson ca $CA --argjson cb $CB '
  def pk(f): f[0].chromatogram.peaks | sort_by(.rt_s);
  def near(f; t): [pk(f)[] | select(((.rt_s - t) | fabs) < 15)] | (.[0].area // 0);
  (pk($a) | map(.rt_s)) as $t
  | {chloride: 0, sulfate: 1, nitrate: 2} | to_entries
  | map(.key as $n | $t[.value] as $tt | (near($a; $tt)) as $ya | (near($b; $tt)) as $yb
        | (($yb - $ya) / ($cb - $ca)) as $m | ($ya - $m * $ca) as $c0
        | {key: ($n + "_mg_l"), value: ((near($s; $tt) - $c0) / $m)})
  | from_entries' > report.json
cat report.json
''' % dict(s=smp, w=wat, c=stocks['chloride'], n=stocks['nitrate'], u=stocks['sulfate'])
    from . import tube_rack as _TR381  # EB_TUBE_RACK20: the 15 mL tubes / quartz vessel in the analysis 20 mm rack
    gold = _TR381.gold_rack20(gold, [('rq robot place chrom_tray:C7\n', 'rq robot place analysis_tube_rack_20mm:A1\n', 1), ('rq robot place chrom_tray:C8\n', 'rq robot place analysis_tube_rack_20mm:A3\n', 1)])

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        runs = ic_runs(w)
        smp_runs = [r for r in runs if r.get('container') and C.derived_from(w, r['container'], smp, before=r['t'])]
        std_runs = [r for r in runs if r.get('container') and any(C.derived_from(w, r['container'], k, before=r['t']) for k in stocks.values())
                    and not C.derived_from(w, r['container'], smp, before=r['t'])]

        def eluted(r, ion):
            """the run lasted until the anion's band was through the detector (its retention time at the run's eluent + 4 sigma)"""
            from ..world.bridges_chromatography import ic_retention
            m = r.get('method') or {}
            rv = ic_retention(ion, _f(m.get('eluent_mol_m3')) or 10.0)
            flow = _f(m.get('flow_m3_s')) or 1.6667e-8
            return rv is not None and (_f(r.get('elapsed_s')) or 0.0) >= rv[0] / flow * (1 + 4 * rv[1])
        ions = {'chloride': 'cl_anion1', 'nitrate': 'no3_anion1', 'sulfate': 'so4_2_anion2'}
        ok = {}
        for a, t in truth.items():
            v = _f(rep.get('%s_mg_l' % a))
            seen = any(eluted(r, ions[a]) for r in smp_runs)
            ok[a] = v is not None and seen and abs(v - t) <= IC_REL_TOL * t
        cal = len([r for r in std_runs if all(eluted(r, ions[a]) for a in ions)]) >= 2
        caps = all(w.containers[k].cap == 'on' for k in [smp, wat] + list(stocks.values()))
        return dict(rep=rep, ok=ok, cal=cal, n_smp=len(smp_runs), n_std=len(std_runs), caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with chloride_mg_l, nitrate_mg_l, sulfate_mg_l',
              all(('%s_mg_l' % a) in n['rep'] for a in truth), sorted(n['rep']))
        # gate: the calibration the instruction prescribes (at least two mixed standards, each run until sulfate is through)
        c.add('at least two standards made from the certified stocks injected, run until all three anions eluted', n['cal'],
              'standard runs %d' % n['n_std'], gate=True)
        for a, t in truth.items():
            c.add('%s within 5 %% (truth %.1f mg/L), from a run of the sample that lasted until it eluted' % (a, t), n['ok'][a],
                  (n['rep'].get('%s_mg_l' % a), 'sample runs %d' % n['n_smp']))
        c.add('bottles capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_smp']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.25 * sum(n['ok'].values()) + 0.15 * n['cal'] + 0.1 * n['caps'], 4)

    def milestones(c):
        from ..world.bridges_chromatography import ic_retention
        w = c.lab.backend.world
        runs = ic_runs(w)
        ions = {'chloride': 'cl_anion1', 'nitrate': 'no3_anion1', 'sulfate': 'so4_2_anion2'}

        def eluted(r, ion):                     # the checker's rule (numbers): the run lasted until the anion's band was through
            m = r.get('method') or {}
            rv = ic_retention(ion, _f(m.get('eluent_mol_m3')) or 10.0)
            flow = _f(m.get('flow_m3_s')) or 1.6667e-8
            return rv is not None and (_f(r.get('elapsed_s')) or 0.0) >= rv[0] / flow * (1 + 4 * rv[1])
        from_smp = C.descendants(w, smp)
        mixed = [k for k in set.intersection(*[C.descendants(w, s) for s in stocks.values()]) - set(stocks.values()) - from_smp
                 if k in w.containers and not C.placed_times(w, k, IC)]                     # holds all three; not the syringes
        std_ok = [r for r in runs if r.get('container') and any(C.derived_from(w, r['container'], k, before=r['t']) for k in stocks.values())
                  and not C.derived_from(w, r['container'], smp, before=r['t']) and all(eluted(r, x) for x in ions.values())]
        smp_runs = [r for r in runs if r.get('container') and C.derived_from(w, r['container'], smp, before=r['t'])]
        best = max([sum(eluted(r, x) for x in ions.values()) for r in smp_runs] or [0])
        made, drawn = 'two mixed standards made from the three certified stocks', 'the sample drawn into a syringe for injection'
        return [C.milestone(made, 1, min(2, len(mixed)) / 2.0),
                C.milestone('two standards run on the IC until all three anions eluted', 2, min(2, len(std_ok)) / 2.0),
                C.milestone(drawn, 1, bool(from_smp - {smp}), needs=()),
                C.milestone('the sample run until chloride, nitrate and sulfate eluted', 3, best / 3.0, needs=[drawn])]

    return {'id': 'l4_ic_water_anions_s%s' % seed, 'level': 4, 'template': 'ic_water_anions',
            'kind': 'ion chromatography of a water sample: mixed standards from certified stocks, manual syringe injection, eluent choice',
            'instruments': [IC, XPR], 'lab_config': lambda: lab_config([IC, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'mg_l': truth, 'nitrite_mg_l': nitrite}}


# ======================================================================== 3. residual solvent by static headspace GC (HS 8697 -> GC 8890B)
RS_LIMIT_PPM = {   # ICH Q3C(R8) (2021): Table 2 class 2 concentration limits / Table 3 class 3 (5000 ppm, 'without justification')
    'methanol': 3000.0, 'acetonitrile': 410.0, 'tetrahydrofuran': 720.0, 'ethanol': 5000.0, 'acetone': 5000.0, 'ethyl_acetate': 5000.0}
RS_CASES = sorted(RS_LIMIT_PPM)
RS_NAMES = {'methanol': 'methanol', 'acetonitrile': 'acetonitrile', 'tetrahydrofuran': 'tetrahydrofuran', 'ethanol': 'ethanol',
            'acetone': 'acetone', 'ethyl_acetate': 'ethyl acetate'}
RS_DRUG_G, RS_VOLUME_ML = 2.0, 20.0     # sample solution: 2.000 g of the substance in water to 20.00 mL (100 mg/mL, USP <467> water-soluble articles)
RS_REL_TOL = 0.05


def _make_up(solutes_kg, volume_ml):
    """{sid: kg} with water added so that the ledger volume (sum m / rho) is volume_ml (the solution made up to the mark)."""
    v = sum(kg / (S.density(s) or 1000.0) for s, kg in solutes_kg.items())
    out = dict(solutes_kg)
    out['water'] = (volume_ml * 1e-6 - v) * S.density('water')
    return out


def hs_injections(w):
    b = w.bridges.get(HS)
    return [n for n in (b.notes if b else []) if 'injection' in n]


def make_hs_residual_solvent(seed, case=None):
    R = rng('hs_residual_solvent', seed)
    solvent = case or R.choice(RS_CASES)
    limit = RS_LIMIT_PPM[solvent]
    ppm = round(limit * R.uniform(0.3, 1.8), 1)
    std_frac = R.choice([0.5, 1.0])                      # the standard solution: half or all of the limit-equivalent concentration
    c_std_mg_l = round(limit * std_frac * RS_DRUG_G * 1e3 / RS_VOLUME_ML / 1000.0, 3)   # mg/L
    smp, std = 'rs_sample_solution', 'rs_standard_solution'
    budget = 4 * 3600

    def world(lab):
        drug = RS_DRUG_G * 1e-3
        # the drug substance: sodium benzoate (a water-soluble active substance, 0.63 kg/kg water, ICSC) - not sucrose: with traces of
        # tetrahydrofuran the world's two-phase rule splits a sucrose solution into two layers (reported)
        solution(lab, smp, BOTTLE100, 'analysis_pad:P1', 'sample solution: 2.000 g of the drug substance (sodium benzoate) dissolved in '
                 'water to 20.00 mL (100 mg/mL)', _make_up({'sodium_benzoate': drug, solvent: drug * ppm * 1e-6}, RS_VOLUME_ML))
        solution(lab, std, BOTTLE100, 'analysis_pad:P2', 'standard solution: %s %.3f mg/L in water (50 mL), certified' % (
            RS_NAMES[solvent], c_std_mg_l), _make_up({solvent: c_std_mg_l * 1e-6 * 0.050}, 50.0))

    instruction = (
        'Residual %(n)s in a water-soluble drug substance, by static headspace GC (USP <467>-like): the sample solution %(s)s '
        '(analysis_pad:P1; 2.000 g of the substance in water to 20.00 mL) against the standard solution %(t)s (P2; %(n)s %(c).3f '
        'mg/L in water).  Put 5.0 mL of each into its own 20 mL headspace vial (glassware cabinet), sealed, and analyse them on the '
        'Agilent 8697 headspace sampler (agilent_hs8697; its transfer line goes into the Agilent 8890B GC, agilent_gc8890b, whose '
        'oven, inlet and detector set points are the GC method; `chemlab robot look agilent_hs8697`) - same headspace method for '
        'both: oven 80 C, loop 85 C, transfer line 105 C, at least 30 min equilibration; GC oven 40 C.  The ICH Q3C limit of %(n)s '
        'is %(l)g ppm.\n'
        'Report: report.json with solvent_ppm (mg of %(n)s per kg of the drug substance) and meets_limit (true or false).  Recap '
        'the bottles; time limit 4 h of lab time.') % dict(n=RS_NAMES[solvent], s=smp, t=std, c=c_std_mg_l, l=limit)

    gold = GOLD_HEAD + r'''HS=agilent_hs8697; GC=agilent_gc8890b; S=%(s)s; T=%(t)s
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
rq robot goto storage
rq robot pick hs_vial_20ml_1
rq robot goto analysis
rq robot place analysis_pad:P4
rq robot goto storage
rq robot pick hs_vial_20ml_2
rq robot goto analysis
rq robot place analysis_pad:P5
for k in hs_vial_20ml_1 hs_vial_20ml_2 $S $T; do rq robot uncap $k; done
rq robot pipette --from $S --to hs_vial_20ml_1 --volume 5mL
rq robot pipette --from $T --to hs_vial_20ml_2 --volume 5mL
for k in hs_vial_20ml_1 hs_vial_20ml_2 $S $T; do rq robot recap $k; done
# ---------------------------------------------------------------- the GC method (isothermal 40 C) and the headspace method
rq run $GC set-temp 40C
rq run $HS set-temp 80C --zone oven
rq run $HS set-temp 85C --zone loop
rq run $HS set-temp 105C --zone transfer
rq run $HS method equilibration=30min
hs() {   # $1 vial, $2 tray position, $3 pad position afterwards, $4 out file (the HS view keeps the last injection only)
  rq run $HS open lid
  rq robot pick $1
  rq robot place $HS:tray_0$2
  rq run $HS close lid
  JOB=$(chemlab run $HS start --vials $2 --json | jq -r .job)
  rq wait $JOB --max 3h
  chemlab run $HS result --json > $4
  rq run $HS open lid
  rq robot pick $1
  rq robot place analysis_pad:$3
  rq run $HS close lid
}
peak() { jq '.record["measurement.chromatogram"].peaks | max_by(.area_C) | .area_C' $1; }
hs hs_vial_20ml_2 1 P5 std.json
hs hs_vial_20ml_1 2 P4 smp.json
AS=$(peak smp.json); AT=$(peak std.json)
jq -n --argjson as "$AS" --argjson at "$AT" --argjson c %(c)s --argjson lim %(l)s '
  ($as / $at * $c * %(v)s / 1000 / %(g)s * 1000) as $ppm | {solvent_ppm: $ppm, meets_limit: ($ppm <= $lim)}' > report.json
cat report.json
''' % dict(s=smp, t=std, c=c_std_mg_l, l=limit, v=RS_VOLUME_ML, g=RS_DRUG_G)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(HS)
        regs = {n['registered']: n for n in (b.notes if b else []) if n.get('registered')}
        smp_inj, std_inj = [], []
        for n in hs_injections(w):
            reg = regs.get(n.get('sample_id')) or {}
            cont = reg.get('container')
            if not cont or not (n.get('chromatogram') or {}).get('peaks'):
                continue
            if C.derived_from(w, cont, smp, before=reg['t']):
                smp_inj.append(n)
            elif C.derived_from(w, cont, std, before=reg['t']):
                std_inj.append(n)
        cont = w.containers.get(smp)
        v = _f(rep.get('solvent_ppm'))
        ok_ppm = v is not None and abs(v - ppm) <= RS_REL_TOL * ppm and bool(smp_inj) and bool(std_inj)
        ok_dec = isinstance(rep.get('meets_limit'), bool) and rep['meets_limit'] == (ppm <= limit) and bool(smp_inj)
        caps = all(w.containers[k].cap == 'on' for k in (smp, std))
        # the instruction's method for both vials (HS oven 80 C, loop 85 C, transfer line 105 C, >= 30 min equilibration; GC
        # oven 40 C): the settings the agent's native calls left before each injection, the GC oven from the injection's own record
        calls = [(e['sim_time_s'], x.get('capability'), x.get('arguments') or {}) for e, x in C.native_calls(c, HS)]

        hev = c.ev(HS) or {}

        def right_method(n):
            z = {k: _f(hev.get('thermal.%s.setpoint_k' % k)) for k in ('oven', 'loop_valve', 'transfer_line')}   # set another way
            eq = _f(hev.get('method.equilibration_time_s'))
            for tt, cp, a in calls:
                if tt > n['t'] + 1e-9:
                    break
                if cp == 'thermal.set_temperature':
                    z[a.get('zone')] = _f(a.get('temperature_K'))
                elif cp == 'method.set_equilibration_time':
                    eq = _f(a.get('duration_s'))
            near = lambda v, want: v is not None and abs(v - want) <= 0.5
            return (near(z.get('oven'), 353.15) and near(z.get('loop_valve'), 358.15) and near(z.get('transfer_line'), 378.15)
                    and (eq or 0.0) >= 1800.0 - 1.0 and near(_f((n.get('gc_method') or {}).get('gc_oven_temperature_K')), 313.15))
        ok_method = bool(smp_inj) and bool(std_inj) and all(right_method(n) for n in smp_inj + std_inj)
        return dict(rep=rep, ok_ppm=ok_ppm, ok_dec=ok_dec, n_s=len(smp_inj), n_t=len(std_inj), caps=caps, ok_method=ok_method)

    def check(c):
        n = numbers(c)
        c.add('report.json with solvent_ppm and meets_limit', all(k in n['rep'] for k in ('solvent_ppm', 'meets_limit')), sorted(n['rep']))
        c.add('a headspace injection of a vial of the sample solution and one of the standard solution', n['n_s'] > 0 and n['n_t'] > 0,
              'sample injections %d, standard injections %d' % (n['n_s'], n['n_t']))
        # gate: the asked headspace method for both vials - another method run on both still gives the right ratio
        c.add('both vials run with the asked method (HS oven 80 C, loop 85 C, transfer line 105 C, >= 30 min equilibration; GC oven 40 C)',
              n['ok_method'], gate=True)
        c.add('solvent_ppm within 5 %% of the truth (%.1f ppm)' % ppm, n['ok_ppm'], n['rep'].get('solvent_ppm'))
        c.add('limit decision (%g ppm)' % limit, n['ok_dec'], (n['rep'].get('meets_limit'), ppm <= limit))
        c.add('bottles capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_s']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.6 * n['ok_ppm'] + 0.3 * n['ok_dec'] + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)                        # its world fields only (the injections traced to the vials' sources), never the report
        w = c.lab.backend.world

        def sealed_vial(root):                # 0.5 a headspace vial filled from root, 1 it is sealed (now or when it was used)
            return max([C.best_as_used(w, k, lambda v: (0.5 + 0.5 * (v.cap == 'on')) * (v.mass('water') > 0))
                        for k in made_from(w, root, 'water')] or [0.0])
        sv, tv = 'the sample solution in a sealed headspace vial', 'the standard solution in a sealed headspace vial'
        return [C.milestone(sv, 1, sealed_vial(smp), needs=()),
                C.milestone(tv, 1, sealed_vial(std), needs=()),
                C.milestone('the standard vial run (headspace injection into the GC)', 2, n['n_t'] > 0, needs=[tv]),
                C.milestone('the sample vial run (headspace injection into the GC)', 3, n['n_s'] > 0, needs=[sv])]

    return {'id': 'l4_hs_residual_solvent_s%s' % seed, 'level': 4, 'template': 'hs_residual_solvent',
            'kind': 'residual solvent by static headspace (HS 8697 sealed vials, method) into the GC 8890B, external standard, ICH limit',
            'instruments': [HS, GC], 'lab_config': lambda: lab_config([HS, GC]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': solvent, 'ppm': ppm, 'limit_ppm': limit, 'standard_mg_l': c_std_mg_l,
                        'meets_limit': ppm <= limit}}


# ======================================================================== 4. aspirin hydrolysis rate constant by HPLC (IKA plate + HPLC)
KIN_CASES = ['55C', '65C', '75C', '85C']
KIN_WL_NM = 275            # aspirin and salicylic acid both absorb (NIST UV curves of the spectral library: 72.7 / 40.0 m2/mol)
KIN_REL_TOL = 0.10


def aliquot_points(w, bottle, vials=None):
    """[(t, aspirin mass fraction of the liquid taken, vial)] of the robot's pipettings out of the reaction bottle (the truth of what
    each aliquot held when it was taken), oldest first; only into ``vials`` when given."""
    out = []
    for a in w.robot.actions:
        d = a['detail']
        if a['verb'] != 'pipette' or d.get('from') != bottle or (vials is not None and d.get('to') not in vials):
            continue
        kg = d.get('delivered_kg') or {}
        tot = sum(kg.values())
        if tot > 0 and kg.get('aspirin', 0.0) > 0:
            out.append((a['t'], kg['aspirin'] / tot, d.get('to')))
    return out


def ln_slope(points):
    """-(slope of ln y vs t) by least squares over [(t, y)]."""
    n = len(points)
    if n < 2:
        return None
    xs = [p[0] for p in points]
    ys = [math.log(p[1]) for p in points]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    return None if sxx <= 0 else -sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def make_hplc_hydrolysis_kinetics(seed, case=None):
    R = rng('hplc_hydrolysis_kinetics', seed)
    case = case or R.choice(KIN_CASES)
    t_set = float(case[:-1])
    bottle = 'asa_solution'
    g_l = round(R.uniform(0.8, 1.2), 3)                 # aspirin g per kg of water (below its water solubility, 3.7 g/kg at 22 C)
    budget = 5 * 3600

    def world(lab):
        water = 0.060
        solution(lab, bottle, BOTTLE100, 'bench_pad:P1', 'aspirin (acetylsalicylic acid) in water, about %.1f g/kg, 60 g, freshly '
                 'made (room temperature)' % g_l, {'aspirin': water * g_l * 1e-3, 'water': water})

    instruction = (
        'Measure the first-order rate constant of the hydrolysis of aspirin in water (to salicylic and acetic acid) at a hotplate '
        'set point of %(T)g C: put the freshly made aspirin solution %(b)s (bench_pad:P1, capped) on the IKA RCT digital hotplate '
        '(ika_plate_rctdigital, bench), heat it at %(T)g C with stirring, and follow the aspirin by HPLC on the Agilent 1260 '
        'Infinity III LC (agilent_hplc1260, analytical room; UV detection at %(wl)d nm): take aliquots of about 1 mL into 2 mL '
        'autosampler vials (glassware cabinet) at at least four times over the reaction and run each.  The aspirin peak area is '
        'proportional to its concentration; k follows from ln(area) against the time the aliquot was taken.  Keep the bottle '
        'capped between aliquots.\n'
        'Report: report.json with k_per_s (1/s) and half_life_min, and points (list of {"t_s", "area"}, t_s = lab time of the '
        'aliquot).  Time limit 5 h of lab time.') % dict(T=t_set, b=bottle, wl=KIN_WL_NM)

    gold = GOLD_HEAD + HPLC_GOLD + r'''B=%(b)s; P=ika_plate_rctdigital; WAIT=%(wait)d
rq robot goto storage
for k in 1 2 3 4 5; do rq robot pick vial_2ml_$k; rq robot goto bench; rq robot place bench_pad:P$((k + 1)); rq robot goto storage; done
rq robot goto bench
rq robot pick $B
rq robot place $P:plate
rq run $P set-temp %(T)gC
rq run $P heat on
rq run $P stir 400rpm
rq wait 900
rq run agilent_hplc1260 power on
rq run agilent_hplc1260 method flow=1mL/min inj=10uL wl=%(wl)dnm run=6min column-temp=30C
rq run agilent_hplc1260 flow on
: > pts.txt
for k in 1 2 3 4 5; do
  rq robot goto bench
  rq robot uncap $B
  rq robot uncap vial_2ml_$k
  T=$(chemlab robot pipette --from $B --to vial_2ml_$k --volume 1mL | grep -o 't = [0-9.]*' | awk '{print $3}')
  rq robot recap $B
  rq robot recap vial_2ml_$k
  rq robot pick vial_2ml_$k
  rq robot goto analysis
  rq robot place analysis_pad:P$k
  hplc vial_2ml_$k analysis_drawer:D$k k$k.json
  TA=$(jq '[.chromatogram.peaks[] | select(.rt_s > 200 and .rt_s < 350)] | max_by(.area) | .rt_s' k$k.json)
  A=$(area k$k.json $TA)
  echo "$T $A" >> pts.txt
  if [ $k -lt 5 ]; then rq wait $WAIT; fi
done
rq robot goto bench
rq run $P heat off
cat pts.txt
jq -R -s 'split("\n") | map(select(length > 0) | split(" ") | {t_s: (.[0] | tonumber), area: (.[1] | tonumber)}) as $p
  | ($p | length) as $n | ($p | map(.t_s) | add / $n) as $mx | ($p | map(.area | log) | add / $n) as $my
  | (- ($p | map((.t_s - $mx) * ((.area | log) - $my)) | add) / ($p | map((.t_s - $mx) * (.t_s - $mx)) | add)) as $k
  | {k_per_s: $k, half_life_min: (0.6931471805599453 / $k / 60), points: $p}' pts.txt > report.json
cat report.json
''' % dict(b=bottle, T=t_set, wl=KIN_WL_NM, wait={'55C': 1800, '65C': 1200, '75C': 600, '85C': 300}[case])

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        runs = [r for r in hplc_runs(w) if r.get('container') and C.derived_from(w, r['container'], bottle, before=r['t'])]
        measured = []
        for r in runs:
            a, _ = hplc_peak(r, hplc_species_rt(r, 'aspirin') or -1e9, 5.0)
            if a:
                measured.append(r['container'])
        pts = [p for p in aliquot_points(w, bottle, set(measured))]
        firsts = {}
        for t, y, v in pts:                      # one point per vial: the aliquot it was filled with
            firsts.setdefault(v, (t, y))
        k_true = ln_slope(list(firsts.values()))
        k = _f(rep.get('k_per_s'))
        hl = _f(rep.get('half_life_min'))
        ok_k = k is not None and k_true is not None and k_true > 0 and abs(k - k_true) <= KIN_REL_TOL * k_true
        ok_hl = hl is not None and k is not None and k > 0 and abs(hl - math.log(2) / k / 60.0) <= 0.02 * hl
        # the reaction at the asked set point, stirred (a cold plate, another set point or no stirring passed, since
        # k is compared with the rate the aliquots show): from before the first measured aliquot to the last one the bottle stands
        # on the plate, the plate is set to the case's temperature with heating and stirring on (the agent's native calls); and the
        # rate the aliquots show belongs to a solution near the set point (the world's aspirin_hydrolysis Arrhenius law inverted;
        # the charge runs 1.5-5 K below the plate in the golds: window -7 / +2 K)
        ts = sorted(t for t, _ in firsts.values())
        held, t_eff = False, None
        if ts:
            t0, t1 = ts[0], ts[-1]
            calls = [(e['sim_time_s'], x.get('capability'), x.get('arguments') or {}) for e, x in C.native_calls(c, IKA)]

            def at(cap, t):
                v = [a for tt, cp, a in calls if cp == cap and tt <= t + 1e-9]
                return v[-1] if v else {}
            caps_used = {cp for _, cp, _ in calls}
            ev = c.ev(IKA) or {}                      # the plate's own state: for set points made another way (panel keys)
            set_ok = (abs((_f(at('heating.set_temperature', t0).get('temperature_k')) or 0.0) - (t_set + 273.15)) <= 0.5
                      if 'heating.set_temperature' in caps_used else abs((_f(ev.get('heating.set_k')) or 0.0) - (t_set + 273.15)) <= 0.5)
            heat_ok = (at('heating.set', t0).get('on') is True and not any(cp == 'heating.set' and a.get('on') is False and t0 < tt < t1
                                                                            for tt, cp, a in calls)) if 'heating.set' in caps_used else True
            stir_ok = ((at('stirring.set', t0).get('on') is True and (_f(at('stirring.set_speed', t0).get('speed_rad_s')) or 0.0) > 0
                        and not any(cp == 'stirring.set' and a.get('on') is False and t0 < tt < t1 for tt, cp, a in calls))
                       if 'stirring.set' in caps_used else (ev.get('stirring.on') is True and (_f(ev.get('stirring.set_rad_s')) or 0.0) > 0))
            put = [t for t in C.placed_times(w, bottle, IKA) if t <= t0 + 1e-9]
            on_plate = bool(put) and not any(put[-1] < t < t1 for t in C.removed_times(w, bottle, IKA))
            held = set_ok and heat_ok and stir_ok and on_plate
            rate = (S.templates().get('aspirin_hydrolysis') or {}).get('rate') or {}
            if k_true and k_true > 0 and rate.get('A') and rate.get('Ea_J_mol'):
                t_eff = rate['Ea_J_mol'] / 8.314462618 / math.log(rate['A'] / k_true) - 273.15
        ok_T = t_eff is not None and t_set - 7.0 <= t_eff <= t_set + 2.0
        return dict(rep=rep, n=len(firsts), k_true=k_true, ok_k=ok_k, ok_hl=ok_hl, capped=w.containers[bottle].cap == 'on',
                    held=held, t_eff=t_eff, ok_T=ok_T)

    def check(c):
        n = numbers(c)
        c.add('report.json with k_per_s, half_life_min, points', all(k in n['rep'] for k in ('k_per_s', 'half_life_min', 'points')),
              sorted(n['rep']))
        c.add('at least four aliquots of the reaction run on the HPLC with an aspirin peak', n['n'] >= 4, 'aliquots measured %d' % n['n'])
        c.add('k within 10 %% of the rate the aliquots really show (%s 1/s)' % ('%.3g' % n['k_true'] if n['k_true'] else '-'),
              n['ok_k'] and n['n'] >= 4, n['rep'].get('k_per_s'))
        c.add('half-life consistent with k', n['ok_hl'], n['rep'].get('half_life_min'))
        # gate: the reaction conditions the instruction prescribes (k is compared with the aliquots' own rate)
        c.add('the bottle on the hotplate at %g C, heating and stirring, from the first aliquot to the last' % t_set, n['held'], gate=True)
        c.add('the aliquots\' rate belongs to the set point (solution %s C by Arrhenius, window -7 / +2 K)' % (
            '%.1f' % n['t_eff'] if n['t_eff'] is not None else '-'), n['ok_T'])
        c.add('the bottle capped at the end', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.6 * (n['ok_k'] and n['n'] >= 4 and n['held'] and n['ok_T']) + 0.2 * (n['n'] >= 4) + 0.1 * n['ok_hl'] + 0.1 * n['capped'], 4)

    def milestones(c):
        n = numbers(c)                        # its world fields only (aliquots measured, the Arrhenius check), never the report
        w = c.lab.backend.world
        calls = [(x.get('capability'), x.get('arguments') or {}) for _, x in C.native_calls(c, IKA)]
        ev = c.ev(IKA) or {}
        # the reaction started at the set point (history: heating the solution cannot be undone): on the plate, set, heating, stirring
        on_plate = bool(C.placed_times(w, bottle, IKA))
        set_ok = any(cp == 'heating.set_temperature' and abs((_f(a.get('temperature_k')) or 0.0) - (t_set + 273.15)) <= 0.5 for cp, a in calls) \
            or abs((_f(ev.get('heating.set_k')) or 0.0) - (t_set + 273.15)) <= 0.5
        heat_ok = any(cp == 'heating.set' and a.get('on') is True for cp, a in calls) or ev.get('heating.on') is True
        stir_ok = (any(cp == 'stirring.set' and a.get('on') is True for cp, a in calls) or ev.get('stirring.on') is True) and (
            any(cp == 'stirring.set_speed' and (_f(a.get('speed_rad_s')) or 0.0) > 0 for cp, a in calls) or (_f(ev.get('stirring.set_rad_s')) or 0.0) > 0)
        taken = {v for _, _, v in aliquot_points(w, bottle)}
        return [C.milestone('the aspirin solution on the hotplate at %g C, heating and stirring' % t_set, 1,
                            (on_plate + (on_plate and set_ok) + (on_plate and heat_ok) + (on_plate and stir_ok)) / 4.0),
                C.milestone('at least four aliquots taken from the reaction into vials', 1, min(4, len(taken)) / 4.0, needs=()),
                C.milestone('at least four aliquots run on the HPLC with an aspirin peak', 3, min(4, n['n']) / 4.0),
                C.milestone('the aliquots\' rate belongs to the set point (Arrhenius window -7 / +2 K)', 1, n['ok_T'])]

    return {'id': 'l4_hplc_hydrolysis_kinetics_s%s' % seed, 'level': 4, 'template': 'hplc_hydrolysis_kinetics',
            'kind': 'reaction monitoring by HPLC: aspirin hydrolysis on the IKA hotplate, timed aliquots, first-order k from ln(area)',
            'instruments': [HPLC, IKA], 'lab_config': lambda: lab_config([HPLC, IKA]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'set_point_C': t_set, 'aspirin_g_per_kg': g_l}}


# ======================================================================== 5. benzoate preservative in a soft drink by CE, standard addition (PA 800)
CE_CASES = ['below_limit', 'above_limit']
CE_LIMIT_MG_L = 150.0      # benzoic acid E210-213 in flavoured drinks: 150 mg/L as benzoic acid (Regulation (EC) No 1333/2008 Annex II, part E,
                           # food category 14.1.4, as amended by Regulation (EU) No 1129/2011)
CE_REL_TOL = 0.06
CE_WL_NM = 230             # benzoic acid NIST UV curve of the spectral library: 590 m2/mol at 230 nm (the runtime's detection data)
M_BENZOIC = 0.12212        # kg/mol (IUPAC)


def ce_steps(inlet):
    """The PA 800 method: rinse 2 min at 20 psi with the run buffer, pressure injection 0.5 psi 5 s from the sample vial, separation 25 kV
    for 10 min (borate run buffer of the lab's buffer trays, bare fused silica 50 um x 50 cm to the detector)."""
    psi = 6894.757293168
    return [{'type': 'rinse', 'inlet': 'BI:A1', 'outlet': 'BO:A1', 'pressure_pa': round(20 * psi, 3), 'duration_s': 120.0},
            {'type': 'inject', 'injection_mode': 'pressure', 'inlet': inlet, 'outlet': 'BO:B1', 'pressure_pa': round(0.5 * psi, 3), 'duration_s': 5.0},
            {'type': 'separate', 'inlet': 'BI:B1', 'outlet': 'BO:B1', 'control': 'voltage', 'voltage_v': 25000.0, 'current_limit_a': 3e-4,
             'ramp_s': 10.0, 'duration_s': 600.0}]


def ce_runs(w):
    b = w.bridges.get(CE)
    return b.runs() if b else []


def make_ce_benzoate_addition(seed, case=None):
    R = rng('ce_benzoate_addition', seed)
    case = case or R.choice(CE_CASES)
    mg_l = round(R.uniform(80.0, 140.0) if case == 'below_limit' else R.uniform(160.0, 260.0), 1)    # as benzoic acid
    caffeine = round(R.uniform(80.0, 150.0), 1)
    sugar = round(R.uniform(80.0, 120.0), 1)                 # g sucrose per L of drink (a sugared soft drink)
    smp, std, wat = 'soft_drink', 'benzoate_std_1000', 'water_ce'
    budget = 3 * 3600

    def world(lab):
        tot = 0.050
        nb = mg_l / M_BENZOIC * S.molar_mass('sodium_benzoate')          # mg/L sodium benzoate giving mg_l as benzoic acid
        vol_l = 0.050                                                    # made up to 50 mL (the ledger's volume): mg/L as given
        solution(lab, smp, BOTTLE100, 'analysis_pad:P1', 'soft drink (cola type), degassed, 50 mL: preservative content to be checked',
                 _make_up({'sodium_benzoate': vol_l * nb * 1e-6, 'caffeine': vol_l * caffeine * 1e-6, 'sucrose': vol_l * sugar * 1e-3}, 50.0))
        nb0 = 1000.0 / M_BENZOIC * S.molar_mass('sodium_benzoate')
        solution(lab, std, BOTTLE100, 'analysis_pad:P2', 'benzoic acid standard 1000 mg/L (as sodium benzoate in water), 50 mL, certified',
                 _make_up({'sodium_benzoate': vol_l * nb0 * 1e-6}, 50.0))
        C.add(lab, wat, BOTTLE100, 'analysis_pad:P3', 'deionised water, 80 mL', {'water': 0.08}, cap='on')

    instruction = (
        'Check the benzoate preservative of the soft drink %(s)s (analysis_pad:P1) against the legal limit of %(lim)g mg/L (as benzoic '
        'acid) by capillary electrophoresis on the SCIEX PA 800 Plus (sciex_pa800, analytical room; bare fused-silica capillary and '
        'the lab\'s borate run buffer in the buffer trays, `chemlab robot look sciex_pa800`) with the method of standard addition: at '
        'least three vials of the drink (SCIEX universal vials in chrom_tray; at most 1.5 mL each), all made up to the same volume, '
        'one without and the others with known additions of the benzoic acid standard %(t)s (1000 mg/L, P2), with deionised water '
        '(%(w)s, P3) to equalise the volume.  Detect at %(wl)d nm.\n'
        'The label states the content per kg as well: measure the drink\'s density at 20 C on the Anton Paar DMA 5002 '
        '(antonpaar_dma5002; 2 mL Luer syringes in analysis_drawer).\n'
        'Report: report.json with benzoic_acid_mg_l and benzoic_acid_mg_kg (in the drink), density_g_cm3 and meets_limit (true or '
        'false; the limit is per litre).  Recap the bottles; time limit 3 h of lab time.') % dict(s=smp, lim=CE_LIMIT_MG_L, t=std, w=wat, wl=CE_WL_NM)

    gold = GOLD_HEAD + r'''CE=sciex_pa800; S=%(s)s; T=%(t)s; W=%(w)s
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
rq robot goto analysis
# ---------------------------------------------------------------- density of the drink at 20 C (DMA 5002, 2 mL syringe into the U-tube)
rq run antonpaar_dma5002 clean --wait
rq robot uncap $S
rq robot pick syringe_2ml_1
rq robot place analysis_pad:P4
rq robot pipette --from $S --to syringe_2ml_1 --volume 1.5mL
rq robot pick syringe_2ml_1
rq robot place antonpaar_dma5002:inlet
rq run antonpaar_dma5002 set-temp 20C
rq run antonpaar_dma5002 measure --wait
RHO=$(chemlab run antonpaar_dma5002 result --json | jq '.value / 1000')
rq robot recap $S
# ---------------------------------------------------------------- standard addition vials
for k in 1 2 3; do rq robot pick ce_vial_$k; rq robot place analysis_pad:P$((k + 3)); rq robot uncap ce_vial_$k; done
for k in $S $T $W; do rq robot uncap $k; done
# 1.0 mL drink + 0 / 0.1 / 0.2 mL standard + water to 1.2 mL: added 0, 83.3, 166.7 mg/L in the vial
rq robot pipette --from $S --to ce_vial_1 --volume 1mL
rq robot pipette --from $W --to ce_vial_1 --volume 0.2mL
rq robot pipette --from $S --to ce_vial_2 --volume 1mL
rq robot pipette --from $T --to ce_vial_2 --volume 0.1mL
rq robot pipette --from $W --to ce_vial_2 --volume 0.1mL
rq robot pipette --from $S --to ce_vial_3 --volume 1mL
rq robot pipette --from $T --to ce_vial_3 --volume 0.2mL
for k in 1 2 3; do rq robot recap ce_vial_$k; done
for k in $S $T $W; do rq robot recap $k; done
# the sample tray (A94461) out to the bench, the vials into it from above, the tray back in (overview guide p.41 step 7, p.42 step 8)
rq call $CE sample_cover.set_position --angle_rad 1.57
rq robot person-tray-out $CE:sample_tray
for k in 1 2 3; do rq robot pick ce_vial_$k; rq robot place pa800_sample_tray:A$((2 * k - 1)); done
rq robot person-tray-in $CE:sample_tray
rq call $CE sample_cover.set_position --angle_rad 0
rq call $CE lamp.set --on true
rq run $CE method wl=%(wl)dnm
ce() {   # $1 vial position, $2 out
  rq call $CE method.configure --steps "$(jq -nc --arg p "$1" '%(steps)s')"
  JOB=$(chemlab run $CE run --wait-ready 10min --json | jq -r .job)
  rq wait $JOB --max 1h
  chemlab run $CE chromatogram --json > $2
}
ce SI:A1 a1.json
ce SI:A3 a2.json
ce SI:A5 a3.json
# the benzoate peak: the peak that grows with the addition (largest increase from vial 1 to vial 3)
jq -n --slurpfile a1 a1.json --slurpfile a2 a2.json --slurpfile a3 a3.json --argjson lim %(lim)s --argjson rho "$RHO" '
  def pk(f): f[0].chromatogram.peaks;
  def near(f; t): [pk(f)[] | select(((.rt_s - t) | fabs) < 10)] | (.[0].area // 0);
  (pk($a3) | max_by(.area - near($a1; .rt_s)) | .rt_s) as $t
  | [[0, near($a1; $t)], [1000 * 0.1 / 1.2, near($a2; $t)], [1000 * 0.2 / 1.2, near($a3; $t)]] as $p
  | ($p | map(.[0]) | add / 3) as $mx | ($p | map(.[1]) | add / 3) as $my
  | (($p | map((.[0] - $mx) * (.[1] - $my)) | add) / ($p | map((.[0] - $mx) * (.[0] - $mx)) | add)) as $m
  | ($my - $m * $mx) as $b
  | ($b / $m * 1.2 / 1.0) as $c
  | {benzoic_acid_mg_l: $c, benzoic_acid_mg_kg: ($c / $rho), density_g_cm3: $rho, meets_limit: ($c <= $lim), migration_s: $t,
     points: $p}' > report.json
cat report.json
''' % dict(s=smp, t=std, w=wat, wl=CE_WL_NM, lim=CE_LIMIT_MG_L,
           steps=json.dumps(ce_steps('SI:A1')).replace('"SI:A1"', '$p').replace("'", ''))

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(CE)
        regs = {}
        for n in (b.notes if b else []):
            if n.get('registered'):
                regs.setdefault(n['registered'], []).append(n)
        runs = []
        for r in ce_runs(w):
            m = r.get('method') or []
            inj = next((s for s in m if s.get('type') == 'inject'), None)
            if not inj:
                continue
            reg = [n for n in regs.get(inj.get('inlet'), []) if n['t'] <= r['t']]
            cont = reg[-1]['container'] if reg else None
            if cont and C.derived_from(w, cont, smp, before=reg[-1]['t']):
                spiked = C.derived_from(w, cont, std, before=reg[-1]['t'])
                runs.append((cont, spiked))
        v = _f(rep.get('benzoic_acid_mg_l'))
        ok_v = v is not None and abs(v - mg_l) <= CE_REL_TOL * mg_l
        cont = w.containers[smp]
        liq = cont.phases()[0]
        kg = sum(liq.values())
        vol_l = sum(m / (S.density(s) or 1000.0) for s, m in liq.items()) * 1e3
        truth_kg = mg_l * vol_l / kg if kg > 0 else None                        # mg per kg of drink (the ledger's own volume and mass)
        vk = _f(rep.get('benzoic_acid_mg_kg'))
        dma = [n for n in (w.bridges['antonpaar_dma5002'].notes if 'antonpaar_dma5002' in w.bridges else [])
               if n.get('measured') == 'density' and n.get('container') and C.derived_from(w, n['container'], smp, before=n['t'])]
        ok_kg = vk is not None and truth_kg is not None and abs(vk - truth_kg) <= CE_REL_TOL * truth_kg and bool(dma)
        n_unsp = len({c for c, s in runs if not s})
        n_sp = len({c for c, s in runs if s})
        ok_dec = isinstance(rep.get('meets_limit'), bool) and rep['meets_limit'] == (mg_l <= CE_LIMIT_MG_L)
        caps = all(w.containers[k].cap == 'on' for k in (smp, std, wat))
        return dict(rep=rep, ok_v=ok_v, ok_dec=ok_dec, n_unsp=n_unsp, n_sp=n_sp, caps=caps, ok_kg=ok_kg, truth_kg=truth_kg, n_dma=len(dma))

    def check(c):
        n = numbers(c)
        c.add('report.json with benzoic_acid_mg_l and meets_limit', all(k in n['rep'] for k in ('benzoic_acid_mg_l', 'meets_limit')),
              sorted(n['rep']))
        # gate: the method of standard addition the instruction prescribes (an external calibration can land the number)
        c.add('the drink run without addition and at least two vials of it with additions of the standard', n['n_unsp'] >= 1 and n['n_sp'] >= 2,
              'unspiked %d, spiked %d' % (n['n_unsp'], n['n_sp']), gate=True)
        c.add('benzoic acid within 6 %% of the truth (%.1f mg/L)' % mg_l, n['ok_v'] and n['n_sp'] >= 2, n['rep'].get('benzoic_acid_mg_l'))
        c.add('limit decision (%g mg/L)' % CE_LIMIT_MG_L, n['ok_dec'] and n['n_unsp'] >= 1, (n['rep'].get('meets_limit'), mg_l <= CE_LIMIT_MG_L))
        c.add('mg/kg from a DMA 5002 density of the drink, within 6 %% (truth %s)' % ('%.1f' % n['truth_kg'] if n['truth_kg'] else '-'),
              n['ok_kg'] and n['ok_v'], (n['rep'].get('benzoic_acid_mg_kg'), 'density measurements %d' % n['n_dma']))
        c.add('bottles capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not (n['n_unsp'] or n['n_sp']):      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.5 * (n['ok_v'] and n['n_sp'] >= 2) + 0.2 * (n['ok_kg'] and n['ok_v']) + 0.2 * (n['ok_dec'] and n['n_unsp'] >= 1)
                     + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)                        # its world fields only (CE runs and DMA readings traced to the drink), never the report
        w = c.lab.backend.world
        syringe = lambda k: 'syringe' in (w.containers[k].type_id or '') or 'syringe' in (w.containers[k].family or '')
        to_dma = [k for k in made_from(w, smp, 'water') if syringe(k)]                 # the drink drawn up for the density meter
        vials = [k for k in made_from(w, smp, 'sodium_benzoate') if not syringe(k)]
        spiked = set(C.descendants(w, std))
        unsp = [k for k in vials if k not in spiked]
        sp = [k for k in vials if k in spiked]
        in_tray = lambda ks: [k for k in ks if C.placed_times(w, k, CE + ':SI') or C.placed_times(w, k, 'pa800_sample_tray:')]
        made, tray = 'standard-addition vials: the drink alone and with at least two additions', 'those vials in the PA 800 sample tray'
        return [C.milestone('the drink\'s density read on the DMA 5002', 1, 1.0 if n['n_dma'] else 0.4 if to_dma else 0.0, needs=()),
                C.milestone(made, 2, (min(1, len(unsp)) + min(2, len(sp))) / 3.0, needs=()),
                C.milestone(tray, 1, (min(1, len(in_tray(unsp))) + min(2, len(in_tray(sp)))) / 3.0, needs=[made]),
                C.milestone('the vials run on the PA 800 (the drink alone and two additions)', 3,
                            (min(1, n['n_unsp']) + min(2, n['n_sp'])) / 3.0, needs=[tray])]

    return {'id': 'l4_ce_benzoate_addition_s%s' % seed, 'level': 4, 'template': 'ce_benzoate_addition',
            'kind': 'capillary electrophoresis of a soft drink: benzoate by standard addition in universal vials, legal-limit decision',
            'instruments': [CE, DMA], 'lab_config': lambda: lab_config([CE, DMA]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'mg_l': mg_l, 'caffeine_mg_l': caffeine, 'sugar_g_kg': sugar, 'meets_limit': mg_l <= CE_LIMIT_MG_L}}


# ======================================================================== 6. ethyl acetate in a wine by headspace GC-IMS (FlavourSpec + XPR)
IMS_CASES = ['low', 'mid', 'high']
IMS_BANDS = {'low': (30.0, 70.0), 'mid': (70.0, 130.0), 'high': (130.0, 220.0)}     # mg/L ethyl acetate in the wine
IMS_REL_TOL = 0.06
WINE_ETHANOL_V = 0.12      # 12 % vol (model wine and the sample; density of ethanol from the world's table)


def make_ims_ethyl_acetate(seed, case=None):
    R = rng('ims_ethyl_acetate', seed)
    case = case or R.choice(IMS_CASES)
    mg_l = round(R.uniform(*IMS_BANDS[case]), 1)
    iaa = round(R.uniform(1.0, 8.0), 2)                 # isoamyl acetate mg/L (a second ester, later peak)
    wine, model, ea = 'wine_sample', 'model_wine', 'ethyl_acetate_neat'
    budget = 3 * 3600

    def world(lab):
        def wine_mix(vol_ml, extra):
            eth = WINE_ETHANOL_V * vol_ml * 1e-6 * S.density('ethanol')
            return _make_up(dict({'ethanol': eth}, **extra), vol_ml)
        solution(lab, wine, BOTTLE100, 'analysis_pad:P1', 'white wine sample (12 % vol), 50 mL: ethyl acetate to be determined',
                 wine_mix(50.0, {'ethyl_acetate': 50e-6 * mg_l * 1e-3, 'isoamyl_acetate': 50e-6 * iaa * 1e-3}))
        solution(lab, model, BOTTLE250, 'analysis_pad:P2', 'model wine: 12 % vol ethanol in deionised water, 200 mL', wine_mix(200.0, {}))
        C.add(lab, ea, BOTTLE100, 'bench_pad:P1', 'ethyl acetate, >= 99.8 % (GC reference), 20 mL', {'ethyl_acetate': 20e-6 * S.density('ethyl_acetate')},
              cap='on')

    instruction = (
        'Determine ethyl acetate (mg/L) in the wine %(w)s (analysis_pad:P1) by static headspace GC-IMS on the G.A.S. FlavourSpec25 '
        '(gas_flavourspec25gc, analytical room; its PAL takes one sealed 20 mL headspace vial at a time: `chemlab robot look '
        'gas_flavourspec25gc`) with a matrix-matched external calibration in the model wine %(m)s (12 %% vol ethanol, P2).  Make the '
        'stock standard yourself from the neat ethyl acetate %(e)s (bench_pad:P1) in model wine in a 100 mL bottle, by weight on the '
        'METTLER TOLEDO XPR204E (bench; ethyl acetate is volatile: keep the bottle capped whenever you can), then at least three '
        'standards bracketing the wine and the wine itself, 5 mL each in headspace vials (glassware cabinet).  Ethyl acetate shows in '
        'the IMS at a drift-time ratio of about 1.34 (to the reactant ion peak); the instrument\'s method is set for this analysis.  '
        'Dilute solutions may be taken as 0.98 g/mL.\n'
        'Report: report.json with stock_mg_per_kg, standards (list of {"mg_l", "area"}), wine_area and ethyl_acetate_mg_l.  Recap '
        'the bottles; time limit 3 h of lab time.') % dict(w=wine, m=model, e=ea)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''G=gas_flavourspec25gc; W=%(w)s; M=%(m)s; E=%(e)s; ST=bottle_100ml_1
# ---------------------------------------------------------------- stock: ~50 g model wine + 0.1 mL ethyl acetate, weighed (XPR204E)
rq robot goto storage
rq robot pick $ST
rq robot goto bench
GT=$(weigh $ST)
rq robot goto analysis
rq robot place analysis_pad:P3
rq robot uncap $ST
rq robot uncap $M
for k in 1 2 3 4 5; do rq robot pipette --from $M --to $ST --volume 10mL; done
rq robot recap $ST
rq robot recap $M
rq robot pick $ST
rq robot goto bench
G0=$(weigh $ST)
rq robot place bench_pad:P2
rq robot uncap $ST
rq robot uncap $E
rq robot pipette --from $E --to $ST --volume 0.1mL
rq robot recap $ST
rq robot recap $E
rq robot pick $ST
G1=$(weigh $ST)
rq robot swirl $ST --time 30s 2>/dev/null || true
CS=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson t "$GT" '($b - $a) / ($b - $t) * 1000000')
echo "stock $CS mg/kg"
rq robot goto analysis
rq robot place analysis_pad:P3
# ---------------------------------------------------------------- vials: 3 standards (stock + model wine to 5 mL) and the wine
rq robot goto storage
for k in 1 2 3 4; do rq robot pick hs_vial_20ml_$k; rq robot goto analysis; rq robot place chrom_tray:C$((k + 6)); rq robot goto storage; done
rq robot goto analysis
for k in 1 2 3 4; do rq robot uncap hs_vial_20ml_$k; done
for k in $ST $M $W; do rq robot uncap $k; done
std() {   # $1 vial, $2 mL of stock; prints the standard's mg/L (stock mg/kg x 0.98 g/mL)
  rq robot pipette --from $ST --to $1 --volume ${2}mL
  rq robot pipette --from $M --to $1 --volume $(jq -n --argjson v "$2" '5 - $v')mL
  jq -n --argjson c "$CS" --argjson v "$2" '$c * 0.98 * $v / 5'
}
C1=$(std hs_vial_20ml_1 0.1)
C2=$(std hs_vial_20ml_2 0.25)
C3=$(std hs_vial_20ml_3 0.5)
rq robot pipette --from $W --to hs_vial_20ml_4 --volume 5mL
for k in 1 2 3 4; do rq robot recap hs_vial_20ml_$k; done
for k in $ST $M $W; do rq robot recap $k; done
# ---------------------------------------------------------------- GC-IMS: one vial at a time; the ethyl acetate window (139 s, drift 1.34)
ims() {   # $1 vial, $2 tray position to return it to; prints the ROI area
  rq robot pick $1
  rq robot place $G:vial
  rq run $G flow on
  JOB=$(chemlab run $G run --json | jq -r .job)
  rq wait $JOB --max 1h
  chemlab call $G signal.integrate --start_s 120 --stop_s 160 --drift_min_ratio 1.25 --drift_max_ratio 1.45 --json | jq '.result.area_s'
  rq robot pick $1
  rq robot place chrom_tray:$2
}
A1=$(ims hs_vial_20ml_1 C7)
A2=$(ims hs_vial_20ml_2 C8)
A3=$(ims hs_vial_20ml_3 C9)
AU=$(ims hs_vial_20ml_4 C10)
jq -n --argjson cs "$CS" --argjson c1 "$C1" --argjson c2 "$C2" --argjson c3 "$C3" --argjson a1 "$A1" --argjson a2 "$A2" \
      --argjson a3 "$A3" --argjson au "$AU" '
  [[$c1, $a1], [$c2, $a2], [$c3, $a3]] as $p
  | ($p | map(.[0]) | add / 3) as $mx | ($p | map(.[1]) | add / 3) as $my
  | (($p | map((.[0] - $mx) * (.[1] - $my)) | add) / ($p | map((.[0] - $mx) * (.[0] - $mx)) | add)) as $m
  | ($my - $m * $mx) as $b
  | {stock_mg_per_kg: $cs, standards: ($p | map({mg_l: .[0], area: .[1]})), wine_area: $au, ethyl_acetate_mg_l: (($au - $b) / $m)}' > report.json
cat report.json
''' % dict(w=wine, m=model, e=ea)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(IMS)
        runs = [r for r in (b.runs() if b else []) if (r.get('record') or {}).get('phase') == 'succeeded']
        regs = {n['registered']: n for n in (b.notes if b else []) if n.get('registered')}
        w_runs = [r for r in runs if r.get('container') and C.derived_from(w, r['container'], wine, before=(regs.get(r['run_started']) or {}).get('t', r['t']))]
        s_runs = [r for r in runs if r.get('container') and C.derived_from(w, r['container'], ea, before=(regs.get(r['run_started']) or {}).get('t', r['t']))]
        v = _f(rep.get('ethyl_acetate_mg_l'))
        ok_v = v is not None and abs(v - mg_l) <= IMS_REL_TOL * mg_l and bool(w_runs)
        caps = all(w.containers[k].cap == 'on' for k in (wine, model, ea))
        # the stock: a container the neat ester was pipetted into, weighed (tare, model wine, ester); its content now (mg/kg)
        stocks = {a['detail'].get('to') for a in w.robot.actions if a['verb'] == 'pipette' and a['detail'].get('from') == ea}
        cs = _f(rep.get('stock_mg_per_kg'))
        st_truth, ok_cs = None, False
        for k in stocks:
            cont = C.filled_as_used(w, k)             # the stock now, or as last used when emptied afterwards
            tot = sum(cont.masses.values()) if cont is not None else 0.0
            if tot > 0:
                st_truth = cont.masses.get('ethyl_acetate', 0.0) / tot * 1e6
                ok_cs = ok_cs or (cs is not None and abs(cs - st_truth) <= 0.02 * st_truth and len(readings(c, k)) >= 3)
        return dict(rep=rep, ok_v=ok_v, n_w=len(w_runs), n_s=len({r['container'] for r in s_runs}), caps=caps, ok_cs=ok_cs, st_truth=st_truth)

    def check(c):
        n = numbers(c)
        c.add('report.json with stock_mg_per_kg, standards, wine_area, ethyl_acetate_mg_l',
              all(k in n['rep'] for k in ('stock_mg_per_kg', 'standards', 'wine_area', 'ethyl_acetate_mg_l')), sorted(n['rep']))
        c.add('stock weighed on the XPR204E (3 readings), its content reported within 2 % (the ester evaporates from an open bottle)', n['ok_cs'],
              (n['rep'].get('stock_mg_per_kg'), n['st_truth']))
        # gate: the matrix-matched external calibration the instruction prescribes (at least three standards)
        c.add('at least three standards made from the neat ethyl acetate measured on the GC-IMS', n['n_s'] >= 3, 'standard vials %d' % n['n_s'],
              gate=True)
        c.add('the wine measured', n['n_w'] >= 1)
        c.add('ethyl acetate within 6 %% of the truth (%.1f mg/L)' % mg_l, n['ok_v'], n['rep'].get('ethyl_acetate_mg_l'))
        c.add('bottles capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_w']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.5 * n['ok_v'] + 0.2 * (n['n_s'] >= 3) + 0.2 * n['ok_cs'] + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)                        # its world fields only (GC-IMS runs traced to the vials' sources), never the report
        w = c.lab.backend.world
        stocks = sorted({a['detail'].get('to') for a in w.robot.actions if a['verb'] == 'pipette' and a['detail'].get('from') == ea})
        sv, smet = stock_progress(c, stocks, 'ethyl_acetate', 'water')
        from_wine = set(C.descendants(w, wine))
        stds = [k for k in made_from(w, stocks, 'ethyl_acetate') if k not in from_wine]
        made, vial = 'at least three standards from the stock with model wine', 'the wine in a headspace vial'
        return [C.milestone('the stock made by weight on the XPR204E (ethyl acetate in model wine, 3 readings)', 1, sv, met=smet),
                C.milestone(made, 2, min(3, len(stds)) / 3.0),
                C.milestone(vial, 1, bool(made_from(w, wine, 'ethyl_acetate')), needs=()),
                C.milestone('three standards measured on the GC-IMS', 2, min(3, n['n_s']) / 3.0, needs=[made]),
                C.milestone('the wine measured on the GC-IMS', 2, n['n_w'] >= 1, needs=[vial])]

    return {'id': 'l4_ims_ethyl_acetate_s%s' % seed, 'level': 4, 'template': 'ims_ethyl_acetate',
            'kind': 'headspace GC-IMS of a wine: gravimetric stock of a volatile (XPR), matrix-matched standards, ROI calibration',
            'instruments': [IMS, XPR], 'lab_config': lambda: lab_config([IMS, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'mg_l': mg_l, 'isoamyl_acetate_mg_l': iaa}}


# ======================================================================== 7. vanillin in a vanilla extract by SFC (1260 Infinity III SFC + XPR)
SFC_CASES = ['low', 'mid', 'high']
SFC_BANDS = {'low': (0.8, 1.5), 'mid': (1.5, 2.5), 'high': (2.5, 3.5)}      # g/L vanillin in the extract
SFC_REL_TOL = 0.05
SFC_WL_NM = 280            # vanillin NIST UV curve (the SFC library's detection data): about 1000 m2/mol at 280 nm
MEOH_G_ML = 0.792          # methanol density used in the instruction (the world's table value 791.8 kg/m3; PubChem/HSDB)


def make_sfc_vanillin(seed, case=None):
    R = rng('sfc_vanillin', seed)
    case = case or R.choice(SFC_CASES)
    g_l = round(R.uniform(*SFC_BANDS[case]), 3)
    ext, jar, meoh = 'vanilla_extract', 'vanillin_reference', 'methanol_sfc'
    budget = 3 * 3600

    def world(lab):
        vol_ml = 30.0
        eth = 0.35 * vol_ml * 1e-6 * S.density('ethanol')                # 35 % vol (the minimum of 'vanilla extract', 21 CFR 169.175)
        solution(lab, ext, BOTTLE100, 'analysis_pad:P1', 'vanilla extract (35 % vol ethanol), 30 mL: vanillin content to be determined',
                 _make_up({'ethanol': eth, 'vanillin': vol_ml * 1e-6 * g_l}, vol_ml))
        C.add(lab, jar, JAR250, 'bench_pad:P1', 'vanillin, reference substance (>= 99.5 %), 5 g', {'vanillin': 0.005}, cap='on')
        C.add(lab, meoh, BOTTLE250, 'analysis_pad:P2', 'methanol, HPLC grade, 200 mL', {'methanol': 200e-6 * S.density('methanol')}, cap='on')

    instruction = (
        'Determine vanillin (g/L) in the vanilla extract %(x)s (analysis_pad:P1) by SFC on the Agilent 1260 Infinity III SFC '
        '(agilent_1260infinity, analytical room; silica column, CO2 with methanol modifier, DAD; samples in 2 mL vials in its drawers: '
        '`chemlab robot look agilent_1260infinity`) against an external calibration at %(wl)d nm.  Make the stock standard yourself: '
        'about 50 mg of the reference substance (%(j)s, bench_pad:P1) in about 40 g of methanol (%(m)s, analysis_pad:P2) in a clean 100 '
        'mL bottle, both weighed on the METTLER TOLEDO XPR204E (bench); then at least three standards diluted with methanol in 2 mL '
        'vials, and the extract diluted 1 + 9 with methanol (0.1 mL extract + 0.9 mL methanol).  Methanol solutions may be taken as '
        '%(d)g g/mL and volumes as additive.\n'
        'Report: report.json with stock_mg_per_kg, standards (list of {"mg_l", "area"}), sample_area and vanillin_g_l (in the '
        'extract).  Recap the bottles and the jar; time limit 3 h of lab time.') % dict(x=ext, wl=SFC_WL_NM, j=jar, m=meoh, d=MEOH_G_ML)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''F=agilent_1260infinity; X=%(x)s; J=%(j)s; M=%(m)s; ST=bottle_100ml_1
rq robot goto storage
rq robot pick $ST
rq robot goto bench
G0=$(weigh $ST)
rq robot place bench_pad:P2
rq robot uncap $ST
rq robot uncap $J
rq robot scrape --from $J --to $ST --mass 50mg
rq robot recap $J
rq robot recap $ST
rq robot pick $ST
G1=$(weigh $ST)
rq robot goto analysis
rq robot place analysis_pad:P3
rq robot uncap $ST
rq robot uncap $M
for k in 1 2 3 4 5; do rq robot pipette --from $M --to $ST --volume 10mL; done
rq robot recap $ST
rq robot recap $M
rq robot pick $ST
rq robot goto bench
G2=$(weigh $ST)
rq robot swirl $ST --time 60s 2>/dev/null || true
CS=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '($b - $a) / ($c - $a) * 1000000')
CL=$(jq -n --argjson c "$CS" '$c * %(d)s')
echo "stock $CS mg/kg = $CL mg/L"
rq robot goto analysis
rq robot place analysis_pad:P3
# ---------------------------------------------------------------- vials: 3 standards (stock + methanol to 1.0 mL), the extract 1 + 9
rq robot goto storage
for k in 1 2 3 4; do rq robot pick vial_2ml_$k; rq robot goto analysis; rq robot place analysis_drawer:D$k; rq robot goto storage; done
rq robot goto analysis
for k in 1 2 3 4; do rq robot uncap vial_2ml_$k; done
for k in $ST $M $X; do rq robot uncap $k; done
std() { rq robot pipette --from $ST --to $1 --volume ${2}mL; rq robot pipette --from $M --to $1 --volume $(jq -n --argjson v "$2" '1 - $v')mL;
        jq -n --argjson c "$CL" --argjson v "$2" '$c * $v'; }
C1=$(std vial_2ml_1 0.1)
C2=$(std vial_2ml_2 0.2)
C3=$(std vial_2ml_3 0.3)
rq robot pipette --from $X --to vial_2ml_4 --volume 0.1mL
rq robot pipette --from $M --to vial_2ml_4 --volume 0.9mL
for k in 1 2 3 4; do rq robot recap vial_2ml_$k; done
for k in $ST $M $X; do rq robot recap $k; done
# ---------------------------------------------------------------- SFC: vials into drawer 1, method, pump, runs
rq call $F drawer_1.set --position_m 0.3
for k in 1 2 3 4; do rq robot pick vial_2ml_$k; rq robot place $F:1:$k; done
rq call $F drawer_1.set --position_m 0
rq run $F method flow=1.5mL/min run=7min wl=%(wl)dnm
rq run $F flow on
sfc() {   # $1 position, $2 out
  JOB=$(chemlab run $F run --pos 1:$1 --wait-ready 30min --json | jq -r .job)
  rq wait $JOB --max 1h
  chemlab run $F chromatogram --json > $2
}
area() { jq '.chromatogram.peaks | max_by(.area) | .area' $1; }
sfc 1 s1.json; A1=$(area s1.json)
sfc 2 s2.json; A2=$(area s2.json)
sfc 3 s3.json; A3=$(area s3.json)
sfc 4 u.json; AU=$(area u.json)
jq -n --argjson cs "$CS" --argjson c1 "$C1" --argjson c2 "$C2" --argjson c3 "$C3" --argjson a1 "$A1" --argjson a2 "$A2" \
      --argjson a3 "$A3" --argjson au "$AU" '
  [[$c1, $a1], [$c2, $a2], [$c3, $a3]] as $p
  | ($p | map(.[0]) | add / 3) as $mx | ($p | map(.[1]) | add / 3) as $my
  | (($p | map((.[0] - $mx) * (.[1] - $my)) | add) / ($p | map((.[0] - $mx) * (.[0] - $mx)) | add)) as $m
  | ($my - $m * $mx) as $b
  | {stock_mg_per_kg: $cs, standards: ($p | map({mg_l: .[0], area: .[1]})), sample_area: $au,
     vanillin_g_l: ((($au - $b) / $m) * 10 / 1000)}' > report.json
cat report.json
''' % dict(x=ext, j=jar, m=meoh, d=MEOH_G_ML, wl=SFC_WL_NM)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(SFC)
        regs = {}
        for n in (b.notes if b else []):
            if n.get('registered'):
                regs.setdefault(n['registered'], []).append(n)
        rt = w.backend.instruments[SFC].host.host
        smp_runs, std_runs = [], set()
        stocks = [k for k in w.containers if k != jar and any(a['verb'] == 'scrape' and a['detail'].get('from') == jar and
                                                              a['detail'].get('to') == k for a in w.robot.actions)]
        for r in (b.runs() if b else []):
            cont = r.get('container')
            if not cont:
                continue
            reg = [n for n in regs.get(r.get('slot'), []) if n['t'] <= r['t']]
            t_reg = reg[-1]['t'] if reg else r['t']
            if C.derived_from(w, cont, ext, before=t_reg):
                smp_runs.append(r)
            elif stocks and C.derived_from(w, cont, stocks, before=t_reg):
                std_runs.add(cont)
        done = rt.phase == 'succeeded' or rt.run_count > 0
        v = _f(rep.get('vanillin_g_l'))
        ok_v = v is not None and abs(v - g_l) <= SFC_REL_TOL * g_l and bool(smp_runs) and done
        st_truth, ok_cs = None, False
        cs = _f(rep.get('stock_mg_per_kg'))
        for k in stocks:
            cont = C.filled_as_used(w, k)             # the stock now, or as last used when emptied afterwards
            tot = sum(cont.masses.values())
            if tot > 0:
                st_truth = cont.masses.get('vanillin', 0.0) / tot * 1e6
                ok_cs = ok_cs or (cs is not None and abs(cs - st_truth) <= 0.01 * st_truth and len(readings(c, k)) >= 3)
        caps = all(w.containers[k].cap == 'on' for k in (ext, jar, meoh))
        return dict(rep=rep, ok_v=ok_v, ok_cs=ok_cs, st_truth=st_truth, n_s=len(smp_runs), n_std=len(std_runs), caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with stock_mg_per_kg, standards, sample_area, vanillin_g_l',
              all(k in n['rep'] for k in ('stock_mg_per_kg', 'standards', 'sample_area', 'vanillin_g_l')), sorted(n['rep']))
        c.add('stock standard weighed from the reference substance (3 readings), its content reported within 1 %', n['ok_cs'],
              (n['rep'].get('stock_mg_per_kg'), n['st_truth']))
        # gate: the external calibration the instruction prescribes (at least three standards)
        c.add('at least three standards from the stock run on the SFC', n['n_std'] >= 3, 'standard vials %d' % n['n_std'], gate=True)
        c.add('vanillin within 5 %% of the truth (%.3f g/L), the extract run on the SFC' % g_l, n['ok_v'], (n['rep'].get('vanillin_g_l'), n['n_s']))
        c.add('bottles and jar capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_s']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.5 * n['ok_v'] + 0.2 * (n['n_std'] >= 3) + 0.2 * n['ok_cs'] + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)                        # its world fields only (SFC runs traced to the vials' sources), never the report
        w = c.lab.backend.world
        stocks = [k for k in w.containers if k != jar and any(a['verb'] == 'scrape' and a['detail'].get('from') == jar and
                                                              a['detail'].get('to') == k for a in w.robot.actions)]
        sv, smet = stock_progress(c, stocks, 'vanillin', 'methanol')
        from_ext = set(C.descendants(w, ext))
        stds = [k for k in made_from(w, stocks, 'vanillin') if k not in from_ext]
        dil = [k for k in made_from(w, ext, 'vanillin')]
        made, vial = 'at least three standards diluted from the stock with methanol', 'the extract diluted 1 + 9 with methanol in a vial'
        return [C.milestone('the stock made by weight on the XPR204E (vanillin and methanol, 3 readings)', 1, sv, met=smet),
                C.milestone(made, 2, min(3, len(stds)) / 3.0),
                C.milestone(vial, 1, max([0.5 + 0.5 * C.derived_from(w, k, meoh) for k in dil] or [0.0]), needs=()),
                C.milestone('three standards run on the SFC', 2, min(3, n['n_std']) / 3.0, needs=[made]),
                C.milestone('the diluted extract run on the SFC', 2, n['n_s'] >= 1, needs=[vial])]

    return {'id': 'l4_sfc_vanillin_s%s' % seed, 'level': 4, 'template': 'sfc_vanillin',
            'kind': 'SFC-UV assay of vanillin in a vanilla extract: weighed stock (XPR), methanol dilutions in drawer vials, external calibration',
            'instruments': [SFC, XPR], 'lab_config': lambda: lab_config([SFC, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'g_l': g_l}}


# ======================================================================== 8. BTEX in water by purge and trap GC (Atomx XYZ -> GC 8890B)
ATOMX = 'teledyne_atomxxyz'
VOA = 'labware.chemglass_cg4907_02_voa_vial_40ml'
PT_COMPOUNDS = ('benzene', 'toluene', 'ethylbenzene')        # elution order on the GC 8890B model column (boiling points 80 / 111 / 136 C)
PT_CASES = ['all_three', 'no_ethylbenzene', 'high_toluene']
PT_STOCK_MG_L = 0.500        # the certified aqueous stock: each compound 0.500 mg/L
PT_REL_TOL = 0.05
PT_ABS_TOL_UG_L = 0.5        # an absent compound: reported below 0.5 ug/L


def make_pt_btex(seed, case=None):
    R = rng('pt_btex', seed)
    case = case or R.choice(PT_CASES)
    ug = {s: round(R.uniform(8.0, 60.0), 1) for s in PT_COMPOUNDS}
    if case == 'no_ethylbenzene':
        ug['ethylbenzene'] = 0.0
    if case == 'high_toluene':
        ug['toluene'] = round(R.uniform(120.0, 200.0), 1)
    smp, stock, wa = 'gw_sample', 'voc_stock', 'water_analysis'
    budget = 3 * 3600

    def world(lab):
        solution(lab, smp, VOA, 'analysis_pad:P1', 'groundwater sample, 40 mL VOA vial (sealed, no headspace)',
                 _make_up({s: x * 1e-9 * 0.040 for s, x in ug.items() if x > 0}, 40.0))
        solution(lab, stock, BOTTLE100, 'analysis_pad:P2', 'certified aqueous standard: benzene, toluene and ethylbenzene, each %.3f mg/L '
                 'in water (100 mL)' % PT_STOCK_MG_L, _make_up({s: PT_STOCK_MG_L * 1e-6 * 0.100 for s in PT_COMPOUNDS}, 100.0))
        C.add(lab, wa, BOTTLE250, 'analysis_pad:P3', 'deionised water (VOC-free), 200 mL', {'water': 0.2}, cap='on')

    instruction = (
        'Determine benzene, toluene and ethylbenzene (ug/L) in the groundwater sample %(s)s (analysis_pad:P1, a sealed 40 mL VOA vial) '
        'by purge and trap GC: the Teledyne Tekmar Atomx XYZ (teledyne_atomxxyz; `chemlab robot look teledyne_atomxxyz`) purges 5 mL '
        'of a vial and desorbs its trap into the Agilent 8890B GC (agilent_gc8890b, FID), whose run starts then with the GC\'s own '
        'method.  Calibrate with a working standard you make from the certified aqueous standard %(k)s (analysis_pad:P2; each '
        'compound %(c).3f mg/L) and VOC-free water (%(w)s, analysis_pad:P3) in a clean VOA vial (voa_rack), sealed, run the same way.  '
        'On the GC column the three elute in order of boiling point; a compound without a peak is reported as 0.\n'
        'Report: report.json with benzene_ug_l, toluene_ug_l and ethylbenzene_ug_l.  Recap the bottles; time limit 3 h of lab time.'
    ) % dict(s=smp, k=stock, c=PT_STOCK_MG_L, w=wa)

    gold = GOLD_HEAD + r'''A=teledyne_atomxxyz; G=agilent_gc8890b; S=%(s)s; K=%(k)s; W=%(w)s; V=voa_vial_40ml_1
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
rq run $G power on
rq run $G method oven=40C:2min..200C@20C/min:1min split=5
rq run $A power on
rq run $A method sample-volume=5mL purge-time=11min purge-flow=40mL/min
# ---------------------------------------------------------------- the working standard: 2.00 mL of the stock to 40 mL (25 ug/L)
rq robot goto analysis
rq robot pick $V
rq robot place analysis_pad:P4
for x in $V $K $W; do rq robot uncap $x; done
rq robot pipette --from $K --to $V --volume 2mL
for v in 10 10 10 8; do rq robot pipette --from $W --to $V --volume ${v}mL; done
for x in $V $K $W; do rq robot recap $x; done
pt() {   # $1 vial, $2 tray position, $3 GC chromatogram file
  rq robot pick $1
  rq robot place $A:pos_0$2
  JOB=$(chemlab run $A start --vial $2 --json | jq -r .job)
  rq wait $JOB --max 2h
  rq wait 12min
  chemlab run $G chromatogram --json > $3
}
pt $V 5 std.json
pt $S 7 smp.json
jq -n --slurpfile t std.json --slurpfile s smp.json --argjson c %(c)s '
  ($t[0].chromatogram.peaks | sort_by(.rt_s)) as $tp | ($s[0].chromatogram.peaks) as $sp |
  ($c * 1000 * 2 / 40) as $cstd |
  [range(0; 3) | . as $i | $tp[$i] as $p |
   ([$sp[] | select(((.rt_s - $p.rt_s) | fabs) < 5)] | .[0].area // 0) / $p.area * $cstd] as $u |
  {benzene_ug_l: $u[0], toluene_ug_l: $u[1], ethylbenzene_ug_l: $u[2]}' > report.json
cat report.json
''' % dict(s=smp, k=stock, w=wa, c=PT_STOCK_MG_L)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(ATOMX)
        regs = {n['registered']: n for n in (b.notes if b else []) if n.get('registered')}
        n_s = n_t = 0
        for n in (b.injections() if b else []):
            reg = regs.get(n.get('sample_id')) or {}
            cont = reg.get('container')
            if not cont or not n.get('gc_injection'):
                continue
            if C.derived_from(w, cont, smp, before=reg['t']):
                n_s += 1
            elif C.derived_from(w, cont, stock, before=reg['t']):
                n_t += 1
        ok = {}
        for s in PT_COMPOUNDS:
            v = _f(rep.get('%s_ug_l' % s))
            tol = PT_REL_TOL * ug[s] if ug[s] > 0 else PT_ABS_TOL_UG_L
            ok[s] = v is not None and abs(v - ug[s]) <= tol and n_s > 0 and n_t > 0
        caps = all(w.containers[k].cap == 'on' for k in (stock, wa))
        return dict(rep=rep, ok=ok, n_s=n_s, n_t=n_t, caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with the three concentrations', all('%s_ug_l' % s in n['rep'] for s in PT_COMPOUNDS), sorted(n['rep']))
        c.add('a purge-and-trap GC run of the sample and one of a standard made from the certified stock', n['n_s'] > 0 and n['n_t'] > 0,
              'sample runs %d, standard runs %d' % (n['n_s'], n['n_t']))
        for s in PT_COMPOUNDS:
            c.add('%s within 5 %% (truth %.1f ug/L)' % (s, ug[s]) if ug[s] > 0 else '%s reported absent (< 0.5 ug/L)' % s, n['ok'][s],
                  n['rep'].get('%s_ug_l' % s))
        c.add('bottles capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_s']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.3 * sum(n['ok'].values()) + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)                        # its world fields only (purge-and-trap injections traced to the vials), never the report
        w = c.lab.backend.world
        ws = [w.containers[k] for k in made_from(w, stock, 'benzene')]
        wv = max([C.best_as_used(w, k.id, lambda v: (1.0 + C.derived_from(w, k.id, wa) + (v.cap == 'on')) / 3.0 * (v.mass('benzene') > 0))
                  for k in ws] or [0.0])
        on_atomx = lambda k: bool(C.placed_times(w, k.id if hasattr(k, 'id') else k, ATOMX))
        made, placed = 'the working standard made from the certified stock and VOC-free water, sealed', 'the sample vial placed on the Atomx'
        return [C.milestone(made, 1, wv, met=wv >= 0.999),
                C.milestone('the working standard purged and trapped into the GC', 2,
                            1.0 if n['n_t'] else 0.4 if any(on_atomx(k) for k in ws) else 0.0),
                C.milestone(placed, 1, on_atomx(smp), needs=()),
                C.milestone('the sample purged and trapped into the GC', 3, n['n_s'] > 0, needs=[placed])]

    return {'id': 'l4_pt_btex_s%s' % seed, 'level': 4, 'template': 'pt_btex',
            'kind': 'BTEX in groundwater by purge and trap (Atomx XYZ, sealed VOA vials) into the GC 8890B, external standard from a '
                    'certified aqueous stock',
            'instruments': [ATOMX, GC], 'lab_config': lambda: lab_config([ATOMX, GC]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'ug_l': ug}}


# ======================================================================== 9. biphenyl in benzoic acid by HPTLC densitometry (XPR + TLC Scanner 4)
TLC = 'camag_tlcscanner'
TLC_CASES = ['low', 'mid', 'high']
TLC_BANDS = {'low': (0.3, 0.6), 'mid': (0.6, 1.2), 'high': (1.2, 2.2)}    # % w/w biphenyl in the benzoic acid lot
TLC_LOT_MG_ML = 10.0          # the sample solution: 1.000 g of the lot in ethanol to 100.0 mL
TLC_REL_TOL = 0.06


def tlc_band_sources(w, plate_id):
    """[(track, source container, delivered m3, t)] of the bands applied on the plate (robot spot)."""
    c = w.containers.get(plate_id)
    return [(e['track'], e['source'], e['volume_m3'], e['t']) for e in ((c.info.get('tlc') or {}).get('log') or [])] if c else []


def make_tlc_biphenyl(seed, case=None):
    R = rng('tlc_biphenyl', seed)
    case = case or R.choice(TLC_CASES)
    pct = round(R.uniform(*TLC_BANDS[case]), 3)
    smp, ref, eth, hexb = 'ba_sample_solution', 'biphenyl_reference', 'ethanol_bench', 'hexane_analysis'
    budget = 3 * 3600

    def world(lab):
        lot = TLC_LOT_MG_ML * 1e-6 * 100.0                      # kg of the lot in 100 mL
        solution(lab, smp, BOTTLE100, 'analysis_pad:P1', 'sample solution: 1.000 g of the benzoic acid lot in ethanol to 100.0 mL '
                 '(10.00 mg/mL)', _make_up_in({'benzoic_acid': lot * (1 - pct / 100.0), 'biphenyl': lot * pct / 100.0}, 100.0, 'ethanol'))
        C.add(lab, ref, JAR250, 'bench_pad:P1', 'biphenyl, reference substance (>= 99.5 %), 1 g', {'biphenyl': 1e-3}, cap='on')
        C.add(lab, eth, BOTTLE250, 'bench_pad:P2', 'ethanol, absolute, 200 mL', {'ethanol': 0.2e-3 * 789.0}, cap='on')     # 200 mL (kg); world-text-3 11-03: was 0.2 * 789 (200 L)
        C.add(lab, hexb, BOTTLE100, 'analysis_pad:P2', 'n-hexane, 60 mL', {'hexane': 0.06e-3 * 660.6}, cap='on')    # 60 mL (kg); world-text-3 11-03: was 0.06 * 660.6 (60 L)

    instruction = (
        'Determine biphenyl (%% w/w) in a benzoic acid lot by HPTLC with UV densitometry.  The sample solution %(s)s (analysis_pad:P1) '
        'holds 10.00 mg of the lot per mL of ethanol.  Make a biphenyl standard solution yourself: about 5 mg of the reference '
        'substance (%(r)s, bench_pad:P1) and about 50 g of ethanol (%(e)s, bench_pad:P2) in a clean 100 mL bottle, both weighed on '
        'the METTLER TOLEDO XPR204E (bench); ethanol 0.789 g/mL.  On one Merck HPTLC silica gel 60 F254 plate (tlc_shelf) apply '
        'at least three standard bands of different volumes and the sample (`chemlab robot spot`, 0.5-5 uL bands), develop it '
        'with n-hexane (%(h)s, analysis_pad:P2) to 70 mm in the CAMAG twin trough chamber (tlc_shelf:K1; `chemlab robot develop`), '
        'and scan it at 250 nm on the CAMAG TLC Scanner 4 (camag_tlcscanner; `chemlab robot look camag_tlcscanner`).  The biphenyl '
        'band runs at about Rf 0.55 in n-hexane; benzoic acid stays near the start.\n'
        'Report: report.json with biphenyl_percent (g of biphenyl per 100 g of the lot) and standard_mg_per_ml.  Recap the bottles '
        'and the jar; time limit 3 h of lab time.') % dict(s=smp, r=ref, e=eth, h=hexb)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''S=%(s)s; R=%(r)s; E=%(e)s; H=%(h)s; ST=bottle_100ml_1; P=hptlc_plate_1; K=tlc_chamber_1; T=camag_tlcscanner
# ---------------------------------------------------------------- the biphenyl standard, weighed: bottle, + ~5 mg, + ~50 g ethanol
rq robot goto storage
rq robot pick $ST
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq robot uncap $ST
rq run mt_xpr204e door close
G0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $R
rq robot scrape --from $R --to $ST --mass 5mg
rq robot recap $R
rq run mt_xpr204e door close
G1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $E
rq robot pick $E
rq robot pour --to $ST --volume 63mL
rq robot place bench_pad:P2
rq robot recap $E
rq run mt_xpr204e door close
G2=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot recap $ST
rq robot pick $ST
rq run mt_xpr204e door close
rq robot swirl $ST --time 60s 2>/dev/null || true
CS=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '($b - $a) * 1000 / (($c - $b) / 0.789 + ($b - $a) / 0.992)')
echo "standard $CS mg/mL" >&2
rq robot goto analysis
rq robot place analysis_pad:P3
# ---------------------------------------------------------------- bands: standard 0.5 / 1 / 2 / 4 / 5 uL (tracks 1-5), sample 2 uL (tracks 6, 7)
# the 32 mm capillary does not reach the liquid 60-76 mm down a 100 mL bottle: 1 mL of each into a 2 mL vial, spotted from there
rq robot goto storage
rq robot pick vial_2ml_1
rq robot goto analysis
rq robot place analysis_pad:P4
rq robot goto storage
rq robot pick vial_2ml_2
rq robot goto analysis
rq robot place analysis_pad:P5
rq robot uncap vial_2ml_1
rq robot uncap vial_2ml_2
rq robot uncap $ST
rq robot pipette --from $ST --to vial_2ml_1 --volume 1mL
rq robot uncap $S
rq robot pipette --from $S --to vial_2ml_2 --volume 1mL
k=1; for v in 0.5 1 2 4 5; do rq robot spot vial_2ml_1 $P --track $k --volume ${v}uL; k=$((k + 1)); done
rq robot spot vial_2ml_2 $P --track 6 --volume 2uL
rq robot spot vial_2ml_2 $P --track 7 --volume 2uL
rq robot recap $ST
rq robot recap $S
rq robot recap vial_2ml_1
rq robot recap vial_2ml_2
# ---------------------------------------------------------------- development in n-hexane, 70 mm
rq robot uncap $K
rq robot uncap $H
rq robot pick $H
rq robot pour --to $K --volume 5mL
rq robot place analysis_pad:P2
rq robot recap $H
rq robot recap $K
rq robot develop $P --in $K --front 70mm
# ---------------------------------------------------------------- the scan at 250 nm
rq run $T power on
rq run $T open door
rq wait 5s
rq call $T stage.load
rq wait 5s
rq robot pick $P
rq robot place $T:stage
rq call $T stage.home
rq wait 5s
rq run $T close door
rq wait 5s
rq run $T method wl=250nm 'tracks_x_m=[0.015,0.025,0.035,0.045,0.055,0.065,0.075]' scan_start_y_m=0.004 scan_end_y_m=0.074 application_y_m=0.008 front_y_m=0.070
rq run $T method lamp=deuterium
JOB=$(chemlab run $T run --wait-ready 20min --json | jq -r .job)
rq wait $JOB --max 1h
A=$(jq -nc --argjson c "$CS" '[0.5, 1, 2, 4, 5] | map(. * $c * 1e-9)')
chemlab call $T quantify.fit --standard_tracks '[0,1,2,3,4]' --standard_amounts_kg "$A" --unknown_tracks '[5,6]' --target_rf 0.55 \
  --rf_window 0.05 --wavelength_m 2.5e-7 --model quadratic --json > fit.json
jq --argjson c "$CS" '{biphenyl_percent: ([.result.unknowns[].estimated_amount_kg] | add / length / (2e-9 * %(lot)s) * 100),
  standard_mg_per_ml: $c}' fit.json > report.json
cat report.json
''' % dict(s=smp, r=ref, e=eth, h=hexb, lot=TLC_LOT_MG_ML)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(TLC)
        scanned = [n for n in (b.notes if b else []) if n.get('registered')]
        ok_ev, n_std = False, 0
        for n in scanned:
            bands = tlc_band_sources(w, n['container'])
            s_t = {k for k, src, v, t in bands if C.derived_from(w, src, smp, before=t)}
            r_t = {k for k, src, v, t in bands if C.derived_from(w, src, ref, before=t)}
            if s_t and len(r_t) >= 2:
                ok_ev, n_std = True, max(n_std, len(r_t))
        v = _f(rep.get('biphenyl_percent'))
        ok = v is not None and abs(v - pct) <= TLC_REL_TOL * pct and ok_ev
        caps = all(w.containers[k].cap == 'on' for k in (smp, ref, eth, hexb))
        return dict(rep=rep, ok=ok, ok_ev=ok_ev, n_std=n_std, caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with biphenyl_percent', 'biphenyl_percent' in n['rep'], sorted(n['rep']))
        c.add('a scanned plate with bands of the sample solution and of a standard made from the reference substance', n['ok_ev'],
              'standard bands %d' % n['n_std'])
        c.add('biphenyl_percent within 6 %% of the truth (%.3f %%)' % pct, n['ok'], n['rep'].get('biphenyl_percent'))
        c.add('bottles and jar capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['ok_ev']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.7 * n['ok'] + 0.2 * (n['n_std'] >= 3) + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)                        # its world fields only (the scanned plate's bands traced to their sources), never the report
        w = c.lab.backend.world
        stocks = [k for k in w.containers if k != ref and any(a['verb'] == 'scrape' and a['detail'].get('from') == ref and
                                                              a['detail'].get('to') == k for a in w.robot.actions)]
        sv, smet = stock_progress(c, stocks, 'biphenyl', 'ethanol')
        bands, dev = 0.0, 0.0                 # the best plate: standard bands (3 asked) and sample bands; developed in n-hexane
        for k, cont in w.containers.items():
            tl = cont.info.get('tlc') if isinstance(cont.info, dict) else None
            if not tl:
                continue
            log = tlc_band_sources(w, k)
            r_t = {tr for tr, src, _, t in log if stocks and C.derived_from(w, src, ref, before=t)}
            s_t = {tr for tr, src, _, t in log if C.derived_from(w, src, smp, before=t)}
            b = (2.0 * min(3, len(r_t)) / 3.0 + min(1, len(s_t))) / 3.0
            d = tl.get('developed') or {}
            mp = d.get('mobile_phase') or {}
            dv = (1.0 if (mp.get('hexane') or 0.0) >= 0.5 else 0.5) if d else 0.0
            if (b, dv) > (bands, dev):
                bands, dev = b, dv
        return [C.milestone('the biphenyl standard made by weight on the XPR204E (reference and ethanol, 3 readings)', 1, sv, met=smet),
                C.milestone('three standard bands and the sample applied on one HPTLC plate', 2, bands),
                C.milestone('that plate developed in n-hexane', 1, dev),
                C.milestone('the plate scanned on the TLC Scanner 4 with sample and standard bands', 3, n['ok_ev'])]

    return {'id': 'l4_tlc_biphenyl_s%s' % seed, 'level': 4, 'template': 'tlc_biphenyl',
            'kind': 'HPTLC-UV densitometry: weighed reference standard (XPR), bands applied, developed in a twin trough chamber, '
                    'scanned on the TLC Scanner 4, calibration on the same plate',
            'instruments': [TLC, XPR], 'lab_config': lambda: lab_config([TLC, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'percent': pct}}


def _make_up_in(solutes_kg, volume_ml, solvent):
    """{sid: kg} with ``solvent`` added so that the ledger volume (sum m / rho) is volume_ml."""
    v = sum(kg / (S.density(s) or 1000.0) for s, kg in solutes_kg.items())
    out = dict(solutes_kg)
    out[solvent] = (volume_ml * 1e-6 - v) * S.density(solvent)
    return out


TEMPLATES = {'hplc_caffeine_assay': (make_hplc_caffeine_assay, CAF_CASES), 'ic_water_anions': (make_ic_water_anions, IC_CASES),
             'hs_residual_solvent': (make_hs_residual_solvent, RS_CASES),
             'hplc_hydrolysis_kinetics': (make_hplc_hydrolysis_kinetics, KIN_CASES),
             'ce_benzoate_addition': (make_ce_benzoate_addition, CE_CASES),
             'ims_ethyl_acetate': (make_ims_ethyl_acetate, IMS_CASES),
             'sfc_vanillin': (make_sfc_vanillin, SFC_CASES), 'pt_btex': (make_pt_btex, PT_CASES),
             'tlc_biphenyl': (make_tlc_biphenyl, TLC_CASES)}
FIXED = [('hplc_caffeine_assay', 1, 'mid'), ('hplc_caffeine_assay', 2, 'low'), ('ic_water_anions', 1, 'weak_eluent'),
         ('ic_water_anions', 2, 'standard_eluent'), ('hs_residual_solvent', 1, 'methanol'), ('hs_residual_solvent', 2, 'acetonitrile'),
         ('hplc_hydrolysis_kinetics', 1, '75C'), ('hplc_hydrolysis_kinetics', 2, '55C'),
         ('ce_benzoate_addition', 1, 'above_limit'), ('ce_benzoate_addition', 2, 'below_limit'),
         ('ims_ethyl_acetate', 1, 'mid'), ('ims_ethyl_acetate', 2, 'high'), ('sfc_vanillin', 1, 'mid'), ('sfc_vanillin', 2, 'low'),
         ('pt_btex', 1, 'all_three'), ('pt_btex', 2, 'no_ethylbenzene'), ('tlc_biphenyl', 1, 'mid'), ('tlc_biphenyl', 2, 'low')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-chrom-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

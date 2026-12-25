"""Level 4: elemental and quantitative analysis on the bridges of world/bridges_quant.py - Shimadzu TOC-L,
ICPE-9800, ICPMS-2030 (helpers for b2digest's pd_residue), Thermo Orbitrap Exploris, Milestone DMA-80, Analytik Jena multi X 2500 -
with the METTLER TOLEDO XPR204E for weighing, the Mettler MP70 for melting points and the Metrohm 914 for pH.

All quant_analyzer instruments belong to a held-out class (rl/data/splits.json): these templates are TEST-ONLY (multi-step tasks on an
unseen class).

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid):

* ``toc_water`` - total organic carbon of a concentrated aqueous process stream on the TOC-L: the sample is diluted by mass on the
  XPR204E (the TOC-L calibration from the lab's certified 1000 mg/L KHP standard, Supelco Certipur 1.09017, covers 20-100 mg C/L),
  the instrument calibrated from dilutions of the standard, the diluted sample measured.  Cases: 'carbonate' - a hard-water stream
  (bicarbonate) with non-volatile organic acids: TOC is measured as NPOC (TC would include the inorganic carbon); 'solvent' - a
  deionised-water stream with a volatile solvent (toluene) and acetic acid, no carbonate: TOC = TC (NPOC sparging strips the
  toluene).  The right method changes with the case; the seed sets the concentrations.
* ``icp_wastewater`` - Cu and Zn of an acidified waste water on the ICPE-9800 against a working standard prepared from NIST SRM 3114 /
  3168a: 'direct' (inside the calibration) or 'dilute' (above it: dilute by mass on the XPR204E with 2 % HNO3 first).
* ``exact_mass_confirm`` - identity of a product by exact mass on the Orbitrap Exploris (mass calibration first, <= 3 ppm) plus its
  melting point on the MP70: 'aspirin' (the product is acetylsalicylic acid) or 'hydrolysed' (it is salicylic acid).
* ``hg_water`` - total mercury of a water on the DMA-80 (NIST SRM 2448 standards of the default lab, a weighed aliquot in a quartz
  boat): 'direct' or 'dilute' (above the calibration: dilute by mass first).
* ``aox_water`` - AOX of a waste water on the multi X 2500 (APU column method, DIN EN ISO 9562): acidify with HNO3 in the fume
  hood, check pH < 2 on the 914, calibrate with three 4-chlorophenol standards; 'direct' or 'dilute' (above the calibration the
  coulometric end point is not reached: dilute by mass in a 100 mL beaker on the XPR204E first).  Inorganic chloride (NaCl) is a
  distractor the nitrate wash removes.

Checkers read the truth: the bridges' registration and measurement notes (each measured solution traced to the container it came
from: labtasks.common.derived_from), the ledger, the balance readings of the request log (l4_workflows.readings) and the agent's
report file.  ``score`` is 0 on a safety event, without a report, or without a measurement of the sample (a guess scores 0).
"""
import math
import random

from ..world import bridges_quant as BQ
from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, readings, safe

TOC, XPR, ICPMS, ICPE, AAS, OT = 'shimadzu_tocl', 'mt_xpr204e', 'shimadzu_icpms2030', 'shimadzu_icpe9800', 'jena_contraa800', \
    'thermo_orbitrapexploris'
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
BOTTLE500 = 'labware.duran_gl45_500ml_clear'

# Supelco Certipur TOC standard 1.09017: potassium hydrogen phthalate in water, 1000 mg/L TOC (990-1010 mg/L, +-10 mg/L, traceable
# to NIST SRM 84L), 100 mL HDPE bottle (product page sigmaaldrich.com/product/mm/109017, accessed 2026-10-28).  The lab keeps it in a
# 100 mL DURAN bottle (stated: no 100 mL HDPE bottle in the catalog).
TOC_STD_ID = 'certipur_toc_1000'
TOC_STD = {'id': TOC_STD_ID, 'name': 'Supelco Certipur TOC standard 1000 mg/L (KHP), 1.09017',
           'certified_carbon_mg_per_l': {'NPOC': 1000.0},
           'evidence': 'Supelco/Merck Certipur 1.09017 product page: TOC 990-1010 mg/L, uncertainty +-10 mg/L, traceable to NIST SRM 84L '
                       '(potassium hydrogen phthalate); certified reference of the TOC-L calibration'}


def rng(name, seed):
    return random.Random('l4quant:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


def into(w, cid, verbs=('pipette', 'pour', 'scrape', 'fill-to-mark')):
    """l4_digest.into (imported when called: l4_digest imports this module while it builds its tasks)."""
    from .l4_digest import into as f
    return f(w, cid, verbs)


def made_from(w, src, diluent):
    """l4_digest.made_from (imported when called)."""
    from .l4_digest import made_from as f
    return f(w, src, diluent)


def dilution_progress(c, src, diluents, exclude=()):
    """Milestone reading of a dilution by mass of container src: (filled, weighed) of the best container the robot filled
    from src - filled: 0.5 with src in it, 1 with a diluent added after; weighed: the share of the three readings of a dilution
    by mass (tare / with src / with the diluent) taken with that container alone on a balance pan (request log)."""
    w = c.lab.backend.world
    best = (0.0, 0.0)
    for k in sorted(w.containers):
        if k == src or k in exclude:
            continue
        ins = into(w, k)
        t_s = [t for t, _, frm, kg in ins if frm == src and kg]
        if not t_s:
            continue
        t_d = [t for t, _, frm, kg in ins if frm in diluents and kg and t > t_s[0]]
        rd = [r['t'] for r in readings(c, k) if r['gross_kg'] is not None]
        tare = any(r < t_s[0] for r in rd)
        mid = any(t_s[-1] < r < (t_d[0] if t_d else float('inf')) for r in rd)
        full = bool(t_d) and any(r > t_d[-1] for r in rd)
        best = max(best, (0.5 + 0.5 * bool(t_d), (tare + mid + full) / 3.0))
    return best


def solution_masses(volume_m3, solutes_kg_m3):
    """{sid: kg} of an aqueous solution of volume_m3 with the given solute mass concentrations (kg/m3): water fills the rest of the
    volume at the world's densities (ledger volume = sum m/rho) - so that the ledger's liquid volume is the stated volume."""
    out = {sid: c * volume_m3 for sid, c in solutes_kg_m3.items() if c > 0}
    v_sol = sum(kg / (S.density(sid) or 1000.0) for sid, kg in out.items())
    out['water'] = max(0.0, volume_m3 - v_sol) * (S.density('water') or 997.0)
    return out


def add_toc_standard(lab, where='analysis_pad:P1'):
    """The certified TOC standard (100 mL of 1000 mg C/L as KHP), registered with the TOC-L as reference TOC_STD_ID."""
    from ..world import elements as E
    fc = E.mass_fractions('potassium_hydrogen_phthalate')['C']
    c = C.add(lab, 'toc_std_1000', BOTTLE100, where,
              'Supelco Certipur TOC standard 1000 mg/L (potassium hydrogen phthalate in water), 1.09017; reference id %s on the TOC-L, '
              'certified 1000 mg C/L' % TOC_STD_ID, solution_masses(1e-4, {'potassium_hydrogen_phthalate': 1.0 / fc}), cap='on')
    c.info['dissolved'] = {'potassium_hydrogen_phthalate'}
    c.info['reference'] = dict(TOC_STD)
    return c


GOLD_FUNCS = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
gross() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
# put the held container in the tube slot $2 of instrument $1, measure, read the record id / result, take the tube back to the rack $3
measure_toc() {   # $1 tube, $2 kind, $3 rack position -> prints the result json
  rq robot pick $1
  rq robot place shimadzu_tocl:$2
  rq run shimadzu_tocl measure --wait
  chemlab run shimadzu_tocl result --json | jq -c .result
  rq robot pick $1
  rq robot place quant_rack:$3
}
'''


# ======================================================================== 1. TOC of a process stream (TOC-L + XPR204E)
TOC_CASES = ('carbonate', 'solvent')
TOC_REL_TOL = 0.06           # tolerance of the reported TOC (calibration from a +-1 % standard, gravimetric dilution, NDIR noise)


def make_toc_water(seed, case=None):
    R = rng('toc_water', seed)
    case = case or R.choice(TOC_CASES)
    budget = 3 * 3600
    if case == 'carbonate':
        sa = round(R.uniform(0.6, 1.4), 3)          # salicylic acid g/L (non-volatile, 61 % C)
        ac = round(R.uniform(0.4, 1.2), 3)          # acetic acid g/L
        hco3 = round(R.uniform(1.0, 2.5), 3)        # sodium bicarbonate g/L (IC 0.14-0.36 g C/L)
        solutes = {'salicylic_acid': sa, 'acetic_acid': ac, 'sodium_bicarbonate': hco3}
        desc = ('a rinse stream made up with hard (bicarbonate-rich) well water; its organic load is non-volatile organic acids from '
                'an aspirin work-up')
        expect = (700, 1700)
    else:
        tol = round(R.uniform(0.20, 0.40), 3)       # toluene g/L (below its water solubility 0.52 g/L; purgeable)
        ac = round(R.uniform(0.8, 1.6), 3)
        solutes = {'toluene': tol, 'acetic_acid': ac}
        desc = 'a rinse stream made up with deionised water (no carbonate); it carries dissolved solvent residues (toluene, acetic acid)'
        expect = (500, 950)
    smp, dw = 'process_water', 'water_di'
    truth = {}

    def world(lab):
        c = C.add(lab, smp, BOTTLE100, 'bench_pad:P1', 'process water sample, 100 mL: %s' % desc, solution_masses(1e-4, solutes), cap='on')
        c.info['dissolved'] = {s for s in solutes if s != 'toluene'}
        C.add(lab, dw, BOTTLE500, 'bench_pad:P2', 'deionised water (TOC < 0.1 mg/L), 400 mL', {'water': 0.4}, cap='on')
        C.add(lab, 'water_di_2', BOTTLE250, 'analysis_pad:P2', 'deionised water (TOC < 0.1 mg/L), 200 mL', {'water': 0.2}, cap='on')
        add_toc_standard(lab)
        parts, v, _, _ = BQ.carbon_parts(c)
        truth.update(toc=(parts['NPOC'] + parts['POC']) * 1000.0, ic=parts['IC'] * 1000.0, npoc=parts['NPOC'] * 1000.0)

    instruction = (
        'Determine the total organic carbon (TOC, mg C per L) of the process water %(s)s (bench_pad:P1, 100 mL): %(d)s.  Use the '
        'Shimadzu TOC-L (shimadzu_tocl, analytical room) and choose the measurement mode the sample needs.  The TOC is expected '
        'between about %(lo)d and %(hi)d mg C/L, the TOC-L calibration covers 20-100 mg C/L: dilute the sample by mass on the '
        'METTLER TOLEDO XPR204E (bench) with deionised water (%(w)s, bench_pad:P2; more at analysis_pad:P2) - a dilute aqueous solution '
        'may be taken as 1 g/mL - and calibrate the TOC-L from dilutions of the lab\'s certified TOC standard (toc_std_1000, '
        'analysis_pad:P1, 1000 mg C/L, reference id %(ref)s; its dilution factors are the calibration levels).  Sample tubes (15 and '
        '50 mL) are in quant_rack.\n'
        'Report: report.json with toc_mg_c_per_l (of the undiluted sample), mode (the TOC-L mode you quantified with: NPOC, TC or '
        'TOC) and dilution_factor.  Recap the bottles; time limit 3 h of lab time.') % dict(s=smp, d=desc, lo=expect[0], hi=expect[1],
                                                                                            w=dw, ref=TOC_STD_ID)
    mode = 'NPOC' if case == 'carbonate' else 'TC'
    channel = mode
    gold = GOLD_HEAD + GOLD_FUNCS + r'''S=%(s)s; DW=%(w)s; DW2=water_di_2; STD=toc_std_1000; T=qtube50_1
# ---------------------------------------------------------------- gravimetric dilution of the sample (XPR204E at the bench)
rq robot goto analysis
rq robot pick $T
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq robot uncap $T
rq run mt_xpr204e door close
G0=$(gross)
rq run mt_xpr204e door open
# the tube leans in the ErgoClip basket 15 mm off the pan centre; the pipette goes in through the top door (slid by hand)
rq run mt_xpr204e door open --side top
rq robot uncap $S
rq robot pipette --from $S --to $T --volume %(vs)smL
rq robot recap $S
rq run mt_xpr204e door close --side top
rq run mt_xpr204e door close
G1=$(gross)
rq run mt_xpr204e door open
rq robot uncap $DW
rq robot pick $DW
rq robot pour --to $T --volume %(vw)smL
rq robot place bench_pad:P2
rq robot recap $DW
rq run mt_xpr204e door close
G2=$(gross)
DF=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '($c - $a) / ($b - $a)')
echo "dilution factor $DF" >&2
rq run mt_xpr204e door open
rq robot recap $T
rq robot pick $T
rq run mt_xpr204e door close
rq robot goto analysis
rq robot place quant_rack:Q13
rq robot uncap $T
# ---------------------------------------------------------------- standards from the certified 1000 mg C/L stock (10 mL each)
rq robot uncap $STD
rq robot uncap $DW2
for k in 1 2 3 4; do rq robot uncap qtube15_$k; done
rq robot pipette --from $DW2 --to qtube15_1 --volume 10mL
std() { rq robot pipette --from $STD --to $1 --volume $2mL; rq robot pipette --from $DW2 --to $1 --volume $3mL; }
std qtube15_2 0.2 9.8
std qtube15_3 0.5 9.5
std qtube15_4 1.0 9.0
rq robot recap $STD
rq robot recap $DW2
# ---------------------------------------------------------------- TOC-L: %(mode)s mode, blank, three standards, curve, sample
rq run shimadzu_tocl method mode=%(mode)s
measure_toc qtube15_1 blank Q1 > /dev/null
R2=$(measure_toc qtube15_2 standard Q2 | jq -r .record_id)
R3=$(measure_toc qtube15_3 standard Q3 | jq -r .record_id)
R4=$(measure_toc qtube15_4 standard Q4 | jq -r .record_id)
rq run shimadzu_tocl calibrate cal_%(lc)s --from $R2,$R3,$R4 --reference %(ref)s --levels 50,20,10 --channel %(ch)s
rq run shimadzu_tocl use-curve cal_%(lc)s
C=$(measure_toc $T sample Q13 | jq '.concentrations_kg_m3.%(ch)s * 1000')
rq robot recap $T
jq -n --argjson c "$C" --argjson df "$DF" '{toc_mg_c_per_l: ($c * $df), mode: "%(mode)s", dilution_factor: $df}' > report.json
cat report.json
''' % dict(s=smp, w=dw, mode=mode, lc=mode.lower(), ch=channel, ref=TOC_STD_ID,
           vs='1' if case == 'carbonate' else '2', vw='30' if case == 'carbonate' else '28')

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(TOC)
        regs = {n['registered']: n for n in (b.notes if b else []) if n.get('registered')}
        samples, stds = [], []
        for n in (b.records() if b else []):
            reg = regs.get(n.get('sample')) or {}
            cont, t = n.get('container'), reg.get('t', n['t'])
            if not cont:
                continue
            if n.get('kind') == 'sample' and C.derived_from(w, cont, smp, before=t):
                samples.append((n, reg))
            elif n.get('kind') == 'standard' and C.derived_from(w, cont, 'toc_std_1000', before=t):
                stds.append((n, reg))
        modes = {((n.get('result') or {}).get('mode')) for n, _ in samples}
        right_mode = ('NPOC' in modes) if case == 'carbonate' else ('TC' in modes or 'TOC' in modes)
        toc = _f(rep.get('toc_mg_c_per_l'))
        ok_toc = toc is not None and truth.get('toc') and abs(toc / truth['toc'] - 1.0) <= TOC_REL_TOL
        rmode = str(rep.get('mode') or '').upper()
        ok_rmode = rmode == mode or (case == 'solvent' and rmode == 'TOC')
        # the dilution: the reported factor against the true one of a measured diluted sample (carbon of the bottle / of the tube)
        df = _f(rep.get('dilution_factor'))
        true_df = []
        for n, reg in samples:
            ck = reg.get('carbon_kg_m3') or {}
            tc = sum(ck.values())
            if tc > 0 and truth.get('toc'):
                true_df.append((truth['toc'] + truth['ic']) / (tc * 1000.0))
        ok_df = df is not None and any(abs(df / x - 1.0) <= 0.03 for x in true_df)
        weighed = len(readings(c)) >= 3
        return dict(rep=rep, samples=len(samples), stds=len(stds), right_mode=right_mode, ok_toc=bool(ok_toc), ok_rmode=ok_rmode,
                    ok_df=ok_df, weighed=weighed, caps=all(w.containers[k].cap == 'on' for k in (smp, dw, 'toc_std_1000')))

    def check(c):
        n = numbers(c)
        c.add('report.json with toc_mg_c_per_l, mode, dilution_factor', all(k in n['rep'] for k in ('toc_mg_c_per_l', 'mode',
                                                                                                  'dilution_factor')), sorted(n['rep']))
        c.add('the diluted sample measured on the TOC-L', n['samples'] >= 1, n['samples'])
        c.add('the TOC-L calibrated with at least three standards made from the certified TOC standard', n['stds'] >= 3, n['stds'])
        c.add('the sample measured in the mode its matrix needs (%s)' % mode, n['right_mode'], gate=True)
        c.add('the reported mode is that mode', n['ok_rmode'], n['rep'].get('mode'))      # a list of all modes passed
        c.add('the dilution weighed on the XPR204E (at least 3 readings) and the factor reported within 3 %', n['weighed'] and n['ok_df'])
        c.add('TOC within %d %% of the truth (%.0f mg C/L)' % (round(TOC_REL_TOL * 100), truth.get('toc') or 0), n['ok_toc'],
              n['rep'].get('toc_mg_c_per_l'))
        c.add('bottles recapped', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['samples'] < 1:
            return 0.0
        return round(0.45 * n['ok_toc'] + 0.2 * (n['right_mode'] and n['ok_rmode']) + 0.15 * (n['stds'] >= 3) +
                     0.1 * (n['ok_df'] and n['weighed']) + 0.1 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        filled, weighed = dilution_progress(c, smp, (dw, 'water_di_2'))
        made = set(made_from(w, 'toc_std_1000', 'water_di_2')) | set(made_from(w, 'toc_std_1000', dw))
        m_dil, m_std, m_cal = ('sample diluted with deionised water in a tube', 'three standards made from the certified TOC standard',
                               'TOC-L calibrated: three standards from the certified standard measured')
        return [C.milestone(m_dil, 1, filled, needs=()),
                C.milestone('the dilution weighed on the XPR204E (tare, sample, total)', 1, weighed),
                C.milestone(m_std, 1, len(made) / 3.0, needs=()),
                C.milestone(m_cal, 1.5, n['stds'] / 3.0),
                C.milestone('the diluted sample measured on the TOC-L in the mode its matrix needs (%s)' % mode, 2,
                            1.0 if n['right_mode'] else 0.5 * (n['samples'] >= 1), needs=[m_dil, m_cal])]

    return {'id': 'l4_toc_water_s%s' % seed, 'level': 4, 'template': 'toc_water',
            'kind': 'TOC of a process stream: gravimetric dilution (XPR), TOC-L calibration from a certified KHP standard, NPOC vs TC by matrix',
            'instruments': [TOC, XPR], 'lab_config': lambda: lab_config([TOC, XPR]), 'world': world, 'instruction': instruction,
            'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget, 'test_only': True,
            'variant': {'seed': seed, 'case': case, 'solutes_g_per_l': solutes, 'truth': truth}}


# ======================================================================== 2. Cu and Zn in a rinse water (ICPE-9800 + XPR204E)
# The lab's mixed working standard, prepared by mass from NIST SRM 3114 (Cu, certified 10.003 mg/g, lot 240131; 13 % HNO3) and
# SRM 3168a (Zn, 10.007 mg/g, lot 120629) - NIST certificates of analysis (tsapps.nist.gov/srmext/certificates/3114.pdf, 3168a.pdf);
# NIST recommends working standards of 10-100 mg/kg made by mass ("Instructions for use").  Zn is booked as its chloride (the world
# has no zinc nitrate; stated).
CUZN_ID = 'cuzn_ws_100'
CUZN = {'id': CUZN_ID, 'name': 'Cu / Zn working standard 100.0 mg/kg each (from NIST SRM 3114 and 3168a)',
        'certified_mg_per_kg': {'Cu': 100.0, 'Zn': 100.0},
        'evidence': 'lab working standard prepared by mass from NIST SRM 3114 (Cu 10.003 mg/g) and SRM 3168a (Zn 10.007 mg/g); '
                    'certified reference of the ICP calibrations'}
ICP_CASES = ('direct', 'dilute')
ICP_REL_TOL = 0.05


def _salt_kg(element_kg, sid, el):
    from ..world import elements as E
    return element_kg / E.mass_fractions(sid)[el]


def add_cuzn_standard(lab, where='analysis_pad:P1'):
    m = 0.1                                                   # kg of solution (100 mL bottle)
    masses = {'copper_nitrate': _salt_kg(100e-6 * m, 'copper_nitrate', 'Cu'), 'zinc_chloride': _salt_kg(100e-6 * m, 'zinc_chloride', 'Zn'),
              'nitric_acid': 0.02 * m}
    masses['water'] = m - sum(masses.values())
    c = C.add(lab, 'cuzn_ws', BOTTLE100, where, 'Cu / Zn working standard, 100.0 mg/kg each in 2 %% HNO3 (by mass from NIST SRM 3114 and '
              '3168a); reference id %s on the ICP and AAS instruments' % CUZN_ID, masses, cap='on')
    c.info['dissolved'] = {'copper_nitrate', 'zinc_chloride', 'nitric_acid'}
    c.info['reference'] = dict(CUZN)
    return c


def add_acid(lab, cid, where, kg=0.4):
    c = C.add(lab, cid, BOTTLE500, where, 'dilution acid: 2 %% HNO3 in deionised water (trace-metal grade), %d mL' % round(kg * 1000),
              {'water': 0.98 * kg, 'nitric_acid': 0.02 * kg}, cap='on')
    c.info['dissolved'] = {'nitric_acid'}
    return c


def icp_records(world, iid, root=None, kind=None):
    """[(measured note, registration note)] of an ICP / AAS bridge, oldest first, optionally only of solutions derived from root."""
    b = world.bridges.get(iid)
    if b is None:
        return []
    regs = {n['registered']: n for n in b.notes if n.get('registered')}
    out = []
    for n in b.records():
        reg = regs.get(n.get('sample')) or {}
        if kind and n.get('kind') != kind:
            continue
        if root is not None and not (n.get('container') and C.derived_from(world, n['container'], root, before=reg.get('t', n['t']))):
            continue
        out.append((n, reg))
    return out


GOLD_ICP = r'''meas_icp() {   # $1 instrument, $2 tube, $3 kind, $4 rack position -> prints the newest record id
  rq robot pick $2
  rq robot place $1:$3
  rq run $1 measure --wait
  chemlab run $1 records --json | jq -r '.record_ids[-1]'
  rq robot pick $2
  rq robot place quant_rack:$4
}
'''


def make_icp_wastewater(seed, case=None):
    R = rng('icp_wastewater', seed)
    case = case or R.choice(ICP_CASES)
    budget = 3 * 3600
    if case == 'direct':
        cu, zn = round(R.uniform(1.5, 8.0), 3), round(R.uniform(1.2, 8.0), 3)            # mg/L
    else:
        cu, zn = round(R.uniform(45.0, 150.0), 2), round(R.uniform(30.0, 120.0), 2)
    smp, acid, acid2 = 'rinse_water', 'acid_2pct', 'acid_2pct_bench'
    truth = {}

    def world(lab):
        V = 2.5e-4
        masses = {'copper_sulfate': _salt_kg(cu * 1e-3 * V, 'copper_sulfate', 'Cu'), 'zinc_chloride': _salt_kg(zn * 1e-3 * V, 'zinc_chloride', 'Zn'),
                  'nitric_acid': 0.01 * 0.25}
        masses.update(solution_masses(V - sum(m / (S.density(s) or 1000.0) for s, m in masses.items()), {}))
        c = C.add(lab, smp, BOTTLE250, 'bench_pad:P1', 'electroplating rinse water, acidified with HNO3 (1 %), 250 mL', masses, cap='on')
        c.info['dissolved'] = {'copper_sulfate', 'zinc_chloride', 'nitric_acid'}
        add_cuzn_standard(lab)
        add_acid(lab, acid, 'analysis_pad:P2')
        add_acid(lab, acid2, 'bench_pad:P2', 0.2)
        conc, v, _ = BQ.solution_concentrations(c)
        truth.update(cu=conc.get('Cu', 0.0) * 1000.0, zn=conc.get('Zn', 0.0) * 1000.0)

    instruction = (
        'Determine copper and zinc (mg/L) in the rinse water %(s)s (bench_pad:P1, 250 mL) by ICP-OES on the Shimadzu ICPE-9800 '
        '(shimadzu_icpe9800, analytical room; Cu 324.754 nm and Zn 213.857 nm, its current method).  Calibrate between 1 and 10 mg/L '
        'with dilutions of the lab\'s working standard cuzn_ws (analysis_pad:P1, 100.0 mg/kg Cu and Zn, reference id %(ref)s; its '
        'dilution factors are the calibration levels) in the dilution acid %(a)s (analysis_pad:P2) - a dilute aqueous solution may be '
        'taken as 1 g/mL.  If the sample is above the calibrated range, dilute it by mass on the METTLER TOLEDO XPR204E (bench) with '
        'the acid %(a2)s (bench_pad:P2).  Sample tubes (15 and 50 mL) are in quant_rack.\n'
        'Report: report.json with cu_mg_per_l and zn_mg_per_l (of the rinse water as received) and dilution_factor (1 if not diluted).  '
        'Recap the bottles; time limit 3 h of lab time.') % dict(s=smp, ref=CUZN_ID, a=acid, a2=acid2)
    if case == 'direct':
        prep = r'''rq robot goto bench
rq robot pick $S
rq robot goto analysis
rq robot place analysis_pad:P3
rq robot uncap qtube15_5
rq robot uncap $S
rq robot pipette --from $S --to qtube15_5 --volume 10mL
rq robot recap $S
DF=1
T=qtube15_5; TPOS=Q5
'''
    else:
        prep = r'''rq robot goto analysis
rq robot pick qtube50_1
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq robot uncap qtube50_1
rq run mt_xpr204e door close
G0=$(gross)
rq run mt_xpr204e door open
rq robot uncap $S
# the tube stands in the ErgoClip basket on the pan; the pipette goes in through the top door (slid by hand)
rq run mt_xpr204e door open --side top
rq robot pipette --from $S --to qtube50_1 --volume 1mL
rq run mt_xpr204e door close --side top
rq robot recap $S
rq run mt_xpr204e door close
G1=$(gross)
rq run mt_xpr204e door open
rq robot uncap $A2
rq robot pick $A2
rq robot pour --to qtube50_1 --volume 30mL
rq robot place bench_pad:P2
rq robot recap $A2
rq run mt_xpr204e door close
G2=$(gross)
DF=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '($c - $a) / ($b - $a)')
rq run mt_xpr204e door open
rq robot pick qtube50_1
rq run mt_xpr204e door close
rq robot goto analysis
rq robot place quant_rack:Q13
T=qtube50_1; TPOS=Q13
'''
    gold = GOLD_HEAD + GOLD_FUNCS + GOLD_ICP + (r'''S=%(s)s; A=%(a)s; A2=%(a2)s; STD=cuzn_ws; I=shimadzu_icpe9800
''' + prep + r'''# ---------------------------------------------------------------- standards 1, 5, 10 mg/L (10 mL in 15 mL tubes) and the acid blank
rq robot uncap $STD
rq robot uncap $A
for k in 1 2 3 4; do rq robot uncap qtube15_$k; done
rq robot pipette --from $A --to qtube15_1 --volume 10mL
std() { rq robot pipette --from $STD --to $1 --volume $2mL; rq robot pipette --from $A --to $1 --volume $3mL; }
std qtube15_2 0.1 9.9
std qtube15_3 0.5 9.5
std qtube15_4 1.0 9.0
rq robot recap $STD
rq robot recap $A
# ---------------------------------------------------------------- ICPE-9800: blank, standards, curve, sample
meas_icp $I qtube15_1 blank Q1 > /dev/null
R2=$(meas_icp $I qtube15_2 standard Q2)
R3=$(meas_icp $I qtube15_3 standard Q3)
R4=$(meas_icp $I qtube15_4 standard Q4)
rq run $I calibrate cuzn --from $R2,$R3,$R4 --reference %(ref)s --levels 100,20,10
rq run $I use-curve cuzn
meas_icp $I $T sample $TPOS > /dev/null
chemlab run $I result --json > icp.json
rq robot recap $T
jq --argjson df "$DF" '[.result.concentrations[] | {(.element): (.concentration_kg_m3 * 1000 * $df)}] | add
  | {cu_mg_per_l: .Cu, zn_mg_per_l: .Zn, dilution_factor: $df}' icp.json > report.json
cat report.json
''') % dict(s=smp, a=acid, a2=acid2, ref=CUZN_ID)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        samples = icp_records(w, ICPE, smp, 'sample')
        stds = icp_records(w, ICPE, 'cuzn_ws', 'standard')
        cu_r, zn_r, df = _f(rep.get('cu_mg_per_l')), _f(rep.get('zn_mg_per_l')), _f(rep.get('dilution_factor'))
        ok_cu = cu_r is not None and abs(cu_r / truth['cu'] - 1.0) <= ICP_REL_TOL
        ok_zn = zn_r is not None and abs(zn_r / truth['zn'] - 1.0) <= ICP_REL_TOL
        true_df = [truth['cu'] / (reg['kg_m3'].get('Cu', 0.0) * 1000.0) for _, reg in samples if (reg.get('kg_m3') or {}).get('Cu')]
        in_range = [n for n, _ in samples if all(r.get('concentration_kg_m3') is not None for r in (n.get('result') or []))]
        ok_df = df is not None and any(abs(df / x - 1.0) <= 0.03 for x in true_df)
        weighed = len(readings(c)) >= 3
        caps = all(w.containers[k].cap == 'on' for k in (smp, 'cuzn_ws', acid))
        return dict(rep=rep, samples=len(samples), quantified=len(in_range), stds=len(stds), ok_cu=ok_cu, ok_zn=ok_zn, ok_df=ok_df,
                    weighed=weighed, caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with cu_mg_per_l, zn_mg_per_l, dilution_factor', all(k in n['rep'] for k in ('cu_mg_per_l', 'zn_mg_per_l',
                                                                                                     'dilution_factor')), sorted(n['rep']))
        c.add('the ICPE-9800 calibrated with at least three standards made from the working standard', n['stds'] >= 3, n['stds'])
        c.add('the sample (or its dilution) measured inside the calibrated range', n['quantified'] >= 1, n['samples'])
        c.add('the dilution factor reported within 3 %%%s' % (' and the dilution weighed on the XPR204E' if case == 'dilute' else ''),
              n['ok_df'] and (n['weighed'] or case == 'direct'))
        c.add('Cu within 5 %% of the truth (%.3f mg/L)' % truth.get('cu', 0), n['ok_cu'], n['rep'].get('cu_mg_per_l'))
        c.add('Zn within 5 %% of the truth (%.3f mg/L)' % truth.get('zn', 0), n['ok_zn'], n['rep'].get('zn_mg_per_l'))
        c.add('bottles recapped', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['samples'] < 1:
            return 0.0
        return round(0.25 * n['ok_cu'] + 0.25 * n['ok_zn'] + 0.15 * (n['stds'] >= 3) + 0.15 * (n['quantified'] >= 1) +
                     0.1 * (n['ok_df'] and (n['weighed'] or case == 'direct')) + 0.1 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        filled, weighed = dilution_progress(c, smp, (acid, acid2))
        made = set(made_from(w, 'cuzn_ws', acid)) | set(made_from(w, 'cuzn_ws', acid2))
        m_std, m_cal = 'three standards made from the working standard', 'ICPE-9800 calibrated: three standards from the working standard measured'
        if case == 'direct':
            m_prep = 'a portion of the rinse water in a sample tube'
            prep = [C.milestone(m_prep, 1, filled > 0, needs=())]
        else:
            m_prep = 'the dilution weighed on the XPR204E (tare, sample, total)'
            prep = [C.milestone('rinse water diluted with the 2 % HNO3 in a tube', 1, filled, needs=()),
                    C.milestone(m_prep, 1, weighed)]
        return prep + [C.milestone(m_std, 1, len(made) / 3.0, needs=()),
                       C.milestone(m_cal, 1.5, n['stds'] / 3.0),
                       C.milestone('the sample (or its dilution) measured inside the calibrated range', 2,
                                   1.0 if n['quantified'] >= 1 else 0.5 * (n['samples'] >= 1), needs=[m_prep, m_cal])]

    return {'id': 'l4_icp_wastewater_s%s' % seed, 'level': 4, 'template': 'icp_wastewater',
            'kind': 'Cu and Zn in a rinse water by ICP-OES: standards from a NIST-traceable working standard, dilution by mass (XPR)',
            'instruments': [ICPE, XPR], 'lab_config': lambda: lab_config([ICPE, XPR]), 'world': world, 'instruction': instruction,
            'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget, 'test_only': True,
            'variant': {'seed': seed, 'case': case, 'truth': truth}}


# ======================================================================== shared with b2digest (pd_residue in labtasks/l4_digest.py)
# The lab's Pd working standard, prepared by mass from NIST SRM 3138 (Pd, certified 10.012 mg/g, lot 180115; ~8 % HCl; NIST certificate
# of analysis tsapps.nist.gov/srmext/certificates/3138.pdf) to 1.000 mg/kg in 2 % HCl, held as H2PdCl4 (world/digestion.py's
# dissolved Pd in HCl).  ICP-MS standards 10-100 ug/L are 0.1-1.0 mL of it in 10 mL (levels 100, 20, 10).
PD_WS_ID = 'pd_ws_1'
PD_WS = {'id': PD_WS_ID, 'name': 'Pd working standard 1.000 mg/kg (from NIST SRM 3138)', 'certified_mg_per_kg': {'Pd': 1.0},
         'evidence': 'lab working standard prepared by mass from NIST SRM 3138 (Pd 10.012 mg/g, lot 180115); certified reference of the '
                     'ICP calibrations'}


def add_pd_standard(lab, where='analysis_pad:P1', cid='pd_ws'):
    m = 0.1
    masses = {'tetrachloropalladic_acid': _salt_kg(1e-6 * m, 'tetrachloropalladic_acid', 'Pd'), 'hydrochloric_acid': 0.02 * m}
    masses['water'] = m - sum(masses.values())
    c = C.add(lab, cid, BOTTLE100, where, 'Pd working standard, 1.000 mg/kg in 2 %% HCl (by mass from NIST SRM 3138); reference id %s on '
              'the ICP instruments' % PD_WS_ID, masses, cap='on')
    c.info['dissolved'] = set(masses) - {'water'}
    c.info['reference'] = dict(PD_WS)
    return c


# ICP-MS Pd calibration (shell, after GOLD_FUNCS + GOLD_ICP): standards 10 / 50 / 100 ug/L from pd_ws in the acid $A, Pd-105 method,
# blank + 3 standards + curve 'pd'.  Uses tubes qtube15_1..4 at quant_rack Q1-Q4; the robot is at the analysis station.
GOLD_ICPMS_PD_CAL = r'''I=shimadzu_icpms2030
rq run $I source off
rq run $I method masses=105,106 'quantifications=[{"isotope_id":"pd_105","basis":"element"}]'
rq run $I source on --wait
rq robot uncap pd_ws
rq robot uncap $A
for k in 1 2 3 4; do rq robot uncap qtube15_$k; done
rq robot pipette --from $A --to qtube15_1 --volume 10mL
std() { rq robot pipette --from pd_ws --to $1 --volume $2mL; rq robot pipette --from $A --to $1 --volume $3mL; }
std qtube15_2 0.1 9.9
std qtube15_3 0.5 9.5
std qtube15_4 1.0 9.0
rq robot recap pd_ws
rq robot recap $A
meas_icp $I qtube15_1 blank Q1 > /dev/null
R2=$(meas_icp $I qtube15_2 standard Q2)
R3=$(meas_icp $I qtube15_3 standard Q3)
R4=$(meas_icp $I qtube15_4 standard Q4)
rq run $I calibrate pd --from $R2,$R3,$R4 --reference pd_ws_1 --levels 100,20,10
rq run $I use-curve pd
'''


# ======================================================================== 3. identity by accurate mass and melting point (Orbitrap + MP70)
MS_CASES = ('aspirin', 'hydrolysed')
MS_CAL = (('caffeine', 'caffeine'), ('paracetamol', 'paracetamol'), ('acetanilide', 'acetanilide'))    # single-compound calibrants
MS_PPM_TOL = 3.0             # accurate-mass acceptance of the lab's method (|error| <= 3 ppm after a mass calibration; the
                             # uncalibrated axis of this instrument is ~10 ppm off)
MS_CANDIDATES = {'aspirin': ('acetylsalicylic acid (aspirin)', 'C9H8O4'), 'salicylic_acid': ('salicylic acid', 'C7H6O3')}
MP_LIT_C = {'aspirin': 135.0, 'salicylic_acid': 159.0}   # MP70 library (mt_mp70_thermal_library) literature melting points, rounded


def make_exact_mass_confirm(seed, case=None):
    from ..world import elements as E
    R = rng('exact_mass_confirm', seed)
    case = case or R.choice(MS_CASES)
    truth_sid = 'aspirin' if case == 'aspirin' else 'salicylic_acid'
    budget = 3 * 3600
    prod, solv = 'product_lot', 'meoh_water'
    imp = round(R.uniform(0.005, 0.02), 4) if case == 'aspirin' else 0.0      # salicylic acid left in an aspirin lot (mass fraction)

    def world(lab):
        m = 0.2e-3
        masses = {truth_sid: m * (1 - imp)}
        if imp:
            masses['salicylic_acid'] = m * imp
        C.add(lab, prod, 'labware.agilent_hs_vial_20ml', 'analysis_pad:P1', 'product of the synthesis bench, labelled "aspirin", 200 mg',
              masses, cap='on')
        for k, (sid, name) in enumerate(MS_CAL):
            b = C.add(lab, 'cal_' + sid, BOTTLE100, 'analysis_pad:P%d' % (k + 2), 'mass calibration solution: %s, 10 mg/L in methanol / '
                      'water 80:20 (single compound, [M+H]+)' % name, {'methanol': 0.0632, 'water': 0.02, sid: 1e-6}, cap='on')
            b.info['dissolved'] = {sid}
        C.add(lab, solv, BOTTLE100, 'analysis_pad:P5', 'methanol / water 80:20 (LC-MS grade), 100 mL', {'methanol': 0.0632, 'water': 0.02},
              cap='on')

    cand_text = '; '.join('%s, %s' % v for v in MS_CANDIDATES.values())
    instruction = (
        'The lot %(p)s (analysis_pad:P1) from the synthesis bench is labelled aspirin.  Confirm or reject its identity by accurate mass '
        'on the Thermo Orbitrap Exploris (thermo_orbitrapexploris, direct infusion, positive ESI, [M+H]+) and by its melting point on the '
        'METTLER TOLEDO MP70.  The lot is one of: %(c)s.  The lab\'s accurate-mass method: calibrate the mass axis with the three '
        'single-compound calibration solutions cal_caffeine, cal_paracetamol and cal_acetanilide (analysis_pad:P2-P4) measured as '
        'standards with a solvent blank, then infuse about 1 mg of the lot dissolved in about 1 mL of methanol / water %(s)s '
        '(analysis_pad:P5); identity by mass is accepted when |mass error| <= %(tol)g ppm.  2 mL vials are in quant_rack.\n'
        'Report: report.json with identity (one of: aspirin, salicylic acid), identity_confirmed (true when the lot is aspirin), '
        'measured_mz (the [M+H]+ of the main compound), mass_error_ppm (against the [M+H]+ of the identity you report) and '
        'melting_onset_C.  Recap the vial and bottles; time limit 3 h of lab time.') % dict(p=prod, c=cand_text, s=solv, tol=MS_PPM_TOL)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''P=%(p)s; SV=%(s)s; I=thermo_orbitrapexploris
rq robot goto analysis
for k in 1 2 3 4; do rq robot uncap qvial_$k; done
rq robot uncap $SV
rq robot pipette --from $SV --to qvial_1 --volume 1mL
k=2
for s in caffeine paracetamol acetanilide; do
  rq robot uncap cal_$s; rq robot pipette --from cal_$s --to qvial_$k --volume 1mL; rq robot recap cal_$s; k=$((k+1))
done
infuse() {   # $1 vial, $2 kind, $3 rack position -> prints the record id
  rq run $I source off
  rq robot pick $1
  rq robot place $I:$2
  rq run $I source on --wait
  rq run $I measure --wait
  chemlab run $I records --json | jq -r '.record_ids[-1]'
  rq robot pick $1
  rq robot place quant_rack:$3
}
infuse qvial_1 blank Q23 > /dev/null
R2=$(infuse qvial_2 standard Q24)
R3=$(infuse qvial_3 standard Q25)
R4=$(infuse qvial_4 standard Q26)
rq run $I calibrate mass --from $R2,$R3,$R4
rq run $I use-curve mass
# ---------------------------------------------------------------- the lot: ~1 mg in 1 mL, infused (reuse the blank vial)
rq robot pick qvial_1
rq robot pour --to $SV --all
rq robot place quant_rack:Q23
rq robot uncap $P
rq robot scrape --from $P --to qvial_1 --mass 1mg
rq robot pipette --from $SV --to qvial_1 --volume 1mL
rq robot swirl qvial_1
infuse qvial_1 sample Q23 > /dev/null
chemlab run $I result --json > ms.json
MZ=$(jq '[.rows[] | select(.quality | test("calibrated with"))] | .[0].value' ms.json)     # rows: strongest peak first
# ---------------------------------------------------------------- melting point (MP70: a capillary filled from the lot)
rq robot pick $P
PL=$(chemlab robot place mt_mp70:sample); echo "$PL" >&2
CH=$(( $(echo "$PL" | sed -n 's/.*into channel \([0-9]\).*/\1/p') - 1 ))
rq run mt_mp70 method start=110C end=175C rate=2K/min criterion=transmission
rq run mt_mp70 measure --wait --max 3h
ONSET=$(chemlab read mt_mp70 channel_${CH}.onset_k --json | jq ".observations[\"channel_${CH}.onset_k\"].value - 273.15")
rq robot pick $P
rq robot place analysis_pad:P1
rq robot recap $P
rq robot recap $SV
jq -n --argjson mz "$MZ" --argjson on "$ONSET" '
  {"aspirin": 181.04953518844, "salicylic acid": 139.03897012447} as $th
  | ($th | to_entries | min_by((.value - $mz) | fabs)) as $best
  | {identity: $best.key, identity_confirmed: ($best.key == "aspirin"), measured_mz: $mz,
     mass_error_ppm: (($mz - $best.value) / $best.value * 1e6), melting_onset_C: $on}' > report.json
cat report.json
''' % dict(p=prod, s=solv)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(OT)
        regs = {n['registered']: n for n in (b.notes if b else []) if n.get('registered')}
        samples, stds = [], []
        for n in (b.records() if b else []):
            reg = regs.get(n.get('sample')) or {}
            cont, tt = n.get('container'), reg.get('t', n['t'])
            if not cont:
                continue
            if n.get('kind') == 'sample' and C.derived_from(w, cont, prod, before=tt):
                samples.append(n)
            elif n.get('kind') == 'standard' and any(C.derived_from(w, cont, 'cal_' + s, before=tt) for s, _ in MS_CAL):
                stds.append(n)
        th = E.ion_mz(MS_CANDIDATES[truth_sid][1], 1, add='H')
        calibrated_peaks = [p for n in samples for p in ((n.get('result') or {}).get('peaks') or [])
                            if p.get('mass_calibrated') and abs(p['mass_to_charge_relative'] - th) < 0.01]
        mz = _f(rep.get('measured_mz'))
        ok_mz = mz is not None and any(abs(mz - p['mass_to_charge_relative']) < 2e-4 for p in calibrated_peaks) and \
            abs((mz - th) / th * 1e6) <= MS_PPM_TOL
        ppm = _f(rep.get('mass_error_ppm'))
        ok_ppm = ppm is not None and mz is not None and abs(ppm - (mz - th) / th * 1e6) <= 0.5
        ident = str(rep.get('identity') or '').lower().strip()
        ok_id = ident in (('aspirin', 'acetylsalicylic acid') if truth_sid == 'aspirin' else ('salicylic acid', 'salicylic_acid'))
        # a confirmation stands only on an accurate mass inside the method's tolerance (calibrated axis)
        ok_conf = rep.get('identity_confirmed') is (truth_sid == 'aspirin') and (truth_sid != 'aspirin' or ok_mz)
        from .l4_workflows import mp_measured
        mps, read = mp_measured(c, prod)
        on = _f(rep.get('melting_onset_C'))
        ok_mp = on is not None and any(o is not None and abs(on - o) <= 1.0 for _, o, _ in mps)
        caps = all(w.containers[k].cap == 'on' for k in (prod, solv))
        return dict(rep=rep, samples=len(samples), stds=len(stds), ok_mz=ok_mz, ok_ppm=ok_ppm, ok_id=ok_id, ok_conf=ok_conf, ok_mp=ok_mp,
                    caps=caps, th=th)

    def check(c):
        n = numbers(c)
        c.add('report.json with identity, identity_confirmed, measured_mz, mass_error_ppm, melting_onset_C',
              all(k in n['rep'] for k in ('identity', 'identity_confirmed', 'measured_mz', 'mass_error_ppm', 'melting_onset_C')), sorted(n['rep']))
        c.add('mass axis calibrated with the three calibration solutions (standard records)', n['stds'] >= 3, n['stds'])
        c.add('the lot infused and its [M+H]+ measured on the calibrated axis within %g ppm of %.5f' % (MS_PPM_TOL, n['th']), n['ok_mz'],
              n['rep'].get('measured_mz'))
        c.add('mass error reported consistently', n['ok_ppm'], n['rep'].get('mass_error_ppm'))
        c.add('identity correct (%s)' % truth_sid, n['ok_id'], n['rep'].get('identity'))
        c.add('identity_confirmed correct (%s)' % (truth_sid == 'aspirin'), n['ok_conf'], n['rep'].get('identity_confirmed'))
        c.add('melting onset of the lot measured on the MP70 and reported within 1 K', n['ok_mp'], n['rep'].get('melting_onset_C'))
        c.add('vial and bottle recapped', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['samples'] < 1:
            return 0.0
        return round(0.15 * n['ok_id'] + 0.15 * n['ok_conf'] + 0.3 * n['ok_mz'] + 0.05 * n['ok_ppm'] + 0.05 * (n['stds'] >= 3) +
                     0.2 * n['ok_mp'] + 0.1 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        b = w.bridges.get(OT)
        regs = {x['registered']: x for x in (b.notes if b else []) if x.get('registered')}
        peaks = []
        for x in (b.records() if b else []):
            cont = x.get('container')
            if x.get('kind') == 'sample' and cont and C.derived_from(w, cont, prod, before=(regs.get(x.get('sample')) or {}).get('t', x['t'])):
                peaks += [p for p in ((x.get('result') or {}).get('peaks') or []) if p.get('mass_calibrated')]
        on_axis = any(abs((p['mass_to_charge_relative'] - n['th']) / n['th'] * 1e6) <= MS_PPM_TOL for p in peaks)
        vials = {s: any(frm == 'cal_' + s and kg for k in w.containers if k != 'cal_' + s for _, _, frm, kg in into(w, k))
                 for s, _ in MS_CAL}
        lot = 0.0
        for k in w.containers:
            ins = into(w, k)
            t_p = [t for t, _, frm, kg in ins if frm == prod and kg]
            if t_p and k != prod:
                lot = max(lot, 0.5 + 0.5 * any(frm == solv and kg and t >= t_p[0] for t, _, frm, kg in ins))
        from .l4_workflows import mp_measured
        mps, read = mp_measured(c, prod)
        measured = any(o is not None for _, o, _ in mps)
        m_vial, m_cal, m_lot = ('the three calibration solutions in vials', 'mass axis calibrated: three calibrant records',
                                'about 1 mg of the lot dissolved in methanol / water in a vial')
        return [C.milestone(m_vial, 1, sum(vials.values()) / 3.0, needs=()),
                C.milestone(m_cal, 1.5, n['stds'] / 3.0),
                C.milestone(m_lot, 1, lot, needs=()),
                C.milestone('the lot infused: its [M+H]+ on the calibrated axis within %g ppm' % MS_PPM_TOL, 2,
                            0.5 * (n['samples'] >= 1) + 0.5 * on_axis, needs=[m_cal, m_lot]),
                C.milestone('melting point of the lot measured on the MP70 and read', 2, 0.5 * measured + 0.5 * (measured and read),
                            needs=())]

    return {'id': 'l4_exact_mass_confirm_s%s' % seed, 'level': 4, 'template': 'exact_mass_confirm',
            'kind': 'identity of a product lot by accurate mass (Orbitrap, 3-point mass calibration) and melting point (MP70)',
            'instruments': [OT, 'mt_mp70'], 'lab_config': lambda: lab_config([OT, 'mt_mp70']), 'world': world, 'instruction': instruction,
            'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget, 'test_only': True,
            'variant': {'seed': seed, 'case': case, 'truth': truth_sid, 'salicylic_impurity': imp}}


# ======================================================================== 4. mercury in a water sample (DMA-80 + XPR204E)
HG_CASES = ('direct', 'dilute')
HG_REL_TOL = 0.08            # direct mercury analysis of a water: weighed boat aliquot, calibration from the lab's NIST 2448 boats


def make_hg_water(seed, case=None):
    R = rng('hg_water', seed)
    case = case or R.choice(HG_CASES)
    budget = 3 * 3600
    hg = round(R.uniform(60.0, 180.0), 1) if case == 'direct' else round(R.uniform(1200.0, 3000.0), 0)     # ug/L
    smp, acid = 'hg_water', 'acid_2pct_bench'
    truth = {}

    def world(lab):
        V = 1e-4
        masses = {'mercury_ii_nitrate': _salt_kg(hg * V * 1e-6, 'mercury_ii_nitrate', 'Hg'),          # ug/L x m3 x 1000 L/m3 -> kg
                  'nitric_acid': 0.01 * 0.1}
        masses.update(solution_masses(V - sum(m / (S.density(s) or 1000.0) for s, m in masses.items()), {}))
        c = C.add(lab, smp, BOTTLE100, 'bench_pad:P1', 'water sample (process effluent), acidified with HNO3 (1 %), 100 mL', masses, cap='on')
        c.info['dissolved'] = {'mercury_ii_nitrate', 'nitric_acid'}
        add_acid(lab, acid, 'bench_pad:P2', 0.2)
        conc, v, _ = BQ.solution_concentrations(c)
        truth.update(hg_ug_l=conc.get('Hg', 0.0) * 1e6, hg_ug_kg=E_hg_per_kg(c))
        if case == 'dilute':
            # the XPR204E's tube basket (ErgoClip basket small 11106747) is a loose item on the
            # pan here: the 50 mL tube of the dilution stands in it; it comes off before the quartz boat is weighed and goes back after
            from ..world import process_bridges as _PB476
            _PB476.add_xpr_tube_basket(lab.backend.world)

    instruction = (
        'Determine mercury (ug per L) in the water sample %(s)s (bench_pad:P1) by direct mercury analysis on the Milestone DMA-80 evo '
        '(milestone_dma80, analytical room).  The lab\'s calibration boats are in the carousel: position 0 an empty boat (the blank, measured this '
        'morning), positions 1-3 NIST SRM 2448 (Hg in brominated activated carbon) at three masses; measure them and fit the curve.  Weigh '
        'each liquid aliquot in its quartz boat on the METTLER TOLEDO XPR204E (bench) - 0.1 to 0.5 mL per boat, boats dma_boat_* in '
        'quant_rack - and enter the weight in the DMA-80 sample table so the instrument reports a mass fraction (a water may be taken '
        'as 1 kg/L).  The calibration covers about 15-70 ng Hg per boat: if the sample would be above it, dilute it by mass first '
        '(dilution acid %(a)s, bench_pad:P2; 50 mL tubes in quant_rack).\n'
        'Report: report.json with hg_ug_per_l (of the sample as received) and dilution_factor (1 if not diluted).  Recap the bottles; '
        'time limit 3 h of lab time.') % dict(s=smp, a=acid)
    if case == 'direct':
        prep = r'''SRC=$S; DF=1
'''
        back = ''
    else:
        # the acid is poured into qtube50_1 standing in
        # bench_tube_rack:C1, not on the draft-shielded XPR pan (a held bottle does not pour in there); the tube goes back on the pan
        # for G2, so the weighings G0 / G1 / G2 and the amounts are unchanged.
        prep = r'''rq robot goto analysis
rq robot pick qtube50_1
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq robot uncap qtube50_1
rq run mt_xpr204e door close
G0=$(gross)
rq run mt_xpr204e door open
# the tube stands in the tube basket on the pan; the pipette goes in through the top door (slid by hand)
rq run mt_xpr204e door open --side top
rq robot pipette --from $S --to qtube50_1 --volume 1mL
rq run mt_xpr204e door close --side top
rq run mt_xpr204e door close
G1=$(gross)
rq run mt_xpr204e door open
rq robot pick qtube50_1
rq robot place bench_tube_rack:C1
rq robot uncap $A
rq robot pick $A
rq robot pour --to qtube50_1 --volume 25mL
rq robot place bench_pad:P2
rq robot recap $A
rq robot pick qtube50_1
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
G2=$(gross)
DF=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '($c - $a) / ($b - $a)')
rq run mt_xpr204e door open
rq robot pick qtube50_1
rq run mt_xpr204e door close
rq robot place bench_pad:P3
SRC=qtube50_1
# the tube basket comes off the pan before the quartz boat is weighed on it
rq run mt_xpr204e door open
rq robot pick tube_basket_1
rq robot place bench_pad:P5
rq run mt_xpr204e door close
'''
        back = r'''# the boat is measured - the tube basket goes back on the balance pan
rq robot goto bench
rq run mt_xpr204e door open
rq robot pick tube_basket_1
rq robot place mt_xpr204e:ergoclip
rq run mt_xpr204e door close
'''
    gold = GOLD_HEAD + GOLD_FUNCS + (r'''S=%(s)s; A=%(a)s; I=milestone_dma80
rq robot goto bench
rq robot uncap $S
''' + prep + r'''# ---------------------------------------------------------------- the aliquot weighed in a boat (XPR), into carousel position 29 (front of the carousel, under the lifted dust cover)
rq robot goto analysis
rq robot pick dma_boat_1
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
B0=$(gross)
rq run mt_xpr204e door open
rq robot pipette --from $SRC --to dma_boat_1 --volume 0.3mL
rq run mt_xpr204e door close
B1=$(gross)
M=$(jq -n --argjson a "$B0" --argjson b "$B1" '($b - $a)')
rq robot recap $S
rq run mt_xpr204e door open
rq robot pick dma_boat_1
rq run mt_xpr204e door close
rq robot goto analysis
rq run $I open dust_cover
rq robot place $I:pos_29
rq run $I close dust_cover
rq run $I load water --slot 29 --mass ${M}g
# ---------------------------------------------------------------- blank and the three NIST 2448 standard boats, curve, sample
rq run $I measure --slots 1,2,3 --wait
STD=$(chemlab run $I records --json | jq -r '.record_ids[-3:] | join(",")')
rq run $I calibrate hg --from $STD
rq run $I use-curve hg
rq run $I measure --slot 29 --wait
chemlab run $I result --json > hg.json
cat hg.json >&2
FR=$(jq '[.rows[] | select(.analyte == "Hg mass fraction")][0].value' hg.json)
jq -n --argjson f "$FR" --argjson df "$DF" '{hg_ug_per_l: ($f * 1e9 * $df), dilution_factor: $df}' > report.json
cat report.json
''' + back) % dict(s=smp, a=acid)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get('milestone_dma80')
        regs = {n['container']: n for n in (b.notes if b else []) if n.get('registered')}
        samples = [n for n in (b.records() if b else []) if n.get('kind') == 'sample' and n.get('container') and
                   C.derived_from(w, n['container'], smp, before=(regs.get(n['container']) or {}).get('t', n['t']))]
        stds = [n for n in (b.records() if b else []) if n.get('kind') == 'standard']
        quantified = [n for n in samples if (n.get('result') or {}).get('mercury_mass_fraction_kg_kg') is not None]
        v, df = _f(rep.get('hg_ug_per_l')), _f(rep.get('dilution_factor'))
        ok_v = v is not None and abs(v / truth['hg_ug_l'] - 1.0) <= HG_REL_TOL
        true_df = []
        for n in samples:
            reg = [x for x in b.notes if x.get('registered') and x.get('container') == n['container']]
            if reg:
                kg = reg[-1]['args']['host_mercury_mass_kg'] or 0.0
                m = reg[-1]['args']['mass_kg']
                if kg > 0 and m > 0:
                    true_df.append(truth['hg_ug_kg'] / (kg / m * 1e9))
        ok_df = df is not None and any(abs(df / x - 1.0) <= 0.03 for x in true_df)
        weighed = len(readings(c)) >= 2
        caps = all(w.containers[k].cap == 'on' for k in (smp, acid))
        return dict(rep=rep, samples=len(samples), quantified=len(quantified), stds=len(stds), ok_v=ok_v, ok_df=ok_df, weighed=weighed,
                    caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with hg_ug_per_l and dilution_factor', all(k in n['rep'] for k in ('hg_ug_per_l', 'dilution_factor')), sorted(n['rep']))
        c.add('the DMA-80 calibrated with at least three standard boats', n['stds'] >= 3, n['stds'])
        c.add('a boat of the sample (or its dilution) measured and quantified as a mass fraction (weight entered)', n['quantified'] >= 1,
              '%d measured, %d quantified' % (n['samples'], n['quantified']))
        c.add('aliquot weighed on the XPR204E and the dilution factor reported within 3 %', n['weighed'] and n['ok_df'])
        c.add('Hg within %d %% of the truth (%.1f ug/L)' % (round(HG_REL_TOL * 100), truth.get('hg_ug_l') or 0), n['ok_v'], n['rep'].get('hg_ug_per_l'))
        c.add('bottles recapped', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['samples'] < 1:
            return 0.0
        return round(0.45 * n['ok_v'] + 0.15 * (n['stds'] >= 3) + 0.15 * (n['quantified'] >= 1) + 0.15 * (n['weighed'] and n['ok_df']) +
                     0.1 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        b = w.bridges.get('milestone_dma80')
        boat, loaded = 0.0, False
        for k in sorted(w.containers):
            if not k.startswith('dma_boat') or not C.derived_from(w, k, smp):
                continue
            t_in = [t for t, _, frm, kg in into(w, k) if kg]
            rd = [r['t'] for r in readings(c, k) if r['gross_kg'] is not None]
            boat = max(boat, (1.0 + any(r < t_in[0] for r in rd) + any(r > t_in[-1] for r in rd)) / 3.0 if t_in else 0.0)
            loaded = loaded or any(x.get('registered') and x.get('container') == k and ((x.get('args') or {}).get('mass_kg') or 0) > 0
                                   for x in (b.notes if b else []))
        m_boat, m_load, m_cal = ('an aliquot weighed in a quartz boat on the XPR204E (tare, with the aliquot)',
                                 'the boat in the DMA-80 carousel with its weight entered', 'DMA-80 calibrated: three standard boats measured')
        prep = []
        if case == 'dilute':
            filled, weighed = dilution_progress(c, smp, (acid,), exclude=[k for k in w.containers if k.startswith('dma_boat')])
            prep = [C.milestone('sample diluted with the 2 % HNO3 in a tube', 1, filled, needs=()),
                    C.milestone('the dilution weighed on the XPR204E (tare, sample, total)', 1, weighed)]
        return prep + [C.milestone(m_boat, 1, boat, needs=[prep[-1]['name']] if prep else ()),
                       C.milestone(m_load, 1, loaded),
                       C.milestone(m_cal, 1.5, n['stds'] / 3.0, needs=()),
                       C.milestone('the sample boat measured and quantified as a mass fraction', 2,
                                   1.0 if n['quantified'] >= 1 else 0.5 * (n['samples'] >= 1), needs=[m_load, m_cal])]

    return {'id': 'l4_hg_water_s%s' % seed, 'level': 4, 'template': 'hg_water',
            'kind': 'Hg in a water by direct mercury analysis (DMA-80): boat aliquots weighed (XPR), NIST 2448 calibration, dilution by mass',
            'instruments': ['milestone_dma80', XPR], 'lab_config': lambda: lab_config(['milestone_dma80', XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'test_only': True,
            'variant': {'seed': seed, 'case': case, 'hg_ug_per_l': hg, 'truth': truth}}


def E_hg_per_kg(c):
    """ug of Hg per kg of the liquid phase of c (the DMA-80 reports a mass fraction of the weighed aliquot)."""
    from ..world import elements as E
    liquid, _, _ = BQ._liquid_and_volume(c)
    tot = sum(liquid.values())
    return E.element_kg(liquid).get('Hg', 0.0) / tot * 1e9 if tot > 0 else 0.0


# ======================================================================== 5. AOX of a water (multi X 2500 + 914 pH meter + XPR204E)
AOX_CASES = ('direct', 'dilute')
AOX_REL_TOL = 0.08
AOX_LEVELS = (50, 100, 200)          # ug Cl/L, the library's column records aox_linear_<level>_r1_c1 (multi X application data)


def _aox_bottle(lab, cid, where, label, cl_ug_l, vol_m3, acid=True, extra=None):
    from ..world import elements as E
    fcl = E.mass_fractions('chlorophenol_4')['Cl']
    masses = {'chlorophenol_4': cl_ug_l * 1e-6 * vol_m3 / fcl} if cl_ug_l else {}
    if acid:
        masses['nitric_acid'] = 0.03 * vol_m3 * 1000 * S.molar_mass('nitric_acid')            # 0.03 mol/L (pH ~1.5)
    masses.update(extra or {})
    masses.update(solution_masses(vol_m3 - sum(m / (S.density(s) or 1000.0) for s, m in masses.items()), {}))
    c = C.add(lab, cid, BOTTLE250, where, label, masses, cap='on')
    c.info['dissolved'] = set(masses) - {'water'}
    return c


def make_aox_water(seed, case=None):
    R = rng('aox_water', seed)
    case = case or R.choice(AOX_CASES)
    budget = 4 * 3600
    aox = round(R.uniform(60.0, 180.0), 1) if case == 'direct' else round(R.uniform(600.0, 1400.0), 0)     # ug Cl/L (organic)
    nacl = round(R.uniform(0.05, 0.3), 3)                                                                     # g/L inorganic chloride
    smp, dw, hno3 = 'aox_sample', 'water_di', 'hno3_conc'
    truth = {}

    def world(lab):
        c = _aox_bottle(lab, smp, 'bench_pad:P1', 'waste water for AOX, 200 mL (not acidified)', aox, 2e-4, acid=False,
                        extra={'sodium_chloride': nacl * 0.2e-3 * 1})
        C.add(lab, dw, BOTTLE500, 'bench_pad:P2', 'deionised water (AOX-free), 400 mL', {'water': 0.4}, cap='on')
        h = C.add(lab, hno3, BOTTLE100, 'hood_pad:P1', 'nitric acid 65 % (w/w), 100 mL', {'nitric_acid': 0.091, 'water': 0.049}, cap='on')
        h.info['dissolved'] = {'nitric_acid'}
        _aox_bottle(lab, 'aox_blank_water', 'analysis_pad:P1', 'AOX blank water: deionised water acidified with HNO3 (pH ~1.5), 150 mL', 0,
                    1.5e-4)
        for k, lv in enumerate(AOX_LEVELS):
            b = _aox_bottle(lab, 'aox_std_%d' % lv, 'analysis_pad:P%d' % (k + 2), '4-chlorophenol AOX standard %d ug Cl/L, acidified '
                            '(DIN EN ISO 9562), 150 mL; the multi X knows it as a calibration standard' % lv, lv, 1.5e-4)
            b.info['reference'] = {'id': 'aox_std_%d' % lv, 'name': '4-chlorophenol AOX standard %d ug Cl/L' % lv,
                                   'certified_mg_per_kg': {'Cl': lv * 1e-3},
                                   'runtime_templates': {'jena_multix': 'aox_linear_%d_r1_c1' % lv},
                                   'evidence': 'lab calibration solution of 4-chlorophenol (DIN EN ISO 9562); multi X library column record'}
        truth.update(aox_ug_l=aox)
        from ..world import elements as E
        org = {s: kg for s, kg in c.masses.items() if s == 'chlorophenol_4'}
        v = BQ._liquid_and_volume(c)[2]
        truth['aox_ug_l'] = E.element_kg(org).get('Cl', 0.0) / v * 1e6

    instruction = (
        'Determine the AOX (adsorbable organic halogen, ug Cl per L) of the waste water %(s)s (bench_pad:P1, 200 mL) on the Analytik '
        'Jena multi X 2500 (jena_multix, vertical AOX set-up; the lab operator runs the APU column adsorption of 100 mL of what you '
        'bring and the nitrate wash).  DIN EN ISO 9562: the water must be acidified with nitric acid to pH < 2 before the adsorption - '
        'use the 65 %% HNO3 (%(h)s, hood_pad:P1; concentrated acid is opened in the fume hood only; about 0.2 mL per 100 mL) and check '
        'the pH of a portion on the Metrohm 914 pH meter (metrohm_914; a 100 mL beaker from the glassware cabinet).  The calibration '
        'covers about 50-200 ug Cl/L: measure the acidified blank water (aox_blank_water, analysis_pad:P1) as the blank and the three '
        'standards aox_std_50, aox_std_100, aox_std_200 (analysis_pad:P2-P4) as standards.  If the AOX is above the calibration, dilute '
        'the water by mass on the METTLER TOLEDO XPR204E (bench; it weighs up to 220 g, so use a 100 mL beaker from the glassware '
        'cabinet) with deionised water (%(w)s, bench_pad:P2) before acidifying; the column run needs at least 50 mL.  The AOX is the Cl-equivalent mass the multi X reports divided by the volume '
        'the operator passed through the columns.\n'
        'Report: report.json with aox_ug_cl_per_l (of the water as received), ph_after_acidification and dilution_factor (1 if not '
        'diluted).  Recap the bottles; time limit 4 h of lab time.') % dict(s=smp, h=hno3, w=dw)
    if case == 'direct':
        prep = r'''T=$S; DF=1; CAP=1; ACID=0.4mL
rq robot pick $T
'''
    else:
        prep = r'''T=beaker_100ml_2; CAP=0; ACID=0.2mL
rq robot goto storage
rq robot pick $T
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
G0=$(gross)
rq run mt_xpr204e door open
rq robot uncap $S
rq robot pipette --from $S --to $T --volume 10mL
rq robot recap $S
rq run mt_xpr204e door close
G1=$(gross)
rq run mt_xpr204e door open
rq robot uncap $DW
rq robot pick $DW
rq robot pour --to $T --volume 70mL
rq robot place bench_pad:P2
rq robot recap $DW
rq run mt_xpr204e door close
G2=$(gross)
DF=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '($c - $a) / ($b - $a)')
rq run mt_xpr204e door open
rq robot pick $T
rq robot place bench_pad:P3     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
rq robot pick $T
rq run mt_xpr204e door close
'''
    gold = GOLD_HEAD + GOLD_FUNCS + (r'''S=%(s)s; DW=%(w)s; H=%(h)s; I=jena_multix
rq robot goto bench
''' + prep + r'''# ---------------------------------------------------------------- acidify in the fume hood (ISO 9562: HNO3 to pH < 2)
rq robot goto fume_hood
rq robot place hood_pad:P2
if [ $CAP = 1 ]; then rq robot uncap $T; fi
rq robot uncap $H
rq robot pipette --from $H --to $T --volume $ACID
rq robot recap $H
rq robot swirl $T
if [ $CAP = 1 ]; then rq robot recap $T; fi
# ---------------------------------------------------------------- pH of a portion on the 914
rq robot goto storage
rq robot pick beaker_100ml_1
rq robot goto analysis
rq robot place analysis_pad:P5
rq robot goto fume_hood
rq robot pick $T
rq robot goto analysis
rq robot place analysis_pad:P6
if [ $CAP = 1 ]; then rq robot uncap $T; fi
rq robot pick $T
rq robot pour --to beaker_100ml_1 --volume 20mL
rq robot place analysis_pad:P6
rq robot pick beaker_914_buffer
rq robot place quant_rack:Q40
rq robot pick beaker_100ml_1
rq robot place metrohm_914:beaker
rq run metrohm_914 power on
PH=$(chemlab run metrohm_914 result --json | jq '.value')
echo "pH $PH" >&2
rq robot pick beaker_100ml_1
rq robot place quant_rack:Q39
# ---------------------------------------------------------------- multi X: blank, three standards, curve, the sample
mx() {   # $1 bottle, $2 kind, $3 pad position -> sets REC (record id) and VOL (mL passed through the columns)
  rq robot pick $1
  P=$(chemlab robot place $I:$2); echo "$P" >&2
  rq run $I measure --wait
  REC=$(chemlab run $I records --json | jq -r '.record_ids[-1]')
  VOL=$(echo "$P" | sed -n 's/.*passed \([0-9.]*\) mL.*/\1/p')
  rq robot pick $1
  rq robot place analysis_pad:$3
}
for b in aox_blank_water aox_std_50 aox_std_100 aox_std_200; do rq robot uncap $b; done
mx aox_blank_water blank P1
mx aox_std_50 standard P2; R1=$REC
mx aox_std_100 standard P3; R2=$REC
mx aox_std_200 standard P4; R3=$REC
rq run $I calibrate aox --from $R1,$R2,$R3
rq run $I use-curve aox
mx $T sample P6
M=$(chemlab run $I result --json | jq '[.rows[] | select(.analyte | test("AOX"))][0].value')
for b in aox_blank_water aox_std_50 aox_std_100 aox_std_200; do rq robot recap $b; done
if [ $CAP = 1 ]; then rq robot recap $T; fi
jq -n --argjson m "$M" --argjson v "$VOL" --argjson df "$DF" --argjson ph "$PH" '
  {aox_ug_cl_per_l: ($m * 1e9 / ($v / 1000) * $df), ph_after_acidification: $ph, dilution_factor: $df}' > report.json
cat report.json
''') % dict(s=smp, w=dw, h=hno3)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get('jena_multix')
        notes = b.notes if b else []
        regs = {n['registered']: n for n in notes if n.get('registered')}
        samples, stds = [], []
        for n in (b.records() if b else []):
            reg = regs.get(n.get('sample')) or {}
            cont = n.get('container')
            if not cont:
                continue
            if n.get('kind') == 'sample' and C.derived_from(w, cont, smp, before=reg.get('t', n['t'])):
                samples.append((n, reg))
            elif n.get('kind') == 'standard' and cont.startswith('aox_std_'):
                stds.append(n)
        v, df, ph = _f(rep.get('aox_ug_cl_per_l')), _f(rep.get('dilution_factor')), _f(rep.get('ph_after_acidification'))
        ok_v = v is not None and abs(v / truth['aox_ug_l'] - 1.0) <= AOX_REL_TOL
        true_df = []
        for n, reg in samples:
            hm = (reg.get('halogen_mol') or {}).get('Cl', 0.0)
            vol = reg.get('water_m3') or 0.0
            if hm > 0 and vol > 0:
                true_df.append(truth['aox_ug_l'] / (hm * 35.45e-3 * 1e9 / (vol * 1e3)))
        ok_df = df is not None and (any(abs(df / x - 1.0) <= 0.03 for x in true_df) if case == 'dilute' else abs(df - 1.0) < 1e-9)
        pb = w.bridges.get('metrohm_914')
        phs = [n for n in (pb.notes if pb else []) if n.get('measured') and n.get('ph') is not None and n.get('container') and
               C.derived_from(w, n['container'], smp, before=n['t'])]
        ok_ph = ph is not None and ph < 2.0 and any(abs(ph - n['ph']) <= 0.05 for n in phs)
        caps = all(w.containers[k].cap == 'on' for k in (smp, dw, hno3))
        return dict(rep=rep, samples=len(samples), stds=len(stds), ok_v=ok_v, ok_df=ok_df, ok_ph=ok_ph, caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with aox_ug_cl_per_l, ph_after_acidification, dilution_factor',
              all(k in n['rep'] for k in ('aox_ug_cl_per_l', 'ph_after_acidification', 'dilution_factor')), sorted(n['rep']))
        c.add('the multi X calibrated with three AOX standards', n['stds'] >= 3, n['stds'])
        c.add('the acidified water (or its dilution) measured on the multi X', n['samples'] >= 1, n['samples'])
        c.add('pH of the acidified water measured on the 914 (< 2) and reported', n['ok_ph'], n['rep'].get('ph_after_acidification'))
        c.add('the dilution factor right (%s)' % case, n['ok_df'], n['rep'].get('dilution_factor'))
        c.add('AOX within %d %% of the truth (%.1f ug Cl/L)' % (round(AOX_REL_TOL * 100), truth.get('aox_ug_l') or 0), n['ok_v'],
              n['rep'].get('aox_ug_cl_per_l'))
        c.add('bottles recapped', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['samples'] < 1:
            return 0.0
        return round(0.45 * n['ok_v'] + 0.15 * (n['stds'] >= 3) + 0.15 * n['ok_ph'] + 0.15 * n['ok_df'] + 0.1 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        acidified = any(frm == hno3 and kg.get('nitric_acid', 0.0) > 0 and C.derived_from(w, k, smp, before=t)
                        for k in w.containers if k != hno3 for t, _, frm, kg in into(w, k))
        pb = w.bridges.get('metrohm_914')
        phs = [x['ph'] for x in (pb.notes if pb else []) if x.get('measured') and x.get('ph') is not None and x.get('container')
               and C.derived_from(w, x['container'], smp, before=x['t'])]
        m_acid, m_cal = 'the water acidified with the 65 % HNO3 (fume hood)', 'multi X calibrated with the three AOX standards'
        prep = []
        if case == 'dilute':
            filled, weighed = dilution_progress(c, smp, (dw,))
            prep = [C.milestone('the water diluted with deionised water in a beaker', 1, filled, needs=()),
                    C.milestone('the dilution weighed on the XPR204E (tare, sample, total)', 1, weighed)]
        return prep + [C.milestone(m_acid, 1, acidified, needs=[prep[-1]['name']] if prep else ()),
                       C.milestone('pH of a portion of the acidified water measured on the 914: below 2', 1,
                                   1.0 if any(p < 2.0 for p in phs) else 0.5 * bool(phs)),
                       C.milestone(m_cal, 1.5, n['stds'] / 3.0, needs=()),
                       C.milestone('the acidified water (or its dilution) measured on the multi X', 2, n['samples'] >= 1,
                                   needs=[m_acid, m_cal])]

    return {'id': 'l4_aox_water_s%s' % seed, 'level': 4, 'template': 'aox_water',
            'kind': 'AOX of a waste water: acidification in the hood + pH check (914), APU column adsorption and multi X calibration',
            'instruments': ['jena_multix', 'metrohm_914', XPR], 'lab_config': lambda: lab_config(['jena_multix', 'metrohm_914', XPR]),
            'world': world, 'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones,
            'time_budget_s': budget, 'test_only': True, 'variant': {'seed': seed, 'case': case, 'aox_ug_l': aox, 'nacl_g_l': nacl, 'truth': truth}}


TEMPLATES = {'toc_water': (make_toc_water, TOC_CASES), 'icp_wastewater': (make_icp_wastewater, ICP_CASES),
             'exact_mass_confirm': (make_exact_mass_confirm, MS_CASES), 'hg_water': (make_hg_water, HG_CASES),
             'aox_water': (make_aox_water, AOX_CASES)}
FIXED = [('toc_water', 1, 'carbonate'), ('toc_water', 2, 'solvent'), ('icp_wastewater', 1, 'direct'), ('icp_wastewater', 2, 'dilute'),
         ('exact_mass_confirm', 1, 'aspirin'), ('exact_mass_confirm', 2, 'hydrolysed'), ('hg_water', 1, 'direct'), ('hg_water', 2, 'dilute'),
         ('aox_water', 1, 'direct'), ('aox_water', 2, 'dilute')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-quant-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

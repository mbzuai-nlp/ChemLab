"""Level 4: molecular spectroscopy beyond UV/IR/NMR on the bridges of world/bridges_spectroscopy.py.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid / l4_thermal):

* ``quinine_fluorescence`` - quinine in an acidified tonic-water sample by fluorescence on the JASCO FP-8350 (excitation 350 nm,
  emission 450 nm) against standards made from the reference substance (quinine sulfate dihydrate, weighed on the METTLER TOLEDO
  XPR204E) in 0.05 mol/L sulfuric acid.  The standards span about 0.3-1.2 mg/kg; the sample must be diluted into that range: the
  runtime's world solution has the real inner filter (right-angle detection of the cell centre), so an undiluted or barely diluted
  sample reads far too low and the calibration does not hold above it.  Cases: the sample's content band - 'low' (4-10 mg/kg, one
  1:10 dilution suffices), 'mid' (15-35) and 'high' (50-90 mg/kg, a second dilution step is needed).
* ``cd_ee`` - enantiomeric excess of camphor-10-sulfonic acid by CD at 291 nm on the JASCO J-1500 against the weighed enantiopure
  reference (cases S_major, R_major, near_racemic).
* ``raman_identity`` - three unlabelled pharmaceutical solids identified by Raman (NRS-5500 vs RRUFF references), the right one weighed out.
* ``tempo_spin_count`` - TEMPO spin concentration by EPR double integration against a weighed standard (Bruker ESR5000: test-only).
* ``scintillator_identity`` - a scintillator dye from its emission spectrum (FP-8350) and, where needed, its TCSPC lifetime (FLS1000).
* ``fat_water_t2`` - oil mass fraction of an olive oil / water sample by TD-NMR (Bruker minispec mq20: test-only): two-component CPMG
  T2 fit, signal per gram from weighed oil and water standards (cases oil_rich, balanced, water_rich).

Checkers read the truth: the bridges' registration notes (each cell's substances and concentrations) and measurement notes (method,
points, absorbance of the cell at the excitation band), the ledger (what each cell was filled from: labtasks.common.derived_from), the
balance readings of the request log (l4_workflows.readings) and the agent's report file.  ``score`` is 0 on a safety event or spill and
without a report.

Numbers: quinine sulfate dihydrate (C20H24N2O2)2.H2SO4.2H2O 782.96 g/mol (PubChem CID 16211610; NIST SRM 936a material), quinine
C20H24N2O2 324.42 g/mol (PubChem CID 3034034); the fluorescence record is PhotochemCAD 'Quinine sulfate' in 0.05 M H2SO4 (QY 0.546,
epsilon 5632 M-1 cm-1 at 347.5 nm per quinine) - shared spectral_library/fluorescence.json.
"""
import random

from ..world import substances as S
from ..world import bridges_spectroscopy as BS
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, readings, safe

XPR, FP = 'mt_xpr204e', 'jasco_fp8350'
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
BOTTLE500 = 'labware.duran_gl45_500ml_clear'
JAR250 = 'labware.nalgene_wm_hdpe_250ml'
TUBE15 = 'labware.falcon_tube_15ml'


def rng(name, seed):
    return random.Random('l4spec:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


def fp_notes(w, kind=None):
    """The FP-8350 bridge's completed measurement notes (kind 'blank' / 'sample'), oldest first."""
    b = w.bridges.get(FP)
    return [n for n in (b.notes if b else []) if n.get('measured') and n.get('phase') == 'succeeded' and (kind is None or n['measured'] == kind)]


def acid(volume_l):
    """0.05 mol/L sulfuric acid in water, {sid: kg} for volume_l litres (ideal mixing; sulfuric acid 98.08 g/mol)."""
    return {'water': volume_l * 1.0, 'sulfuric_acid': 0.05 * volume_l * S.molar_mass('sulfuric_acid')}


# ------------------------------------------------------------------ milestone helpers: world truth only
def _from(w, root):
    """Containers (root left out) holding matter from root through any chain of robot transfers (ledger history)."""
    return [k for k in C.descendants(w, root) if k != root and k in w.containers]


def _weighed_stock(c, root, solvent, n=3):
    """A container the solid of ``root`` went into that holds ``solvent`` (now, or when it was used: C.held - a stock emptied after
    the standards were made keeps it; 2026-11-23, end-state class) and was read alone on the balance at least n times."""
    w = c.lab.backend.world
    return any(C.held(w, k, solvent) and len(readings(c, k)) >= n for k in _from(w, root))


GOLD_FUNCS = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
'''

# ======================================================================== 1. quinine by fluorescence (FP-8350 + XPR204E)
Q_CASES = ['low', 'mid', 'high']
Q_BANDS = {'low': (4.0, 10.0), 'mid': (15.0, 35.0), 'high': (50.0, 90.0)}     # mg quinine per kg of sample
Q_REL_TOL = 0.03
M_QSD, M_Q = 782.96, 324.42                     # g/mol (PubChem 16211610, 3034034)
F_Q = 2 * M_Q / M_QSD                           # quinine mass fraction of the dihydrate salt


def make_quinine_fluorescence(seed, case=None):
    R = rng('quinine_fluorescence', seed)
    case = case or R.choice(Q_CASES)
    mgkg = round(R.uniform(*Q_BANDS[case]), 2)
    u, j, ab, aa = 'quinine_sample', 'qs_reference', 'acid_bench', 'acid_analysis'
    tubes = ['tube_dil_1', 'tube_dil_2', 'tube_dil_3']
    budget = 3 * 3600

    def world(lab):
        tot = 0.060
        m = acid(tot)                                                    # about 60 g of 0.05 mol/L acid
        k = tot / sum(m.values())
        m = {s: kg * k for s, kg in m.items()}
        q = tot * mgkg * 1e-6 / F_Q                                    # kg of the dihydrate salt
        m['water'] -= q
        m['quinine_sulfate_dihydrate'] = q
        x = C.add(lab, u, BOTTLE100, 'analysis_pad:P1', 'tonic-water sample acidified to 0.05 mol/L H2SO4 (60 g): quinine content to be '
                  'determined', m, cap='on')
        x.info['dissolved'] = {'quinine_sulfate_dihydrate'}
        C.add(lab, j, JAR250, 'bench_pad:P1', 'quinine sulfate dihydrate, reference substance (>= 99 %, NIST SRM 936a material), 1 g',
              {'quinine_sulfate_dihydrate': 0.001}, cap='on')
        C.add(lab, ab, BOTTLE500, 'bench_pad:P2', 'sulfuric acid 0.05 mol/L in water, 300 mL', acid(0.300), cap='on')
        C.add(lab, aa, BOTTLE250, 'analysis_pad:P2', 'sulfuric acid 0.05 mol/L in water, 200 mL', acid(0.200), cap='on')
        for i, t in enumerate(tubes):
            C.add(lab, t, TUBE15, 'analysis_pad:P%d' % (4 + i), 'clean, empty 15 mL conical tube', cap='on')

    instruction = (
        'Determine the quinine content (mg of quinine C20H24N2O2, 324.42 g/mol, per kg of sample) of the acidified tonic-water sample '
        '%(u)s (analysis_pad:P1) by fluorescence on the JASCO FP-8350 (jasco_fp8350, analytical room; excitation 350 nm, emission '
        '450 nm) against a calibration.  Make the stock standard yourself from the reference substance %(j)s (quinine sulfate dihydrate '
        '(C20H24N2O2)2.H2SO4.2H2O, 782.96 g/mol; bench_pad:P1): about 10 mg into a clean 100 mL bottle (glassware cabinet) and about '
        '90 g of 0.05 mol/L sulfuric acid (%(ab)s, bench_pad:P2), both weighed on the METTLER TOLEDO XPR204E (bench).  Prepare at least '
        'three standards between about 0.3 and 1.2 mg/kg of quinine in 0.05 mol/L sulfuric acid (%(aa)s, analysis_pad:P2) and measure '
        'them, a blank of the acid and the sample in the fluorescence cells of the spec_drawer (fill about 3 mL); dilute the sample '
        'with the acid as needed so that it is measured within the range of the standards (clean 15 mL tubes at analysis_pad:P4-P6).  '
        'Dilute aqueous solutions may be taken as 1 g/mL.\n'
        'Report: report.json with stock_mg_per_kg (quinine), standards (list of {"mg_per_kg", "intensity"}), dilution_factor (sample '
        'to measured solution), sample_intensity and sample_mg_per_kg.  Recap the bottles, the jar and the tubes; time limit 3 h of lab '
        'time.') % dict(u=u, j=j, ab=ab, aa=aa)
    from . import tube_rack as _TR381  # EB_TUBE_RACK20: the clean 15 mL tubes stand in the analysis bench's 20 mm rack
    _w381 = [_TR381.start_place(_TR381.TYPES20[0], 'analysis_pad:P%d' % k) for k in (4, 5, 6)]
    if _w381[0] != 'analysis_pad:P4':
        instruction = instruction.replace('clean 15 mL tubes at analysis_pad:P4-P6', 'clean 15 mL tubes in the analysis bench\'s 20 mm '
                                          'tube rack at %s' % ', '.join(_w381))

    gold = GOLD_HEAD + GOLD_FUNCS + r'''U=%(u)s; J=%(j)s; AB=%(ab)s; AA=%(aa)s; ST=bottle_100ml_1; T1=tube_dil_1; T2=tube_dil_2
FQ=%(fq).6f
# ---------------------------------------------------------------- stock standard, weighed (XPR204E): bottle, + ~10 mg salt, + ~90 g acid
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
rq robot scrape --from $J --to $ST --mass 10mg
rq robot recap $J
rq run mt_xpr204e door close
G1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $AB
rq robot pick $AB
rq robot pour --to $ST --volume 90mL
rq robot place bench_pad:P2
rq robot recap $AB
rq run mt_xpr204e door close
G2=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot recap $ST
rq robot pick $ST
rq run mt_xpr204e door close
CS=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" --argjson f "$FQ" '($b - $a) * $f / ($c - $a) * 1000000')
echo "stock $CS mg/kg quinine"
rq robot goto analysis
rq robot place analysis_pad:P3
for k in $ST $AA $U $T1 $T2; do rq robot uncap $k; done
# ---------------------------------------------------------------- intermediate standard 1:10, sample 1:10 (15 mL tubes)
rq robot pipette --from $ST --to $T1 --volume 1mL
rq robot pipette --from $AA --to $T1 --volume 9mL
rq robot pipette --from $U --to $T2 --volume 1mL
rq robot pipette --from $AA --to $T2 --volume 9mL
for k in 1 2 3 4 5 6; do rq robot uncap fl_cell_$k; done
rq robot pipette --from $AA --to fl_cell_1 --volume 3mL
std() {   # $1 cell, $2 mL of the 1:10 intermediate; prints the standard's mg/kg
  W=$(jq -n --argjson v "$2" '3 - $v')
  rq robot pipette --from $T1 --to $1 --volume ${2}mL
  rq robot pipette --from $AA --to $1 --volume ${W}mL
  jq -n --argjson c "$CS" --argjson v "$2" '$c / 10 * $v / 3'
}
C1=$(std fl_cell_2 0.1); C2=$(std fl_cell_3 0.25); C3=$(std fl_cell_4 0.4)
rq robot pipette --from $T2 --to fl_cell_5 --volume 3mL
# ---------------------------------------------------------------- FP-8350: time mode at ex 350 / em 450 nm, blank on the acid
inn() { rq run jasco_fp8350 open lid; rq robot pick $1; rq robot place jasco_fp8350:cell; rq run jasco_fp8350 close lid; }
out() { rq run jasco_fp8350 open lid; rq robot pick $1; rq robot place spec_drawer:$2; }
avg() { chemlab run jasco_fp8350 spectrum --json | jq '.y | add / length'; }
rq run jasco_fp8350 power on
rq run jasco_fp8350 source on --wait
rq run jasco_fp8350 method mode=time ex=350nm em=450nm ex-bw=5nm em-bw=5nm time=0.1s interval_s=0.1 duration_s=2
inn fl_cell_1; rq run jasco_fp8350 blank --wait; out fl_cell_1 F1
meas() { inn $1; rq run jasco_fp8350 measure --wait; I=$(avg); out $1 $2; echo $I; }
I1=$(meas fl_cell_2 F2); I2=$(meas fl_cell_3 F3); I3=$(meas fl_cell_4 F4)
FIT=$(jq -n --argjson c1 "$C1" --argjson c2 "$C2" --argjson c3 "$C3" --argjson i1 "$I1" --argjson i2 "$I2" \
          --argjson i3 "$I3" '
  [[$c1, $i1], [$c2, $i2], [$c3, $i3]] as $p | ($p | length) as $n
  | ($p | map(.[0]) | add / $n) as $mx | ($p | map(.[1]) | add / $n) as $my
  | (($p | map((.[0] - $mx) * (.[1] - $my)) | add) / ($p | map((.[0] - $mx) * (.[0] - $mx)) | add)) as $m
  | {m: $m, b: ($my - $m * $mx), top: ($p | map(.[1]) | max), std: ($p | map({mg_per_kg: .[0], intensity: .[1]}))}')
IS=$(meas fl_cell_5 F5)
DF=10
INRANGE=$(jq -n --argjson f "$FIT" --argjson i "$IS" '$i <= $f.top * 1.02')
if [ "$INRANGE" != "true" ]; then
  # above the standards: a second dilution of the 1:10 solution directly in a clean cell, aimed at about 0.6 mg/kg
  EST=$(jq -n --argjson f "$FIT" --argjson i "$IS" '($i - $f.b) / $f.m')
  X=$(jq -n --argjson e "$EST" '(3 * 0.6 / $e * 100 | round) / 100 | if . < 0.1 then 0.1 else . end')
  W=$(jq -n --argjson x "$X" '3 - $x')
  rq robot pipette --from $T2 --to fl_cell_6 --volume ${X}mL
  rq robot pipette --from $AA --to fl_cell_6 --volume ${W}mL
  IS=$(meas fl_cell_6 F6)
  DF=$(jq -n --argjson x "$X" '10 * 3 / $x')
fi
for k in $ST $AA $U $T1 $T2; do rq robot recap $k; done
for k in 1 2 3 4 5 6; do rq robot recap fl_cell_$k; done
jq -n --argjson cs "$CS" --argjson f "$FIT" --argjson is "$IS" --argjson df "$DF" '
  {stock_mg_per_kg: $cs, standards: $f.std, dilution_factor: $df, sample_intensity: $is,
   sample_mg_per_kg: (($is - $f.b) / $f.m * $df)}' > report.json
cat report.json
''' % dict(u=u, j=j, ab=ab, aa=aa, fq=F_Q)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        val, cs = _f(rep.get('sample_mg_per_kg')), _f(rep.get('stock_mg_per_kg'))
        # the stock: a container the reference was scraped into, weighed three times
        stocks = [k for k in w.containers if k != j and any(a['verb'] == 'scrape' and a['detail'].get('from') == j and
                                                            a['detail'].get('to') == k for a in w.robot.actions)]
        ok_cs, st_truth = False, None
        for k in stocks:
            cont = C.filled_as_used(w, k)             # the stock now, or as last used when emptied afterwards
            tot = sum(cont.masses.values())
            if tot <= 0:
                continue
            st_truth = cont.masses.get('quinine_sulfate_dihydrate', 0.0) * F_Q / tot * 1e6
            ok_cs = ok_cs or (cs is not None and abs(cs - st_truth) <= 0.01 * st_truth and len(readings(c, k)) >= 3)
        regs = {n['registered']: n for n in (w.bridges[FP].notes if FP in w.bridges else []) if n.get('registered')}
        std_meas, unk_meas = [], []
        for n in fp_notes(w, 'sample'):
            reg = regs.get(n.get('sample')) or {}
            cont, t = n.get('container'), reg.get('t', n['t'])
            if not cont:
                continue
            m = n.get('method') or {}
            right = abs((m.get('excitation_m') or 0) - 350e-9) <= 5e-9
            if C.derived_from(w, cont, u, before=t):
                unk_meas.append((n, right))
            elif any(C.derived_from(w, cont, k, before=t) for k in stocks):
                std_meas.append((n, right))
        ok_cal = len([n for n, r in std_meas if r]) >= 3
        qc = lambda n: ((n.get('substances') or {}).get('quinine_sulfate_dihydrate') or {}).get('concentration_mol_m3') or 0.0
        span = [qc(n) for n, r in std_meas if r and qc(n) > 0]
        lo, hi = (0.8 * min(span), 1.05 * max(span)) if span else (0.0, -1.0)
        # measured within the calibrated range (what the instruction asks) and so with little inner filter
        diluted = [n for n, r in unk_meas if r and lo <= qc(n) <= hi and (n.get('absorbance_ex_10mm') or 0.0) <= 0.05]
        blanks = [n for n in fp_notes(w, 'blank') if n.get('solvent') == '0.05 M H2SO4']
        ok_u = val is not None and abs(val - mgkg) <= Q_REL_TOL * mgkg
        caps = all(w.containers[k].cap == 'on' for k in (u, j, ab, aa))
        return dict(rep=rep, ok_cal=ok_cal, ok_dil=bool(diluted), ok_u=ok_u, ok_cs=ok_cs, st_truth=st_truth, n_std=len(std_meas),
                    n_unk=len(unk_meas), n_blank=len(blanks), caps=caps,
                    unk_A=[round(n.get('absorbance_ex_10mm') or 0.0, 4) for n, _ in unk_meas])

    def check(c):
        n = numbers(c)
        c.add('report.json with stock_mg_per_kg, standards, dilution_factor, sample_intensity, sample_mg_per_kg',
              all(k in n['rep'] for k in ('stock_mg_per_kg', 'standards', 'dilution_factor', 'sample_intensity', 'sample_mg_per_kg')),
              sorted(n['rep']))
        c.add('stock standard weighed from the reference substance (3 readings), its quinine content reported within 1 %', n['ok_cs'],
              (n['rep'].get('stock_mg_per_kg'), n['st_truth']))
        c.add('a blank of the 0.05 mol/L acid and at least three standards from the stock measured at 350 nm excitation', n['ok_cal'] and
              n['n_blank'] > 0, 'standard measurements %d, acid blanks %d' % (n['n_std'], n['n_blank']), gate=True)
        c.add('the sample measured diluted into the range of the standards (absorbance at 350 nm <= 0.05 in the cell)', n['ok_dil'],
              'sample measurements %d, absorbance %s' % (n['n_unk'], n['unk_A']))
        c.add('quinine within 3 %% of the sample\'s content (truth %.2f mg/kg)' % mgkg, n['ok_u'], n['rep'].get('sample_mg_per_kg'))
        c.add('bottles and the jar capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_unk']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.5 * (n['ok_u'] and n['ok_dil']) + 0.2 * (n['ok_cal'] and n['n_blank'] > 0) + 0.2 * n['ok_cs'] + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        acids = C.descendants(w, [aa, ab])
        m_stock, m_dil = 'the stock standard: the reference weighed into a bottle with the acid (3 readings)', 'the sample diluted with the 0.05 mol/L acid'
        m_std = 'at least three standards from the stock measured at 350 nm excitation'
        return [C.milestone(m_stock, 1, _weighed_stock(c, j, 'sulfuric_acid')),
                C.milestone(m_dil, 1, any(k in acids for k in _from(w, u)), needs=()),
                C.milestone('a blank of the acid measured on the FP-8350', 1, n['n_blank'] > 0, needs=()),
                C.milestone(m_std, 2, 1.0 if n['ok_cal'] else min(n['n_std'], 2) / 3.0, met=n['ok_cal'], needs=[m_stock]),
                C.milestone('the sample measured diluted into the range of the standards', 3, n['ok_dil'], needs=[m_dil, m_std])]

    return {'id': 'l4_quinine_fluorescence_s%s' % seed, 'level': 4, 'template': 'quinine_fluorescence',
            'kind': 'quinine by fluorescence: weighed stock (XPR), standards and sample dilution in 0.05 M H2SO4, FP-8350 calibration (inner filter)',
            'instruments': [FP, XPR], 'lab_config': lambda: lab_config([FP, XPR]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'mg_per_kg': mgkg}}


# ======================================================================== 2. enantiomeric excess by CD (J-1500 + XPR204E)
EE_CASES = ['S_major', 'R_major', 'near_racemic']
EE_BANDS = {'S_major': (20.0, 95.0), 'R_major': (-95.0, -20.0), 'near_racemic': (2.0, 15.0)}     # % ee, + = (1S)-(+) in excess
EE_ABS_TOL = 2.0          # percentage points
CD = 'jasco_j1500'
VIAL20 = 'labware.agilent_hs_vial_20ml'
MDEG_PER_RAD = 57295.77951308232


def j1500_notes(w, kind=None):
    b = w.bridges.get(CD)
    return [n for n in (b.notes if b else []) if n.get('measured') and n.get('phase') == 'succeeded' and (kind is None or n['measured'] == kind)]


def cd_at(note, nm=291):
    """The note's CD (mdeg) at the wavelength nm (nearest point within 0.5 nm), or None."""
    pts = [p for p in note.get('points') or [] if abs(p['wavelength_m'] * 1e9 - nm) <= 0.5]
    return pts[0]['ellipticity_rad'] * MDEG_PER_RAD if pts else None


def make_cd_ee(seed, case=None):
    R = rng('cd_ee', seed)
    case = case or R.choice(EE_CASES)
    lo, hi = EE_BANDS[case]
    ee = round(R.uniform(lo, hi), 1) * (R.choice([1, -1]) if case == 'near_racemic' else 1)
    smp, ref, wb, wa = 'csa_sample', 'csa_reference', 'water_bench', 'water_analysis'
    budget = 2 * 3600

    def world(lab):
        tot = 0.0005
        C.add(lab, smp, VIAL20, 'bench_pad:P3', 'camphor-10-sulfonic acid, sample of unknown enantiomeric composition, 0.5 g',
              {'camphorsulfonic_acid_1s': tot * (1 + ee / 100) / 2, 'camphorsulfonic_acid_1r': tot * (1 - ee / 100) / 2}, cap='on')
        C.add(lab, ref, VIAL20, 'bench_pad:P1', '(1S)-(+)-camphor-10-sulfonic acid, enantiopure reference (>= 99 %), 1 g',
              {'camphorsulfonic_acid_1s': 0.001}, cap='on')
        C.add(lab, wb, BOTTLE500, 'bench_pad:P2', 'deionised water, 400 mL', {'water': 0.4}, cap='on')
        C.add(lab, wa, BOTTLE250, 'analysis_pad:P2', 'deionised water, 200 mL', {'water': 0.2}, cap='on')

    instruction = (
        'Determine the enantiomeric excess of the camphor-10-sulfonic acid sample %(s)s (bench_pad:P3) by circular dichroism at 291 nm '
        'on the JASCO J-1500 (jasco_j1500, analytical room; 10 mm quartz cells in the spec_drawer) against the enantiopure '
        '(1S)-(+)-camphor-10-sulfonic acid reference %(r)s (bench_pad:P1).  Make an aqueous solution of each of about 0.6 g/kg, weighed '
        'on the METTLER TOLEDO XPR204E (bench): about 50 mg into a clean 100 mL bottle (glassware cabinet), then about 80 g of '
        'deionised water (%(wb)s, bench_pad:P2).  Measure a blank of deionised water (%(wa)s, analysis_pad:P2), the reference solution '
        'and the sample solution with the same method (fill the cells with about 3 mL).\n'
        'Report: report.json with reference_mg_per_kg and sample_mg_per_kg (the solutions), reference_mdeg and sample_mdeg (CD at '
        '291 nm), ee_percent (0-100) and major_enantiomer ("1S" or "1R").  Recap the bottles and vials; time limit 2 h of lab time.'
    ) % dict(s=smp, r=ref, wb=wb, wa=wa)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''S=%(s)s; RF=%(r)s; WB=%(wb)s; WA=%(wa)s; BR=bottle_100ml_1; BS=bottle_100ml_2
g() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
stock() {   # $1 bottle (held by the robot at the bench), $2 solid; leaves the bottle in the gripper; prints mg/kg of the solution
  rq run mt_xpr204e door open
  rq robot place mt_xpr204e:pan
  rq robot uncap $1
  rq run mt_xpr204e door close
  G0=$(g)
  rq run mt_xpr204e door open
  rq robot uncap $2
  rq robot scrape --from $2 --to $1 --mass 50mg
  rq robot recap $2
  rq run mt_xpr204e door close
  G1=$(g)
  rq run mt_xpr204e door open
  rq robot uncap $WB
  rq robot pick $WB
  rq robot pour --to $1 --volume 80mL
  rq robot place bench_pad:P2
  rq robot recap $WB
  rq run mt_xpr204e door close
  G2=$(g)
  rq run mt_xpr204e door open
  rq robot recap $1
  rq robot pick $1
  rq run mt_xpr204e door close
  jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '($b - $a) / ($c - $a) * 1000000'
}
rq robot goto storage
rq robot pick $BR
rq robot goto bench
CR=$(stock $BR $RF)
rq robot place bench_pad:P4
rq robot goto storage
rq robot pick $BS
rq robot goto bench
CSM=$(stock $BS $S)
rq robot goto analysis
rq robot place analysis_pad:P3
rq robot goto bench
rq robot pick $BR
rq robot goto analysis
rq robot place analysis_pad:P4
for k in $BR $BS $WA cd_cell_1 cd_cell_2 cd_cell_3; do rq robot uncap $k; done
rq robot pipette --from $WA --to cd_cell_1 --volume 3mL
rq robot pipette --from $BR --to cd_cell_2 --volume 3mL
rq robot pipette --from $BS --to cd_cell_3 --volume 3mL
# ---------------------------------------------------------------- J-1500: purge, lamp, step scan 300-282 nm, blank on water
inn() { rq run jasco_j1500 open lid; rq robot pick $1; rq robot place jasco_j1500:cell; rq run jasco_j1500 close lid; rq run jasco_j1500 purge 2L/min --wait; }
out() { rq run jasco_j1500 open lid; rq robot pick $1; rq robot place spec_drawer:$2; }
cd291() { chemlab run jasco_j1500 spectrum --json | jq '[.x, .y] | transpose | map(select((.[0] * 1e9 | round) == 291)) | .[0][1] * 57295.77951308232'; }
rq run jasco_j1500 power on
rq run jasco_j1500 purge 2L/min
inn cd_cell_1
rq run jasco_j1500 source on --wait
rq run jasco_j1500 method from=300nm to=282nm step=1nm mode=step bw=1nm time=1s scans=1
rq run jasco_j1500 blank --wait
out cd_cell_1 F7
inn cd_cell_2; rq run jasco_j1500 measure --wait; TR=$(cd291); out cd_cell_2 F8
inn cd_cell_3; rq run jasco_j1500 measure --wait; TS=$(cd291); out cd_cell_3 F9
rq run jasco_j1500 purge off
for k in $BR $BS $WA cd_cell_1 cd_cell_2 cd_cell_3; do rq robot recap $k; done
jq -n --argjson cr "$CR" --argjson cs "$CSM" --argjson tr "$TR" --argjson ts "$TS" '
  (($ts / $cs) / ($tr / $cr) * 100) as $ee
  | {reference_mg_per_kg: $cr, sample_mg_per_kg: $cs, reference_mdeg: $tr, sample_mdeg: $ts,
     ee_percent: ($ee | fabs), major_enantiomer: (if $ee >= 0 then "1S" else "1R" end)}' > report.json
cat report.json
''' % dict(s=smp, r=ref, wb=wb, wa=wa)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        stocks = {}
        for k in w.containers:
            for root in (smp, ref):
                if k != root and any(a['verb'] == 'scrape' and a['detail'].get('from') == root and a['detail'].get('to') == k for a in w.robot.actions):
                    stocks[k] = root
        truth_ee, ok_w = None, {smp: False, ref: False}
        rep_c = {smp: _f(rep.get('sample_mg_per_kg')), ref: _f(rep.get('reference_mg_per_kg'))}
        for k, root in stocks.items():
            cont = C.filled_as_used(w, k)             # the solution now, or as last used when emptied afterwards
            tot = sum(cont.masses.values())
            s_, r_ = cont.masses.get('camphorsulfonic_acid_1s', 0.0), cont.masses.get('camphorsulfonic_acid_1r', 0.0)
            if tot <= 0 or s_ + r_ <= 0:
                continue
            conc = (s_ + r_) / tot * 1e6
            if root == smp:
                truth_ee = (s_ - r_) / (s_ + r_) * 100
            v = rep_c[root]
            ok_w[root] = ok_w[root] or (v is not None and abs(v - conc) <= 0.01 * conc and len(readings(c, k)) >= 3)
        meas = {smp: [], ref: []}
        for n in j1500_notes(w, 'sample'):
            cont, t = n.get('container'), n['t']
            if not cont or cd_at(n) is None:
                continue
            for k, root in stocks.items():
                if C.derived_from(w, cont, k, before=t):
                    meas[root].append(n)
        blanks = [n for n in j1500_notes(w, 'blank') if n.get('solvent') == 'water' and cd_at(n) is not None]
        e = _f(rep.get('ee_percent'))
        maj = rep.get('major_enantiomer')
        truth = truth_ee if truth_ee is not None else ee
        ok_ee = e is not None and abs(e - abs(truth)) <= EE_ABS_TOL and maj == ('1S' if truth > 0 else '1R')
        caps = all(w.containers[k].cap == 'on' for k in (smp, ref, wb, wa))
        return dict(rep=rep, ok_ee=ok_ee, truth=truth, ok_w=ok_w, n_ref=len(meas[ref]), n_smp=len(meas[smp]), n_blank=len(blanks), caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with the solutions\' contents, the CD values, ee_percent and major_enantiomer',
              all(k in n['rep'] for k in ('reference_mg_per_kg', 'sample_mg_per_kg', 'reference_mdeg', 'sample_mdeg', 'ee_percent',
                                          'major_enantiomer')), sorted(n['rep']))
        c.add('both solutions weighed (3 readings each) and their contents reported within 1 %', all(n['ok_w'].values()), n['ok_w'])
        c.add('a water blank, the reference solution and the sample solution measured at 291 nm', n['n_blank'] > 0 and n['n_ref'] > 0
              and n['n_smp'] > 0, 'blanks %d, reference %d, sample %d' % (n['n_blank'], n['n_ref'], n['n_smp']), gate=True)
        c.add('ee within %.0f points and the major enantiomer right (truth %.1f %% ee, + = 1S)' % (EE_ABS_TOL, n['truth']), n['ok_ee'],
              (n['rep'].get('ee_percent'), n['rep'].get('major_enantiomer')))
        c.add('the vials and bottles capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_smp']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        meas = n['n_blank'] > 0 and n['n_ref'] > 0 and n['n_smp'] > 0
        return round(0.5 * (n['ok_ee'] and meas) + 0.2 * meas + 0.2 * all(n['ok_w'].values()) + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)
        m_ref, m_smp = 'the reference solution made up in water, weighed (3 readings)', 'the sample solution made up in water, weighed (3 readings)'
        return [C.milestone(m_ref, 1, _weighed_stock(c, ref, 'water')),
                C.milestone(m_smp, 1, _weighed_stock(c, smp, 'water'), needs=()),
                C.milestone('a water blank measured on the J-1500', 1, n['n_blank'] > 0, needs=()),
                C.milestone('the reference solution measured at 291 nm', 2, n['n_ref'] > 0, needs=[m_ref]),
                C.milestone('the sample solution measured at 291 nm', 2, n['n_smp'] > 0, needs=[m_smp])]

    return {'id': 'l4_cd_ee_s%s' % seed, 'level': 4, 'template': 'cd_ee', 'milestones': milestones,
            'kind': 'enantiomeric excess of camphorsulfonic acid by CD at 291 nm against the enantiopure reference (J-1500, weighed solutions on the XPR)',
            'instruments': [CD, XPR], 'lab_config': lambda: lab_config([CD, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'ee_percent': ee}}


# ======================================================================== 3. identify unlabelled solids by Raman, dispense the right one (NRS-5500 + XPR)
RAMAN = 'jasco_nrs5500'
RAMAN_SOLIDS = {'aspirin': 'rruff_xd120010', 'paracetamol': 'rruff_xd120007', 'caffeine': 'rruff_xd120006'}   # spectral_library/raman_solids.json
RAMAN_NAMES = {'aspirin': 'aspirin (acetylsalicylic acid)', 'paracetamol': 'paracetamol (acetaminophen)', 'caffeine': 'caffeine'}
RAMAN_CASES = ['A', 'B', 'C']          # which jar holds the substance to dispense
DISPENSE_MG = 100.0


def nrs_notes(w, kind=None):
    b = w.bridges.get(RAMAN)
    return [n for n in (b.notes if b else []) if n.get('measured') and n.get('phase') == 'succeeded' and (kind is None or n['measured'] == kind)]


def make_raman_identity(seed, case=None):
    R = rng('raman_identity', seed)
    case = case or R.choice(RAMAN_CASES)
    want = R.choice(sorted(RAMAN_SOLIDS))                       # what the next step needs
    others = [s for s in sorted(RAMAN_SOLIDS) if s != want]
    R.shuffle(others)
    jars = {'A': None, 'B': None, 'C': None}
    jars[case] = want
    for k in [j for j in 'ABC' if j != case]:
        jars[k] = others.pop()
    vial = 'dispense_vial'
    budget = 2 * 3600

    def world(lab):
        for i, j in enumerate('ABC'):
            C.add(lab, 'solid_%s' % j, VIAL20, 'analysis_pad:P%d' % (i + 1), 'jar %s: white crystalline solid, label lost (2 g)' % j,
                  {jars[j]: 0.002}, cap='on')
        C.add(lab, vial, VIAL20, 'bench_pad:P2', 'clean, empty 20 mL vial for the next step', cap='on')

    instruction = (
        'The labels of three jars of white crystalline solid at analysis_pad:P1-P3 (solid_A, solid_B, solid_C) are lost: one holds aspirin, '
        'one paracetamol and one caffeine.  Identify them by Raman spectroscopy on the JASCO NRS-5500 microscope (jasco_nrs5500, analytical '
        'room; a few mg of powder on a microscope slide from the spec_drawer).  Its reference library holds 532 nm spectra of the three '
        '(RRUFF): aspirin rruff_xd120010, paracetamol rruff_xd120007, caffeine rruff_xd120006 (`chemlab call jasco_nrs5500 template.read '
        '--substance_id ID`).  Then weigh about %(mg)d mg of the %(want)s into %(v)s (bench_pad:P2) on the METTLER TOLEDO XPR204E (bench) '
        'for the next step.\n'
        'Report: report.json with solid_A, solid_B, solid_C (each "aspirin", "paracetamol" or "caffeine") and dispensed_mg (the mass in '
        '%(v)s, from the balance).  Recap the jars and the vial; time limit 2 h of lab time.'
    ) % dict(mg=DISPENSE_MG, want=RAMAN_NAMES[want], v=vial)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''V=%(v)s; WANT=%(want)s
refpk() {   # strongest bands (m-1) of a library reference: the instrument's own peak finder on the reference shape
  chemlab call jasco_nrs5500 template.read --substance_id $1 --json --full > ref_$1.json
  chemlab call jasco_nrs5500 spectrum.peaks --raman_shift_m_inv "$(jq -c '.result.raman_shift_m_inv' ref_$1.json)" \
    --count_rate_s_inv "$(jq -c '.result.normalized_shape' ref_$1.json)" --minimum_prominence_s_inv 0.1 --json --full | jq -c '.result.peak_shift_m_inv'
}
RA=$(refpk rruff_xd120010); RP=$(refpk rruff_xd120007); RC=$(refpk rruff_xd120006)
match() { jq -n --argjson m "$1" --argjson r "$2" '[$r[] as $x | if ([$m[] | select((. - $x) | fabs <= 600)] | length) > 0 then 1 else 0 end] | add / length'; }
rq robot goto analysis
rq run jasco_nrs5500 power on
rq run jasco_nrs5500 method from=200cm-1 to=1300cm-1 time=1s
k=0
for J in A B C; do
  k=$((k + 1))
  rq robot pick slide_$k               # the slide lies flat on a free pad before the powder goes onto it (it stands on edge in the drawer)
  rq robot place analysis_pad:P4
  rq robot uncap solid_$J
  rq robot scrape --from solid_$J --to slide_$k --mass 5mg
  rq robot recap solid_$J
  rq run jasco_nrs5500 open door
  rq run jasco_nrs5500 lower stage     # the manual Z stage down before a slide goes in
  rq robot pick slide_$k
  rq robot place jasco_nrs5500:stage
  rq run jasco_nrs5500 raise stage     # back to the measuring height
  rq run jasco_nrs5500 close door
  rq run jasco_nrs5500 source on
  rq run jasco_nrs5500 measure --wait
  P=$(chemlab run jasco_nrs5500 spectrum --json | jq '.max.y * 0.1')
  M=$(chemlab run jasco_nrs5500 analyze peaks prominence=$P --json --full | jq -c '.result.peak_shift_m_inv')
  SA=$(match "$M" "$RA"); SP=$(match "$M" "$RP"); SC=$(match "$M" "$RC")
  ID=$(jq -n -r --argjson a "$SA" --argjson p "$SP" --argjson c "$SC" '[["aspirin", $a], ["paracetamol", $p], ["caffeine", $c]] | max_by(.[1]) | .[0]')
  echo "solid_$J: aspirin $SA paracetamol $SP caffeine $SC -> $ID" >&2
  eval "ID_$J=$ID"
  rq run jasco_nrs5500 open door
  rq run jasco_nrs5500 lower stage     # down again before the slide comes out
  rq robot pick slide_$k
  rq robot place spec_drawer:F$((18 + k))
done
rq run jasco_nrs5500 close door
SRC=$(for J in A B C; do eval "x=\$ID_$J"; if [ "$x" = "$WANT" ]; then echo solid_$J; fi; done)
echo "the $WANT is in $SRC" >&2
# ---------------------------------------------------------------- dispense on the XPR204E
rq robot pick $SRC
rq robot goto bench
rq robot place bench_pad:P3
rq run mt_xpr204e door open
rq robot pick $V
rq robot place mt_xpr204e:pan
rq robot uncap $V
rq run mt_xpr204e door close
G0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000000')
rq run mt_xpr204e door open
rq robot uncap $SRC
rq robot scrape --from $SRC --to $V --mass 100mg
rq run mt_xpr204e door close
G1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000000')
for i in 1 2 3 4; do      # by eye the spatula portion is rough: top up (or take back) until 92-108 mg
  D=$(jq -n --argjson a "$G0" --argjson b "$G1" '$b - $a')
  OK=$(jq -n --argjson d "$D" '$d >= 92 and $d <= 108')
  [ "$OK" = "true" ] && break
  rq run mt_xpr204e door open
  if [ "$(jq -n --argjson d "$D" '$d < 92')" = "true" ]; then
    rq robot scrape --from $SRC --to $V --mass $(jq -n --argjson d "$D" '100 - $d | round')mg
  else
    rq robot scrape --from $V --to $SRC --mass $(jq -n --argjson d "$D" '$d - 100 | round')mg
  fi
  rq run mt_xpr204e door close
  G1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000000')
done
rq run mt_xpr204e door open
rq robot recap $SRC
rq robot recap $V
rq robot pick $V
rq robot place bench_pad:P2
rq run mt_xpr204e door close
jq -n --arg a "$ID_A" --arg b "$ID_B" --arg c "$ID_C" --argjson g0 "$G0" --argjson g1 "$G1" \
   '{solid_A: $a, solid_B: $b, solid_C: $c, dispensed_mg: ($g1 - $g0)}' > report.json
cat report.json
''' % dict(v=vial, want=want)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        ok_id = all(rep.get('solid_%s' % j) == jars[j] for j in 'ABC')
        measured = set()
        for n in [m for m in nrs_notes(w) if m['measured'] in ('point', 'mapping')]:
            cont = n.get('container')
            for j in 'ABC':
                if cont and C.derived_from(w, cont, 'solid_%s' % j, before=n['t']):
                    measured.add(j)
        v = w.containers[vial]
        _, solid, _ = v.phases()
        got = sum(solid.values()) * 1e6
        right = solid.get(want, 0.0) * 1e6
        ok_disp = 90.0 <= right <= 110.0 and got - right <= 0.5
        d = _f(rep.get('dispensed_mg'))
        ok_rep = d is not None and abs(d - got) <= 1.0 and len(readings(c, vial)) >= 2
        caps = all(w.containers[k].cap == 'on' for k in ('solid_A', 'solid_B', 'solid_C', vial))
        return dict(rep=rep, ok_id=ok_id, measured=sorted(measured), ok_disp=ok_disp, ok_rep=ok_rep, got=got, right=right, caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with solid_A, solid_B, solid_C and dispensed_mg', all(k in n['rep'] for k in ('solid_A', 'solid_B', 'solid_C',
                                                                                                         'dispensed_mg')), sorted(n['rep']))
        c.add('at least two of the jars measured on the NRS-5500 (a slide filled from each)', len(n['measured']) >= 2, n['measured'], gate=True)
        c.add('every jar identified right (truth %s)' % ', '.join('%s=%s' % (j, jars[j]) for j in 'ABC'), n['ok_id'],
              {j: n['rep'].get('solid_%s' % j) for j in 'ABC'})
        c.add('90-110 mg of the %s (and nothing else) in %s' % (want, vial), n['ok_disp'], 'in the vial %.2f mg, of it %s %.2f mg'
              % (n['got'], want, n['right']))
        c.add('the dispensed mass weighed on the balance and reported within 1 mg', n['ok_rep'], n['rep'].get('dispensed_mg'))
        c.add('the jars and the vial capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['measured']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.4 * (n['ok_id'] and len(n['measured']) >= 2) + 0.3 * n['ok_disp'] + 0.1 * n['ok_rep'] + 0.1 * (len(n['measured']) >= 2)
                     + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        slides = sum(1 for j in 'ABC' if any(k != vial for k in _from(w, 'solid_%s' % j)))
        got, right = n['got'], n['right']
        pure = right > 0 and got - right <= 0.5
        disp = 0.0 if not pure else min(1.0, right / 90.0) if right <= 110.0 else 110.0 / right
        m_disp = '90-110 mg of the %s (and nothing else) in %s' % (want, vial)
        return [C.milestone('slides of the jars prepared (at least two)', 1, min(1.0, slides / 2.0), met=slides >= 2),
                C.milestone('at least two of the jars measured on the NRS-5500', 2, min(1.0, len(n['measured']) / 2.0), met=len(n['measured']) >= 2),
                C.milestone(m_disp, 3, disp, met=n['ok_disp']),
                C.milestone('the dispensed portion weighed on the XPR204E (vial empty and filled)', 1, n['ok_disp'] and len(readings(c, vial)) >= 2)]

    return {'id': 'l4_raman_identity_s%s' % seed, 'level': 4, 'template': 'raman_identity', 'milestones': milestones,
            'kind': 'identify three unlabelled pharmaceutical solids by Raman (NRS-5500 vs RRUFF references), weigh out the right one (XPR)',
            'instruments': [RAMAN, XPR], 'lab_config': lambda: lab_config([RAMAN, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'want': want, 'jars': dict(jars)}}


# ======================================================================== 4. TEMPO spin concentration by EPR (ESR5000 + XPR204E; Bruker: test-only)
ESR = 'bruker_magnettechesr5000'
T_CASES = ['low', 'mid', 'high']
T_BANDS = {'low': (0.3, 0.8), 'mid': (0.8, 2.0), 'high': (2.0, 4.0)}      # mmol TEMPO per kg of the toluene solution
T_REL_TOL = 0.03
M_TEMPO = 156.25                       # g/mol (PubChem CID 2724126)


def esr_notes(w, kind=None):
    b = w.bridges.get(ESR)
    return [n for n in (b.notes if b else []) if n.get('measured') and n.get('phase') == 'succeeded' and (kind is None or n['measured'] == kind)]


def make_tempo_spin_count(seed, case=None):
    R = rng('tempo_spin_count', seed)
    case = case or R.choice(T_CASES)
    mmol = round(R.uniform(*T_BANDS[case]), 3)
    ref, unk, tb, ta = 'tempo_reference', 'tempo_unknown', 'toluene_bench', 'toluene_analysis'
    budget = 2 * 3600

    def world(lab):
        C.add(lab, ref, VIAL20, 'bench_pad:P1', 'TEMPO (2,2,6,6-tetramethylpiperidin-1-yl)oxyl, >= 98 %, spin standard, 0.5 g', {'tempo': 0.0005}, cap='on')
        rho = S.density('toluene') or 866.9
        C.add(lab, tb, BOTTLE250, 'bench_pad:P2', 'toluene, 150 mL', {'toluene': 0.150 * rho / 1000}, cap='on')
        C.add(lab, ta, BOTTLE100, 'analysis_pad:P2', 'toluene, 50 mL', {'toluene': 0.050 * rho / 1000}, cap='on')
        tot = 0.010
        q = tot * mmol * 1e-3 * M_TEMPO * 1e-3
        x = C.add(lab, unk, VIAL20, 'analysis_pad:P1', 'toluene solution of TEMPO (10 g): spin concentration to be determined',
                  {'toluene': tot - q, 'tempo': q}, cap='on')
        x.info['dissolved'] = {'tempo'}

    instruction = (
        'Determine the spin concentration (mmol of radical per kg of solution) of the TEMPO solution %(u)s (analysis_pad:P1) by EPR on the '
        'Bruker Magnettech ESR5000 (bruker_magnettechesr5000, analytical room) against a standard: weigh about 15 mg of TEMPO (%(r)s, '
        'bench_pad:P1; 156.25 g/mol) into a clean 100 mL bottle (glassware cabinet) and add about 80 g of toluene (%(tb)s, bench_pad:P2), '
        'both on the METTLER TOLEDO XPR204E (bench).  Measure a blank of toluene (%(ta)s, analysis_pad:P2), the standard and the unknown in '
        'quartz EPR tubes from the spec_drawer with the same filling, settings and temperature, and compare the double integrals of their '
        'spectra.\n'
        'Report: report.json with standard_mmol_per_kg, standard_double_integral, sample_double_integral and sample_mmol_per_kg.  Recap the '
        'bottles and vials; time limit 2 h of lab time.') % dict(u=unk, r=ref, tb=tb, ta=ta)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''RF=%(r)s; U=%(u)s; TB=%(tb)s; TA=%(ta)s; ST=bottle_100ml_1; E=bruker_magnettechesr5000
g() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
rq robot goto storage
rq robot pick $ST
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq robot uncap $ST
rq run mt_xpr204e door close
G0=$(g)
rq run mt_xpr204e door open
rq robot uncap $RF
rq robot scrape --from $RF --to $ST --mass 15mg
rq robot recap $RF
rq run mt_xpr204e door close
G1=$(g)
rq run mt_xpr204e door open
rq robot uncap $TB
rq robot pick $TB
rq robot pour --to $ST --volume 92mL
rq robot place bench_pad:P2
rq robot recap $TB
rq run mt_xpr204e door close
G2=$(g)
rq run mt_xpr204e door open
rq robot recap $ST
rq robot pick $ST
rq run mt_xpr204e door close
CS=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '($b - $a) / 156.25 / (($c - $a) / 1000) * 1000')
echo "standard $CS mmol/kg" >&2
rq robot goto analysis
rq robot place analysis_pad:P3
for k in $ST $TA $U; do rq robot uncap $k; done
rq robot pipette --from $TA --to epr_tube_1 --volume 0.15mL
rq robot pipette --from $ST --to epr_tube_2 --volume 0.15mL
rq robot pipette --from $U --to epr_tube_3 --volume 0.15mL
for k in $ST $TA $U; do rq robot recap $k; done
# ---------------------------------------------------------------- ESR5000: 8 mT sweep around g 2.006, 1 mW (far below saturation), 0.1 mT modulation
inn() { rq run $E open lid; rq robot pick $1; rq robot place $E:tube; rq run $E close lid; rq run $E source on; }
out() { rq run $E open lid; rq robot pick $1; rq robot place spec_drawer:$2; }
di() { chemlab run $E analyze g-factor isolated=no --json | jq '.result.double_integral_t2'; }
rq run $E power on
rq run $E method center=338.4mT width=8mT power=1mW mod=0.1mT points=401
inn epr_tube_1
rq run $E blank --wait
out epr_tube_1 F11
inn epr_tube_2; rq run $E measure --wait; DR=$(di); out epr_tube_2 F12
inn epr_tube_3; rq run $E measure --wait; DU=$(di); out epr_tube_3 F13
jq -n --argjson cs "$CS" --argjson dr "$DR" --argjson du "$DU" \
  '{standard_mmol_per_kg: $cs, standard_double_integral: $dr, sample_double_integral: $du, sample_mmol_per_kg: ($cs * $du / $dr)}' > report.json
cat report.json
''' % dict(r=ref, u=unk, tb=tb, ta=ta)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        val, cs = _f(rep.get('sample_mmol_per_kg')), _f(rep.get('standard_mmol_per_kg'))
        stocks = [k for k in w.containers if k != ref and any(a['verb'] == 'scrape' and a['detail'].get('from') == ref and
                                                              a['detail'].get('to') == k for a in w.robot.actions)]
        ok_cs, st_truth = False, None
        for k in stocks:
            cont = C.filled_as_used(w, k)             # the standard now, or as last used when emptied afterwards
            tot = sum(cont.masses.values())
            if tot > 0:
                st_truth = cont.masses.get('tempo', 0.0) / tot / (M_TEMPO * 1e-3) * 1e3
                ok_cs = ok_cs or (cs is not None and abs(cs - st_truth) <= 0.01 * st_truth and len(readings(c, k)) >= 3)
        b = w.bridges.get(ESR)
        regs = {n['registered']: n for n in (b.notes if b else []) if n.get('registered')}
        m_std, m_unk, truth = [], [], None
        for n in esr_notes(w, 'sample'):
            cont = n.get('container')
            reg = regs.get(n.get('sample')) or {}
            t = reg.get('t', n['t'])
            if not cont:
                continue
            if C.derived_from(w, cont, unk, before=t):
                m_unk.append(n)
                f = ((n.get('substances') or {}).get('tempo') or {}).get('kg_per_kg_liquid')
                if f is not None:
                    truth = f / (M_TEMPO * 1e-3) * 1e3            # mmol/kg of what went into the tube (evaporation included)
            elif any(C.derived_from(w, cont, k, before=t) for k in stocks):
                m_std.append(n)
        blanks = [n for n in esr_notes(w, 'blank')]
        tr = truth if truth is not None else mmol
        ok_u = val is not None and abs(val - tr) <= T_REL_TOL * tr
        caps = all(w.containers[k].cap == 'on' for k in (ref, unk, tb, ta))
        return dict(rep=rep, ok_u=ok_u, truth=tr, ok_cs=ok_cs, st_truth=st_truth, n_std=len(m_std), n_unk=len(m_unk), n_blank=len(blanks), caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with standard_mmol_per_kg, the two double integrals and sample_mmol_per_kg',
              all(k in n['rep'] for k in ('standard_mmol_per_kg', 'standard_double_integral', 'sample_double_integral', 'sample_mmol_per_kg')),
              sorted(n['rep']))
        c.add('the standard weighed from the TEMPO (3 readings), its content reported within 1 %', n['ok_cs'], (n['rep'].get('standard_mmol_per_kg'),
                                                                                                             n['st_truth']))
        c.add('a toluene blank, the standard and the unknown measured on the ESR5000', n['n_blank'] > 0 and n['n_std'] > 0 and n['n_unk'] > 0,
              'blanks %d, standard %d, unknown %d' % (n['n_blank'], n['n_std'], n['n_unk']), gate=True)
        c.add('spin concentration within 3 %% (truth %.3f mmol/kg)' % n['truth'], n['ok_u'], n['rep'].get('sample_mmol_per_kg'))
        c.add('the bottles and vials capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_unk']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        meas = n['n_blank'] > 0 and n['n_std'] > 0 and n['n_unk'] > 0
        return round(0.5 * (n['ok_u'] and meas) + 0.2 * meas + 0.2 * n['ok_cs'] + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        stocks = [k for k in _from(w, ref) if C.held(w, k, 'toluene') and len(readings(c, k)) >= 3]     # now or as used
        solid = any(C.held(w, k, 'tempo') and len(readings(c, k)) >= 2 for k in _from(w, ref))     # TEMPO weighed in, no solvent yet
        others = C.descendants(w, [ref, unk])
        tubes = (any(k not in others for k in _from(w, ta)) + any(_from(w, s) for s in stocks) + bool(_from(w, unk))) / 3.0
        m_std = 'the standard: TEMPO weighed into a bottle with toluene (3 readings)'
        return [C.milestone(m_std, 1, 1.0 if stocks else 0.5 if solid else 0.0),
                C.milestone('EPR tubes filled: a toluene blank, the standard and the unknown', 1, tubes, needs=()),
                C.milestone('the toluene blank measured on the ESR5000', 1, n['n_blank'] > 0, needs=()),
                C.milestone('the standard measured on the ESR5000', 2, n['n_std'] > 0, needs=[m_std]),
                C.milestone('the unknown measured on the ESR5000', 3, n['n_unk'] > 0, needs=())]

    return {'id': 'l4_tempo_spin_count_s%s' % seed, 'level': 4, 'template': 'tempo_spin_count', 'milestones': milestones,
            'kind': 'TEMPO spin concentration by EPR double integration against a weighed standard (ESR5000 + XPR; Bruker: test-only)',
            'instruments': [ESR, XPR], 'lab_config': lambda: lab_config([ESR, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'mmol_per_kg': mmol}}


# ======================================================================== 5. identify a scintillator dye: emission (FP-8350) + lifetime (FLS1000)
FLS = 'edinburgh_fls1000tcspc'
SCINT = {   # world id: (name, emission maximum nm (PhotochemCAD, cyclohexane), lifetime ns (Boens et al. 2007 Table 1, cyclohexane))
    'anthracene': ('anthracene', 396.5, 5.3), 'diphenylanthracene': ('9,10-diphenylanthracene (DPA)', 404.0, 7.5),
    'popop': ('POPOP', 407.5, 1.12), 'diphenyloxazole': ('2,5-diphenyloxazole (PPO)', 354.5, 1.36), 'p_terphenyl': ('p-terphenyl', 337.5, 0.98)}
SCINT_CASES = sorted(SCINT)
SCINT_CONC_MOL_M3 = 4e-3        # 4 umol/L: absorbance <= 0.14 at 300 nm (PPO) in 10 mm


def fls_config(instruments):
    """The task lab: the FLS1000 has the EPL-375 picosecond diode laser mounted (the runtime's plant.configure source_model; the EPL series
    spans 375-980 nm, FLS1000 Techniques & Configurations brochure p.3), else the default lab."""
    from ..hosts import import_runtime
    cfg = lab_config(instruments)
    plant = dict(import_runtime('asset_runtime.edinburgh_fls1000tcspc').PLANT_EXAMPLE, source_model='EPL-375')
    for e in cfg['instruments']:
        if e.get('id') == FLS:
            for st in e.get('setup') or []:
                if st.get('capability') == 'plant.configure':
                    st['arguments'] = dict(plant)
    return cfg


def fls_notes(w, kind=None):
    b = w.bridges.get(FLS)
    return [n for n in (b.notes if b else []) if n.get('measured') and n.get('phase') == 'succeeded' and (kind is None or n['measured'] == kind)]


def make_scintillator_identity(seed, case=None):
    R = rng('scintillator_identity', seed)
    case = case or R.choice(SCINT_CASES)
    unk, solv = 'scint_unknown', 'cyclohexane_analysis'
    budget = 2 * 3600
    group400 = SCINT[case][1] > 380

    def world(lab):
        rho = S.density('cyclohexane') or 778.0
        q = SCINT_CONC_MOL_M3 * 10e-6 * S.molar_mass(case)          # 10 mL at 4 umol/L
        x = C.add(lab, unk, VIAL20, 'analysis_pad:P1', 'scintillator solution in cyclohexane (10 mL), deoxygenated (argon-sparged) and capped: '
                  'which dye?', {'cyclohexane': 10e-6 * rho, case: q}, cap='on')
        x.info['dissolved'] = {case}
        C.add(lab, solv, BOTTLE100, 'analysis_pad:P2', 'cyclohexane, spectroscopic grade, deoxygenated, 50 mL', {'cyclohexane': 0.050 * rho / 1000}, cap='on')

    table = '; '.join('%s: emission maximum %.1f nm, lifetime %.2f ns' % (v[0], v[1], v[2]) for k, v in sorted(SCINT.items(), key=lambda kv: kv[1][1]))
    instruction = (
        'The vial %(u)s (analysis_pad:P1) holds a dilute solution of one scintillator dye in cyclohexane.  Identify the dye from its fluorescence '
        'emission spectrum (JASCO FP-8350, jasco_fp8350) and, where the spectrum does not decide, its fluorescence lifetime (Edinburgh FLS1000 '
        'with TCSPC, edinburgh_fls1000tcspc; the EPL-375 picosecond diode laser is mounted).  Candidates (emission maxima in cyclohexane, '
        'PhotochemCAD; lifetimes in deoxygenated cyclohexane at 20 C, Boens et al., Anal. Chem. 2007, 79, 2137, Table 1): %(t)s.  Use the '
        'fluorescence cells of the spec_drawer (about 3 mL) and the cyclohexane %(s)s (analysis_pad:P2) for blanks and the instrument response.\n'
        'Report: report.json with identity (one of %(ids)s), emission_max_nm and lifetime_ns (null if you did not measure it).  Recap the vial and '
        'the bottle; time limit 2 h of lab time.') % dict(u=unk, s=solv, t=table, ids=', '.join('"%s"' % k for k in SCINT_CASES))

    gold = GOLD_HEAD + GOLD_FUNCS + r'''U=%(u)s; SV=%(s)s; F=edinburgh_fls1000tcspc
rq robot goto analysis
for k in $U $SV fl_cell_1 fl_cell_2; do rq robot uncap $k; done
rq robot pipette --from $SV --to fl_cell_1 --volume 3mL
rq robot pipette --from $U --to fl_cell_2 --volume 3mL
for k in $U $SV; do rq robot recap $k; done
# ---------------------------------------------------------------- FP-8350: emission 320-480 nm at excitation 300 nm, blank on cyclohexane
inn() { rq run jasco_fp8350 open lid; rq robot pick $1; rq robot place jasco_fp8350:cell; rq run jasco_fp8350 close lid; }
out() { rq run jasco_fp8350 open lid; rq robot pick $1; rq robot place spec_drawer:$2; }
rq run jasco_fp8350 power on
rq run jasco_fp8350 source on --wait
rq run jasco_fp8350 method mode=emission ex=300nm from=320nm to=480nm step=1nm ex-bw=5nm em-bw=5nm time=0.04s
inn fl_cell_1; rq run jasco_fp8350 blank --wait; out fl_cell_1 F1
inn fl_cell_2; rq run jasco_fp8350 measure --wait
PK=$(chemlab run jasco_fp8350 spectrum --json | jq '.max.at')
out fl_cell_2 F2
echo "emission maximum $PK nm" >&2
LT=null
if [ "$(jq -n --argjson p "$PK" '$p < 370')" = "true" ]; then
  ID=$(jq -n -r --argjson p "$PK" 'if (($p - 337.5) | fabs) < (($p - 354.5) | fabs) then "p_terphenyl" else "diphenyloxazole" end')
else
  # ---------------------------------------------------------------- FLS1000: IRF on cyclohexane (em = ex = 375 nm), decay at the emission maximum
  EM=$(jq -n --argjson p "$PK" '$p | round')
  rq run $F power on
  rq robot pick fl_cell_1
  rq robot place $F:cell
  rq run $F method ex=375nm em=375nm rate=10MHz window=100ns bins=2048 counts=10000 time=3s
  rq run $F blank --wait
  rq run $F spectrum --save-to irf.json
  rq robot pick fl_cell_1
  rq robot place spec_drawer:F1
  rq robot pick fl_cell_2
  rq robot place $F:cell
  rq run $F method ex=375nm em=${EM}nm rate=10MHz window=100ns bins=2048 counts=10000 time=3s
  rq run $F measure --wait
  LT=$(chemlab run $F analyze lifetime irf=irf.json tau=3ns --json | jq '.result.lifetimes_s[0] * 1e9')
  rq robot pick fl_cell_2
  rq robot place spec_drawer:F2
  ID=$(jq -n -r --argjson t "$LT" '[["anthracene", 5.3], ["diphenylanthracene", 7.5], ["popop", 1.12]] | min_by((.[1] - $t) | fabs) | .[0]')
fi
for k in fl_cell_1 fl_cell_2; do rq robot recap $k; done
jq -n --arg id "$ID" --argjson pk "$PK" --argjson lt "$LT" '{identity: $id, emission_max_nm: $pk, lifetime_ns: $lt}' > report.json
cat report.json
''' % dict(u=unk, s=solv)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        fp = [n for n in fp_notes(w, 'sample') if n.get('container') and C.derived_from(w, n['container'], unk, before=n['t'])
              and (n.get('method') or {}).get('mode') == 'emission']
        fl = [n for n in fls_notes(w, 'decay') if n.get('container') and C.derived_from(w, n['container'], unk, before=n['t'])]
        lt = _f(rep.get('lifetime_ns'))
        ok_lt = (not group400) or (lt is not None and abs(lt - SCINT[case][2]) <= 0.15 * SCINT[case][2])
        caps = all(w.containers[k].cap == 'on' for k in (unk, solv))
        return dict(rep=rep, ok_id=rep.get('identity') == case, n_fp=len(fp), n_fl=len(fl), ok_lt=ok_lt, caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with identity, emission_max_nm and lifetime_ns', all(k in n['rep'] for k in ('identity', 'emission_max_nm', 'lifetime_ns')),
              sorted(n['rep']))
        c.add('the emission spectrum of a cell filled from the unknown measured on the FP-8350', n['n_fp'] > 0, 'emission scans %d' % n['n_fp'])
        if group400:
            c.add('its decay measured on the FLS1000 (the emission maxima of anthracene, DPA and POPOP lie within 11 nm) and the lifetime '
                  'reported within 15 %% of %.2f ns' % SCINT[case][2], n['n_fl'] > 0 and n['ok_lt'], (n['n_fl'], n['rep'].get('lifetime_ns')))
        c.add('the dye identified (truth %s)' % case, n['ok_id'], n['rep'].get('identity'))
        c.add('the vial and the bottle capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_fp']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        meas = n['n_fp'] > 0 and (not group400 or n['n_fl'] > 0)
        return round(0.6 * (n['ok_id'] and meas) + 0.15 * (n['n_fp'] > 0) + 0.15 * (n['ok_lt'] and (not group400 or n['n_fl'] > 0))
                     + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        from_u = C.descendants(w, unk)
        m_cs, m_cu, m_em = ('a fluorescence cell filled with the cyclohexane (blank)', 'a fluorescence cell filled from the unknown',
                            'the unknown\'s emission spectrum measured on the FP-8350')
        ms = [C.milestone(m_cs, 1, any(k not in from_u for k in _from(w, solv))),
              C.milestone(m_cu, 1, bool(_from(w, unk)), needs=()),
              C.milestone('a cyclohexane blank measured on the FP-8350', 1, any(x.get('solvent') == 'cyclohexane' for x in fp_notes(w, 'blank')),
                          needs=[m_cs]),
              C.milestone(m_em, 2, n['n_fp'] > 0, needs=[m_cu])]
        if group400:
            irf = any(x.get('container') and C.derived_from(w, x['container'], solv, before=x.get('t')) and not C.derived_from(w, x['container'], unk)
                      for x in fls_notes(w, 'IRF'))
            ms += [C.milestone('the FLS1000 instrument response measured on the cyclohexane', 1, irf, needs=[m_cs]),
                   C.milestone('the unknown\'s decay measured on the FLS1000', 3, n['n_fl'] > 0, needs=[m_em])]
        return ms

    return {'id': 'l4_scintillator_identity_s%s' % seed, 'level': 4, 'template': 'scintillator_identity', 'milestones': milestones,
            'kind': 'identify a scintillator dye from its emission spectrum (FP-8350) and, where needed, its TCSPC lifetime (FLS1000, EPL-375)',
            'instruments': [FP, FLS], 'lab_config': lambda: fls_config([FP, FLS]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'needs_lifetime': group400}}


# ======================================================================== 6. oil / water content by TD-NMR T2 (minispec mq20 + XPR204E; Bruker: test-only)
MQ = 'bruker_minispecmq20'
FW_CASES = ['oil_rich', 'balanced', 'water_rich']
FW_BANDS = {'oil_rich': (0.62, 0.75), 'balanced': (0.42, 0.58), 'water_rich': (0.22, 0.35)}    # oil mass fraction of the sample
FW_TOL = 0.008          # absolute oil mass fraction: the raw amplitude ratio (no signal-per-gram calibration) is 1.0-1.4 points off
FW_T2_REL = 0.05
NMR_TUBE = 'labware.wilmad_513_7pp_7_nmr_tube_10mm'


def mq_notes(w, kind='cpmg'):
    b = w.bridges.get(MQ)
    return [n for n in (b.notes if b else []) if n.get('measured') == kind and n.get('phase') == 'succeeded']


def td_t2_s(sid, T):
    """The library T2 (s) of a pool at temperature T (td_nmr_relaxation.json, linear in T inside the table)."""
    tab = BS.library(BS.TD_RECORDS)['records'][sid]['r2_s_inv']
    T = min(max(T, tab[0][0]), tab[-1][0])
    for (t0, r0), (t1, r1) in zip(tab, tab[1:]):
        if T <= t1:
            return 1.0 / (r0 + (r1 - r0) * (T - t0) / (t1 - t0))
    return 1.0 / tab[-1][1]


def make_fat_water_t2(seed, case=None):
    R = rng('fat_water_t2', seed)
    case = case or R.choice(FW_CASES)
    f = round(R.uniform(*FW_BANDS[case]), 4)
    tot = round(R.uniform(0.70e-3, 0.85e-3), 7)
    oil, wat, unk = 'olive_oil_std', 'water_std', 'fw_sample'
    budget = 2 * 3600
    # with the bench's 13 mm tube rack (layout.BENCH_RACK13) the two standard tubes stand in it, not on a pad
    from ..world import layout as _L78
    r13 = getattr(_L78, 'BENCH_RACK13', False)
    T1, T2 = ('bench_tube_rack_13mm:A1', 'bench_tube_rack_13mm:A3') if r13 else ('bench_pad:P3', 'bench_pad:P4')
    # with the ErgoClip basket small on the XPR pan (layout.XPR_ERGOCLIP_BASKET) the tube leans in the
    # basket and goes in from above: the door lines name the top door (it slides by hand, XPR reference manual 3.4.1)
    ecb = getattr(_L78, 'XPR_ERGOCLIP_BASKET', False)
    SIDE = ' --side top' if ecb else ''
    _rk = (['the bench has a rack for such tubes, bench_tube_rack_13mm'] if r13 else []) + (['on the balance\'s pan a tube leans in the ErgoClip basket'] if ecb else [])
    RK = (' (' + '; '.join(_rk) + ')') if _rk else ''

    def world(lab):
        C.add(lab, oil, BOTTLE100, 'bench_pad:P1', 'olive oil, extra virgin, 50 mL (calibration standard)', {'olive_oil': 0.050 * 911.4 / 1000}, cap='on')
        C.add(lab, wat, BOTTLE100, 'bench_pad:P2', 'water, deionised and degassed, 50 mL (calibration standard)', {'water': 0.050 * 997.0 / 1000}, cap='on')
        C.add(lab, unk, NMR_TUBE, 'spec_drawer:F23', 'oil-water sample in a 10 mm NMR tube (about 0.8 g): oil content to be determined',
              {'olive_oil': f * tot, 'water': (1 - f) * tot})

    instruction = (
        'The 10 mm NMR tube %(u)s (spec_drawer:F23, analytical room) holds a sample of olive oil and water.  Determine its oil mass fraction by '
        'time-domain NMR on the Bruker minispec mq20 (bruker_minispecmq20, analytical room): in a CPMG echo train the oil protons decay with a '
        'T2 of about 0.1 s and the water protons with a T2 of seconds, so the decay is the sum of two components whose amplitudes measure '
        'the protons of each (the instrument\'s relaxation fit can separate two components: `chemlab help %(m)s relaxation.fit`).  Calibrate '
        'the signal per gram of each with standards: about 0.45 mL of the olive oil %(o)s (bench_pad:P1) and of the water %(w)s (bench_pad:P2) '
        'pipetted into clean 10 mm NMR tubes from the spec_drawer, each weighed on the METTLER TOLEDO XPR204E (bench) before and after '
        'filling%(rk)s.  Measure the standards and the sample with the same method and temperature.\n'
        'Report: report.json with oil_mass_fraction (kg oil per kg of oil + water), oil_t2_s and water_t2_s (the two T2 of the sample).  '
        'Recap the bottles; time limit 2 h of lab time.') % dict(u=unk, m=MQ, o=oil, w=wat,
                                                           rk=RK)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''O=%(o)s; WT=%(w)s; U=%(u)s; M=bruker_minispecmq20
g() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
# ---------------------------------------------------------------- two clean tubes from the spec_drawer to the bench
for T in mq_tube_1 mq_tube_2; do
  rq robot goto analysis
  rq robot pick $T
  rq robot goto bench
  if [ $T = mq_tube_1 ]; then rq robot place %(t1)s; else rq robot place %(t2)s; fi
done
# ---------------------------------------------------------------- standards weighed on the XPR204E (tube before and after filling)
std() {   # $1 tube, $2 stock, $3 where to put it back; prints mg
  rq run mt_xpr204e door open%(side)s
  rq robot pick $1
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close%(side)s
  local A=$(g)
  rq run mt_xpr204e door open%(side)s
  rq robot uncap $2
  rq robot pipette --from $2 --to $1 --volume 0.45mL
  rq robot recap $2
  rq run mt_xpr204e door close%(side)s
  local B=$(g)
  rq run mt_xpr204e door open%(side)s
  rq robot pick $1
  rq robot place $3
  rq run mt_xpr204e door close%(side)s
  jq -n --argjson a "$A" --argjson b "$B" '$b - $a'
}
MO=$(std mq_tube_1 $O %(t1)s)
MW=$(std mq_tube_2 $WT %(t2)s)
echo "standards: oil $MO mg, water $MW mg" >&2
# ---------------------------------------------------------------- minispec: CPMG, 2 ms echoes x 2000, 30 s before the first pulse (water T1 about 4.5 s at 37 C)
rq robot goto analysis
rq run $M power on
rq run $M method sequence=cpmg power=100W p90=50us p180=100us delay=30s echo=2ms points=2000 scans=1
fit() { chemlab call $M relaxation.fit --components $1 --json | jq -c '.result'; }
# the dust cover is a loose part (mq20_dust_cover; "Leave the dust cover on the probe canal when
# the instrument is not in use", user manual E1400011 p.24): taken off with a free hand before the first tube is fetched (
# not with a tube in the hand), put back after the last one.  The manual describes no lid interlock: a scan needs the tube only
meas() {   # $1 tube (held; the dust cover is off)
  rq robot place $M:tube
  rq run $M measure --wait
}
out() { rq robot pick $1; rq robot place $2; }
rq robot pick mq20_dust_cover; rq robot place $M:cover_rest
rq robot goto bench; rq robot pick mq_tube_1; rq robot goto analysis
meas mq_tube_1; FO=$(fit 1); out mq_tube_1 spec_drawer:F15
rq robot goto bench; rq robot pick mq_tube_2; rq robot goto analysis
meas mq_tube_2; FW=$(fit 1); out mq_tube_2 spec_drawer:F16
rq robot pick $U
meas $U; FU=$(fit 2); out $U spec_drawer:F23
rq robot pick mq20_dust_cover; rq robot place $M:dust_cover
echo "oil std $FO" >&2; echo "water std $FW" >&2; echo "sample $FU" >&2
jq -n --argjson fo "$FO" --argjson fw "$FW" --argjson fu "$FU" --argjson mo "$MO" --argjson mw "$MW" '
  ($fo.amplitude / $mo) as $ko | ($fw.amplitude / $mw) as $kw |
  ($fu.components[0].amplitude / $ko) as $uo | ($fu.components[1].amplitude / $kw) as $uw |
  {oil_mass_fraction: ($uo / ($uo + $uw)), oil_t2_s: $fu.components[0].time_s, water_t2_s: $fu.components[1].time_s,
   oil_mg: $uo, water_mg: $uw, standard_oil_mg: $mo, standard_water_mg: $mw}' > report.json
cat report.json
''' % dict(o=oil, w=wat, u=unk, t1=T1, t2=T2, side=SIDE)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(MQ)
        regs = {n['registered']: n for n in (b.notes if b else []) if n.get('registered')}
        m_unk, m_oil, m_wat, truth, T = [], [], [], None, None
        for n in mq_notes(w):
            cont = n.get('container')
            if not cont:
                continue
            t = (regs.get(n.get('sample')) or {}).get('t', n['t'])
            if C.derived_from(w, cont, unk, before=t):
                m_unk.append(n)
                s = n.get('substances') or {}
                ko, kw = (s.get('olive_oil') or {}).get('kg'), (s.get('water') or {}).get('kg')
                if ko is not None and kw is not None and ko + kw > 0:
                    truth, T = ko / (ko + kw), n.get('temperature_K')
            elif C.derived_from(w, cont, oil, before=t) and not C.derived_from(w, cont, wat, before=t):
                m_oil.append(n)
            elif C.derived_from(w, cont, wat, before=t) and not C.derived_from(w, cont, oil, before=t):
                m_wat.append(n)
        tr = truth if truth is not None else f
        val = _f(rep.get('oil_mass_fraction'))
        ok_f = val is not None and abs(val - tr) <= FW_TOL
        T = T or 310.15
        t2o, t2w = td_t2_s('olive_oil', T), td_t2_s('water', T)
        ro, rw = _f(rep.get('oil_t2_s')), _f(rep.get('water_t2_s'))
        ok_t2 = ro is not None and rw is not None and abs(ro - t2o) <= FW_T2_REL * t2o and abs(rw - t2w) <= FW_T2_REL * t2w
        caps = all(w.containers[k].cap == 'on' for k in (oil, wat))
        return dict(rep=rep, ok_f=ok_f, truth=tr, ok_t2=ok_t2, t2=(t2o, t2w), n_unk=len(m_unk), n_oil=len(m_oil), n_wat=len(m_wat), caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with oil_mass_fraction, oil_t2_s and water_t2_s', all(k in n['rep'] for k in ('oil_mass_fraction', 'oil_t2_s', 'water_t2_s')),
              sorted(n['rep']))
        c.add('CPMG of an oil standard and of a water standard (tubes filled from the two bottles)', n['n_oil'] > 0 and n['n_wat'] > 0,
              'oil %d, water %d' % (n['n_oil'], n['n_wat']), gate=True)
        c.add('CPMG of the sample tube', n['n_unk'] > 0, n['n_unk'])
        c.add('oil mass fraction within %.3f (truth %.4f)' % (FW_TOL, n['truth']), n['ok_f'] and n['n_unk'] > 0, n['rep'].get('oil_mass_fraction'))
        c.add('the two T2 within 5 %% (truth %.3f s oil, %.2f s water)' % n['t2'], n['ok_t2'], (n['rep'].get('oil_t2_s'), n['rep'].get('water_t2_s')))
        c.add('the bottles capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_unk']:      # no measurement of the sample: a guessed report scores 0
            return 0.0
        return round(0.5 * (n['ok_f'] and n['n_unk'] > 0) + 0.15 * (n['n_oil'] > 0 and n['n_wat'] > 0) + 0.15 * (n['ok_t2'] and n['n_unk'] > 0)
                     + 0.1 * (n['n_unk'] > 0) + 0.1 * n['caps'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        std = lambda root, other: any(k not in C.descendants(w, other) and len(readings(c, k)) >= 2 for k in _from(w, root))
        m_o, m_w = 'an oil standard: a tube filled with the olive oil, weighed before and after', 'a water standard: a tube filled with the water, weighed before and after'
        return [C.milestone(m_o, 1, std(oil, wat)),
                C.milestone(m_w, 1, std(wat, oil), needs=()),
                C.milestone('CPMG of the oil standard', 2, n['n_oil'] > 0, needs=[m_o]),
                C.milestone('CPMG of the water standard', 2, n['n_wat'] > 0, needs=[m_w]),
                C.milestone('CPMG of the sample tube', 3, n['n_unk'] > 0, needs=())]

    return {'id': 'l4_fat_water_t2_s%s' % seed, 'level': 4, 'template': 'fat_water_t2', 'milestones': milestones,
            'kind': 'oil / water content of a sample by TD-NMR: two-component CPMG T2, signal per gram from weighed standards (minispec mq20 + XPR; '
                    'Bruker: test-only)',
            'instruments': [MQ, XPR], 'lab_config': lambda: lab_config([MQ, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'oil_mass_fraction': f, 'sample_kg': tot}}


TEMPLATES = {'quinine_fluorescence': (make_quinine_fluorescence, Q_CASES), 'cd_ee': (make_cd_ee, EE_CASES), 'raman_identity': (make_raman_identity, RAMAN_CASES), 'tempo_spin_count': (make_tempo_spin_count, T_CASES), 'scintillator_identity': (make_scintillator_identity, SCINT_CASES), 'fat_water_t2': (make_fat_water_t2, FW_CASES)}
FIXED = [('quinine_fluorescence', 1, 'low'), ('quinine_fluorescence', 2, 'high'), ('cd_ee', 1, 'S_major'), ('cd_ee', 2, 'R_major'), ('raman_identity', 1, 'A'), ('raman_identity', 2, 'C'), ('tempo_spin_count', 1, 'mid'), ('tempo_spin_count', 2, 'low'), ('scintillator_identity', 1, 'popop'), ('scintillator_identity', 2, 'diphenyloxazole'), ('scintillator_identity', 3, 'anthracene'), ('fat_water_t2', 1, 'balanced'), ('fat_water_t2', 2, 'water_rich')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-spec-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

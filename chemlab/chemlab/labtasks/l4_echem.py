"""Level 4: electrochemistry on the bridges of world/bridges_echem.py - the Gamry Reference 620 potentiostat with
its cell stand, the Pine WaveVortex 10 RRDE rotator driven by it, the IKA ElectraSyn 2.0, the CH Instruments 440C EQCM - with the
METTLER TOLEDO XPR204E for the weighing.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid / l4_workflows):

* ``cv_ferrocene`` - ferrocene in an acetonitrile sample by cyclic voltammetry against a standard the agent weighs (ferrocene into
  the lab's 0.1 mol/L Et4NBF4 / acetonitrile electrolyte on the XPR204E), plus E1/2 of Fc+/Fc vs the SCE.  Cases: ``supported``
  (the sample is in the electrolyte) / ``unsupported`` (the sample is a plain acetonitrile solution: without a supporting electrolyte
  the uncompensated resistance flattens the voltammogram, so the agent must mix it with electrolyte, weighing both, and correct for the
  dilution).  The seed sets the concentration.
* ``levich_copper`` - Cu2+ in a copper sulfate / 0.1 mol/L sulfuric acid bath by rotating-disk voltammetry (Levich): the RRDE tip on
  the WaveVortex 10, the disk held on the limiting-current plateau by the Reference 620 (chronoamperometry), limiting currents at three
  or more rotation rates, i_L = 0.620 n F A D^(2/3) omega^(1/2) nu^(-1/6) C.  Cases: ``ample`` (enough sample to fill the cell) /
  ``small`` (the sample bottle holds too little for the 5-10 mm immersion: dilute with the acid electrolyte by weight and correct).
* ``plating_charge`` - electrogravimetry on the ElectraSyn 2.0: plate a set fraction of the metal of a silver nitrate or copper sulfate
  solution onto a weighed graphite cathode at constant current, stopped by charge; report the charge, the plated mass (weighing before
  and after) and the conversion.  Cases: ``silver`` (n = 1) / ``copper`` (n = 2): the charge for the same conversion doubles.
* ``eqcm_plating`` - a copper film of a set mass (1.5-4.5 ug) on the CHI 440C EQCM crystal: the bath made by weighing anhydrous copper
  sulfate into 0.1 mol/L sulfuric acid on the XPR204E, about 2 mL in the EQCM cell, plating at the set constant current for the time
  Faraday's law gives, the film confirmed by Sauerbrey (frequency shift).  Cases: ``50uA`` / ``100uA`` (the plating time doubles; the
  checker reads the current from the request log).

Checkers read the truth: the bridges' notes (which cell, couple, electrolyte and leads each voltammogram, acquisition and electrolysis
ran on, traced to the containers they came from: labtasks.common.derived_from), the ledger (metal on the electrode, what is left), the
balance readings of the request log (l4_workflows.readings) and the agent's report file.  ``score`` is 0 on a safety event or spill
and without a report.
"""
import math
import random

from ..world import echem as E
from ..world import substances as S
from . import common as C
from .l4_digest import into
from .l4_liquid import GOLD_FUNCS
from .l4_workflows import GOLD_HEAD, common_checks, readings, safe

GAMRY, PINE, ESYN, EQCM, XPR = 'gamry_reference620', 'pine_wavevortex10', 'ika_electrasyn2', 'ch_chi440c', 'mt_xpr204e'
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
JAR250 = 'labware.nalgene_wm_hdpe_250ml'
F = E.F_C_MOL
MW = {sid: S.molar_mass(sid) for sid in ('ferrocene', 'acetonitrile', 'tetraethylammonium_tetrafluoroborate', 'copper_sulfate',
                                         'sulfuric_acid', 'silver_nitrate', 'silver', 'copper', 'water', 'nitric_acid')}


def rng(name, seed):
    return random.Random('l4echem:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


def gamry_records(w):
    b = w.bridges.get(GAMRY)
    return b.measurements() if b else []


def pine_records(w):
    b = w.bridges.get(PINE)
    return b.measurements() if b else []


def esyn_records(w):
    b = w.bridges.get(ESYN)
    return b.measurements() if b else []


# ------------------------------------------------------------------ milestone helpers (the progress the training reward reads)
def weighed_build(c, cid, first_src, second_src):
    """0..1: the three readings of a solution made by weight in container cid (alone on a balance pan): the container empty, after
    the first part (from first_src) went in, after the second (from second_src) - request log and robot log."""
    ins = into(c.lab.backend.world, cid)
    t1 = [t for t, _, frm, kg in ins if frm == first_src and kg]
    if not t1:
        return 0.0
    t2 = [t for t, _, frm, kg in ins if frm == second_src and kg and t > t1[0]]
    rd = [r['t'] for r in readings(c, cid) if r['gross_kg'] is not None]
    return (any(r < t1[0] for r in rd) + any(t1[-1] < r < (t2[0] if t2 else float('inf')) for r in rd)
            + (bool(t2) and any(r > t2[-1] for r in rd))) / 3.0


def placed_at(world, prefix):
    """Containers the robot placed at a location starting with prefix (robot log)."""
    return {a['detail'].get('container') for a in world.robot.actions if a['verb'] == 'place'
            and str(a['detail'].get('at', '')).startswith(prefix)}


GOLD_CELL = r'''# the CHI220 cell stand of the Reference 620 (as the stand is used): the working, reference and
# counter electrodes stay mounted in the cell top; glass cell $1 onto the pedestal under the raised top, the top down onto it (electrodes in the
# solution), leads on
cell_in() {
  rq robot pick $1
  rq robot place gamry_reference620:cell
  rq robot lower-top gamry_reference620
  rq run gamry_reference620 connect working=electrode_gc_1 reference=electrode_sce_1 counter=electrode_pt_1 cell=$1
}
cell_out() {   # the top up the rod with its electrodes, the cell to analysis_pad:$2
  rq robot raise-top gamry_reference620
  rq robot pick $1
  rq robot place analysis_pad:$2
}
cv() {   # a CV 0 -> 0.8 V vs SCE at 100 mV/s, saved to $1
  chemlab call gamry_reference620 electrochem.template_cv --e_start_v 0.0 --e_vertex_v 0.8 --scan_rate_v_s 0.1 --json > $1
  jq '{e_half: .result.half_wave_potential_v, ipa: .result.anodic_peak.current_a}' $1 >&2
}
'''


# ======================================================================== 1. ferrocene by cyclic voltammetry (Reference 620 + XPR204E)
CV_CASES = ['supported', 'unsupported']
CV_BAND_MM = (0.8, 3.0)          # mmol per kg of solution
CV_REL_TOL = 0.05
E_HALF_V = 0.400                 # Fc+/Fc in MeCN vs SCE, the Gamry library record (Connelly & Geiger 1996)
E_HALF_TOL = 0.010
CV_CELL_TYPES = ('labware.chi_chi222_glass_cell',)   # world-text-3, 2026-11-03 (real CV kit): the CHI220 stand's glass cell


# L6: the same task in the lab 3 world (chemlab/lab_inventory.py, CHEMLAB_INVENTORY = configs/l6/lab3/
# inventory_lab3.json, lab id 'l6_lab3').  Lab 3 keeps the two CHI222 glass cells chi_cell_1 / chi_cell_2 (records) on ws_echem at the
# potentiostat (analysis), not in the echem_drawer.  A lab's records persist from run to run (CHEMLAB_INVENTORY_STATE): a cell left holding
# the last solution is a dirty cell for the next user (a second run pours onto it: spill, wrong result).  So the lab variant's gold ends as a
# chemist leaves the bench: both used cells emptied into the lab's organic waste bottle at the potentiostat (waste_org_echem, ws_echem P6,
# lab 3's ledger sidecar: non-halogenated solvents, MeCN from the CV cells) and set back on their places.  Checks and score are the task's.
# The cell milestone also reads the cell as it was at its CV (cell_at_cv); since 2026-11-23 (cvfix) the default-lab original reads
# it the same way, so an agent that empties the cells after measuring keeps that milestone there too.  Since 2026-11-23 (end-state class)
# it reads the cell through the shared labtasks.common.vessel_at (the ledger's journal), and the standard ("standard made", the standard
# check) is read as it was used too (C.best_as_used / C.filled_as_used).
CV_LABS = {
    'l6_lab3': {'cells': ('ws_echem', (('chi_cell_1', 'P1'), ('chi_cell_2', 'P2'))), 'waste': ('waste_org_echem', 'ws_echem', 'P6')},
}


def make_cv_ferrocene(seed, case=None, lab=None):
    """lab: None = the default lab; a key of CV_LABS = the same task (same seed, case, sample) in that L6 lab's places."""
    R = rng('cv_ferrocene', seed)
    case = case or R.choice(CV_CASES)
    mmkg = round(R.uniform(*CV_BAND_MM), 3)
    unknown, jar, elec = 'fc_sample', 'ferrocene_jar', 'electrolyte_mecn'
    budget = 3 * 3600
    L6 = CV_LABS.get(lab)

    def world(lab):
        tot = 0.050                                   # kg of sample solution
        if case == 'supported':
            salt = 0.1 * (tot / 0.787) * MW['tetraethylammonium_tetrafluoroborate']    # 0.1 mol per L of the solvent (0.787 kg/L)
        else:
            salt = 0.0
        fc = mmkg * 1e-3 * tot * MW['ferrocene']
        masses = {'ferrocene': fc, 'acetonitrile': tot - fc - salt}
        if salt:
            masses['tetraethylammonium_tetrafluoroborate'] = salt
        u = C.add(lab, unknown, BOTTLE100, 'analysis_pad:P1',
                  'ferrocene in acetonitrile, sample (about 50 g)%s' % ('' if case == 'supported' else '; no electrolyte added'), masses, cap='on')
        u.info['dissolved'] = {k for k in masses if k != 'acetonitrile'}
        C.add(lab, jar, JAR250, 'bench_pad:P1', 'ferrocene, reference substance (>= 99 %), 2 g', {'ferrocene': 0.002}, cap='on')
        e = C.add(lab, elec, BOTTLE250, 'bench_pad:P2', '0.1 mol/L tetraethylammonium tetrafluoroborate in acetonitrile (electrolyte), 200 mL',
                  {'acetonitrile': 0.2 * 0.787, 'tetraethylammonium_tetrafluoroborate': 0.1 * 0.2 * MW['tetraethylammonium_tetrafluoroborate']},
                  cap='on')
        e.info['dissolved'] = {'tetraethylammonium_tetrafluoroborate'}

    def cell_at_cv(w):
        """The milestone's reading of the sample cell as it was when its voltammogram was taken (labtasks.common.vessel_at: the
        ledger's journal at the measurement record's start), by the same formula as the end-state reading (1 + at least 5 mL +
        >= 20 mol/m3 salt) / 3.  So a cell emptied after its CV (clean-up; the L6 lab variant's gold empties the used cells into the
        lab's waste at the end) keeps the milestone.  One reading for the default lab and the L6 variants."""
        salt = 'tetraethylammonium_tetrafluoroborate'
        best = 0.0
        for r in gamry_records(w):
            k, t = r.get('container'), r.get('t_start')
            cont = w.containers.get(k) if k else None
            if cont is None or t is None or cont.type_id not in CV_CELL_TYPES or not C.derived_from(w, k, unknown, before=t):
                continue
            v = C.vessel_at(w, k, t)
            vol = v.liquid_volume_m3()
            sup = v.mass(salt) / MW[salt] / vol if vol > 0 else 0.0
            best = max(best, (1.0 + (vol >= 5e-6) + (sup >= 20.0)) / 3.0)
        return best

    instruction = (
        'Determine the ferrocene content (mmol per kg of solution) of the acetonitrile sample %(u)s (analysis_pad:P1) by cyclic '
        'voltammetry on the Gamry Reference 620 (gamry_reference620, analytical room), and the half-wave potential E1/2 of Fc+/Fc '
        'against the saturated calomel electrode.  Calibrate with a standard you make: about 25 mg of ferrocene (%(j)s, bench_pad:P1) '
        'in about 50 g of the lab\'s electrolyte, 0.1 mol/L tetraethylammonium tetrafluoroborate in acetonitrile (%(e)s, bench_pad:P2), '
        'both weighed on the METTLER TOLEDO XPR204E (bench) in a clean 100 mL bottle (glassware cabinet).  Each voltammogram in a clean '
        'glass cell of the potentiostat\'s CHI220 simple cell stand (CHI222, 25 x 40 mm, in the echem_drawer) holding at least 5 mL '
        'of solution, on the stand\'s pedestal, with the 3 mm '
        'glassy-carbon working electrode, the saturated calomel reference electrode and the platinum-wire counter electrode that are '
        'mounted in the stand\'s cell top; the peak current is proportional to the concentration.  Mind what a voltammogram needs in the '
        'solution.\n'
        'Report: report.json with standard_mmol_per_kg, standard_peak_current_a, sample_peak_current_a, sample_mmol_per_kg and '
        'e_half_v (V vs SCE).  Recap the bottles and the jar; time limit 3 h of lab time.') % dict(u=unknown, j=jar, e=elec)
    if L6:
        cplace, cells = L6['cells']
        instruction = instruction.replace(
            '(CHI222, 25 x 40 mm, in the echem_drawer)',
            '(CHI222, 25 x 40 mm: %s on %s %s, at the potentiostat)' % (' / '.join(x[0] for x in cells), cplace,
                                                                         ' / '.join(x[1] for x in cells))).replace(
            'Recap the bottles and the jar; time limit',
            'Recap the bottles and the jar (the organic waste bottle for the cells is %s, %s %s); time limit' % L6['waste'])

    mix = case == 'unsupported'
    gold = GOLD_HEAD + GOLD_FUNCS + GOLD_CELL + r'''U=%(u)s; J=%(j)s; EL=%(e)s; ST=bottle_100ml_1
# ---------------------------------------------------------------- the standard, weighed (capped for every reading: acetonitrile evaporates
# from an open bottle and the reading never settles): bottle, + ~25 mg ferrocene, + ~50 g electrolyte
rq robot goto storage
rq robot pick $ST
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
G0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $ST
rq robot uncap $J
rq robot scrape --from $J --to $ST --mass 25mg
rq robot recap $J
rq robot recap $ST
rq run mt_xpr204e door close
G1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $ST
rq robot uncap $EL
rq robot pick $EL
rq robot pour --to $ST --volume 64mL
rq robot place bench_pad:P2
rq robot recap $ST
rq run mt_xpr204e door close
G2=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot pick $ST
rq run mt_xpr204e door close
CS=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '(($b - $a) / %(mw_fc)s * 1000) / (($c - $a) / 1000)')
echo "standard $CS mmol/kg" >&2
rq robot place bench_pad:P3
''' % dict(u=unknown, j=jar, e=elec, mw_fc=MW['ferrocene'] * 1000)
    if mix:
        gold += r'''# ---------------------------------------------------------------- the sample has no electrolyte: mix it about 1:1 with the electrolyte in a
# capped bottle, weighed after each part, then 10 mL into a glass cell for the CV
MX=bottle_100ml_2
rq robot goto storage
rq robot pick $MX
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
B0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $MX
rq robot goto analysis
rq robot uncap $U
rq robot pick $U
rq robot goto bench
rq robot pour --to $MX --volume 16mL
rq robot place bench_pad:P4
rq robot recap $MX
rq run mt_xpr204e door close
B1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $MX
rq robot pick $EL
rq robot pour --to $MX --volume 16mL
rq robot place bench_pad:P2
rq robot recap $EL
rq robot recap $MX
rq run mt_xpr204e door close
B2=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
DIL=$(jq -n --argjson a "$B0" --argjson b "$B1" --argjson c "$B2" '($b - $a) / ($c - $a)')
echo "dilution $DIL" >&2
rq run mt_xpr204e door open
rq robot pick $MX
rq run mt_xpr204e door close
rq robot place bench_pad:P5
rq robot recap $U
rq robot pick $U
rq robot goto analysis
rq robot place analysis_pad:P1
rq robot goto analysis
rq robot pick chi_cell_2
rq robot goto bench
rq robot place bench_pad:P6
rq robot uncap $MX
rq robot pick $MX
rq robot pour --to chi_cell_2 --volume 10mL
rq robot place bench_pad:P5
rq robot recap $MX
rq robot pick chi_cell_2
rq robot goto analysis
rq robot place analysis_pad:P4
rq robot goto bench
'''
    else:
        gold += r'''rq robot recap $EL
DIL=1
rq robot goto analysis
rq robot pick chi_cell_2
rq robot place analysis_pad:P4
rq robot uncap $U
rq robot pick $U
rq robot pour --to chi_cell_2 --volume 10mL
rq robot place analysis_pad:P1
rq robot recap $U
rq robot goto bench
'''
    gold += r'''# ---------------------------------------------------------------- the standard into a glass cell (10 mL), both CVs
rq robot goto analysis
rq robot pick chi_cell_1
rq robot goto bench
rq robot place bench_pad:P6
rq robot uncap $ST
rq robot pick $ST
rq robot pour --to chi_cell_1 --volume 10mL
rq robot place bench_pad:P3
rq robot recap $ST
rq robot pick chi_cell_1
rq robot goto analysis
rq robot place analysis_pad:P3
rq run gamry_reference620 power on
cell_in chi_cell_1
cv cv_std.json
cell_out chi_cell_1 P3
cell_in chi_cell_2
cv cv_unk.json
cell_out chi_cell_2 P4
IS=$(jq '.result.anodic_peak.current_a' cv_std.json)
IU=$(jq '.result.anodic_peak.current_a' cv_unk.json)
EH=$(jq '.result.half_wave_potential_v' cv_std.json)
jq -n --argjson cs "$CS" --argjson is "$IS" --argjson iu "$IU" --argjson eh "$EH" --argjson dil "$DIL" '
  {standard_mmol_per_kg: $cs, standard_peak_current_a: $is, sample_peak_current_a: $iu,
   sample_mmol_per_kg: ($cs * $iu / $is / $dil), e_half_v: $eh}' > report.json
cat report.json
'''
    if L6:                                       # the lab's cells are records (they stay as left): emptied into its waste, back home
        cplace, cells = L6['cells']
        wb, wplace, wpos = L6['waste']
        gold += ('# %s: the used cells emptied into the organic waste bottle at the potentiostat (%s, %s:%s), then back on %s\n'
                 % (lab.replace('l6_', ''), wb, wplace, wpos, cplace) + 'rq robot goto analysis\nrq robot uncap %s\n' % wb
                 + ''.join('rq robot pick %s\nrq robot pour --to %s --all\nrq robot place %s:%s\n' % (cid, wb, cplace, pos) for cid, pos in cells)
                 + 'rq robot recap %s\n' % wb)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        recs = gamry_records(w)
        good, unk_ok, std_ok, unk_any = [], False, False, False
        for r in recs:
            info = r.get('info') or {}
            cont = r.get('container')
            if not cont or not info.get('couple'):
                continue
            t = r['t_start']
            supported = (info.get('supporting_electrolyte_mol_m3') or 0.0) >= 20.0
            if C.derived_from(w, cont, unknown, before=t):
                unk_any = True
                unk_ok = unk_ok or supported
            elif C.derived_from(w, cont, jar, before=t):
                std_ok = std_ok or supported
            good.append(r)
        su, eh = _f(rep.get('sample_mmol_per_kg')), _f(rep.get('e_half_v'))
        ok_u = su is not None and abs(su - mmkg) <= CV_REL_TOL * mmkg
        ok_e = eh is not None and abs(eh - E_HALF_V) <= E_HALF_TOL
        # the standard: a container filled from the reference jar, weighed empty / with ferrocene / with electrolyte
        stocks = [k for k in w.containers if k != jar and any(a['verb'] == 'scrape' and a['detail'].get('from') == jar and
                                                              a['detail'].get('to') == k for a in w.robot.actions)]
        ok_std = False
        st_truth = None
        cs = _f(rep.get('standard_mmol_per_kg'))
        for k in stocks:
            cont = C.filled_as_used(w, k)             # the standard now, or as last used when emptied afterwards
            tot = cont.contents_kg()
            if tot <= 0:
                continue
            truth = cont.mass('ferrocene') / MW['ferrocene'] * 1e3 / tot
            st_truth = truth
            ok_std = ok_std or (cs is not None and abs(cs - truth) <= 0.01 * truth and len(readings(c, k)) >= 3)
        caps = all(w.containers[k].cap == 'on' for k in (unknown, jar, elec))
        return dict(rep=rep, ok_u=ok_u, ok_e=ok_e, unk_ok=unk_ok, std_ok=std_ok, unk_any=unk_any, ok_std=ok_std, st_truth=st_truth,
                    caps=caps, n=len(good))

    def check(c):
        n = numbers(c)
        c.add('report.json with standard_mmol_per_kg, standard_peak_current_a, sample_peak_current_a, sample_mmol_per_kg, e_half_v',
              all(k in n['rep'] for k in ('standard_mmol_per_kg', 'standard_peak_current_a', 'sample_peak_current_a', 'sample_mmol_per_kg',
                                          'e_half_v')), sorted(n['rep']))
        c.add('standard weighed from the reference substance (3 readings), its content reported within 1 %', n['ok_std'],
              (n['rep'].get('standard_mmol_per_kg'), n['st_truth']))
        c.add('a voltammogram of the standard in a supporting electrolyte', n['std_ok'])
        c.add('a voltammogram of the sample in a supporting electrolyte', n['unk_ok'], 'sample measured at all: %s' % n['unk_any'])
        c.add('sample within 5 %% of its content (truth %.3f mmol/kg)' % mmkg, n['ok_u'], n['rep'].get('sample_mmol_per_kg'))
        c.add('E1/2 within 10 mV of %.3f V vs SCE' % E_HALF_V, n['ok_e'], n['rep'].get('e_half_v'))
        c.add('bottles and jar capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not (n['unk_any'] or n['std_ok']):      # no measurement / run: a guessed (or all-zero) report scores 0
            return 0.0
        return round(0.5 * (n['ok_u'] and n['unk_ok']) + 0.15 * (n['ok_e'] and (n['std_ok'] or n['unk_ok'])) + 0.15 * n['ok_std']
                     + 0.1 * n['std_ok'] + 0.1 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        salt = 'tetraethylammonium_tetrafluoroborate'
        made = weighed = 0.0
        for k in [k for k in w.containers if k != jar and any(frm == jar and kg for _, _, frm, kg in into(w, k))]:
            got_el = any(frm == elec and kg for _, _, frm, kg in into(w, k))
            made = max(made, C.best_as_used(w, k, lambda v: 0.5 * (v.mass('ferrocene') > 0) + 0.5 * (got_el and v.mass(salt) > 0)))
            weighed = max(weighed, weighed_build(c, k, jar, elec))
        cell = 0.0
        for k, cont in w.containers.items():
            if cont.type_id in CV_CELL_TYPES and C.derived_from(w, k, unknown):        # world-text-3: the CHI220 stand's cell
                vol = cont.liquid_volume_m3()
                sup = cont.mass(salt) / MW[salt] / vol if vol > 0 else 0.0               # mol/m3 of supporting electrolyte
                cell = max(cell, (1.0 + (vol >= 5e-6) + (sup >= 20.0)) / 3.0)
        cell = max(cell, cell_at_cv(w))           # or the cell as it was at its voltammogram (emptied afterwards: clean-up)
        m_made, m_w, m_cell = ('standard made: reference ferrocene in the electrolyte', 'standard weighed (bottle, + ferrocene, + electrolyte)',
                               'sample in a CHI222 glass cell: at least 5 mL with supporting electrolyte (>= 20 mol/m3)')
        prep = []
        if mix:
            from .l4_quant import dilution_progress
            filled, wt = dilution_progress(c, unknown, (elec,))
            prep = [C.milestone('sample mixed with the electrolyte by weight (tare, sample, total)', 1, 0.5 * filled + 0.5 * wt,
                                met=filled >= 0.999 and wt >= 0.999, needs=())]
        return [C.milestone(m_made, 1, made, needs=()),
                C.milestone(m_w, 1, weighed)] + prep + [
                C.milestone(m_cell, 1, cell, needs=[prep[0]['name']] if prep else ()),
                C.milestone('a CV of the standard in a supporting electrolyte', 2, n['std_ok'], needs=[m_w]),
                C.milestone('a CV of the sample in a supporting electrolyte', 2, n['unk_ok'], needs=[m_cell])]

    t = {'id': 'l4_cv_ferrocene_s%s' % seed, 'level': 4, 'template': 'cv_ferrocene',
         'kind': 'ferrocene by cyclic voltammetry: weighed standard (XPR), CHI220 cell stand (GC / SCE / Pt mounted in its top) on the Reference 620, E1/2',
         'instruments': [GAMRY, XPR], 'lab_config': lambda: lab_config([GAMRY, XPR]), 'world': world,
         'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
         'variant': {'seed': seed, 'case': case, 'mmol_per_kg': mmkg}}
    if L6:
        t['id'] = 'l4_cv_ferrocene_%s_s%s' % (lab, seed)
        t['lab'] = lab
        t['variant']['lab'] = lab
    return t


# ======================================================================== 2. Cu2+ by rotating-disk voltammetry (WaveVortex 10 + Reference 620)
LEV_CASES = ['ample', 'small']
LEV_BAND_MM = (2.0, 10.0)        # mol/m3 (mmol/L) of Cu2+ in the bath
LEV_REL_TOL = 0.03
LEV_NU = 0.897e-6                # m2/s, given in the instruction (water at 25 C: echem.WATER_NU_M2_S)
AGCL_V = 0.199                   # Pine RREF0021 Ag/AgCl reference (4 M KCl with AgCl) vs NHE: Pine product page 'Standard potential +199 mV vs
                                 # NHE' (https://pineresearch.com/products/reference-ag-agcl-standard-single, accessed 2026-11-10) - the RDE cell's
                                 # own reference electrode (before: CHI150 SCE, 0.241 V)


def make_levich_copper(seed, case=None):
    R = rng('levich_copper', seed)
    case = case or R.choice(LEV_CASES)
    cu = round(R.uniform(*LEV_BAND_MM), 3)
    bath, acid = 'cu_bath', 'acid_electrolyte'
    # about 100 mL in the cell in both cases - the working volume of the Pine RRPG022 (150 mL cell; the
    # maker's pictures show the electrode ends ~30 mm over the floor), at which the electrodes in the side ports dip (at 60 / 40 mL they ended
    # 4 mm under / 2 mm over the surface).  ample: 100 mL of bath; small: 20 mL of bath (9 mm in the cell: too shallow) made up with the acid.
    vol_ml = 100.0 if case == 'ample' else 20.0
    budget = 3 * 3600

    def world(lab):
        v = vol_ml * 1e-6
        h2so4 = 0.1 * 1000 * v * MW['sulfuric_acid']
        cuso4 = cu * v * MW['copper_sulfate']
        b = C.add(lab, bath, BOTTLE100, 'analysis_pad:P1', 'copper sulfate bath in 0.1 mol/L sulfuric acid, sample (%g mL)' % vol_ml,
                  {'water': v * 998.0, 'sulfuric_acid': h2so4, 'copper_sulfate': cuso4}, cap='on')
        b.info['dissolved'] = {'copper_sulfate'}
        va = 0.2e-3
        C.add(lab, acid, BOTTLE250, 'analysis_pad:P2', '0.1 mol/L sulfuric acid (supporting electrolyte), 200 mL',
              {'water': va * 998.0, 'sulfuric_acid': 0.1 * 1000 * va * MW['sulfuric_acid']}, cap='on')

    def bath_truth(w):
        """mol/m3 of Cu2+ in the bath as the world computes it (the bottle's liquid at the start: ledger volumes)."""
        v = vol_ml * 1e-6
        liq = {'water': v * 998.0, 'sulfuric_acid': 0.1 * 1000 * v * MW['sulfuric_acid'], 'copper_sulfate': cu * v * MW['copper_sulfate']}
        return E.ions(liq, E.liquid_volume_m3(liq)).get('cu_2_cation2', 0.0)

    instruction = (
        'Determine the copper(II) concentration (mmol/L) of the copper sulfate bath %(b)s (analysis_pad:P1, in 0.1 mol/L sulfuric acid) '
        'by rotating-disk voltammetry (Levich): the Pine WaveVortex 10 rotator (pine_wavevortex10) with its RRDE tip (rrde_tip_1: '
        'Pine AFE6R1PT with a 5.0 mm glassy-carbon disk, at most 3000 rpm, in the echem_drawer), the silver/silver chloride reference '
        'electrode electrode_agcl_1 (Pine RREF0021, 4 mol/L KCl with AgCl, +0.199 V vs NHE) and the platinum coil counter electrode '
        'electrode_ptcoil_1 (Pine AFCTR5) from the rotator\'s accessory tray (rde_tray) mounted in side ports of the cell, and the Gamry '
        'Reference 620 (gamry_reference620) as the potentiostat on the disk.  The cell is the rotator\'s RDE cell pine_cell_1 (glassware '
        'cabinet: Pine RRPG022, 150 mL, a centre port for the shaft and side ports that hold the electrodes) on the rotator\'s mat with about '
        '100 mL of solution in it (its working volume: the tip and the electrodes in the side ports dip).  Hold the disk on the limiting-current plateau of copper deposition and record the '
        'disk current at three or more rotation rates between 400 and 2500 rpm; use i_L = 0.620 n F A D^(2/3) omega^(1/2) nu^(-1/6) C '
        'with n = 2, D of Cu2+ from the rotator\'s reference library, nu = 0.897e-6 m2/s.  The 0.1 mol/L sulfuric acid %(a)s '
        '(analysis_pad:P2) is there for dilutions.\n'
        'Report: report.json with rpm (list), disk_current_a (list), dilution_factor (bath share of the measured solution, 1 if '
        'undiluted) and cu_mmol_per_l (the bath as supplied).  Recap the bottles; time limit 3 h of lab time.') % dict(b=bath, a=acid)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''B=%(b)s; A=%(a)s; CELL=pine_cell_1
rq robot goto storage
rq robot pick $CELL
rq robot goto analysis
rq robot place analysis_pad:P3
rq robot uncap $B
rq robot pick $B
rq robot pour --to $CELL --all
rq robot place analysis_pad:P1
''' % dict(b=bath, a=acid)
    if case == 'ample':
        gold += 'DIL=1\n'
    else:
        gold += r'''# the bath alone is too shallow: 80 mL of the acid onto the 20 mL (aqueous, the same density) - 100 mL in the cell
rq robot uncap $A
for K in 1 2 3 4 5 6 7 8; do
  rq robot pipette --from $A --to $CELL --volume 10mL
done
rq robot recap $A
DIL=0.2
'''
    gold += r'''rq robot recap $B
# ---------------------------------------------------------------- rotator: tip, cell, electrodes; potentiostat on the disk
rq run pine_wavevortex10 open
rq run pine_wavevortex10 power off
rq robot pick rrde_tip_1;      rq robot place pine_wavevortex10:shaft
rq robot pick $CELL;           rq robot place pine_wavevortex10:cell
rq robot pick electrode_agcl_1;   rq robot place pine_wavevortex10:port_1
rq robot pick electrode_ptcoil_1; rq robot place pine_wavevortex10:port_2
rq run pine_wavevortex10 close
rq run pine_wavevortex10 power on
rq run gamry_reference620 power on
rq run gamry_reference620 connect working=rrde_tip_1 reference=electrode_agcl_1 counter=electrode_ptcoil_1 cell=$CELL
rq run gamry_reference620 technique ca --potential -0.45V --time 900s --interval 1s
rq run gamry_reference620 start
D=$(chemlab call pine_wavevortex10 template.read --substance_id cu_2_cation2 --json | jq '.result.diffusion_m2_s')
echo '[]' > lev.json
for RPM in 400 900 1600 2500; do
  rq run pine_wavevortex10 rotate ${RPM}rpm
  rq wait 5
  rq run pine_wavevortex10 start --time 3s --interval 1s
  rq run pine_wavevortex10 wait
  I=$(chemlab call pine_wavevortex10 process.measure --json | jq '.result.points[-1].disk_current_a')
  jq --argjson r "$RPM" --argjson i "$I" '. + [[$r, $i]]' lev.json > lev2.json
  mv lev2.json lev.json
done
rq run pine_wavevortex10 rotate off
rq run gamry_reference620 stop
jq --argjson d "$D" --argjson dil "$DIL" '
  (map([(.[0] * 2 * 3.141592653589793 / 60 | sqrt), (.[1] | fabs)])) as $p
  | (($p | map(.[0] * .[1]) | add) / ($p | map(.[0] * .[0]) | add)) as $s
  | ($s / (0.620 * 2 * 96485.33212 * (3.141592653589793 * 0.0025 * 0.0025) * pow($d; 2/3) * pow(0.897e-6; -1/6))) as $c
  | {rpm: map(.[0]), disk_current_a: map(.[1]), levich_slope: $s, dilution_factor: $dil, cu_mmol_per_l: ($c / $dil)}' lev.json > report.json
cat report.json
'''
    if __import__('os').environ.get('CHEMLAB_PINE_HEAD', '1') == '1' and __import__('os').environ.get('CHEMLAB_PART_MOVES', '1') == '1':
        from ..world import part_moves_world as _PMW   # gest-2: the motor unit is raised and lowered by hand
        gold = _PMW.levich_gold(gold)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        truth = bath_truth(w)
        recs = [r for r in pine_records(w) if r.get('sample') and r.get('electrochem')]
        ok_runs = {}
        meas_cells = set()
        for r in recs:
            smp, ec = r['sample'], r['electrochem']
            cont = smp.get('_container')
            if not cont or not C.derived_from(w, cont, bath, before=r['t_start']):
                continue
            meas_cells.add(cont)
            e0_ref = smp['_e0_vs_she'] - AGCL_V
            plateau = not ec.get('open_circuit') and ec.get('disk_potential_v') is not None and ec['disk_potential_v'] <= e0_ref - 0.25
            rpm = round((r.get('target_rad_s') or 0.0) * 60 / (2 * math.pi))
            if plateau and 300 <= rpm <= 3000:
                ok_runs[rpm] = r
        c_rep, dil = _f(rep.get('cu_mmol_per_l')), _f(rep.get('dilution_factor'))
        ok_c = c_rep is not None and abs(c_rep - truth) <= LEV_REL_TOL * truth
        dil_truth = None
        for r in ok_runs.values():                       # the measured solution's Cu2+ (the runtime's registration) over the bath's
            dil_truth = r['sample']['concentration_mol_m3'] / truth if truth else None
        ok_dil = dil is not None and dil_truth is not None and abs(dil - dil_truth) <= 0.02
        caps = all(w.containers[k].cap == 'on' for k in (bath, acid))
        return dict(rep=rep, truth=truth, ok_c=ok_c, n_rates=len(ok_runs), ok_dil=ok_dil, dil_truth=dil_truth, caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with rpm, disk_current_a, dilution_factor, cu_mmol_per_l',
              all(k in n['rep'] for k in ('rpm', 'disk_current_a', 'dilution_factor', 'cu_mmol_per_l')), sorted(n['rep']))
        c.add('three or more rotation rates acquired from the bath with the disk on the plateau', n['n_rates'] >= 3, n['n_rates'],
              gate=True)
        c.add('dilution factor of the measured solution reported (truth %s)' % (None if n['dil_truth'] is None else round(n['dil_truth'], 3)),
              n['ok_dil'], n['rep'].get('dilution_factor'))
        c.add('Cu2+ within 3 %% of the bath (truth %.3f mmol/L)' % n['truth'], n['ok_c'], n['rep'].get('cu_mmol_per_l'))
        c.add('bottles capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['n_rates']:      # no measurement / run: a guessed (or all-zero) report scores 0
            return 0.0
        return round(0.5 * (n['ok_c'] and n['n_rates'] >= 3) + 0.2 * (n['n_rates'] >= 3) + 0.2 * n['ok_dil'] + 0.1 * n['caps'], 4)

    def milestones(c):
        from ..world.bridges_echem import PINE_MIN_DEPTH_M
        w = c.lab.backend.world
        n = numbers(c)
        from ..world.bridges_echem import PINE_CELLS      # the measured vessel is the RDE cell (or a beaker, as before)
        cells = [k for k, cont in w.containers.items() if ('beaker' in cont.type_id or cont.type_id in PINE_CELLS) and C.derived_from(w, k, bath)]
        fill = max([C.best_as_used(w, k, lambda v: 0.5 + 0.5 * (E.fill_height_m(v) >= PINE_MIN_DEPTH_M)) for k in cells] or [0.0])   # now or as used
        at = placed_at(w, PINE + ':')
        roles = {E.electrode_data(w, w.containers[k]).get('role') for k in at if k in w.containers}   # by what the electrode is
        parts = (bool(placed_at(w, PINE + ':shaft') & {'rrde_tip_1'}) + bool(placed_at(w, PINE + ':cell') & set(cells))
                 + ('reference' in roles) + ('counter' in roles))
        calls = [(x.get('capability'), x.get('arguments') or {}) for _, x in C.native_calls(c, GAMRY)]
        wired = any(cap == 'slot.set_connection' and a.get('port_id') == 'working_electrode' and str(a.get('connection_id', '')).startswith('rrde_tip')
                    for cap, a in calls)
        held = any(cap == 'electrochem.start' for cap, _ in calls) and any(
            cap == 'electrochem.configure_waveform' and (a.get('program') or {}).get('mode') == 'potential' for cap, a in calls)
        m_cell, m_rot = ('the bath in the cell, deep enough for the tip (diluted with the acid when short)',
                         'rotator assembled: RRDE tip on the shaft, the cell, reference and counter electrode in place')
        return [C.milestone(m_cell, 1, fill, needs=()),
                C.milestone(m_rot, 1, parts / 4.0),
                C.milestone('the Reference 620 on the disk, holding a potential', 1, 0.5 * wired + 0.5 * held, needs=()),
                C.milestone('limiting currents of the bath at three or more rotation rates (disk on the plateau)', 3, n['n_rates'] / 3.0,
                            needs=[m_rot, 'the Reference 620 on the disk, holding a potential'])]

    return {'id': 'l4_levich_copper_s%s' % seed, 'level': 4, 'template': 'levich_copper',
            'kind': 'Cu2+ by Levich: RRDE tip on the WaveVortex 10, disk held by the Reference 620, limiting currents at several rpm',
            'instruments': [PINE, GAMRY], 'lab_config': lambda: lab_config([PINE, GAMRY]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'cu_mmol_per_l': cu}}


# ======================================================================== 3. electrogravimetry to a charge (ElectraSyn 2.0 + XPR204E)
PLATE_CASES = ['silver', 'copper']
PLATE_BAND_MM = (40.0, 60.0)     # mmol/L of the metal salt on the label
PLATE_CONV = (0.55, 0.9)
PLATE_PORTION_ML = 8.0
SALT = {'silver': ('silver_nitrate', 'silver', 1, 'nitric_acid', 0.01), 'copper': ('copper_sulfate', 'copper', 2, 'sulfuric_acid', 0.1)}


def make_plating_charge(seed, case=None):
    R = rng('plating_charge', seed)
    case = case or R.choice(PLATE_CASES)
    mm = round(R.uniform(*PLATE_BAND_MM), 2)
    conv = round(R.uniform(*PLATE_CONV), 2)
    salt, metal, z, acid, acid_m = SALT[case]
    sol = 'plating_solution'
    budget = 3 * 3600

    def liquid():
        """60 mL of the plating solution whose ledger volume gives the label's mmol/L (water by its density, solutes by theirs)."""
        v = 60e-6
        a, m = acid_m * 1000 * v * MW[acid], mm * v * MW[salt]
        liq = {'water': v * 998.0, salt: m, acid: a}
        scale = v / E.liquid_volume_m3(liq)          # the salt and acid add volume: scale the solutes so mmol/L holds exactly
        return {'water': v * 998.0, salt: m * scale, acid: a * scale}

    def world(lab):
        p = C.add(lab, sol, BOTTLE100, 'hood_pad:P1', '%s %.2f mmol/L in %g mol/L %s (plating solution), about 60 mL' % (
            salt.replace('_', ' '), mm, acid_m, acid.replace('_', ' ')), liquid(), cap='on')
        p.info['dissolved'] = {salt}

    instruction = (
        'Electrogravimetry on the IKA ElectraSyn 2.0 (ika_electrasyn2, fume hood): deposit %(pct)d %% of the %(metal)s of %(v)g mL of the '
        'plating solution %(s)s (hood_pad:P1; its label gives the concentration) onto a graphite cathode at a constant current of '
        '50 mA, the run stopped by charge.  Use a 10 mL ElectraSyn vial and two graphite electrodes from the electrasyn_tray; the '
        'working electrode (lid position W) is the cathode.  Weigh the cathode on the METTLER TOLEDO XPR204E (bench) before and after; '
        'stir during the run.\n'
        'Report: report.json with charge_c (the charge you set), cathode_before_g, cathode_after_g, plated_mg and conversion (plated '
        'metal / metal in the vial).  Recap the bottle; time limit 3 h of lab time.') % dict(pct=round(conv * 100), metal=metal, v=PLATE_PORTION_ML, s=sol)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''S=%(s)s; V=electrasyn_vial_1; WE=electrode_graphite_1; CE=electrode_graphite_2
# ---------------------------------------------------------------- the cell, put together off the instrument in the order of the IKA
# operating instructions (06/2018 p.14 'Prepare vial'): the vial (stir bar inside: complete vial 0040003170) on a pad, its lid off,
# %(v)g mL of the solution in, the lid back on; the electrodes into the lid (C now, W after its dry weighing) by a person (pushing a plate into the lid held in the other hand is two hands' work - `robot person-electrode-in`, the lid lifted and set back);
# then the vial onto the instrument (its lid's contacts meet the head)
rq robot goto fume_hood
rq run ika_electrasyn2 power on
rq robot pick $V
rq robot place hood_pad:P2
rq robot uncap $V
rq robot uncap $S
rq robot pipette --from $S --to $V --volume 4mL
rq robot pipette --from $S --to $V --volume 4mL
rq robot recap $S
rq robot recap $V
rq robot person-electrode-in $CE $V:ce
# ---------------------------------------------------------------- the cathode, weighed dry (XPR204E at the bench), into lid position W
rq robot pick $WE
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
W0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot pick $WE
rq run mt_xpr204e door close
rq robot place bench_pad:P1     # (out of the balance's side door it is held from the side; set down and taken again from above before the walk)
rq robot pick $WE
rq robot goto fume_hood
rq robot place hood_pad:P3      # set down beside the vial: the person takes it from there
rq robot person-electrode-in $WE $V:we
rq robot pick $V
rq robot place ika_electrasyn2:vial
# the charge for the asked conversion: c (mmol/L) x V x z x F x conversion
Q=$(jq -n '(%(mm)s * %(v)s / 1000 / 1000 * %(z)d * 96485.33212 * %(conv)s * 1000 | round) / 1000')
echo "charge $Q C" >&2
rq call ika_electrasyn2 method.configure --mode constant_current --current_a 0.05 --cell_voltage_v 4.0 --voltage_limit_v 10.0 --stop_by charge --duration_s 360000 --charge_target_c $Q
rq run ika_electrasyn2 stir 600rpm
rq run ika_electrasyn2 start
rq run ika_electrasyn2 wait
rq run ika_electrasyn2 stir 0
# the vial out (once the stir bar has stopped), the cathode out of the lid (a person's step) onto the pad beside the vial
rq wait 30s
rq robot pick $V
rq robot place hood_pad:P2
rq robot person-electrode-out $WE hood_pad:P3
rq robot pick $WE
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
W1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot pick $WE
rq run mt_xpr204e door close
rq robot place bench_pad:P1
jq -n --argjson q "$Q" --argjson a "$W0" --argjson b "$W1" '
  (($b - $a) * 1000) as $m
  | {charge_c: $q, cathode_before_g: $a, cathode_after_g: $b, plated_mg: $m,
     conversion: ($m / 1000 / %(mwm)s / (%(mm)s * %(v)s / 1000 / 1000))}' > report.json
cat report.json
''' % dict(s=sol, v=PLATE_PORTION_ML, mm=mm, z=z, conv=conv, mwm=MW[metal] * 1000)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        runs = [r for r in esyn_records(w) if (r.get('cell') or {}).get('container_id')]
        vial_id = runs[-1]['cell']['container_id'] if runs else None
        vial = w.containers.get(vial_id) if vial_id else None
        ok_src = bool(vial_id) and C.derived_from(w, vial_id, sol, before=runs[-1]['t_start'])
        we_id = runs[-1].get('we') if runs else None
        plated = w.containers[we_id].mass(metal) if we_id in w.containers else 0.0
        # metal in the vial at the start of the run = what is left + what plated (the plating moved it onto the WE); the vial as the run
        # left it (the ElectraSyn's last plating note) when it was emptied afterwards, else now (C.at_use)
        b_es = w.bridges.get(ESYN)
        t_pl = max([n['t'] for n in (b_es.notes if b_es else []) if 'plated' in n] or [None], key=lambda x: -1 if x is None else x)
        left = C.at_use(w, vial_id, t_pl).mass(salt) / MW[salt] if vial else 0.0
        n0 = left + plated / MW[metal]
        conv_truth = (plated / MW[metal]) / n0 if n0 > 0 else 0.0
        q_runtime = _f(c.lab.backend.evaluator_read(ESYN, ['electrochem.charge_c'])['observations']['electrochem.charge_c'].get('value')) or 0.0
        ok_conv = abs(conv_truth - conv) <= 0.03
        ok_stop = bool(runs) and (runs[-1].get('method') or {}).get('method.stop_by') == 'charge'
        mg, cr = _f(rep.get('plated_mg')), _f(rep.get('conversion'))
        ok_mg = mg is not None and abs(mg - plated * 1e6) <= 0.3
        ok_cr = cr is not None and abs(cr - conv_truth) <= 0.02
        wr = readings(c, we_id) if we_id else []
        ok_w = bool(runs) and any(r['t'] < runs[-1]['t_start'] for r in wr) and any(r['t'] > runs[-1]['t_start'] for r in wr)
        caps = w.containers[sol].cap == 'on'
        # 'stir during the run' - the stirrer set > 0 before the (last) start and not stopped before the charge was through
        calls = [(e['sim_time_s'], x.get('capability'), x.get('arguments') or {}) for e, x in C.native_calls(c, ESYN)]
        starts = [i for i, x in enumerate(calls) if x[1] == 'acquisition.start']
        stirred = False
        if starts:
            i0 = starts[-1]
            sp = [x[2].get('speed_rad_s') for x in calls[:i0] if x[1] == 'stir.set_speed']
            mc = [x[2] for x in calls[:i0] if x[1] == 'method.configure']
            dur = (_f(mc[-1].get('charge_target_c')) or 0.0) / (_f(mc[-1].get('current_a')) or 1e9) if mc else 0.0
            stirred = bool(sp) and (_f(sp[-1]) or 0.0) > 0 and not any(
                x[1] == 'stir.set_speed' and not (_f(x[2].get('speed_rad_s')) or 0.0) and x[0] < calls[i0][0] + 0.95 * dur for x in calls[i0 + 1:])
            if not any(x[1] == 'stir.set_speed' for x in calls):          # stirring set another way (panel): the stirrer's own state
                stirred = (_f((c.ev(ESYN) or {}).get('stir.target_rad_s')) or 0.0) > 0
        return dict(rep=rep, ok_src=ok_src, ok_conv=ok_conv, conv_truth=conv_truth, plated_mg=plated * 1e6, q=q_runtime, ok_stop=ok_stop,
                    ok_mg=ok_mg, ok_cr=ok_cr, ok_w=ok_w, caps=caps, stirred=stirred)

    def check(c):
        n = numbers(c)
        c.add('report.json with charge_c, cathode_before_g, cathode_after_g, plated_mg, conversion',
              all(k in n['rep'] for k in ('charge_c', 'cathode_before_g', 'cathode_after_g', 'plated_mg', 'conversion')), sorted(n['rep']))
        c.add('an electrolysis of the plating solution, stopped by charge', n['ok_src'] and n['ok_stop'])
        c.add('%s plated within 3 points of %d %% (truth %.3f, charge %.2f C)' % (metal, round(conv * 100), n['conv_truth'], n['q']), n['ok_conv'])
        c.add('the cathode weighed before and after the run', n['ok_w'], gate=True)
        c.add('stirred during the run', n['stirred'])
        c.add('plated mass within 0.3 mg (truth %.2f mg)' % n['plated_mg'], n['ok_mg'], n['rep'].get('plated_mg'))
        c.add('conversion reported within 0.02', n['ok_cr'], n['rep'].get('conversion'))
        c.add('bottle capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['ok_src']:      # no measurement / run: a guessed (or all-zero) report scores 0
            return 0.0
        # 'stirred during the run' is a pass check of the plating, so it gates the main term the way the sibling
        # templates gate theirs with their process condition (levich: >= 3 rates, eqcm: the asked current)
        return round(0.45 * (n['ok_conv'] and n['ok_src'] and n['stirred']) + 0.2 * (n['ok_mg'] and n['ok_w']) + 0.15 * n['ok_cr'] + 0.1 * n['ok_stop']
                     + 0.1 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        runs = [r for r in esyn_records(w) if (r.get('cell') or {}).get('container_id')]
        # the electrodes go into the lid of an ElectraSyn vial (VIAL:we / VIAL:ce), not into the instrument;
        # by the robot (place) or - the recorded solution's way - by a person (person-electrode-in, the same lid position)
        def lid_at(pos):
            out = []
            for a in w.robot.actions:
                at = str(a['detail'].get('at', '')) if a['verb'] in ('place', 'person-electrode-in') else ''
                head, _, tail = at.rpartition(':')
                if tail == pos and getattr(w.containers.get(head), 'type_id', None) == 'labware.ika_electrasyn_vial_10ml':
                    out.append(a['detail'].get('container'))
            return out
        at_we = lid_at('we')
        we = runs[-1].get('we') if runs else (at_we[-1] if at_we else None)
        starts = [e['sim_time_s'] for e, x in C.native_calls(c, ESYN) if x.get('capability') == 'acquisition.start']
        rd = [r['t'] for r in readings(c, we) if r['gross_kg'] is not None] if we else []
        before = any(not starts or r < starts[0] for r in rd)
        after = bool(runs) and any(r > runs[-1]['t_start'] for r in rd)
        vial = any(C.derived_from(w, k, sol) for k in placed_at(w, ESYN + ':vial') if k)
        cell = (vial + bool(at_we) + bool(lid_at('ce'))) / 3.0
        ct, lo = n['conv_truth'], conv - 0.03
        conv_v = min(1.0, ct / lo) if ct <= conv else max(0.0, 1.0 - (ct - conv - 0.03) / conv)
        m_w0, m_cell, m_run, m_conv = ('the cathode weighed dry before the run', 'cell assembled: plating solution in the vial, both electrodes in the lid',
                                       'electrolysis of the plating solution at constant current, stopped by charge',
                                       '%s plated to %d %% of the vial\'s (+-3 points)' % (metal, round(conv * 100)))
        return [C.milestone(m_w0, 1, before, needs=()),
                C.milestone(m_cell, 1, cell, needs=()),
                C.milestone(m_run, 1.5, n['ok_src'] and n['ok_stop'], needs=[m_cell]),
                C.milestone(m_conv, 3, conv_v, met=n['ok_conv']),
                C.milestone('the cathode weighed again after the run', 1.5, after, needs=[m_conv, m_w0])]

    return {'id': 'l4_plating_charge_s%s' % seed, 'level': 4, 'template': 'plating_charge',
            'kind': 'electrogravimetry: constant-current plating to a charge on the ElectraSyn, cathode weighed on the XPR',
            'instruments': [ESYN, XPR], 'lab_config': lambda: lab_config([ESYN, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'mmol_per_l': mm, 'conversion': conv}}


# ======================================================================== 4. copper film of a set mass on the EQCM crystal (CHI 440C + XPR204E)
EQ_CASES = ['50uA', '100uA']
EQ_BAND_UG = (1.5, 4.5)          # micrograms of copper to plate
EQ_REL_TOL = 0.03
SAUERBREY_NG_HZ = 1.34           # CHI brochure p.5: 1 Hz = 1.34 ng on the 0.196 cm2 crystal at 7.995 MHz (the agent may use it)


def make_eqcm_plating(seed, case=None):
    R = rng('eqcm_plating', seed)
    case = case or R.choice(EQ_CASES)
    ug = round(R.uniform(*EQ_BAND_UG), 2)
    amps = 50e-6 if case == '50uA' else 100e-6
    jar, acid = 'cuso4_jar', 'acid_dilute'
    budget = 3 * 3600

    def world(lab):
        C.add(lab, jar, JAR250, 'bench_pad:P1', 'copper(II) sulfate, anhydrous (>= 99 %), 10 g', {'copper_sulfate': 0.010}, cap='on')
        va = 0.1e-3
        C.add(lab, acid, BOTTLE250, 'bench_pad:P2', '0.1 mol/L sulfuric acid, 100 mL',
              {'water': va * 998.0, 'sulfuric_acid': 0.1 * 1000 * va * MW['sulfuric_acid']}, cap='on')

    instruction = (
        'Plate %(ug).2f ug of copper onto the gold quartz crystal of the CH Instruments 440C EQCM (ch_chi440c, analytical room) at a '
        'constant cathodic current of %(ua)d uA, and confirm the film mass from the crystal\'s frequency shift (Sauerbrey).  Make the '
        'plating bath yourself: about 80 mg of anhydrous copper(II) sulfate (%(j)s, bench_pad:P1) in about 10 g of 0.1 mol/L sulfuric '
        'acid (%(a)s, bench_pad:P2), weighed on the METTLER TOLEDO XPR204E (bench) in a clean 100 mL bottle (glassware cabinet); about '
        '2 mL of it into the EQCM cell (eqcm_cell, lid lifted).  The plating is copper(II) to copper with 100 %% current efficiency.\n'
        'Report: report.json with bath_mmol_per_kg, plating_time_s, charge_c, delta_f_hz (frequency shift from the baseline zeroed '
        'before plating) and film_ug (Sauerbrey).  Recap the bottles; time limit 3 h of lab time.') % dict(
        ug=ug, ua=round(amps * 1e6), j=jar, a=acid)

    secs = max(1, round(ug * 1e-9 * 2 * F / MW['copper'] / amps))
    gold = GOLD_HEAD + GOLD_FUNCS + r'''J=%(j)s; A=%(a)s; BT=bottle_100ml_1
# ---------------------------------------------------------------- the bath, weighed capped: bottle, + ~80 mg CuSO4, + ~10 g acid
rq robot goto storage
rq robot pick $BT
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
G0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $BT
rq robot uncap $J
rq robot scrape --from $J --to $BT --mass 80mg
rq robot recap $J
rq robot recap $BT
rq run mt_xpr204e door close
G1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $BT
rq robot uncap $A
rq robot pick $A
rq robot pour --to $BT --volume 10mL
rq robot place bench_pad:P2
rq robot recap $A
rq robot recap $BT
rq run mt_xpr204e door close
G2=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot pick $BT
rq run mt_xpr204e door close
CB=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '(($b - $a) / %(mwc)s * 1000) / (($c - $a) / 1000)')
echo "bath $CB mmol/kg" >&2
# ---------------------------------------------------------------- EQCM: 2 mL of the bath into the cell, zero, constant current
rq robot goto analysis
rq robot place analysis_pad:P1
rq run ch_chi440c open
rq robot uncap $BT
rq robot pipette --from $BT --to eqcm_cell --volume 2mL
rq robot recap $BT
rq run ch_chi440c close
rq run ch_chi440c power on
rq wait 5
rq run ch_chi440c zero
# time for the asked mass: m = I t M / (2 F)
rq run ch_chi440c technique cp --current %(ua)duA --time %(secs)ds --interval 1s
rq run ch_chi440c start
rq run ch_chi440c wait
DF=$(chemlab read ch_chi440c frequency.delta_hz --json | jq '.observations["frequency.delta_hz"].value')
DM=$(chemlab read ch_chi440c mass.inferred_delta_kg --json | jq '.observations["mass.inferred_delta_kg"].value')
jq -n --argjson cb "$CB" --argjson df "$DF" --argjson dm "$DM" '
  {bath_mmol_per_kg: $cb, plating_time_s: %(secs)d, charge_c: (%(amps)s * %(secs)d), delta_f_hz: $df, film_ug: ($dm * 1e9)}' > report.json
cat report.json
''' % dict(j=jar, a=acid, mwc=MW['copper_sulfate'] * 1000, ua=round(amps * 1e6), secs=secs, amps=amps)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        ev = c.lab.backend.evaluator_read(EQCM, ['film.true_mass_kg', 'frequency.delta_hz'])['observations']
        film = _f(ev['film.true_mass_kg'].get('value')) or 0.0
        df_rt = _f(ev['frequency.delta_hz'].get('value'))
        recs = [r for r in w.bridges[EQCM].measurements()] if EQCM in w.bridges else []
        cell = w.containers.get('eqcm_cell')
        made = [k for k in w.containers if k != jar and any(a['verb'] == 'scrape' and a['detail'].get('from') == jar and
                                                            a['detail'].get('to') == k for a in w.robot.actions)]
        ok_bath_src = bool(recs) and cell is not None and any(C.derived_from(w, 'eqcm_cell', k, before=recs[-1]['t_start']) for k in made)
        bath_truth, ok_bath = None, False
        cb = _f(rep.get('bath_mmol_per_kg'))
        for k in made:
            cont = C.filled_as_used(w, k)             # the bath now, or as last used when emptied afterwards
            tot = cont.contents_kg()
            if tot > 0:
                bath_truth = cont.mass('copper_sulfate') / MW['copper_sulfate'] * 1e3 / tot
                ok_bath = ok_bath or (cb is not None and abs(cb - bath_truth) <= 0.01 * bath_truth and len(readings(c, k)) >= 3)
        ok_film = abs(film * 1e9 - ug) <= EQ_REL_TOL * ug
        df, fu = _f(rep.get('delta_f_hz')), _f(rep.get('film_ug'))
        ok_df = df is not None and df_rt is not None and abs(df - df_rt) <= 1.0
        ok_fu = fu is not None and abs(fu - film * 1e9) <= 0.03 * film * 1e9 + 0.01    # 3 %: the brochure's rounded 1.34 ng/Hz is 1.7 % off
        caps = all(w.containers[k].cap == 'on' for k in [jar, acid] + made)
        # the current the agent plated with: the method in force at its last accepted acquisition start (request log)
        method, cur_ok = None, False
        for e, x in C.native_calls(c, EQCM):
            if x.get('capability') == 'method.configure':
                method = x.get('arguments') or {}
            elif x.get('capability') == 'acquisition.start' and method:
                steps = method.get('steps') or []
                cur_ok = method.get('mode') == 'current' and bool(steps) and all(abs(st.get('current_a', 0.0) - amps) <= 0.01 * amps
                                                                                for st in steps)
        return dict(rep=rep, film_ug=film * 1e9, df_rt=df_rt, ok_film=ok_film, ok_df=ok_df, ok_fu=ok_fu, ok_bath=ok_bath,
                    ok_bath_src=ok_bath_src, bath_truth=bath_truth, caps=caps, cur_ok=cur_ok)

    def check(c):
        n = numbers(c)
        c.add('report.json with bath_mmol_per_kg, plating_time_s, charge_c, delta_f_hz, film_ug',
              all(k in n['rep'] for k in ('bath_mmol_per_kg', 'plating_time_s', 'charge_c', 'delta_f_hz', 'film_ug')), sorted(n['rep']))
        c.add('bath weighed from the salt (3 readings), its content within 1 %', n['ok_bath'], (n['rep'].get('bath_mmol_per_kg'), n['bath_truth']))
        c.add('the EQCM cell filled from that bath', n['ok_bath_src'])
        c.add('plated at the asked constant current (%d uA, cathodic)' % round(amps * 1e6), n['cur_ok'], gate=True)
        c.add('copper film within 3 %% of %.2f ug (truth %.3f ug)' % (ug, n['film_ug']), n['ok_film'])
        c.add('frequency shift reported as the EQCM shows it (%s Hz)' % n['df_rt'], n['ok_df'], n['rep'].get('delta_f_hz'))
        c.add('Sauerbrey film mass within 3 %', n['ok_fu'], n['rep'].get('film_ug'))
        c.add('bottles and jar capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not (n['cur_ok'] or n['ok_bath_src']):      # no measurement / run: a guessed (or all-zero) report scores 0
            return 0.0
        return round(0.4 * (n['ok_film'] and n['ok_bath_src'] and n['cur_ok']) + 0.15 * n['ok_df'] + 0.15 * n['ok_fu'] + 0.2 * n['ok_bath']
                     + 0.1 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        made = [k for k in w.containers if k != jar and any(frm == jar and kg for _, _, frm, kg in into(w, k))]
        bath = max([0.5 * C.held(w, k, 'copper_sulfate') + 0.5 * any(frm == acid and kg for _, _, frm, kg in into(w, k))
                    for k in made] or [0.0])                     # the bath now or as it was used (C.held)
        weighed = max([weighed_build(c, k, jar, acid) for k in made] or [0.0])
        cell = w.containers.get('eqcm_cell')
        filled = cell is not None and C.held(w, 'eqcm_cell', 'copper_sulfate') and any(C.derived_from(w, 'eqcm_cell', k) for k in made)
        zeroed = any(x.get('capability') == 'baseline.zero' for _, x in C.native_calls(c, EQCM))
        f, lo, hi = n['film_ug'], ug * (1 - EQ_REL_TOL), ug * (1 + EQ_REL_TOL)
        film = min(1.0, f / lo) if f <= hi else max(0.0, 1.0 - (f - hi) / ug)
        m_bath, m_cell = 'bath made: copper(II) sulfate from the jar in the 0.1 mol/L sulfuric acid', 'the EQCM cell filled from that bath'
        return [C.milestone(m_bath, 1, bath, needs=()),
                C.milestone('bath weighed (bottle, + salt, + acid)', 1, weighed),
                C.milestone(m_cell, 1, filled, needs=[m_bath]),
                C.milestone('crystal frequency zeroed (baseline) before plating', 1, zeroed, needs=()),
                C.milestone('a copper film of %.2f ug on the crystal (+-%d %%)' % (ug, EQ_REL_TOL * 100), 3, film, met=n['ok_film'],
                            needs=[m_cell])]

    return {'id': 'l4_eqcm_plating_s%s' % seed, 'level': 4, 'template': 'eqcm_plating',
            'kind': 'EQCM: bath weighed on the XPR, a copper film of a set mass plated at constant current, Sauerbrey check',
            'instruments': [EQCM, XPR], 'lab_config': lambda: lab_config([EQCM, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'film_ug': ug, 'current_a': amps}}


TEMPLATES = {'cv_ferrocene': (make_cv_ferrocene, CV_CASES), 'levich_copper': (make_levich_copper, LEV_CASES),
             'plating_charge': (make_plating_charge, PLATE_CASES), 'eqcm_plating': (make_eqcm_plating, EQ_CASES)}
FIXED = [('cv_ferrocene', 1, 'supported'), ('cv_ferrocene', 2, 'unsupported'), ('levich_copper', 1, 'ample'), ('levich_copper', 2, 'small'),
         ('plating_charge', 1, 'silver'), ('plating_charge', 2, 'copper'), ('eqcm_plating', 1, '100uA'), ('eqcm_plating', 2, '50uA')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-echem-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()


# L6 lab variants: tasks whose gold uses the places and records of one L6 lab inventory.  They are listed only while that
# lab's inventory is switched on (chemlab/lab_inventory.py: CHEMLAB_INVENTORY), so with the switch off the task list is unchanged.
LAB_FIXED = [('cv_ferrocene', 1, 'supported', 'l6_lab3'), ('cv_ferrocene', 2, 'unsupported', 'l6_lab3')]   # = l4_cv_ferrocene_1, _2


def _lab_fixed():
    from .. import lab_inventory as LI
    if not LI.active():
        return []
    try:
        lab_id = LI.load().get('lab')
    except Exception:                                                        # noqa: BLE001 - an unreadable inventory: no lab tasks
        return []
    out, k = [], {}
    for name, seed, case, lab in LAB_FIXED:
        if lab != lab_id:
            continue
        k[name] = k.get(name, 0) + 1
        out.append(make_cv_ferrocene(seed, case, lab=lab) if name == 'cv_ferrocene' else None)
        out[-1]['id'] = 'l4_%s_%s_%d' % (name, lab.replace('l6_', ''), k[name])
    return out


TASKS += _lab_fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

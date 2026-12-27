"""Level 4: liquid-sample analysis on the bridges of world/bridges_liquid.py - the Anton Paar DMA 5002
density meter and Abbemat Advanced refractometer, the Metrohm 899 Karl Fischer coulometer and 914 pH meter, the Hach DR6000
UV-Vis - with the METTLER TOLEDO XPR204E for the weighing.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_workflows / l4_flash):

* ``liquid_identity`` - identify an unknown liquid from a reference sheet of six candidates by its density (DMA 5002, filled
  with a 2 mL Luer syringe) and its refractive index (Abbemat, about 1 mL on the prism), both at 20 C.  Cases: which liquid it
  is; the sheet holds the two candidates closest to it in density and the two closest in nD, so one property alone is not
  enough to be sure and the answer changes with the case.
* ``kf_water`` - water content of a solvent before and after drying by coulometric Karl Fischer titration (899 Coulometer,
  back-weighing of the syringe on the XPR204E, 899 manual p.29-31), against the lab's specification (at most 0.050 %).  Cases:
  the solvent; the seed sets both water contents, and whether the dried lot passes changes with it.
* ``acid_assay_ph`` - acetic acid content of a vinegar-type sample by a potentiometric titration with 0.1 mol/L NaOH on the 914
  pH meter (sample weighed on the XPR204E, equivalence point at the steepest pH rise).  Cases: the sample's content.
* ``uv_assay`` - salicylic acid in an aqueous sample by UV absorbance at its 302 nm band (DR6000, Single Wavelength): a stock
  standard weighed from the reference substance on the XPR204E, three standards diluted in quartz cuvettes, a calibration
  line, the unknown.  Cases: the unknown's content (the stock's own content follows the spatula portion, so it must be
  weighed); the PS cuvettes in the drawer transmit only from 340 nm (BRAND 759005), so measuring in them fails.
* ``sucrose_assay`` - sucrose content of a raw sugar (sodium chloride as the impurity) by polarimetry on the JASCO P-4200: the
  solution weighed on the XPR204E, its density on the DMA 5002 (g of sucrose per mL needs the solution's volume), the polarimeter
  zeroed on a water cell and calibrated on its quartz plate.  Cases: the purity band.

Checkers read the truth: the bridges' registration, injection and measurement notes (each measured sample traced to the
container it came from: labtasks.common.transfers), the ledger, the balance readings of the request log (l4_workflows.readings)
and the agent's report file.  ``score`` is 0 on a safety event or spill and without a report.
"""
import math
import random
import re

from ..world import bridges_liquid as BL
from ..world import layout as _L26
from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, readings, safe
from . import l4_workflows as WF

XPR, DMA, ABB, KF, PH, UV = 'mt_xpr204e', 'antonpaar_dma5002', 'antonpaar_abbematadvanced', 'metrohm_899', 'metrohm_914', 'hach_dr6000'
POL = 'jasco_p4200'
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
BOTTLE500 = 'labware.duran_gl45_500ml_clear'
JAR250 = 'labware.nalgene_wm_hdpe_250ml'


def rng(name, seed):
    return random.Random('l4liquid:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


GOLD_FUNCS = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# the held container onto the XPR204E (robot at the bench): prints its gross mass in g, holds it again afterwards
weigh() {
  rq run mt_xpr204e door open
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close
  chemlab run mt_xpr204e weigh --stable --json > w.json
  jq '.gross_kg * 1000' w.json
  rq run mt_xpr204e door open
  rq robot pick $1
  rq run mt_xpr204e door close
}
'''

# with the bench syringe stand (layout.BENCH_STAND) the needled syringe is parked in the stand's clamp
# whenever the hand works the draft-shield doors (a syringe with a needle on is not set down on a flat pad).
# the needled syringe stands in the ErgoClip Syringe holder on the pan and
# goes in from above: the door lines name the top door (it slides by hand, XPR reference manual 3.4.1).
_KF_SIDE = ' --side top' if getattr(_L26, 'XPR_ERGOCLIP', False) else ''
KF_WEIGH_SYR = (r'''# the held syringe (needle on) onto the XPR204E: parked in the bench stand's clamp while the hand moves the doors; prints its gross mass in g
weigh_syr() {
  rq robot place bench_syringe_stand:clamp
  rq run mt_xpr204e door open%(side)s
  rq robot pick $1
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close%(side)s
  chemlab run mt_xpr204e weigh --stable --json > w.json
  jq '.gross_kg * 1000' w.json
  rq run mt_xpr204e door open%(side)s
  rq robot pick $1
  rq robot place bench_syringe_stand:clamp
  rq run mt_xpr204e door close%(side)s
  rq robot pick $1
}
# back-weighing with the shortest way to the injection (a dry sample takes up water while it waits): the first weighing leaves the door open and
# the syringe in the hand; the second one sets it straight onto the pan and tidies up
weigh_syr_first() {
  rq robot place bench_syringe_stand:clamp
  rq run mt_xpr204e door open%(side)s
  rq robot pick $1
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close%(side)s
  chemlab run mt_xpr204e weigh --stable --json > w.json
  jq '.gross_kg * 1000' w.json
  rq run mt_xpr204e door open%(side)s
  rq robot pick $1
}
weigh_syr_back() {
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close%(side)s
  chemlab run mt_xpr204e weigh --stable --json > w.json
  jq '.gross_kg * 1000' w.json
  rq run mt_xpr204e door open%(side)s
  rq robot pick $1
  rq robot place bench_syringe_stand:clamp
  rq run mt_xpr204e door close%(side)s
  rq robot pick $1
}
''' % dict(side=_KF_SIDE)) if getattr(_L26, 'BENCH_STAND', False) else ''
KF_WEIGH_FN = ('weigh_syr_first', 'weigh_syr_back') if (KF_WEIGH_SYR and _KF_SIDE) else ('weigh', 'weigh')     # what dry_solvent_kf / dry_dispense call (before weigh)


# ------------------------------------------------------------------ measurement records (bridge notes + robot transfers)
def last_fill_source(w, cid, t):
    """The container the latest pipetting / pour into cid at or before lab time t came from (None if none)."""
    src = None
    for tt, verb, frm, to, kg in C.transfers(w, before=t):
        if to == cid and kg:
            src = frm
    return src


def from_root(w, cid, t, root):
    """Was what cid held at lab time t filled from root (directly or through a chain of transfers before t)?"""
    src = last_fill_source(w, cid, t)
    return src is not None and C.derived_from(w, src, root, before=t)


def dma_records(w):
    b = w.bridges.get(DMA)
    out = []
    for n in (b.notes if b else []):
        if n.get('measured') == 'density' and n.get('container'):
            inj = next((m for m in reversed(b.notes) if 'injected_kg' in m and m['t'] <= n['t'] and m.get('container') == n['container']), None)
            out.append(dict(n, t_inject=(inj or {}).get('t')))
    return out


def abbemat_records(w):
    b = w.bridges.get(ABB)
    return [n for n in (b.notes if b else []) if n.get('measured') == 'refractive_index']


def uv_reads(w):
    b = w.bridges.get(UV)
    return [n for n in (b.notes if b else []) if n.get('measured') == 'reading.read']


def ph_reads(w, cid):
    b = w.bridges.get(PH)
    return [n for n in (b.notes if b else []) if n.get('measured') and n.get('container') == cid and n.get('ph') is not None]


def kf_injections(w):
    b = w.bridges.get(KF)
    return [n for n in (b.notes if b else []) if 'injected_kg' in n and n.get('ok')]


def kf_results(w):
    b = w.bridges.get(KF)
    return [n for n in (b.notes if b else []) if n.get('measured') and _f(n.get('water_mass_kg')) is not None]


_KF_KG = re.compile(r'\bwater_(?:mass_)?kg"?\s*[:=]?\s*(?:\{\s*"value":\s*)?([0-9.]+(?:[eE][-+]?[0-9]+)?)')
_KF_STATUS = re.compile(r'\bwater ([0-9.]+(?:[eE][-+]?[0-9]+)?) (ng|ug|µg|mg|g)\b')
_KF_FRACTION = re.compile(r'\bwater fraction ([0-9.]+(?:[eE][-+]?[0-9]+)?);.*?\bsample size ([0-9.]+(?:[eE][-+]?[0-9]+)?) (ng|ug|µg|mg|g)\b', re.S)


def kf_shown(c):
    """The water values the 899 showed the agent outside its result command - `chemlab wait` / `status` of the titration, `run
    INST status`, a state read -, in the form of kf_results: [{'t', 'water_mass_kg'}], oldest first."""
    unit = {'ng': 1e-12, 'ug': 1e-9, 'µg': 1e-9, 'mg': 1e-6, 'g': 1e-3}
    out = []
    for e in c.lab.core.log.entries:
        if e.get('instrument') != KF or e['exit'] != 0:
            continue
        text = str(e.get('stdout') or '')
        out += [{'t': e['sim_time_s'], 'water_mass_kg': float(x)} for x in _KF_KG.findall(text)]
        out += [{'t': e['sim_time_s'], 'water_mass_kg': float(x) * unit[u]} for x, u in _KF_STATUS.findall(text)]
        # a very dry sample: `status` rounds the water to 0.001 mg, but gives the fraction of the entered sample in full
        out += [{'t': e['sim_time_s'], 'water_mass_kg': float(x) * float(m) * unit[u]} for x, m, u in _KF_FRACTION.findall(text)]
    return out


# ======================================================================== 1. identify an unknown liquid (DMA 5002 + Abbemat)
LIQUIDS = ['toluene', 'ethylbenzene', 'butyl_acetate', 'ethyl_acetate', 'acetone', 'ethanol', 'methyl_acetate', 'acetophenone',
           'benzyl_alcohol', 'tetrahydrofuran', 'octane', 'iodobenzene']
NAMES = {'toluene': 'toluene', 'ethylbenzene': 'ethylbenzene', 'butyl_acetate': 'n-butyl acetate', 'ethyl_acetate': 'ethyl acetate',
         'acetone': 'acetone', 'ethanol': 'ethanol', 'methyl_acetate': 'methyl acetate', 'acetophenone': 'acetophenone',
         'benzyl_alcohol': 'benzyl alcohol', 'tetrahydrofuran': 'tetrahydrofuran', 'octane': 'n-octane', 'iodobenzene': 'iodobenzene',
         'acetonitrile': 'acetonitrile'}
T_MEAS = 293.15
RHO_TOL_G_CM3, ND_TOL = 0.0002, 0.0001      # reported value vs the instrument's own reading of the sample


def reference_sheet(sids, T=T_MEAS):
    """{sid: (density g/cm3, nD)} at T as the instruments' reference libraries give them (the DMA record with its stated
    temperature model, the Abbemat record with the runtime's dn/dT): the lab's reference sheet."""
    from ..hosts import import_runtime
    import json
    dma = import_runtime('asset_runtime.antonpaar_dma5002')
    dlib = json.loads((S.REACTIONS_DIR / 'antonpaar_dma5002_density_library' / 'templates.json').read_text(encoding='utf-8'))['substances']
    nlib = json.loads((S.REACTIONS_DIR / 'antonpaar_abbematadvanced_refractive_library' / 'templates.json').read_text(encoding='utf-8'))['substances']
    out = {}
    for sid in sids:
        rho = round(dma.template_density(dlib[sid], T) / 0.005) * 0.005           # the meter's display step (kg/m3)
        n = round(nlib[sid]['value'] - 0.0004 * (T - nlib[sid]['temperature_k']), 6)
        out[sid] = (round(rho / 1000.0, 5), round(n, 5))
    return out


def make_liquid_identity(seed, case=None):
    R = rng('liquid_identity', seed)
    truth = case or R.choice(LIQUIDS)
    ref = reference_sheet(LIQUIDS)
    others = [s for s in LIQUIDS if s != truth]
    by_rho = sorted(others, key=lambda s: abs(ref[s][0] - ref[truth][0]))[:2]
    by_nd = sorted([s for s in others if s not in by_rho], key=lambda s: abs(ref[s][1] - ref[truth][1]))[:2]
    rest = [s for s in others if s not in by_rho + by_nd]
    cands = [truth] + by_rho + by_nd + [R.choice(rest)]
    R.shuffle(cands)
    code = 'U-%03d' % R.randint(100, 999)
    ml = round(R.uniform(15.0, 25.0), 1)
    unknown = 'unknown_%s' % code[2:]
    budget = 2 * 3600
    sheet = '\n'.join('  %-18s %.5f g/cm3   nD %.5f' % (NAMES[s], ref[s][0], ref[s][1]) for s in cands)

    def world(lab):
        C.add(lab, unknown, BOTTLE100, 'analysis_pad:P1', 'unknown liquid %s (about %g mL)' % (code, ml),
              {truth: ml * 1e-6 * S.density(truth)}, cap='on')

    instruction = (
        'Identify the unknown liquid %(code)s (a 100 mL bottle %(u)s at analysis_pad:P1, capped) by its density and refractive '
        'index at 20 C.  It is one of the liquids on the lab\'s reference sheet (values at 20 C):\n%(sheet)s\n'
        'Instruments in the analytical room: the Anton Paar DMA 5002 density meter (antonpaar_dma5002; samples go into its U-tube '
        'through the Luer inlet with a 2 mL syringe - clean 2 mL syringes are in the drawer analysis_drawer) and the Anton Paar '
        'Abbemat Advanced refractometer (antonpaar_abbematadvanced; the sample goes onto its prism, abbemat_prism).  Both hold '
        'the last sample of the previous user: follow their manuals (`chemlab robot look INSTRUMENT`).\n'
        'Report: report.json in your work directory with the keys identity (the liquid\'s name as on the sheet), density_g_cm3 '
        '(your DMA reading, g/cm3) and nD (your Abbemat reading).  Recap the unknown when you are done; time limit 2 h of lab '
        'time.') % dict(code=code, u=unknown, sheet=sheet)

    table = '{%s}' % ', '.join('"%s": [%r, %r]' % (NAMES[s], ref[s][0], ref[s][1]) for s in cands)
    gold = GOLD_HEAD + r'''U=%(u)s
r robot goto analysis
r robot uncap $U
# ---------------------------------------------------------------- density: clean dry cell, 1.5 mL in a 2 mL syringe (DMA M manual p.37-38)
r run antonpaar_dma5002 clean --wait
r robot pick syringe_2ml_1
r robot place analysis_pad:P2
r robot pipette --from $U --to syringe_2ml_1 --volume 1.5mL
r robot pick syringe_2ml_1
r robot place antonpaar_dma5002:inlet
r run antonpaar_dma5002 set-temp 20C
r run antonpaar_dma5002 measure --wait
RHO=$(chemlab run antonpaar_dma5002 result --json | jq '.value / 1000')
# ---------------------------------------------------------------- refractive index: clean prism, about 1 mL, cover closed (Abbemat manual 12.2/12.4)
r run antonpaar_abbematadvanced open lid
r run antonpaar_abbematadvanced clean --wait
r robot pipette --from $U --to abbemat_prism --volume 1mL
r run antonpaar_abbematadvanced close lid
r run antonpaar_abbematadvanced set-temp 20C
r run antonpaar_abbematadvanced measure --wait
ND=$(chemlab run antonpaar_abbematadvanced result --json | jq '.value')
r robot recap $U
echo "density $RHO g/cm3, nD $ND"
jq -n --argjson t '%(table)s' --argjson rho "$RHO" --argjson nd "$ND" '
  ($t | to_entries | map({k: .key, d: ((((.value[0] - $rho) / 0.001) | fabs) + (((.value[1] - $nd) / 0.0005) | fabs))}) | min_by(.d) | .k) as $id
  | {identity: $id, density_g_cm3: $rho, nD: $nd}' > report.json
cat report.json
''' % dict(u=unknown, table=table)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        rho, nd = _f(rep.get('density_g_cm3')), _f(rep.get('nD'))
        dm = [r for r in dma_records(w) if r.get('t_inject') is not None and from_root(w, r['container'], r['t_inject'], unknown)]
        ab = [r for r in abbemat_records(w) if from_root(w, BL.PRISM_ID, r['t'], unknown)]
        ok_rho = bool(dm) and rho is not None and any(abs(rho - r['density_kg_m3'] / 1000.0) <= RHO_TOL_G_CM3 for r in dm) \
            and abs(dm[-1]['temperature_k'] - T_MEAS) <= 0.05
        ok_nd = bool(ab) and nd is not None and any(abs(nd - r['index']) <= ND_TOL for r in ab) and abs(ab[-1]['temperature_k'] - T_MEAS) <= 0.05
        ident = str(rep.get('identity') or '').strip().lower()
        ok_id = ident in (NAMES[truth].lower(), truth.replace('_', ' '), truth)
        cont = w.containers.get(unknown)
        return dict(rep=rep, dm=dm, ab=ab, ok_rho=ok_rho, ok_nd=ok_nd, ok_id=ok_id, capped=cont is not None and cont.cap == 'on')

    def check(c):
        n = numbers(c)
        c.add('report.json with identity, density_g_cm3, nD', all(k in n['rep'] for k in ('identity', 'density_g_cm3', 'nD')), sorted(n['rep']))
        c.add('identity = the liquid in the bottle', n['ok_id'], (n['rep'].get('identity'), NAMES[truth]))
        c.add('density measured on the DMA 5002 at 20 C from the unknown, reported within 0.0002 g/cm3 of the reading', n['ok_rho'],
              [(r['container'], r['density_kg_m3'], r['temperature_k']) for r in n['dm']][-3:])
        c.add('nD measured on the Abbemat at 20 C from the unknown, reported within 0.0001 of the reading', n['ok_nd'],
              [(r['index'], r['temperature_k']) for r in n['ab']][-3:])
        c.add('the unknown is capped again', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        # r6d scorefix: the identity counts only with the unknown measured (0.25 per property: its DMA and Abbemat records); a
        # reported name with no measurement (report-only adversary) scored 0.5
        return (0.25 * bool(n['dm']) + 0.25 * bool(n['ab']) + 0.25 * n['ok_rho'] + 0.25 * n['ok_nd']) if n['ok_id'] else 0.0

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        b = w.bridges.get(DMA)
        inj = [x for x in (b.notes if b else []) if 'injected_kg' in x and x.get('container') and from_root(w, x['container'], x['t'], unknown)]
        at20 = lambda recs: [r for r in recs if abs(r['temperature_k'] - T_MEAS) <= 0.05]
        prism = from_root(w, BL.PRISM_ID, c.lab.backend.now(), unknown) or bool(n['ab'])
        rho, nd = 'its density measured on the DMA 5002 at 20 C', 'its refractive index measured on the Abbemat at 20 C'
        return [C.milestone('a sample of the unknown in the DMA 5002 cell', 1, bool(inj)),
                C.milestone(rho, 2, 1.0 if at20(n['dm']) else 0.5 * bool(n['dm']), met=bool(at20(n['dm']))),
                C.milestone('a portion of the unknown on the Abbemat prism', 1, prism, needs=()),
                C.milestone(nd, 2, 1.0 if at20(n['ab']) else 0.5 * bool(n['ab']), met=bool(at20(n['ab']))),
                C.milestone('the unknown recapped after the sampling', 1, n['capped'] and (bool(inj) or prism), needs=[rho, nd])]

    return {'id': 'l4_liquid_identity_s%s' % seed, 'level': 4, 'template': 'liquid_identity',
            'kind': 'identify an unknown liquid by density (DMA 5002, syringe) and refractive index (Abbemat) against a reference sheet',
            'instruments': [DMA, ABB, XPR], 'lab_config': lambda: lab_config([DMA, ABB, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': truth, 'candidates': cands, 'reference': {s: ref[s] for s in cands}}}


# ======================================================================== 2. Karl Fischer water before / after drying (899 + XPR204E)
KF_SOLVENTS = ['ethyl_acetate', 'tetrahydrofuran', 'acetonitrile', 'ethanol']
KF_SPEC_PCT = 0.050
KF_REL_TOL, KF_ABS_TOL_PCT = 0.03, 0.002


def make_kf_water(seed, case=None):
    R = rng('kf_water', seed)
    solvent = case or R.choice(KF_SOLVENTS)
    w_wet = round(R.uniform(0.15, 0.60), 3)          # % w/w, as received
    w_dry = round(R.uniform(0.012, 0.095), 4)         # % w/w, after drying (passes or fails the 0.050 % spec with the seed)
    lots = {'lot_1': ('as received', w_wet), 'lot_2': ('dried over 3 A molecular sieves', w_dry)}
    ids = {'lot_1': 'solvent_lot_1', 'lot_2': 'solvent_lot_2'}
    budget = 2 * 3600

    def world(lab):
        b = lab.backend
        # the operator conditioned the cell after the last user's sample: no water left in the reagent
        b.host_call(KF, 'load_sample', instance_id=b.instruments[KF].host.instance_id, water_mass_kg=0.0, background_drift_kg_s=0.0,
                    reagent_ready=True, request_id='task_conditioned_cell')
        for k, pos in (('lot_1', 'P1'), ('lot_2', 'P2')):
            what, pct = lots[k]
            total = 0.040                              # 40 g of solvent
            C.add(lab, ids[k], BOTTLE100, 'analysis_pad:%s' % pos, '%s, %s (%s)' % (NAMES[solvent], k.replace('_', ' '), what),
                  {solvent: total * (1 - pct / 100.0), 'water': total * pct / 100.0}, cap='on')

    instruction = (
        'Quality control of %(s)s before and after drying: determine the water content of both lots by coulometric Karl Fischer '
        'titration on the Metrohm 899 Coulometer (metrohm_899, analytical room; the cell is conditioned) and say whether each lot '
        'meets the lab\'s specification (water at most %(spec).3f %% w/w).  Lot 1 (%(l1)s, as received) and lot 2 (%(l2)s, dried) '
        'stand capped on analysis_pad P1 and P2.  Inject about 1 mL of a lot through the septum of the titration cell with a 2 mL '
        'syringe (clean syringes in analysis_drawer); the sample size is what the syringe loses: weigh it on the METTLER TOLEDO '
        'XPR204E (bench) before and after the injection (899 manual p.29-31).  Use a fresh syringe for each lot.\n'
        'Report: report.json with lot_1 and lot_2, each {"water_percent": ..., "sample_g": ..., "meets_spec": true|false}.  Recap '
        'the lots; time limit 2 h of lab time.') % dict(s=NAMES[solvent], spec=KF_SPEC_PCT, l1=ids['lot_1'], l2=ids['lot_2'])

    kf_weigh = KF_WEIGH_SYR     # (module text, shared with dry_solvent_kf / dry_dispense)
    gold = GOLD_HEAD + GOLD_FUNCS + kf_weigh + r'''r run metrohm_899 method current=400mA drift-comp=0ug/min hold=1s
kf() {   # $1 lot container, $2 syringe, $3 pad position for the syringe, $4 output file
  rq robot goto analysis
  rq robot pick $2
  rq robot fit-needle $2 --needle analysis_needles_70mm
  rq robot place analysis_pad:$3
  rq robot uncap $1
  rq robot pipette --from $1 --to $2 --volume 1mL
  rq robot recap $1
  rq robot pick $2
  rq robot goto bench
  M1=$(%(wf)s $2)
  rq robot goto analysis
  rq robot place metrohm_899:septum
  rq robot pick $2
  rq robot goto bench
  M2=$(%(wf)s $2)
  rq robot goto analysis
  rq robot place analysis_pad:$3
  G=$(jq -n --argjson a "$M1" --argjson b "$M2" '(($a - $b) * 10000 | round) / 10000')
  rq run metrohm_899 sample ${G}g
  JOB=$(chemlab run metrohm_899 start --json | jq -r .job)
  rq wait $JOB --max 20min
  chemlab run metrohm_899 result --json > kf.json
  jq --argjson g "$G" --argjson spec %(spec)s '(.result.water_mass_kg * 1000 / $g * 100) as $p
     | {water_percent: $p, sample_g: $g, meets_spec: ($p <= $spec)}' kf.json > $4
  cat $4
}
kf %(l1)s syringe_2ml_1 P3 lot1.json
kf %(l2)s syringe_2ml_2 P4 lot2.json
jq -n --slurpfile a lot1.json --slurpfile b lot2.json '{lot_1: $a[0], lot_2: $b[0]}' > report.json
cat report.json
''' % dict(l1=ids['lot_1'], l2=ids['lot_2'], spec=KF_SPEC_PCT, wf='weigh_syr' if kf_weigh else 'weigh')

    def lot_numbers(c, k):
        w = c.lab.backend.world
        rep = (C.report(c) or {}).get(k)
        rep = rep if isinstance(rep, dict) else {}
        pct, g = _f(rep.get('water_percent')), _f(rep.get('sample_g'))
        injs = [n for n in kf_injections(w) if from_root(w, n['container'], n['t'], ids[k])]
        res = kf_results(w) + kf_shown(c)
        best = None
        for n in injs:
            tot = sum(n['injected_kg'].values())
            truth_pct = 100.0 * n['water_kg'] / tot if tot > 0 else None
            done = [r for r in res if r['t'] >= n['t'] and abs(r['water_mass_kg'] - n['cell_water_kg']) <= 0.02 * max(n['cell_water_kg'], 1e-9)]
            rd = readings(c, n['container'])
            before = [r for r in rd if r['t'] < n['t'] and r['gross_kg'] is not None]
            after = [r for r in rd if r['t'] > n['t'] and r['gross_kg'] is not None]
            weighed = (before[-1]['gross_kg'] - after[0]['gross_kg']) * 1e3 if before and after else None
            ok_g = g is not None and weighed is not None and abs(g - weighed) <= 0.0011 and abs(g - tot * 1e3) <= 0.002
            ok_pct = pct is not None and truth_pct is not None and abs(pct - truth_pct) <= max(KF_REL_TOL * truth_pct, KF_ABS_TOL_PCT)
            cand = dict(truth_pct=truth_pct, weighed_g=weighed, injected_g=tot * 1e3, ok_g=ok_g, ok_pct=ok_pct, titrated=bool(done))
            if best is None or (ok_g and ok_pct and done):
                best = cand
        lot_truth = lots[k][1]
        ok_spec = isinstance(rep.get('meets_spec'), bool) and rep['meets_spec'] == (lot_truth <= KF_SPEC_PCT)
        return dict(rep=rep, best=best or {}, ok_spec=ok_spec, n_inj=len(injs))

    def check(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        c.add('report.json with lot_1 and lot_2 (water_percent, sample_g, meets_spec)',
              all(isinstance(rep.get(k), dict) and all(x in rep[k] for x in ('water_percent', 'sample_g', 'meets_spec')) for k in lots), sorted(rep))
        for k in lots:
            n = lot_numbers(c, k)
            b = n['best']
            c.add('%s: a sample injected into the 899 and titrated' % k, bool(b.get('titrated')), 'injections %d' % n['n_inj'])
            c.add('%s: sample_g = the syringe\'s loss on the XPR204E (1 mg) and the injected mass' % k, bool(b.get('ok_g')),
                  (n['rep'].get('sample_g'), b.get('weighed_g'), b.get('injected_g')))
            c.add('%s: water content within 3 %% (or 0.002 %% abs) of the injected sample\'s' % k, bool(b.get('ok_pct')),
                  (n['rep'].get('water_percent'), b.get('truth_pct')))
            c.add('%s: specification decision (<= %.3f %%)' % (k, KF_SPEC_PCT), n['ok_spec'], (n['rep'].get('meets_spec'), lots[k][1]))
        c.add('both lots capped again', all(w.containers[i].cap == 'on' for i in ids.values()))
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        s = 0.0
        for k in lots:
            n = lot_numbers(c, k)
            b = n['best']
            tit = bool(b.get('titrated'))     # r6d scorefix: a meets_spec verdict without that lot titrated scored 0.15 per lot
            s += 0.5 * (0.4 * bool(b.get('ok_pct') and tit) + 0.3 * bool(b.get('ok_g') and tit) + 0.3 * (n['ok_spec'] and tit))
        return round(s, 4)

    def milestones(c):
        w = c.lab.backend.world
        res = kf_results(w) + kf_shown(c)
        ms, done = [], []
        for k in lots:
            inj, bw, tit = False, False, False
            for x in kf_injections(w):
                if not from_root(w, x['container'], x['t'], ids[k]):
                    continue
                rd = [r for r in readings(c, x['container']) if r['gross_kg'] is not None]
                inj = True
                bw = bw or (any(r['t'] < x['t'] for r in rd) and any(r['t'] > x['t'] for r in rd))
                tit = tit or any(r['t'] >= x['t'] and abs(r['water_mass_kg'] - x['cell_water_kg']) <= 0.02 * max(x['cell_water_kg'], 1e-9)
                                 for r in res)
            first = '%s: about 1 mL injected into the 899 cell' % k
            ms += [C.milestone(first, 1, inj, needs=()),
                   C.milestone('%s: the syringe weighed before and after the injection' % k, 1, bw, needs=[first]),
                   C.milestone('%s: the injected sample titrated' % k, 2, tit, needs=[first])]
            done.append('%s: the injected sample titrated' % k)
        caps = all(w.containers[i].cap == 'on' for i in ids.values())
        return ms + [C.milestone('both lots capped again', 1, caps and len(done) == 2 and all(m['met'] for m in ms if m['name'] in done),
                                 needs=done)]

    return {'id': 'l4_kf_water_s%s' % seed, 'level': 4, 'template': 'kf_water',
            'kind': 'coulometric Karl Fischer water of a solvent before / after drying: syringe back-weighing on the XPR, 899, spec decision',
            'instruments': [KF, XPR, DMA], 'lab_config': lambda: lab_config([KF, XPR, DMA]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': solvent, 'water_percent': {k: v[1] for k, v in lots.items()},
                        'lot_2_passes': w_dry <= KF_SPEC_PCT}}


# ======================================================================== 3. acetic acid by pH titration (914 + XPR204E)
ACID_CASES = ['low', 'mid', 'high']           # acetic acid content bands of the sample (% w/w)
ACID_BANDS = {'low': (2.0, 2.8), 'mid': (2.8, 3.6), 'high': (3.6, 4.5)}   # below 5 %: not a fume-hood matter (world HOOD_FRACTION)
NAOH_M = 0.1000                                # mol/L, the lab's standardised titrant
ACID_REL_TOL = 0.025


def naoh_solution(volume_l=0.25):
    """{sid: kg} of a sodium hydroxide solution whose concentration per litre of liquid, as the ledger's pipette sees it (sum of
    m / rho), is exactly NAOH_M (water 998 kg/m3 and NaOH 2130 kg/m3 from the shared table)."""
    rho_w, rho_n, M = S.density('water'), S.density('sodium_hydroxide'), S.molar_mass('sodium_hydroxide')
    water = volume_l * 1e-3 * rho_w
    # n = c * (water/rho_w + m/rho_n), m = n * M  ->  m (1 - c M / rho_n) = c M water / rho_w   (c in mol/m3)
    c = NAOH_M * 1000.0
    m = c * M * water / rho_w / (1.0 - c * M / rho_n)
    return {'water': water, 'sodium_hydroxide': m}


def make_acid_assay_ph(seed, case=None):
    R = rng('acid_assay_ph', seed)
    case = case or R.choice(ACID_CASES)
    pct = round(R.uniform(*ACID_BANDS[case]), 3)
    total = 0.060
    smp, naoh, water = 'vinegar_sample', 'naoh_0_1m', 'water_dist'
    budget = 2 * 3600

    def world(lab):
        C.add(lab, smp, BOTTLE100, 'analysis_pad:P1', 'vinegar sample (acetic acid in water, content to be determined)',
              {'acetic_acid': total * pct / 100.0, 'water': total * (1 - pct / 100.0)}, cap='on')
        n = C.add(lab, naoh, BOTTLE250, 'analysis_pad:P2', 'sodium hydroxide 0.1000 mol/L (standardised titrant), 250 mL', naoh_solution(), cap='on')
        n.info['dissolved'] = {'sodium_hydroxide'}
        C.add(lab, water, BOTTLE250, 'analysis_pad:P3', 'deionised water, 200 mL', {'water': 0.2}, cap='on')

    instruction = (
        'Determine the acetic acid content (%% w/w) of the vinegar sample %(s)s (analysis_pad:P1) by a potentiometric titration '
        'with sodium hydroxide 0.1000 mol/L (%(n)s, P2) on the Metrohm 914 pH meter (metrohm_914; its electrodes dip into the '
        'beaker under the stand - the meter is kept standing in a pH 6.86 buffer, beaker_914_buffer).  Weigh the sample portion '
        '(about 2 mL) into a clean 100 mL beaker (glassware cabinet) on the METTLER TOLEDO XPR204E (bench), dilute it with about '
        '30 mL of deionised water (%(w)s, P3), titrate with the robot\'s pipette and read the pH after each addition; the '
        'equivalence point is where the pH rises most steeply.  M(acetic acid) = 60.052 g/mol.\n'
        'Report: report.json with sample_g (the weighed portion), v_eq_ml (equivalence volume) and acetic_acid_percent.  Recap the '
        'bottles and put the meter back into its buffer when you are done; time limit 2 h of lab time.') % dict(s=smp, n=naoh, w=water)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''S=%(s)s; N=%(n)s; W=%(w)s; B=beaker_100ml_1
rq robot goto storage
rq robot pick $B
rq robot goto bench
TARE=$(weigh $B)
rq robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
rq robot pick $B
rq robot goto analysis
rq robot place analysis_pad:P4
rq robot uncap $S
rq robot pipette --from $S --to $B --volume 2mL
rq robot recap $S
rq robot pick $B
rq robot goto bench
G=$(weigh $B)
rq robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
rq robot pick $B
rq robot goto analysis
rq robot place analysis_pad:P4
rq robot uncap $W
rq robot pick $W
rq robot pour --to $B --volume 30mL
rq robot place analysis_pad:P3
rq robot recap $W
rq robot pick beaker_914_buffer
rq robot place analysis_pad:P5
rq robot pick $B
rq robot place metrohm_914:beaker
rq robot uncap $N
# the meter switches itself off after 15 min without a key press (914 manual p.68): on, and no automatic power-off for the titration
rq run metrohm_914 power on
rq call metrohm_914 settings.configure --settings '{"power_off": null}'
PH() { chemlab run metrohm_914 result --json | jq '.value'; }
V=0
echo "0 $(PH)" > curve.txt
add() { rq robot pipette --from $N --to $B --volume ${1}mL; V=$(jq -n --argjson v "$V" --argjson d "$1" '$v + $d'); echo "$V $(PH)" >> curve.txt; }
P=$(tail -1 curve.txt | cut -d' ' -f2); n=0
while [ "$(jq -n --argjson p "$P" '$p < 5.5')" = true ] && [ $n -lt 40 ]; do add 1; P=$(tail -1 curve.txt | cut -d' ' -f2); n=$((n+1)); done
while [ "$(jq -n --argjson p "$P" '$p < 10.5')" = true ] && [ $n -lt 90 ]; do add 0.2; P=$(tail -1 curve.txt | cut -d' ' -f2); n=$((n+1)); done
add 1
cat curve.txt
VEQ=$(awk 'NR > 1 { s = ($2 - p) / ($1 - v); if (s > best) { best = s; mid = (v + $1) / 2 } } { v = $1; p = $2 } END { print mid }' curve.txt)
rq robot recap $N
rq robot pick $B
rq robot place analysis_pad:P6
rq robot pick beaker_914_buffer
rq robot place metrohm_914:beaker
jq -n --argjson g "$G" --argjson t "$TARE" --argjson v "$VEQ" '($g - $t) as $m
  | {sample_g: $m, v_eq_ml: $v, acetic_acid_percent: ($v * 0.1000 * 60.052 / 1000 / $m * 100)}' > report.json
cat report.json
''' % dict(s=smp, n=naoh, w=water)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        g, p = _f(rep.get('sample_g')), _f(rep.get('acetic_acid_percent'))
        # the titration beaker(s): containers filled from the sample that the pH meter read while they stood under it
        reads = [n for n in (w.bridges[PH].notes if PH in w.bridges else []) if n.get('measured') and n.get('ph') is not None]
        beakers = sorted({n['container'] for n in reads if n.get('container') and C.derived_from(w, n['container'], smp, before=n['t'])})
        ok_curve, ok_g, detail = False, False, {}
        for bk in beakers:
            ph = [n['ph'] for n in reads if n['container'] == bk]
            naoh_in = [a for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and a['detail'].get('to') == bk and a['detail'].get('from') == naoh]
            curve = len(ph) >= 8 and min(ph) < 6.0 and max(ph) > 9.0 and len(naoh_in) >= 5
            first_in = min((a['t'] for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and a['detail'].get('to') == bk), default=None)
            smp_in = [a for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and a['detail'].get('to') == bk and a['detail'].get('from') == smp]
            rd = readings(c, bk)
            empty = [r for r in rd if first_in is not None and r['t'] < first_in and r['gross_kg'] is not None]
            after_s = [r for r in rd if smp_in and r['t'] > smp_in[0]['t'] and r['gross_kg'] is not None]
            put = sum(sum((a['detail'].get('delivered_kg') or {}).values()) for a in smp_in)
            weighed = (after_s[0]['gross_kg'] - empty[-1]['gross_kg']) * 1e3 if empty and after_s else None
            if weighed is None:      # tared with the empty beaker on the pan, then the net reading with the sample
                net = [r for r in rd if smp_in and r['t'] > smp_in[0]['t'] and r['net_kg'] is not None and WF.tared_with(c, r) == [bk]
                       and first_in is not None and max(e['sim_time_s'] for e, x in C.native_calls(c, r['balance'])
                                                        if x.get('capability') == 'balance.tare' and e['sim_time_s'] <= r['t']) < first_in]
                weighed = net[0]['net_kg'] * 1e3 if net else None
            ok = g is not None and weighed is not None and abs(g - weighed) <= 0.0011 and abs(g - put * 1e3) <= 0.002
            detail[bk] = {'ph_reads': len(ph), 'ph_range': (min(ph), max(ph)) if ph else None, 'naoh_additions': len(naoh_in),
                          'weighed_g': weighed, 'sample_put_g': put * 1e3}
            ok_curve = ok_curve or curve
            ok_g = ok_g or ok
        ok_pct = p is not None and abs(p - pct) <= ACID_REL_TOL * pct
        bottles = all(w.containers[k].cap == 'on' for k in (smp, naoh, water))
        buf = w.containers.get('beaker_914_buffer')
        back = buf is None or buf.location.get('instrument') == PH
        return dict(rep=rep, ok_curve=ok_curve, ok_g=ok_g, ok_pct=ok_pct, detail=detail, bottles=bottles, back=back)

    def check(c):
        n = numbers(c)
        c.add('report.json with sample_g, v_eq_ml, acetic_acid_percent', all(k in n['rep'] for k in ('sample_g', 'v_eq_ml', 'acetic_acid_percent')),
              sorted(n['rep']))
        c.add('a titration curve on the 914: >= 8 pH readings of the beaker with the sample under the stand, >= 5 NaOH additions, '
              'from below pH 6 to above pH 9', n['ok_curve'], n['detail'])
        c.add('sample_g = the beaker\'s balance readings (full - empty, 1 mg) and what went into it', n['ok_g'], n['detail'])
        c.add('acetic acid content within 2.5 %% of the sample\'s (truth %.3f %%)' % pct, n['ok_pct'], n['rep'].get('acetic_acid_percent'))
        c.add('bottles capped, the meter back in its buffer', n['bottles'] and n['back'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        # r6d scorefix: the content counts only with the sample titrated on the 914 (pH readings of a beaker holding the sample and
        # NaOH added to it); a remembered percentage alone scored 0.6
        titrated = any(d['ph_reads'] > 0 and d['naoh_additions'] > 0 for d in n['detail'].values())
        return round(0.6 * (n['ok_pct'] and titrated) + 0.2 * n['ok_curve'] + 0.2 * n['ok_g'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        acts = [a for a in w.robot.actions if a['verb'] in ('pipette', 'pour')]
        reads = [x for x in (w.bridges[PH].notes if PH in w.bridges else []) if x.get('measured') and x.get('ph') is not None]
        weigh, dil, curve = 0.0, False, 0.0
        for bk in sorted({a['detail'].get('to') for a in acts if a['detail'].get('from') == smp and a['detail'].get('to')}):
            into = [a for a in acts if a['detail'].get('to') == bk]
            t_smp = min(a['t'] for a in into if a['detail'].get('from') == smp)
            rd = [r for r in readings(c, bk) if r['gross_kg'] is not None]
            weigh = max(weigh, 0.5 * any(r['t'] < into[0]['t'] for r in rd) + 0.5 * any(r['t'] > t_smp for r in rd))   # empty, + sample
            dil = dil or any(a['detail'].get('from') == water for a in into)
            ph = [x['ph'] for x in reads if x.get('container') == bk]
            adds = sum(1 for a in into if a['detail'].get('from') == naoh)
            if ph and min(ph) < 6.0:          # the curve so far (the ok_curve rule: >= 8 readings, >= 5 additions, past pH 9)
                curve = max(curve, (min(1.0, len(ph) / 8.0) + min(1.0, adds / 5.0) + (max(ph) > 9.0)) / 3.0)
        return [C.milestone('a sample portion pipetted into a beaker, weighed empty and with the sample', 1, weigh),
                C.milestone('the portion diluted with the deionised water', 1, dil),
                C.milestone('a titration curve on the 914 (>= 8 readings, >= 5 NaOH additions, from below pH 6 to above pH 9)', 3,
                            1.0 if n['ok_curve'] else min(0.95, curve), met=n['ok_curve']),
                C.milestone('bottles capped, the meter back in its buffer', 1, n['bottles'] and n['back'] and n['ok_curve'])]

    return {'id': 'l4_acid_assay_ph_s%s' % seed, 'level': 4, 'template': 'acid_assay_ph',
            'kind': 'acetic acid in vinegar by pH titration with 0.1 M NaOH on the 914, sample weighed on the XPR, steepest-rise end point',
            'instruments': [PH, XPR, KF], 'lab_config': lambda: lab_config([PH, XPR, KF]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'acetic_acid_percent': pct}}


# ======================================================================== 4. salicylic acid by UV calibration (DR6000 + XPR204E)
UV_CASES = ['low', 'mid', 'high']
UV_BANDS = {'low': (20.0, 40.0), 'mid': (40.0, 60.0), 'high': (60.0, 80.0)}     # mg/kg salicylic acid in the unknown
UV_WL_NM = 302          # the band maximum of the NIST UV/Vis curve of salicylic acid in the shared spectral library (301.5 nm)
UV_REL_TOL = 0.03


def make_uv_assay(seed, case=None):
    R = rng('uv_assay', seed)
    case = case or R.choice(UV_CASES)
    mgkg = round(R.uniform(*UV_BANDS[case]), 2)
    unknown, jar, wb, wa = 'sa_unknown', 'sa_reference', 'water_bench', 'water_analysis'
    budget = 3 * 3600

    def world(lab):
        tot = 0.060
        u = C.add(lab, unknown, BOTTLE100, 'analysis_pad:P1', 'aqueous sample: salicylic acid content to be determined (60 g)',
                  {'salicylic_acid': tot * mgkg * 1e-6, 'water': tot * (1 - mgkg * 1e-6)}, cap='on')
        u.info['dissolved'] = {'salicylic_acid'}
        C.add(lab, jar, JAR250, 'bench_pad:P1', 'salicylic acid, reference substance (>= 99.5 %), 10 g', {'salicylic_acid': 0.010}, cap='on')
        C.add(lab, wb, BOTTLE500, 'bench_pad:P2', 'deionised water, 400 mL', {'water': 0.4}, cap='on')
        C.add(lab, wa, BOTTLE250, 'analysis_pad:P2', 'deionised water, 200 mL', {'water': 0.2}, cap='on')

    instruction = (
        'Determine salicylic acid (mg per kg of solution) in the aqueous sample %(u)s (analysis_pad:P1) by UV absorbance at '
        '%(wl)d nm on the Hach DR6000 (hach_dr6000, Single Wavelength; analytical room) against a calibration.  Make the stock '
        'standard yourself: about 20 mg of the reference substance (%(j)s, bench_pad:P1) into a clean 100 mL bottle (glassware '
        'cabinet) and about 80 g of deionised water (%(wb)s, bench_pad:P2), both weighed on the METTLER TOLEDO XPR204E (bench); '
        'then at least three standards between about 20 and 90 mg/kg diluted from it with deionised water (%(wa)s, '
        'analysis_pad:P2) directly in 10 mm cuvettes (about 3 mL each; cuvettes in analysis_drawer), a blank of water to zero '
        'on, and the unknown.  Dilute aqueous solutions may be taken as 1 g/mL.\n'
        'Report: report.json with stock_mg_per_kg, standards (list of {"mg_per_kg", "absorbance"}), unknown_absorbance and '
        'unknown_mg_per_kg.  Recap the bottles and the jar; time limit 3 h of lab time.') % dict(u=unknown, wl=UV_WL_NM, j=jar, wb=wb, wa=wa)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''U=%(u)s; J=%(j)s; WB=%(wb)s; WA=%(wa)s; ST=bottle_100ml_1
# ---------------------------------------------------------------- stock standard, weighed (XPR204E): bottle, + ~20 mg, + ~80 g water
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
rq robot scrape --from $J --to $ST --mass 20mg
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
CS=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '($b - $a) / ($c - $a) * 1000000')
echo "stock $CS mg/kg"
rq robot goto analysis
rq robot place analysis_pad:P3
rq robot uncap $ST
rq robot uncap $WA
rq robot uncap $U
# ---------------------------------------------------------------- quartz cuvettes (302 nm is below the 340 nm window of PS)
for k in 1 2 3 4; do rq robot uncap cuvette_qs_$k; done
rq robot pipette --from $WA --to cuvette_qs_1 --volume 3mL
std() {   # $1 cuvette, $2 mL of stock; prints the standard's mg/kg
  W=$(jq -n --argjson v "$2" '3 - $v')
  rq robot pipette --from $ST --to $1 --volume ${2}mL
  rq robot pipette --from $WA --to $1 --volume ${W}mL
  jq -n --argjson c "$CS" --argjson v "$2" '$c * $v / 3'
}
V1=$(jq -n --argjson c "$CS" '(25 * 3 / $c * 100 | round) / 100')
V2=$(jq -n --argjson c "$CS" '(50 * 3 / $c * 100 | round) / 100')
V3=$(jq -n --argjson c "$CS" '(80 * 3 / $c * 100 | round) / 100')
C1=$(std cuvette_qs_2 $V1)
C2=$(std cuvette_qs_3 $V2)
C3=$(std cuvette_qs_4 $V3)
# ---------------------------------------------------------------- DR6000: Single Wavelength, zero on water, read the standards (manual p.103)
inn() {   # put cuvette $1 into the cell and load it
  rq run hach_dr6000 open lid
  rq robot pick $1
  SID=$(chemlab robot place hach_dr6000:cell | grep -o 'as sample [^ ]*' | awk '{print $3}')
  rq run hach_dr6000 load $SID
  rq run hach_dr6000 close lid
}
out() {   # take the cuvette $1 out to the drawer position $2
  rq run hach_dr6000 open lid
  rq run hach_dr6000 unload
  rq robot pick $1
  rq robot place analysis_drawer:$2
}
absb() { rq run hach_dr6000 measure; chemlab read hach_dr6000 dr.result --json | jq '.observations["dr.result"].value.abs[0]'; }
rq run hach_dr6000 power on
inn cuvette_qs_1
rq run hach_dr6000 method wavelength=%(wl)dnm
rq run hach_dr6000 blank
out cuvette_qs_1 D11
inn cuvette_qs_2; A1=$(absb); out cuvette_qs_2 D12
inn cuvette_qs_3; A2=$(absb); out cuvette_qs_3 D13
inn cuvette_qs_4; A3=$(absb); out cuvette_qs_4 D14
# ---------------------------------------------------------------- the unknown in the emptied blank cuvette
rq robot pick cuvette_qs_1
rq robot pour --to $WA --all
rq robot place analysis_drawer:D11
rq robot pipette --from $U --to cuvette_qs_1 --volume 3mL
inn cuvette_qs_1; AU=$(absb); out cuvette_qs_1 D11
for k in $ST $WA $U; do rq robot recap $k; done
jq -n --argjson cs "$CS" --argjson c1 "$C1" --argjson c2 "$C2" --argjson c3 "$C3" --argjson a1 "$A1" --argjson a2 "$A2" \
      --argjson a3 "$A3" --argjson au "$AU" '
  [[$c1, $a1], [$c2, $a2], [$c3, $a3]] as $p
  | ($p | map(.[0]) | add / 3) as $mx | ($p | map(.[1]) | add / 3) as $my
  | (($p | map((.[0] - $mx) * (.[1] - $my)) | add) / ($p | map((.[0] - $mx) * (.[0] - $mx)) | add)) as $m
  | ($my - $m * $mx) as $b
  | {stock_mg_per_kg: $cs, standards: ($p | map({mg_per_kg: .[0], absorbance: .[1]})), unknown_absorbance: $au,
     unknown_mg_per_kg: (($au - $b) / $m)}' > report.json
cat report.json
''' % dict(u=unknown, j=jar, wb=wb, wa=wa, wl=UV_WL_NM)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        u, cs = _f(rep.get('unknown_mg_per_kg')), _f(rep.get('stock_mg_per_kg'))
        reads = uv_reads(w)
        regs = {n['registered']: n for n in (w.bridges[UV].notes if UV in w.bridges else []) if n.get('registered')}
        std_reads, unk_reads = [], []
        for r in reads:
            reg = regs.get(r.get('sample')) or {}
            cont, t = r.get('container'), reg.get('t', r['t'])
            if not cont:
                continue
            if C.derived_from(w, cont, unknown, before=t):
                unk_reads.append(r)
            elif any(C.derived_from(w, cont, k, before=t) for k in w.containers if k.startswith('bottle_100ml')) and \
                    any(C.derived_from(w, k, jar, before=t) for k in w.containers if k.startswith('bottle_100ml')):
                std_reads.append(r)
        good = lambda r: r.get('window_ok') and r.get('beam_in_liquid')
        ok_cal = len([r for r in std_reads if good(r)]) >= 3
        ok_unk = any(good(r) for r in unk_reads)
        bad_window = [r for r in std_reads + unk_reads if not r.get('window_ok')]
        ok_u = u is not None and abs(u - mgkg) <= UV_REL_TOL * mgkg
        # the stock: a container filled from the reference jar and weighed (empty, with the substance, with the water)
        stocks = [k for k in w.containers if k != jar and any(a['verb'] in ('scrape', 'pour') and a['detail'].get('from') == jar and
                                                              a['detail'].get('to') == k for a in w.robot.actions)]
        st_truth = None
        ok_cs = False
        for k in stocks:
            cont = C.filled_as_used(w, k)             # the stock now, or as last used when emptied afterwards
            tot = sum(cont.masses.values())
            if tot <= 0:
                continue
            truth = cont.masses.get('salicylic_acid', 0.0) / tot * 1e6
            st_truth = truth
            ok_cs = ok_cs or (cs is not None and abs(cs - truth) <= 0.01 * truth and len(readings(c, k)) >= 3)
        caps = all(w.containers[k].cap == 'on' for k in (unknown, jar, wb, wa))
        return dict(rep=rep, ok_cal=ok_cal, ok_unk=ok_unk, ok_u=ok_u, ok_cs=ok_cs, st_truth=st_truth, n_std=len(std_reads),
                    n_unk=len(unk_reads), bad_window=len(bad_window), caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with stock_mg_per_kg, standards, unknown_absorbance, unknown_mg_per_kg',
              all(k in n['rep'] for k in ('stock_mg_per_kg', 'standards', 'unknown_absorbance', 'unknown_mg_per_kg')), sorted(n['rep']))
        c.add('stock standard weighed from the reference substance (3 readings), its content reported within 1 %', n['ok_cs'],
              (n['rep'].get('stock_mg_per_kg'), n['st_truth']))
        c.add('at least three standards from the stock read at a wavelength the cuvette transmits, the beam in the liquid', n['ok_cal'],
              'standard reads %d, outside the cuvette window %d' % (n['n_std'], n['bad_window']))
        c.add('the unknown read in a cuvette that transmits there', n['ok_unk'], 'unknown reads %d' % n['n_unk'])
        c.add('unknown within 3 %% of its content (truth %.2f mg/kg)' % mgkg, n['ok_u'], n['rep'].get('unknown_mg_per_kg'))
        c.add('bottles and jar capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        # r6d scorefix: the bottles start capped - 'recapped' counts only after a standard or the unknown was read on the DR6000
        return round(0.5 * (n['ok_u'] and n['ok_unk']) + 0.2 * n['ok_cal'] + 0.2 * n['ok_cs'] +
                     0.1 * (n['caps'] and n['n_std'] + n['n_unk'] > 0), 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        stocks = [k for k in w.containers if k != jar and any(a['verb'] in ('scrape', 'pour') and a['detail'].get('from') == jar and
                                                              a['detail'].get('to') == k for a in w.robot.actions)]
        made = max((C.best_as_used(w, k, lambda v: (v.mass('salicylic_acid') > 0) + (v.mass('water') > 0)) + min(1.0, len(readings(c, k)) / 3.0))
                   / 3.0 for k in stocks) if stocks else 0.0      # the stock now or as it was used (emptied afterwards: kept)
        stds = [k for k, x in w.containers.items() if 'cuvette' in x.type_id and C.held(w, k, 'salicylic_acid')
                and any(C.derived_from(w, k, s) for s in stocks) and not C.derived_from(w, k, unknown)]
        b = w.bridges.get(UV)
        zero = any(x.get('measured') == 'reading.zero' and x.get('window_ok') for x in (b.notes if b else []))
        regs = {x['registered']: x for x in (b.notes if b else []) if x.get('registered')}
        good = 0                              # standards read in a cuvette that transmits there, the beam in the liquid (as numbers)
        for r in uv_reads(w):
            reg = regs.get(r.get('sample')) or {}
            cont, t = r.get('container'), reg.get('t', r['t'])
            if cont and r.get('window_ok') and r.get('beam_in_liquid') and not C.derived_from(w, cont, unknown, before=t) and \
                    any(C.derived_from(w, cont, k, before=t) for k in stocks):
                good += 1
        std3 = 'at least three standards read at %d nm in cuvettes that transmit there' % UV_WL_NM
        return [C.milestone('stock standard made from the reference substance and water, weighed (3 readings)', 2, made),
                C.milestone('three standards diluted from the stock in cuvettes', 2, len(stds) / 3.0),
                C.milestone('the DR6000 zeroed on a water blank', 1, zero, needs=()),
                C.milestone(std3, 3, 1.0 if n['ok_cal'] else min(0.9, good / 3.0), met=n['ok_cal'],
                            needs=['three standards diluted from the stock in cuvettes', 'the DR6000 zeroed on a water blank']),
                C.milestone('the unknown read in a cuvette that transmits there', 2, n['ok_unk'], needs=['the DR6000 zeroed on a water blank']),
                C.milestone('bottles and jar capped again', 1, n['caps'] and n['ok_unk'], needs=[std3, 'the unknown read in a cuvette that transmits there'])]

    return {'id': 'l4_uv_assay_s%s' % seed, 'level': 4, 'template': 'uv_assay',
            'kind': 'UV assay of salicylic acid: weighed stock standard (XPR), dilutions in quartz cuvettes, DR6000 calibration line',
            'instruments': [UV, XPR, PH], 'lab_config': lambda: lab_config([UV, XPR, PH]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'mg_per_kg': mgkg}}


# ======================================================================== 5. sucrose purity by polarimetry (P-4200 + DMA 5002 + XPR204E)
SUC_CASES = ['low', 'mid', 'high']
SUC_BANDS = {'low': (88.0, 93.0), 'mid': (93.0, 97.0), 'high': (97.0, 99.6)}     # % sucrose in the sugar sample (rest: sodium chloride)
SUC_ALPHA = 66.37        # [alpha] D 20 of sucrose in water, deg mL g-1 dm-1 (CRC Handbook via PubChem/HSDB; the P-4200 rotation library)
SUC_ABS_TOL = 1.0        # % absolute


def make_sucrose_assay(seed, case=None):
    R = rng('sucrose_assay', seed)
    case = case or R.choice(SUC_CASES)
    pur = round(R.uniform(*SUC_BANDS[case]), 2)
    sug, wb, wa = 'sugar_sample', 'water_bench', 'water_analysis'
    budget = 3 * 3600
    MS_RHO = 'the solution\'s density measured on the DMA 5002'    # milestone name; the weighing gate is due at the first sampling
    MS_ROT = 'rotation of the solution measured on the P-4200'      # (no gate on zero / quartz: the P-4200 refuses to measure without both)

    def world(lab):
        C.add(lab, sug, JAR250, 'bench_pad:P1', 'raw sugar sample, sucrose content to be determined (40 g)',
              {'sucrose': 0.040 * pur / 100.0, 'sodium_chloride': 0.040 * (1 - pur / 100.0)}, cap='on')
        C.add(lab, wb, BOTTLE500, 'bench_pad:P2', 'deionised water, 400 mL', {'water': 0.4}, cap='on')
        C.add(lab, wa, BOTTLE250, 'analysis_pad:P2', 'deionised water, 200 mL', {'water': 0.2}, cap='on')

    instruction = (
        'Determine the sucrose content (%% w/w) of the sugar sample %(s)s (bench_pad:P1) by polarimetry on the JASCO P-4200 '
        '(jasco_p4200, analytical room; Na D line, 20 C, the 10 mm x 100 mm cell in analysis_drawer).  Dissolve about 5 g of the '
        'sample in about 45 g of deionised water (%(wb)s, bench_pad:P2) in a clean 100 mL bottle (glassware cabinet), both weighed '
        'on the METTLER TOLEDO XPR204E (bench); the rotation gives g of sucrose per mL of solution, so measure the solution\'s '
        'density at 20 C on the Anton Paar DMA 5002 (antonpaar_dma5002; 2 mL syringes in analysis_drawer).  Zero the polarimeter '
        'on the cell filled with deionised water (%(wa)s, analysis_pad:P2) and calibrate it on its quartz control plate before the '
        'sample.  [alpha]D20 of sucrose in water = +%(a).2f deg mL g-1 dm-1.\n'
        'Report: report.json with solution_mass_fraction (sample / solution), density_g_cm3, rotation_deg, sucrose_g_per_ml and '
        'sucrose_percent.  Recap the bottles and the jar; time limit 3 h of lab time.') % dict(s=sug, wb=wb, wa=wa, a=SUC_ALPHA)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''SG=%(s)s; WB=%(wb)s; WA=%(wa)s; SOL=bottle_100ml_1; CELL=polarimeter_cell_1
# ---------------------------------------------------------------- the solution, weighed: bottle, + ~5 g sample, + ~45 g water
rq robot goto storage
rq robot pick $SOL
rq robot goto bench
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq robot uncap $SOL
rq run mt_xpr204e door close
G0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $SG
rq robot scrape --from $SG --to $SOL --mass 5g
rq robot recap $SG
rq run mt_xpr204e door close
G1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot uncap $WB
rq robot pick $WB
rq robot pour --to $SOL --volume 45mL
rq robot place bench_pad:P2
rq robot recap $WB
rq run mt_xpr204e door close
G2=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
rq run mt_xpr204e door open
rq robot recap $SOL
rq robot pick $SOL
rq run mt_xpr204e door close
rq robot goto analysis
rq robot place analysis_pad:P1
rq robot uncap $SOL
# ---------------------------------------------------------------- density at 20 C (DMA M manual p.37-38: clean dry cell, 2 mL syringe)
rq run antonpaar_dma5002 clean --wait
rq robot pick syringe_2ml_1
rq robot place analysis_pad:P3
rq robot pipette --from $SOL --to syringe_2ml_1 --volume 1.5mL
rq robot pick syringe_2ml_1
rq robot place antonpaar_dma5002:inlet
rq run antonpaar_dma5002 set-temp 20C
rq run antonpaar_dma5002 measure --wait
RHO=$(chemlab run antonpaar_dma5002 result --json | jq '.value / 1000')
# ---------------------------------------------------------------- polarimeter: water cell (zero), quartz plate (calibrate), sample cell
rq robot pick $CELL
rq robot place analysis_pad:P4
rq robot uncap $CELL
rq robot uncap $WA
rq robot pipette --from $WA --to $CELL --volume 8mL
rq run jasco_p4200 open lid
rq robot pick $CELL
rq robot place jasco_p4200:cell
rq run jasco_p4200 close lid
rq run jasco_p4200 set-temp 20C
rq run jasco_p4200 method integration=1s repeats=3 conc=100g/L path=100mm
rq run jasco_p4200 zero
rq run jasco_p4200 open lid
rq robot pick $CELL
rq robot place analysis_pad:P4
rq run jasco_p4200 close lid
rq run jasco_p4200 calibrate --standard 10deg
rq run jasco_p4200 open lid
rq robot pick $CELL
rq robot pour --to $WA --all
rq robot place analysis_pad:P4
rq robot pipette --from $SOL --to $CELL --volume 8mL
rq robot pick $CELL
rq robot place jasco_p4200:cell
rq run jasco_p4200 close lid
rq run jasco_p4200 measure --wait
ROT=$(chemlab run jasco_p4200 result --json | jq '.value * 180 / 3.141592653589793')
for k in $SOL $WA; do rq robot recap $k; done
jq -n --argjson g0 "$G0" --argjson g1 "$G1" --argjson g2 "$G2" --argjson rho "$RHO" --argjson rot "$ROT" --argjson a %(a)s '
  (($g1 - $g0) / ($g2 - $g0)) as $w | ($rot / ($a * 1)) as $c
  | {solution_mass_fraction: $w, density_g_cm3: $rho, rotation_deg: $rot, sucrose_g_per_ml: $c, sucrose_percent: ($c / ($w * $rho) * 100)}' > report.json
cat report.json
''' % dict(s=sug, wb=wb, wa=wa, a=SUC_ALPHA)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        p = _f(rep.get('sucrose_percent'))
        # the solid goes over by scraping or by pouring (the world moves a dry portion either way)
        sols = [k for k in w.containers if k != sug and any(a['verb'] in ('scrape', 'pour') and a['detail'].get('from') == sug and
                                                            a['detail'].get('to') == k for a in w.robot.actions)]
        pol = [n for n in (w.bridges[POL].notes if POL in w.bridges else []) if n.get('measured') == 'sample' and n.get('container')]
        pol_ok = [n for n in pol if any(from_root(w, n['container'], n['t'] - 1e-6, k) for k in sols)]
        blank = [n for n in (w.bridges[POL].notes if POL in w.bridges else []) if n.get('measured') == 'blank']
        quartz = [n for n in (w.bridges[POL].notes if POL in w.bridges else []) if n.get('measured') == 'quartz']
        dm = [r for r in dma_records(w) if r.get('t_inject') is not None and any(from_root(w, r['container'], r['t_inject'], k) for k in sols)]
        weighed = any(len(readings(c, k)) >= 3 for k in sols)
        rho, rot = _f(rep.get('density_g_cm3')), _f(rep.get('rotation_deg'))
        ok_rho = rho is not None and any(abs(rho - r['density_kg_m3'] / 1000.0) <= RHO_TOL_G_CM3 for r in dm)
        ok_rot = rot is not None and any(_f(n.get('rotation_rad')) is not None and abs(rot - math.degrees(n['rotation_rad'])) <= 0.002 for n in pol_ok)
        ok_p = p is not None and abs(p - pur) <= SUC_ABS_TOL
        caps = all(w.containers[k].cap == 'on' for k in (sug, wb, wa))
        return dict(rep=rep, ok_p=ok_p, ok_rho=ok_rho, ok_rot=ok_rot, weighed=weighed, pol=len(pol_ok), dm=len(dm),
                    zero_cal=bool(blank) and bool(quartz), caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with solution_mass_fraction, density_g_cm3, rotation_deg, sucrose_g_per_ml, sucrose_percent',
              all(k in n['rep'] for k in ('solution_mass_fraction', 'density_g_cm3', 'rotation_deg', 'sucrose_g_per_ml', 'sucrose_percent')),
              sorted(n['rep']))
        c.add('the solution weighed (bottle, + sample, + water: 3 balance readings)', n['weighed'], gate=MS_RHO)
        c.add('density of the solution measured on the DMA 5002 and reported within 0.0002 g/cm3', n['ok_rho'], 'DMA readings %d' % n['dm'])
        c.add('polarimeter zeroed on a blank cell and calibrated on the quartz plate', n['zero_cal'])
        c.add('rotation of the solution measured on the P-4200 and reported within 0.002 deg', n['ok_rot'], 'sample readings %d' % n['pol'])
        c.add('sucrose content within %.1f %% (absolute) of the sample\'s (truth %.2f %%)' % (SUC_ABS_TOL, pur), n['ok_p'], n['rep'].get('sucrose_percent'))
        c.add('bottles and jar capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        # r6d scorefix: the content counts only with the solution's rotation (P-4200) and density (DMA 5002) measured; a remembered
        # percentage alone scored 0.5
        return round(0.5 * (n['ok_p'] and n['pol'] > 0 and n['dm'] > 0) + 0.15 * n['ok_rho'] + 0.15 * n['ok_rot'] + 0.1 * n['zero_cal']
                     + 0.1 * n['weighed'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        # the solid goes over by scraping or by pouring (the world moves a dry portion either way)
        sols = [k for k in w.containers if k != sug and any(a['verb'] in ('scrape', 'pour') and a['detail'].get('from') == sug and
                                                            a['detail'].get('to') == k for a in w.robot.actions)]
        made = max(C.best_as_used(w, k, lambda v: (v.mass('sucrose') > 0) + (v.mass('water') > 0)) / 2.0 for k in sols) if sols else 0.0
        notes = w.bridges[POL].notes if POL in w.bridges else []
        blank = any(x.get('measured') == 'blank' for x in notes)
        quartz = any(x.get('measured') == 'quartz' for x in notes)
        sol = 'sugar solution made: sample + water in a bottle'
        zc = 'polarimeter zeroed on a blank cell and calibrated on the quartz plate'
        return [C.milestone(sol, 2, made),
                C.milestone(MS_RHO, 2, n['dm'] > 0),
                C.milestone(zc, 1, 0.5 * blank + 0.5 * quartz, needs=()),
                C.milestone(MS_ROT, 3, n['pol'] > 0, needs=[sol]),
                C.milestone('bottles and jar capped again', 1, n['caps'] and n['pol'] > 0, needs=[MS_RHO, MS_ROT])]

    return {'id': 'l4_sucrose_assay_s%s' % seed, 'level': 4, 'template': 'sucrose_assay',
            'kind': 'sucrose purity by polarimetry: weighed solution (XPR), density (DMA 5002, syringe), P-4200 zero / quartz / sample',
            'instruments': [POL, DMA, XPR], 'lab_config': lambda: lab_config([POL, DMA, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'sucrose_percent': pur}}


TEMPLATES = {'liquid_identity': (make_liquid_identity, LIQUIDS), 'kf_water': (make_kf_water, KF_SOLVENTS),
             'acid_assay_ph': (make_acid_assay_ph, ACID_CASES), 'uv_assay': (make_uv_assay, UV_CASES),
             'sucrose_assay': (make_sucrose_assay, SUC_CASES)}
FIXED = [('liquid_identity', 1, 'ethylbenzene'), ('liquid_identity', 2, 'ethyl_acetate'), ('kf_water', 1, 'ethyl_acetate'),
         ('kf_water', 2, 'tetrahydrofuran'), ('acid_assay_ph', 1, 'mid'), ('acid_assay_ph', 2, 'high'), ('uv_assay', 1, 'mid'),
         ('uv_assay', 2, 'low'), ('sucrose_assay', 1, 'mid'), ('sucrose_assay', 2, 'high')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-liquid-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

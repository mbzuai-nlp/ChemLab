"""Level 4: particle and fibre making on the bridges of world/bridges_form.py - the Cytiva NanoAssemblr
Ignite (microfluidic nanoparticles), the Thermo Fisher Process 11 (twin-screw melt extrusion), the Glatt Mini-Glatt (fluid-bed
granulation) and the BUCHI Mini Spray Dryer S-300 - with the Anton Paar Litesizer DLS 701 and PSA 1190 and the METTLER
TOLEDO XPR204E balance.

Same format as l4_sampleprep.py: each template ``make_<name>(seed, case=None)`` builds one task with a seeded randomization;
``variants(n, seed)`` draws a training set (held-out templates excluded); ``TASKS`` is the fixed set (ids ``l4_<template>_<k>``).
The case is in the task world (what the stock jar holds), never in the id.  The checkers read the world's truth: the ledger and the
powder book of the handed-in containers (world/powder.py), the bridges' run records (the Ignite's runs with their flow conditions,
the Process 11 runs with their set points, the Mini-Glatt's collection record, the S-300 history, the Litesizer's and the PSA's
registrations and runs), the robot's actions (labtasks.common.derived_from), the events, the balance readings of the request log and
report.json.  ``score`` is 0 on a safety event, without a report or without the made product (a guess-only report scores 0).

Templates:
  np_size_target   (training) PLGA nanoparticles of a target z-average on the Ignite (new NxGen cartridge per run, the method's total
                   flow rate; the flow-rate ratio is the agent's to find) checked by DLS on the Litesizer (1:10 in water, 175 deg,
                   25 C).  Cases: PLGA 75:25 / 85:15 (size vs FRR, TFR: Roces et al., Drug Deliv. Transl. Res. 10 (2020) 582, Fig. 1);
                   the seed sets the target (from FRR 1.5-3 at 10/12/14 mL/min) and the stock concentration.
  hme_blend        (training) weigh a paracetamol / copovidone blend (10-30 %) on the XPR204E, extrude it on the Process 11 at one
                   barrel temperature inside the material's range, weigh the strand.  Cases: paracetamol (130-200 C, Pharmaceutics 16
                   (2024) 301) / placebo (neat Kollidon VA 64, 157-177 C, Gupta et al. 2014); the seed sets load, amount and target.
  granulate_size   (training) top-spray granulation in the Mini-Glatt to a target granule d50 (how much binder to spray is the
                   agent's decision; the display's mean diameter is uncalibrated), sized by dry laser diffraction (PSA 1190,
                   Fraunhofer), weighed.  Cases: microcrystalline cellulose (Avicel PH-102 type) / lactose (Granulac 140 type); the seed
                   sets the target (growth x1.5-2.3 / x1.4-1.9) and the batch.
  spray_dry_yield  (TEST-ONLY: BUCHI is a held-out maker, rl/data/splits.json) make a feed by weight, spray it all at the method's
                   inlet temperature, take the powder out when the glassware is cool, report the yield.  Cases: mannitol / lactose
                   (amorphous glass former, sticky above Tg + 20 K); the seed sets concentration, amount and inlet (120-180 C).

What the case and the seed change (in-process, no sandbox; the golds pass in the sandbox on seeds 11-15 and NoAct scores
0 on them; numbers in R5/progress/a3form.md):
  np_size_target   seed 12's gold (FRR 2.5) on seed 13 (175 nm at 14 mL/min): 149.5 nm, 0.49, fail; seed 14's gold
                   (FRR 2.5) on seed 11 (290 nm): 234 nm, 0.50, fail; the gold without the DLS part: 0.0.
  hme_blend        the placebo world run at the paracetamol temperature (150 C): the start is refused (COLD_MATERIAL), 0.0; seed
                   12's gold (10 % drug) on seed 13 (20 %): strand 10.0 % drug, 0.70, fail; the gold without the weighing of the
                   strand and the report: 0.0.
  granulate_size   seed 13's gold (growth x1.75) on seed 12 (MCC, 230 um): 193 um, 0.85, fail; seed 11's (x1.50) on seed 12: 164 um,
                   0.55, fail; the gold without the PSA part: 0.0.
  spray_dry_yield  seed 14's gold (inlet 180 C) on seed 11 (160 C): 0.80, fail; the gold without taking the product out: 0.0.
"""
import math
import random

from ..world import bridges_form as BF
from ..world import powder as W
from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, at_place, common_checks, readings, safe

GOLD_HEAD = GOLD_HEAD + r'''job() { chemlab "$@" --json | jq -r .job; }
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# gross mass (g) of what stands on the XPR204E pan (robot at the bench, door closed)
gross() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
'''
JAR250 = 'labware.nalgene_wm_hdpe_250ml'
BEAKER100 = 'labutopia.beaker_100ml'
NAMES = {'plga_75_25': 'PLGA 75:25 (poly(lactide-co-glycolide), lactide:glycolide 75:25)',
         'plga_85_15': 'PLGA 85:15 (poly(lactide-co-glycolide), lactide:glycolide 85:15)'}
HS20 = 'labware.agilent_hs_vial_20ml'
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
DLS = 'antonpaar_litesizerdls'
XPR = 'mt_xpr204e'


def rng(name, seed):
    return random.Random('l4:form:%s:%s' % (name, seed))


def _f(v):
    return C.num(v)


def liquid_ml(cont):
    liquid, _, _ = cont.phases()
    return sum(kg / (S.density(sid) or 1000.0) for sid, kg in liquid.items()) * 1e6


# ---------------------------------------------------------------- milestones: shared readers of the world's truth
ABOUT = 0.9      # an amount the instruction asks for as 'about X' (no checker threshold) counts as reached at 90 % of X


def moved_kg(world, frm, to, sid=None):
    """kg the robot moved from container frm into container to (of species sid, or all), from the transfer history."""
    out = 0.0
    for a in world.robot.actions:
        key = C.TRANSFER_VERBS.get(a['verb'])
        d = a['detail']
        if key is None or d.get('from') != frm or d.get('to') != to or not isinstance(d.get(key), dict):
            continue
        out += sum(kg for s, kg in d[key].items() if sid is None or s == sid)
    return out


def weighed_before_after(c, cid, t):
    """(a balance reading of cid alone on the pan before lab time t, one after t) - t None: (any reading, False)."""
    ts = [r['t'] for r in readings(c, cid) if r['gross_kg'] is not None]
    if t is None:
        return bool(ts), False
    return any(x < t for x in ts), any(x > t for x in ts)


def in_band(v, target, tol):
    """1 inside target +- tol (relative), falling linearly to 0 at twice the tolerance (the templates' size score)."""
    if v is None or not target:
        return 0.0
    dev = abs(v / target - 1.0)
    return 1.0 if dev <= tol else max(0.0, 1.0 - (dev - tol) / tol)


# ======================================================================== 1. np_size_target (NanoAssemblr Ignite + Litesizer DLS)
NP_INSTRUMENTS = [BF.IGNITE, DLS]
NP_CASES = ['plga_75_25', 'plga_85_15']
# flow-rate ratios (aqueous: organic) the seed picks the target from: where the cited size falls steeply with FRR at 10-14 mL/min
# (Roces 2020 Fig. 1b-c: 75:25 202 -> 137 nm and 85:15 335 -> 212 nm from FRR 1 to 3; flat above 3 for 75:25)
NP_FRR = {'plga_75_25': [1.5, 2.0, 2.5], 'plga_85_15': [1.5, 2.0, 2.5, 3.0]}
NP_TFR = [10.0, 12.0, 14.0]                   # mL/min (the study: 5-15 mL/min)
NP_TOL = 0.08                                 # +- 8 % of the target z-average (truth of the handed-in particles)
NP_NEED_ML = 3.0                              # mL of formulation in the handed-in tube
NP_WAVELENGTH_M = 658e-9                      # Litesizer DLS 701 laser (as labtasks.l4_size.sol_truth_z)
NP_ANGLE = 175.0                              # back scatter (the Litesizer's back-scatter angle)
WATER_ETA_25C_MPA_S = 0.8900                  # NIST SRD 69 / IAPWS 2008 at 25 C (the lab's solvent sheet, as l4_size)
WATER_ND = 1.333
NP_HAND_IN = ('prep_pad', 'P6')


def litesizer_z(p, angle_deg=NP_ANGLE, wavelength_m=NP_WAVELENGTH_M, n=WATER_ND):
    """The z-average (m) a correct Litesizer analysis gives for particles of PSD p: the intensity-weighted harmonic mean diameter with
    Rayleigh-Gans-Debye weights at the angle (bridges_form._rgd_z, the same weighting the NP model is calibrated with)."""
    q = 4.0 * math.pi * n * math.sin(math.radians(angle_deg) / 2.0) / wavelength_m
    return BF._rgd_z(p, q)


def ignite_runs(world):
    b = world.bridges.get(BF.IGNITE)
    return list(b.runs) if b else []


def dls_measurements(world, root, after=None):
    """Completed Litesizer runs on a world cuvette whose particles came from container root: [(run, registration note)]."""
    b = world.bridges.get(DLS)
    out = []
    for run in (b.runs if b else []):
        if run.get('phase') != 'succeeded' or not run.get('result') or not run.get('world') or not run.get('container'):
            continue
        reg = next((n for n in reversed(b.notes) if n.get('registered') and n.get('container') == run['container'] and n['t'] <= run['t']), None)
        if reg is None or not C.derived_from(world, run['container'], root, after=after, before=reg['t']):
            continue
        out.append((run, reg))
    return out


def make_np_size_target(seed, case=None):
    R = rng('np_size_target', seed)
    grade = case or R.choice(NP_CASES)
    frr_t = R.choice(NP_FRR[grade])
    tfr = R.choice(NP_TFR)
    conc = round(R.uniform(8.0, 12.0), 1)                  # mg/mL PLGA in acetonitrile (the study's range 7.5-12.5: no size effect)
    z_model, _, _ = BF.plga_z_average(grade, frr_t, tfr, conc)
    target = 5.0 * round(z_model * 1e9 / 5.0)              # nm
    stock = 'plga_%03d' % R.randint(100, 999)
    water = 'water_np'
    budget = 3 * 3600
    lo, hi = target * (1 - NP_TOL), target * (1 + NP_TOL)

    def world(lab):
        c = C.add(lab, stock, HS20, 'prep_pad:P1', '%s, %.1f mg/mL in acetonitrile (15 mL)' % (NAMES[grade], conc),
                  {'acetonitrile': 15e-6 * S.density('acetonitrile'), grade: 15e-6 * conc}, cap='on')
        c.info['dissolved'] = [grade]
        C.add(lab, water, BOTTLE100, 'prep_pad:P2', 'purified water (ASTM type I, 0.2 um filtered), 90 mL', {'water': 0.090}, cap='on')

    instruction = (
        'Make PLGA nanoparticles of a set size by nanoprecipitation on the Cytiva NanoAssemblr Ignite (cytiva_nanoassemblrignite, prep '
        'station): the polymer solution %(stock)s (%(name)s, %(conc).1f mg/mL in acetonitrile; capped vial on prep_pad P1) is the '
        'organic phase, purified water (%(water)s, prep_pad P2) the aqueous phase.  Use one new NxGen cartridge per run and the '
        'BD Luer-Lok syringes from the form_drawer (it holds 3 mL and 10 mL ones), 15 mL tubes from the glassware cabinet (storage) for the formulation and '
        'the waste; the lab\'s method runs at a total flow rate of %(tfr)g mL/min with 0.2 mL start waste and 0.05 mL end waste.  The '
        'flow-rate ratio (aqueous : organic, 1:1 to 5:1) is yours to choose.\n'
        'Goal: at least %(need)g mL of formulation whose z-average is %(target)d nm +- %(tolp)d %% as the Anton Paar Litesizer DLS 701 '
        '(antonpaar_litesizerdls, characterisation room; 6 min laser warm-up after switching on) measures it: about 1 mL of a 1:10 '
        'dilution in purified water in a disposable cuvette (characterization_drawer), back scatter (175 deg), 25 C; the lab\'s solvent '
        'sheet for water at 25 C: viscosity %(eta).4f mPa s, refractive index %(n).3f.  Measure the batch you hand in.\n'
        'Hand in: that formulation in its 15 mL tube, capped, at prep_pad %(pos)s.  Report: report.json with tube (its id), frr and '
        'tfr_ml_min (of the run that made it), z_average_nm and pdi (your DLS result of it).  Recap the stock; time limit %(h)d h of '
        'lab time.') % dict(stock=stock, name=NAMES[grade], conc=conc, water=water, tfr=tfr, need=NP_NEED_ML, target=target,
                            tolp=round(NP_TOL * 100), eta=WATER_ETA_25C_MPA_S, n=WATER_ND, pos=NP_HAND_IN[1], h=budget // 3600)

    vol_ml = 4.0
    org_ml = vol_ml / (1.0 + frr_t) + 0.6
    aq_ml = vol_ml * frr_t / (1.0 + frr_t) + 0.8
    gold = GOLD_HEAD + r'''S=%(stock)s; WB=%(water)s; I=cytiva_nanoassemblrignite; T=tube_15ml_1; X=tube_15ml_2
r robot goto prep
r call $I block.set --opened false
r robot pick nxgen_cartridge_1
r robot place $I:cartridge
r call $I block.set --opened true
r robot uncap $WB
r robot pick syringe_10ml_1
r robot place prep_pad:P3
r robot pipette --from $WB --to syringe_10ml_1 --volume %(aq).2fmL
r robot pick syringe_10ml_1
r robot place $I:syringe_C
r robot uncap $S
r robot pick syringe_10ml_2
r robot place prep_pad:P4
r robot pipette --from $S --to syringe_10ml_2 --volume %(org).2fmL
r robot recap $S
r robot pick syringe_10ml_2
r robot place $I:syringe_R
r call $I block.set --opened false
for t in $T $X; do
  r robot goto storage
  r robot pick $t
  r robot goto prep
  r robot place prep_pad:P5
  r robot uncap $t
  r robot pick $t
  if [ $t = $T ]; then r robot place $I:sample_tube; else r robot place $I:waste_tube; fi
done
r call $I lid.set --opened false
r call $I power.set --enabled true
r call $I method.configure --flow_m3_s %(flow)r --flow_ratio_c_r %(frr)g --volume_m3 %(vol)r --dilution_ratio 0 --start_waste_equiv_m3 2e-7 --end_waste_equiv_m3 5e-8
r call $I acquisition.start
r wait 120
r run $I status
r call $I lid.set --opened true
r call $I block.set --opened true
r robot pick $T
r robot place prep_pad:%(pos)s
# ---------------------------------------------------------------- DLS: 1:10 in water, back scatter, 25 C
r robot goto characterization
r run antonpaar_litesizerdls power on
r robot pick cuvette_dls_1
r robot place characterization_pad:P1
r robot goto prep
r robot pick $WB
r robot goto characterization
r robot place characterization_pad:P2
r robot pipette --from $WB --to cuvette_dls_1 --volume 0.9mL
r robot recap $WB
r robot goto prep
r robot pick $T
r robot goto characterization
r robot place characterization_pad:P3
r robot pipette --from $T --to cuvette_dls_1 --volume 0.1mL
r robot recap $T
r robot pick $T
r robot goto prep
r robot place prep_pad:%(pos)s
r robot goto characterization
r wait 360
r run antonpaar_litesizerdls unload
r robot pick cuvette_dls_1
r robot place antonpaar_litesizerdls:cell
r run antonpaar_litesizerdls load
r run antonpaar_litesizerdls method mode=dls temp=25C angle=175deg viscosity=%(eta).4fmPa*s ri=%(n).3f equilibration=120s
r wait $(job run antonpaar_litesizerdls start) --max 30min
chemlab call antonpaar_litesizerdls process.measure --json > dls.json
jq --arg t "$T" '{tube: $t, frr: %(frr)g, tfr_ml_min: %(tfr)g, z_average_nm: (.result.dls.z_average_m * 1e9), pdi: .result.dls.pdi}' dls.json > report.json
cat report.json
''' % dict(stock=stock, water=water, aq=aq_ml, org=org_ml, flow=tfr * 1e-6 / 60.0, frr=frr_t, vol=vol_ml * 1e-6, tfr=tfr,
           pos=NP_HAND_IN[1], eta=WATER_ETA_25C_MPA_S, n=WATER_ND)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        tid = rep.get('tube') if isinstance(rep.get('tube'), str) else None
        t = w.containers.get(tid) if tid else None
        if t is not None and t.type_id != 'labware.falcon_tube_15ml':
            t = None
        p = W.get(t, grade) if t is not None and t.mass(grade) > 0 else None
        z_true = litesizer_z(p) * 1e9 if p else None
        vol = liquid_ml(t) if t is not None else 0.0
        runs = [r for r in ignite_runs(w) if t is not None and r.get('sample_tube') == t.id and r.get('nanoparticles')]
        frr_r, tfr_r = _f(rep.get('frr')), _f(rep.get('tfr_ml_min'))
        ok_cond = any(frr_r is not None and tfr_r is not None and abs(frr_r - r['conditions']['frr']) <= 0.02 * r['conditions']['frr'] + 1e-9
                      and abs(tfr_r - r['conditions']['tfr_ml_min']) <= 0.02 * r['conditions']['tfr_ml_min'] for r in runs)
        ok_tfr = bool(runs) and all(abs(r['conditions']['tfr_ml_min'] - tfr) <= 0.02 * tfr for r in runs)
        last_fill = max((r['t'] for r in runs), default=None)
        meas, good = [], []
        if t is not None and last_fill is not None:
            for run, reg in dls_measurements(w, t.id, after=last_fill):
                m = run['method']
                T_run = (_f(m.get('temperature_k')) or 0.0) - 273.15
                entry_ok = (abs(T_run - 25.0) <= 0.3 and abs((_f(m.get('entered_viscosity_pa_s')) or 0.0) / (WATER_ETA_25C_MPA_S * 1e-3) - 1) <= 0.02
                            and abs((_f(m.get('entered_refractive_index')) or 0.0) - WATER_ND) <= 0.005 and m.get('mode') == 'dls'
                            and abs((_f(m.get('angle_deg')) or 0.0) - NP_ANGLE) <= 1.0)
                meas.append(dict(z=run['result']['z_average_m'] * 1e9, pdi=run['result']['pdi'], entry_ok=entry_ok, cuvette=run['container'],
                                 water_share=reg.get('dispersant_share')))
                if entry_ok:
                    good.append(meas[-1])
        z_rep = _f(rep.get('z_average_nm'))
        ok_rep = z_rep is not None and any(abs(z_rep - m['z']) <= 0.01 * m['z'] for m in good)
        st = w.containers.get(stock)
        return dict(rep=rep, tid=tid, t=t, z_true=z_true, vol=vol, runs=runs, ok_cond=ok_cond, ok_tfr=ok_tfr, meas=meas, good=good,
                    ok_rep=ok_rep, in_band=z_true is not None and lo <= z_true <= hi,
                    placed=t is not None and at_place(w, t.id, NP_HAND_IN[0], NP_HAND_IN[1], capped=True),
                    capped=st is not None and st.cap == 'on')

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with tube, frr, tfr_ml_min, z_average_nm, pdi', all(k in rep for k in ('tube', 'frr', 'tfr_ml_min', 'z_average_nm', 'pdi')),
              sorted(rep))
        c.add('the reported tube holds Ignite-made PLGA nanoparticles and stands capped at %s %s' % NP_HAND_IN,
              n['placed'] and bool(n['runs']), (n['tid'], n['t'].where() if n['t'] is not None else None))
        c.add('at least %g mL of formulation in it (ledger)' % NP_NEED_ML, n['vol'] >= NP_NEED_ML - 1e-6, '%.2f mL' % n['vol'])
        c.add('its nanoparticles have a z-average of %d nm +- %d %% (truth: back scatter, the world PSD)' % (target, round(NP_TOL * 100)),
              n['in_band'], None if n['z_true'] is None else '%.1f nm' % n['z_true'])
        c.add('it was made at the method\'s total flow rate (%g mL/min); reported frr / tfr_ml_min are that run\'s' % tfr,
              n['ok_tfr'] and n['ok_cond'], [(round(r['conditions']['frr'], 3), round(r['conditions']['tfr_ml_min'], 3)) for r in n['runs']])
        c.add('a Litesizer run (175 deg, 25 C, the water sheet values) on a dilution of that tube, made after its last fill', bool(n['good']),
              [(round(m['z'], 1), m['entry_ok']) for m in n['meas']][-3:])
        c.add('z_average_nm is that run\'s result (1 %)', n['ok_rep'], (rep.get('z_average_nm'), [round(m['z'], 1) for m in n['good']][-3:]))
        c.add('the stock vial is capped again', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['good'] or n['z_true'] is None:
            return 0.0                                                     # guess-only report = 0
        dev = abs(n['z_true'] / target - 1.0)
        size = 1.0 if dev <= NP_TOL else max(0.0, 1.0 - (dev - NP_TOL) / NP_TOL)
        return round(0.5 * size + 0.2 * n['ok_rep'] + 0.1 * (n['ok_tfr'] and n['ok_cond']) + 0.1 * (n['vol'] >= NP_NEED_ML - 1e-6)
                     + 0.1 * n['placed'], 4)

    def milestones(c):
        w = c.lab.backend.world
        runs = [r for r in ignite_runs(w) if r.get('nanoparticles') and r.get('sample_tube')]
        made = [r['sample_tube'] for r in runs if w.containers.get(r['sample_tube']) is not None
                and w.containers[r['sample_tube']].mass(grade) > 0]
        hand = w.occupant({'place': NP_HAND_IN[0], 'position': NP_HAND_IN[1]})
        tid = hand.id if hand is not None and hand.id in made else (made[-1] if made else None)
        t = w.containers.get(tid) if tid else None
        z = litesizer_z(W.get(t, grade)) * 1e9 if t is not None else None
        vol = liquid_ml(t) if t is not None else 0.0
        placed = t is not None and at_place(w, t.id, NP_HAND_IN[0], NP_HAND_IN[1], capped=True)
        mine = [r for r in runs if r['sample_tube'] == tid]
        ok_tfr = bool(mine) and all(abs(r['conditions']['tfr_ml_min'] - tfr) <= 0.02 * tfr for r in mine)
        last = max((r['t'] for r in mine), default=None)
        good = [run for run, reg in dls_measurements(w, tid, after=last)] if tid and last is not None else []
        good = [run for run in good if abs(((_f(run['method'].get('temperature_k')) or 0.0) - 273.15) - 25.0) <= 0.3
                and abs((_f(run['method'].get('angle_deg')) or 0.0) - NP_ANGLE) <= 1.0 and run['method'].get('mode') == 'dls']
        syr = [k for k in w.containers if k.startswith('syringe_')]
        phases = 0.5 * any(C.derived_from(w, k, stock) for k in syr) + 0.5 * any(C.derived_from(w, k, water) for k in syr)
        st = w.containers.get(stock)
        m_made = 'PLGA nanoparticles made on the Ignite at the method\'s total flow rate (%g mL/min)' % tfr
        return [C.milestone('the organic and the aqueous phase drawn into the Ignite syringes', 1, phases),
                C.milestone(m_made, 3, bool(mine) and ok_tfr),
                C.milestone('the formulation\'s z-average %d nm +- %d %% (truth)' % (target, round(NP_TOL * 100)), 3, in_band(z, target, NP_TOL),
                            met=z is not None and lo <= z <= hi),
                C.milestone('at least %g mL of it handed in capped at %s %s' % (NP_NEED_ML, NP_HAND_IN[0], NP_HAND_IN[1]), 1,
                            min(1.0, vol / NP_NEED_ML) * placed, met=placed and vol >= NP_NEED_ML - 1e-6, needs=[m_made]),
                C.milestone('a Litesizer DLS run (175 deg, 25 C) on a dilution of it', 2, bool(good), needs=[m_made]),
                C.milestone('the stock vial capped again', 1, st is not None and st.cap == 'on' and bool(mine), needs=[m_made])]

    return {'id': 'l4_np_size_target_s%s' % seed, 'level': 4, 'template': 'np_size_target',
            'kind': 'PLGA nanoparticles of a target size on the NanoAssemblr Ignite (flow-rate ratio to find), checked by DLS on the Litesizer',
            'instruments': NP_INSTRUMENTS, 'lab_config': lambda: C.world_config(NP_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': grade, 'target_nm': target, 'tfr_ml_min': tfr, 'conc_mg_ml': conc, 'gold_frr': frr_t,
                        'ids': {'stock': stock}}}


# ======================================================================== 2. hme_blend (Process 11 + XPR204E)
HME_INSTRUMENTS = [BF.EXTRUDER, XPR]
HME_CASES = ['paracetamol', 'placebo']
# the material sheets the instruction gives (the extruder library records behind world/bridges_form.EXTRUDE_RECORDS)
HME_SHEET = {
    'placebo': ('Kollidon VA 64 (copovidone): Tg 105 C; extrudable on a Process 11 at 157-177 C (complex viscosity 10 000 to 1 000 Pa s; '
                'Gupta et al., J. Excipients Food Chem. 5 (2014) 32, Table 1); thermal degradation from 270 C (TGA, Table 2)'),
    'paracetamol': ('paracetamol in copovidone (Plasdone S-630), 10-30 % drug: melt viscosity measured from 130 to 200 C, 534 Pa s at 160 C '
                    'for 20 % drug (Pharmaceutics 16 (2024) 301, Table A3); the lab extrudes these blends within 130-200 C'),
}
HME_WINDOW_K = {'placebo': (430.15, 450.15), 'paracetamol': (403.15, 473.15)}     # the records' extrudable range / valid range
HME_GOLD_K = {'placebo': 438.15, 'paracetamol': 423.15}
HME_LOADS = [0.10, 0.15, 0.20, 0.25, 0.30]
HME_FRACTION_TOL = 0.015                       # drug mass fraction of the strand vs the target (absolute)
HME_RPM, HME_FEED_KG_H, HME_DIE_MM, HME_DIE_LEN_MM = 100.0, 0.3, 2.0, 5.0
HME_HAND_IN = ('prep_pad', 'P6')

HME_WEIGH_DRUG = r'''# ---------------------------------------------------------------- the blend on the XPR204E: drug first, then copovidone in steps
r robot pick $A
r robot goto bench
r robot place bench_pad:P2
r robot goto prep
r robot pick $J
r robot goto bench
r robot place bench_pad:P1
r robot goto prep
r robot pick $B
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
G0=$(gross)
r run mt_xpr204e door open
r robot uncap $A
r robot scrape --from $A --to $B --mass %(api_g).3fg
r robot recap $A
r run mt_xpr204e door close
G1=$(gross)
GA=$(jq -n --argjson a $G0 --argjson b $G1 '$b - $a')
NEED=$(jq -n --argjson ga $GA '$ga * (1 - %(x)r) / %(x)r')
r run mt_xpr204e door open
r robot uncap $J
G=$G1
for k in 1 2 3 4 5 6 7 8; do
  REST=$(jq -n --argjson n $NEED --argjson g $G --argjson g1 $G1 '$n - ($g - $g1)')
  if [ "$(jq -n --argjson r $REST --argjson n $NEED '$r < 0.004 * $n')" = true ]; then break; fi
  r robot scrape --from $J --to $B --mass "$(jq -n --argjson r $REST '$r * 0.8 * 1000 | round / 1000')g"
  r run mt_xpr204e door close
  G=$(gross)
  r run mt_xpr204e door open
done
r robot recap $J
'''
HME_WEIGH_PLACEBO = r'''# ---------------------------------------------------------------- the copovidone on the XPR204E
r robot pick $J
r robot goto bench
r robot place bench_pad:P1
r robot goto prep
r robot pick $B
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
G0=$(gross)
GA=0
r run mt_xpr204e door open
r robot uncap $J
G=$G0
for k in 1 2 3 4 5 6 7 8; do
  REST=$(jq -n --argjson g $G --argjson g0 $G0 '%(tot)r - ($g - $g0)')
  if [ "$(jq -n --argjson r $REST '$r < 0.004 * %(tot)r')" = true ]; then break; fi
  r robot scrape --from $J --to $B --mass "$(jq -n --argjson r $REST '$r * 0.8 * 1000 | round / 1000')g"
  r run mt_xpr204e door close
  G=$(gross)
  r run mt_xpr204e door open
done
r robot recap $J
'''
HME_RUN = r'''r robot pick $B
r run mt_xpr204e door close
BLEND=$(jq -n --argjson g $G --argjson g0 $G0 '$g - $g0')
FRAC=$(jq -n --argjson ga $GA --argjson b $BLEND '$ga / $b')
echo "blend $BLEND g, drug fraction $FRAC"
r robot place bench_pad:P3
# ---------------------------------------------------------------- the empty beaker on the balance
r robot goto prep
r robot pick $K
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
K0=$(gross)
r run mt_xpr204e door open
r robot pick $K
r run mt_xpr204e door close
# ---------------------------------------------------------------- the extruder: heat, the blend into the hopper, the beaker under the die
r robot goto prep
r robot place $I:receiver
r call $I power.set --enabled true
%(zones)s
r call $I die.set_temperature --temperature_k %(T)r
r call $I thermal.set_enabled --enabled true
r robot goto bench
r robot pick $B
r robot goto prep
r robot pour --to process11_feed_hopper --all
r robot place prep_pad:P3
r wait 900
r call $I method.configure --duration_s 1800 --speed_rad_s %(omega)r --feed_kg_s %(feed)r --die_radius_m %(rd)r --die_length_m %(ld)r --mixing_factor 1
r call $I drive.set_speed --speed_rad_s %(omega)r
r call $I drive.set_enabled --enabled true
r call $I acquisition.start
for k in $(seq 1 40); do
  r wait 60
  F=$(chemlab call $I extrusion.measure --json | jq '.result.flow_kg_s')
  if [ $k -gt 4 ] && [ "$(jq -n --argjson f $F '$f < 1e-7')" = true ]; then break; fi
done
r call $I drive.set_enabled --enabled false
r call $I thermal.set_enabled --enabled false
r wait 300
# ---------------------------------------------------------------- the strand on the balance, hand-in
r robot pick $K
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
K1=$(gross)
r run mt_xpr204e door open
r robot pick $K
r run mt_xpr204e door close
r robot goto prep
r robot place prep_pad:%(pos)s
jq -n --argjson b $BLEND --argjson f $FRAC --argjson k0 $K0 --argjson k1 $K1 \
  '{blend_g: $b, drug_fraction: $f, strand_g: ($k1 - $k0), barrel_c: %(Tc)r, yield_pct: (($k1 - $k0) / $b * 100)}' > report.json
cat report.json
'''


def hme_runs(world):
    b = world.bridges.get(BF.EXTRUDER)
    return list(b.runs) if b else []


def make_hme_blend(seed, case=None):
    R = rng('hme_blend', seed)
    case = case or R.choice(HME_CASES)
    x = R.choice(HME_LOADS) if case == 'paracetamol' else 0.0
    blend_g = float(R.choice([20, 22, 24, 25]))
    need_g = float(R.choice([12, 14, 15, 16]))
    lo, hi = HME_WINDOW_K[case]
    cop, api, blend, strand = 'copovidone_jar', 'paracetamol_jar', 'blend_jar', 'strand_beaker'
    budget = 3 * 3600
    ms_ext = 'at least %g g of strand extruded into %s' % (need_g, strand)      # milestone the temperature-window gate is due at

    def world(lab):
        C.add(lab, cop, JAR250, 'prep_pad:P1', 'Kollidon VA 64 (copovidone), 100 g', {'copovidone': 0.100}, cap='on')
        if case == 'paracetamol':
            C.add(lab, api, JAR250, 'prep_pad:P2', 'paracetamol (Ph. Eur.), powder, 50 g', {'paracetamol': 0.050}, cap='on')
        C.add(lab, blend, JAR250, 'prep_pad:P3', 'clean, empty 250 mL jar', {}, cap='off')
        C.add(lab, strand, BEAKER100, 'prep_pad:P4', 'clean, empty 100 mL beaker', {})

    if case == 'paracetamol':
        what = ('a %(pct)d %% (w/w) paracetamol blend in copovidone: weigh about %(tot)g g of it on the METTLER TOLEDO XPR204E (bench) '
                'into the empty jar %(blend)s (prep_pad P3) from %(api)s (P2) and %(cop)s (P1) - the drug share of what you feed must be '
                '%(pct)d %% +- %(tolp).1f %%') % dict(pct=round(x * 100), tot=blend_g, blend=blend, api=api, cop=cop, tolp=HME_FRACTION_TOL * 100)
    else:
        what = ('a placebo strand of neat copovidone: weigh about %(tot)g g of %(cop)s (P1) on the METTLER TOLEDO XPR204E (bench) into '
                'the empty jar %(blend)s (prep_pad P3)') % dict(tot=blend_g, cop=cop, blend=blend)
    instruction = (
        'Hot-melt extrusion on the Thermo Fisher Process 11 twin-screw extruder (thermo_process11, prep station): %(what)s, feed it all '
        'into the feeder hopper (process11_feed_hopper) and extrude it through the 2 mm die into the beaker %(strand)s (prep_pad P4) '
        'standing under the die (thermo_process11:receiver).  The lab\'s method: screws %(rpm)g rpm, feed rate %(feed)g kg/h, die %(die)g '
        'mm diameter and %(dl)g mm long; all seven barrel zones and the die at one temperature that you choose within the material\'s '
        'extrudable range (material sheet: %(sheet)s).  Weigh the beaker empty before and with the strand after (XPR204E).\n'
        'Goal: at least %(need)g g of strand in %(strand)s, handed in at prep_pad %(pos)s.  Report: report.json with blend_g (what you '
        'fed, from your weighings), drug_fraction (paracetamol mass fraction of the blend from your weighings; 0 for a placebo), '
        'strand_g (from your weighings), barrel_c (the temperature you ran) and yield_pct (strand / blend).  Recap the stock jars; '
        'time limit %(h)d h of lab time.') % dict(what=what, strand=strand, rpm=HME_RPM, feed=HME_FEED_KG_H, die=HME_DIE_MM,
                                                   dl=HME_DIE_LEN_MM, sheet=HME_SHEET[case], need=need_g, pos=HME_HAND_IN[1],
                                                   h=budget // 3600)

    T = HME_GOLD_K[case]
    zones = '\n'.join('r call thermo_process11 thermal.set_zone --zone %d --temperature_k %r' % (z, T) for z in range(7))
    weigh = (HME_WEIGH_DRUG % dict(api_g=blend_g * x, x=x)) if case == 'paracetamol' else (HME_WEIGH_PLACEBO % dict(tot=blend_g))
    gold = (GOLD_HEAD + 'J=%s; A=%s; B=%s; K=%s; I=thermo_process11\nr robot goto prep\n' % (cop, api, blend, strand) + weigh
            + HME_RUN % dict(zones=zones, T=T, Tc=round(T - 273.15, 2), omega=HME_RPM * 2 * math.pi / 60.0, feed=HME_FEED_KG_H / 3600.0,
                             rd=HME_DIE_MM / 2000.0, ld=HME_DIE_LEN_MM / 1000.0, pos=HME_HAND_IN[1]))

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        k = w.containers.get(strand)
        made = {}
        if k is not None:
            for sid, kg in k.phases()[1].items():
                p = W.get(k, sid)
                if p.get('form') == 'fibre' and 'extruded' in str(p.get('origin')):
                    made[sid] = kg
        tot = sum(made.values())
        frac = made.get('paracetamol', 0.0) / tot if tot > 0 else None
        runs = [r for r in hme_runs(w) if r.get('receiver') == strand and r.get('extruded_kg')]
        win = bool(runs) and all(all(lo - 1.0 <= t <= hi + 1.0 for t in (list(r['targets_k']) + [r.get('die_target_k') or 0.0]))
                                 for r in runs)
        rds = readings(c, strand)
        net = [r2['gross_kg'] - r1['gross_kg'] for i, r1 in enumerate(rds) for r2 in rds[i + 1:]
               if r1['gross_kg'] is not None and r2['gross_kg'] is not None]
        sg = _f(rep.get('strand_g'))
        ok_w = (sg is not None and tot > 0 and abs(sg / 1e3 - tot) <= 0.01 * tot + 2e-5
                and any(abs(sg / 1e3 - v) <= 2e-5 + 0.002 * abs(v) for v in net))
        fr = _f(rep.get('drug_fraction'))
        ok_frac = frac is not None and abs(frac - x) <= HME_FRACTION_TOL + 1e-9
        ok_rep_frac = fr is not None and frac is not None and abs(fr - frac) <= 0.005
        bc = _f(rep.get('barrel_c'))
        ok_bc = bc is not None and bool(runs) and any(all(abs(t - (bc + 273.15)) <= 1.0 for t in r['targets_k']) for r in runs)
        stocks = [w.containers.get(s_) for s_ in ((cop, api) if case == 'paracetamol' else (cop,))]
        return dict(rep=rep, k=k, tot=tot, frac=frac, runs=runs, win=win, ok_w=ok_w, ok_frac=ok_frac, ok_rep_frac=ok_rep_frac, ok_bc=ok_bc,
                    net=net, placed=k is not None and at_place(w, strand, HME_HAND_IN[0], HME_HAND_IN[1], capped=False),
                    capped=all(s_ is not None and s_.cap == 'on' for s_ in stocks))

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with blend_g, drug_fraction, strand_g, barrel_c, yield_pct',
              all(k_ in rep for k_ in ('blend_g', 'drug_fraction', 'strand_g', 'barrel_c', 'yield_pct')), sorted(rep))
        c.add('at least %g g of extruded strand in %s at %s %s' % (need_g, strand, HME_HAND_IN[0], HME_HAND_IN[1]),
              n['tot'] >= need_g * 1e-3 - 1e-9 and n['placed'], '%.2f g' % (n['tot'] * 1e3))
        c.add('the strand holds %.0f %% paracetamol (+- %.1f %%; ledger)' % (x * 100, HME_FRACTION_TOL * 100), n['ok_frac'],
              None if n['frac'] is None else '%.2f %%' % (n['frac'] * 100))
        c.add('every run that extruded into it had all barrel zones and the die within %.0f-%.0f C' % (lo - 273.15, hi - 273.15), n['win'],
              [([round(t - 273.15, 1) for t in r['targets_k']], r.get('die_target_k')) for r in n['runs']][-2:],
              gate=ms_ext)                                                 # the material's window the instruction prescribes
        c.add('strand_g from a weighing of the beaker empty and filled (XPR204E) and = the ledger (1 %)', n['ok_w'],
              (rep.get('strand_g'), round(n['tot'] * 1e3, 3), [round(v * 1e3, 3) for v in n['net']][-3:]))
        c.add('drug_fraction reported = the strand\'s (0.5 %) and barrel_c = the run\'s set point', n['ok_rep_frac'] and n['ok_bc'],
              (rep.get('drug_fraction'), n['frac'], rep.get('barrel_c')))
        c.add('the stock jars are capped again', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['tot'] <= 0:
            return 0.0
        return round(0.3 * n['ok_frac'] + 0.25 * min(1.0, n['tot'] / (need_g * 1e-3)) + 0.2 * n['win'] + 0.15 * n['ok_w']
                     + 0.1 * (n['ok_rep_frac'] and n['ok_bc']), 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        drug = moved_kg(w, api, blend) - moved_kg(w, blend, api) if case == 'paracetamol' else 0.0
        cop_in = moved_kg(w, cop, blend) - moved_kg(w, blend, cop)
        tot_in = max(0.0, drug + cop_in)
        frac = drug / tot_in if tot_in > 0 else None
        dev = abs(frac - x) if frac is not None else None
        v_frac = 0.0 if dev is None else (1.0 if dev <= HME_FRACTION_TOL else max(0.0, 1.0 - (dev - HME_FRACTION_TOL) / max(x, 0.1)))
        fed = moved_kg(w, blend, 'process11_feed_hopper')
        k = w.containers.get(strand)
        made = [r for r in n['runs']]
        t_first = min((r['t'] for r in made), default=None)
        empty_rd, _ = weighed_before_after(c, strand, t_first)
        _, full_rd = weighed_before_after(c, strand, max((r['t'] for r in made), default=None)) if made else (False, False)
        m_blend, m_ext = ('the blend weighed into %s on the XPR204E (about %g g, %d %% drug +- %.1f)' % (blend, blend_g, round(x * 100),
                                                                                                        HME_FRACTION_TOL * 100),
                          ms_ext)
        return [C.milestone(m_blend, 2, min(1.0, tot_in * 1e3 / (ABOUT * blend_g)) * v_frac,
                            met=tot_in * 1e3 >= ABOUT * blend_g and dev is not None and dev <= HME_FRACTION_TOL),
                C.milestone('the empty beaker weighed on the XPR204E', 1, empty_rd, needs=()),
                C.milestone('the blend fed into the extruder\'s hopper', 1, fed * 1e3 / (ABOUT * blend_g), met=fed * 1e3 >= ABOUT * blend_g,
                            needs=[m_blend]),
                C.milestone(m_ext, 3, min(1.0, n['tot'] / (need_g * 1e-3)), met=n['tot'] >= need_g * 1e-3 - 1e-9),
                C.milestone('the strand holds %.0f %% paracetamol (+- %.1f %%)' % (x * 100, HME_FRACTION_TOL * 100), 1, n['ok_frac']),
                C.milestone('the strand weighed in the beaker and handed in at %s %s' % HME_HAND_IN, 1, 0.5 * full_rd + 0.5 * n['placed'],
                            needs=[m_ext, 'the empty beaker weighed on the XPR204E'])]

    return {'id': 'l4_hme_blend_s%s' % seed, 'level': 4, 'template': 'hme_blend',
            'kind': 'hot-melt extrusion of a weighed paracetamol / copovidone blend (or a placebo) on the Process 11 within the material\'s window',
            'instruments': HME_INSTRUMENTS, 'lab_config': lambda: C.world_config(HME_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'drug_fraction': x, 'blend_g': blend_g, 'need_g': need_g, 'gold_barrel_k': T, 'ids': {}}}


# ======================================================================== 3. spray_dry_yield (Mini Spray Dryer S-300 + XPR204E; held-out maker BUCHI)
SD_INSTRUMENTS = [BF.SPRAY, XPR]
SD_CASES = ['mannitol', 'lactose_monohydrate']
SD_NAMES = {'mannitol': 'D-mannitol', 'lactose_monohydrate': 'lactose monohydrate'}
SD_INLET_C = [120, 140, 160, 180]              # the seeded inlet temperature of the lab's method
SD_PUMP_ML_MIN = 5.0
SD_HAND_IN = ('prep_pad', 'P6')
SD_VIAL = 'labware.agilent_hs_vial_20ml'

SD_GOLD = r'''S=%(solid)s; WB=%(water)s; F=%(feed)s; V=%(vial)s; I=buchi_minispray
# ---------------------------------------------------------------- the feed by weight on the XPR204E: solid, then water
r robot goto prep
r robot pick $S
r robot goto bench
r robot place bench_pad:P1
r robot goto prep
r robot pick $WB
r robot goto bench
r robot place bench_pad:P2
r robot goto prep
r robot pick $F
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
G0=$(gross)
r run mt_xpr204e door open
r robot uncap $S
r robot scrape --from $S --to $F --mass %(solid_g).2fg
r robot recap $S
r run mt_xpr204e door close
G1=$(gross)
SOL=$(jq -n --argjson a $G0 --argjson b $G1 '$b - $a')
WATER=$(jq -n --argjson s $SOL '$s * (1 - %(w)r) / %(w)r')
r run mt_xpr204e door open
r robot uncap $WB
r robot pick $WB
r robot pour --to $F --volume "$(jq -n --argjson x $WATER '$x * 1000 | round / 1000')mL"
r robot place bench_pad:P2
r robot recap $WB
r run mt_xpr204e door close
G2=$(gross)
FEED=$(jq -n --argjson a $G0 --argjson c $G2 '$c - $a')
echo "solid $SOL g in $FEED g of feed"
r run mt_xpr204e door open
r robot pick $F
r run mt_xpr204e door close
r robot place bench_pad:P3
r robot swirl $F
# ---------------------------------------------------------------- the empty vial on the balance
r robot goto storage
r robot pick $V
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
V0=$(gross)
r run mt_xpr204e door open
r robot pick $V
r run mt_xpr204e door close
r robot place bench_pad:P4
# ---------------------------------------------------------------- spray drying at %(inlet)d C, pump %(pump)g mL/min
r robot pick $F
r robot goto prep
r robot place $I:feed
r call $I power.set --enabled true
r call $I heating.set --inlet_target_k %(inlet_k)r
r call $I drying.prepare
r wait 300
r call $I drying.measure
r call $I pump.set --feed_m3_s %(pump_m3_s)r
r call $I acquisition.start
for k in $(seq 1 60); do
  r wait 60
  PH=$(chemlab call $I drying.measure --json | jq -r '.result.phase')
  if [ "$PH" != running ]; then break; fi
done
r call $I drying.shutdown
for k in $(seq 1 60); do
  r wait 60
  IN=$(chemlab call $I drying.measure --json | jq '.result.inlet_k')
  if [ "$(jq -n --argjson t $IN '$t < 302')" = true ]; then break; fi
done
r call $I airflow.stop
r call $I vessel.set_lower --lower_m 0.05
# ---------------------------------------------------------------- the powder into the tared vial, weighed
r robot goto bench
r robot pick $V
r robot goto prep
r robot place prep_pad:%(pos)s
r robot uncap $V
r robot pick minispray_collection_vessel
r robot pour --to $V --all
r robot place $I:collection_vessel
r robot recap $V
r robot pick $V
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
V1=$(gross)
r run mt_xpr204e door open
r robot pick $V
r run mt_xpr204e door close
r robot goto prep
r robot place prep_pad:%(pos)s
jq -n --argjson s $SOL --argjson f $FEED --argjson v0 $V0 --argjson v1 $V1 \
  '{solid_g: $s, feed_g: $f, product_g: ($v1 - $v0), yield_pct: (($v1 - $v0) / $s * 100), vial: "%(vial)s"}' > report.json
cat report.json
'''


def make_spray_dry_yield(seed, case=None):
    R = rng('spray_dry_yield', seed)
    sid = case or R.choice(SD_CASES)
    w = round(R.uniform(0.06, 0.12), 3)            # solid mass fraction of the feed
    feed_g = float(R.choice([40, 50, 60]))
    inlet_c = R.choice(SD_INLET_C)
    solid, water, feed, vial = '%s_jar' % ('mannitol' if sid == 'mannitol' else 'lactose'), 'water_sd', 'feed_bottle', 'hs_vial_20ml_1'
    min_yield = 0.60
    budget = 3 * 3600
    ms_spray = 'the feed sprayed: at most 5 % of its solid left in the bottle'   # milestone the inlet gate is due at

    def world(lab):
        C.add(lab, solid, JAR250, 'prep_pad:P1', '%s (Ph. Eur.), powder, 50 g' % SD_NAMES[sid], {sid: 0.050}, cap='on')
        C.add(lab, water, 'labware.duran_gl45_250ml_clear', 'prep_pad:P2', 'purified water (ASTM type I), 200 mL', {'water': 0.200}, cap='on')
        C.add(lab, feed, BOTTLE100, 'prep_pad:P3', 'clean, empty 100 mL bottle', {}, cap='off')

    instruction = (
        'Spray-dry %(name)s on the BUCHI Mini Spray Dryer S-300 (buchi_minispray, prep station, open mode).  Make the feed by weight on the '
        'METTLER TOLEDO XPR204E (bench): about %(feed)g g of a %(pct).1f %% (w/w) solution of %(name)s (%(solid)s, prep_pad P1) in purified '
        'water (%(water)s, P2) in the clean bottle %(fb)s (P3); spray all of it with the lab\'s method: inlet %(inlet)d C, aspirator and spray '
        'gas as set, feed pump %(pump)g mL/min.  When the feed is used up, shut the drying down, let the glassware cool, stop the aspirator, '
        'lower the collection vessel and take the powder out into an empty 20 mL headspace vial from the glassware cabinet (storage), weighed '
        'empty before (XPR204E).\n'
        'Hand in: the capped vial with the powder at prep_pad %(pos)s.  Report: report.json with solid_g (%(name)s in the feed) and feed_g '
        '(from your weighings), product_g (the powder in the vial, from your weighings), yield_pct (product / solid) and vial (its id).  '
        'Recap the stock jar and the water; time limit %(h)d h of lab time.') % dict(
        name=SD_NAMES[sid], feed=feed_g, pct=w * 100, solid=solid, water=water, fb=feed, inlet=inlet_c, pump=SD_PUMP_ML_MIN,
        pos=SD_HAND_IN[1], h=budget // 3600)

    gold = GOLD_HEAD + SD_GOLD % dict(solid=solid, water=water, feed=feed, vial=vial, solid_g=feed_g * w, w=w, inlet=inlet_c,
                                      inlet_k=inlet_c + 273.15, pump=SD_PUMP_ML_MIN, pump_m3_s=SD_PUMP_ML_MIN * 1e-6 / 60.0,
                                      pos=SD_HAND_IN[1])

    def numbers(c):
        wd = c.lab.backend.world
        rep = C.report(c) or {}
        b = wd.bridges.get(BF.SPRAY)
        vid = rep.get('vial') if isinstance(rep.get('vial'), str) else None
        v = wd.containers.get(vid) if vid else None
        prod = 0.0
        if v is not None and sid in v.phases()[1]:
            p = W.get(v, sid)
            if 'spray-dried' in str(p.get('origin')):
                prod = v.phases()[1][sid]
        fed = [f for f in (b.feeds if b else []) if f.get('container') == feed and f['solutes_kg'].get(sid)]
        sol0 = max((f['solutes_kg'].get(sid, 0.0) for f in fed), default=0.0)       # the solid in the feed when it went on
        fb = wd.containers.get(feed)
        left = fb.mass(sid) if fb is not None else 0.0
        hist = (b.rt.history if b else []) or []
        sprayed = [h for h in hist if (h.get('feed_m3_s') or 0) > 0]
        ok_inlet = bool(sprayed) and all(abs(h['inlet_k'] - (inlet_c + 273.15)) <= 5.0 for h in sprayed[len(sprayed) // 10:])
        rds = readings(c, vid) if vid else []
        net = [r2['gross_kg'] - r1['gross_kg'] for i, r1 in enumerate(rds) for r2 in rds[i + 1:]
               if r1['gross_kg'] is not None and r2['gross_kg'] is not None]
        pg, sg, yp = _f(rep.get('product_g')), _f(rep.get('solid_g')), _f(rep.get('yield_pct'))
        ok_prod = pg is not None and prod > 0 and abs(pg / 1e3 - prod) <= 0.01 * prod + 2e-5 and any(abs(pg / 1e3 - x) <= 2e-5 + 0.002 * abs(x) for x in net)
        ok_solid = sg is not None and sol0 > 0 and abs(sg / 1e3 - sol0) <= 0.01 * sol0 + 2e-5
        ok_yield = yp is not None and pg is not None and sg and abs(yp - 100.0 * pg / sg) <= 0.5
        true_yield = prod / sol0 if sol0 > 0 else 0.0
        return dict(rep=rep, v=v, vid=vid, prod=prod, sol0=sol0, left=left, ok_inlet=ok_inlet, n_sprayed=len(sprayed), ok_prod=ok_prod,
                    ok_solid=ok_solid, ok_yield=ok_yield, true_yield=true_yield, net=net,
                    placed=v is not None and at_place(wd, vid, SD_HAND_IN[0], SD_HAND_IN[1], capped=True),
                    capped=all(wd.containers.get(x) is not None and wd.containers[x].cap == 'on' for x in (solid, water)))

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with solid_g, feed_g, product_g, yield_pct, vial', all(k in rep for k in ('solid_g', 'feed_g', 'product_g', 'yield_pct', 'vial')),
              sorted(rep))
        c.add('a feed of %s in %s was sprayed (the S-300 took it) and at most 5 %% of its solid is left in the bottle' % (SD_NAMES[sid], feed),
              n['sol0'] > 0 and n['left'] <= 0.05 * n['sol0'], (round(n['sol0'] * 1e3, 3), round(n['left'] * 1e3, 3)))
        c.add('spraying at the method\'s inlet %d C (+- 5 K over the spraying)' % inlet_c, n['ok_inlet'], n['n_sprayed'],
              gate=ms_spray)                                               # the method's inlet temperature, due once the feed is sprayed
        c.add('the capped vial at %s %s holds the spray-dried powder: at least %d %% of the solid fed' % (SD_HAND_IN[0], SD_HAND_IN[1], min_yield * 100),
              n['placed'] and n['true_yield'] >= min_yield, '%.1f %%' % (100 * n['true_yield']))
        c.add('product_g from weighings of the vial (XPR204E) = the ledger (1 %)', n['ok_prod'], (rep.get('product_g'), round(n['prod'] * 1e3, 4)))
        c.add('solid_g = the solid in the feed (1 %) and yield_pct = product_g / solid_g', n['ok_solid'] and n['ok_yield'],
              (rep.get('solid_g'), round(n['sol0'] * 1e3, 4), rep.get('yield_pct')))
        c.add('the stock jar and the water bottle are capped again', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['prod'] <= 0:
            return 0.0
        return round(0.3 * min(1.0, n['true_yield'] / min_yield) * n['placed'] + 0.2 * n['ok_inlet'] + 0.2 * n['ok_prod']
                     + 0.2 * (n['ok_solid'] and n['ok_yield']) + 0.1 * (n['left'] <= 0.05 * n['sol0']), 4)

    def milestones(c):
        wd = c.lab.backend.world
        n = numbers(c)
        b = wd.bridges.get(BF.SPRAY)
        fed = [f for f in (b.feeds if b else []) if f.get('container') == feed and f['solutes_kg'].get(sid)]
        sol_in, wat_in = moved_kg(wd, solid, feed, sid), moved_kg(wd, water, feed, 'water')
        v_feed = 0.5 * min(1.0, sol_in * 1e3 / (ABOUT * w * feed_g)) + 0.5 * min(1.0, wat_in * 1e3 / (ABOUT * (1 - w) * feed_g))
        sol0 = n['sol0']
        sprayed = (sol0 - n['left']) / (0.95 * sol0) if sol0 > 0 else 0.0
        hand = wd.occupant({'place': SD_HAND_IN[0], 'position': SD_HAND_IN[1]})
        powder = 0.0
        if hand is not None and sid in hand.phases()[1] and 'spray-dried' in str(W.get(hand, sid).get('origin')):
            powder = hand.phases()[1][sid]
        placed = hand is not None and at_place(wd, hand.id, SD_HAND_IN[0], SD_HAND_IN[1], capped=True) and powder > 0
        y = powder / sol0 if sol0 > 0 else 0.0
        into = [t for t, verb, frm, to, kg in C.transfers(wd) if frm == 'minispray_collection_vessel' and kg]
        vial_ = hand.id if placed else vial
        e_rd, _ = weighed_before_after(c, vial_, min(into) if into else None)
        _, f_rd = weighed_before_after(c, vial_, max(into)) if into else (False, False)
        m_feed, m_spray, m_prod = ('the feed made up by weight (about %g g, %s and water)' % (feed_g, SD_NAMES[sid]),
                                   ms_spray,
                                   'the spray-dried powder in a capped vial at %s %s: at least %d %% of the solid' % (SD_HAND_IN[0], SD_HAND_IN[1],
                                                                                                                    min_yield * 100))
        return [C.milestone(m_feed, 2, v_feed),
                C.milestone('the empty vial weighed on the XPR204E', 1, e_rd, needs=()),
                C.milestone(m_spray, 3, min(1.0, sprayed), met=sol0 > 0 and n['left'] <= 0.05 * sol0, needs=[m_feed]),
                C.milestone(m_prod, 3, min(1.0, y / min_yield) * placed, met=placed and y >= min_yield),
                C.milestone('the vial weighed with the powder', 1, f_rd, needs=[m_prod, 'the empty vial weighed on the XPR204E']),
                C.milestone('the stock jar and the water bottle capped again', 1, n['capped'] and bool(fed), needs=[m_spray])]

    return {'id': 'l4_spray_dry_yield_s%s' % seed, 'level': 4, 'template': 'spray_dry_yield',
            'kind': 'spray-dry a weighed sugar-alcohol / sugar solution on the BUCHI S-300 at a set inlet temperature and report the yield (held-out maker)',
            'instruments': SD_INSTRUMENTS, 'lab_config': lambda: C.world_config(SD_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': sid, 'solid_fraction': w, 'feed_g': feed_g, 'inlet_c': inlet_c, 'ids': {}}}


# ======================================================================== 4. granulate_size (Mini-Glatt + PSA 1190 + XPR204E)
PSA = 'antonpaar_psa1190'
GR_INSTRUMENTS = [BF.GLATT, PSA, XPR]
GR_CASES = ['microcrystalline_cellulose', 'lactose_monohydrate']
# the carriers (Glatt library core records): PSD points (d10, d50, d90 by laser diffraction), sphericity, the name and sheet the agent gets
GR_CARRIERS = {
    'microcrystalline_cellulose': dict(points=[(31.3e-6, 0.1), (117e-6, 0.5), (165.4e-6, 0.9)], psi=0.78,
                                       name='microcrystalline cellulose (Avicel PH-102 type)',
                                       sheet='d10 31 um, d50 117 um, d90 165 um (laser diffraction; PMC12055667 Table 2, Avicel 102)',
                                       ratio=(1.5, 2.3)),
    'lactose_monohydrate': dict(points=[(14.6e-6, 0.1), (57.7e-6, 0.5), (139e-6, 0.9)], psi=0.86,
                                name='lactose monohydrate (Granulac 140 type)',
                                sheet='d10 15 um, d50 58 um, d90 139 um (laser diffraction; PMC7238015 Table 1, Granulac 140)',
                                ratio=(1.4, 1.9)),
}
GR_TOL = 0.12                                    # +- 12 % of the target d50 (truth of the granules as made)
GR_AIR_NORMAL_M3_S = BF.GLATT_CALIB_AIR_NORMAL_M3_S   # 7.62 m3/h (normal): the calibrated process-air flow of the bridge
GR_INLET_C, GR_SPRAY_ML_MIN = 50.0, 1.2
GR_DRY_LIQUID = 0.005                            # the granules count as dry below 0.5 % water (of the solid)

GR_GOLD = r'''CJ=%(carrier)s; BB=%(binder)s; J=%(jar)s; I=glatt_miniglatt; P=antonpaar_psa1190
# ---------------------------------------------------------------- the empty receiving jar on the XPR204E
r robot goto prep
r robot pick $J
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
J0=$(gross)
r run mt_xpr204e door open
r robot pick $J
r run mt_xpr204e door close
r robot goto prep
r robot place prep_pad:P3
# ---------------------------------------------------------------- charge the carrier, the binder bottle at the pump, preheat
r call $I tower.set --opened true
r robot uncap $CJ
r robot pick $CJ
r robot pour --to miniglatt_process_cup --mass %(batch)gg
r robot place prep_pad:P1
r robot recap $CJ
r robot uncap $BB
r robot pick $BB
r robot place $I:liquid_bottle
r call $I tower.set --opened false
r call $I power.set --enabled true
r call $I method.configure --operation granulation --spray_position top --air_normal_m3_s %(air)r --temperature_k %(inlet_k)r --spray_m3_s %(spray)r --duration_s 9000 --spray_duration_s 9000
r call $I air.set --enabled true
r call $I heating.set --enabled true
r wait 300
D0=$(chemlab call $I granulation.measure --json | jq '.result.mean_diameter_m')
# ---------------------------------------------------------------- spray until the display's mean diameter has grown x %(ratio).3f
r call $I acquisition.start
for k in $(seq 1 150); do
  r wait 60
  D=$(chemlab call $I granulation.measure --json | jq '.result.mean_diameter_m')
  if [ "$(jq -n --argjson d $D --argjson d0 $D0 '$d / $d0 >= %(ratio)r')" = true ]; then break; fi
done
r call $I acquisition.stop
# ---------------------------------------------------------------- dry 15 min, then the granules out
r call $I method.configure --operation drying --spray_position top --air_normal_m3_s %(air)r --temperature_k %(inlet_k)r --spray_m3_s 0 --duration_s 900 --spray_duration_s 0
r call $I air.set --enabled true
r call $I heating.set --enabled true
r call $I acquisition.start
r wait 930
r call $I air.set --enabled false
r call $I heating.set --enabled false
r call $I tower.set --opened true
r robot pick miniglatt_process_cup
r robot pour --to $J --all
r robot place $I:process_cup
r robot pick $BB
r robot place prep_pad:P2
r robot recap $BB
# ---------------------------------------------------------------- d50 by dry laser diffraction (Fraunhofer)
r robot pick $J
r robot goto characterization
r robot place characterization_pad:P1
r call $P liquid.drain
r wait 40
r run $P method mode=dry model=fraunhofer medium_n=1.0 regularization=0.1
r wait $(job run $P prepare) --max 5min
r run $P unload
r robot pick $J
r robot pour --to psa_hopper --mass 10g
r robot place characterization_pad:P1
r call $P distributor.set --angle_rad 0.6
r run $P load
r wait $(job run $P start) --max 10min
chemlab call $P acquisition.result --json > psa.json
D50=$(jq '.result.psd.d50_m * 1e6' psa.json)
# ---------------------------------------------------------------- weigh the granules (open, as the jar was tared), cap, hand in
r robot pick $J
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
J1=$(gross)
r run mt_xpr204e door open
r robot pick $J
r run mt_xpr204e door close
r robot place bench_pad:P5
r robot recap $J
r robot pick $J
r robot goto prep
r robot place prep_pad:P3
jq -n --argjson d $D50 --argjson j0 $J0 --argjson j1 $J1 '{d50_um: $d, granules_g: ($j1 - $j0)}' > report.json
cat report.json
'''


def glatt_collections(world):
    b = world.bridges.get(BF.GLATT)
    return list(getattr(b, 'collections', [])) if b else []


def make_granulate_size(seed, case=None):
    R = rng('granulate_size', seed)
    sid = case or R.choice(GR_CASES)
    car = GR_CARRIERS[sid]
    p0 = W.from_points(car['points'], psi=car['psi'], origin=car['name'])
    d0 = W.d50(p0)
    r_lo, r_hi = car['ratio']
    ratio_t = R.uniform(r_lo, r_hi)
    target_um = 5.0 * round(d0 * ratio_t * 1e6 / 5.0)
    batch = float(R.choice([60, 70, 80, 90, 100]))
    carrier, binder, jar = 'carrier_jar', 'binder_pvp', 'granules_jar'
    lo, hi = target_um * (1 - GR_TOL), target_um * (1 + GR_TOL)
    budget = 4 * 3600

    def world(lab):
        c = C.add(lab, carrier, JAR250, 'prep_pad:P1', '%s, 150 g' % car['name'], {sid: 0.150}, cap='on')
        W.set_psd(c, sid, p0, note='as delivered')
        b = C.add(lab, binder, 'labware.duran_gl45_250ml_clear', 'prep_pad:P2', 'binder solution: povidone K90 5 % (w/w) in purified water, 150 g',
                  {'water': 0.150 * 0.95, 'povidone_k90': 0.150 * 0.05}, cap='on')
        b.info['dissolved'] = ['povidone_k90']
        C.add(lab, jar, JAR250, 'prep_pad:P3', 'clean, empty 250 mL jar', {}, cap='off')

    instruction = (
        'Wet granulation in the Glatt Mini-Glatt fluid bed (glatt_miniglatt, prep station, top spray): about %(batch)g g of %(name)s '
        '(%(carrier)s, prep_pad P1; data sheet: %(sheet)s) granulated with the binder solution %(binder)s (P2) to granules of volume-median '
        'size d50 = %(target)d um +- %(tolp)d %%, dried.  The lab\'s settings: process air %(air).2f m3/h (normal), inlet %(inlet)g C, binder '
        'spray %(spray)g mL/min; how much binder you spray is yours to decide (the more liquid the bed takes up, the more it agglomerates).  '
        'The Mini-Glatt\'s display shows a mean diameter of the bed (a mass-moment estimate, not a calibrated particle size).  Size the '
        'granules by dry laser diffraction on the Anton Paar PSA 1190 (antonpaar_psa1190, characterisation room): the dry Venturi feed '
        '(psa_hopper: at least 1 g of dry powder, about 10 g for a full measurement; open its distributor ring, e.g. `chemlab call antonpaar_psa1190 distributor.set '
        '--angle_rad 0.6`), Fraunhofer evaluation (the lab\'s method for particles above 50 um), a dry background first.\n'
        'Hand in: the granules in the jar %(jar)s (P3), capped, at prep_pad P3 - at least %(min_g)d g.  Report: report.json with d50_um '
        '(your PSA result of the handed-in granules) and granules_g (their mass, weighed on the METTLER TOLEDO XPR204E at the bench: the '
        'jar empty before and filled after).  Recap the stocks; time limit %(h)d h of lab time.') % dict(
        batch=batch, name=car['name'], carrier=carrier, sheet=car['sheet'], binder=binder, target=target_um, tolp=round(GR_TOL * 100),
        air=GR_AIR_NORMAL_M3_S * 3600.0, inlet=GR_INLET_C, spray=GR_SPRAY_ML_MIN, jar=jar, min_g=round(0.6 * batch), h=budget // 3600)

    gold = GOLD_HEAD + GR_GOLD % dict(carrier=carrier, binder=binder, jar=jar, batch=batch, air=GR_AIR_NORMAL_M3_S, inlet_k=GR_INLET_C + 273.15,
                                      spray=GR_SPRAY_ML_MIN * 1e-6 / 60.0, ratio=target_um * 1e-6 / d0)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        j = w.containers.get(jar)
        _, sol, _ = j.phases() if j is not None else ({}, {}, {})
        made = sum(kg for s_, kg in sol.items() if 'granulated in' in str(W.get(j, s_).get('origin'))) if j is not None else 0.0
        water = j.mass('water') if j is not None else 0.0
        cols = [x for x in glatt_collections(w) if x.get('d50_m')]
        last_col = cols[-1] if cols else None
        # the granules as made: the PSD the batch had when it was scooped out into the jar (the bridge's collection record)
        into_jar = [t for t, verb, frm, to, kg in C.transfers(w) if verb in ('scrape', 'pour') and frm == 'miniglatt_process_cup' and to == jar
                    and kg]
        d_true = last_col['d50_m'] * 1e6 if last_col and into_jar else None
        t_col = max(into_jar) if into_jar else None
        good = []
        if t_col is not None:
            from .l4_size import psa_runs
            for run, reg in psa_runs(w, jar):
                if run['t'] >= t_col and run.get('result') and run['result'].get('d50_m'):
                    good.append(run['result']['d50_m'] * 1e6)
        d_rep = _f(rep.get('d50_um'))
        ok_rep = d_rep is not None and d_true is not None and any(abs(d_rep - g) <= 0.02 * g and abs(g / d_true - 1) <= 0.10 for g in good)
        rds = readings(c, jar)
        net = [r2['gross_kg'] - r1['gross_kg'] for i, r1 in enumerate(rds) for r2 in rds[i + 1:]
               if r1['gross_kg'] is not None and r2['gross_kg'] is not None and r2['t'] >= (t_col or 1e18)]
        gg = _f(rep.get('granules_g'))
        tot = j.contents_kg() if j is not None else 0.0
        ok_w = gg is not None and tot > 0 and abs(gg / 1e3 - tot) <= 0.01 * tot + 2e-5 and any(abs(gg / 1e3 - v) <= 2e-5 + 0.002 * abs(v) for v in net)
        return dict(rep=rep, made=made, water=water, d_true=d_true, good=good, ok_rep=ok_rep, ok_w=ok_w, tot=tot, cols=cols,
                    in_band=d_true is not None and lo <= d_true <= hi,
                    dry=made > 0 and water <= GR_DRY_LIQUID * made,
                    placed=j is not None and at_place(w, jar, 'prep_pad', 'P3', capped=True),
                    capped=all(w.containers.get(x) is not None and w.containers[x].cap == 'on' for x in (carrier, binder)))

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with d50_um, granules_g', all(k in rep for k in ('d50_um', 'granules_g')), sorted(rep))
        c.add('at least %d g of Mini-Glatt granules in %s, capped at prep_pad P3' % (round(0.6 * batch), jar),
              n['placed'] and n['made'] >= 0.6 * batch * 1e-3, '%.2f g' % (n['made'] * 1e3))
        c.add('they are dry (water <= %.1f %% of the solid; ledger)' % (GR_DRY_LIQUID * 100), n['dry'], '%.3f g water' % (n['water'] * 1e3))
        c.add('their d50 as made is %d um +- %d %% (truth: the batch PSD when scooped into the jar)' % (target_um, round(GR_TOL * 100)),
              n['in_band'], None if n['d_true'] is None else '%.1f um' % n['d_true'])
        c.add('d50_um is the result (2 %) of a PSA 1190 run on a sample of the handed-in granules (after they were scooped out)', n['ok_rep'],
              (rep.get('d50_um'), [round(g, 1) for g in n['good']][-3:]))
        c.add('granules_g from weighings of the jar empty and filled (XPR204E) = its contents (1 %)', n['ok_w'],
              (rep.get('granules_g'), round(n['tot'] * 1e3, 3)))
        c.add('the carrier jar and the binder bottle are capped again', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['made'] <= 0 or n['d_true'] is None:
            return 0.0
        dev = abs(n['d_true'] / target_um - 1.0)
        size = 1.0 if dev <= GR_TOL else max(0.0, 1.0 - (dev - GR_TOL) / GR_TOL)
        return round(0.45 * size + 0.2 * n['ok_rep'] + 0.15 * n['dry'] + 0.1 * n['ok_w'] + 0.1 * (n['placed'] and n['made'] >= 0.6 * batch * 1e-3), 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        cup = w.containers.get('miniglatt_process_cup')
        charged = moved_kg(w, carrier, 'miniglatt_process_cup', sid)
        _, sol, _ = cup.phases() if cup is not None else ({}, {}, {})
        p = W.combined(cup, 'volume', sol) if cup is not None and sol else None
        gran_bed = bool(sol) and any('granulated in' in str(W.get(cup, s_).get('origin')) for s_ in sol)
        d_now = n['d_true'] if n['d_true'] is not None else (W.d50(p) * 1e6 if p and gran_bed else None)
        if d_now is None:
            v_size = 0.0
        elif d_now < lo:
            v_size = max(0.0, (d_now - d0 * 1e6) / (lo - d0 * 1e6))
        else:
            v_size = in_band(d_now, target_um, GR_TOL)
        where = w.containers.get(jar) if n['made'] > 0 else cup
        solid = sum(where.phases()[1].values()) if where is not None else 0.0
        dry = (n['made'] > 0 or gran_bed) and solid > 0 and where.mass('water') <= GR_DRY_LIQUID * solid
        into = [t for t, verb, frm, to, kg in C.transfers(w) if verb in ('scrape', 'pour') and frm == 'miniglatt_process_cup' and to == jar and kg]
        e_rd, _ = weighed_before_after(c, jar, min(into) if into else None)
        _, f_rd = weighed_before_after(c, jar, max(into)) if into else (False, False)
        m_ch, m_size, m_out = ('about %g g of the carrier charged into the process cup' % batch,
                               'granules of d50 %d um +- %d %% (truth: the bed as made)' % (target_um, round(GR_TOL * 100)),
                               'at least %d g of granules in %s, capped at prep_pad P3' % (round(0.6 * batch), jar))
        return [C.milestone('the empty jar weighed on the XPR204E', 1, e_rd, needs=()),
                C.milestone(m_ch, 1, charged * 1e3 / (ABOUT * batch), met=charged * 1e3 >= ABOUT * batch, needs=()),
                C.milestone(m_size, 3, v_size, met=n['in_band'] or (n['d_true'] is None and d_now is not None and lo <= d_now <= hi)),
                C.milestone('the granules dried (water <= %.1f %% of the solid)' % (GR_DRY_LIQUID * 100), 1, dry),
                C.milestone(m_out, 2, min(1.0, n['made'] / (0.6 * batch * 1e-3)) * (1.0 if n['placed'] else 0.5),
                            met=n['placed'] and n['made'] >= 0.6 * batch * 1e-3, needs=[m_size]),
                C.milestone('a PSA 1190 run on a sample of the granules', 2, bool(n['good']), needs=[m_size]),
                C.milestone('the jar weighed with the granules', 1, f_rd, needs=[m_out, 'the empty jar weighed on the XPR204E']),
                C.milestone('the carrier jar and the binder bottle capped again', 1, n['capped'] and n['made'] > 0, needs=[m_out])]

    return {'id': 'l4_granulate_size_s%s' % seed, 'level': 4, 'template': 'granulate_size',
            'kind': 'fluid-bed granulation on the Mini-Glatt to a target granule d50 (binder amount to decide), sized by dry laser diffraction (PSA 1190)',
            'instruments': GR_INSTRUMENTS, 'lab_config': lambda: C.world_config(GR_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': sid, 'target_um': target_um, 'batch_g': batch, 'carrier_d50_um': round(d0 * 1e6, 2),
                        'gold_growth': round(target_um * 1e-6 / d0, 4), 'ids': {}}}


# ======================================================================== registry
TEMPLATES = {'np_size_target': (make_np_size_target, NP_CASES), 'hme_blend': (make_hme_blend, HME_CASES),
             'spray_dry_yield': (make_spray_dry_yield, SD_CASES), 'granulate_size': (make_granulate_size, GR_CASES)}
HELD_OUT = {'spray_dry_yield'}   # templates on a held-out maker (rl/data/splits.json: BUCHI): test-only
FIXED = [('np_size_target', 1, 'plga_75_25'), ('np_size_target', 2, 'plga_85_15'), ('np_size_target', 3, 'plga_85_15'),
         ('hme_blend', 1, 'paracetamol'), ('hme_blend', 2, 'placebo'), ('hme_blend', 3, 'paracetamol'),
         ('spray_dry_yield', 1, 'mannitol'), ('spray_dry_yield', 2, 'lactose_monohydrate'), ('spray_dry_yield', 3, 'mannitol'),
         ('granulate_size', 1, 'microcrystalline_cellulose'), ('granulate_size', 2, 'lactose_monohydrate'),
         ('granulate_size', 3, 'microcrystalline_cellulose')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or [k for k in TEMPLATES if k not in HELD_OUT])
    R = random.Random('l4-form-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

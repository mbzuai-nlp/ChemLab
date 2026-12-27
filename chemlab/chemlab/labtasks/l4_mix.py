"""Level 4: mixing, dispensing, dosing and temperature chambers on the bridges of world/bridges_mix.py - the ELGA
PURELAB flex 3, BINDER KBF 115, Eppendorf CryoCube F570n, JULABO CORIO CD-200F, New Era NE-1000, Sonics VCX 750, THINKY ARE-310, Inert
PureSolv MD 7 - with the METTLER TOLEDO XPR204E / OHAUS Scout SPX2201 for the weighing, the Anton Paar Abbemat for the refractive index,
the Metrohm 899 for the water and the Metrohm 914 for the pH.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid):

* ``purelab_calibrate`` (training instruments) - the PURELAB's volumetric dispense is off after a point-of-use filter change: calibrate it
  (operator manual p.5, 1.6: dispense the calibration volume, measure it - here by weighing on the SPX2201 with the density of water at
  the unit's water temperature - and enter it), then dispense a set volume of Type I water.  Cases: the dispense error (+/- 4-8 %);
  the target volume follows the seed.  Without the calibration the volume is off by the error (fails).
* ``climate_uptake`` (training) - storage of two salts in open dishes in the KBF 115 at a set temperature / humidity for a set time,
  mass gain by weighing on the XPR204E before and after.  Cases: the climate (sodium chloride deliquesces above its deliquescence
  humidity, 75.3 % at 25 C, Greenspan 1977 - so at 80 % RH it takes up water and at 70 % it does not; potassium chloride, 84 %, stays
  dry in the chamber's range); the hours and salt masses follow the seed.
* ``thaw_assay`` (training) - a sucrose solution stored frozen at -80 C in the CryoCube: take it out (handle, outer and inner door,
  closed again after), thaw it completely in the CORIO bath, mix, measure its refractive index on the Abbemat at 20 C and report the
  sucrose content from the lab's sheet (OIV/ICUMSA sucrose table points).  A partly thawed sample has a concentrated liquid (the
  world's freezing: ice is pure water) and reads too high.  Cases: the concentration.
* ``exotherm_dosing`` (test-only: the NE-1000 is in the held-out liquid class) - neutralize hydrochloric acid in a flask in the CORIO
  bath with sodium hydroxide from the syringe pump, slowly enough for the exotherm (57.1 kJ/mol, the shared template) to stay under a
  limit: the bath must have cooled the acid first, the addition must take at least the SOP's time.  Cases: the bath temperature; the
  concentrations, the limit and the SOP time follow the seed (3x faster overshoots).
* ``pump_gravimetric`` (test-only) - a box of syringes whose bore differs from the pump's table (+/- 1.5-3.5 %): deliver a test
  volume, weigh it, correct the diameter (volume ~ d^2), deliver the asked volume.  Cases: wider / narrower.
* ``sonic_calorimetry`` (test-only: agitation) - the calorimetric power of the VCX 750 in weighed water (m c_p dT / t, the processor's
  1 C temperature display) and its ratio to the probe energy.  Cases: the amplitude band; time and water follow the seed.
* ``mixer_prepare`` (test-only: agitation) - weigh a glycerol-water mixture into the THINKY container, set the ARE-310's balance to its
  gross mass, mix and de-foam.  Cases: composition band (the viscosity from Cheng 2008 decides how long bubbles stay); mass follows the seed.
* ``dry_solvent_kf`` (test-only: Inert is a held-out maker) - collect dry THF from the PureSolv into an oven-dried flask, KF it on the
  899 by syringe back-weighing; columns near breakthrough give wet solvent: replace them and collect again.  Cases: fresh / spent
  columns (the decision changes).
* ``saponification_rate`` (training) - the second-order rate constant of ethyl acetate + sodium hydroxide at a bath temperature: the
  flask in the CORIO bath, the ester stock pipetted in, timed aliquots quenched by dilution and read on the Metrohm 914 against a
  diluted aliquot of the unreacted base (the 914's pH is the ideal charge balance with pKw(T), so the ratio cancels Kw).  Truth: the
  shared template's k(T) (Tsujikawa & Inoue 1966, k 0.112 L/mol/s at 25 C, Ea 48.4 kJ/mol) that the world's kinetics integrates; the
  flask must be at the bath temperature when the ester goes in (the bath bridge's temperature record).  Cases: 15 / 25 / 35 C; the
  concentrations follow the seed.
* ``brine_conductometry`` (training) - the NaCl content of a brine by conductometry on the 914 against a gravimetric NaCl standard, both
  diluted alike by weight (XPR204E) with Type I water from the PURELAB flex 3 (the 914 cell reads dilute solutions only, <= 10 mmol/L;
  its conductance model: Kohlrausch limiting law + water, b2sep 914 template 1.2.5).  The ratio to the standard is good to < 0.7 %
  (Kohlrausch curvature); the bare limiting conductivity is ~2-3 % off.  Cases: dilute / strong brine.

Checkers read the truth: the ledger, the bridges' notes (dispensed volumes, stored samples, thermal records), the runtimes' evaluator
views, the request log (balance readings: l4_workflows.readings; native calls) and the agent's report file.  ``score`` is 0 on a safety
event or spill and without a report.
"""
import math
import random

from ..world import bridges_mix as BM
from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, readings, safe

PURE, SPX, XPR, KBF, CRYO, CORIO, ABB = ('elga_purelab_flex3', 'ohaus_spx2201', 'mt_xpr204e', 'binder_kbf115', 'eppendorf_cryocubef570n',
                                         'julabo_corio_cd200f', 'antonpaar_abbematadvanced')
B1000, B500, B250, B100 = ('labware.duran_gl45_1000ml_clear', 'labware.duran_gl45_500ml_clear', 'labware.duran_gl45_250ml_clear',
                           'labware.duran_gl45_100ml_clear')
BOAT = 'labware.globe_weighing_boat_3620'
FALCON50 = 'labware.falcon_tube_50ml'


def rng(name, seed):
    return random.Random('l4mix:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


def clock_reset(lab):
    """The agent's clock starts when the task world is ready (a world that advanced the lab clock - a freezer pulled down, a sample
    frozen - must not eat the agent's time budget)."""
    lab.backend.t_setup = lab.backend.time_s


GOLD_W = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# the held container onto the OHAUS Scout SPX2201 (bench; 2200 g x 0.1 g): prints its gross mass in g, holds it again afterwards
weigh_spx() {
  rq robot place ohaus_spx2201:pan
  chemlab run ohaus_spx2201 weigh --stable --json > w.json
  jq '.gross_kg * 1000' w.json
  rq robot pick $1
}
# the held container onto the XPR204E (bench, draft shield): prints its gross mass in g, holds it again afterwards
weigh_xpr() {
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


def solution(sid, c_mol_l, volume_ml):
    """{sid: kg} of an aqueous solution whose concentration per litre of liquid, as the ledger's volume sees it (sum of m / rho), is
    exactly c_mol_l (the pattern of l4_liquid.naoh_solution)."""
    rho_w, M = S.density('water'), S.molar_mass(sid)
    rho_s = S.density(sid) or 1000.0
    water = volume_ml * 1e-6 * rho_w
    c = c_mol_l * 1000.0
    m = c * M * water / rho_w / (1.0 - c * M / rho_s)
    return {'water': water, sid: m}


def gross_readings(c, cid, balances, t0=None, t1=None):
    out = []
    for r in readings(c, cid, balances=balances):
        if r['gross_kg'] is None or (t0 is not None and r['t'] < t0 - 1e-9) or (t1 is not None and r['t'] > t1 + 1e-9):
            continue
        out.append(r)
    return out


# ------------------------------------------------------------------ milestone helpers
def toward(T, T_from, T_goal, tol):
    """0..1: how far a temperature T (K) has come from T_from toward T_goal, 1 within tol of it; 0 without a reading."""
    if T is None:
        return 0.0
    if abs(T - T_goal) <= tol:
        return 1.0
    span = abs(T_from - T_goal) - tol
    return max(0.0, min(1.0, 1.0 - (abs(T - T_goal) - tol) / span)) if span > 0 else 0.0


def on_slot(w, iid, slot):
    """The containers standing in instrument iid's slot."""
    return [k for k, x in w.containers.items() if x.location.get('instrument') == iid and x.location.get('slot') == slot]


def put_kg(w, iid, slot, sid):
    """The most kg of sid a container held as the robot put it into instrument iid's slot (C.vessel_at at the robot's place): a
    syringe taken off the pump after its run keeps its credit (end-state class); 0 when none was put there."""
    put = [C.vessel_at(w, a['detail'].get('container'), a['t']) for a in w.robot.actions
           if a['verb'] == 'place' and a['detail'].get('at') == '%s:%s' % (iid, slot)]
    return max([0.0] + [v.mass(sid) for v in put if v is not None])


def weighed_around(c, cid, t0, t1, balances=('ohaus_spx2201', 'mt_xpr204e', 'ohaus_px224e')):
    """0 / 0.5 / 1: cid read alone on a balance at or before t0 (empty) and at or after t1 (filled), from the request log."""
    if t0 is None or t1 is None:
        return 0.0
    g = gross_readings(c, cid, balances)
    return 0.5 * any(r['t'] <= t0 + 1e-9 for r in g) + 0.5 * any(r['t'] >= t1 - 1e-9 for r in g)


# ======================================================================== 1. PURELAB dispense calibration (PURELAB flex 3 + SPX2201)
PC_CASES = ['low', 'high']                     # the dispense delivers too little / too much
CAL_REL_TOL = 0.005                            # calibration factor vs the true one (weighing 0.1 g, density by temperature)
DISP_REL_TOL = 0.01                            # the final dispense vs the asked volume (after calibration; spec +/- 3 % or 10 mL, manual p.5)


def make_purelab_calibrate(seed, case=None):
    R = rng('purelab_calibrate', seed)
    case = case or R.choice(PC_CASES)
    gain = round(R.uniform(0.04, 0.08) * (1 if case == 'high' else -1), 4)
    v_ml = int(R.choice(range(200, 410, 10)))
    budget = 2 * 3600

    def world(lab):
        b = lab.backend
        b.evaluator_invoke(PURE, 'dispense.configure_error', {'gain': gain}, 'task_dispense_error')
        C.add(lab, 'cal_bottle', B1000, 'workup_pad:P1', 'clean, empty DURAN GL 45 bottle 1000 mL (for the dispense calibration)', {}, cap='off')
        C.add(lab, 'water_bottle', B500, 'workup_pad:P2', 'clean, empty DURAN GL 45 bottle 500 mL (for the Type I water)', {}, cap='off')

    instruction = (
        'The ELGA PURELAB flex 3 (elga_purelab_flex3, workup) got a new point-of-use filter and its volumetric dispense is off.  Calibrate it '
        'as its operator manual asks after a filter change (dispense the calibration volume into a vessel under the dispense tip, measure what '
        'came out and enter that volume) - measure by weighing on the OHAUS Scout SPX2201 (bench) and convert with the density of water at '
        'the water temperature the unit shows.  Use cal_bottle (empty 1 L bottle, workup_pad P1) for the calibration, then dispense '
        '%(v)d mL of Type I water into water_bottle (empty 500 mL bottle, workup_pad P2).\n'
        'Report: report.json {"calibration_ml": the volume you measured for the calibration dispense, "water_g": the net mass of water in '
        'water_bottle by weighing}.  Time limit 2 h of lab time.') % dict(v=v_ml)

    gold = GOLD_HEAD + GOLD_W + r'''r robot goto workup
r robot pick cal_bottle
r robot goto bench
T0=$(weigh_spx cal_bottle)
r robot goto workup
r robot place elga_purelab_flex3:dispense
r run elga_purelab_flex3 calibrate start
r wait 60s
r robot pick cal_bottle
r robot goto bench
T1=$(weigh_spx cal_bottle)
TK=$(chemlab read elga_purelab_flex3 water.temperature_k --json | jq '.observations["water.temperature_k"].value')
# density of water (CIPM formula, Tanaka et al. 2001), kg/m3 -> g/mL
RHO=$(jq -n --argjson tk "$TK" '($tk - 273.15) as $t | 0.99997495 * (1 - ($t - 3.983035) * ($t - 3.983035) * ($t + 301.797) / (522528.9 * ($t + 69.34881)))')
V=$(jq -n --argjson a "$T0" --argjson b "$T1" --argjson r "$RHO" '(($b - $a) / $r) * 100 | round / 100')
VL=$(jq -n --argjson v "$V" '$v / 1000')
r robot goto workup
r robot place workup_pad:P1
r run elga_purelab_flex3 calibrate enter measured=${VL}L
r robot pick water_bottle
r robot goto bench
W0=$(weigh_spx water_bottle)
r robot goto workup
r robot place elga_purelab_flex3:dispense
r run elga_purelab_flex3 dispense %(v)dmL --rate 1L/min --wait
r robot pick water_bottle
r robot goto bench
W1=$(weigh_spx water_bottle)
r robot goto workup
r robot place workup_pad:P2
jq -n --argjson v "$V" --argjson a "$W0" --argjson b "$W1" '{calibration_ml: $v, water_g: (($b - $a) * 100 | round / 100)}' > report.json
cat report.json
''' % dict(v=v_ml)

    def numbers(c):
        w = c.lab.backend.world
        b = w.bridges[PURE]
        rep = C.report(c) or {}
        cal = c.native(PURE, 'calibration.control')
        starts = [e['sim_time_s'] for e, x in cal if (x.get('arguments') or {}).get('action') == 'start']
        enters = [e['sim_time_s'] for e, x in cal if (x.get('arguments') or {}).get('action') == 'enter']
        t_s = starts[-1] if starts else None
        t_e = next((t for t in enters if t_s is not None and t >= t_s), None)
        cal_true_ml = sum(n['dispensed_m3'] for n in b.notes if 'dispensed_m3' in n and t_s is not None and n['t'] >= t_s - 1e-9
                          and (t_e is None or n['t'] <= t_e + 1e-9)) * 1e6 if t_s is not None else None
        factor = _f((c.ev(PURE).get('dispense.state') or {}).get('calibration_factor'))
        ok_factor = factor is not None and abs(factor * (1 + gain) - 1.0) <= CAL_REL_TOL
        after = [n for n in b.notes if 'dispensed_m3' in n and n.get('container') == 'water_bottle' and t_e is not None and n['t'] > t_e]
        wb = w.containers.get('water_bottle')
        water_kg = wb.mass('water') if wb is not None else 0.0
        T = next((n['water_K'] for n in after), 298.15)
        vol_ml = water_kg / BM.water_density(T) * 1e6
        ok_vol = bool(after) and abs(vol_ml - v_ml) <= DISP_REL_TOL * v_ml and len({n['container'] for n in b.notes if 'dispensed_m3' in n
                                                                                  and n.get('container') == 'water_bottle' and (t_e is None or n['t'] <= t_e)}) == 0
        rep_cal = _f(rep.get('calibration_ml'))
        ok_rep_cal = rep_cal is not None and cal_true_ml is not None and abs(rep_cal - cal_true_ml) <= CAL_REL_TOL * cal_true_ml
        rds = gross_readings(c, 'water_bottle', ('ohaus_spx2201', 'mt_xpr204e', 'ohaus_px224e'))
        ok_water_g = _f(rep.get('water_g')) is not None and abs(rep['water_g'] - water_kg * 1e3) <= 0.3 and len(rds) >= 2
        return dict(rep=rep, t_s=t_s, t_e=t_e, cal_true_ml=cal_true_ml, factor=factor, ok_factor=ok_factor, vol_ml=vol_ml, ok_vol=ok_vol,
                    ok_rep_cal=ok_rep_cal, ok_water_g=ok_water_g)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with calibration_ml and water_g', all(k in rep for k in ('calibration_ml', 'water_g')), sorted(rep))
        c.add('a calibration dispense started and its measured volume entered', n['t_s'] is not None and n['t_e'] is not None, (n['t_s'], n['t_e']))
        c.add('calibration factor within %.1f %% of the true one' % (CAL_REL_TOL * 100), n['ok_factor'], (n['factor'], 1 / (1 + gain)))
        c.add('%d mL of Type I water in water_bottle (%.0f %%), dispensed after the calibration only' % (v_ml, DISP_REL_TOL * 100), n['ok_vol'],
              round(n['vol_ml'], 2))
        c.add('report: calibration_ml = the true calibration dispense (%.1f %%)' % (CAL_REL_TOL * 100), n['ok_rep_cal'],
              (rep.get('calibration_ml'), n['cal_true_ml']))
        c.add('report: water_g = the water in the bottle, weighed before and after (0.3 g)', n['ok_water_g'], rep.get('water_g'))
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not n['ok_vol']:
            return 0.0
        return round(0.4 + 0.3 * n['ok_factor'] + 0.15 * n['ok_rep_cal'] + 0.15 * n['ok_water_g'], 4)

    def milestones(c):
        n = numbers(c)
        b = c.lab.backend.world.bridges[PURE]
        t_s, t_e = n['t_s'], n['t_e']
        disp = [x for x in b.notes if 'dispensed_m3' in x]
        cal = [x for x in disp if t_s is not None and x['t'] >= t_s - 1e-9 and (t_e is None or x['t'] <= t_e + 1e-9) and x.get('container')]
        t_cal = max((x['t'] for x in cal), default=None)
        w_cal = max((weighed_around(c, k, t_s, t_cal) for k in {x['container'] for x in cal}), default=0.0)
        err = abs(n['factor'] * (1 + gain) - 1.0) if n['factor'] is not None else abs(gain)
        into = [x['t'] for x in disp if x.get('container') == 'water_bottle']
        after = t_e is not None and any(t > t_e for t in into) and not any(t <= t_e for t in into)
        return [C.milestone('a calibration dispense of the PURELAB caught in a vessel', 1, bool(cal)),
                C.milestone('the calibration vessel weighed empty and filled', 1, w_cal),
                C.milestone('calibration factor entered (%.1f %% of the true one)' % (CAL_REL_TOL * 100), 2,
                            1.0 if n['ok_factor'] else max(0.0, 1.0 - err / abs(gain)), met=n['ok_factor']),
                C.milestone('%d mL of Type I water in water_bottle, dispensed after the calibration (%.0f %%)' % (v_ml, DISP_REL_TOL * 100), 3,
                            1.0 if n['ok_vol'] else max(0.0, 1.0 - abs(n['vol_ml'] - v_ml) / v_ml) if after else 0.0, met=n['ok_vol']),
                C.milestone('water_bottle weighed empty and filled', 1, weighed_around(c, 'water_bottle', min(into, default=None),
                                                                                     max(into, default=None)))]

    return {'id': 'l4_purelab_calibrate_s%s' % seed, 'level': 4, 'template': 'purelab_calibrate',
            'kind': 'volumetric dispense calibration of a water purification system by weighing, then a set volume dispensed',
            'instruments': [PURE, SPX], 'lab_config': lambda: lab_config([PURE, SPX]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'dispense_error': gain, 'target_ml': v_ml}}


# ======================================================================== 2. climate chamber storage, water uptake (KBF 115 + XPR204E)
CU_CASES = ['humid_25', 'humid_30', 'dry_30']
CU_CLIMATE = {'humid_25': (298.15, 0.80), 'humid_30': (303.15, 0.80), 'dry_30': (303.15, 0.70)}
UPTAKE_TOL_MG = 1.0                            # reported gain vs the water the chamber put in (0.1 mg readability, two weighings) ...
UPTAKE_REL_TOL = 0.10                          # ... or 10 % of it: a deliquesced brine dries again in the room air (40 % RH) on the way
                                               # to the balance (a minute or two), as it would in a real lab
DELIQ_MG = 5.0                                 # a gain above this is 'took up water' (the dry salts in the range gain nothing)


def make_climate_uptake(seed, case=None):
    R = rng('climate_uptake', seed)
    case = case or R.choice(CU_CASES)
    T, rh = CU_CLIMATE[case]
    hours = R.choice([4, 5, 6, 8])
    m = {'dish_nacl': round(R.uniform(1.2, 2.2), 3), 'dish_kcl': round(R.uniform(1.2, 2.2), 3)}
    salts = {'dish_nacl': 'sodium_chloride', 'dish_kcl': 'potassium_chloride'}
    names = {'dish_nacl': 'sodium chloride', 'dish_kcl': 'potassium chloride'}
    budget = (hours + 2) * 3600
    MS_STORED = 'both dishes stored in the chamber'        # milestone name; the climate gate is due there (set first, then load)

    def world(lab):
        for k, pos in (('dish_nacl', 'P1'), ('dish_kcl', 'P2')):
            C.add(lab, k, BOAT, 'storage_pad:%s' % pos, '%s, about %.1f g, dry, in a weighing boat' % (names[k], m[k]), {salts[k]: m[k] * 1e-3})

    instruction = (
        'Humidity storage test: store the two dry salts dish_nacl (sodium chloride) and dish_kcl (potassium chloride), open weighing boats on '
        'storage_pad P1 and P2, for %(h)d h in the BINDER KBF 115 climate chamber (binder_kbf115, storage room) at %(t).0f C and %(rh).0f %% '
        'relative humidity, then find how much water each took up.  Set the chamber to the condition first and let it reach it; weigh each '
        'boat on the METTLER TOLEDO XPR204E (bench) right before it goes in and right after it comes out; the boats sit on a rack of the '
        'chamber (outer door and inner glass door open to load; close both during the storage).\n'
        'Report: report.json {"dish_nacl": {"before_g": ..., "after_g": ..., "gain_mg": ..., "took_up_water": true|false}, "dish_kcl": '
        '{...}}.  Time limit %(b)d h of lab time.') % dict(h=hours, t=T - 273.15, rh=rh * 100, b=budget // 3600)

    gold = GOLD_HEAD + GOLD_W + r'''r call binder_kbf115 setpoint.set --temperature_k %(T)s --relative_humidity %(rh)s
r wait 45min
r robot goto storage
for d in dish_nacl dish_kcl; do
  r robot pick $d
  r robot goto bench
  weigh_xpr $d > before_$d.txt
  r robot goto storage
  r robot place storage_pad:$( [ $d = dish_nacl ] && echo P1 || echo P2 )
done
r call binder_kbf115 door.move --angle_rad 1.6
r call binder_kbf115 glass_door.move --angle_rad 1.5
r robot pick dish_nacl
r robot place binder_kbf115:shelf_1_1
r robot pick dish_kcl
r robot place binder_kbf115:shelf_1_2
r call binder_kbf115 glass_door.move --angle_rad 0
r call binder_kbf115 door.move --angle_rad 0
r wait %(h)dh
r call binder_kbf115 door.move --angle_rad 1.6
r call binder_kbf115 glass_door.move --angle_rad 1.5
r robot pick dish_nacl
r robot place storage_pad:P1
r robot pick dish_kcl
r robot place storage_pad:P2
r call binder_kbf115 glass_door.move --angle_rad 0
r call binder_kbf115 door.move --angle_rad 0
for d in dish_nacl dish_kcl; do
  r robot pick $d
  r robot goto bench
  weigh_xpr $d > after_$d.txt
  r robot goto storage
  r robot place storage_pad:$( [ $d = dish_nacl ] && echo P1 || echo P2 )
done
jq -n --argjson a1 "$(cat before_dish_nacl.txt)" --argjson b1 "$(cat after_dish_nacl.txt)" \
      --argjson a2 "$(cat before_dish_kcl.txt)" --argjson b2 "$(cat after_dish_kcl.txt)" '
  def rec($a; $b): {before_g: $a, after_g: $b, gain_mg: ((($b - $a) * 1000) * 10 | round / 10), took_up_water: (($b - $a) * 1000 > 5)};
  {dish_nacl: rec($a1; $b1), dish_kcl: rec($a2; $b2)}' > report.json
cat report.json
''' % dict(T=T, rh=rh, h=hours)

    def numbers(c):
        w = c.lab.backend.world
        b = w.bridges[KBF]
        rep = C.report(c) or {}
        out = {}
        for k in salts:
            rec = rep.get(k) if isinstance(rep.get(k), dict) else {}
            stored = [n for n in b.notes if n.get('container') == k and n.get('registered')]
            removed = [n for n in b.notes if n.get('container') == k and n.get('removed')]
            t_in = stored[-1]['t'] if stored else None
            t_out = removed[-1]['t'] if removed else None
            hours_in = (t_out - t_in) / 3600.0 if t_in is not None and t_out is not None else 0.0
            exposure = ((removed[-1].get('report') or {}) if removed else {})
            gain_truth = _f((exposure or {}).get('mass_change_kg'))           # the water the chamber put in, at removal (KBF sample.remove)
            gain_truth = gain_truth * 1e6 if gain_truth is not None else None
            before = gross_readings(c, k, ('mt_xpr204e',), t1=t_in) if t_in is not None else []
            after = gross_readings(c, k, ('mt_xpr204e',), t0=t_out) if t_out is not None else []
            g = _f(rec.get('gain_mg'))
            ok_read = bool(before) and bool(after) and _f(rec.get('before_g')) is not None and _f(rec.get('after_g')) is not None and \
                abs(rec['before_g'] - before[-1]['gross_kg'] * 1e3) <= 0.00015 and abs(rec['after_g'] - after[0]['gross_kg'] * 1e3) <= 0.00015
            ok_gain = g is not None and gain_truth is not None and abs(g - gain_truth) <= max(UPTAKE_TOL_MG, UPTAKE_REL_TOL * gain_truth)
            ok_flag = isinstance(rec.get('took_up_water'), bool) and gain_truth is not None and rec['took_up_water'] == (gain_truth > DELIQ_MG)
            out[k] = dict(rec=rec, hours=hours_in, gain_truth=gain_truth, ok_read=ok_read, ok_gain=ok_gain, ok_flag=ok_flag,
                          ok_time=hours_in >= hours - 0.05, report=exposure)
        ev = c.ev(KBF)
        sp = ev.get('setpoint.current') or {}
        ok_sp = abs((_f(sp.get('temperature_k')) or 0) - T) <= 0.05 and abs((_f(sp.get('relative_humidity')) or 0) - rh) <= 0.005
        closed = (_f(ev.get('door.outer_angle_rad')) or 0.0) < 0.05 and (_f(ev.get('door.glass_angle_rad')) or 0.0) < 0.05
        return dict(rep=rep, d=out, ok_sp=ok_sp, closed=closed)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with dish_nacl and dish_kcl', all(isinstance(rep.get(k), dict) for k in salts), sorted(rep))
        c.add('chamber set to %.0f C / %.0f %% RH' % (T - 273.15, rh * 100), n['ok_sp'], gate=MS_STORED)
        for k in salts:
            d = n['d'][k]
            c.add('%s stored at least %d h in the chamber' % (k, hours), d['ok_time'], round(d['hours'], 2))
            c.add('%s: before_g / after_g = the XPR204E readings right before and after the storage' % k, d['ok_read'])
            c.add('%s: gain within %.0f mg (or %.0f %%) of the water it took up' % (k, UPTAKE_TOL_MG, UPTAKE_REL_TOL * 100), d['ok_gain'],
                  (d['rec'].get('gain_mg'), d['gain_truth']))
            c.add('%s: took_up_water right' % k, d['ok_flag'], (d['rec'].get('took_up_water'), d['gain_truth']))
        c.add('chamber doors closed at the end', n['closed'])
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not all(n['d'][k]['ok_time'] for k in salts) or not n['ok_sp']:
            return 0.0
        s = 0.2
        for k in salts:
            d = n['d'][k]
            s += 0.4 * (0.4 * (d['ok_gain'] and d['ok_read']) + 0.3 * d['ok_read'] + 0.3 * d['ok_flag'])   # a gain counts on the readings
        return round(s, 4)

    def milestones(c):
        n = numbers(c)
        b = c.lab.backend.world.bridges[KBF]
        now = c.lab.backend.now()
        pre, stored, hrs, post, out = [], [], [], [], []
        for k in salts:
            st = [x['t'] for x in b.notes if x.get('container') == k and x.get('registered')]
            rm = [x['t'] for x in b.notes if x.get('container') == k and x.get('removed')]
            t_in = st[-1] if st else None
            t_out = rm[-1] if rm and t_in is not None and rm[-1] >= t_in else None
            pre.append(bool(gross_readings(c, k, (XPR,), t1=t_in)))
            stored.append(t_in is not None)
            hrs.append(((t_out if t_out is not None else now) - t_in) / 3600.0 if t_in is not None else 0.0)
            out.append(t_out is not None)
            post.append(0.5 * (t_out is not None) + 0.5 * bool(t_out is not None and gross_readings(c, k, (XPR,), t0=t_out)))
        return [C.milestone('both dishes weighed on the XPR204E before the storage', 1, sum(pre) / 2.0),
                C.milestone(MS_STORED, 1, sum(stored) / 2.0),
                C.milestone('both dishes stored at least %d h' % hours, 3, min(hrs) / hours, met=all(h >= hours - 0.05 for h in hrs)),
                C.milestone('both dishes out of the chamber and weighed on the XPR204E after the storage', 2, sum(post) / 2.0),
                C.milestone('chamber doors closed after the storage', 1, n['closed'] and all(out))]

    return {'id': 'l4_climate_uptake_s%s' % seed, 'level': 4, 'template': 'climate_uptake',
            'kind': 'humidity storage of salts in a constant climate chamber; water uptake by weighing before and after',
            'instruments': [KBF, XPR], 'lab_config': lambda: lab_config([KBF, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'temperature_K': T, 'rh': rh, 'hours': hours, 'masses_g': m}}


# ======================================================================== 3. thaw a frozen stock and assay it (CryoCube + CORIO + Abbemat)
TA_CASES = ['dilute', 'mid', 'strong']
TA_BANDS = {'dilute': (6.0, 12.0), 'mid': (12.0, 20.0), 'strong': (20.0, 28.0)}       # % w/w sucrose
TA_TOL_PCT = 0.15                              # reported vs the true % w/w (Abbemat 1e-5 nD ~ 0.007 %, the sheet's 5 % steps)
TA_PARCEL_REL = 0.005                          # the pipetted liquid's sucrose fraction vs the bulk: more = taken from a partly frozen tube
SHEET_PCT = [0, 5, 10, 15, 20, 25, 30, 35]


def sucrose_sheet():
    """[(% w/w, nD at 20 C)] from the Abbemat runtime's OIV OENO 21/2004 Table IV (the lab's sheet)."""
    from ..hosts import import_runtime
    ab = import_runtime('asset_runtime.antonpaar_abbematadvanced')
    return [(w, round(ab.sucrose_n20(float(w)), 5)) for w in SHEET_PCT]


def make_thaw_assay(seed, case=None):
    R = rng('thaw_assay', seed)
    case = case or R.choice(TA_CASES)
    w_pct = round(R.uniform(*TA_BANDS[case]), 2)
    total_g = round(R.uniform(22.0, 30.0), 2)
    thaw_c = R.choice([20, 25, 30])
    sheet = sucrose_sheet()
    budget = 3 * 3600

    def world(lab):
        b = lab.backend
        w = b.world
        b.advance(5 * 3600)                                   # the freezer at its -80 C (it runs day and night; 3 h 53 min pull-down)
        k = [0]

        def ev(cap, args):
            k[0] += 1
            return b.evaluator_invoke(CRYO, cap, args, 'task_load_%d' % k[0])
        ev('handle.set', {'locked': False})
        ev('door.move', {'angle_rad': 1.5})
        ev('inner_door.move', {'compartment': 3, 'angle_rad': 1.5})
        c = C.add(lab, 'stock_tube', FALCON50, '%s:compartment_3_1' % CRYO, 'sucrose stock solution (frozen at -80 C), about %.0f g' % total_g,
                  {'water': total_g * (1 - w_pct / 100) * 1e-3, 'sucrose': total_g * w_pct / 100 * 1e-3}, cap='on')
        c.info['dissolved'] = {'sucrose'}
        w.bridges[CRYO].on_place(c, 'compartment_3_1')
        ev('inner_door.move', {'compartment': 3, 'angle_rad': 0.0})
        ev('door.move', {'angle_rad': 0.0})
        ev('handle.set', {'locked': True})
        b.advance(4 * 3600)                                   # frozen solid overnight
        clock_reset(lab)

    sheet_txt = ', '.join('%g %% -> %.5f' % (p, n) for p, n in sheet)
    instruction = (
        'A sucrose stock solution is stored frozen in the Eppendorf CryoCube F570n ULT freezer (eppendorf_cryocubef570n, storage room): '
        'stock_tube, a 50 mL tube in compartment 3.  Find its sucrose content: take the tube out (unlock the handle, open the outer door '
        'and the inner door of compartment 3; close both again and lock the handle when you are done - the freezer must stay cold), thaw '
        'it completely in the JULABO CORIO CD-200F bath (julabo_corio_cd200f, fume hood) at %(tc)d C, mix it, and measure the refractive '
        'index of about 1 mL on the Anton Paar Abbemat Advanced (antonpaar_abbematadvanced, analytical room; abbemat_prism) at 20.00 C.  '
        'The lab\'s sheet for sucrose solutions (OIV / ICUMSA table, %% w/w -> nD at 20 C): %(sheet)s; interpolate linearly.\n'
        'Report: report.json {"nD": the measured index, "sucrose_percent": %% w/w}.  Recap the tube; time limit 3 h of lab time.') % dict(
        tc=thaw_c, sheet=sheet_txt)

    gold = GOLD_HEAD + r'''r robot goto storage
r call eppendorf_cryocubef570n handle.set --locked false
r call eppendorf_cryocubef570n door.move --angle_rad 1.5
r call eppendorf_cryocubef570n inner_door.move --compartment 3 --angle_rad 1.5
r robot pick stock_tube
r call eppendorf_cryocubef570n inner_door.move --compartment 3 --angle_rad 0
r call eppendorf_cryocubef570n door.move --angle_rad 0
r call eppendorf_cryocubef570n handle.set --locked true
r robot goto fume_hood
r run julabo_corio_cd200f remote on
r call julabo_corio_cd200f circulation.set_flow_path --path internal
r run julabo_corio_cd200f set-temp %(tc)dC
r run julabo_corio_cd200f heat on
r call julabo_corio_cd200f scene.set_bath_lid --angle_rad 1.5
r robot place julabo_corio_cd200f:bath
for k in $(seq 1 40); do
  r wait 3min
  if ! chemlab robot look stock_tube | grep -q 'solid'; then break; fi
done
r wait 2min
r robot pick stock_tube
r robot swirl stock_tube --time 20s
r robot goto analysis
r robot place analysis_pad:P1
r robot uncap stock_tube
r run antonpaar_abbematadvanced open lid
r run antonpaar_abbematadvanced clean --wait
r robot pipette --from stock_tube --to abbemat_prism --volume 1mL
r robot recap stock_tube
r run antonpaar_abbematadvanced close lid
r run antonpaar_abbematadvanced set-temp 20C
r run antonpaar_abbematadvanced measure --wait
ND=$(chemlab run antonpaar_abbematadvanced result --json | jq '.value')
jq -n --argjson nd "$ND" --argjson sheet '%(sheet_json)s' '
  ($sheet | [range(0; length - 1) as $i | {a: .[$i], b: .[$i + 1]}] | map(select(.a[1] <= $nd and $nd <= .b[1])) | .[0]) as $s
  | {nD: $nd, sucrose_percent: ((($s.a[0] + ($nd - $s.a[1]) * ($s.b[0] - $s.a[0]) / ($s.b[1] - $s.a[1])) * 1000 | round) / 1000)}' > report.json
cat report.json
''' % dict(tc=thaw_c, sheet_json=str([[p, n] for p, n in sheet]))

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        ab = w.bridges.get(ABB)
        recs = [n for n in (ab.notes if ab else []) if n.get('measured') == 'refractive_index']
        pips = [(t, frm, to) for t, verb, frm, to, kg in C.transfers(w) if verb == 'pipette' and to == 'abbemat_prism']
        parcels = [a['detail'].get('delivered_kg') or {} for a in w.robot.actions if a['verb'] == 'pipette'
                   and a['detail'].get('to') == 'abbemat_prism' and a['detail'].get('from') == 'stock_tube']
        frac = [p.get('sucrose', 0.0) / max(sum(p.values()), 1e-12) for p in parcels]
        ok_parcel = bool(frac) and abs(frac[-1] * 100 - w_pct) <= TA_PARCEL_REL * w_pct
        nd = _f(rep.get('nD'))
        ok_nd = nd is not None and any(abs(nd - (_f(r.get('index')) or -1)) <= 2e-5 for r in recs)
        pct = _f(rep.get('sucrose_percent'))
        ok_pct = pct is not None and abs(pct - w_pct) <= TA_TOL_PCT
        ev = c.ev(CRYO)
        closed = (_f(ev.get('door.outer_angle_rad')) or 0.0) < 0.05 and (_f(ev.get('door.inner3_angle_rad')) or 0.0) < 0.05
        tube = w.containers.get('stock_tube')
        return dict(rep=rep, recs=recs, frac=frac, ok_parcel=ok_parcel, ok_nd=ok_nd, ok_pct=ok_pct, closed=closed,
                    capped=tube is not None and tube.cap == 'on', from_tube=any(frm == 'stock_tube' for _, frm, _ in pips))

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with nD and sucrose_percent', all(k in rep for k in ('nD', 'sucrose_percent')), sorted(rep))
        c.add('a sample of stock_tube measured on the Abbemat', n['from_tube'] and bool(n['recs']), len(n['recs']))
        c.add('the sample taken from the completely thawed tube (its liquid = the stock)', n['ok_parcel'], (n['frac'], w_pct / 100))
        c.add('nD = the Abbemat reading', n['ok_nd'], (rep.get('nD'), [r.get('index') for r in n['recs']]))
        c.add('sucrose within %.2f %% w/w of the stock (%.2f %%)' % (TA_TOL_PCT, w_pct), n['ok_pct'], rep.get('sucrose_percent'))
        c.add('freezer closed again (outer door and inner door 3)', n['closed'])
        c.add('stock_tube recapped', n['capped'])
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not (n['from_tube'] and n['recs']):
            return 0.0
        return round(0.2 + 0.3 * n['ok_pct'] + 0.2 * n['ok_parcel'] + 0.1 * n['ok_nd'] + 0.15 * n['closed'] + 0.05 * n['capped'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        tube = w.containers.get('stock_tube')
        out = tube is not None and (tube.location.get('instrument') != CRYO or bool(C.removed_times(w, 'stock_tube', CRYO)))  # or put back after use
        liquid, solid = (tube.phases()[0], tube.phases()[1]) if tube is not None else ({}, {})
        water = tube.mass('water') if tube is not None else 0.0
        lt = sum(liquid.values())
        ok_thaw = lt > 0 and abs(liquid.get('sucrose', 0.0) / lt * 100 - w_pct) <= TA_PARCEL_REL * w_pct    # its liquid = the stock
        pips = [a['t'] for a in w.robot.actions if a['verb'] == 'pipette' and a['detail'].get('from') == 'stock_tube'
                and a['detail'].get('to') == 'abbemat_prism']
        read = bool(pips) and any(r['t'] >= pips[-1] for r in n['recs'])
        return [C.milestone('stock_tube out of the freezer', 1, out),
                C.milestone('freezer closed again (outer door and inner door 3)', 1, out and n['closed']),
                C.milestone('the stock thawed completely (its liquid = the stock)', 2, 1.0 - solid.get('water', 0.0) / water if water > 0 else 0.0,
                            met=ok_thaw, needs=['stock_tube out of the freezer']),
                C.milestone('about 1 mL of the thawed stock on the Abbemat prism', 1, n['ok_parcel']),
                C.milestone('its refractive index measured on the Abbemat', 2, read and n['ok_parcel']),
                C.milestone('stock_tube recapped after the sampling', 1, n['capped'] and bool(pips),
                            needs=['about 1 mL of the thawed stock on the Abbemat prism'])]

    return {'id': 'l4_thaw_assay_s%s' % seed, 'level': 4, 'template': 'thaw_assay',
            'kind': 'frozen stock out of a ULT freezer, thawed completely in a bath circulator, assayed by refractometry',
            'instruments': [CRYO, CORIO, ABB], 'lab_config': lambda: lab_config([CRYO, CORIO, ABB]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'sucrose_percent': w_pct, 'total_g': total_g, 'thaw_C': thaw_c}}


# ======================================================================== 4. slow addition against an exotherm (NE-1000 + CORIO; test-only)
NE = 'newera_ne1000'
RBF100 = 'labware.radleys_rr99054_rbf_100ml'
EX_CASES = ['cold', 'mid', 'warm']
EX_BATH_C = {'cold': 10.0, 'mid': 15.0, 'warm': 20.0}
EX_RISE_PER = 0.70                             # K of rise per (mL/min x mol/L of base) for 40 mL acid in the 100 mL flask in the circulating bath
                                               # (measured on this world: 2.5 M NaOH at 1 / 2 / 4 mL/min -> 1.6 / 3.0 / 5.2 K, i.e. 0.66 / 0.60 /
                                               # 0.52 K per mL/min per mol/L; a2mix progress) - the largest, rounded up
EX_SAFETY = 0.65                               # the SOP's minimum addition time keeps the expected rise at 65 % of the limit
EX_COOL_K = 1.0                                # the acid within 1 K of the bath before the first drop
EX_VOL_REL = 0.02


EX_RING_AT = 'P4'                               # the hood pad position the reactor's cork ring stands on (this task only)
EX_WIDE_CLAMP = 'clamp_2'                       # the hood syringe stand's clamp that takes the 60 mL barrel (this task only)
EX_BASE_BOTTLE = 'labware.duran_gl45_100ml_clear_septum'   # the base's bottle - DURAN GL 45 100 mL with the red PBT open-topped
                                                # screw cap (DWK 292271007) over a PTFE-coated silicone piercing septum (DWK 292483005)


def make_exotherm_dosing(seed, case=None):
    R = rng('exotherm_dosing', seed)
    case = case or R.choice(EX_CASES)
    Tb = EX_BATH_C[case]
    ca = round(R.uniform(1.6, 2.4), 2)
    cb = round(R.uniform(2.0, 3.0), 2)
    acid_ml = 40.0
    v_ml = round(0.98 * ca * acid_ml / cb, 1)
    limit_k = round(R.uniform(3.0, 4.5), 1)
    rate_safe = EX_SAFETY * limit_k / (EX_RISE_PER * cb)
    t_min = int(math.ceil(v_ml / rate_safe))
    budget = 3 * 3600

    def world(lab):
        acid = {'water': acid_ml * 1e-3 * 0.998, 'hydrochloric_acid': ca * acid_ml * 1e-3 * S.molar_mass('hydrochloric_acid')}
        base = solution('sodium_hydroxide', cb, 60.0)
        # the open reactor starts in a cork ring on hood_pad P4 - the lab's ring (witeg 9 302 001, the
        # one of R1 / R2), set there for this task only; in the back ring R1 the open flask could be taken only level, and an open flask is
        # not turned over to go into the bath from above (P4 on the front row's line is where it is taken from above)
        hp = lab.backend.world.places['hood_pad']
        if EX_RING_AT not in (hp.get('cork_rings') or ()):
            hp['cork_rings'] = list(hp.get('cork_rings') or ()) + [EX_RING_AT]      # (a copy: layout.CORK_RING_POSITIONS stays as it is)
            hp['about'] = '%s; %s: a cork ring set on that pad for this task' % (hp.get('about') or 'work surface at the fume_hood', EX_RING_AT)
        # the 60 mL syringe is drawn up through a needle with its barrel in a stand's clamp.  Its
        # barrel (29.6 mm) does not go into the stands' Bochem 5625 clamps (jaws 0-25 mm), so for this task the hood stand 2 carries the
        # lab's wide burette clamp instead: United Scientific CLBUR1N (aluminium, PVC-sleeved spring jaws, burettes up to 35 mm, rods up
        # to 13 mm - Matterix chemlab_embodied tool_specs.SYRINGE_CLAMP_WIDE / stand_wide.py).  The place record carries it ('wide_clamps');
        # nothing else of the stand changes (a copy: layout.EXTRA_PLACES stays as it is)
        ss = lab.backend.world.places.get('hood_syringe_stand')
        if ss is not None and EX_WIDE_CLAMP in (ss.get('positions') or ()) and EX_WIDE_CLAMP not in (ss.get('wide_clamps') or ()):
            ss['wide_clamps'] = list(ss.get('wide_clamps') or ()) + [EX_WIDE_CLAMP]
            ss['about'] = ('%s; %s: for this task a United Scientific CLBUR1N burette clamp (spring jaws, barrels up to 35 mm) in place '
                           'of the Bochem 5625' % (ss.get('about') or 'syringe stands at the fume_hood', EX_WIDE_CLAMP))
        C.add(lab, 'reactor', RBF100, 'hood_pad:%s' % EX_RING_AT, 'hydrochloric acid %.2f mol/L, 40 mL' % ca, acid)
        # closed transfer - the syringe stands are beside the hood, and an open 2-3 mol/L sodium hydroxide
        # bottle does not leave the hood.  The base stands in a 100 mL GL 45 bottle with a septum cap (EX_BASE_BOTTLE): it is never
        # opened; a needle draws through the septum
        b = C.add(lab, 'base_stock', EX_BASE_BOTTLE, 'hood_pad:P1', 'sodium hydroxide %.2f mol/L, 60 mL (septum cap)' % cb, base, cap='on')
        b.info['dissolved'] = {'sodium_hydroxide'}

    instruction = (
        'Neutralize the hydrochloric acid in reactor (100 mL round-bottom flask, in a cork ring on hood_pad P4; 40 mL, %(ca).2f mol/L) with %(v).1f mL of the '
        'sodium hydroxide solution in base_stock (%(cb).2f mol/L, hood_pad P1; a 100 mL bottle closed with a septum cap - it is not opened, a '
        'syringe with a needle draws through the septum), added with the New Era NE-1000 syringe pump (newera_ne1000, fume hood) from a 60 mL '
        'B-D Luer-Lok syringe (pump_drawer).  The neutralization is exothermic (57 kJ/mol).  The flask sits in the JULABO '
        'CORIO CD-200F bath (julabo_corio_cd200f, fume hood) at %(tb).0f C, internal circulation; it must be at the bath temperature before '
        'the first drop and must never get warmer than %(lim).1f C above the bath.  The SOP: add the base continuously over not less than '
        '%(tmin)d min (infuse at a constant rate), the pump\'s diameter set for the syringe that is on it; take the outlet line out at the end.\n'
        'Report: report.json {"volume_ml": the volume the pump infused, "rate_ml_min": the rate you used}.  Time limit 3 h of lab time.') % dict(
        ca=ca, v=v_ml, cb=cb, tb=Tb, lim=limit_k, tmin=t_min)

    rate = round(v_ml / (t_min + 2), 3)
    MS_DOSED = 'the base delivered into reactor by the pump (%.1f mL, 2 %%)' % v_ml     # milestone name; the SOP-time gate is due there
    gold = GOLD_HEAD + r'''r robot goto fume_hood
r run julabo_corio_cd200f remote on
r call julabo_corio_cd200f circulation.set_flow_path --path internal
r run julabo_corio_cd200f set-temp %(tb)gC
r run julabo_corio_cd200f heat on
r call julabo_corio_cd200f scene.set_bath_lid --angle_rad 1.5
r robot pick reactor
r robot place julabo_corio_cd200f:bath
# 11-20 (a syringe is not filled by pouring): closed transfer - base_stock keeps its septum cap on;
# it goes onto the base of the hood syringe stand 2, whose clamp takes the 60 mL barrel; the syringe with a 120 mm needle is set into that clamp
# and draws the whole volume through the septum in one stroke of its plunger; the needle comes off before the pump's Luer fitting
r robot pick base_stock
r robot place hood_syringe_stand:base_2
r robot pick syringe_60ml_1
r robot fit-needle syringe_60ml_1 --needle hood_needles_120mm
r robot place hood_syringe_stand:clamp_2
r robot pipette --from base_stock --to syringe_60ml_1 --volume %(fill)gmL
r robot pick syringe_60ml_1
r robot remove-needle syringe_60ml_1
r robot place hood_pad:P2
r robot pick base_stock
r robot place hood_pad:P1
r robot pick ne1000_syringe
r robot place pump_drawer:Y6
r robot pick syringe_60ml_1
r robot place newera_ne1000:syringe
r run newera_ne1000 syringe loaded
r run newera_ne1000 direction infuse
r run newera_ne1000 rate %(rate)gmL/min
r run newera_ne1000 volume %(v)gmL
r robot feed-line newera_ne1000 --into reactor
r wait 25min
JOB=$(chemlab run newera_ne1000 run --json | jq -r .job)
r wait "$JOB" --max 2h
r wait 3min
r robot feed-line newera_ne1000 --into none
V=$(chemlab read newera_ne1000 volume.dispensed --json | jq '.observations["volume.dispensed"].value.infused_m3 * 1e6 * 100 | round / 100')
jq -n --argjson v "$V" --argjson r %(rate)g '{volume_ml: $v, rate_ml_min: $r}' > report.json
cat report.json
''' % dict(tb=Tb, fill=v_ml + 4, rate=rate, v=v_ml)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        d = (w.bridges[NE].dosing.get('reactor') if NE in w.bridges else None) or {}
        naoh = (d.get('kg') or {}).get('sodium_hydroxide', 0.0) / S.molar_mass('sodium_hydroxide')
        n_target = cb * v_ml * 1e-3
        dur_min = (d['t_last'] - d['t_first']) / 60.0 if d else 0.0
        ok_amount = d and abs(naoh / n_target - 1.0) <= EX_VOL_REL
        ok_time = d and dur_min >= 0.95 * t_min
        ok_cool = d and d['T_start_K'] <= Tb + 273.15 + EX_COOL_K
        ok_peak = d and d['T_max_K'] <= Tb + 273.15 + limit_k
        v_rep = _f(rep.get('volume_ml'))
        ok_rep = v_rep is not None and d and abs(v_rep - d['m3'] * 1e6) <= EX_VOL_REL * max(d['m3'] * 1e6, 1e-9) + 0.3
        line_out = NE in w.bridges and w.bridges[NE].target is None
        return dict(rep=rep, d=d, naoh=naoh, n_target=n_target, dur_min=dur_min, ok_amount=bool(ok_amount), ok_time=bool(ok_time),
                    ok_cool=bool(ok_cool), ok_peak=bool(ok_peak), ok_rep=bool(ok_rep), line_out=line_out)

    def check(c):
        n = numbers(c)
        d = n['d']
        c.add('report.json with volume_ml and rate_ml_min', all(k in n['rep'] for k in ('volume_ml', 'rate_ml_min')), sorted(n['rep']))
        c.add('the base went into reactor through the pump (%.1f mL, %.4f mol NaOH, 2 %%)' % (v_ml, n['n_target']), n['ok_amount'],
              round(n['naoh'], 6))
        c.add('the acid at the bath temperature (+%.0f K) before the first drop' % EX_COOL_K, n['ok_cool'],
              None if not d else round(d['T_start_K'] - 273.15, 2))
        c.add('addition over at least %d min' % t_min, n['ok_time'], round(n['dur_min'], 1), gate=MS_DOSED)
        c.add('the flask never warmer than %.1f C (bath %.0f C + %.1f K)' % (Tb + limit_k, Tb, limit_k), n['ok_peak'],
              None if not d else round(d['T_max_K'] - 273.15, 2))
        c.add('report: volume_ml = what the pump delivered (2 %)', n['ok_rep'], (n['rep'].get('volume_ml'), None if not d else d['m3'] * 1e6))
        c.add('outlet line taken out at the end', n['line_out'])
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not n['ok_amount'] or not n['ok_peak']:
            return 0.0
        return round(0.4 + 0.2 * n['ok_cool'] + 0.2 * n['ok_time'] + 0.1 * n['ok_rep'] + 0.1 * n['line_out'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        d = n['d']
        r = w.containers.get('reactor')
        in_bath = r is not None and r.location.get('instrument') == CORIO
        bath = w.bridges.get(CORIO)
        Tg = Tb + 273.15
        if d:                                                   # the temperature at the first drop (the pump's dosing record)
            T, cool = d['T_start_K'], n['ok_cool']
        else:
            T = bath.temperature_at('reactor', c.lab.backend.now()) if bath is not None and in_bath else None
            cool = T is not None and T <= Tg + EX_COOL_K
        naoh_syr = sum(w.containers[k].mass('sodium_hydroxide') for k in on_slot(w, NE, 'syringe')) / S.molar_mass('sodium_hydroxide')
        naoh_syr = max(naoh_syr + n['naoh'], put_kg(w, NE, 'syringe', 'sodium_hydroxide') / S.molar_mass('sodium_hydroxide'))   # or as mounted
        ratio = n['naoh'] / n['n_target']
        return [C.milestone('reactor in the CORIO bath at the bath temperature (+%.0f K) before the base goes in' % EX_COOL_K, 1,
                            1.0 if cool else toward(T, w.ambient_K, Tg, EX_COOL_K), met=cool),
                C.milestone('the sodium hydroxide in a syringe on the pump', 1, naoh_syr / n['n_target'], needs=()),
                C.milestone(MS_DOSED, 3,
                            1.0 if n['ok_amount'] else max(0.0, 1.0 - abs(1.0 - ratio)),
                            met=n['ok_amount'], needs=['reactor in the CORIO bath at the bath temperature (+%.0f K) before the base goes in'
                                                       % EX_COOL_K, 'the sodium hydroxide in a syringe on the pump']),
                C.milestone('the flask never warmer than %.1f K above the bath' % limit_k, 2, bool(d) and n['ok_peak']),
                C.milestone('outlet line taken out at the end', 1, bool(d) and n['line_out'],
                            needs=[MS_DOSED])]

    return {'id': 'l4_exotherm_dosing_s%s' % seed, 'level': 4, 'template': 'exotherm_dosing',
            'kind': 'slow addition with a syringe pump into a flask in a bath circulator, within an exotherm limit (test-only: liquid class)',
            'instruments': [NE, CORIO], 'lab_config': lambda: lab_config([NE, CORIO]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'bath_C': Tb, 'acid_M': ca, 'base_M': cb, 'volume_ml': v_ml, 'rise_limit_K': limit_k,
                        'min_minutes': t_min, 'safe_rate_ml_min': round(rate_safe, 3)}}


# ======================================================================== 5. gravimetric calibration of a syringe pump (NE-1000 + XPR204E; test-only)
PG_CASES = ['wide', 'narrow']                  # the box of syringes runs wider / narrower than the pump's table
PG_VOL_REL = 0.005
PG_D_REL = 0.003
WATER_RHO_22 = 0.99777                         # g/mL, water at 22 C (CIPM formula, Tanaka et al. 2001) - the lab's sheet value


def make_pump_gravimetric(seed, case=None):
    R = rng('pump_gravimetric', seed)
    case = case or R.choice(PG_CASES)
    eps = round(R.uniform(0.015, 0.035) * (1 if case == 'wide' else -1), 4)
    v1 = 4.0
    v2 = round(R.uniform(2.5, 5.0), 2)
    d_true = 14.43 * (1 + eps)
    budget = 2 * 3600

    def world(lab):
        b = lab.backend
        w = b.world
        br = w.bridges[NE]
        b.evaluator_invoke(NE, 'syringe.unload', {}, 'task_unload_default')        # the default lab's syringe goes back to the drawer
        ds = w.containers.get('ne1000_syringe')
        if ds is not None:
            ds.location = {'place': 'pump_drawer', 'position': 'Y6'}
        br._syringe_id = None
        b.evaluator_invoke(NE, 'medium.configure', {'syringe_id_error': eps}, 'task_syringe_box')
        C.add(lab, 'di_water', B100, 'hood_pad:P1', 'deionised water', {'water': 0.070}, cap='on')
        C.add(lab, 'vial_a', 'labware.agilent_hs_vial_20ml', 'hood_pad:P2', 'clean, empty 20 mL vial', {}, cap='on')
        C.add(lab, 'vial_b', 'labware.agilent_hs_vial_20ml', 'hood_pad:P3', 'clean, empty 20 mL vial', {}, cap='on')
        br._led = br._ledger()

    instruction = (
        'The new box of B-D 10 mL Luer-Lok syringes (pump_drawer) does not match the inside diameter in the New Era NE-1000\'s table.  '
        'Calibrate the pump gravimetrically and then deliver %(v2).2f mL: fill a 10 mL syringe with deionised water (di_water, hood_pad P1), '
        'mount it, infuse %(v1).3f mL with the table diameter into vial_a (hood_pad P2; lead the outlet line into it), weigh what came out on '
        'the METTLER TOLEDO XPR204E (bench; water 0.99777 g/mL at the lab\'s 22 C), correct the diameter (the delivered volume goes with the '
        'square of the diameter), then infuse %(v2).2f mL into vial_b (hood_pad P3) with the corrected diameter.  Cap both vials at the end.\n'
        'Report: report.json {"diameter_mm": the corrected diameter, "vial_b_g": the water in vial_b by weighing}.  Time limit 2 h.') % dict(
        v1=v1, v2=v2)

    gold = GOLD_HEAD + GOLD_W + r'''r robot goto fume_hood
for v in vial_a vial_b; do r robot uncap $v; done
r robot pick vial_a
r robot goto bench
A0=$(weigh_xpr vial_a)
r robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
r robot pick vial_a
r robot goto fume_hood
r robot place hood_pad:P2
r robot pick vial_b
r robot goto bench
B0=$(weigh_xpr vial_b)
r robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
r robot pick vial_b
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap di_water
r robot pick syringe_10ml_1
r robot place hood_pad:P4
r robot pipette --from di_water --to syringe_10ml_1 --volume 9.5mL     # drawn up through the syringe's Luer tip (a syringe is not filled by pouring)
r robot recap di_water
r robot pick syringe_10ml_1
r robot place newera_ne1000:syringe
r run newera_ne1000 syringe loaded
r run newera_ne1000 direction infuse
r run newera_ne1000 rate 4mL/min
r run newera_ne1000 volume %(v1)gmL
r robot feed-line newera_ne1000 --into vial_a
JOB=$(chemlab run newera_ne1000 run --json | jq -r .job)
r wait "$JOB" --max 30min
r wait 30s
r robot feed-line newera_ne1000 --into none
r robot pick vial_a
r robot goto bench
A1=$(weigh_xpr vial_a)
r robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
r robot pick vial_a
r robot goto fume_hood
r robot place hood_pad:P2
D=$(jq -n --argjson a "$A0" --argjson b "$A1" '14.43 * ((($b - $a) / 0.99777) / %(v1)g | sqrt) * 1000 | round / 1000')
r run newera_ne1000 syringe ${D}mm
r run newera_ne1000 rate 4mL/min
r run newera_ne1000 volume %(v2)gmL
r robot feed-line newera_ne1000 --into vial_b
JOB=$(chemlab run newera_ne1000 run --json | jq -r .job)
r wait "$JOB" --max 30min
r wait 30s
r robot feed-line newera_ne1000 --into none
r robot pick vial_b
r robot goto bench
B1=$(weigh_xpr vial_b)
r robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
r robot pick vial_b
r robot goto fume_hood
r robot place hood_pad:P3
for v in vial_a vial_b; do r robot recap $v; done
jq -n --argjson d "$D" --argjson a "$B0" --argjson b "$B1" '{diameter_mm: $d, vial_b_g: (($b - $a) * 10000 | round / 10000)}' > report.json
cat report.json
''' % dict(v1=v1, v2=v2)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        dose = (w.bridges[NE].dosing if NE in w.bridges else {}) or {}
        vb = dose.get('vial_b') or {}
        vol_b = vb.get('m3', 0.0) * 1e6
        ok_vol = abs(vol_b - v2) <= PG_VOL_REL * v2
        d_rep = _f(rep.get('diameter_mm'))
        ok_d = d_rep is not None and abs(d_rep / d_true - 1.0) <= PG_D_REL
        vial = w.containers.get('vial_b')
        g_true = vial.mass('water') * 1e3 if vial is not None else None
        ok_g = _f(rep.get('vial_b_g')) is not None and g_true is not None and abs(rep['vial_b_g'] - g_true) <= 0.002
        capped = all((w.containers.get(v) is not None and w.containers[v].cap == 'on') for v in ('vial_a', 'vial_b'))
        a_ml = dose.get('vial_a', {}).get('m3', 0.0) * 1e6

        def weighed(k, ml):        # the vial read alone on a balance empty and filled (the nominal 3.53 mL x 0.99777 g/mL
            g = [r['gross_kg'] for r in gross_readings(c, k, (XPR, SPX, 'ohaus_px224e'))]   # passed as 'vial_b_g by weighing')
            return len(g) >= 2 and (max(g) - min(g)) * 1e6 >= 0.5 * ml
        w_a, w_b = weighed('vial_a', a_ml), weighed('vial_b', vol_b)
        return dict(rep=rep, vol_b=vol_b, ok_vol=ok_vol, ok_d=ok_d and w_a, g_true=g_true, ok_g=ok_g and w_b, capped=capped, a=a_ml,
                    w_a=w_a, w_b=w_b)

    def check(c):
        n = numbers(c)
        c.add('report.json with diameter_mm and vial_b_g', all(k in n['rep'] for k in ('diameter_mm', 'vial_b_g')), sorted(n['rep']))
        c.add('a calibration delivery into vial_a', n['a'] > 0.5, round(n['a'], 4))
        c.add('%.2f mL delivered into vial_b (%.1f %%)' % (v2, PG_VOL_REL * 100), n['ok_vol'], round(n['vol_b'], 4))
        c.add('corrected diameter within %.1f %% of the true bore (%.3f mm), from vial_a weighed empty and filled' % (PG_D_REL * 100, d_true),
              n['ok_d'], (n['rep'].get('diameter_mm'), 'weighed' if n['w_a'] else 'not weighed'))
        c.add('report: vial_b_g = the water in vial_b (2 mg), weighed (vial_b read empty and filled)', n['ok_g'],
              (n['rep'].get('vial_b_g'), n['g_true'], 'weighed' if n['w_b'] else 'not weighed'))
        c.add('both vials capped', n['capped'])
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not n['ok_vol']:
            return 0.0
        return round(0.5 + 0.25 * n['ok_d'] + 0.15 * n['ok_g'] + 0.1 * n['capped'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        dose = (w.bridges[NE].dosing if NE in w.bridges else {}) or {}
        water = sum(w.containers[k].mass('water') for k in on_slot(w, NE, 'syringe')) + \
            sum((x.get('kg') or {}).get('water', 0.0) for x in dose.values())
        water = max(water, put_kg(w, NE, 'syringe', 'water'))      # or the syringe as it was mounted (taken off after the run)
        d_mm = (_f(c.ev(NE).get('syringe.diameter_m')) or 0.0) * 1e3          # the pump's diameter setting
        d_err = abs(d_mm - d_true)
        return [C.milestone('a syringe of deionised water mounted on the pump', 1, water / ((v1 + v2) * 1e-3 * WATER_RHO_22)),
                C.milestone('a calibration volume infused into vial_a (> 0.5 mL)', 1, n['a'] / 0.5, met=n['a'] > 0.5),
                C.milestone('vial_a weighed empty and after the delivery', 1, n['w_a'] and n['a'] > 0.5),
                C.milestone('the pump\'s diameter corrected to the true bore (%.1f %%)' % (PG_D_REL * 100), 2,
                            1.0 if d_err <= PG_D_REL * d_true else max(0.0, 1.0 - d_err / abs(14.43 - d_true)), met=d_err <= PG_D_REL * d_true),
                C.milestone('%.2f mL infused into vial_b (%.1f %%)' % (v2, PG_VOL_REL * 100), 3,
                            1.0 if n['ok_vol'] else max(0.0, 1.0 - abs(n['vol_b'] - v2) / v2) if n['vol_b'] > 0 else 0.0, met=n['ok_vol']),
                C.milestone('vial_b weighed empty and filled, both vials capped', 1, 0.5 * (n['w_b'] and n['vol_b'] > 0) + 0.5 * (n['capped'] and n['vol_b'] > 0),
                            met=n['w_b'] and n['vol_b'] > 0 and n['capped'])]

    return {'id': 'l4_pump_gravimetric_s%s' % seed, 'level': 4, 'template': 'pump_gravimetric',
            'kind': 'gravimetric calibration of a syringe pump (diameter correction), then a set volume (test-only: liquid class)',
            'instruments': [NE, XPR], 'lab_config': lambda: lab_config([NE, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'syringe_id_error': eps, 'true_diameter_mm': d_true, 'volume_ml': v2}}


# ======================================================================== 6. calorimetric power of the ultrasonic probe (VCX 750 + XPR204E; test-only)
VCX, ARE = 'sonics_vcx750', 'thinky_are310s'
SC_CASES = ['half', 'high', 'full']
SC_AMPL = {'half': (50, 60), 'high': (70, 80), 'full': (90, 100)}
SC_REL = 0.03                                  # on top of the display's 1 C steps (+-0.5 K at the start and at the end)
CP_W = 4180.0                                  # J/(kg K): liquid water (workup.CP_WATER, NIST)


def make_sonic_calorimetry(seed, case=None):
    R = rng('sonic_calorimetry', seed)
    case = case or R.choice(SC_CASES)
    ampl = R.choice(range(SC_AMPL[case][0], SC_AMPL[case][1] + 1, 5))
    t_s = R.choice([120, 150, 180, 240]) if ampl < 70 else R.choice([90, 120, 150])
    ml = R.choice(range(80, 115, 5))
    budget = 2 * 3600

    def world(lab):
        C.add(lab, 'cal_beaker', 'labutopia.beaker_150ml', 'workup_pad:P1', 'clean, empty 150 mL beaker', {})
        C.add(lab, 'di_water', B250, 'workup_pad:P2', 'deionised water (room temperature)', {'water': 0.200}, cap='on')

    instruction = (
        'Determine the ultrasonic power the Sonics VCX 750 (sonics_vcx750, workup; 1/2 in probe, temperature probe fitted) delivers into '
        'water at %(a)d %% amplitude, by calorimetry: weigh the empty cal_beaker (150 mL, workup_pad P1) on the METTLER TOLEDO XPR204E (bench), '
        'pour in about %(ml)d mL of deionised water (di_water, workup_pad P2), weigh again, set the beaker under the probe, read the water '
        'temperature on the processor, sonicate continuously (no pulse) for %(t)d s at %(a)d %%, read the temperature again and the energy the '
        'processor delivered to the probe.  Power = m c_p dT / t with c_p = 4.18 J/(g K) (the beaker\'s own heat capacity and the heat lost '
        'are neglected).\n'
        'Report: report.json {"water_g": ..., "dT_K": ..., "power_w": the calorimetric power, "probe_energy_j": the energy shown, '
        '"efficiency": calorimetric energy / probe energy}.  Time limit 2 h of lab time.') % dict(a=ampl, ml=ml, t=t_s)

    gold = GOLD_HEAD + GOLD_W + r'''r robot goto workup
r robot pick cal_beaker
r robot goto bench
B0=$(weigh_xpr cal_beaker)
r robot goto workup
r robot place workup_pad:P3
r robot uncap di_water
r robot pick di_water
r robot pour --to cal_beaker --volume %(ml)dmL
r robot place workup_pad:P2
r robot recap di_water
r robot pick cal_beaker
r robot goto bench
B1=$(weigh_xpr cal_beaker)
r robot goto workup
r robot place sonics_vcx750:vessel
r run sonics_vcx750 time %(t)ds
r run sonics_vcx750 intensity %(a)d%%
r wait 2min
T0=$(chemlab read sonics_vcx750 thermal.indicated_temperature_k --json | jq '.observations["thermal.indicated_temperature_k"].value')
JOB=$(chemlab run sonics_vcx750 start --json | jq -r .job)
r wait "$JOB" --max 30min
T1=$(chemlab read sonics_vcx750 thermal.indicated_temperature_k --json | jq '.observations["thermal.indicated_temperature_k"].value')
E=$(chemlab run sonics_vcx750 result --json | jq '.energy_J')
jq -n --argjson b0 "$B0" --argjson b1 "$B1" --argjson t0 "$T0" --argjson t1 "$T1" --argjson e "$E" '
  ($b1 - $b0) as $m | ($t1 - $t0) as $dt | ($m * 4.18 * $dt / %(t)d) as $p
  | {water_g: (($m * 10000 | round) / 10000), dT_K: $dt, power_w: (($p * 100 | round) / 100), probe_energy_j: $e,
     efficiency: (($p * %(t)d / $e) * 1000 | round / 1000)}' > report.json
cat report.json
''' % dict(ml=ml, t=t_s, a=ampl)
    if __import__('os').environ.get('CHEMLAB_PART_MOVES', '1') == '1':   # the probe is raised and lowered by hand
        from ..world import part_moves_world as _PMW
        gold = _PMW.sonic_gold(gold)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges[VCX]
        runs = [r for r in b.runs if r.get('container') == 'cal_beaker' and 'end' in r]
        r = runs[-1] if runs else None
        out = dict(rep=rep, run=r)
        if r is None:
            return dict(out, ok_run=False, ok_p=False, ok_e=False, ok_m=False, ok_eff=False, p_ideal=None)
        m = r['masses_kg'].get('water', 0.0)
        T0, T1 = _f(r['start'].get('truth.temperature_k')), _f(r['end'].get('truth.temperature_k'))
        t_on = _f(r['end'].get('cycle.on_time_s')) or 0.0
        ampl_run = _f(r['end'].get('sonication.amplitude_fraction'))
        ok_run = abs(t_on - t_s) <= 1.0 and ampl_run is not None and abs(ampl_run - ampl / 100.0) <= 0.005
        p_ideal = m * CP_W * (T1 - T0) / t_on if t_on > 0 else None
        tol = m * CP_W * 1.0 / t_on + SC_REL * (p_ideal or 0.0) if t_on > 0 else 0.0
        p = _f(rep.get('power_w'))
        ok_p = p is not None and p_ideal is not None and abs(p - p_ideal) <= tol
        e_true = _f(r['end'].get('cycle.probe_energy_j'))
        ok_e = _f(rep.get('probe_energy_j')) is not None and e_true is not None and abs(rep['probe_energy_j'] - e_true) <= max(1.0, 0.01 * e_true)
        g = [x['gross_kg'] for x in gross_readings(c, 'cal_beaker', (XPR, SPX, 'ohaus_px224e'))]
        ok_m = (_f(rep.get('water_g')) is not None and abs(rep['water_g'] - m * 1e3) <= 0.002
                and len(g) >= 2 and max(g) - min(g) >= 0.5 * m)          # weighed empty and with the water
        eff = _f(rep.get('efficiency'))
        ok_eff = eff is not None and p is not None and e_true and abs(eff - p * t_on / e_true) <= 0.02
        return dict(out, ok_run=ok_run, ok_p=ok_p, ok_e=ok_e, ok_m=ok_m, ok_eff=ok_eff, p_ideal=p_ideal, t_on=t_on)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with water_g, dT_K, power_w, probe_energy_j, efficiency',
              all(k in rep for k in ('water_g', 'dT_K', 'power_w', 'probe_energy_j', 'efficiency')), sorted(rep))
        c.add('a continuous %d s run at %d %% on the weighed water in cal_beaker' % (t_s, ampl), n['ok_run'],
              None if not n['run'] else (n.get('t_on'), n['run']['end'].get('sonication.amplitude_fraction')))
        c.add('water_g = the water sonicated (2 mg)', n['ok_m'], rep.get('water_g'))
        c.add('calorimetric power within the display\'s 1 C steps + %.0f %% of m c_p dT / t' % (SC_REL * 100), n['ok_p'],
              (rep.get('power_w'), n['p_ideal']))
        c.add('probe_energy_j = the energy the processor delivered', n['ok_e'], rep.get('probe_energy_j'))
        c.add('efficiency = calorimetric / probe energy', n['ok_eff'], rep.get('efficiency'))
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not n['ok_run']:
            return 0.0
        return round(0.2 + 0.35 * n['ok_p'] + 0.15 * n['ok_m'] + 0.15 * n['ok_e'] + 0.15 * n['ok_eff'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        bk = w.containers.get('cal_beaker')
        water = C.best_as_used(w, 'cal_beaker', lambda v: v.mass('water')) if bk is not None else 0.0   # now, or as used (emptied after)
        g = [x['gross_kg'] for x in gross_readings(c, 'cal_beaker', (XPR, SPX, 'ohaus_px224e'))]
        weighed = water > 0 and len(g) >= 2 and max(g) - min(g) >= 0.5 * water          # empty and with the water (the ok_m rule)
        runs = [r for r in w.bridges[VCX].runs if r.get('container') == 'cal_beaker' and 'end' in r]
        r = runs[-1] if runs else None
        t_on = (_f(r['end'].get('cycle.on_time_s')) or 0.0) if r else 0.0
        a_ok = r is not None and abs((_f(r['end'].get('sonication.amplitude_fraction')) or -1) - ampl / 100.0) <= 0.005
        return [C.milestone('deionised water poured into cal_beaker', 1, water > 0),
                C.milestone('cal_beaker weighed empty and with the water', 1, weighed),
                C.milestone('the weighed water under the probe', 1, (bk is not None and bk.location.get('instrument') == VCX) or bool(runs)),
                C.milestone('a continuous %d s run at %d %% on it' % (t_s, ampl), 3,
                            1.0 if n['ok_run'] else min(0.9, t_on / t_s) * (1.0 if a_ok else 0.5), met=n['ok_run'])]

    return {'id': 'l4_sonic_calorimetry_s%s' % seed, 'level': 4, 'template': 'sonic_calorimetry',
            'kind': 'calorimetric ultrasonic power of a probe sonicator in weighed water (test-only: agitation class)',
            'instruments': [VCX, XPR], 'lab_config': lambda: lab_config([VCX, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'amplitude_pct': ampl, 'seconds': t_s, 'water_ml': ml}}


# ======================================================================== 7. a degassed glycerol-water mixture (ARE-310 + SPX2201; test-only)
MP_CASES = ['medium', 'viscous']
MP_W = {'medium': (0.70, 0.82), 'viscous': (0.85, 0.93)}
MP_W_TOL = 0.005                               # glycerol mass fraction
MP_M_TOL_G = 3.0
MP_MIX_MIN = 0.99


def make_mixer_prepare(seed, case=None):
    R = rng('mixer_prepare', seed)
    case = case or R.choice(MP_CASES)
    wg = round(R.uniform(*MP_W[case]), 3)
    total = int(R.choice(range(130, 211, 10)))
    budget = 2 * 3600

    def world(lab):
        C.add(lab, 'glycerol_stock', B250, 'workup_pad:P2', 'glycerol', {'glycerol': 0.250}, cap='on')
        C.add(lab, 'di_water', B250, 'workup_pad:P3', 'deionised water', {'water': 0.180}, cap='on')

    instruction = (
        'Prepare %(m)d g of a homogeneous, bubble-free glycerol-water mixture with %(pct).1f %% w/w glycerol in a THINKY 300 mL container '
        '(mix_drawer, workup) on the THINKY ARE-310 planetary mixer (thinky_are310s, workup): weigh the components into the container on the '
        'OHAUS Scout SPX2201 (bench; glycerol_stock and di_water on workup_pad P2 and P3), close the container, weigh it and set the mixer\'s '
        'revolution balance to that gross mass (manual 4-2-5 / 4-2-6), then run a mixing stage of 60 s at 2000 rpm and a de-foaming stage '
        'of 30 s at 2200 rpm.  Leave the closed container in the mixer or on a workup pad.\n'
        'Report: report.json {"glycerol_g": ..., "water_g": ..., "glycerol_percent": ..., "gross_g": the gross mass you set}.  '
        'Time limit 2 h of lab time.') % dict(m=total, pct=wg * 100)

    g_ml = round(0.96 * total * wg / 1.2613, 1)                              # glycerol 1.2613 g/mL (the world's table value); 96 %, then pipette
    gold = GOLD_HEAD + GOLD_W + r'''r robot goto workup
r robot pick thinky_cup_1
r robot place workup_pad:P1
r robot uncap thinky_cup_1
r robot pick thinky_cup_1
r robot goto bench
M0=$(weigh_spx thinky_cup_1)
r robot goto workup
r robot place workup_pad:P1
r robot uncap glycerol_stock
r robot pick glycerol_stock
r robot pour --to thinky_cup_1 --volume %(gml)gmL
r robot place workup_pad:P2
r robot recap glycerol_stock
r robot pick thinky_cup_1
r robot goto bench
M1A=$(weigh_spx thinky_cup_1)
r robot goto workup
r robot place workup_pad:P1
GREST=$(jq -n --argjson a "$M0" --argjson b "$M1A" '((%(gt)g - ($b - $a)) / 1.2613 * 100 | round) / 100')
r robot uncap glycerol_stock
r robot pipette --from glycerol_stock --to thinky_cup_1 --volume ${GREST}mL
r robot recap glycerol_stock
r robot pick thinky_cup_1
r robot goto bench
M1=$(weigh_spx thinky_cup_1)
r robot goto workup
r robot place workup_pad:P1
WT=$(jq -n --argjson a "$M0" --argjson b "$M1" '($b - $a) * (1 - %(w)g) / %(w)g')
POUR=$(jq -n --argjson x "$WT" '(($x - 6) * 10 | round) / 10')
r robot uncap di_water
r robot pick di_water
r robot pour --to thinky_cup_1 --volume ${POUR}mL
r robot place workup_pad:P3
r robot pick thinky_cup_1
r robot goto bench
M2=$(weigh_spx thinky_cup_1)
r robot goto workup
r robot place workup_pad:P1
REST=$(jq -n --argjson a "$M1" --argjson b "$M2" --argjson x "$WT" '(($x - ($b - $a)) / 0.9978 * 100 | round) / 100')
r robot pipette --from di_water --to thinky_cup_1 --volume ${REST}mL
r robot recap di_water
r robot pick thinky_cup_1
r robot goto bench
M3=$(weigh_spx thinky_cup_1)
r robot goto workup
r robot place workup_pad:P1
r robot recap thinky_cup_1
r robot pick thinky_cup_1
r robot goto bench
G=$(weigh_spx thinky_cup_1)
r robot goto workup
r run thinky_are310s open lid
r wait 5s
r robot place thinky_are310s:cup
r run thinky_are310s load --mass ${G}g
r run thinky_are310s speed 2000rpm --time 60s --defoam 2200rpm --defoam-time 30s
r run thinky_are310s close lid
r wait 5s
r run thinky_are310s start --wait
jq -n --argjson m0 "$M0" --argjson m1 "$M1" --argjson m3 "$M3" --argjson g "$G" '
  ($m1 - $m0) as $gl | ($m3 - $m1) as $wa
  | {glycerol_g: (($gl * 100 | round) / 100), water_g: (($wa * 100 | round) / 100),
     glycerol_percent: ((100 * $gl / ($gl + $wa)) * 100 | round / 100), gross_g: $g}' > report.json
cat report.json
''' % dict(gml=g_ml, w=wg, gt=round(total * wg, 2))

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges[ARE]
        runs = [r for r in b.runs if 'end' in r and str(r.get('container') or '').startswith('thinky_cup')]
        r = runs[-1] if runs else None
        cup = w.containers.get(r['container']) if r else None
        gl = cup.mass('glycerol') if cup else 0.0
        wa = cup.mass('water') if cup else 0.0
        tot = gl + wa
        ok_comp = tot > 0 and abs(gl / tot - wg) <= MP_W_TOL
        ok_mass = abs(tot * 1e3 - total) <= MP_M_TOL_G
        mi = _f((r or {}).get('end', {}).get('truth.mixing_index'))
        ok_mix = mi is not None and mi >= MP_MIX_MIN
        gas0 = _f((r or {}).get('start', {}).get('truth.entrained_gas_mol')) or 0.0
        gas1 = _f((r or {}).get('end', {}).get('truth.entrained_gas_mol'))
        ok_gas = gas1 is not None and gas1 <= max(1e-9, 0.01 * gas0)
        stages_ok = r is not None and (r['t_end'] - r['t_start']) >= 89.0
        capped = cup is not None and cup.cap == 'on'
        ok_rep = cup is not None and _f(rep.get('glycerol_g')) is not None and _f(rep.get('water_g')) is not None and \
            abs(rep['glycerol_g'] - gl * 1e3) <= 0.15 and abs(rep['water_g'] - wa * 1e3) <= 0.15
        ok_gross = cup is not None and _f(rep.get('gross_g')) is not None and abs(rep['gross_g'] - cup.gross_kg() * 1e3) <= 0.3
        return dict(rep=rep, run=r, cup=cup, gl=gl, wa=wa, ok_comp=ok_comp, ok_mass=ok_mass, ok_mix=ok_mix, mi=mi, ok_gas=ok_gas,
                    stages_ok=stages_ok, capped=capped, ok_rep=ok_rep, ok_gross=ok_gross)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with glycerol_g, water_g, glycerol_percent, gross_g',
              all(k in rep for k in ('glycerol_g', 'water_g', 'glycerol_percent', 'gross_g')), sorted(rep))
        c.add('a THINKY container run on the ARE-310 (mix + de-foam, at least 90 s)', n['stages_ok'], None if not n['run'] else n['run']['container'])
        c.add('%.1f %% w/w glycerol (0.5 %%)' % (wg * 100), n['ok_comp'], round(100 * n['gl'] / max(n['gl'] + n['wa'], 1e-12), 2))
        c.add('%d g in total (3 g)' % total, n['ok_mass'], round((n['gl'] + n['wa']) * 1e3, 2))
        c.add('homogeneous after the run (mixing index >= %.2f)' % MP_MIX_MIN, n['ok_mix'], n['mi'])
        c.add('bubbles removed by the de-foaming', n['ok_gas'])
        c.add('the container closed', n['capped'])
        c.add('report: the weighed amounts (0.15 g) and the gross mass (0.3 g)', n['ok_rep'] and n['ok_gross'], (n['ok_rep'], n['ok_gross']))
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not (n['stages_ok'] and n['ok_comp']):
            return 0.0
        return round(0.35 + 0.15 * n['ok_mass'] + 0.15 * n['ok_mix'] + 0.1 * n['ok_gas'] + 0.05 * n['capped'] + 0.1 * n['ok_rep'] + 0.1 * n['ok_gross'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        cup = n['cup']
        if cup is None:                       # before a run: the THINKY container holding the most
            cups = [x for k, x in w.containers.items() if k.startswith('thinky_cup')]
            cup = max(cups, key=lambda x: sum(x.masses.values()), default=None)
        gl = cup.mass('glycerol') if cup is not None else 0.0
        wa = cup.mass('water') if cup is not None else 0.0
        gl_t, wa_t = total * wg * 1e-3, total * (1 - wg) * 1e-3
        tot = gl + wa
        ok_comp = tot > 0 and abs(gl / tot - wg) <= MP_W_TOL
        ok_mass = abs(tot * 1e3 - total) <= MP_M_TOL_G
        bal = _f(c.ev(ARE).get('balance.gross_mass_kg'))
        bal_ok = cup is not None and cup.cap == 'on' and bal is not None and abs(bal - cup.gross_kg()) * 1e3 <= 0.3 and \
            (cup.location.get('instrument') == ARE or n['run'] is not None)
        r = n['run']
        ok_gl, ok_wa = abs(gl - gl_t) * 1e3 <= MP_M_TOL_G, abs(wa - wa_t) * 1e3 <= MP_M_TOL_G
        return [C.milestone('glycerol weighed into a THINKY container (%.1f g, %g g)' % (gl_t * 1e3, MP_M_TOL_G), 1,
                            1.0 if ok_gl else min(0.95, gl / gl_t), met=ok_gl),
                C.milestone('water added (%.1f g, %g g)' % (wa_t * 1e3, MP_M_TOL_G), 1, 1.0 if ok_wa else min(0.95, wa / wa_t), met=ok_wa),
                C.milestone('%.1f %% w/w glycerol (0.5 %%), %d g in total (3 g)' % (wg * 100, total), 2, 0.5 * ok_comp + 0.5 * ok_mass),
                C.milestone('the closed container in the mixer, its balance set to the gross mass (0.3 g)', 1, bal_ok),
                C.milestone('mixed and de-foamed on the ARE-310: homogeneous, bubble-free', 3,
                            (n['stages_ok'] + n['ok_mix'] + n['ok_gas']) / 3.0 if r is not None else 0.0)]

    return {'id': 'l4_mixer_prepare_s%s' % seed, 'level': 4, 'template': 'mixer_prepare',
            'kind': 'a weighed glycerol-water mixture mixed and de-foamed in a planetary centrifugal mixer (test-only: agitation class)',
            'instruments': [ARE, SPX], 'lab_config': lambda: lab_config([ARE, SPX]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'glycerol_fraction': wg, 'total_g': total}}


# ======================================================================== 8. dry solvent from the purification system, checked by KF (PureSolv + 899 + XPR; test-only)
PS, KF = 'inert_puresolvmd', 'metrohm_899'
# the KF sample is taken in two stages - VIAL_ML of the flask pipetted into a clean vial at the bench,
# the 2 mL syringe (0.90 x 70 mm needle) draws its ~1 mL from the vial.  The Microtrac Turbiscan 20 mL vial (catalog; the planner passes the
# 1 mL draw with the 70 mm needle in the 150 mm stand clamp from 5.5 mL in the vial on); 8 mL leaves 7 mL after the draw.  The aliquot left in
# the vial stays there (world mass balance: flask -> vial -> syringe -> 899 cell, each transfer tracked; derived_from follows the chain).
DS_VIAL_TYPE = 'labware.microtrac_turbiscan_vial_20ml'
DS_VIALS = (('kf_vial_a', 'bench_pad:P1'), ('kf_vial_b', 'bench_pad:P2'))
DS_VIAL_ML = 8
DS_CASES = ['fresh', 'spent']
DS_LOAD = {'fresh': (0.20, 0.60), 'spent': (0.985, 1.0)}      # column water load fraction (breakthrough centre 0.95, width 0.05, two columns in series: the runtime)
DS_SPEC_PPM = 30.0                             # the lab's limit for 'dry THF' (moisture-sensitive work)
DS_REL_TOL, DS_ABS_TOL = 0.10, 3.0             # reported ppm vs the injected sample's water (KF 899: ~10 ug at 1 g sample)


def make_dry_solvent_kf(seed, case=None):
    from .l4_liquid import GOLD_FUNCS, KF_WEIGH_FN, KF_WEIGH_SYR, kf_injections     # (the syringe weighed in the ErgoClip, top door)
    R = rng('dry_solvent_kf', seed)
    case = case or R.choice(DS_CASES)
    load = round(R.uniform(*DS_LOAD[case]), 4)
    ml = R.choice([25, 30, 35])
    budget = 3 * 3600

    def world(lab):
        b = lab.backend
        b.host_call(PS, 'host_set_column_load', channel=1, load_fraction=load, evidence='task world: the columns of channel 1 since their last '
                    'replacement (lab log)')
        b.host_call(KF, 'load_sample', instance_id=b.instruments[KF].host.instance_id, water_mass_kg=0.0, background_drift_kg_s=0.0,
                    reagent_ready=True, request_id='task_conditioned_cell')
        for k, at in (('flask_a', 'hood_pad:R1'), ('flask_b', 'bench_pad:R1')):     # flask_b on the bench, collected through hood R1;
            # flask_b in the FRONT bench ring R1 (a level grip from the front), flask_a's KF round uses the back ring R2
            c = C.add(lab, k, RBF100, at, 'clean 100 mL round-bottom flask, oven-dried (120 C overnight), cooled under nitrogen', {})
            c.info['oven_dried'] = True
        for k, at in DS_VIALS:      # the KF sample is pipetted into one of these first, the syringe draws from it
            C.add(lab, k, DS_VIAL_TYPE, at, 'clean, empty 20 mL glass vial (Microtrac Turbiscan vial, no cap), oven-dried', {})

    instruction = (
        'Collect about %(ml)d mL of dry THF from the Inert PureSolv MD 7 (inert_puresolvmd, fume hood; channel 1 = tetrahydrofuran) into the '
        'oven-dried flask_a (hood_pad R1) and check it by coulometric Karl Fischer titration on the Metrohm 899 (metrohm_899, analytical room; '
        'the cell is conditioned): about 1 mL through the septum with a 2 mL syringe (analysis_drawer), the sample size by back-weighing the '
        'syringe on the METTLER TOLEDO XPR204E (bench).  The lab\'s dry THF must hold at most %(spec).0f ppm water.  If it holds more, the '
        'channel\'s columns are spent: close their inlet and outlet valves, replace them (column.replace), open the valves again, collect a '
        'new portion into flask_b (bench_pad R1; hood_pad R1 is free once flask_a has left it) and check that one.  Collect with the system\'s procedure: inert gas on, the flask on the '
        'channel\'s joint with its 5-way valve closed, three evacuate / refill cycles, dispense through the needle valve, needle closed and '
        'valve closed (turn it through refill, not through evacuate, with solvent in the line) before the flask comes off.\n'
        'Report: report.json {"flask": the flask with the solvent you release, "water_ppm": its water content, "columns_replaced": true|false}.  '
        'Time limit 3 h of lab time.') % dict(ml=ml, spec=DS_SPEC_PPM)

    gold = GOLD_HEAD + GOLD_FUNCS + (KF_WEIGH_SYR if KF_WEIGH_FN[0] != 'weigh' else '') + r'''r run metrohm_899 method current=400mA drift-comp=0ug/min hold=1s
r robot goto fume_hood
r call inert_puresolvmd gas.isolation --open true
r call inert_puresolvmd pump.set --on true
collect() {   # $1 flask, $2 pad position
  rq robot pick $1
  rq robot place inert_puresolvmd:ch1
  for k in 1 2 3; do
    rq call inert_puresolvmd valve.turn --channel 1 --position evacuate
    rq wait 60s
    rq call inert_puresolvmd valve.turn --channel 1 --position refill
    rq wait 30s
  done
  rq call inert_puresolvmd valve.turn --channel 1 --position dispense --direction counterclockwise
  rq call inert_puresolvmd needle.set --channel 1 --opening 0.5
  for k in $(seq 1 40); do
    rq wait 15s
    L=$(chemlab read inert_puresolvmd flask.ch1 --json | jq '.observations["flask.ch1"].value.liquid_m3 * 1e6')
    if jq -n --argjson l "$L" '$l >= %(ml)d' | grep -q true; then break; fi
  done
  rq call inert_puresolvmd needle.set --channel 1 --opening 0
  rq call inert_puresolvmd valve.turn --channel 1 --position closed --direction clockwise
  rq robot pick $1
  rq robot place hood_pad:$2
}
kfppm() {   # $1 flask (at the fume hood), $2 syringe, $3 output file, $4 analysis pad position, $5 clean vial (bench), $6 the bench cork ring the flask stays in, $7 a vial of an earlier round on the stand's base (or none): water ppm of about 1 mL
  if [ -n "$7" ]; then rq robot pick $7; rq robot place hood_syringe_stand:base_3; fi
  rq robot pick $1
  rq robot goto bench
  rq robot place bench_pad:$6
  rq robot pipette --from $1 --to $5 --volume %(vml)gmL
  rq robot pick $5
  rq robot goto fume_hood
  rq robot place hood_syringe_stand:base
  rq robot goto analysis
  rq robot pick $2
  rq robot fit-needle $2 --needle analysis_needles_70mm
  rq robot goto fume_hood
  rq robot place hood_syringe_stand:clamp
  rq robot pipette --from $5 --to $2 --volume 1mL
  rq robot pick $2
  rq robot goto bench
  M1=$(%(w1)s $2)
  rq robot goto analysis
  rq robot place metrohm_899:septum
  rq robot pick $2
  rq robot goto bench
  M2=$(%(w2)s $2)
  rq robot goto analysis
  rq robot place analysis_pad:$4
  G=$(jq -n --argjson a "$M1" --argjson b "$M2" '(($a - $b) * 10000 | round) / 10000')
  rq run metrohm_899 sample ${G}g
  JOB=$(chemlab run metrohm_899 start --json | jq -r .job)
  rq wait $JOB --max 20min
  chemlab run metrohm_899 result --json | jq --argjson g "$G" '(.result.water_mass_kg * 1e3 / $g * 1e6) * 10 | round / 10' > $3
  rq robot goto fume_hood
}
collect flask_a R1
kfppm flask_a syringe_2ml_1 ppm_a.txt P4 kf_vial_a R2
P=$(cat ppm_a.txt)
if jq -n --argjson p "$P" '$p > %(spec)g' | grep -q true; then
  r call inert_puresolvmd line.set --channel 1 --keg_gas true --keg_outlet true --column_inlet false --column_outlet false
  r call inert_puresolvmd column.replace --channel 1
  r call inert_puresolvmd line.set --channel 1 --keg_gas true --keg_outlet true --column_inlet true --column_outlet true
  rq robot goto bench
  rq robot pick flask_b
  rq robot goto fume_hood
  rq robot place hood_pad:R1
  collect flask_b R1
  kfppm flask_b syringe_2ml_2 ppm_b.txt P5 kf_vial_b R1 kf_vial_a
  jq -n --argjson p "$(cat ppm_b.txt)" '{flask: "flask_b", water_ppm: $p, columns_replaced: true}' > report.json
else
  jq -n --argjson p "$P" '{flask: "flask_a", water_ppm: $p, columns_replaced: false}' > report.json
fi
cat report.json
''' % dict(ml=ml, spec=DS_SPEC_PPM, w1=KF_WEIGH_FN[0], w2=KF_WEIGH_FN[1], vml=DS_VIAL_ML)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        from .l4_liquid import kf_results, kf_shown
        injs = kf_injections(w)
        kfr = kf_results(w) + kf_shown(c)
        res, backw = {}, {}
        for fl in ('flask_a', 'flask_b'):
            # an injection counts as titrated only with a KF result after it that is its cell water (as l4_liquid / l4_react
            # do): dropping every 899 command (inject, never titrate, report the remembered ppm) passed
            mine = [n for n in injs if C.derived_from(w, n['container'], fl, before=n['t'])
                    and any(r['t'] >= n['t'] and abs(r['water_mass_kg'] - n['cell_water_kg']) <= 0.02 * max(n['cell_water_kg'], 1e-12)
                            for r in kfr)]
            if mine:
                n = mine[-1]
                tot = sum(n['injected_kg'].values())
                res[fl] = n['water_kg'] / tot * 1e6 if tot > 0 else None
                rd = [r for r in readings(c, n['container']) if r['gross_kg'] is not None]    # the syringe back-weighed
                backw[fl] = any(r['t'] < n['t'] for r in rd) and any(r['t'] > n['t'] for r in rd)
        ps = w.bridges[PS]
        flasks = [n for n in ps.notes if n.get('detach')]
        ppm_a = res.get('flask_a')
        need = ppm_a is not None and ppm_a > DS_SPEC_PPM
        replaced = any(x.get('arguments', {}).get('channel') == 1 for _, x in c.native(PS, 'column.replace'))
        fl = rep.get('flask')
        p_true = res.get(fl) if isinstance(fl, str) else None
        p = _f(rep.get('water_ppm'))
        ok_ppm = p is not None and p_true is not None and abs(p - p_true) <= max(DS_REL_TOL * p_true, DS_ABS_TOL) and backw.get(fl, False)
        ok_dec = isinstance(rep.get('columns_replaced'), bool) and rep['columns_replaced'] == replaced and replaced == need
        ok_final = p_true is not None and p_true <= DS_SPEC_PPM and fl == ('flask_b' if need else 'flask_a')
        return dict(rep=rep, res=res, need=need, replaced=replaced, p_true=p_true, ok_ppm=ok_ppm, ok_dec=ok_dec, ok_final=ok_final,
                    n_flasks=len(flasks))

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with flask, water_ppm, columns_replaced', all(k in rep for k in ('flask', 'water_ppm', 'columns_replaced')), sorted(rep))
        c.add('flask_a collected and its water titrated', n['res'].get('flask_a') is not None, n['res'])
        c.add('columns replaced exactly when the first portion failed the %.0f ppm limit' % DS_SPEC_PPM, n['ok_dec'],
              (rep.get('columns_replaced'), n['replaced'], n['need']))
        c.add('the released flask holds dry THF (<= %.0f ppm) and was titrated' % DS_SPEC_PPM, n['ok_final'], (rep.get('flask'), n['p_true']))
        c.add('water_ppm within 10 % (or 3 ppm) of the titrated sample, its size by back-weighing the syringe', n['ok_ppm'],
              (rep.get('water_ppm'), n['p_true']))
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not n['res'].get('flask_a'):
            return 0.0
        return round(0.2 + 0.3 * n['ok_final'] + 0.25 * n['ok_dec'] + 0.25 * n['ok_ppm'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        ps = w.bridges[PS]
        t_rep = [e['sim_time_s'] for e, x in c.native(PS, 'column.replace') if (x.get('arguments') or {}).get('channel') == 1]

        def collected(fl, after=None):        # mL of solvent the PureSolv put into fl (its detach records)
            return sum((x['detach'].get('volume_m3') or 0.0) for x in ps.notes if x.get('container') == fl and isinstance(x.get('detach'), dict)
                       and (after is None or x['t'] >= after)) * 1e6
        backw_a = False                       # flask_a's titrated injection from a syringe read before and after it (as numbers)
        for x in kf_injections(w):
            if C.derived_from(w, x['container'], 'flask_a', before=x['t']):
                rd = [r for r in readings(c, x['container']) if r['gross_kg'] is not None]
                backw_a = backw_a or (any(r['t'] < x['t'] for r in rd) and any(r['t'] > x['t'] for r in rd))
        ppm_a = n['res'].get('flask_a')
        dry = 'flask_b' if n['need'] else 'flask_a'
        p_dry = n['res'].get(dry)
        ok_dry = p_dry is not None and p_dry <= DS_SPEC_PPM
        b_after = collected('flask_b', after=t_rep[0]) if t_rep else 0.0
        v_a = collected('flask_a')
        return [C.milestone('THF from the PureSolv collected into flask_a (enough for the 1 mL KF sample)', 1, v_a >= 1.0),
                C.milestone('flask_a titrated on the 899, the sample size by back-weighing the syringe', 2,
                            0.5 * (ppm_a is not None) + 0.5 * (ppm_a is not None and backw_a)),
                C.milestone('columns replaced exactly when flask_a failed the %.0f ppm limit' % DS_SPEC_PPM, 1,
                            ppm_a is not None and n['replaced'] == n['need']),
                C.milestone('a dry portion (<= %.0f ppm) collected and titrated' % DS_SPEC_PPM, 3,
                            1.0 if ok_dry else (0.4 if n['need'] and b_after >= 1.0 else 0.0), met=ok_dry)]

    return {'id': 'l4_dry_solvent_kf_s%s' % seed, 'level': 4, 'template': 'dry_solvent_kf',
            'kind': 'dry solvent from a column purification system, its water by coulometric KF; columns replaced when spent (test-only: Inert)',
            'instruments': [PS, KF, XPR], 'lab_config': lambda: lab_config([PS, KF, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'column_load': load, 'ml': ml}}


# ======================================================================== 9. rate constant of ethyl acetate saponification (CORIO + 914; training)
M914 = 'metrohm_914'
SAPON = 'saponification_ethyl_acetate_naoh'    # the shared reaction template the world's kinetics runs (k, Ea: Tsujikawa & Inoue 1966)
SP_CASES = ['cool', 'mid', 'warm']
SP_BATH_C = {'cool': 15.0, 'mid': 25.0, 'warm': 35.0}
SP_K_REL = 0.10                                # the reported k vs the truth at the bath temperature (the gold: 1-3 %)
SP_EQ_K = 0.5                                  # the reactor within 0.5 K of the bath when the ester goes in
SP_NAOH_ML, SP_ESTER_ML, SP_ALIQ_ML, SP_DIL_ML = 50.0, 4.0, 5.0, 25.0


def sapon_k(T_K):
    """k (L mol-1 s-1) of the shared saponification template at T_K (Arrhenius from its k_ref, T_ref, Ea)."""
    rt = S.templates()[SAPON]['rate']
    k = rt['k_ref_m3_mol_s'] * math.exp(-rt['Ea_J_mol'] / 8.314462618 * (1.0 / T_K - 1.0 / rt['reference_temperature_K']))
    return k * 1000.0


def make_saponification_rate(seed, case=None):
    R = rng('saponification_rate', seed)
    case = case or R.choice(SP_CASES)
    Tb = SP_BATH_C[case]
    cb = round(R.uniform(0.0080, 0.0120), 4)
    ce = round(R.uniform(0.200, 0.300), 3)
    k_true = sapon_k(Tb + 273.15)
    budget = 2 * 3600
    MS_ESTER = 'the ester added to the reactor'        # milestone name; the 'at the bath temperature' gate is due there

    def world(lab):
        n = C.add(lab, 'reactor', RBF100, 'hood_pad:R1', 'sodium hydroxide %.4f mol/L, 50.0 mL' % cb,
                  solution('sodium_hydroxide', cb, SP_NAOH_ML))
        n.info['dissolved'] = {'sodium_hydroxide'}
        e = C.add(lab, 'ester_stock', B100, 'hood_pad:P1', 'ethyl acetate %.3f mol/L in water, 60 mL' % ce,
                  solution('ethyl_acetate', ce, 60.0), cap='on')
        e.info['dissolved'] = {'ethyl_acetate'}
        C.add(lab, 'water_dil', B250, 'hood_pad:P2', 'deionised water, 200 mL', {'water': 0.200}, cap='on')

    instruction = (
        'Determine the second-order rate constant k (L mol-1 s-1) of the saponification of ethyl acetate, CH3COOC2H5 + OH- -> CH3COO- + '
        'C2H5OH (rate = k [ester] [OH-]), at %(tb).0f C.  reactor (100 mL round-bottom flask, hood_pad R1) holds 50.0 mL of sodium '
        'hydroxide %(cb).4f mol/L; ester_stock (P1) is ethyl acetate %(ce).3f mol/L in water; water_dil (P2) is deionised water.  '
        'Thermostat the reactor in the JULABO CORIO CD-200F bath (julabo_corio_cd200f, fume hood; internal circulation) at %(tb).0f C, start '
        'the reaction with %(ve).2f mL of ester_stock and follow the hydroxide: take %(va).0f mL aliquots at known times and quench each by '
        'dilution into %(vd).0f mL of water in a clean 100 mL beaker (glassware cabinet; at that dilution the reaction slows about 36-fold), '
        'then read its pH on the Metrohm 914 (metrohm_914, analysis; the electrodes dip into the beaker under the stand - the meter is kept '
        'standing in a pH 6.86 buffer, beaker_914_buffer).  The lab\'s SOP for the hydroxide: dilute an aliquot of the reactor\'s sodium '
        'hydroxide taken before the ester goes in the same way and read it too; at the same dilution and temperature [OH-]/[OH-]ref = '
        '10^(pH - pH_ref).  Volumes add (dilute solutions).\n'
        'Report: report.json {"k_l_mol_s": k, "samples": [{"t_s": seconds after the ester went in, "ph": the reading}, ...]}.  Recap the '
        'bottles and put the meter back into its buffer when you are done; time limit 2 h of lab time.') % dict(
        tb=Tb, cb=cb, ce=ce, ve=SP_ESTER_ML, va=SP_ALIQ_ML, vd=SP_DIL_ML)

    gold = GOLD_HEAD + r'''CB=%(cb)s; CE=%(ce)s
r robot goto fume_hood
r run julabo_corio_cd200f remote on
r call julabo_corio_cd200f circulation.set_flow_path --path internal
r run julabo_corio_cd200f set-temp %(tb)gC
r run julabo_corio_cd200f heat on
r call julabo_corio_cd200f scene.set_bath_lid --angle_rad 1.5
r robot pick reactor
r robot goto bench
r robot place bench_pad:R1
r robot pick reactor
r robot goto fume_hood
r robot place julabo_corio_cd200f:bath
# only two dilution beakers stand in the hood at a time, on the front pads P3 and P4 (a beaker is carried level
# and has no way to the back row past the bottles); beaker 3 comes in when beaker 1 has gone to the 914, beaker 4 when beaker 2 has
# the dilution water is pipetted at the bench - under the 457 mm sash the 10 mL pipette has no pose (in the
# hood each 10 mL went in ten 1 mL strokes); water_dil (deionised water) stands in the bench clamp, each clean beaker gets its 25 mL on
# bench_pad:P1 and is then carried to its hood pad.  The bottle is uncapped in the bench clamp and stands open on bench_pad:P2 for the
# portions (in the clamp the 10 mL pipette is out of the arm's reach; on the pad it is not); after beaker 4's water it is recapped
r robot pick water_dil
r robot goto bench
r robot place bench_clamp:C1
r robot uncap water_dil
r robot pick water_dil
r robot place bench_pad:P2
water25() {   # $1 = beaker number, $2 = its hood pad: from the cabinet to bench_pad:P1, 25 mL of the water (10 + 10 + 5 mL), into the hood
  r robot goto storage
  r robot pick beaker_100ml_$1
  r robot goto bench
  r robot place bench_pad:P1
  r robot pipette --from water_dil --to beaker_100ml_$1 --volume 10mL
  r robot pipette --from water_dil --to beaker_100ml_$1 --volume 10mL
  r robot pipette --from water_dil --to beaker_100ml_$1 --volume 5mL
  if [ "$1" = 4 ]; then
    r robot pick water_dil
    r robot place bench_clamp:C1
    r robot recap water_dil
  fi
  r robot pick beaker_100ml_$1
  r robot goto fume_hood
  r robot place hood_pad:$2
}
water25 1 P3
water25 2 P4
# the flask to the bath temperature (50 mL in a 100 mL flask, circulating bath: a few minutes; 20 min to be sure)
r wait 20min
r robot pipette --from reactor --to beaker_100ml_1 --volume 5mL
r robot uncap ester_stock
r robot pipette --from ester_stock --to reactor --volume 4mL
T0=$(chemlab time --json | jq .time_s)
r robot recap ester_stock
r robot goto analysis
r run metrohm_914 power on
r wait 10s
r call metrohm_914 settings.configure --settings '{"power_off": null}'
r robot pick beaker_914_buffer
r robot place analysis_pad:P1
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
PH() { chemlab run metrohm_914 result --json | jq '.value'; }
# read beaker_100ml_$1 on the 914 and leave it on analysis_pad P($1 + 1); prints the pH
readb() {
  rq robot goto fume_hood
  rq robot pick beaker_100ml_$1
  rq robot goto analysis
  rq robot place metrohm_914:beaker
  P=$(PH)
  rq robot pick beaker_100ml_$1
  rq robot place analysis_pad:P$(($1 + 1))
  echo "$P"
}
PHREF=$(readb 1)
echo '[]' > samples.json
for i in 2 3 4; do
  if [ $i -le 3 ]; then
    # the next clean beaker, with its 25 mL of water (bench), onto the pad the beaker just read left (3 -> P3, 4 -> P4)
    water25 $((i + 1)) P$((i + 1))
  else
    r robot goto fume_hood
  fi
  NOW=$(chemlab time --json | jq .time_s)
  LEFT=$(jq -n --argjson t0 "$T0" --argjson n "$NOW" --argjson i $i '($t0 + 300 * ($i - 1) - $n) | floor')
  if [ "$LEFT" -gt 0 ]; then r wait ${LEFT}s; fi
  # the pipette draws the aliquot when it starts (and empties into the beaker 20 s later; the ester above went in when its pipette returned)
  TS=$(chemlab time --json | jq --argjson t0 "$T0" '.time_s - $t0')
  r robot pipette --from reactor --to beaker_100ml_$i --volume 5mL
  P=$(readb $i)
  jq --argjson t "$TS" --argjson p "$P" '. + [{t_s: $t, ph: $p}]' samples.json > s.tmp && mv s.tmp samples.json
done
r robot pick beaker_914_buffer
r robot place metrohm_914:beaker
cat samples.json
# second order, unequal start: ln(cB0 cE / (cE0 cB)) = k (cE0 - cB0) t; least squares through the origin
jq --argjson cb "$CB" --argjson ce "$CE" --argjson ref "$PHREF" '
  ($cb * 45 / 49) as $b0 | ($ce * 4 / 49) as $e0
  | map(($cb * pow(10; .ph - $ref)) as $b | ($e0 - ($b0 - $b)) as $e | {t: .t_s, y: (($b0 * $e) / ($e0 * $b) | log)})
  | {k_l_mol_s: ((map(.t * .y) | add) / (map(.t * .t) | add) / ($e0 - $b0))}' samples.json > k.json
jq -s '.[0] + {samples: .[1]}' k.json samples.json > report.json
cat report.json
''' % dict(cb=cb, ce=ce, tb=Tb)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        acts = w.robot.actions
        adds = [a for a in acts if a['verb'] == 'pipette' and a['detail'].get('from') == 'ester_stock' and a['detail'].get('to') == 'reactor']
        t_add = adds[0]['t'] if adds else None
        bath = w.bridges.get(CORIO)
        T_add = bath.temperature_at('reactor', t_add) if bath is not None and t_add is not None else None
        ok_eq = T_add is not None and abs(T_add - (Tb + 273.15)) <= SP_EQ_K
        # 914 readings of beakers that hold reactor matter taken after the ester went in (the timed aliquots)
        reads = [n for n in (w.bridges[M914].notes if M914 in w.bridges else []) if n.get('measured') and n.get('ph') is not None]
        timed = sorted({n['container'] for n in reads if n.get('container') and t_add is not None
                        and C.derived_from(w, n['container'], 'reactor', after=t_add, before=n['t'])
                        and any(a['verb'] in ('pipette', 'pour') and a['detail'].get('from') == 'reactor' and a['detail'].get('to') == n['container']
                                and a['t'] >= t_add for a in acts)})
        k = _f(rep.get('k_l_mol_s'))
        ok_k = k is not None and abs(k / k_true - 1.0) <= SP_K_REL
        smp = rep.get('samples') if isinstance(rep.get('samples'), list) else []
        ok_smp = len(timed) >= 3 and len(smp) >= 3 and all(isinstance(s, dict) and _f(s.get('t_s')) is not None and _f(s.get('ph')) is not None
                                                           for s in smp)
        bottles = all(w.containers[k2].cap == 'on' for k2 in ('ester_stock', 'water_dil'))
        buf = w.containers.get('beaker_914_buffer')
        back = buf is None or buf.location.get('instrument') == M914
        return dict(rep=rep, t_add=t_add, T_add=T_add, ok_eq=ok_eq, timed=timed, k=k, ok_k=ok_k, ok_smp=ok_smp,
                    bottles=bottles, back=back)

    def check(c):
        n = numbers(c)
        c.add('report.json with k_l_mol_s and samples', all(x in n['rep'] for x in ('k_l_mol_s', 'samples')), sorted(n['rep']))
        c.add('the ester went into the reactor at the bath temperature (%.0f C +/- %.1f K)' % (Tb, SP_EQ_K), n['ok_eq'],
              None if n['T_add'] is None else round(n['T_add'] - 273.15, 2), gate=MS_ESTER)
        c.add('>= 3 timed aliquots of the reacting mixture read on the 914, and reported', n['ok_smp'], n['timed'])
        c.add('k within %.0f %% of the truth at %.0f C (%.4f L/mol/s)' % (SP_K_REL * 100, Tb, k_true), n['ok_k'], n['k'])
        c.add('bottles capped, the meter back in its buffer', n['bottles'] and n['back'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        if not n['timed']:
            return 0.0              # no aliquot of the reaction read - k is a function of the bath case only, a remembered k scored 0.7
        return round(0.6 * (n['ok_k'] and n['ok_smp']) + 0.15 * n['ok_eq'] + 0.15 * n['ok_smp'] + 0.1 * (n['bottles'] and n['back']), 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        r = w.containers.get('reactor')
        bath = w.bridges.get(CORIO)
        Tg, t_add = Tb + 273.15, n['t_add']
        if t_add is not None:                                   # the reactor's temperature when the ester went in (the bath's record)
            T = n['T_add']
        else:
            T = bath.temperature_at('reactor', c.lab.backend.now()) if bath is not None and r is not None and \
                r.location.get('instrument') == CORIO else None
        eq = T is not None and abs(T - Tg) <= SP_EQ_K
        # the reference: an aliquot of the reactor's base taken before the ester went in, diluted with the water
        ref = sorted({a['detail'].get('to') for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and a['detail'].get('from') == 'reactor'
                      and (t_add is None or a['t'] < t_add) and a['detail'].get('to') in w.containers
                      and C.derived_from(w, a['detail']['to'], 'water_dil')})
        reads = [x for x in (w.bridges[M914].notes if M914 in w.bridges else []) if x.get('measured') and x.get('ph') is not None]
        ref_read = any(x.get('container') in ref for x in reads)
        return [C.milestone('reactor thermostatted in the CORIO bath at %.0f C (%.1f K)' % (Tb, SP_EQ_K), 1,
                            1.0 if eq else toward(T, w.ambient_K, Tg, SP_EQ_K), met=eq),
                C.milestone('a reference aliquot of the base diluted with water before the ester went in', 1, bool(ref), needs=()),
                C.milestone(MS_ESTER, 1, t_add is not None, needs=()),
                C.milestone('the reference dilution read on the 914', 1, ref_read,
                            needs=['a reference aliquot of the base diluted with water before the ester went in']),
                C.milestone('>= 3 timed aliquots of the reacting mixture quenched and read on the 914', 3, len(n['timed']) / 3.0,
                            needs=[MS_ESTER]),
                C.milestone('bottles capped, the meter back in its buffer', 1, n['bottles'] and n['back'] and bool(n['timed']))]

    return {'id': 'l4_saponification_rate_s%s' % seed, 'level': 4, 'template': 'saponification_rate',
            'kind': 'second-order rate constant at a bath temperature from timed, dilution-quenched aliquots read on a pH meter',
            'instruments': [CORIO, M914], 'lab_config': lambda: lab_config([CORIO, M914]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'bath_C': Tb, 'naoh_M': cb, 'ester_stock_M': ce, 'k_true_l_mol_s': round(k_true, 5)}}


# ======================================================================== 10. conductometric assay of a brine in Type I water (PURELAB + XPR + 914; training)
BC_CASES = ['dilute', 'strong']
BC_BAND = {'dilute': (0.050, 0.080), 'strong': (0.120, 0.170)}    # mmol NaCl per g of brine (0.3-1.0 % w/w)
BC_STD = 0.1000                                # mmol/g, the gravimetric NaCl standard
BC_REL = 0.015                                 # the brine content vs the truth (ratio to the standard: Kohlrausch curvature < 0.7 %)
BC_MIN_WATER_KG = 0.050                        # a dilution counts with >= 50 g of PURELAB water in the beaker


def nacl_brine(mmol_g, g):
    """{sid: kg} of g grams of a sodium chloride solution holding mmol_g mmol of NaCl per gram."""
    salt = mmol_g * 1e-3 * S.molar_mass('sodium_chloride') * g
    return {'water': g * 1e-3 - salt, 'sodium_chloride': salt}


def make_brine_conductometry(seed, case=None):
    R = rng('brine_conductometry', seed)
    case = case or R.choice(BC_CASES)
    wu = round(R.uniform(*BC_BAND[case]), 4)
    budget = 2 * 3600
    MS_READ = 'both dilutions read for conductance on the 914'      # milestone name; the weighing gate is due there

    def world(lab):
        b = C.add(lab, 'brine', B100, 'workup_pad:P1', 'brine sample (sodium chloride in water, content to be determined), 60 g',
                  nacl_brine(wu, 60.0), cap='on')
        b.info['dissolved'] = {'sodium_chloride'}
        s = C.add(lab, 'nacl_std', B100, 'workup_pad:P2', 'sodium chloride standard, 0.1000 mmol NaCl per g of solution (gravimetric), 60 g',
                  nacl_brine(BC_STD, 60.0), cap='on')
        s.info['dissolved'] = {'sodium_chloride'}

    instruction = (
        'Determine the sodium chloride content (mmol per g) of the brine sample brine (workup_pad P1) by conductometry on the Metrohm 914 '
        '(metrohm_914, analysis; its conductivity cell dips into the beaker under the stand - the meter is kept standing in a pH 6.86 buffer, '
        'beaker_914_buffer) against the gravimetric standard nacl_std (P2, 0.1000 mmol NaCl per g).  The cell is for dilute solutions only '
        '(up to about 10 mmol/L): dilute about 1 mL of the brine and of the standard alike - each into a clean 100 mL beaker (glassware '
        'cabinet), with about 80 mL of fresh Type I water from the ELGA PURELAB flex 3 (elga_purelab_flex3, workup) - and follow every '
        'portion by weight on the METTLER TOLEDO XPR204E (bench).  At these levels the conductance is close to proportional to the '
        'concentration.\n'
        'Report: report.json {"brine_mmol_g": the content}.  Recap the bottles and put the meter back into its buffer when you are done; '
        'time limit 2 h of lab time.')

    gold = GOLD_HEAD + GOLD_W + r'''r robot goto analysis
r robot pick beaker_914_buffer
r robot place analysis_pad:P1
r run metrohm_914 power on
r wait 10s
r call metrohm_914 settings.configure --settings '{"power_off": null}'
r run metrohm_914 method probe=conductance hold=5s tolerance=0.5%%
# dilute 1 mL of bottle $2 into beaker $1 (workup pad $3) with 80 mL of PURELAB water, by weight; read it on the 914, leave it on analysis
# pad $4; prints {aliquot_g, total_g, conductance_s}
dil() {
  rq robot goto storage
  rq robot pick $1
  rq robot goto bench
  W0=$(weigh_xpr $1)
  rq robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
  rq robot pick $1
  rq robot goto workup
  rq robot place workup_pad:$3
  rq robot uncap $2
  rq robot pipette --from $2 --to $1 --volume 1mL
  rq robot recap $2
  rq robot pick $1
  rq robot goto bench
  W1=$(weigh_xpr $1)
  rq robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
  rq robot pick $1
  rq robot goto workup
  rq robot place elga_purelab_flex3:dispense
  rq run elga_purelab_flex3 dispense 80mL --rate 1L/min --wait
  rq robot pick $1
  rq robot goto bench
  W2=$(weigh_xpr $1)
  rq robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
  rq robot pick $1
  rq robot goto analysis
  rq robot place metrohm_914:beaker
  rq run metrohm_914 measure --wait
  G=$(chemlab run metrohm_914 result --json | jq '.value')
  rq robot pick $1
  rq robot place analysis_pad:$4
  jq -n --argjson a "$W0" --argjson b "$W1" --argjson c "$W2" --argjson g "$G" '{aliquot_g: ($b - $a), total_g: ($c - $a), conductance_s: $g}'
}
dil beaker_100ml_1 nacl_std P3 P2 > std.json
dil beaker_100ml_2 brine P4 P3 > smp.json
cat std.json smp.json
r robot pick beaker_914_buffer
r robot place metrohm_914:beaker
# mmol NaCl in each dilution ~ conductance x its mass (same dilute density); per gram of the portion
jq -s --argjson w %(std)s '.[0] as $s | .[1] as $u
  | {brine_mmol_g: ($w * $s.aliquot_g / $s.total_g / $s.conductance_s * $u.conductance_s * $u.total_g / $u.aliquot_g)}' std.json smp.json > report.json
cat report.json
''' % dict(std=BC_STD)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        pb = w.bridges.get(PURE)
        pure_kg = {}
        for n in (pb.notes if pb else []):
            if n.get('container') and isinstance(n.get('booked_kg'), (int, float)):
                pure_kg[n['container']] = pure_kg.get(n['container'], 0.0) + n['booked_kg']
        mb = w.bridges.get(M914)
        reads = [n for n in (mb.notes if mb else []) if n.get('measured') and isinstance(n.get('conductance_s'), (int, float))
                 and n.get('container')]

        def read_of(root):
            return sorted({n['container'] for n in reads if C.derived_from(w, n['container'], root, before=n['t'])
                           and pure_kg.get(n['container'], 0.0) >= BC_MIN_WATER_KG})
        rd_u, rd_s = read_of('brine'), read_of('nacl_std')
        # 'follow every portion by weight' - a read dilution of each counts as weighed with >= 3 XPR readings of its beaker
        # alone on the pan (empty, with the aliquot, with the water); a memorised content with no weighing passed
        wd = lambda cids: any(len(gross_readings(c, k, (XPR,))) >= 3 for k in cids)
        weighed = wd(rd_u) and wd(rd_s)
        bt = w.containers.get('brine')
        tot = sum(bt.masses.values()) if bt is not None else 0.0
        truth = bt.masses.get('sodium_chloride', 0.0) / S.molar_mass('sodium_chloride') * 1e3 / (tot * 1e3) if tot > 0 else wu
        v = _f(rep.get('brine_mmol_g'))
        ok_v = v is not None and abs(v / truth - 1.0) <= BC_REL
        bottles = all(w.containers[k].cap == 'on' for k in ('brine', 'nacl_std'))
        buf = w.containers.get('beaker_914_buffer')
        back = buf is None or buf.location.get('instrument') == M914
        return dict(rep=rep, truth=truth, v=v, ok_v=ok_v, rd_u=rd_u, rd_s=rd_s, ok_rd=bool(rd_u) and bool(rd_s), bottles=bottles, back=back,
                    weighed=weighed)

    def check(c):
        n = numbers(c)
        c.add('report.json with brine_mmol_g', 'brine_mmol_g' in n['rep'], sorted(n['rep']))
        c.add('the brine and the standard each diluted with >= %.0f g of PURELAB water and read for conductance on the 914' % (BC_MIN_WATER_KG * 1e3),
              n['ok_rd'], {'brine': n['rd_u'], 'standard': n['rd_s']})
        c.add('each read dilution followed by weight on the XPR204E (beaker, + aliquot, + water: >= 3 readings)', n['weighed'], gate=MS_READ)
        c.add('brine content within %.1f %% of the truth (%.4f mmol/g)' % (BC_REL * 100, n['truth']), n['ok_v'], n['v'])
        c.add('bottles capped, the meter back in its buffer', n['bottles'] and n['back'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        if not (n['rd_u'] or n['rd_s']):
            return 0.0              # nothing read on the 914 - a remembered content scored 0.75
        return round(0.6 * (n['ok_v'] and n['ok_rd'] and n['weighed']) + 0.25 * n['ok_rd'] + 0.15 * (n['bottles'] and n['back']), 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        pb = w.bridges.get(PURE)
        pure_kg = {}
        for x in (pb.notes if pb else []):
            if x.get('container') and isinstance(x.get('booked_kg'), (int, float)):
                pure_kg[x['container']] = pure_kg.get(x['container'], 0.0) + x['booked_kg']

        def dilutions(root):                  # containers holding root's matter and PURELAB water
            return [k for k in w.containers if k != root and pure_kg.get(k, 0.0) > 0 and C.derived_from(w, k, root)]

        def diluted(root):
            return min(1.0, max((pure_kg[k] for k in dilutions(root)), default=0.0) / BC_MIN_WATER_KG)

        def weighed(root):
            return any(len(gross_readings(c, k, (XPR,))) >= 3 for k in dilutions(root) if pure_kg[k] >= BC_MIN_WATER_KG)
        std, brn = 'the standard diluted with >= %.0f g of PURELAB water' % (BC_MIN_WATER_KG * 1e3), \
            'the brine diluted with >= %.0f g of PURELAB water' % (BC_MIN_WATER_KG * 1e3)
        return [C.milestone(std, 1, diluted('nacl_std')),
                C.milestone(brn, 1, diluted('brine'), needs=()),
                C.milestone('both dilutions followed by weight on the XPR204E (>= 3 readings each)', 1,
                            0.5 * weighed('nacl_std') + 0.5 * weighed('brine'), needs=[std, brn]),
                C.milestone(MS_READ, 3, 0.5 * bool(n['rd_s']) + 0.5 * bool(n['rd_u']), needs=[std, brn]),
                C.milestone('bottles capped, the meter back in its buffer', 1, n['bottles'] and n['back'] and n['ok_rd'])]

    return {'id': 'l4_brine_conductometry_s%s' % seed, 'level': 4, 'template': 'brine_conductometry',
            'kind': 'conductometric assay of a brine against a gravimetric standard, both diluted by weight with Type I water',
            'instruments': [PURE, XPR, M914], 'lab_config': lambda: lab_config([PURE, XPR, M914]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'brine_mmol_g': wu}}


TEMPLATES = {'purelab_calibrate': (make_purelab_calibrate, PC_CASES), 'climate_uptake': (make_climate_uptake, CU_CASES),
             'thaw_assay': (make_thaw_assay, TA_CASES), 'exotherm_dosing': (make_exotherm_dosing, EX_CASES),
             'pump_gravimetric': (make_pump_gravimetric, PG_CASES), 'sonic_calorimetry': (make_sonic_calorimetry, SC_CASES),
             'mixer_prepare': (make_mixer_prepare, MP_CASES), 'dry_solvent_kf': (make_dry_solvent_kf, DS_CASES),
             'saponification_rate': (make_saponification_rate, SP_CASES), 'brine_conductometry': (make_brine_conductometry, BC_CASES)}
FIXED = [('purelab_calibrate', 1, 'high'), ('purelab_calibrate', 2, 'low'), ('climate_uptake', 1, 'humid_25'), ('climate_uptake', 2, 'dry_30'),
         ('thaw_assay', 1, 'mid'), ('thaw_assay', 2, 'strong'), ('exotherm_dosing', 1, 'mid'), ('exotherm_dosing', 2, 'cold'),
         ('pump_gravimetric', 1, 'wide'), ('pump_gravimetric', 2, 'narrow'), ('sonic_calorimetry', 1, 'full'), ('sonic_calorimetry', 2, 'half'),
         ('mixer_prepare', 1, 'medium'), ('mixer_prepare', 2, 'viscous'), ('dry_solvent_kf', 1, 'spent'), ('dry_solvent_kf', 2, 'fresh'),
         ('saponification_rate', 1, 'mid'), ('saponification_rate', 2, 'warm'), ('brine_conductometry', 1, 'strong'),
         ('brine_conductometry', 2, 'dilute')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-mix-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

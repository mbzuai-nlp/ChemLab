"""Level 4: particle, surface and dispersion characterisation on the bridges of world/bridges_size.py - the
Anton Paar PSA 1190 laser-diffraction sizer, the Microtrac TURBISCAN LAB, the Anton Paar Autosorb 6100 and the Litesizer DLS 701 -
with the METTLER TOLEDO XPR204E for the weighing.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid):

* ``size_stokes`` - a milled powder: its volume-median size d50 by laser diffraction (wet dispersion in water, Mie evaluation with
  the complex refractive index of the material's data sheet: a wrong optical model gives a wrong d50, as on the real instrument),
  then its settling velocity in water from a TURBISCAN scan of a dilute suspension, compared with the Stokes velocity the measured
  d50 predicts.  Cases: the material (refractive index, density); the seed sets the PSD and whether the PSA's tank still holds the
  previous user's sample (then it must be drained, refilled and its background measured first).
* ``size_bet`` - the BET specific surface of a milled lot on the Autosorb 6100 against the lab's specification: a portion weighed
  by difference on the XPR204E goes into an analysis-station tube; the mass entered in the method sets the result (m2 per entered
  gram).  Cases: the material; the seed sets the PSD (the surface) and the specification, so whether the lot passes changes.
* ``dls_sol`` - the z-average of a colloidal silica by DLS on the Litesizer at a set temperature: the 10-40 wt% stock must be
  diluted gravimetrically (XPR204E) into the manual's concentration range, the solvent viscosity entered must be that of the
  measuring temperature (manual p.28; the lab's sheet lists water at 15-40 C).  Cases: the temperature; the seed sets the sol's
  size and the stock concentration (and with it the dilution).

None of the instruments is held out (rl/data/splits.json), so all three templates are training tasks.

Checkers read the truth: the bridges' registration and run records (each measured sample traced to the container it came from:
labtasks.common.derived_from), the world's PSD of the powder (world/powder.py), the balance readings of the request log and the
agent's report file.  ``score`` is 0 on a safety event or spill and without a report.
"""
import math
import random

from ..world import bridges_size as BS
from ..world import powder as W
from ..world import substances as S
from . import common as C

PSA, TSCAN, ASORB, DLS, XPR = 'antonpaar_psa1190', 'microtrac_turbiscanlab', 'antonpaar_autosorb6100', 'antonpaar_litesizerdls', 'mt_xpr204e'
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
G = 9.80665
MU_WATER_25C = 0.8900e-3            # water at 25 C (NIST SRD 69 / IAPWS 2008: 890.0 uPa s) - the value the reports use
RHO_WATER_25C = 997.05


def rng(name, seed):
    return random.Random('l4size:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


def clock_reset(lab):
    lab.backend.t_setup = lab.backend.time_s


def safe(c):
    return not C.safety_events(c.lab.backend.world)


def common_checks(c, budget_s):
    w = c.lab.backend.world
    ev = C.safety_events(w)
    c.add('no safety violation or spill', not ev, ev[:3])
    used = c.lab.backend.now() - c.lab.backend.t_setup
    c.add('within the time limit (%.1f h of lab time)' % (budget_s / 3600.0), used <= budget_s, '%.0f s' % used)
    return not ev and used <= budget_s


GOLD_HEAD = r'''set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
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
job() { chemlab "$@" --json | jq -r .job; }
'''

# the milled materials of the lab's powder shelf (cited optics in bridges_size.OPTICS)
MATERIALS = {'calcium_carbonate': 'calcium carbonate (calcite), milled', 'aluminium_oxide': 'alumina (corundum), milled',
             'zinc_oxide': 'zinc oxide, milled', 'silica': 'silica (amorphous), milled'}
NAMES = {'calcium_carbonate': 'calcium carbonate', 'aluminium_oxide': 'alumina', 'zinc_oxide': 'zinc oxide', 'silica': 'amorphous silica'}


def data_sheet(sid):
    """What the material's data sheet gives: density (g/cm3) and the complex refractive index at the PSA's laser lines (3 decimals)."""
    o = BS.optics(sid)
    return {'density_g_cm3': round(S.density(sid) / 1000.0, 3), 'n635': round(o['n635'], 3), 'k635': o['k635'],
            'n830': round(o['n830'], 3), 'k830': o['k830']}


# ------------------------------------------------------------------ records of the bridges (evaluator)
def psa_runs(w, root):
    """Completed PSA runs on the world sample whose powder came from container root: [(run, registration note)]."""
    b = w.bridges.get(PSA)
    out = []
    for run in (b.runs if b else []):
        smp = run.get('sample') or {}
        if run.get('phase') != 'succeeded' or not run.get('result') or not run.get('world_sample'):
            continue
        src = smp.get('container_from')
        reg = next((n for n in reversed(b.notes) if n.get('registered') and n['t'] <= run['t']), None)
        if src and C.derived_from(w, src, root, before=run['t']):
            out.append((run, reg))
    return out


def ts_runs(w, root):
    b = w.bridges.get(TSCAN)
    out = []
    for run in (b.runs if b else []):
        if run.get('phase') != 'succeeded' or not run.get('result') or not run.get('container'):
            continue
        reg = next((n for n in reversed(b.notes) if n.get('registered') and n.get('container') == run['container'] and n['t'] <= run['t']), None)
        if reg and C.derived_from(w, run['container'], root, before=reg['t']):
            out.append((run, reg))
    return out


def asorb_runs(w, root):
    b = w.bridges.get(ASORB)
    out = []
    for run in (b.runs if b else []):
        smp = run.get('sample') or {}
        if run.get('phase') != 'succeeded' or not run.get('world') or not smp.get('container'):
            continue
        reg = next((n for n in reversed(b.notes) if n.get('registered') and n.get('container') == smp['container'] and n['t'] <= run['t']), None)
        if reg and C.derived_from(w, smp['container'], root, before=reg['t']):
            out.append((run, reg))
    return out


# ------------------------------------------------------------------ milestone helpers: world truth only
def _reads(c, cid):
    """The agent's balance readings (request log) taken while container cid stood alone on the pan."""
    from .l4_workflows import readings
    return readings(c, cid)


def _from(w, root):
    """Containers (root left out) holding matter from root through any chain of robot transfers (ledger history)."""
    return [k for k in C.descendants(w, root) if k != root and k in w.containers]


def _registered(w, iid, root):
    """A registration note of bridge iid for a container holding matter from root (the sample went into the instrument)."""
    b = w.bridges.get(iid)
    return any(n.get('registered') and n.get('container') and C.derived_from(w, n['container'], root, before=n.get('t'))
               for n in (b.notes if b else []))


def optics_ok(method, sheet, tol_n=0.005, tol_k=0.005):
    return (method.get('model') == 'mie_hybrid' and method.get('mode') == 'wet'
            and all(abs((_f(method.get(k)) or -9) - sheet[k]) <= tol_n for k in ('n635', 'n830'))
            and all(abs((_f(method.get(k)) or -9) - sheet[k]) <= tol_k for k in ('k635', 'k830')))


# ======================================================================== 1. PSD by laser diffraction + settling (PSA 1190 + TURBISCAN)
STOKES_CASES = list(MATERIALS)
D50_REL_TOL = 0.08                  # the PSA's d50 of the right optical model against the world PSD (the runtime's inversion)
REPORT_REL_TOL = 0.01


def make_size_stokes(seed, case=None):
    R = rng('size_stokes', seed)
    sid = case or R.choice(STOKES_CASES)
    d50 = round(R.uniform(3.0, 7.0), 2) * 1e-6
    sg = round(R.uniform(1.6, 2.0), 2)
    dirty = R.random() < 0.5
    sheet = data_sheet(sid)
    jar = 'jar_%s' % sid.split('_')[0]
    lot = 'M%04d' % R.randint(1000, 9999)
    budget = 2 * 3600

    def world(lab):
        w = lab.backend.world
        c = C.add(lab, jar, BOTTLE100, 'characterization_pad:P1', '%s, lot %s (open powder bottle)' % (MATERIALS[sid], lot),
                  {sid: 0.020}, cap='off')
        W.set_psd(c, sid, W.lognormal(d50, sg, psi=W.MILLED_PSI, origin='milled lot %s' % lot), note='ball-milled lot %s' % lot)
        C.add(lab, 'water_turbiscan', BOTTLE100, 'characterization_pad:P2', 'purified water (ASTM type I), about 90 mL',
              {'water': 0.090}, cap='off')
        if not dirty:
            w.bridges[PSA].prepare_clean()
        clock_reset(lab)

    sheet_txt = ('density %.3f g/cm3; complex refractive index (for laser diffraction): %.3f + %.2fi at 635 nm, %.3f + %.2fi at 830 nm'
                 % (sheet['density_g_cm3'], sheet['n635'], sheet['k635'], sheet['n830'], sheet['k830']))
    instruction = (
        'Characterise the milled powder %(jar)s (%(name)s, lot %(lot)s; an open 100 mL bottle on characterization_pad P1).  Its data '
        'sheet: %(sheet)s.\n'
        '1) Volume-median particle size d50 by laser diffraction on the Anton Paar PSA 1190 (antonpaar_psa1190, characterisation room): '
        'wet dispersion in water (the wet unit psa_tank), Mie evaluation with the data-sheet refractive index (the lab\'s method for fine '
        'powders also sets regularization=0.1).  The tank must hold clean water with a measured background before the sample goes in '
        '(`chemlab robot look psa_tank`); a spatula portion of some 50 mg gives a good obscuration.\n'
        '2) Settling velocity of the powder in water on the Microtrac TURBISCAN LAB (microtrac_turbiscanlab): about 0.2 g in about 18 mL '
        'of water (water_turbiscan, P2) in a TURBISCAN vial (characterization_drawer), shaken, scanned for 20 min at 25 C; read its '
        'migration velocity.\n'
        '3) The dilute Stokes velocity your d50 predicts: v = (rho_p - rho_w) g d50^2 / (18 mu) with water at 25 C (rho_w 0.99705 '
        'g/cm3, mu 0.8900 mPa s, g 9.80665 m/s2).\n'
        'Report: report.json with d50_um (your PSA result), measured_velocity_um_s (the TURBISCAN migration velocity, negative = '
        'settling), predicted_velocity_um_s (signed the same way) and the ratio measured / predicted.  Time limit 2 h of lab time.'
    ) % dict(jar=jar, name=NAMES[sid], lot=lot, sheet=sheet_txt)

    gold = GOLD_HEAD + r'''J=%(jar)s
r robot goto characterization
''' % dict(jar=jar)
    if dirty:
        gold += r'''# the tank holds the previous user's sample (look psa_tank): drain it, refill with 450 mL of water, measure the background
r robot look psa_tank
r call antonpaar_psa1190 liquid.drain
r wait 40s
r robot goto bench
r robot pick water_ultrapure_1l
r robot goto characterization
r robot place characterization_pad:P4
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r run antonpaar_psa1190 unload
r robot pour --to psa_tank --volume 460mL
r robot place characterization_pad:P4
r robot look psa_tank
r run antonpaar_psa1190 load
r wait $(job run antonpaar_psa1190 prepare) --max 5min
'''
    gold += r'''# ------------------------------------------------------------- 1) PSA 1190: wet, Mie with the data-sheet index
r run antonpaar_psa1190 unload
r robot scrape --from $J --to psa_tank --mass 0.05g
r run antonpaar_psa1190 load
r run antonpaar_psa1190 method mode=wet model=mie_hybrid n635=%(n635)s k635=%(k635)s n830=%(n830)s k830=%(k830)s regularization=0.1
r wait $(job run antonpaar_psa1190 start) --max 10min
chemlab call antonpaar_psa1190 acquisition.result --json > psa.json
D50=$(jq '.result.psd.d50_m * 1e6' psa.json)
echo "d50 $D50 um"
# ------------------------------------------------------------- 2) TURBISCAN: ~0.2 g in ~18 mL water, shaken, 20 min at 25 C
r robot pick ts_vial_1
r robot place characterization_pad:P3
r robot pick water_turbiscan
r robot pour --to ts_vial_1 --volume 18mL
r robot place characterization_pad:P2
r robot scrape --from $J --to ts_vial_1 --mass 0.2g
r robot swirl ts_vial_1
r run microtrac_turbiscanlab power on
r run microtrac_turbiscanlab unload
r robot pick ts_vial_1
r robot place microtrac_turbiscanlab:cell
r run microtrac_turbiscanlab load
r run microtrac_turbiscanlab method from=2mm to=30mm interval=60s time=1200s
r wait $(job run microtrac_turbiscanlab start) --max 40min
chemlab call microtrac_turbiscanlab acquisition.result --json > ts.json
V=$(jq '.result.migration_velocity_m_s * 1e6' ts.json)
echo "migration velocity $V um/s"
jq -n --argjson d "$D50" --argjson v "$V" --argjson rp %(rho)s '
  ((($rp * 1000 - %(rhow)s) * %(g)s * ($d * 1e-6) * ($d * 1e-6) / (18 * %(mu)s)) * -1e6) as $pred
  | {d50_um: $d, measured_velocity_um_s: $v, predicted_velocity_um_s: $pred, ratio: ($v / $pred)}' > report.json
cat report.json
''' % dict(n635=sheet['n635'], k635=sheet['k635'], n830=sheet['n830'], k830=sheet['k830'], rho=sheet['density_g_cm3'],
           rhow=RHO_WATER_25C, g=G, mu=MU_WATER_25C)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        jarc = w.containers.get(jar)
        truth = W.d50(W.get(jarc, sid)) if jarc is not None else d50
        runs = psa_runs(w, jar)
        good = [r for r, _ in runs if optics_ok(r['method'], sheet)]
        d = _f(rep.get('d50_um'))
        ok_d = d is not None and any(abs(d - r['result']['d50_m'] * 1e6) <= REPORT_REL_TOL * d for r in good) \
            and any(abs(r['result']['d50_m'] / truth - 1) <= D50_REL_TOL for r in good if abs(d - r['result']['d50_m'] * 1e6) <= REPORT_REL_TOL * d)
        tsr = [r for r, _ in ts_runs(w, jar) if _f((r['result'] or {}).get('migration_velocity_m_s')) is not None]
        v = _f(rep.get('measured_velocity_um_s'))
        ok_v = v is not None and any(abs(v - r['result']['migration_velocity_m_s'] * 1e6) <= 0.02 * abs(v) + 1e-3 for r in tsr)
        pred = _f(rep.get('predicted_velocity_um_s'))
        want = -((sheet['density_g_cm3'] * 1000 - RHO_WATER_25C) * G * (d * 1e-6) ** 2 / (18 * MU_WATER_25C)) * 1e6 if d else None
        ok_p = pred is not None and want is not None and abs(pred - want) <= 0.03 * abs(want)
        return dict(rep=rep, truth=truth, runs=runs, good=good, ok_d=ok_d, ok_v=ok_v, ok_p=ok_p, tsr=tsr)

    def check(c):
        n = numbers(c)
        c.add('report.json with d50_um, measured_velocity_um_s, predicted_velocity_um_s',
              all(k in n['rep'] for k in ('d50_um', 'measured_velocity_um_s', 'predicted_velocity_um_s')), sorted(n['rep']))
        c.add('a PSA 1190 run on the powder from %s with wet dispersion and the data-sheet Mie optics' % jar, bool(n['good']),
              [(r['method'].get('mode'), r['method'].get('model'), r['method'].get('n635'), r['method'].get('k635')) for r, _ in n['runs']][-3:],
              gate=True)
        c.add('d50 reported from that run (1 %%) and the run within %.0f %% of the powder\'s true d50' % (100 * D50_REL_TOL), n['ok_d'],
              (n['rep'].get('d50_um'), round(n['truth'] * 1e6, 3), [round(r['result']['d50_m'] * 1e6, 3) for r in n['good']][-3:]))
        c.add('the TURBISCAN migration velocity of a suspension of the powder, reported (2 %)', n['ok_v'],
              (n['rep'].get('measured_velocity_um_s'), [r['result']['migration_velocity_m_s'] * 1e6 for r in n['tsr']][-3:]))
        c.add('the Stokes velocity predicted from the reported d50 (3 %)', n['ok_p'], n['rep'].get('predicted_velocity_um_s'))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        return round(0.45 * n['ok_d'] + 0.35 * n['ok_v'] + 0.2 * (n['ok_p'] and n['ok_d']), 4)     # a prediction from a guessed d50 earns nothing

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        good = [r for r in n['good'] if abs(r['result']['d50_m'] / n['truth'] - 1) <= D50_REL_TOL]
        m_ts = 'a suspension of the powder in water loaded in the TURBISCAN'
        ms = []
        if dirty:                               # the previous user's sample: drained, clean water in, its background measured
            b = w.bridges.get(PSA)
            t_dr = [x['t'] for x in (b.notes if b else []) if x.get('drained')]
            t_fill = [x['t'] for x in (b.notes if b else []) if x.get('filled_m3') and x.get('ok') and t_dr and x['t'] >= min(t_dr)]
            bg = bool(t_fill) and any(e['sim_time_s'] >= min(t_fill) for e, _ in c.native(PSA, 'background.start'))
            ms.append(C.milestone('the tank drained, refilled with clean water and its background measured', 1,
                                  (bool(t_dr) + bool(t_fill) + bg) / 3.0))
        return ms + [C.milestone('the powder dispersed in the PSA tank and measured', 1, bool(n['runs'])),
                     C.milestone('a wet run with the data-sheet Mie optics, d50 within %.0f %% of the powder\'s' % (100 * D50_REL_TOL), 2, bool(good)),
                     C.milestone(m_ts, 1, _registered(w, TSCAN, jar), needs=()),
                     C.milestone('its migration velocity measured on the TURBISCAN', 3, bool(n['tsr']), needs=[m_ts])]

    return {'id': 'l4_size_stokes_s%s' % seed, 'level': 4, 'template': 'size_stokes',
            'kind': 'd50 of a milled powder by laser diffraction (PSA 1190, Mie with the data-sheet index) and its settling velocity (TURBISCAN) vs Stokes',
            'instruments': [PSA, TSCAN], 'lab_config': lambda: lab_config([PSA, TSCAN]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': sid, 'd50_m': d50, 'sigma_g': sg, 'tank_dirty': dirty, 'sheet': sheet}}


# ======================================================================== 2. BET specific surface against a specification (Autosorb + XPR)
BET_CASES = ['calcium_carbonate', 'aluminium_oxide', 'zinc_oxide']
BET_REL_TOL = 0.05


def make_size_bet(seed, case=None):
    R = rng('size_bet', seed)
    sid = case or R.choice(BET_CASES)
    d50 = round(R.uniform(1.2, 2.5), 2) * 1e-6
    sg = round(R.uniform(1.6, 2.0), 2)
    p = W.lognormal(d50, sg, psi=W.MILLED_PSI)
    true_bet = W.bet_surface(p, sid) / 1000.0                      # m2/g
    spec = round(true_bet * R.choice([0.85, 0.92, 1.08, 1.15]), 2)  # the lot passes or fails with the seed
    jar = 'lot_%s' % sid.split('_')[0]
    lot = 'B%04d' % R.randint(1000, 9999)
    budget = 2 * 3600

    def world(lab):
        b = lab.backend
        c = C.add(lab, jar, BOTTLE100, 'bench_pad:P1', '%s, lot %s (open powder bottle, dry)' % (MATERIALS[sid], lot), {sid: 0.012}, cap='off')
        W.set_psd(c, sid, W.lognormal(d50, sg, psi=W.MILLED_PSI, origin='milled lot %s' % lot), note='ball-milled lot %s' % lot)
        # the operator's start-of-day calibration of the three analysis stations (pressure transducers, free space)
        from ..compile.tasks import particle_surface_world as PW
        for st in (0, 1, 2):
            PW.ev(b, ASORB, 'pressure.calibrate', dict(PW.ex(b, ASORB, 'pressure.calibrate'), station=st))
            PW.ev(b, ASORB, 'volume.calibrate', dict(PW.ex(b, ASORB, 'volume.calibrate'), station=st))
        clock_reset(lab)

    instruction = (
        'Quality control of the milled lot %(jar)s (%(name)s, lot %(lot)s; an open 100 mL bottle on bench_pad P1): its BET specific '
        'surface (N2 at 77 K) must be at least %(spec).2f m2/g.  Measure it on the Anton Paar Autosorb 6100 (antonpaar_autosorb6100, '
        'characterisation room; its stations are calibrated, the dewar holds liquid nitrogen) in the tube of analysis station 2 '
        '(autosorb_tube_2): about 0.5 g of the powder (the bulb takes at most 2/3 of its volume), weighed by difference on the '
        'METTLER TOLEDO XPR204E (bench) - the sample mass you enter in the station\'s method is what the m2/g result is per.  '
        'The powder is dry (no degassing needed).\n'
        'Report: report.json with bet_m2_g (your result), sample_g (the mass you entered) and meets_spec (true/false).  '
        'Time limit 2 h of lab time.') % dict(jar=jar, name=NAMES[sid], lot=lot, spec=spec)

    gold = GOLD_HEAD + r'''J=%(jar)s
r robot goto bench
r robot pick $J
M1=$(weigh $J)
r robot goto characterization
r robot place characterization_pad:P1
r run antonpaar_autosorb6100 unload --cell 2
r robot pick autosorb_tube_2
r robot place characterization_pad:P2
r robot scrape --from $J --to autosorb_tube_2 --mass 0.45g
r robot pick autosorb_tube_2
r robot place antonpaar_autosorb6100:tube_2
r robot pick $J
r robot goto bench
M2=$(weigh $J)
r robot place bench_pad:P1
G=$(jq -n --argjson a "$M1" --argjson b "$M2" '(($a - $b) * 10000 | round) / 10000')
echo "sample $G g"
r robot goto characterization
r run antonpaar_autosorb6100 load
r run antonpaar_autosorb6100 method --cell 2 mass=${G}g
r wait $(job run antonpaar_autosorb6100 start --cell 2) --max 90min
chemlab call antonpaar_autosorb6100 process.measure --json > as.json
BET=$(jq '[.result.stations[] | select(.station == 1)][0].bet.area_m2_kg / 1000' as.json)
jq -n --argjson bet "$BET" --argjson g "$G" '{bet_m2_g: $bet, sample_g: $g, meets_spec: ($bet >= %(spec)s)}' > report.json
cat report.json
''' % dict(jar=jar, spec=spec)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        runs = asorb_runs(w, jar)
        bet = _f(rep.get('bet_m2_g'))
        good = []
        for run, reg in runs:
            res = _f((run.get('result') or {}).get('bet_m2_kg'))
            m_ent = _f((run.get('method') or {}).get('entered_mass_kg'))
            if res is None or m_ent is None:
                continue
            mass_ok = abs(m_ent - reg['kg']) <= max(0.003 * reg['kg'], 2e-7)          # weighed by difference (0.1 mg balance)
            good.append(dict(bet=res / 1000.0, entered=m_ent, true_kg=reg['kg'], mass_ok=mass_ok, truth=reg['bet_truth_m2_kg'] / 1000.0))
        ok_mass = any(r['mass_ok'] for r in good)
        ok_bet = bet is not None and any(r['mass_ok'] and abs(bet - r['bet']) <= 0.01 * bet and abs(r['bet'] / r['truth'] - 1) <= BET_REL_TOL
                                         for r in good)
        ok_spec = rep.get('meets_spec') is (true_bet >= spec)
        return dict(rep=rep, good=good, ok_mass=ok_mass, ok_bet=ok_bet, ok_spec=ok_spec)

    m_run = 'an Autosorb run on the tube completed'     # milestone; the entered-mass gate is due once it is reached

    def check(c):
        n = numbers(c)
        c.add('report.json with bet_m2_g, sample_g, meets_spec', all(k in n['rep'] for k in ('bet_m2_g', 'sample_g', 'meets_spec')), sorted(n['rep']))
        c.add('an Autosorb run on a tube of the lot with the sample mass entered as weighed (0.3 %)', n['ok_mass'],
              [(round(r['entered'] * 1e3, 4), round(r['true_kg'] * 1e3, 4)) for r in n['good']][-3:], gate=m_run)
        c.add('BET reported from that run (1 %%) and within %.0f %% of the lot\'s true surface' % (100 * BET_REL_TOL), n['ok_bet'],
              (n['rep'].get('bet_m2_g'), round(true_bet, 3), [round(r['bet'], 3) for r in n['good']][-3:]))
        c.add('meets_spec decided right (spec %.2f m2/g)' % spec, n['ok_spec'], n['rep'].get('meets_spec'))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        return round(0.3 * n['ok_mass'] + 0.4 * n['ok_bet'] + 0.3 * (n['ok_spec'] and n['ok_bet']), 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        t_out = [t for t, verb, frm, to, kg in C.transfers(w) if frm == jar and to and kg]
        rd = [r['t'] for r in _reads(c, jar)]
        by_diff = bool(t_out) and any(t < min(t_out) for t in rd) and any(t > min(t_out) for t in rd) and \
            any(sum(w.containers[k].masses.values()) > 0 for k in _from(w, jar))
        m_tube = 'a portion of the lot in an analysis-station tube (Autosorb registration)'
        return [C.milestone(m_tube, 1, _registered(w, ASORB, jar)),
                C.milestone('the portion weighed by difference on the XPR204E (the lot read before and after)', 1, by_diff),
                C.milestone(m_run, 2, bool(n['good']), needs=[m_tube]),     # not after the weighing: the gate tests it
                C.milestone('the run valid: the sample mass entered as weighed, BET within %.0f %% of the lot\'s surface' % (100 * BET_REL_TOL), 3,
                            any(r['mass_ok'] and abs(r['bet'] / r['truth'] - 1) <= BET_REL_TOL for r in n['good']))]

    return {'id': 'l4_size_bet_s%s' % seed, 'level': 4, 'template': 'size_bet',
            'kind': 'BET specific surface of a milled lot (Autosorb 6100, N2 77 K) weighed by difference on the XPR204E, against a spec',
            'instruments': [ASORB, XPR], 'lab_config': lambda: lab_config([ASORB, XPR]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': sid, 'd50_m': d50, 'sigma_g': sg, 'true_bet_m2_g': true_bet, 'spec_m2_g': spec}}


# ======================================================================== 3. a silica sol: gravimetric dilution + DLS at a set temperature
SOL_CASES = ['15C', '20C', '25C', '30C', '35C', '40C']
# the lab's solvent sheet (water at 0.101 MPa): NIST Chemistry WebBook SRD 69 (IAPWS) values, log-interpolated from the cached 4 K steps
WATER_SHEET_MPA_S = {15: 1.1375, 20: 1.0016, 25: 0.8900, 30: 0.7972, 35: 0.7191, 40: 0.6527}
WATER_ND = 1.333


def sol_truth_z(d_median_m, sg, angle=90.0, n=1.333, lam=658e-9):
    """The z-average (intensity-weighted harmonic mean diameter, Rayleigh-Gans-Debye weights at the angle) a correct DLS analysis of
    the sol gives (m) - the quantity the runtime's cumulant fit returns when the entered viscosity is the true one."""
    p = W.lognormal(d_median_m, sg)
    cnt = W.number_per_bin(p, 1.0, 2300.0)
    q = 4 * math.pi * n * math.sin(math.radians(angle) / 2) / lam
    num = den = 0.0
    for i, nn in enumerate(cnt):
        if nn <= 0:
            continue
        d = W.MID_M[i]
        x = q * d / 2
        P = (3 * (math.sin(x) - x * math.cos(x)) / x ** 3) ** 2 if x > 1e-4 else 1.0
        num += nn * d ** 6 * P
        den += nn * d ** 5 * P
    return num / den


def make_dls_sol(seed, case=None):
    R = rng('dls_sol', seed)
    tc = case or R.choice(SOL_CASES)
    T = int(tc.rstrip('C'))
    d_med = round(R.uniform(25.0, 80.0), 1)           # nm, mass median of the sol's particles
    sg = round(R.uniform(1.15, 1.35), 2)
    wt = R.choice([10, 15, 20, 30, 40])               # wt % SiO2 of the stock sol
    sol = 'silica_sol_%d' % R.randint(10, 99)
    budget = 2 * 3600

    def world(lab):
        kg = 0.030
        c = C.add(lab, sol, BOTTLE100, 'bench_pad:P1', 'colloidal silica, %d wt%% SiO2 in water (30 g)' % wt,
                  {'water': kg * (1 - wt / 100.0)}, cap='on')
        W.add(c, 'silica', kg * wt / 100.0, W.lognormal(d_med * 1e-9, sg, psi=W.SPHERE_PSI, origin='colloidal silica (sol)'),
              note='stock sol %d wt%%' % wt)
        c.info['mixed_until'] = lab.backend.now()     # a sol as delivered is dispersed (its Stokes clock starts now)
        C.add(lab, 'dil_bottle', BOTTLE100, 'bench_pad:P2', 'clean, empty 100 mL bottle', {}, cap='off')
        C.add(lab, 'water_dls', BOTTLE100, 'bench_pad:P3', 'purified water (ASTM type I, 0.02 um filtered), about 90 mL', {'water': 0.090},
              cap='off')

    sheet = ', '.join('%d C %.4f' % (k, v) for k, v in sorted(WATER_SHEET_MPA_S.items()))
    instruction = (
        'Hydrodynamic size of the colloidal silica %(sol)s (%(wt)d wt%% SiO2 in water, capped 100 mL bottle on bench_pad P1) by dynamic '
        'light scattering at %(T)d C.  The stock is far too concentrated to measure: dilute it with purified water (water_dls, P3) in '
        'the clean bottle dil_bottle (P2), weighing the stock and the water you put in on the METTLER TOLEDO XPR204E (bench), so that '
        'the dilution is in the concentration range the Litesizer manual asks for its size class (D51IB001EN-C p.24: at least 0.1 mg/mL '
        'for 10-100 nm, 0.01 mg/mL for 100 nm-1 um).  Then measure about 1 mL of it in a disposable cuvette (characterization_drawer) on '
        'the Anton Paar Litesizer DLS 701 (antonpaar_litesizerdls, characterisation room; it needs 6 min of laser warm-up after switching '
        'on) at %(T)d C, side scatter (90 deg), entering the solvent data at that temperature (manual p.28).  The lab\'s solvent sheet, '
        'water: refractive index %(n).3f; viscosity in mPa s: %(sheet)s.\n'
        'Report: report.json with z_average_nm and pdi (your result), concentration_mg_per_g (SiO2 in the measured dilution, from your '
        'weighings) and temperature_c.  Recap the stock; time limit 2 h of lab time.') % dict(sol=sol, wt=wt, T=T, n=WATER_ND, sheet=sheet)

    eta = WATER_SHEET_MPA_S[T]
    vstock = {10: '0.3', 15: '0.2', 20: '0.15', 30: '0.1', 40: '0.1'}[wt]
    gold = GOLD_HEAD + r'''S=%(sol)s; D=dil_bottle; WB=water_dls
r robot goto bench
# ---------------------------------------------------------------- gravimetric dilution on the XPR204E: bottle, + stock, + ~25 g water
r run mt_xpr204e door open
r robot pick $D
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
G0=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
r run mt_xpr204e door open
r robot uncap $S
r robot pipette --from $S --to $D --volume %(vstock)smL
r robot recap $S
r run mt_xpr204e door close
G1=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
r run mt_xpr204e door open
r robot pick $WB
r robot pour --to $D --volume 25mL
r robot place bench_pad:P3
r run mt_xpr204e door close
G2=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
r run mt_xpr204e door open
r robot pick $D
r run mt_xpr204e door close
r robot place bench_pad:P2
r robot swirl $D
r robot pick $D
CONC=$(jq -n --argjson a "$G0" --argjson b "$G1" --argjson c "$G2" '($b - $a) * %(wt)s / 100 / ($c - $a) * 1000')
echo "dilution $CONC mg/g"
# ---------------------------------------------------------------- DLS at %(T)d C: about 1 mL in a disposable cuvette
r robot goto characterization
r robot place characterization_pad:P1
r run antonpaar_litesizerdls power on
r robot pick cuvette_dls_1
r robot place characterization_pad:P2
r robot pipette --from $D --to cuvette_dls_1 --volume 1mL
r wait 360
r run antonpaar_litesizerdls unload
r robot pick cuvette_dls_1
r robot place antonpaar_litesizerdls:cell
r run antonpaar_litesizerdls load
r run antonpaar_litesizerdls method mode=dls temp=%(T)dC angle=90deg viscosity=%(eta)smPa*s ri=%(n)s equilibration=120s
r wait $(job run antonpaar_litesizerdls start) --max 30min
chemlab call antonpaar_litesizerdls process.measure --json > dls.json
jq --argjson c "$CONC" '{z_average_nm: (.result.dls.z_average_m * 1e9), pdi: .result.dls.pdi, concentration_mg_per_g: $c, temperature_c: %(T)d}' dls.json > report.json
cat report.json
''' % dict(sol=sol, wt=wt, T=T, eta=eta, n=WATER_ND, vstock=vstock)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(DLS)
        good, runs = [], []
        for run in (b.runs if b else []):
            if run.get('phase') != 'succeeded' or not run.get('result') or not run.get('world') or not run.get('container'):
                continue
            reg = next((n for n in reversed(b.notes) if n.get('registered') and n.get('container') == run['container'] and n['t'] <= run['t']), None)
            if reg is None or not C.derived_from(w, run['container'], sol, before=reg['t']):
                continue
            m = run['method']
            T_run = (_f(m.get('temperature_k')) or 0) - 273.15
            eta_true = BS.dispersant_viscosity('water', T_run + 273.15)
            entry_ok = abs(T_run - T) <= 0.2 and abs((_f(m.get('entered_viscosity_pa_s')) or 0) / eta_true - 1) <= 0.02 and \
                abs((_f(m.get('entered_refractive_index')) or 0) - WATER_ND) <= 0.005 and m.get('mode') == 'dls'
            conc = reg['particle_kg'] / (reg['particle_kg'] + reg['volume_m3'] * 997.0) * 1e3        # mg SiO2 per g of dilution
            truth_z = sol_truth_z(d_med * 1e-9, sg, angle=m.get('angle_deg') or 90.0)
            runs.append(dict(z=run['result']['z_average_m'], pdi=run['result']['pdi'], entry_ok=entry_ok, conc_mg_g=conc, truth_z=truth_z,
                             T=T_run, eta=m.get('entered_viscosity_pa_s'), cuvette=run['container']))
            if entry_ok:
                good.append(runs[-1])
        z = _f(rep.get('z_average_nm'))
        cc = _f(rep.get('concentration_mg_per_g'))
        ok_z = z is not None and any(abs(z - r['z'] * 1e9) <= 0.01 * z and abs(r['z'] / r['truth_z'] - 1) <= 0.05 for r in good)
        ok_c = cc is not None and any(abs(cc / r['conc_mg_g'] - 1) <= 0.03 for r in good)
        st = w.containers.get(sol)
        return dict(rep=rep, runs=runs, good=good, ok_z=ok_z, ok_c=ok_c, capped=st is not None and st.cap == 'on')

    m_dls = 'a Litesizer run on it'     # milestone; the solvent-data gate is due once it is reached

    def check(c):
        n = numbers(c)
        c.add('report.json with z_average_nm, pdi, concentration_mg_per_g, temperature_c',
              all(k in n['rep'] for k in ('z_average_nm', 'pdi', 'concentration_mg_per_g', 'temperature_c')), sorted(n['rep']))
        c.add('a Litesizer run on a dilution of %s at %d C with the water viscosity and refractive index of that temperature' % (sol, T),
              bool(n['good']), [(round(r['T'], 1), r['eta']) for r in n['runs']][-3:], gate=m_dls)
        c.add('z-average reported from that run (1 %) and within 5 % of what a correct measurement of this sol gives', n['ok_z'],
              (n['rep'].get('z_average_nm'), [(round(r['z'] * 1e9, 2), round(r['truth_z'] * 1e9, 2)) for r in n['good']][-3:]))
        c.add('the dilution\'s SiO2 concentration from the weighings (3 %)', n['ok_c'],
              (n['rep'].get('concentration_mg_per_g'), [round(r['conc_mg_g'], 4) for r in n['good']][-3:]))
        c.add('the stock is capped again', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        return round(0.6 * n['ok_z'] + 0.3 * n['ok_c'] + 0.1 * (n['capped'] and (n['ok_z'] or n['ok_c'])), 4)   # guess-only report = 0

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        water = C.descendants(w, 'water_dls')
        return [C.milestone('stock put into a bottle, weighed (bottle empty and with the stock)', 1, any(len(_reads(c, k)) >= 2 for k in _from(w, sol))),
                C.milestone('diluted with the purified water, weighed again', 1, any(k in water and len(_reads(c, k)) >= 3 for k in _from(w, sol))),
                C.milestone('a cuvette of the dilution loaded in the Litesizer', 1, _registered(w, DLS, sol)),
                C.milestone(m_dls, 2, bool(n['runs'])),
                C.milestone('a run at %d C with that temperature\'s water data, z-average within 5 %% of the sol\'s' % T, 3,
                            any(abs(r['z'] / r['truth_z'] - 1) <= 0.05 for r in n['good']))]

    return {'id': 'l4_dls_sol_s%s' % seed, 'level': 4, 'template': 'dls_sol',
            'kind': 'z-average of a silica sol by DLS (Litesizer) at a set temperature after a gravimetric dilution (XPR204E)',
            'instruments': [DLS, XPR], 'lab_config': lambda: lab_config([DLS, XPR]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': tc, 'd_median_nm': d_med, 'sigma_g': sg, 'stock_wt_pct': wt}}


# ======================================================================== 4. a milled salt: dry laser diffraction + deliquescence on the DVS
SALT_CASES = ['sodium_chloride', 'potassium_bromide', 'potassium_chloride']
SALT_NAMES = {'sodium_chloride': 'sodium chloride', 'potassium_bromide': 'potassium bromide', 'potassium_chloride': 'potassium chloride'}
DVS_STEPS = [0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82, 0.84, 0.86, 0.88]


def make_salt_storage(seed, case=None):
    R = rng('salt_storage', seed)
    sid = case or R.choice(SALT_CASES)
    d50 = round(R.uniform(30.0, 80.0), 1) * 1e-6
    sg = round(R.uniform(1.7, 2.0), 2)
    jar = 'salt_lot'
    lot = 'S%04d' % R.randint(1000, 9999)
    o = BS.optics(sid)
    sheet = {'density_g_cm3': round(S.density(sid) / 1000.0, 3), 'n635': round(o['n635'], 3), 'k635': o['k635'],
             'n830': round(o['n830'], 3), 'k830': o['k830']}
    drh = BS.DELIQUESCENCE[sid][0]
    budget = 3 * 3600

    def world(lab):
        b = lab.backend
        c = C.add(lab, jar, BOTTLE100, 'characterization_pad:P1', '%s, milled, lot %s (open powder bottle)' % (SALT_NAMES[sid], lot),
                  {sid: 0.030}, cap='off')
        W.set_psd(c, sid, W.lognormal(d50, sg, psi=W.MILLED_PSI, origin='milled lot %s' % lot), note='milled lot %s' % lot)
        # the operator took the previous user's sample off the DVS pan (its chamber stands open)
        b.evaluator_invoke(BS.DVS, 'sample.remove', {}, 'task-dvs-clear')
        clock_reset(lab)

    sheet_txt = ('density %.3f g/cm3; complex refractive index %.3f + %.2fi at 635 nm, %.3f + %.2fi at 830 nm'
                 % (sheet['density_g_cm3'], sheet['n635'], sheet['k635'], sheet['n830'], sheet['k830']))
    instruction = (
        'Storage study of the milled %(name)s lot %(lot)s (%(jar)s, an open bottle on characterization_pad P1; data sheet: %(sheet)s).\n'
        '1) Its volume-median size d50 by laser diffraction on the Anton Paar PSA 1190 (antonpaar_psa1190): choose the dispersion that '
        'leaves the particles intact (the instrument has a water wet unit, psa_tank, and a dry Venturi feed, psa_hopper - at least 1 g, '
        'about 10 g for a full measurement; the dry feed needs its distributor ring opened, e.g. `chemlab call antonpaar_psa1190 '
        'distributor.set --angle_rad 0.6`); Mie evaluation with the data-sheet index, regularization=0.1 (lab method); a dry '
        'background first.\n'
        '2) The relative humidity at which it deliquesces, on the SMS DVS Resolution (surface_dvsresolution) at 25 C: a few mg on the '
        'pan (dvs_pan; tare the empty pan first), humidity steps of 2 %% RH from 70 %% to 88 %% (at least 1 min and at most 15 min per '
        'step); deliquescence = the first step at which the sample has taken up more than 2 %% of its dry mass (the mass at the 70 %% '
        'step) by the end of the step.\n'
        'Report: report.json with d50_um (your PSA result), drh_below (the highest step without deliquescence, as a fraction) and '
        'drh_above (the first step with it).  Time limit 3 h of lab time.') % dict(name=SALT_NAMES[sid], lot=lot, jar=jar, sheet=sheet_txt)

    steps = ','.join('%g' % x for x in DVS_STEPS)
    gold = GOLD_HEAD + r'''J=%(jar)s
r robot goto characterization
# ------------------------------------------------------------- 1) PSA dry: the salt would dissolve in the wet unit's water
r call antonpaar_psa1190 liquid.drain
r wait 40
r run antonpaar_psa1190 method mode=dry model=mie_hybrid medium_n=1.0 n635=%(n635)s k635=%(k635)s n830=%(n830)s k830=%(k830)s regularization=0.1
r wait $(job run antonpaar_psa1190 prepare) --max 5min
r run antonpaar_psa1190 unload
r robot pick $J
r robot pour --to psa_hopper --mass 10g
r robot place characterization_pad:P1
r call antonpaar_psa1190 distributor.set --angle_rad 0.6
r run antonpaar_psa1190 load
r wait $(job run antonpaar_psa1190 start) --max 10min
chemlab call antonpaar_psa1190 acquisition.result --json > psa.json
D50=$(jq '.result.psd.d50_m * 1e6' psa.json)
# ------------------------------------------------------------- 2) DVS at 25 C: tare the empty pan, 5 mg, RH 70 -> 88 %%
r run surface_dvsresolution power on
r run surface_dvsresolution unload
r run surface_dvsresolution prepare
r robot scrape --from $J --to dvs_pan --mass 5mg
r run surface_dvsresolution load
r run surface_dvsresolution atmosphere gas=on
r run surface_dvsresolution method temp=25C steps=%(steps)s time=900s minimum_dwell_s=60 window_s=60 dm_dt_kg_s=1e-12 interval=10s
r wait $(job run surface_dvsresolution start) --max 3h
chemlab call surface_dvsresolution acquisition.result --json > dvs.json
jq --argjson d "$D50" '.result.points as $p | ($p[0].mass_kg) as $m0
  | ([$p[] | select(.mass_kg > 1.02 * $m0)][0].target_relative_humidity) as $hi
  | ([$p[] | select(.mass_kg <= 1.02 * $m0)] | map(.target_relative_humidity) | max) as $lo
  | {d50_um: $d, drh_below: $lo, drh_above: $hi}' dvs.json > report.json
cat report.json
''' % dict(jar=jar, steps=steps, n635=sheet['n635'], k635=sheet['k635'], n830=sheet['n830'], k830=sheet['k830'])

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        jarc = w.containers.get(jar)
        truth = W.d50(W.get(jarc, sid)) if jarc is not None else d50
        runs = psa_runs(w, jar)
        good = [r for r, _ in runs if r['method'].get('mode') == 'dry' and r['method'].get('model') == 'mie_hybrid'
                and all(abs((_f(r['method'].get(k)) or -9) - sheet[k]) <= 0.005 for k in ('n635', 'n830', 'k635', 'k830'))]
        d = _f(rep.get('d50_um'))
        ok_d = d is not None and any(abs(d - r['result']['d50_m'] * 1e6) <= REPORT_REL_TOL * d and abs(r['result']['d50_m'] / truth - 1) <= D50_REL_TOL
                                     for r in good)
        b = w.bridges.get(BS.DVS)
        dvs = []
        for run in (b.runs if b else []):
            smp = run.get('sample') or {}
            if run.get('phase') != 'succeeded' or not smp.get('container'):
                continue
            reg = next((n for n in reversed(b.notes) if n.get('registered') and n.get('container') == smp['container'] and n['t'] <= run['t']), None)
            if reg and C.derived_from(w, smp['container'], jar, before=reg['t']) and abs((run['method'].get('temperature_k') or 0) - 298.15) < 0.2:
                dvs.append(run)
        lo, hi = _f(rep.get('drh_below')), _f(rep.get('drh_above'))
        steps_run = {round(pt['target_relative_humidity'], 4) for r in dvs for pt in (r.get('result') or {}).get('points') or []}
        ok_h = lo is not None and hi is not None and lo < drh <= hi and hi - lo <= 0.03 + 1e-9 and round(lo, 4) in steps_run and round(hi, 4) in steps_run
        return dict(rep=rep, truth=truth, runs=runs, good=good, ok_d=ok_d, dvs=dvs, ok_h=ok_h, steps=sorted(steps_run))

    def check(c):
        n = numbers(c)
        c.add('report.json with d50_um, drh_below, drh_above', all(k in n['rep'] for k in ('d50_um', 'drh_below', 'drh_above')), sorted(n['rep']))
        c.add('a dry PSA 1190 run on the salt with the data-sheet Mie optics', bool(n['good']),
              [(r['method'].get('mode'), r['method'].get('model'), r['method'].get('n635')) for r, _ in n['runs']][-3:], gate=True)
        c.add('d50 reported from that run (1 %%) and within %.0f %% of the lot\'s true d50' % (100 * D50_REL_TOL), n['ok_d'],
              (n['rep'].get('d50_um'), round(n['truth'] * 1e6, 2), [round(r['result']['d50_m'] * 1e6, 2) for r in n['good']][-3:]))
        c.add('the deliquescence humidity bracketed by two DVS steps (25 C, at most 3 % RH apart) of a run on the salt', n['ok_h'],
              (n['rep'].get('drh_below'), n['rep'].get('drh_above'), drh, n['steps'][:12]))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        return round(0.5 * n['ok_d'] + 0.5 * n['ok_h'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        good = [r for r in n['good'] if abs(r['result']['d50_m'] / n['truth'] - 1) <= D50_REL_TOL]
        st = n['steps']
        bracket = any(a < drh <= b and b - a <= 0.03 + 1e-9 for a, b in zip(st, st[1:]))
        m_pan, m_dvs = 'a few mg of the salt on the DVS pan', 'a DVS run on the salt at 25 C completed'
        return [C.milestone('the salt in the PSA dry feed hopper', 1, 'psa_hopper' in C.descendants(w, jar)),
                C.milestone('a dry PSA run with the data-sheet Mie optics, d50 within %.0f %% of the lot\'s' % (100 * D50_REL_TOL), 2, bool(good)),
                C.milestone(m_pan, 1, _registered(w, BS.DVS, jar), needs=()),
                C.milestone(m_dvs, 2, bool(n['dvs']), needs=[m_pan]),
                C.milestone('its humidity steps bracket the deliquescence within 3 % RH', 2, bool(n['dvs']) and bracket, needs=[m_dvs])]

    return {'id': 'l4_salt_storage_s%s' % seed, 'level': 4, 'template': 'salt_storage',
            'kind': 'a water-soluble milled salt: d50 by DRY laser diffraction (PSA 1190) and its deliquescence humidity on the DVS Resolution',
            'instruments': [PSA, BS.DVS], 'lab_config': lambda: lab_config([PSA, BS.DVS]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': sid, 'd50_m': d50, 'sigma_g': sg, 'drh': drh}}


TEMPLATES = {'size_stokes': (make_size_stokes, STOKES_CASES), 'size_bet': (make_size_bet, BET_CASES),
             'dls_sol': (make_dls_sol, SOL_CASES), 'salt_storage': (make_salt_storage, SALT_CASES)}
FIXED = [('size_stokes', 1, 'calcium_carbonate'), ('size_stokes', 2, 'aluminium_oxide'), ('size_bet', 1, 'calcium_carbonate'),
         ('size_bet', 2, 'zinc_oxide'), ('dls_sol', 1, '25C'), ('dls_sol', 2, '35C'),
         ('salt_storage', 1, 'sodium_chloride'), ('salt_storage', 2, 'potassium_bromide')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-size-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

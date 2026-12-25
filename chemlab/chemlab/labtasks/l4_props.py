"""Level 4: property meters, rheology, calorimetry, titrators and single-crystal XRD on the bridges of
world/bridges_props.py, with the METTLER TOLEDO XPR204E for the weighing.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid / l4_thermal):

* ``isotonic_solution`` (KNAUER K-7400S + XPR204E) - make up about 40 g of an aqueous solution of a given solute whose osmolality is a
  given target (+-10 mOsmol/kg) and prove it on the freezing-point osmometer, calibrated with water and the lab's 400 mOsmol/kg
  standard.  The osmotic coefficient of the real solution (Hamer & Wu for the 1:1 salts, ThermoML water activities for the others:
  world/bridges_props.colligative) is not 1, so a solution made up by the ideal formula misses the band for the salts: the agent
  measures and corrects.  Cases: the solute; the seed sets the target (260-330 mOsmol/kg).
* ``combustion_dry`` (IKA C 6000 + HX204 + XPR) - gross calorific value of a damp product on a dry basis (benzoic acid calibration).
* ``acid_titration`` (OMNIS + XPR) - free benzoic acid in a crude ester with an aged NaOH titrant standardised on KHP.  TEST-ONLY
  (held-out class titration).
* ``crystal_identity`` (XtaLAB Synergy-R + MP70) - identify a recrystallised product by its unit cell and melting point.
* ``liquid_rheo`` (MCR 503 + Sigma 700) - identify a liquid by viscosity and surface tension.  TEST-ONLY (held-out class mechanical).
* ``aw_target`` (AQUALAB 4TE + XPR) - make up a solution to a target water activity.
* ``blend_density`` (Ultrapyc 5000 + XPR) - binary powder blend composition from its skeletal density.
* ``ammoniacal_n`` (UDK 159 + XPR) - ammoniacal nitrogen of a fertilizer.  TEST-ONLY (held-out class titration).
* ``formazin_standard`` (TL2300 + XPR) - formazin working standard by gravimetric dilution.  TEST-ONLY (held-out maker Hach).

Checkers read the truth: the bridges' registration and measurement notes (each measured tube traced to the container it was filled
from: labtasks.common.derived_from), the ledger, the balance readings and the agent's report file.  ``score`` is 0 on a safety event
or spill and without a report.
"""
import math
import random

from ..world import bridges_props as BP
from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, safe

XPR, OSMO = 'mt_xpr204e', 'knauer_k7400s'
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
JAR250 = 'labware.nalgene_wm_hdpe_250ml'
NAMES = {'sodium_chloride': 'sodium chloride', 'potassium_chloride': 'potassium chloride', 'glucose': 'D-glucose', 'glycine': 'glycine',
         'sucrose': 'sucrose', 'urea': 'urea', 'acetanilide': 'acetanilide', 'succinic_acid': 'succinic acid'}


def rng(name, seed):
    return random.Random('l4props:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


GOLD_FUNCS = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# gross mass (g) of what stands on the XPR204E pan (robot at the bench, door closed)
gross() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
'''


def last_fill_t(w, cid):
    """Lab time of the latest pour / pipetting / scrape into container cid (None if none)."""
    ts = [t for t, verb, frm, to, kg in C.transfers(w) if to == cid and kg]
    return max(ts) if ts else None


# ------------------------------------------------------------------ milestone helpers: world truth only
def _reads(c, cid):
    """The agent's balance readings (request log) taken while container cid stood alone on the pan."""
    from .l4_workflows import readings
    return readings(c, cid)


def _from(w, root):
    """Containers (root left out) holding matter from root through any chain of robot transfers (ledger history)."""
    return [k for k in C.descendants(w, root) if k != root and k in w.containers]


def _closeness(dev, tol):
    """Milestone value of a quantity |dev| off its target with the checker's band tol: 1 inside the band, tol / dev outside."""
    return 0.0 if dev is None else 1.0 if dev <= tol else tol / dev


# ======================================================================== 1. isotonic solution (K-7400S + XPR204E)
ISO_SOLUTES = ['sodium_chloride', 'potassium_chloride', 'glucose', 'glycine', 'sucrose']
ISO_TOL = 10.0                   # mOsmol/kg: the band the solution must meet (the task's specification)
ISO_READ_TOL = 3.0               # mOsmol/kg: report vs the instrument's own reading
ISO_M_REL_TOL = 0.015            # reported molality vs the ledger's


def osmo_records(w):
    b = w.bridges.get(OSMO)
    return b.measurements() if b else []


def osmo_registrations(w):
    b = w.bridges.get(OSMO)
    return {n['container']: n for n in (b.notes if b else []) if n.get('registered') and 'args' in n}


def make_isotonic_solution(seed, case=None):
    R = rng('isotonic_solution', seed)
    solute = case or R.choice(ISO_SOLUTES)
    target = 5.0 * round(R.uniform(260.0, 330.0) / 5.0)
    jar, wb, wa, out = 'solute_jar', 'water_bench', 'water_analysis', 'bottle_100ml_1'
    budget = int(2.5 * 3600)
    M = S.molar_mass(solute) * 1000.0
    nu = BP.phi_model(solute)['nu']

    def world(lab):
        C.add(lab, jar, JAR250, 'bench_pad:P1', '%s, analytical grade, 25 g' % NAMES[solute], {solute: 0.025}, cap='on')
        C.add(lab, wb, BOTTLE250, 'bench_pad:P2', 'ultrapure water, 200 mL', {'water': 0.2}, cap='on')
        C.add(lab, wa, BOTTLE100, 'analysis_pad:P2', 'ultrapure water, 80 mL', {'water': 0.08}, cap='on')

    instruction = (
        'Make up about 40 g of an aqueous solution of %(name)s whose osmolality is %(t).0f +- %(tol).0f mOsmol/kg, and prove it on the '
        'KNAUER K-7400S freezing-point osmometer (knauer_k7400s, analytical room; 150 uL measuring head).  The solid is in %(jar)s and '
        'ultrapure water in %(wb)s (both bench_pad); a clean 100 mL bottle for the solution is in the glassware cabinet (%(out)s).  '
        'Weigh the solid and the water on the METTLER TOLEDO XPR204E (bench).  Calibrate the osmometer with water (0 mOsmol/kg; '
        '%(wa)s, analysis_pad:P2) and the lab\'s 400 mOsmol/kg standard (osmo_std400_* in props_drawer), then measure the solution; '
        'KNAUER sample tubes are in props_drawer (`chemlab robot look knauer_k7400s`).  Adjust the solution if it is out of the band '
        'and measure it again.\n'
        'Report: report.json in your work directory with the keys solute_g and water_g (what the finished solution contains, from '
        'your weighings), molality_mol_kg and osmolality_mosmol_kg (your last K-7400S reading of the finished solution).  Leave the '
        'solution capped in %(out)s; time limit 2.5 h of lab time.') % dict(name=NAMES[solute], t=target, tol=ISO_TOL, jar=jar, wb=wb,
                                                                           wa=wa, out=out)

    phi0 = 0.93 if nu == 2 else 1.0             # the gold's first guess: a 1:1 salt about 0.93, a non-electrolyte 1
    gold = GOLD_HEAD + GOLD_FUNCS + r'''T=%(t)s; NU=%(nu)s; PHI=%(phi0)s; MM=%(mm)s; J=%(jar)s; WB=%(wb)s; WA=%(wa)s; B=%(out)s
# ---------------------------------------------------------------- make up the solution 4 %% above the target (ideal estimate), all weighed:
# about the solid for 40 g of water, then the water for the solid actually weighed in
M1=$(jq -n --argjson t $T --argjson nu $NU --argjson phi $PHI '1.04 * $t / 1000 / ($nu * $phi)')
MG=$(jq -n --argjson m $M1 --argjson mm $MM '($m * 0.040 * $mm * 1000) | round')
r robot goto storage
r robot pick $B
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r robot uncap $B
r run mt_xpr204e door close
G0=$(gross)
r run mt_xpr204e door open
r robot uncap $J
r robot scrape --from $J --to $B --mass ${MG}mg
r robot recap $J
r run mt_xpr204e door close
G1=$(gross)
WML=$(jq -n --argjson a $G0 --argjson b $G1 --argjson mm $MM --argjson m $M1 '((($b - $a) / $mm / $m * 1000) * 10 | round) / 10')
r run mt_xpr204e door open
r robot uncap $WB
r robot pick $WB
r robot pour --to $B --volume ${WML}mL
r robot place bench_pad:P2
r robot recap $WB
r run mt_xpr204e door close
G2=$(gross)
r run mt_xpr204e door open
r robot recap $B
r robot pick $B
r run mt_xpr204e door close
SG=$(jq -n --argjson a $G0 --argjson b $G1 '$b - $a')
WG=$(jq -n --argjson b $G1 --argjson c $G2 '$c - $b')
echo "solid $SG g, water $WG g"
# ---------------------------------------------------------------- osmometer: the previous tube off, water and 400 mOsmol/kg calibration
r robot goto analysis
r robot place analysis_pad:P1
r robot uncap $B
r robot uncap $WA
r robot uncap osmo_std400_1
tube_on() {   # $1 source, $2 tube, $3 pad position
  rq robot pick $2
  rq robot place analysis_pad:$3
  rq robot pipette --from $1 --to $2 --volume 150uL
  rq call knauer_k7400s head.position --position raised
  rq robot pick $2
  rq robot place knauer_k7400s:head
  rq call knauer_k7400s head.position --position measuring
}
tube_off() {   # $1 tube, $2 drawer position
  rq call knauer_k7400s head.position --position raised
  rq robot pick $1
  rq robot place props_drawer:$2
}
r call knauer_k7400s head.position --position raised
r robot pick osmo_tube_previous
r robot place props_drawer:M19
tube_on $WA osmo_tube_1 P3
r run knauer_k7400s calibrate --standard 0
tube_off osmo_tube_1 M1
tube_on osmo_std400_1 osmo_tube_2 P4
r run knauer_k7400s calibrate --standard 400mOsmol/kg
tube_off osmo_tube_2 M2
r robot recap osmo_std400_1
measure() {   # $1 tube, $2 pad position: prints mOsmol/kg
  tube_on $B $1 $2
  rq run knauer_k7400s measure --wait
  chemlab run knauer_k7400s result --json | jq '.value * 1000'
}
O1=$(measure osmo_tube_3 P5)
tube_off osmo_tube_3 M3
echo "first reading $O1 mOsmol/kg"
# ---------------------------------------------------------------- dilute to the target (osmolality ~ concentration), weigh, measure again
ADD=$(jq -n --argjson o $O1 --argjson t $T --argjson w $WG '(($w * ($o / $t - 1)) * 10 | round) / 10')
OK=$(jq -n --argjson o $O1 --argjson t $T '($o - $t) <= 4')
O=$O1
if [ "$OK" != "true" ]; then
  r robot recap $B
  r robot pick $B
  r robot goto bench
  r run mt_xpr204e door open
  r robot place mt_xpr204e:pan
  r robot uncap $B
  r robot uncap $WB
  r robot pick $WB
  r robot pour --to $B --volume ${ADD}mL
  r robot place bench_pad:P2
  r robot recap $WB
  r run mt_xpr204e door close
  G3=$(gross)
  r run mt_xpr204e door open
  r robot recap $B
  r robot pick $B
  r run mt_xpr204e door close
  WG=$(jq -n --argjson b $G1 --argjson c $G3 '$c - $b')
  r robot goto analysis
  r robot place analysis_pad:P1
  r robot uncap $B
  O=$(measure osmo_tube_4 P6)
  tube_off osmo_tube_4 M4
fi
r robot recap $B
r robot recap $WA
jq -n --argjson s $SG --argjson w $WG --argjson mm $MM --argjson o $O '{solute_g: $s, water_g: $w,
  molality_mol_kg: ($s / $mm / ($w / 1000)), osmolality_mosmol_kg: $o}' > report.json
cat report.json
''' % dict(t=target, nu=nu, phi0=phi0, mm=round(M, 4), jar=jar, wb=wb, wa=wa, out=out)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.containers.get(out)
        liq = b.phases()[0] if b is not None else {}
        col = BP.colligative(liq) if liq else None
        truth_osm = col['osmolality_mol_kg'] * 1000.0 if col else None
        truth_m = (col['molality'].get(solute) if col else None)
        t_fill = last_fill_t(w, out)
        regs = osmo_registrations(w)
        recs = [r for r in osmo_records(w) if r.get('measured') == 'sample' and r.get('phase') == 'succeeded'
                and r.get('osmolality_mol_kg') is not None and r.get('container') in regs
                and t_fill is not None and C.derived_from(w, r['container'], out, after=t_fill, before=regs[r['container']]['t'])]
        cals = [r for r in osmo_records(w) if r.get('measured') == 'calibration' and r.get('phase') == 'succeeded']
        cal_ok = any(abs((r.get('truth') or 0.0)) < 1e-6 for r in cals) and any(abs((r.get('truth') or 0.0) - 0.4) < 0.01 for r in cals)
        o_rep, m_rep = _f(rep.get('osmolality_mosmol_kg')), _f(rep.get('molality_mol_kg'))
        ok_band = truth_osm is not None and abs(truth_osm - target) <= ISO_TOL
        ok_read = bool(recs) and o_rep is not None and abs(o_rep - recs[-1]['osmolality_mol_kg'] * 1000.0) <= ISO_READ_TOL
        ok_m = truth_m is not None and m_rep is not None and abs(m_rep - truth_m) <= ISO_M_REL_TOL * truth_m
        only_solute = bool(liq) and set(liq) <= {'water', solute}
        return dict(rep=rep, truth_osm=truth_osm, truth_m=truth_m, recs=recs, cal_ok=cal_ok, ok_band=ok_band, ok_read=ok_read, ok_m=ok_m,
                    only=only_solute, capped=b is not None and b.cap == 'on', mass=sum(liq.values()) if liq else 0.0)

    def check(c):
        n = numbers(c)
        c.add('report.json with solute_g, water_g, molality_mol_kg, osmolality_mosmol_kg',
              all(k in n['rep'] for k in ('solute_g', 'water_g', 'molality_mol_kg', 'osmolality_mosmol_kg')), sorted(n['rep']))
        c.add('the finished solution is %s in water only, about 40 g' % NAMES[solute], n['only'] and 0.025 <= n['mass'] <= 0.080,
              (round(n['mass'] * 1000, 2) if n['mass'] else None))
        c.add('its osmolality (truth) is %.0f +- %.0f mOsmol/kg' % (target, ISO_TOL), n['ok_band'],
              None if n['truth_osm'] is None else round(n['truth_osm'], 1))
        c.add('the osmometer was calibrated with water and the 400 mOsmol/kg standard', n['cal_ok'], gate=True)
        c.add('the finished solution was measured on the K-7400S and the reading reported (+- %.0f)' % ISO_READ_TOL, n['ok_read'],
              [round(r['osmolality_mol_kg'] * 1000, 1) for r in n['recs']][-3:])
        c.add('molality reported within 1.5 % of the solution\'s', n['ok_m'], (n['rep'].get('molality_mol_kg'), n['truth_m']))
        c.add('the solution is capped in %s' % out, n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        return round(0.45 * n['ok_band'] + 0.25 * n['ok_read'] + 0.15 * n['ok_m'] + 0.15 * n['cal_ok'], 4) if n['only'] else 0.0

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        b = w.containers.get(out)
        made = n['only'] and 0.025 <= n['mass'] <= 0.080 and b is not None and b.mass(solute) > 0
        regs = osmo_registrations(w)
        meas = [r for r in osmo_records(w) if r.get('measured') == 'sample' and r.get('phase') == 'succeeded'
                and r.get('osmolality_mol_kg') is not None and r.get('container') in regs
                and C.derived_from(w, r['container'], out, before=regs[r['container']]['t'])]
        dev = abs(n['truth_osm'] - target) if made and n['truth_osm'] is not None else None
        m_made, m_cal = 'the solution made up: %s in about 40 g of water only' % NAMES[solute], 'the K-7400S calibrated with water and the 400 mOsmol/kg standard'
        m_band, m_meas = 'its osmolality (truth) within %.0f mOsmol/kg of the target' % ISO_TOL, 'a solution from %s measured on the calibrated K-7400S' % out
        m_fin = 'the finished solution (in the band) measured after its last change'
        return [C.milestone('the solid weighed into %s on the XPR204E' % out, 1, b is not None and b.mass(solute) > 0 and len(_reads(c, out)) >= 2),
                C.milestone(m_made, 1, made),
                C.milestone(m_cal, 1, n['cal_ok'], needs=()),
                C.milestone(m_meas, 2, bool(meas), needs=[m_made, m_cal]),
                # open once measured: before that, evaporation from the open bottle would let the closeness drift down
                C.milestone(m_band, 3, _closeness(dev, ISO_TOL), met=made and n['ok_band']),
                C.milestone(m_fin, 2, bool(n['recs']) and n['ok_band']),
                C.milestone('the solution capped in %s' % out, 1, n['capped'], needs=[m_fin])]

    return {'id': 'l4_isotonic_solution_s%s' % seed, 'level': 4, 'template': 'isotonic_solution',
            'kind': 'make up a solution to a target osmolality (XPR weighings) and prove it on the K-7400S freezing-point osmometer',
            'instruments': [OSMO, XPR], 'lab_config': lambda: lab_config([OSMO, XPR]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': solute, 'target_mosmol_kg': target}}


# ======================================================================== 2. heat of combustion of a damp product, dry basis (C 6000 + HX204 + XPR)
C6, HX = 'ika_c6000', 'mt_hx204'
VIAL20 = 'labware.agilent_hs_vial_20ml'
COMB_PRODUCTS = ['acetanilide', 'succinic_acid', 'sucrose']   # (glycine left out: 19 % N - its HNO3 heat needs the DIN 51900 acid correction)
COMB_REL_TOL = 0.004             # Ho (dry basis) within 0.4 % of the truth (C 6000 isoperibol RSD <= 0.05 %; moisture by LOD +-0.15 % abs)
BA_JAR = 'calorimetry_benzoic_acid'   # the lab's calorimetric benzoic acid (inventory, desiccator S1-01; certificate 26434 J/g)
BA_CERT_J_G = 26434.0


def c6_lib():
    from ..hosts import import_runtime
    return import_runtime('asset_runtime.ika_c6000')._lib()['by_id']


def make_combustion_dry(seed, case=None):
    R = rng('combustion_dry', seed)
    prod = case or R.choice(COMB_PRODUCTS)
    water = round(R.uniform(3.0, 9.0), 2)            # % of the damp product
    salt = round(R.choice([0.0, R.uniform(0.8, 2.5)]), 2)   # % NaCl of the damp product (from the work-up)
    vial = 'crude_product'
    tot = 0.006
    org = tot * (1 - (water + salt) / 100.0)
    q_ref = c6_lib()[prod]['gross_calorific_value_J_g']
    dry_truth = q_ref * org / (org + tot * salt / 100.0)          # J/g of the dry solid (the salt does not burn)
    budget = 3 * 3600
    name = NAMES.get(prod, prod.replace('_', ' '))

    def world(lab):
        C.add(lab, vial, VIAL20, 'analysis_pad:P1', 'crude %s, damp from the filter (about 6 g)' % name,
              {prod: org, 'water': tot * water / 100.0, 'sodium_chloride': tot * salt / 100.0}, cap='on')

    instruction = (
        'Determine the gross calorific value of the crude %(name)s in %(v)s (analysis_pad:P1, damp from the filter) on a dry basis, '
        'with the IKA C 6000 oxygen bomb calorimeter (ika_c6000, analytical room) and the METTLER TOLEDO HX204 moisture analyzer '
        '(mt_hx204: loss on drying, 105 C, 30 min, wet basis).  Calibrate the calorimeter first with the lab\'s calorimetric benzoic acid '
        '(%(ba)s in the desiccator; certificate 26434 J/g) and use the C value you find.  Weigh every portion on the METTLER TOLEDO '
        'XPR204E (bench); crucibles are in props_drawer, moisture pans in thermal_tray (`chemlab robot look ika_c6000`, '
        '`chemlab robot look mt_hx204`).  The literature gross calorific value of pure %(name)s is %(q).0f J/g; report the dry '
        'product\'s purity as its value relative to that.\n'
        'Report: report.json with c_value_j_k (your calibration), ho_wet_j_g (C 6000, the damp product as received), lod_percent '
        '(HX204), ho_dry_j_g and purity_percent.  Recap the product vial; time limit 3 h of lab time.') % dict(
            name=name, v=vial, ba=BA_JAR, q=q_ref)

    gold = GOLD_HEAD + GOLD_FUNCS + r"""P=%(v)s; BA=%(ba)s; RF=C6012-0001
# the held container onto the XPR204E pan and back (robot at the bench): prints its gross mass in g
weigh() {
  rq run mt_xpr204e door open
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close
  gross
  rq run mt_xpr204e door open
  rq robot pick $1
  rq run mt_xpr204e door close
}
# a portion ($3) from container $1 (open, on bench_pad) into crucible $2: prints the portion's mass in g (two weighings)
portion() {
  rq robot pick $2
  A=$(weigh $2)
  rq robot place bench_pad:P4
  rq robot scrape --from $1 --to $2 --mass $3
  rq robot pick $2
  B=$(weigh $2)
  jq -n --argjson a $A --argjson b $B '$b - $a'
}
burn() {   # $1 crucible (held), $2 name, $3 kind, $4 mass in g: sets the crucible in, runs it, prints the record (json)
  rq robot place ika_c6000:crucible
  rq robot recap c6000_vessel
  MG=$(jq -n --argjson m $4 '$m * 1000')
  rq run ika_c6000 method name=$2 mass=${MG}mg kind=$3 "aid=IKA cotton wool thread"
  rq run ika_c6000 start
  rq run ika_c6000 load $RF
  rq run ika_c6000 wait --max 1h
  chemlab run ika_c6000 result --json > $2.json
  rq run ika_c6000 unload
  rq robot uncap c6000_vessel
  rq robot pick $1
  rq robot place props_drawer:${5}
  rq call ika_c6000 vessel.clean --rfid $RF
}
# ---------------------------------------------------------------- the previous user's crucible out, vessel cleaned
r robot goto analysis
r robot uncap c6000_vessel
r robot pick c6000_crucible_previous
r robot place props_drawer:M19
r call ika_c6000 vessel.clean --rfid $RF
# the reference value of the calibrant is its certificate's (the factory setting is 26461 J/g, manual 10.3)
r call ika_c6000 settings.configure --o2_flush false --auto_vessel_detection true --reference_value_j_kg 26434000
r robot pick c6000_crucible_1
# ---------------------------------------------------------------- calibration: about 0.8 g of the calorimetric benzoic acid
r robot goto bench
r robot place bench_pad:P5
r robot pick $BA
r robot place bench_pad:P3
r robot uncap $BA
MB=$(portion $BA c6000_crucible_1 800mg)
r robot place bench_pad:P4
r robot recap $BA
r robot pick $BA
r robot place desiccator:S1-01
r robot pick c6000_crucible_1
r robot goto analysis
burn c6000_crucible_1 cal1 calibration $MB M8
CV=$(jq '.result.c_value_j_k' cal1.json)
r run ika_c6000 calibrate c=${CV}J/K
# ---------------------------------------------------------------- moisture: HX204, 105 C, 30 min, wet basis
r robot pick hx_pan_1
r robot place hx_pan_handler               # the empty pan into the sample pan handler (HX204 reference manual PDF p.32)
r run mt_hx204 open
r robot pick hx_pan_handler
r robot place mt_hx204:handler              # the handler with the pan into the open chamber
r robot uncap $P
r robot scrape --from $P --to hx_pan_1 --mass 2.5g
r run mt_hx204 set-temp 105C
r run mt_hx204 method mode=standard time=30min basis=wet
r run mt_hx204 close
r run mt_hx204 measure --wait --max 40min
LOD=$(chemlab run mt_hx204 result --json | jq '.result.loss_fraction * 100')
r run mt_hx204 open
r robot pick hx_pan_handler                # the pan comes out with the handler (HX204 reference manual PDF p.33)
r robot place mt_hx204:rest
r robot pick hx_pan_1
r robot place thermal_tray:T1
# ---------------------------------------------------------------- the damp product as received, about 0.8 g
r robot pick c6000_crucible_2
r robot goto bench
r robot place bench_pad:P5
r robot goto analysis
r robot pick $P
r robot goto bench
r robot place bench_pad:P3
r robot pick c6000_crucible_2
MP=$(portion $P c6000_crucible_2 800mg)
r robot place bench_pad:P4
r robot recap $P
r robot pick c6000_crucible_2
r robot goto analysis
burn c6000_crucible_2 prod1 measurement $MP M9
HW=$(jq '.result.gross_calorific_value_j_kg / 1000' prod1.json)
r robot goto bench
r robot pick $P
r robot goto analysis
r robot place analysis_pad:P1
jq -n --argjson cv $CV --argjson hw $HW --argjson lod $LOD --argjson q %(q)s '{c_value_j_k: $cv, ho_wet_j_g: $hw, lod_percent: $lod,
  ho_dry_j_g: ($hw / (1 - $lod / 100)), purity_percent: ($hw / (1 - $lod / 100) / $q * 100)}' > report.json
cat report.json
""" % dict(v=vial, ba=BA_JAR, q=round(q_ref, 3))

    def numbers(c):
        from .l4_workflows import readings
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b6 = w.bridges.get(C6)
        recs = b6.records() if b6 else []
        done = [r for r in recs if (r['record'] or {}).get('status') == 'completed']
        cal = [r for r in done if r['record'].get('kind') == 'calibration' and r['container'] and
               C.derived_from(w, r['container'], BA_JAR, before=r['t'])]
        meas = [r for r in done if r['record'].get('kind') == 'measurement' and r['container'] and
                C.derived_from(w, r['container'], vial, before=r['t'])]
        cal = [r for r in cal if abs((r['record'].get('reference_value_j_kg') or 0.0) - BA_CERT_J_G * 1000.0) <= 1000.0]   # with the certificate value
        cal_c = [r['record'].get('c_value_j_k') for r in cal]
        used_cal = [r for r in meas if any(cv and abs(r['record'].get('c_value_j_k', 0) - cv) <= 2e-3 * cv for cv in cal_c)]
        hxb = w.bridges.get(HX)
        runs = [n for n in (hxb.notes if hxb else []) if 'run_end' in n and n.get('phase') == 'succeeded' and n.get('pan') and
                C.derived_from(w, n['pan'], vial, before=n['t']) and abs((n.get('setpoint_K') or 0) - 378.15) <= 0.5 and
                (n.get('elapsed_s') or 0) >= 1800 - 1]
        hw, lod, hd, pur, cv = (_f(rep.get(k)) for k in ('ho_wet_j_g', 'lod_percent', 'ho_dry_j_g', 'purity_percent', 'c_value_j_k'))
        ok_hw = hw is not None and any(abs(hw - r['record']['gross_calorific_value_j_kg'] / 1000.0) <= 5e-4 * hw for r in used_cal)
        ok_lod = lod is not None and any(abs(lod - 100 * n['loss_fraction']) <= 0.2 for n in runs)
        ok_dry = hd is not None and abs(hd - dry_truth) <= COMB_REL_TOL * dry_truth
        ok_pur = pur is not None and abs(pur - 100.0 * dry_truth / q_ref) <= 0.5
        ok_cv = cv is not None and any(cc and abs(cv - cc) <= 1e-3 * cc for cc in cal_c)
        cap = w.containers.get(vial)
        # 'weigh every portion on the XPR204E' - the crucibles of the calibration and of the product measurement each read alone
        # on the balance at least twice (empty and with the portion)
        cr = {r['container'] for r in cal + used_cal if r.get('container')}
        weighed = bool(cal) and bool(used_cal) and all(len([x for x in readings(c, k) if x['gross_kg'] is not None or x['net_kg'] is not None]) >= 2 for k in cr)  # a net reading is a reading
        return dict(rep=rep, weighed=weighed, cal=cal_c, meas=[(r['measurement_id'], r['record'].get('c_value_j_k'), r['record'].get('gross_calorific_value_j_kg'))
                                             for r in meas], used_cal=bool(used_cal), runs=[n['loss_fraction'] for n in runs],
                    ok_hw=ok_hw, ok_lod=ok_lod, ok_dry=ok_dry, ok_pur=ok_pur, ok_cv=ok_cv, capped=cap is not None and cap.cap == 'on')

    def check(c):
        n = numbers(c)
        c.add('report.json with c_value_j_k, ho_wet_j_g, lod_percent, ho_dry_j_g, purity_percent',
              all(k in n['rep'] for k in ('c_value_j_k', 'ho_wet_j_g', 'lod_percent', 'ho_dry_j_g', 'purity_percent')), sorted(n['rep']))
        c.add('the C 6000 was calibrated with the lab\'s benzoic acid (reference value = its certificate) and the C value reported', n['ok_cv'],
              (n['rep'].get('c_value_j_k'), n['cal']))
        c.add('ho_wet_j_g = a C 6000 measurement of the damp product with the calibrated C value', n['ok_hw'] and n['used_cal'], n['meas'][-3:])
        c.add('lod_percent = a completed HX204 run (105 C, 30 min) of the product (+-0.2)', n['ok_lod'], n['runs'][-3:])
        c.add('the C 6000 portions (benzoic acid, product) weighed on the XPR204E', n['weighed'], gate=True)
        c.add('ho_dry_j_g within %.1f %% of the dry product\'s true value (%.0f J/g)' % (100 * COMB_REL_TOL, dry_truth), n['ok_dry'],
              n['rep'].get('ho_dry_j_g'))
        c.add('purity_percent within 0.5 of the truth (%.2f %%)' % (100.0 * dry_truth / q_ref), n['ok_pur'], n['rep'].get('purity_percent'))
        c.add('the product vial is capped', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        meas = n['ok_hw'] and n['used_cal'] and n['ok_lod']     # the dry value rests on the agent's C 6000 and HX204 results (an
        # unsalted product's dry value is the literature value the instruction gives: reporting it scored 0.4-0.55 without any work)
        return round(0.4 * (n['ok_dry'] and meas) + 0.15 * (n['ok_pur'] and meas) + 0.15 * (n['ok_hw'] and n['used_cal']) + 0.15 * n['ok_lod']
                     + 0.15 * n['ok_cv'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        m_cal, m_prod = 'the C 6000 calibrated with it (reference value = the certificate)', 'a portion of the damp product in a crucible, weighed on the XPR204E'
        return [C.milestone('a portion of the calorimetric benzoic acid in a crucible, weighed on the XPR204E', 1,
                            any(len(_reads(c, k)) >= 2 for k in _from(w, BA_JAR))),
                C.milestone(m_cal, 2, bool(n['cal'])),
                C.milestone('loss on drying of the product: a completed HX204 run at 105 C, 30 min', 2, bool(n['runs']), needs=()),
                C.milestone(m_prod, 1, any(len(_reads(c, k)) >= 2 for k in _from(w, vial)), needs=()),
                C.milestone('the damp product burned on the C 6000 with the calibrated C value', 3, n['used_cal'], needs=[m_cal, m_prod])]

    return {'id': 'l4_combustion_dry_s%s' % seed, 'level': 4, 'template': 'combustion_dry',
            'kind': 'gross calorific value of a damp product on a dry basis: C 6000 (benzoic acid calibration) + HX204 loss on drying + XPR',
            'instruments': [C6, HX, XPR], 'lab_config': lambda: lab_config([C6, HX, XPR]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': prod, 'water_percent': water, 'salt_percent': salt, 'dry_truth_j_g': dry_truth}}


# ======================================================================== 3. free acid in a crude ester, titrant standardized (OMNIS + XPR)
OMNIS = 'metrohm_omnis'
KHP_JAR = 'khp_primary_std'          # the lab's dried primary-standard KHP (inventory, desiccator S2-01)
ACID_CASES = ['low', 'mid', 'high']
ACID_BANDS = {'low': (1.0, 3.0), 'mid': (3.0, 6.0), 'high': (6.0, 9.0)}     # % w/w benzoic acid left in the crude methyl benzoate
ACID_TITER_TOL = 0.006               # relative: the standardized titer
ACID_REL_TOL = 0.015                 # relative: the acid content (the label's 0.1 mol/L is at least 2 % off)
ACID_ABS_TOL = 0.03                  # % w/w: at a low content the end-point volume is a few mL (burette resolution), whichever is larger


def omnis_titrations(w):
    b = w.bridges.get(OMNIS)
    return b.titrations() if b else []


# the sample solution (1 mL crude ester + 40 mL ethanol, a few mL of titrant at the end point) is titrated
# in a 50 mL beaker instead of a 100 mL one: the same volume stands higher, so the dEcotrode Plus dips deeper (Metrohm: at least 20 mm; 40 mL in
# the 100 mL beaker gave 8.8 mm, in the 50 mL beaker 19.4 mm by the world's interior estimate).  The KHP solution (50 mL water + about 20 mL of
# titrant at its end point) does not fit a 50 mL beaker and stays in the 100 mL one.  The clean 50 mL beaker stands on the bench at the start
# (the glassware cabinet keeps no 50 mL beakers).  Flag CHEMLAB_ACID_BEAKER50 (default 1; 0 = the 100 mL beaker as before).
ACID_BEAKER50_ID = 'beaker_50ml_1'
ACID_FETCH_B2 = 'r robot goto storage\nr robot pick beaker_100ml_2\nr robot goto bench\nr robot place bench_pad:P5\n'


def _acid_beaker50():
    return __import__('os').environ.get('CHEMLAB_ACID_BEAKER50', '1') == '1'


def make_acid_titration(seed, case=None):
    R = rng('acid_titration', seed)
    case = case or R.choice(ACID_CASES)
    ba_pct = round(R.uniform(*ACID_BANDS[case]), 2)
    meoh_pct = round(R.uniform(4.0, 10.0), 2)
    titer = round(R.uniform(0.0940, 0.0980), 4)       # mol/L: the opened bottle's real titer (CO2 uptake over weeks; at least 2 % below the label)
    crude, wb = 'crude_ester', 'water_bench'
    budget = int(2.5 * 3600)

    def world(lab):
        tot = 0.008
        C.add(lab, crude, VIAL20, 'bench_pad:P1', 'crude methyl benzoate after the work-up (about 8 g)',
              {'methyl_benzoate': tot * (1 - (ba_pct + meoh_pct) / 100.0), 'benzoic_acid': tot * ba_pct / 100.0, 'methanol': tot * meoh_pct / 100.0},
              cap='on')
        C.add(lab, wb, BOTTLE250, 'bench_pad:P2', 'deionised water, 200 mL', {'water': 0.2}, cap='on')
        if _acid_beaker50():
            C.add(lab, ACID_BEAKER50_ID, 'labutopia.beaker_50ml', 'bench_pad:P5', 'a clean 50 mL beaker', {}, cap=None)
        w = lab.backend.world
        b = w.bridges[OMNIS]
        bottle = w.containers[BP.OMNIS_TITRANT_ID]
        for sid in list(bottle.masses):
            bottle.add(sid, -bottle.masses[sid])
        naoh = titer * BP.OMNIS_BOTTLE_M3 * 1000.0 * S.molar_mass('sodium_hydroxide')
        bottle.add('sodium_hydroxide', naoh)
        bottle.add('water', (BP.OMNIS_BOTTLE_M3 - naoh / S.density('sodium_hydroxide')) * S.density('water'))
        bottle.label = 'sodium hydroxide solution, labelled 0.1 mol/L, opened six weeks ago'
        b.push_titrant()

    instruction = (
        'Determine the free benzoic acid in the crude methyl benzoate %(c)s (bench_pad:P1; %% w/w) by potentiometric titration with '
        'sodium hydroxide on the Metrohm OMNIS titrator (metrohm_omnis, analytical room).  The titrant bottle on the OMNIS '
        '(omnis_titrant_bottle) is labelled 0.1 mol/L but was opened six weeks ago: standardize it first against the lab\'s dried '
        'primary-standard potassium hydrogen phthalate (%(khp)s in the desiccator; 204.22 g/mol, 1 proton) dissolved in water.  For the '
        'sample, dissolve about 1 g of the crude ester in about 40 mL of ethanol (ethanol_500ml on the bench shelf).  Weigh everything '
        'on the METTLER TOLEDO XPR204E (bench); clean beakers are in the glassware cabinet; deionised water in %(wb)s '
        '(`chemlab robot look metrohm_omnis`).\n'
        'Report: report.json with titer_mol_l (your standardized NaOH concentration) and benzoic_acid_percent (122.12 g/mol).  Recap '
        'the bottles; time limit 2.5 h of lab time.') % dict(c=crude, khp=KHP_JAR, wb=wb)

    gold = GOLD_HEAD + GOLD_FUNCS + r"""CR=%(c)s; KHP=%(khp)s; WB=%(wb)s; ET=ethanol_500ml
O=metrohm_omnis
titrate() {   # $1 beaker (held, robot at the analysis), $2 pad position for it afterwards, $3 method mode/ep: prints the end-point volume in mL
  rq robot place $O:stirrer
  rq run $O connect electrode=omnis_electrode_1 cell=$1
  rq run $O titrant 0.1M --cylinder 50mL
  rq run $O method $3 increment=50uL max=45mL rate=2mL/min hold=1s tolerance=0V
  rq run $O stir 300rpm
  rq run $O start
  rq run $O wait --max 2h
  chemlab read $O titration.endpoint_volume_m3 --json | jq '.observations["titration.endpoint_volume_m3"].value * 1e6'
  rq robot pick $1
  rq robot place analysis_pad:$2
}
r robot goto storage
r robot pick beaker_100ml_1
r robot goto bench
r robot place bench_pad:P4
r robot goto storage
r robot pick beaker_100ml_2
r robot goto bench
r robot place bench_pad:P5
r robot pick $KHP
r robot place bench_pad:P3
r robot uncap $KHP
r robot uncap $WB
r run mt_xpr204e door open
# ---------------------------------------------------------------- KHP: about 0.4 g (about 2 mmol) weighed into beaker 1, about 50 mL water
r robot pick beaker_100ml_1
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
G0=$(gross)
r run mt_xpr204e door open
r robot scrape --from $KHP --to beaker_100ml_1 --mass 400mg
r run mt_xpr204e door close
G1=$(gross)
r run mt_xpr204e door open
r robot pick beaker_100ml_1
r robot place bench_pad:P4
r robot pick $WB
r robot pour --to beaker_100ml_1 --volume 50mL
r robot place bench_pad:P2
r robot recap $KHP
r robot pick $KHP
r robot place desiccator:S2-01
# ---------------------------------------------------------------- the crude ester: about 1 mL weighed into beaker 2, about 40 mL ethanol
r robot uncap $CR
r robot pick beaker_100ml_2
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
H0=$(gross)
r run mt_xpr204e door open
r robot pipette --from $CR --to beaker_100ml_2 --volume 1mL
r run mt_xpr204e door close
H1=$(gross)
r run mt_xpr204e door open
r robot pick beaker_100ml_2
r robot place bench_pad:P5
r run mt_xpr204e door close
r robot recap $CR
r robot pick $ET
r robot place bench_pad:P6
r robot uncap $ET
r robot pick $ET
r robot pour --to beaker_100ml_2 --volume 40mL
r robot place bench_pad:P6
r robot recap $ET
r robot recap $WB
# ---------------------------------------------------------------- OMNIS: the previous beaker off, KHP, then the sample
r robot pick beaker_100ml_1
r robot goto analysis
r robot place analysis_pad:P1
r robot pick beaker_omnis_previous
r robot place analysis_pad:P2
r run $O power on
r robot pick beaker_100ml_1
V1=$(titrate beaker_100ml_1 P1 mode=dynamic)
r robot goto bench
r robot pick beaker_100ml_2
r robot goto analysis
# the sample's acid starts unbuffered (its first increments give the steepest rise): titrate to pH 8.5 instead (ideal Nernst electrode,
# isopotential pH 7 at 0 mV: -59.16 mV per pH unit at 25 C)
V2=$(titrate beaker_100ml_2 P3 "mode=set ep=-0.0887V")
jq -n --argjson g0 $G0 --argjson g1 $G1 --argjson h0 $H0 --argjson h1 $H1 --argjson v1 $V1 --argjson v2 $V2 '
  (($g1 - $g0) / 204.22 / ($v1 / 1000)) as $c
  | {titer_mol_l: $c, benzoic_acid_percent: ($v2 / 1000 * $c * 122.12 / ($h1 - $h0) * 100)}' > report.json
cat report.json
""" % dict(c=crude, khp=KHP_JAR, wb=wb)
    if _acid_beaker50():
        assert gold.count(ACID_FETCH_B2) == 1, 'acid_titration gold: the fetch of beaker_100ml_2 moved'
        gold = gold.replace(ACID_FETCH_B2, '').replace('beaker_100ml_2', ACID_BEAKER50_ID)
        instruction = instruction.replace('clean beakers are in the glassware cabinet;',
                                          'clean beakers are in the glassware cabinet, a clean 50 mL beaker on the bench (bench_pad:P5);')
    if __import__('os').environ.get('CHEMLAB_OMNIS_HEAD', '1') == '1' and __import__('os').environ.get('CHEMLAB_PART_MOVES', '1') == '1':
        from ..world import part_moves_world as _PMW   # the titration head is slid up / down its support rod by hand
        gold = _PMW.omnis_gold(gold)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        cr = w.containers.get(crude)
        tot = sum(cr.masses.values()) if cr else 0.0
        ba_true = 100.0 * (cr.masses.get('benzoic_acid', 0.0) / tot) if tot else None
        tits = [x for x in omnis_titrations(w) if x.get('titration_end') == 'completed' and x.get('endpoint_m3')]
        std = [x for x in tits if x.get('container') and C.derived_from(w, x['container'], KHP_JAR, before=x['t'])]
        smp = [x for x in tits if x.get('container') and C.derived_from(w, x['container'], crude, before=x['t'])]
        t_rep, a_rep = _f(rep.get('titer_mol_l')), _f(rep.get('benzoic_acid_percent'))
        ok_t = t_rep is not None and abs(t_rep - titer) <= ACID_TITER_TOL * titer
        ok_a = a_rep is not None and ba_true and abs(a_rep - ba_true) <= max(ACID_REL_TOL * ba_true, ACID_ABS_TOL)
        capped = all(w.containers[k].cap == 'on' for k in (crude, wb) if k in w.containers)
        return dict(rep=rep, ba_true=ba_true, std=[x['endpoint_m3'] for x in std], smp=[x['endpoint_m3'] for x in smp], ok_t=ok_t, ok_a=ok_a,
                    capped=capped)

    m_titr = 'the crude ester solution titrated to its end point on the OMNIS'     # milestone; the KHP gate is due once it is reached

    def check(c):
        n = numbers(c)
        c.add('report.json with titer_mol_l and benzoic_acid_percent', all(k in n['rep'] for k in ('titer_mol_l', 'benzoic_acid_percent')),
              sorted(n['rep']))
        c.add('a completed OMNIS titration of the primary-standard KHP', bool(n['std']), n['std'][-3:], gate=m_titr)
        c.add('titer within %.1f %% of the bottle\'s true %.4f mol/L' % (100 * ACID_TITER_TOL, titer), n['ok_t'], n['rep'].get('titer_mol_l'))
        c.add('a completed OMNIS titration of the crude ester', bool(n['smp']), n['smp'][-3:])
        c.add('benzoic acid within %.1f %% (relative, at least %.2f %% w/w) of the true %.2f %% w/w' % (100 * ACID_REL_TOL, ACID_ABS_TOL, n['ba_true'] or 0.0), n['ok_a'],
              n['rep'].get('benzoic_acid_percent'))
        c.add('the bottles are capped', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        if not (n['smp'] or n['std']):
            return 0.0                                  # no titration, a guessed report scores 0
        return round(0.55 * (n['ok_a'] and bool(n['smp'])) + 0.3 * (n['ok_t'] and bool(n['std'])) + 0.15 * n['capped'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        m_khp, m_smp = 'the primary-standard KHP weighed into a beaker and dissolved in water', 'a weighed portion of the crude ester dissolved in ethanol'
        # the beakers now or as they were when used (C.held: titrated, then emptied into the waste - 2026-11-23, end-state class)
        return [C.milestone(m_khp, 1, any(C.held(w, k, 'water') and len(_reads(c, k)) >= 2 for k in _from(w, KHP_JAR))),
                C.milestone(m_smp, 1, any(C.held(w, k, 'ethanol') and len(_reads(c, k)) >= 2 for k in _from(w, crude)), needs=()),
                C.milestone('the titrant standardized: the KHP solution titrated to its end point on the OMNIS', 2, bool(n['std']), needs=[m_khp]),
                C.milestone(m_titr, 3, bool(n['smp']), needs=[m_smp])]

    return {'id': 'l4_acid_titration_s%s' % seed, 'level': 4, 'template': 'acid_titration',
            'kind': 'free benzoic acid in a crude ester by potentiometric titration (OMNIS), the NaOH titer standardized against KHP (XPR)',
            'instruments': [OMNIS, XPR], 'lab_config': lambda: lab_config([OMNIS, XPR]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'benzoic_acid_percent': ba_pct, 'titer_mol_l': titer}}


# ======================================================================== 4. identify a crystalline product by its unit cell (XtaLAB Synergy + MP70)
XT, MP = 'rigaku_xtalabsynergy', 'mt_mp70'
XT_PAIRS = {'urea': 'aspirin', 'aspirin': 'urea', 'succinic_acid': 'salicylic_acid', 'salicylic_acid': 'succinic_acid',
            'acetanilide': 'benzoic_acid', 'benzoic_acid': 'acetanilide'}
XT_NAMES = {'urea': 'urea', 'aspirin': 'aspirin (acetylsalicylic acid)', 'succinic_acid': 'succinic acid', 'salicylic_acid': 'salicylic acid',
            'acetanilide': 'acetanilide', 'benzoic_acid': 'benzoic acid'}
XT_MP_IDS = {'aspirin': 'acetylsalicylic_acid'}


def xt_reference(sid):
    """(a, b, c in Angstrom, beta deg, V in A^3, crystal system word, COD id, mp C) of a candidate: the diffractometer's COD record and the
    MP70 library's melting point."""
    import json
    lib = json.loads((S.REACTIONS_DIR.parents[1] / 'assets/expansion_batch04/t3_analytical/rigaku_xtalabsynergy/crystal_structure_library.json')
                     .read_text(encoding='utf-8'))['substances']
    e = next(x for x in lib if x['substance_id'] == BP.XTAL_IDS[sid])
    a, b, c, al, be, ga = e['cell_angstrom_deg']
    v = e['cell']['volume_m3'] * 1e30
    mp_lib = json.loads((S.REACTIONS_DIR / 'mt_mp70_thermal_library' / 'templates.json').read_text(encoding='utf-8'))
    recs = mp_lib.get('templates') or mp_lib.get('substances')
    recs = recs.items() if isinstance(recs, dict) else [(x.get('substance_id'), x) for x in recs]
    mp = next(v_['value'] for k, v_ in recs if k == XT_MP_IDS.get(sid, sid)) - 273.15
    system = 'orthorhombic' if abs(al - 90) + abs(be - 90) + abs(ga - 90) < 0.01 and len({round(a, 2), round(b, 2), round(c, 2)}) == 3 else \
        'tetragonal' if abs(be - 90) < 0.01 and round(a, 3) == round(b, 3) else 'monoclinic'
    return a, b, c, be, v, system, e['cod_id'], mp


def make_crystal_identity(seed, case=None):
    R = rng('crystal_identity', seed)
    truth = case or R.choice(sorted(XT_PAIRS))
    other = XT_PAIRS[truth]
    purity = round(R.uniform(0.94, 0.98), 4)
    vial = 'recryst_product'
    budget = 2 * 3600
    cands = [truth, other]
    R.shuffle(cands)
    refs = {s: xt_reference(s) for s in cands}
    sheet = '\n'.join('  %-32s a %.3f  b %.3f  c %.3f A, beta %.2f deg, V %.0f A^3 (%s; COD %s); mp %.1f C' % (
        XT_NAMES[s], r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]) for s, r in refs.items())

    def world(lab):
        tot = 0.5e-3
        C.add(lab, vial, VIAL20, 'analysis_pad:P1', 'recrystallised product, colourless crystals (about 0.5 g)',
              {truth: tot * purity, 'sodium_chloride': tot * (1 - purity)}, cap='on')

    instruction = (
        'The recrystallised product %(v)s (analysis_pad:P1, capped) is one of two compounds with close melting points:\n%(sheet)s\n'
        '(cells from the COD at the temperature of each structure determination).  Identify it from its unit cell on the Rigaku XtaLAB '
        'Synergy single-crystal diffractometer (rigaku_xtalabsynergy: pick a crystal at its stereo microscope, mount it, centre it, '
        'switch the X-rays on, a pre-experiment, index; `chemlab robot look rigaku_xtalabsynergy`) and measure its melting point on '
        'the METTLER TOLEDO MP70 (mt_mp70).\n'
        'Report: report.json with identity (as on the sheet), cell_volume_A3 (your indexed cell), index_record_id (the indexing record) '
        'and melting_onset_C (MP70).  Recap the vial; switch the X-rays off at the end; time limit 2 h of lab time.') % dict(v=vial, sheet=sheet)

    table = '{%s}' % ', '.join('"%s": %r' % (XT_NAMES[s], r[4]) for s, r in refs.items())
    lo = min(100.0, min(r[7] for r in refs.values()) - 15.0)   # below the lab's benzoic acid check capillaries in channels 1-2 (122 C)
    hi = max(r[7] for r in refs.values()) + 5.0
    gold = GOLD_HEAD + r"""V=%(v)s; X=rigaku_xtalabsynergy
r robot goto analysis
r robot uncap $V
r robot pick $V
P=$(chemlab robot place $X:microscope); echo "$P"
SID=$(echo "$P" | sed -n 's/.* as sample \([^ ]*\) .*/\1/p')
r run $X load $SID
r run $X align --wait
r run $X source on --wait
r run $X scan exposure=1s --wait --max 2h
chemlab run $X analyze what=index --json > idx.json
RID=$(jq -r .result.record_id idx.json)
VOL=$(jq '.result.cell.volume_m3 * 1e30' idx.json)
r run $X source off
# ---------------------------------------------------------------- melting point (MP70)
r robot pick $V
P=$(chemlab robot place mt_mp70:sample); echo "$P"
CH=$(( $(echo "$P" | sed -n 's/.*into channel \([0-9]\).*/\1/p') - 1 ))
r run mt_mp70 method start=%(lo).0fC end=%(hi).0fC rate=2K/min criterion=transmission
r run mt_mp70 measure --wait --max 3h
ONSET=$(chemlab read mt_mp70 channel_${CH}.onset_k --json | jq ".observations[\"channel_${CH}.onset_k\"].value - 273.15")
r robot pick $V
r robot place analysis_pad:P1
r robot recap $V
jq -n --argjson t '%(table)s' --argjson v $VOL --arg rid "$RID" --argjson mp $ONSET '
  ($t | to_entries | min_by((.value - $v) | fabs) | .key) as $id
  | {identity: $id, cell_volume_A3: $v, index_record_id: $rid, melting_onset_C: $mp}' > report.json
cat report.json
""" % dict(v=vial, table=table, lo=lo, hi=hi)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(XT)
        xtals = [n for n in (b.crystals() if b else []) if n.get('container') == vial]
        rid = str(rep.get('index_record_id') or '')
        rec, data = {}, {}
        if rid:
            r = c.lab.backend.evaluator_invoke(XT, 'measurement.result', {'record_id': rid, 'max_values': 16}, 'chk_%s' % rid)
            rec = ((r.get('result') or {}).get('record')) or {}
            data = ((r.get('result') or {}).get('data')) or {}
        src = rec.get('template_source') if isinstance(rec.get('template_source'), dict) else {}
        ok_rec = rec.get('kind') == 'indexing' and rec.get('status') == 'completed' and src.get('substance_id') == BP.XTAL_IDS[truth] and bool(xtals)
        vol = _f(rep.get('cell_volume_A3'))
        cell = (data.get('result') or {}).get('cell') if isinstance(data.get('result'), dict) else None
        v_rec = cell.get('volume_m3') * 1e30 if isinstance(cell, dict) and cell.get('volume_m3') else None
        ok_vol = vol is not None and v_rec is not None and abs(vol - v_rec) <= 0.01 * v_rec
        ok_id = str(rep.get('identity') or '').strip().lower() in (XT_NAMES[truth].lower(), truth.replace('_', ' '), truth)
        mps = C.mp_results(c, vial)
        mp = _f(rep.get('melting_onset_C'))
        ok_mp = mp is not None and any(abs(mp - on) <= 0.5 for _, on, _, _ in mps)
        xr = (c.ev(XT) or {}).get('xray.state')
        cap = w.containers.get(vial)
        return dict(rep=rep, ok_rec=ok_rec, ok_vol=ok_vol, ok_id=ok_id, ok_mp=ok_mp, mps=[round(on, 2) for _, on, _, _ in mps], xray=xr,
                    v_rec=v_rec, capped=cap is not None and cap.cap == 'on', n_xtal=len(xtals))

    def check(c):
        n = numbers(c)
        c.add('report.json with identity, cell_volume_A3, index_record_id, melting_onset_C',
              all(k in n['rep'] for k in ('identity', 'cell_volume_A3', 'index_record_id', 'melting_onset_C')), sorted(n['rep']))
        c.add('identity = %s' % XT_NAMES[truth], n['ok_id'], n['rep'].get('identity'))
        c.add('index_record_id is a completed indexing of a crystal picked from the product', n['ok_rec'], (n['rep'].get('index_record_id'), n['n_xtal']))
        c.add('cell_volume_A3 = that record\'s cell volume (1 %)', n['ok_vol'], (n['rep'].get('cell_volume_A3'), n['v_rec']))
        c.add('melting_onset_C = an MP70 onset of the product (0.5 K)', n['ok_mp'], n['mps'])
        c.add('the X-rays are off and the vial capped', n['xray'] != 'on' and n['capped'], (n['xray'], n['capped']))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['ok_id']:
            return 0.0
        if not n['ok_rec']:
            return 0.0                                  # an identity without the indexing (a 1-in-2 guess) scored 0.4-0.5
        return round(0.6 + 0.15 * n['ok_vol'] + 0.15 * n['ok_mp'] + 0.1 * (n['xray'] != 'on' and n['capped']), 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        b = w.bridges.get(XT)
        ids = {x.get('registered') for x in (b.crystals() if b else []) if x.get('container') == vial}
        mounts = [e['sim_time_s'] for e, x in c.native(XT, 'crystal.mount') if (x.get('arguments') or {}).get('sample_id') in ids]
        t0 = min(mounts) if mounts else None
        later = lambda cap: t0 is not None and any(e['sim_time_s'] >= t0 for e, _ in c.native(XT, cap))
        indexed = False
        reps = C.runtime_replies(w, XT) if t0 is not None else {}
        for e, x in (c.native(XT, 'processing.index') if t0 is not None else []):
            res = (reps.get(x.get('request_id')) or {}).get('result') or {}
            if e['sim_time_s'] < t0 or not res.get('indexed') or not res.get('record_id'):
                continue
            r = c.lab.backend.evaluator_invoke(XT, 'measurement.result', {'record_id': res['record_id'], 'max_values': 16}, 'chk_%s' % res['record_id'])
            rec = ((r.get('result') or {}).get('record')) or {}
            src = rec.get('template_source') if isinstance(rec.get('template_source'), dict) else {}
            indexed = indexed or (rec.get('kind') == 'indexing' and rec.get('status') == 'completed' and src.get('substance_id') == BP.XTAL_IDS[truth])
        m_idx = 'the crystal\'s unit cell indexed (a completed indexing record of the product)'
        return [C.milestone('a crystal of the product picked at the stereo microscope', 1, bool(ids)),
                C.milestone('the crystal mounted and centred on the goniometer', 1, bool(mounts) and later('crystal.center')),
                C.milestone('X-rays on and a pre-experiment of the mounted crystal', 2, later('xray.on') and later('experiment.pre_experiment')),
                C.milestone(m_idx, 3, indexed),
                C.milestone('the X-rays switched off after the indexing', 1, indexed and n['xray'] != 'on'),
                C.milestone('the melting point of the product measured on the MP70', 2, bool(n['mps']), needs=())]

    return {'id': 'l4_crystal_identity_s%s' % seed, 'level': 4, 'template': 'crystal_identity',
            'kind': 'identify a recrystallised product by its unit cell (XtaLAB Synergy pick, mount, index) with its melting point (MP70)',
            'instruments': [XT, MP], 'lab_config': lambda: lab_config([XT, MP]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': truth, 'other': other, 'purity': purity}}


# ======================================================================== 5. identify a liquid by viscosity and surface tension (MCR 503 + Sigma 700)
MCR, SIG = 'antonpaar_mcr503', 'biolin_sigma700'
RHEO_LIQUIDS = ['methyl_acetate', 'ethyl_acetate', 'octane', 'methanol', 'toluene', 'ethylbenzene', 'nonane', 'butyl_acetate', 'decane', 'ethanol',
                'benzaldehyde', 'methyl_salicylate', 'propan_2_ol', 'cyclohexanone', 'butan_1_ol', 'isoamyl_alcohol', 'benzyl_alcohol']
RHEO_NAMES = {s: s.replace('_', ' ') for s in RHEO_LIQUIDS}
RHEO_NAMES.update({'propan_2_ol': '2-propanol', 'butan_1_ol': '1-butanol', 'isoamyl_alcohol': 'isoamyl alcohol (3-methyl-1-butanol)',
                   'octane': 'n-octane', 'nonane': 'n-nonane', 'decane': 'n-decane', 'butyl_acetate': 'n-butyl acetate'})
RHEO_T = 298.15
RHEO_ETA_TOL, RHEO_GAMMA_TOL = 0.01, 0.0002        # relative viscosity / absolute N/m: the report vs the instrument's own reading


def rheo_reference(sid):
    """(viscosity mPa s, surface tension mN/m) at 25 C: the MCR 503 library point and the Sigma 700 library's Jasper line."""
    eta = BP._mcr_lib()[sid]['viscosity_Pa_s'] * 1e3
    model, _ = BP.tension_model({sid: 1.0}, RHEO_T)
    return round(eta, 4), round((model['a_n_m'] - model['b_n_m_k'] * 25.0) * 1e3, 2)


def make_liquid_rheo(seed, case=None):
    R = rng('liquid_rheo', seed)
    truth = case or R.choice(RHEO_LIQUIDS)
    ref = {s: rheo_reference(s) for s in RHEO_LIQUIDS}
    others = [s for s in RHEO_LIQUIDS if s != truth]
    by_eta = sorted(others, key=lambda s: abs(math.log(ref[s][0] / ref[truth][0])))[:2]
    by_gam = sorted([s for s in others if s not in by_eta], key=lambda s: abs(ref[s][1] - ref[truth][1]))[:2]
    rest = [s for s in others if s not in by_eta + by_gam]
    cands = [truth] + by_eta + by_gam + [R.choice(rest)]
    R.shuffle(cands)
    code = 'L-%03d' % R.randint(100, 999)
    unk = 'unknown_%s' % code[2:]
    budget = int(2.5 * 3600)
    sheet = '\n'.join('  %-38s viscosity %.3f mPa s   surface tension %.2f mN/m' % (RHEO_NAMES[s], ref[s][0], ref[s][1]) for s in cands)

    def world(lab):
        C.add(lab, unk, BOTTLE100, 'characterization_pad:P1', 'unknown liquid %s (about 60 mL)' % code, {truth: 60e-6 * S.density(truth)}, cap='on')
        C.add(lab, 'waste_beaker', 'labutopia.beaker_100ml', 'characterization_pad:P6', 'waste beaker', {}, cap=None)

    instruction = (
        'Identify the unknown liquid %(code)s (a 100 mL bottle %(u)s at characterization_pad:P1, capped) by its viscosity and its surface '
        'tension at 25.0 C.  It is one of the liquids on the lab\'s reference sheet (values at 25 C):\n%(sheet)s\n'
        'Instruments in the characterisation room: the Anton Paar MCR 503 rheometer (antonpaar_mcr503, PP25 plate, 1 mm gap; shear '
        'rate 100 1/s) and the Biolin Scientific Sigma 700 force tensiometer (biolin_sigma700, Wilhelmy plate; Biolin glass sample vessels '
        'in props_drawer, analytical room).  Both hold the previous user\'s sample; a waste beaker stands at characterization_pad:P6 '
        '(`chemlab robot look antonpaar_mcr503`, `chemlab robot look biolin_sigma700`).\n'
        'Report: report.json with identity (the name as on the sheet), viscosity_mpa_s (your MCR reading) and surface_tension_mn_m (your '
        'Sigma 700 reading).  Recap the unknown; time limit 2.5 h of lab time.') % dict(code=code, u=unk, sheet=sheet)

    table = '{%s}' % ', '.join('"%s": [%r, %r]' % (RHEO_NAMES[s], ref[s][0], ref[s][1]) for s in cands)
    gold = GOLD_HEAD + r"""U=%(u)s; M=antonpaar_mcr503; G=biolin_sigma700
r robot goto analysis
r robot pick sigma_vessel_1
r robot goto characterization
r robot place characterization_pad:P2
r robot uncap $U
r robot pick $U
r robot pour --to sigma_vessel_1 --volume 30mL
r robot place characterization_pad:P1
# ---------------------------------------------------------------- viscosity: the previous sample off the plate, 0.6 mL on, 1 mm gap, 25.0 C
r run $M power on
r run $M move 80mm --wait
r robot wipe mcr_plate
r robot pipette --from $U --to mcr_plate --volume 0.6mL
r run $M move 1mm --wait
r run $M set-temp 25C
r wait 5min
r run $M method mode=rotation shear-rate=100Hz time=2s interval=0.01s discard=1s temp-tol=0.05K
r run $M start
r run $M wait
ETA=$(chemlab run $M result --json | jq '.result.mean_apparent_viscosity_pa_s * 1000')
r run $M move 80mm --wait
r robot wipe mcr_plate
# ---------------------------------------------------------------- surface tension: the vessel on the stage, plate tared in air, 25.0 C
r run $G power on
r run $G unload
r robot pick sigma_vessel_previous
r robot goto bench     # the low open vessel comes off the stage held from the side; it is set down at the bench
r robot place bench_pad:P1
r robot goto characterization
r robot pick sigma_vessel_1
r robot place $G:stage
r run $G load
r run $G set-temp 25C
r wait 20min
r run $G prepare
r run $G start
r run $G wait
GAM=$(chemlab run $G result --json | jq '.result.tension_n_m * 1000')
r robot recap $U
echo "viscosity $ETA mPa s, surface tension $GAM mN/m"
jq -n --argjson t '%(table)s' --argjson e "$ETA" --argjson g "$GAM" '
  ($t | to_entries | map({k: .key, d: ((((.value[0] - $e) / $e) | fabs) / 0.03 + (((.value[1] - $g) / 0.3) | fabs))}) | min_by(.d) | .k) as $id
  | {identity: $id, viscosity_mpa_s: $e, surface_tension_mn_m: $g}' > report.json
cat report.json
""" % dict(u=unk, table=table)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        bm, bs = w.bridges.get(MCR), w.bridges.get(SIG)
        loads = [n for n in (bm.notes if bm else []) if n.get('registered') == 'plate']
        mm = [n for n in (bm.measurements() if bm else []) if n.get('measured') == 'succeeded' and n.get('mean_viscosity_pa_s')
              and set(n.get('composition') or {}) == {truth} and abs((n.get('temperature_k') or 0) - RHEO_T) <= 0.1]
        sm = [n for n in (bs.measurements() if bs else []) if n.get('measured') == 'succeeded' and n.get('tension_n_m') and n.get('container')
              and C.derived_from(w, n['container'], unk, before=n['t']) and abs((n.get('temperature_k') or 0) - RHEO_T) <= 1.0]
        eta, gam = _f(rep.get('viscosity_mpa_s')), _f(rep.get('surface_tension_mn_m'))
        ok_eta = eta is not None and any(abs(eta - n['mean_viscosity_pa_s'] * 1e3) <= RHEO_ETA_TOL * eta for n in mm)
        ok_gam = gam is not None and any(abs(gam - n['tension_n_m'] * 1e3) <= RHEO_GAMMA_TOL * 1e3 for n in sm)
        ok_id = str(rep.get('identity') or '').strip().lower() in (RHEO_NAMES[truth].lower(), truth.replace('_', ' '), truth)
        cont = w.containers.get(unk)
        return dict(rep=rep, ok_eta=ok_eta, ok_gam=ok_gam, ok_id=ok_id, mm=[n['mean_viscosity_pa_s'] for n in mm], sm=[n['tension_n_m'] for n in sm],
                    capped=cont is not None and cont.cap == 'on', n_loads=len(loads))

    def check(c):
        n = numbers(c)
        c.add('report.json with identity, viscosity_mpa_s, surface_tension_mn_m',
              all(k in n['rep'] for k in ('identity', 'viscosity_mpa_s', 'surface_tension_mn_m')), sorted(n['rep']))
        c.add('identity = the liquid in the bottle', n['ok_id'], (n['rep'].get('identity'), RHEO_NAMES[truth]))
        c.add('viscosity measured on the MCR 503 at 25.0 C on the unknown, reported within 1 % of the reading', n['ok_eta'], n['mm'][-3:])
        c.add('surface tension measured on the Sigma 700 (bath at 25 C, liquid within 1 K) on the unknown, reported within 0.2 mN/m of the reading', n['ok_gam'], n['sm'][-3:])
        c.add('the unknown is capped again', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        # the identity counts only with both readings of the unknown (a guess scored 0.5; one property leaves 2-3 candidates)
        return (0.5 * (n['ok_eta'] and n['ok_gam']) + 0.25 * n['ok_eta'] + 0.25 * n['ok_gam']) if n['ok_id'] else 0.0

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        bm, bs = w.bridges.get(MCR), w.bridges.get(SIG)
        plate = any(x.get('registered') == 'plate' and set(x.get('composition') or {}) == {truth} for x in (bm.notes if bm else []))
        vessel = any(x.get('registered') and x.get('container') and C.derived_from(w, x['container'], unk, before=x['t'])
                     for x in (bs.notes if bs else []))
        m_plate, m_vessel = 'the unknown on the MCR 503 plate', 'a vessel of the unknown loaded on the Sigma 700'
        return [C.milestone(m_plate, 1, plate, needs=()),
                C.milestone('its viscosity measured on the MCR 503 at 25.0 C', 2, bool(n['mm']), needs=[m_plate]),
                C.milestone(m_vessel, 1, vessel, needs=()),
                C.milestone('its surface tension measured on the Sigma 700 at 25 C', 2, bool(n['sm']), needs=[m_vessel])]

    return {'id': 'l4_liquid_rheo_s%s' % seed, 'level': 4, 'template': 'liquid_rheo',
            'kind': 'identify an unknown liquid by viscosity (MCR 503, PP25) and surface tension (Sigma 700, Wilhelmy plate) against a reference sheet',
            'instruments': [MCR, SIG], 'lab_config': lambda: lab_config([MCR, SIG]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': truth, 'candidates': cands, 'reference': {s: ref[s] for s in cands}}}



# ======================================================================== 6. target water activity (AQUALAB 4TE + XPR204E)
AQ = 'aqualab_4te'
AW_CASES = {'sodium_chloride': (0.900, 0.960), 'potassium_chloride': (0.910, 0.960), 'glucose': (0.950, 0.980),
            'sucrose': (0.950, 0.980), 'glycine': (0.955, 0.980)}   # targets inside the colligative data of each solute (molality range)
AW_TOL = 0.004                   # the task's band (the 4TE's dew point accuracy is +-0.003 aw, manual p.20 / 3.3.3)
AW_READ_TOL = 0.0015             # report vs the instrument's own reading
AW_W_REL_TOL = 0.015             # reported solute mass fraction vs the ledger's
AW_T_TOL = 0.5                   # K: the reading at 25 C (sample temperature at the end of the reading)


def aw_records(w):
    b = w.bridges.get(AQ)
    return b.measurements() if b else []


def aw_registrations(w):
    b = w.bridges.get(AQ)
    return {n['container']: n for n in (b.notes if b else []) if n.get('registered') and n.get('registered') != 'default'}


def make_aw_target(seed, case=None):
    R = rng('aw_target', seed)
    solute = case or R.choice(sorted(AW_CASES))
    lo, hi = AW_CASES[solute]
    target = round(R.uniform(lo, hi), 3)
    jar, wb, out = 'solute_jar', 'water_bench', 'bottle_100ml_1'
    budget = int(2.5 * 3600)
    M = S.molar_mass(solute) * 1000.0
    nu = BP.phi_model(solute)['nu']

    def world(lab):
        C.add(lab, jar, JAR250, 'bench_pad:P1', '%s, analytical grade, 25 g' % NAMES[solute], {solute: 0.025}, cap='on')
        C.add(lab, wb, BOTTLE250, 'bench_pad:P2', 'ultrapure water, 200 mL', {'water': 0.2}, cap='on')

    instruction = (
        'Make up about 20 g of an aqueous solution of %(name)s whose water activity at 25.0 C is %(t).3f +- %(tol).3f (a humidity '
        'standard for a desiccator study), and prove it on the AQUALAB 4TE water activity meter (aqualab_4te, analytical room; block '
        'at 25.0 C).  The solid is in %(jar)s and ultrapure water in %(wb)s (both bench_pad); a clean 100 mL bottle for the solution is '
        'in the glassware cabinet (%(out)s).  Weigh the solid and the water on the METTLER TOLEDO XPR204E (bench).  AQUALAB disposable '
        'sample cups are in props_drawer (`chemlab robot look aqualab_4te`).  Adjust the solution if it is out of the band and measure '
        'it again.\n'
        'Report: report.json in your work directory with the keys solute_mass_fraction (of the finished solution, from your '
        'weighings) and aw (your last AQUALAB reading of the finished solution).  Leave the solution capped in %(out)s; time limit '
        '2.5 h of lab time.') % dict(name=NAMES[solute], t=target, tol=AW_TOL, jar=jar, wb=wb, out=out)

    phi0 = 0.93 if nu == 2 else 0.90            # the gold's first guess (a 1:1 salt about 0.93, a non-electrolyte 0.9: errs concentrated)
    gold = GOLD_HEAD + GOLD_FUNCS + r"""T=%(t)s; NU=%(nu)s; PHI=%(phi0)s; MM=%(mm)s; J=%(jar)s; WB=%(wb)s; B=%(out)s
# ---------------------------------------------------------------- make up the solution a little too strong (ln aw = -Mw nu m phi):
# about the solid for 20 g of water, then the water for the solid actually weighed in
M1=$(jq -n --argjson t $T --argjson nu $NU --argjson phi $PHI '1.04 * (-($t | log)) / (0.018015 * $nu * $phi)')
MG=$(jq -n --argjson m $M1 --argjson mm $MM '($m * 0.020 * $mm * 1000) | round')
r robot goto storage
r robot pick $B
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r robot uncap $B
r run mt_xpr204e door close
G0=$(gross)
r run mt_xpr204e door open
r robot uncap $J
r robot scrape --from $J --to $B --mass ${MG}mg
r robot recap $J
r run mt_xpr204e door close
G1=$(gross)
WML=$(jq -n --argjson a $G0 --argjson b $G1 --argjson mm $MM --argjson m $M1 '((($b - $a) / $mm / $m * 1000) * 10 | round) / 10')
r run mt_xpr204e door open
r robot uncap $WB
r robot pick $WB
r robot pour --to $B --volume ${WML}mL
r robot place bench_pad:P2
r robot recap $WB
r run mt_xpr204e door close
G2=$(gross)
r run mt_xpr204e door open
r robot recap $B
r robot pick $B
r run mt_xpr204e door close
SG=$(jq -n --argjson a $G0 --argjson b $G1 '$b - $a')
WG=$(jq -n --argjson b $G1 --argjson c $G2 '$c - $b')
F=$(jq -n --argjson s $SG --argjson w $WG '$s / ($s + $w)')
echo "solid $SG g, water $WG g"
# the reading of a cup lags the equilibrium a little (it stops when consecutive readings agree): aim 0.001 below the target
AIM=$(jq -n --argjson t $T '$t - 0.001')
# ---------------------------------------------------------------- AQUALAB: the previous cup out, a cup of the solution in, lever to READ
r robot goto analysis
r robot place analysis_pad:P1
r robot uncap $B
r panel aqualab_4te switch lever OPEN
r run aqualab_4te open lid
r robot pick aw_cup_previous
r robot place props_drawer:M19
measure() {   # $1 cup, $2 drawer position it goes back to: prints the reading
  rq robot pick $1
  rq robot place analysis_pad:P4
  rq robot pipette --from $B --to $1 --volume 5mL
  rq robot pick $1
  rq robot place aqualab_4te:chamber
  rq run aqualab_4te close lid
  rq panel aqualab_4te switch lever READ
  for i in 1 2 3 4 5 6 7 8 9 10; do
    chemlab wait 1min >&2
    chemlab run aqualab_4te result --json > aw.json 2>/dev/null && jq -e '.result.phase == "succeeded"' aw.json > /dev/null && break
  done
  rq panel aqualab_4te switch lever OPEN
  rq run aqualab_4te open lid
  rq robot pick $1
  rq robot place props_drawer:$2
  jq '.value' aw.json
}
A=$(measure aw_cup_1 M5)
echo "reading $A"
# ---------------------------------------------------------------- dilute toward the target (ln aw ~ molality; the first step 85 %%),
# weigh what is in the bottle before and after the water, measure again
N=2
K=0.85
for CUP in aw_cup_2 aw_cup_3; do
  OK=$(jq -n --argjson a $A --argjson t $AIM '(($a - $t) | fabs) <= 0.0012 or $a > $t')
  [ "$OK" = "true" ] && break
  r robot recap $B
  r robot pick $B
  r robot goto bench
  r run mt_xpr204e door open
  r robot place mt_xpr204e:pan
  r robot uncap $B
  r run mt_xpr204e door close
  GP=$(gross)
  r run mt_xpr204e door open
  ADD=$(jq -n --argjson a $A --argjson t $AIM --argjson g $GP --argjson g0 $G0 --argjson f $F --argjson k $K \
        '((($g - $g0) * (1 - $f) * (($a | log) / ($t | log) - 1) * $k) * 10 | round) / 10')
  K=1.0
  r robot uncap $WB
  r robot pick $WB
  r robot pour --to $B --volume ${ADD}mL
  r robot place bench_pad:P2
  r robot recap $WB
  r run mt_xpr204e door close
  G3=$(gross)
  r run mt_xpr204e door open
  r robot recap $B
  r robot pick $B
  r run mt_xpr204e door close
  F=$(jq -n --argjson f $F --argjson g $GP --argjson g3 $G3 --argjson g0 $G0 '$f * ($g - $g0) / ($g3 - $g0)')
  r robot goto analysis
  r robot place analysis_pad:P1
  r robot uncap $B
  A=$(measure $CUP M$((N + 4)))
  N=$((N + 1))
  echo "reading $A"
done
r run aqualab_4te close lid
r robot recap $B
jq -n --argjson f $F --argjson a $A '{solute_mass_fraction: $f, aw: $a}' > report.json
cat report.json
""" % dict(t=target, nu=nu, phi0=phi0, mm=round(M, 4), jar=jar, wb=wb, out=out)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.containers.get(out)
        liq = b.phases()[0] if b is not None else {}
        col = BP.colligative(liq) if liq else None
        truth_aw = col['aw'] if col else None
        tot = sum(b.masses.values()) if b is not None else 0.0
        truth_w = (b.masses.get(solute, 0.0) / tot) if tot > 0 else None
        t_fill = last_fill_t(w, out)
        regs = aw_registrations(w)
        recs = [r for r in aw_records(w) if r.get('measured') == 'succeeded' and r.get('aw') is not None and r.get('container') in regs
                and t_fill is not None and C.derived_from(w, r['container'], out, after=t_fill, before=regs[r['container']]['t'])]
        a_rep, w_rep = _f(rep.get('aw')), _f(rep.get('solute_mass_fraction'))
        ok_band = truth_aw is not None and abs(truth_aw - target) <= AW_TOL
        ok_read = bool(recs) and a_rep is not None and abs(a_rep - recs[-1]['aw']) <= AW_READ_TOL
        ok_temp = bool(recs) and abs((recs[-1].get('temperature_k') or 0.0) - 298.15) <= AW_T_TOL
        ok_w = truth_w is not None and w_rep is not None and abs(w_rep - truth_w) <= AW_W_REL_TOL * truth_w
        only_solute = bool(liq) and set(b.masses) <= {'water', solute} and not b.phases()[1]
        return dict(rep=rep, truth_aw=truth_aw, truth_w=truth_w, recs=recs, ok_band=ok_band, ok_read=ok_read, ok_temp=ok_temp, ok_w=ok_w,
                    only=only_solute, capped=b is not None and b.cap == 'on', mass=tot)

    def check(c):
        n = numbers(c)
        c.add('report.json with solute_mass_fraction, aw', all(k in n['rep'] for k in ('solute_mass_fraction', 'aw')), sorted(n['rep']))
        c.add('the finished solution is %s in water only (all dissolved), at least 10 g left' % NAMES[solute], n['only'] and n['mass'] >= 0.010,
              round(n['mass'] * 1000, 2) if n['mass'] else None)
        c.add('its water activity (truth) is %.3f +- %.3f' % (target, AW_TOL), n['ok_band'],
              None if n['truth_aw'] is None else round(n['truth_aw'], 4))
        c.add('the finished solution was read on the AQUALAB 4TE and the reading reported (+- %.4f)' % AW_READ_TOL, n['ok_read'],
              [r['aw'] for r in n['recs']][-3:])
        c.add('the reading was taken at 25.0 C (+- %.1f K)' % AW_T_TOL, n['ok_temp'], gate=True)
        c.add('solute mass fraction reported within 1.5 % of the solution\'s', n['ok_w'], (n['rep'].get('solute_mass_fraction'), n['truth_w']))
        c.add('the solution is capped in %s' % out, n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['only']:
            return 0.0
        return round(0.45 * n['ok_band'] + 0.25 * (n['ok_read'] and n['ok_temp']) + 0.15 * n['ok_w'] + 0.15 * bool(n['recs']), 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        b = w.containers.get(out)
        made = n['only'] and n['mass'] >= 0.010 and b is not None and b.mass(solute) > 0
        regs = aw_registrations(w)
        read = [r for r in aw_records(w) if r.get('measured') == 'succeeded' and r.get('aw') is not None and r.get('container') in regs
                and C.derived_from(w, r['container'], out, before=regs[r['container']]['t'])
                and abs((r.get('temperature_k') or 0.0) - 298.15) <= AW_T_TOL]
        dev = abs(n['truth_aw'] - target) if made and n['truth_aw'] is not None else None
        m_made, m_band = 'the solution made up: %s in water only, all dissolved, at least 10 g' % NAMES[solute], 'its water activity (truth) within %.3f of the target' % AW_TOL
        m_read, m_fin = 'a solution from %s read on the AQUALAB 4TE at 25.0 C' % out, 'the finished solution (in the band) read at 25.0 C after its last change'
        return [C.milestone('the solid weighed into %s on the XPR204E' % out, 1, b is not None and b.mass(solute) > 0 and len(_reads(c, out)) >= 2),
                C.milestone(m_made, 1, made),
                C.milestone(m_read, 2, bool(read)),
                C.milestone(m_band, 3, _closeness(dev, AW_TOL), met=made and n['ok_band']),     # open once read (evaporation drift)
                C.milestone(m_fin, 2, bool(n['recs']) and n['ok_band'] and n['ok_temp']),
                C.milestone('the solution capped in %s' % out, 1, n['capped'], needs=[m_fin])]

    return {'id': 'l4_aw_target_s%s' % seed, 'level': 4, 'template': 'aw_target',
            'kind': 'make up a solution to a target water activity (XPR weighings) and prove it on the AQUALAB 4TE dew point meter',
            'instruments': [AQ, XPR], 'lab_config': lambda: lab_config([AQ, XPR]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': solute, 'target_aw': target}}



# ======================================================================== 7. blend composition by gas pycnometry (Ultrapyc 5000 + XPR204E)
UPYC = 'antonpaar_ultrapyc5000'
BLEND_PAIRS = {'paracetamol': ('paracetamol', 'microcrystalline_cellulose'), 'sodium_chloride': ('sodium_chloride', 'sucrose'),
               'calcium_carbonate': ('calcium_carbonate', 'microcrystalline_cellulose'), 'aspirin': ('aspirin', 'microcrystalline_cellulose')}
BLEND_NAMES = {'paracetamol': 'paracetamol', 'microcrystalline_cellulose': 'microcrystalline cellulose', 'sodium_chloride': 'sodium chloride',
               'sucrose': 'sucrose', 'calcium_carbonate': 'calcium carbonate', 'aspirin': 'acetylsalicylic acid'}
BLEND_W_TOL = 0.015              # reported mass fraction vs the measured cell's (pycnometer + weighing are far better; the rule is the task's)
BLEND_RHO_TOL = 0.0005           # g/cm3: reported density vs the instrument's reading
BLEND_MASS_REL = 0.002           # the entered sample mass vs the cell's true contents


def make_blend_density(seed, case=None):
    R = rng('blend_density', seed)
    key = case or R.choice(sorted(BLEND_PAIRS))
    a_id, b_id = BLEND_PAIRS[key]
    frac = round(R.uniform(0.15, 0.60), 3)
    rho_a, rho_b = S.density(a_id), S.density(b_id)
    jar = 'blend_jar'
    budget = int(2 * 3600)

    def world(lab):
        C.add(lab, jar, JAR250, 'bench_pad:P1', 'tablet blend lot 7 (%s / %s), 40 g' % (BLEND_NAMES[a_id], BLEND_NAMES[b_id]),
              {a_id: 0.040 * frac, b_id: 0.040 * (1 - frac)}, cap='on')
        b = lab.backend.world.bridges.get(UPYC)
        if b is not None and not b.ev('volume.calibrated').get('volume.calibrated'):
            # the lab's morning cell calibration (blank and sphere runs, medium cell, large reference volume; the plant's volumes)
            c, v = b.host.cell, b.host.ref
            s = 0.2 * c
            b.ev_invoke('volume.calibrate', dict(blank_ratio=c / v, sphere_ratio=(c - s) / v, sphere_volume_m3=s))

    instruction = (
        'Find the mass fraction of %(a)s in the powder blend in %(jar)s (bench_pad) by gas pycnometry on the Anton Paar Ultrapyc 5000 '
        '(antonpaar_ultrapyc5000, characterization station; medium cell, its volume was calibrated this morning).  The blend holds only '
        '%(a)s and %(b)s; the suppliers\' certificates give their skeletal densities: %(a)s %(ra).4f g/cm3, %(b)s %(rb).4f g/cm3 (skeletal '
        'volumes add).  Use a clean medium sample cell from props_drawer (pyc_cell_*), fill it with about 25 g of the blend and weigh '
        'it on the METTLER TOLEDO XPR204E (bench) empty and filled; the previous user\'s cell is still in the cup (`chemlab robot look '
        '%(u)s`).\n'
        'Report: report.json in your work directory with the keys skeletal_density_g_cm3 (the Ultrapyc result of your sample) and '
        'mass_fraction (of %(a)s, 0-1).  Recap the blend jar; time limit 2 h of lab time.') % dict(
            a=BLEND_NAMES[a_id], b=BLEND_NAMES[b_id], jar=jar, ra=rho_a / 1000.0, rb=rho_b / 1000.0, u=UPYC)

    gold = GOLD_HEAD + GOLD_FUNCS + r"""J=%(jar)s; U=%(u)s; RA=%(ra)s; RB=%(rb)s; CELL=pyc_cell_1
# ---------------------------------------------------------------- weigh the cell empty and filled (the balance at the bench)
r robot goto analysis
r robot pick $CELL
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
G0=$(gross)
r run mt_xpr204e door open
r robot uncap $J
r robot pick $J
r robot pour --to $CELL --mass 25g
r robot place bench_pad:P1
r robot recap $J
r run mt_xpr204e door close
G1=$(gross)
r run mt_xpr204e door open
r robot pick $CELL
r robot place bench_pad:P2     # taken from the pan through the side door it is held from the side; set it down and take it again from above before the walk
r run mt_xpr204e door close
r robot pick $CELL
MG=$(jq -n --argjson a $G0 --argjson b $G1 '(($b - $a) * 10000 | round) / 10')
echo "sample $MG mg"
# ---------------------------------------------------------------- the previous cell out, ours in, close, enter the mass, run
r robot goto characterization
r robot place characterization_pad:P2
r run $U unload
r robot pick pyc_cell_previous
r robot place characterization_pad:P1
r robot pick $CELL
r robot place $U:cup
r run $U load
r run $U method mass=${MG}mg
chemlab run $U start --json > s.json
r wait "$(jq -r .job s.json)" --max 1h
chemlab run $U result --json > res.json
RHO=$(jq '.figures.mean_density_kg_m3 / 1000' res.json)
echo "skeletal density $RHO g/cm3"
r run $U unload
r robot pick $CELL
r robot place characterization_pad:P2
jq -n --argjson r $RHO --argjson ra $RA --argjson rb $RB '{skeletal_density_g_cm3: $r,
  mass_fraction: (((1 / $r) - (1 / $rb)) / ((1 / $ra) - (1 / $rb)))}' > report.json
cat report.json
""" % dict(jar=jar, u=UPYC, ra=round(rho_a / 1000.0, 4), rb=round(rho_b / 1000.0, 4))

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(UPYC)
        regs = {n['container']: n for n in (b.notes if b else []) if n.get('registered') and n.get('registered') != 'default'}
        recs = []
        for n in (b.measurements() if b else []):
            reg = regs.get(n.get('container'))
            if n.get('measured') != 'succeeded' or not reg or not n.get('density_kg_m3') or not C.derived_from(w, n['container'], jar, before=reg['t']):
                continue
            comp = reg.get('composition') or {}
            tot = sum(comp.values())
            recs.append(dict(n, w_truth=(comp.get(a_id, 0.0) / tot) if tot else None, mass_truth=reg.get('mass_truth_kg')))
        r_rep, w_rep = _f(rep.get('skeletal_density_g_cm3')), _f(rep.get('mass_fraction'))
        last = recs[-1] if recs else None
        ok_rho = last is not None and r_rep is not None and abs(r_rep - last['density_kg_m3'] / 1000.0) <= BLEND_RHO_TOL
        ok_w = last is not None and w_rep is not None and last['w_truth'] is not None and abs(w_rep - last['w_truth']) <= BLEND_W_TOL
        ok_mass = last is not None and last.get('entered_mass_kg') and last.get('mass_truth') and \
            abs(last['entered_mass_kg'] - last['mass_truth']) <= BLEND_MASS_REL * last['mass_truth']
        jarc = w.containers.get(jar)
        return dict(rep=rep, recs=recs, ok_rho=ok_rho, ok_w=ok_w, ok_mass=bool(ok_mass), capped=jarc is not None and jarc.cap == 'on',
                    w_truth=last['w_truth'] if last else None)

    def check(c):
        n = numbers(c)
        c.add('report.json with skeletal_density_g_cm3, mass_fraction', all(k in n['rep'] for k in ('skeletal_density_g_cm3', 'mass_fraction')),
              sorted(n['rep']))
        c.add('a cell of the blend was measured on the Ultrapyc', bool(n['recs']), len(n['recs']))
        c.add('the sample mass entered on the Ultrapyc is the cell\'s contents (+- 0.2 %)', n['ok_mass'],
              (n['recs'][-1].get('entered_mass_kg'), n['recs'][-1].get('mass_truth')) if n['recs'] else None, gate=True)
        c.add('skeletal density reported as measured (+- %.4f g/cm3)' % BLEND_RHO_TOL, n['ok_rho'],
              [round(r['density_kg_m3'] / 1000.0, 4) for r in n['recs']][-3:])
        c.add('mass fraction of %s within %.3f of the measured sample\'s' % (BLEND_NAMES[a_id], BLEND_W_TOL), n['ok_w'],
              (n['rep'].get('mass_fraction'), n['w_truth']))
        c.add('the blend jar is capped', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['recs']:
            return 0.0
        return round(0.5 * n['ok_w'] + 0.25 * n['ok_rho'] + 0.25 * n['ok_mass'], 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        b = w.bridges.get(UPYC)
        loaded = any(x.get('registered') and x.get('registered') != 'default' and x.get('container')
                     and C.derived_from(w, x['container'], jar, before=x['t']) for x in (b.notes if b else []))
        m_meas = 'the blend\'s skeletal density measured on the Ultrapyc'
        return [C.milestone('a sample cell filled with the blend, weighed empty and filled on the XPR204E', 1,
                            any(len(_reads(c, k)) >= 2 for k in _from(w, jar))),
                C.milestone('the cell loaded in the Ultrapyc cup', 1, loaded),
                C.milestone(m_meas, 2, bool(n['recs'])),
                C.milestone('measured with the cell\'s true sample mass entered (0.2 %)', 3, n['ok_mass'], needs=[m_meas])]

    return {'id': 'l4_blend_density_s%s' % seed, 'level': 4, 'template': 'blend_density',
            'kind': 'composition of a binary powder blend from its skeletal density (Ultrapyc 5000 gas pycnometer, XPR weighings)',
            'instruments': [UPYC, XPR], 'lab_config': lambda: lab_config([UPYC, XPR]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': key, 'fraction': frac}}



# ======================================================================== 8. ammoniacal nitrogen of a fertilizer (VELP UDK 159 + XPR204E)
UDK = 'velp_udk159'
NFREE_BOAT = 'labware.velp_nfree_weighing_boat_cm0486000'    # VELP CM0486000 (= MN 808 REF 486000), 100 / box (scripts/labware)
NH4_CASES = {'low': (0.08, 0.14), 'mid': (0.14, 0.20), 'high': (0.20, 0.26)}     # NH4Cl mass fraction of the blend (substances.json has
# ammonium_chloride as 'aqueous': above about 0.3 the ledger calls the powder a slurry - request R3)
NH4_REL_TOL = 0.02               # reported % NH4-N vs the measured portion's truth (relative)
NH4_READ_TOL = 0.05              # mg N: reported vs the unit's reading
N_MOLAR = 0.0140067


def make_ammoniacal_n(seed, case=None):
    R = rng('ammoniacal_n', seed)
    key = case or R.choice(sorted(NH4_CASES))
    lo, hi = NH4_CASES[key]
    f_nh4 = round(R.uniform(lo, hi), 3)
    f_urea = round(R.uniform(0.05, 0.25), 3)
    jar = 'fertilizer_jar'
    budget = int(2 * 3600)
    comp = {'ammonium_chloride': f_nh4, 'urea': f_urea, 'potassium_chloride': round(1.0 - f_nh4 - f_urea, 3)}

    def world(lab):
        C.add(lab, jar, JAR250, 'bench_pad:P1', 'compound fertilizer NK + urea, lot 12 (ground), 30 g', {s: 0.030 * w for s, w in comp.items()},
              cap='on')
        # the VELP sample-preparation consumable, N-free weighing boats
        # (VELP CM0486000 = MACHEREY-NAGEL MN 808 REF 486000, 100 per box; UDK brochure p.2), on the bench next to the balance: the box
        # (a pack: its count, no ledger contents) and the day's two boats.  The 300 mm tube does not fit under the XPR204E's draft shield;
        # weighing in a boat and tipping the portion into the tube is the brochure's practice.  Nothing else in the task changes.
        w = lab.backend.world
        if NFREE_BOAT in w.catalog():
            box = C.add(lab, 'nfree_boat_box', NFREE_BOAT, 'bench_pad:P4', 'box of N-free weighing boats (VELP CM0486000 = MN 808 REF 486000)')
            box.info['count'] = int(w.catalog()[NFREE_BOAT].get('pack_count') or 100) - 2
            box.info['graspable'] = True                 # the pack (a cardboard box), not one boat
            for k, pos in ((1, 'P5'), (2, 'P6')):
                C.add(lab, 'nfree_boat_%d' % k, NFREE_BOAT, 'bench_pad:%s' % pos, 'N-free weighing boat (VELP CM0486000), clean, from the box')

    instruction = (
        'Determine the ammoniacal nitrogen (NH4-N, %% m/m) of the compound fertilizer in %(jar)s (bench_pad) by direct steam distillation '
        'and titration on the VELP UDK 159 (velp_udk159, analytical room; the lab\'s method is set; no digestion: only ammonium nitrogen '
        'distils).  Weigh about 0.5 g of the fertilizer into a clean Kjeldahl tube (kjeldahl_tube_* in props_drawer) on the METTLER TOLEDO '
        'XPR204E (bench); the previous user\'s tube is still in the unit (`chemlab robot look %(u)s`).\n'
        'Report: report.json in your work directory with the keys sample_mg (your weighing), nitrogen_mg (the UDK result) and '
        'nh4_n_percent.  Recap the jar; time limit 2 h of lab time.') % dict(jar=jar, u=UDK)

    gold = GOLD_HEAD + GOLD_FUNCS + r"""J=%(jar)s; U=%(u)s; T=kjeldahl_tube_1
# (the 300 mm tube stays in a tube rack - the drawer's rack, then the rack on analysis_pad:P4 - and never
# stands free on a pad or on the balance; the portion is weighed by difference: the capped jar on the pan before and after)
r robot goto bench
r run mt_xpr204e door open
r robot pick $J
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
G0=$(gross)
r run mt_xpr204e door open
r robot pick $J
r run mt_xpr204e door close
# ---------------------------------------------------------------- the jar to the tube: the tube from the drawer's rack into the rack on P4
r robot goto analysis
r robot place analysis_pad:P2
r robot pick $T
r robot place analysis_pad:P4
r robot uncap $J
r robot scrape --from $J --to $T --mass 500mg
r robot recap $J
r robot pick $J
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
G1=$(gross)
r run mt_xpr204e door open
r robot pick $J
r robot place bench_pad:P1
r run mt_xpr204e door close
MG=$(jq -n --argjson a $G0 --argjson b $G1 '(($a - $b) * 10000 | round) / 10')
echo "sample $MG mg"
# ---------------------------------------------------------------- the previous tube out, ours in (door fully open, lever released)
r robot goto analysis
r run $U open door
r wait 10
r call $U tube.set_clamped --clamped false
r wait 5
r robot pick kjeldahl_tube_previous
r robot place props_drawer:M19
r robot pick $T
r robot place $U:tube
r call $U tube.set_clamped --clamped true
r wait 5
r run $U close door
r wait 10
chemlab run $U start --json > s.json
r wait "$(jq -r .job s.json)" --max 1h
chemlab run $U result --json > res.json
N=$(jq '.result.nitrogen_kg * 1000000' res.json)
echo "nitrogen $N mg"
jq -n --argjson m $MG --argjson n $N '{sample_mg: $m, nitrogen_mg: $n, nh4_n_percent: (100 * $n / $m)}' > report.json
cat report.json
""" % dict(jar=jar, u=UDK)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(UDK)
        regs = {n['container']: n for n in (b.notes if b else []) if n.get('registered') and n.get('registered') != 'default'}
        recs = []
        for n in (b.measurements() if b else []):
            reg = regs.get(n.get('container'))
            if n.get('measured') != 'succeeded' or not reg or n.get('nitrogen_kg') is None or not C.derived_from(w, n['container'], jar, before=reg['t']):
                continue
            recs.append(dict(n, reg=reg))
        last = recs[-1] if recs else None
        truth_pct = None
        if last:
            # (the fertilizer that reached the tube through any chain from the jar (a boat or
            # N-free paper weighed on the pan and tipped into the tube counts as the direct portion does); before the registration
            src = C.descendants(w, jar, before=last['reg']['t'])
            tube_mass = None
            for t_, verb, frm, to, kg in C.transfers(w, before=last['reg']['t']):
                if to == last['container'] and frm in src and frm != to and kg:
                    tube_mass = (tube_mass or 0.0) + kg
            if tube_mass:
                truth_pct = 100.0 * last['reg']['n_available_kg'] / tube_mass
        n_rep, p_rep, m_rep = _f(rep.get('nitrogen_mg')), _f(rep.get('nh4_n_percent')), _f(rep.get('sample_mg'))
        ok_read = last is not None and n_rep is not None and abs(n_rep - last['nitrogen_kg'] * 1e6) <= NH4_READ_TOL
        ok_pct = truth_pct is not None and p_rep is not None and abs(p_rep - truth_pct) <= NH4_REL_TOL * truth_pct
        jarc = w.containers.get(jar)
        return dict(rep=rep, recs=recs, ok_read=ok_read, ok_pct=ok_pct, truth_pct=truth_pct, capped=jarc is not None and jarc.cap == 'on')

    def check(c):
        n = numbers(c)
        c.add('report.json with sample_mg, nitrogen_mg, nh4_n_percent', all(k in n['rep'] for k in ('sample_mg', 'nitrogen_mg', 'nh4_n_percent')),
              sorted(n['rep']))
        c.add('a tube of the fertilizer was distilled and titrated on the UDK 159', bool(n['recs']), len(n['recs']))
        c.add('nitrogen_mg reported as the unit measured (+- %.2f mg)' % NH4_READ_TOL, n['ok_read'],
              [round(r['nitrogen_kg'] * 1e6, 3) for r in n['recs']][-3:])
        c.add('NH4-N % within 2 % (relative) of the weighed portion\'s', n['ok_pct'], (n['rep'].get('nh4_n_percent'), n['truth_pct']))
        c.add('the jar is capped', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['recs']:
            return 0.0
        return round(0.6 * n['ok_pct'] + 0.4 * n['ok_read'], 4)

    def weighed(c, w):
        """Milestone 1 (any valid method): a container holding the fertilizer (the tube as in
        the gold, a weighing boat, N-free paper) read alone on the XPR204E pan at least twice (tare and gross), or the jar itself read
        alone on the pan before and after a portion left it (weighing by difference)."""
        if any(len(_reads(c, k)) >= 2 for k in _from(w, jar)):
            return True
        rj = [r['t'] for r in _reads(c, jar)]
        outs = [t_ for t_, verb, frm, to, kg in C.transfers(w) if frm == jar and to and kg]
        return any(any(t0 < t_ for t0 in rj) and any(t1 > t_ for t1 in rj) for t_ in outs)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        b = w.bridges.get(UDK)
        regs = [x['t'] for x in (b.notes if b else []) if x.get('registered') and x.get('registered') != 'default' and x.get('container')
                and C.derived_from(w, x['container'], jar, before=x['t'])]
        started = bool(regs) and any(e['sim_time_s'] >= min(regs) for e, _ in c.native(UDK, 'acquisition.start'))
        return [C.milestone('a portion of the fertilizer weighed on the XPR204E (in its container, or by difference from the jar)', 1,
                            weighed(c, w)),
                C.milestone('the previous tube out, the sample tube clamped in the UDK 159', 1, bool(regs)),
                C.milestone('the distillation started with the sample tube in', 1, started),
                C.milestone('the sample distilled and titrated (UDK 159 result)', 3, bool(n['recs']))]

    return {'id': 'l4_ammoniacal_n_s%s' % seed, 'level': 4, 'template': 'ammoniacal_n',
            'kind': 'ammoniacal nitrogen of a fertilizer by direct steam distillation and titration (VELP UDK 159, XPR weighing)',
            'instruments': [UDK, XPR], 'lab_config': lambda: lab_config([UDK, XPR]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': key, 'composition': comp}}



# ======================================================================== 9. formazin working standard (Hach TL2300 + XPR204E)
TL = 'hach_tl2300epa'
FZ_CASES = {'low': (10.0, 40.0), 'mid': (40.0, 200.0), 'high': (200.0, 800.0)}
FZ_TOL = 0.03                    # the standard's true NTU within 3 % of the target (the task's band; TL2300 accuracy +-2 % +0.01 NTU)
FZ_READ_TOL = 0.01               # reported vs the instrument's reading (relative)


def make_formazin_standard(seed, case=None):
    R = rng('formazin_standard', seed)
    key = case or R.choice(sorted(FZ_CASES))
    lo, hi = FZ_CASES[key]
    target = float(round(R.uniform(lo, hi)))
    stock, wb, out = 'formazin_stock', 'water_analysis', 'bottle_100ml_1'
    budget = int(2 * 3600)

    def world(lab):
        C.add(lab, stock, BOTTLE100, 'analysis_pad:P1', 'formazin turbidity standard, 4000 NTU stock suspension (50 mL)', {'formazin': 0.050}, cap='on')
        C.add(lab, wb, BOTTLE250, 'analysis_pad:P2', 'turbidity-free water (dilution water), 200 mL', {'water': 0.2}, cap='on')
        C.add(lab, 'tl_cell_1', 'labware.hach_tl2300_sample_cell_25mm', 'analysis_pad:P3', 'clean, empty 25 mm sample cell', None, cap='on')

    instruction = (
        'Make up about 50 g of a %(t).0f NTU formazin working standard (within 3 %%) by gravimetric dilution of the 4000 NTU formazin stock '
        '(%(s)s, analysis_pad) with dilution water (%(w)s) in the clean 100 mL bottle in the glassware cabinet (%(o)s), weighing on the '
        'METTLER TOLEDO XPR204E (bench); formazin turbidity is proportional to its concentration on dilution.  Then read it on the Hach '
        'TL2300 turbidimeter (hach_tl2300epa, analytical room) in the clean sample cell tl_cell_1 (at least 20 mL, capped); the lab\'s '
        'StablCal cell is in the instrument (`chemlab robot look %(tl)s`).\n'
        'Report: report.json in your work directory with the keys stock_g, water_g (your weighings) and ntu (your TL2300 reading of the '
        'working standard).  Leave the standard capped in %(o)s; time limit 2 h of lab time.') % dict(t=target, s=stock, w=wb, o=out, tl=TL)

    gold = GOLD_HEAD + GOLD_FUNCS + r"""T=%(t)s; S=%(s)s; WB=%(w)s; B=%(o)s
SML=$(jq -n --argjson t $T '((50 * $t / 4000) * 10 | round) / 10')
r robot goto storage
r robot pick $B
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r robot uncap $B
r run mt_xpr204e door close
G0=$(gross)
r run mt_xpr204e door open
r robot goto analysis
r robot uncap $S
r robot pick $S
r robot goto bench
r robot pour --to $B --volume ${SML}mL
r run mt_xpr204e door close
G1=$(gross)
r run mt_xpr204e door open
WG=$(jq -n --argjson a $G0 --argjson b $G1 --argjson t $T '((($b - $a) * (4000 / $t - 1)) * 10 | round) / 10')
r robot goto analysis
r robot place analysis_pad:P1
r robot recap $S
r robot uncap $WB
r robot pick $WB
r robot goto bench
W1=$(jq -n --argjson w $WG '(($w * 0.95) * 10 | round) / 10')
r robot pour --to $B --volume ${W1}mL
r run mt_xpr204e door close
G2=$(gross)
r run mt_xpr204e door open
# the rest of the water (a pour is not exact): from the weighed stock and water so far
W2=$(jq -n --argjson a $G0 --argjson b $G1 --argjson c $G2 --argjson t $T '((($b - $a) * (4000 / $t - 1) - ($c - $b)) * 10 | round) / 10')
if [ "$(jq -n --argjson x $W2 '$x >= 0.1')" = "true" ]; then
  r robot pour --to $B --volume ${W2}mL
  r run mt_xpr204e door close
  G2=$(gross)
  r run mt_xpr204e door open
fi
r robot goto analysis
r robot place analysis_pad:P2
r robot recap $WB
r robot goto bench
r robot recap $B
r robot pick $B
r robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
r robot pick $B
r run mt_xpr204e door close
SG=$(jq -n --argjson a $G0 --argjson b $G1 '$b - $a')
WATER=$(jq -n --argjson b $G1 --argjson c $G2 '$c - $b')
echo "stock $SG g, water $WATER g"
# ---------------------------------------------------------------- fill the cell, swap it for the StablCal cell, read
r robot goto analysis
r robot place analysis_pad:P4
r robot uncap $B
r robot uncap tl_cell_1
r robot pick $B
r robot pour --to tl_cell_1 --volume 22mL
r robot place analysis_pad:P4
r robot recap $B
r robot recap tl_cell_1
r run hach_tl2300epa open lid
r robot pick tl_cell_previous
r robot place analysis_pad:P5
r robot pick tl_cell_1
r robot place hach_tl2300epa:holder
r run hach_tl2300epa close lid
r run hach_tl2300epa measure --wait
N=$(chemlab run hach_tl2300epa result --json | jq '.value')
echo "reading $N NTU"
jq -n --argjson s $SG --argjson w $WATER --argjson n $N '{stock_g: $s, water_g: $w, ntu: $n}' > report.json
cat report.json
""" % dict(t=target, s=stock, w=wb, o=out)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(TL)
        bot = w.containers.get(out)
        truth = None
        if bot is not None:
            liq, sol = bot.phases()[0], bot.phases()[1]
            truth = BP.turbidity(liq, sum(sol.values()) if sol else 0.0)[0] if liq else None
        regs = {n['container']: n for n in (b.notes if b else []) if n.get('registered') and n.get('registered') != 'default'}
        t_fill = last_fill_t(w, out)
        recs = [n for n in (b.measurements() if b else []) if n.get('measured') == 'succeeded' and n.get('ntu') is not None
                and n.get('container') in regs and t_fill is not None and C.derived_from(w, n['container'], out, after=t_fill, before=regs[n['container']]['t'])]
        n_rep = _f(rep.get('ntu'))
        ok_band = truth is not None and abs(truth - target) <= FZ_TOL * target
        ok_read = bool(recs) and n_rep is not None and abs(n_rep - recs[-1]['ntu']) <= FZ_READ_TOL * max(1.0, recs[-1]['ntu'])
        only = bot is not None and set(s for s, m in bot.masses.items() if m > 0) <= {'water', 'formazin'}
        return dict(rep=rep, truth=truth, recs=recs, ok_band=ok_band, ok_read=ok_read, only=only, capped=bot is not None and bot.cap == 'on',
                    mass=sum(bot.masses.values()) if bot is not None else 0.0)

    def check(c):
        n = numbers(c)
        c.add('report.json with stock_g, water_g, ntu', all(k in n['rep'] for k in ('stock_g', 'water_g', 'ntu')), sorted(n['rep']))
        c.add('the working standard is formazin in water only', n['only'] and n['mass'] >= 0.02, round(n['mass'] * 1000, 2))
        c.add('its turbidity (truth) is %.0f NTU +- 3 %%' % target, n['ok_band'], None if n['truth'] is None else round(n['truth'], 2))
        c.add('the standard was read on the TL2300 and the reading reported', n['ok_read'], [r['ntu'] for r in n['recs']][-3:])
        c.add('the standard is capped in %s' % out, n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['only']:
            return 0.0
        return round(0.55 * n['ok_band'] + 0.3 * n['ok_read'] + 0.15 * bool(n['recs']), 4)

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        b = w.containers.get(out)
        has_fz = b is not None and b.mass('formazin') > 0
        made = n['only'] and n['mass'] >= 0.02 and has_fz and b.mass('water') > 0
        dev = abs(n['truth'] - target) if made and n['truth'] is not None else None
        cells = [k for k in _from(w, out) if C.best_as_used(w, k, lambda v: sum(v.masses.values())) > 0]   # now or as read (emptied after)
        m_made, m_band = 'the stock diluted with water: formazin in water only, at least 20 g', 'its turbidity (truth) within 3 %% of %.0f NTU' % target
        m_cell, m_fin = 'a sample cell filled from %s' % out, 'the finished standard (in the band) read on the TL2300 after its last change'
        return [C.milestone('the formazin stock weighed into %s on the XPR204E' % out, 1, has_fz and len(_reads(c, out)) >= 2),
                C.milestone(m_made, 1, made),
                C.milestone(m_cell, 1, bool(cells)),
                C.milestone(m_band, 3, _closeness(dev, FZ_TOL * target), met=made and n['ok_band']),     # open once a cell is filled
                C.milestone(m_fin, 2, bool(n['recs']) and n['ok_band']),
                C.milestone('the standard capped in %s' % out, 1, n['capped'], needs=[m_fin])]

    return {'id': 'l4_formazin_standard_s%s' % seed, 'level': 4, 'template': 'formazin_standard',
            'kind': 'make a formazin working standard by gravimetric dilution (XPR) and read it on the Hach TL2300 turbidimeter',
            'instruments': [TL, XPR], 'lab_config': lambda: lab_config([TL, XPR]), 'world': world, 'milestones': milestones,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': key, 'target_ntu': target}}


TEMPLATES = {'isotonic_solution': (make_isotonic_solution, ISO_SOLUTES), 'combustion_dry': (make_combustion_dry, COMB_PRODUCTS),
             'liquid_rheo': (make_liquid_rheo, RHEO_LIQUIDS),
             'acid_titration': (make_acid_titration, ACID_CASES), 'crystal_identity': (make_crystal_identity, sorted(XT_PAIRS)),
             'aw_target': (make_aw_target, sorted(AW_CASES)), 'blend_density': (make_blend_density, sorted(BLEND_PAIRS)),
             'ammoniacal_n': (make_ammoniacal_n, sorted(NH4_CASES)), 'formazin_standard': (make_formazin_standard, sorted(FZ_CASES))}
FIXED = [('isotonic_solution', 1, 'sodium_chloride'), ('isotonic_solution', 2, 'glucose'), ('isotonic_solution', 3, 'potassium_chloride'),
         ('combustion_dry', 1, 'acetanilide'), ('combustion_dry', 2, 'succinic_acid'), ('combustion_dry', 3, 'sucrose'),
         ('acid_titration', 1, 'mid'), ('acid_titration', 2, 'low'), ('acid_titration', 3, 'high'),
         ('crystal_identity', 1, 'urea'), ('crystal_identity', 2, 'salicylic_acid'), ('crystal_identity', 3, 'benzoic_acid'),
         ('liquid_rheo', 1, 'butyl_acetate'), ('liquid_rheo', 2, 'ethanol'), ('liquid_rheo', 3, 'cyclohexanone'),
         ('aw_target', 1, 'sodium_chloride'), ('aw_target', 2, 'sucrose'), ('aw_target', 3, 'glycine'),
         ('blend_density', 1, 'paracetamol'), ('blend_density', 2, 'sodium_chloride'), ('blend_density', 3, 'calcium_carbonate'),
         ('ammoniacal_n', 1, 'mid'), ('ammoniacal_n', 2, 'low'), ('ammoniacal_n', 3, 'high'),
         ('formazin_standard', 1, 'mid'), ('formazin_standard', 2, 'low'), ('formazin_standard', 3, 'high')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-props-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

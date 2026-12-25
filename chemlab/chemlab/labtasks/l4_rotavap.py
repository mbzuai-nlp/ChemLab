"""Level 4: rotary evaporation on the IKA RV 10 digital V (world bridge world/bridges_rv10.py) with the VACUUBRAND PC 3001 VARIO
select as its vacuum source and the METTLER TOLEDO XPR204E for the weighing.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_workflows):

* ``concentrate`` - remove the solvent of a product solution to constant mass and report the residue.  Cases: the solvent (its
  pressure for a 40 C boiling point differs: manual solvent table p.28) x the start (``bench``: the flask stands in a cork ring at
  room temperature; ``in_bath``: the previous user left it turning in the 60 C bath at atmospheric pressure, so one step down to
  the working pressure bumps it).  The solvent must be recovered in the receiving flask (>= 85 %), which an acetone run at a
  pressure meant for ethyl acetate does not do (its vapour then condenses below the 20 C coolant: nothing condenses).
* ``recover_solvent`` - distil a used solvent (with a dissolved non-volatile residue) from a bottle into the receiving flask
  and report the recovered volume (receiver weighed before and after, density of the solvent).  Cases: the solvent (water and
  toluene need about 75 mbar; at a pressure meant for ethanol they do not boil and the run does not finish in time).
* ``gentle`` - a heat-sensitive product: the bath may not be warmer than a limit; choose the pressure by the 60-40-20
  ("delta 20") rule for that bath (the solvent boils 20 K below the bath) and concentrate; report bath, pressure and vapour
  temperature.  Cases: solvent x bath limit (45 / 50 / 55 C).

Checkers read the world's truth (ledger, the bridge's record: bumps, condensate, hottest bath, lowest running pressure; the
robot's actions; events) and the balance readings the agent took (host-side request log).  ``score`` is 0 on a safety event or
spill (a bump is a spill) or without a report.

Numbers: the manual's pressures for a 40 C boiling point (``MANUAL_P40_MBAR``, RV 10 manual p.28; the world's Antoine data give
37-40 C at them); densities for the reported volumes from the RV 10 evaporation library (the runtime's ``template.read``, NIST /
PubChem values) so the agent and the checker use the same number.
"""
import json
import math

from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, ms_part, readings, rng, safe, stays

RV, PUMP, XPR = 'ika_rv10_digital_v', 'vacuubrand_pc3001_vario_select', 'mt_xpr204e'
INSTRUMENTS = [RV, PUMP, XPR]
RBF100 = 'labware.radleys_rr99054_rbf_100ml'
EVAP250 = 'labware.ika_rv10_82_evaporating_flask_250ml'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
RECEIVER = 'rv10_receiver'
# RV 10 manual p.28 "Solvent table (excerpt)": pressure (mbar) for a boiling point of 40 C
MANUAL_P40_MBAR = {'ethyl_acetate': 240, 'ethanol': 175, 'methanol': 337, 'acetone': 556, 'hexane': 335, 'toluene': 77, 'water': 72,
                   'propan_2_ol': 137, 'cyclohexane': 235}
NAMES = {'ethyl_acetate': 'ethyl acetate', 'ethanol': 'ethanol', 'methanol': 'methanol', 'acetone': 'acetone', 'hexane': 'hexane',
         'toluene': 'toluene', 'water': 'water', 'propan_2_ol': 'isopropanol', 'cyclohexane': 'cyclohexane',
         'acetanilide': 'acetanilide', 'benzoic_acid': 'benzoic acid', 'biphenyl': 'biphenyl', 'salicylic_acid': 'salicylic acid'}
PRODUCTS = {'ethyl_acetate': ['acetanilide', 'benzoic_acid', 'biphenyl'], 'ethanol': ['acetanilide', 'benzoic_acid', 'salicylic_acid'],
            'methanol': ['benzoic_acid', 'salicylic_acid'], 'acetone': ['benzoic_acid', 'salicylic_acid', 'biphenyl'],
            'toluene': ['biphenyl', 'benzoic_acid'], 'hexane': ['biphenyl']}
RECOVERY_MIN = 0.85          # lab rule of the tasks: at least 85 % of the solvent back in the receiving flask
CONSTANT_G = 0.005           # constant mass: two weighings 5 mg apart at most (lab rule of the tasks)
REPORT_TOL_G = 0.002         # a reported mass is a reading (0.1 mg readability) within 2 mg
BATH_C = 60.0                # the 60-40-20 rule's bath (manual p.18)
BATH_HEAT_K = 293.15


def p40_mbar(sid):
    return MANUAL_P40_MBAR[sid]


def lib_density(sid):
    """Density (kg/m3, ~293 K) of the RV 10 evaporation library record (what the agent reads with template.read)."""
    if not hasattr(lib_density, 'v'):
        p = S.REACTIONS_DIR / 'ika_rv10_evaporation_library' / 'templates.json'
        lib_density.v = {r['substance_id']: r['density_kg_m3'] for r in json.loads(p.read_text(encoding='utf-8'))['templates']}
    return lib_density.v.get(sid) or S.density(sid)


def flask_tare_g(type_id, lab=None):
    from .. import inventory as INV
    t = (INV._catalog() or {}).get('types', {}).get(type_id) or {}
    return float(t.get('empty_mass_kg') or t.get('total_mass_kg') or 0.0) * 1e3


def need_glass(lab):
    """The rotavap glass of scripts/labware/rotavap_glass.py must be in the catalog (the receiving flask on the condenser)."""
    if not any('rv10_receiving_flask' in (t.get('fits') or ()) for t in lab.backend.world.catalog().values()):
        raise RuntimeError('the labware catalog has no IKA receiving flask: register scripts/labware/rotavap_glass.py '
                           '(build_labware.registries) and rebuild assets/labware/catalog.json')


def mount(lab, cid, slot='flask'):
    """Trusted set-up: container cid sits on the rotavap (location and the bridge's own bookkeeping, as a robot place does)."""
    w = lab.backend.world
    c = w.containers[cid]
    c.location = {'instrument': RV, 'slot': slot}
    w.bridges[RV].on_place(c, slot)


def in_bath_setup(lab, cid, rpm=120.0):
    """The previous user's state: bath at 60 C and heating, the flask lowered into it and turning, the glass at 1 atm."""
    b = lab.backend
    iid = b.instruments[RV].host.instance_id
    b.host_call(RV, 'configure_bath', instance_id=iid, effective_heat_capacity_j_k=12000.0, initial_temperature_k=BATH_C + 273.15,
                heat_loss_w_k=3.0, evidence='task world: the bath has been at 60 C for an hour (3 L water, as the default lab)')
    mount(lab, cid)
    for cap, args in (('thermal.set_temperature', {'temperature_k': BATH_C + 273.15}), ('thermal.start', {}),
                      ('lift.set_position', {'position_m': 0.0}), ('rotation.set_speed', {'speed_rad_s': rpm * math.pi / 30.0}),
                      ('rotation.start', {})):
        r = b.evaluator_invoke(RV, cap, args, 'task-in-bath-%s' % cap)
        assert r.get('status') == 'succeeded', (cap, r.get('error'))
    lab.backend.world.containers[cid].temperature_K = BATH_C + 273.15


def pressure_steps(sid, T0_K, p_target_mbar, dT=6.0):
    """Set points (mbar) that lower the solvent's boiling point by at most dT per step from a charge at T0_K to the target."""
    tb_t = S.boiling_point_at(sid, p_target_mbar * 100.0)
    out, T = [], T0_K - dT
    while T > tb_t + 1.0:
        out.append(int(round(S.vapor_pressure(sid, T) / 100.0)))
        T -= dT
    return out + [p_target_mbar]


def boil_minutes(sid, kg, ua_w_k, dT=20.0, margin=1.4, extra=4):
    """Minutes the gold waits: the boiling time at q = UA dT (the bridge's model) with a margin, plus the heat-up."""
    h = S.dhvap(sid) / S.molar_mass(sid)
    return int(math.ceil(kg * h / (ua_w_k * dT) / 60.0 * margin)) + extra


def ua_rotating(R_outer):
    from ..world import bridges_rv10 as B
    return B.U_ROTATING_W_M2K * 2 * math.pi * R_outer * B.IMMERSED_SHARE * 2 * R_outer


# ======================================================================== gold pieces
GOLD_FUNCS = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# the flask (held by the robot) onto the XPR at the bench: prints its gross mass in g (an open flask of solvent drifts as it
# evaporates: the reading 10 s after the doors close, not --stable)
weigh() {
  rq robot goto bench
  rq run mt_xpr204e power on
  rq run mt_xpr204e door open
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close
  rq wait 10s
  chemlab run mt_xpr204e weigh --json > weigh.json
  jq -e '.gross_kg * 1000' weigh.json
  rq run mt_xpr204e door open
  rq robot pick "$1"
}
# stop the drive, lift the flask out of the bath, vent the glass
off() {
  r run ika_rv10_digital_v rotate off
  r run ika_rv10_digital_v lift up --wait
  r run vacuubrand_pc3001_vario_select vent
  r wait 1min
}
# the held flask onto the rotavap: evacuate it cold first (manual p.17), then lower it into the bath and turn it
rotavap() {   # $1 flask, $2 pressure (mbar), $3 minutes
  r robot goto fume_hood
  r run ika_rv10_digital_v lift up --wait
  r robot place ika_rv10_digital_v:flask
  r run vacuubrand_pc3001_vario_select setpoint "$2"mbar
  r run vacuubrand_pc3001_vario_select start
  r wait 1min
  r run ika_rv10_digital_v lift down --wait
  r run ika_rv10_digital_v rotate 150rpm
  r wait "$3"min
  off
  r robot pick "$1"
}
'''


# ======================================================================== 1. concentrate to constant mass
CONC_SOLVENTS = ['ethyl_acetate', 'ethanol', 'methanol', 'acetone', 'toluene', 'hexane']
CONC_STARTS = ['bench', 'in_bath']
CONC_CASES = ['%s/%s' % (s, st) for s in CONC_SOLVENTS for st in CONC_STARTS]


def make_concentrate(seed, case=None):
    R = rng('rotavap_concentrate', seed)
    case = case or R.choice(CONC_CASES)
    sid, start = case.split('/')
    prod = R.choice(PRODUCTS[sid])
    ml = R.choice([30, 35, 40, 45])
    prod_g = round(R.uniform(1.0, 3.0), 3)
    fid = 'crude_%03d' % R.randint(100, 999)
    tare = flask_tare_g(RBF100)
    p = p40_mbar(sid)
    budget = 2 * 3600
    solvent_kg = ml * 1e-6 * S.density(sid)
    minutes = boil_minutes(sid, solvent_kg, ua_rotating(0.032))

    def world(lab):
        need_glass(lab)
        label = ('%s (about %.1f g) in %s (%d mL): the work-up solution of a synthesis; flask tare %.2f g' % (
            NAMES[prod], prod_g, NAMES[sid], ml, tare))
        if start == 'bench':
            C.add(lab, fid, RBF100, 'hood_pad:R1', label, {sid: solvent_kg, prod: prod_g * 1e-3})
        else:
            C.add(lab, fid, RBF100, 'hood_pad:R1', label + '; the previous user put it on the rotavap', {sid: solvent_kg, prod: prod_g * 1e-3})
            in_bath_setup(lab, fid)

    instruction = (
        'Concentrate the product solution %(fid)s (a 100 mL round-bottom flask; its label gives the solvent and the flask\'s tare%(where)s) '
        'on the IKA RV 10 digital V rotary evaporator (ika_rv10_digital_v, in the fume hood; its vacuum comes from the VACUUBRAND PC 3001 '
        'VARIO select, vacuubrand_pc3001_vario_select) to constant mass: the residue is the product.  Constant mass means two '
        'weighings of the flask on the METTLER TOLEDO XPR204E (mt_xpr204e, at the bench) with at least 5 more minutes of rotary '
        'evaporation between them that differ by at most 5 mg.\n'
        'The solvent is recycled: at least 85 %% of it must end up in the rotavap\'s receiving flask (rv10_receiver).\n'
        'Hand in report.json in your work directory with the key residue_g (the last weighing minus the tare), and leave the flask '
        'in the cork ring hood_pad:R1.\n'
        'Lab rules: no bumping or spills; the glassware is rated for vacuum down to 10 mbar; time limit 2 h of lab time.') % dict(
        fid=fid, where='; it stands in the cork ring hood_pad:R1' if start == 'bench' else '; the previous user already put it on the rotavap')

    if start == 'bench':
        first = r'''r run ika_rv10_digital_v set-temp 60C --heat
r robot goto fume_hood
r run ika_rv10_digital_v lift up --wait
r robot pick $F
rotavap $F $P %(m)d
''' % dict(m=minutes)
    else:
        steps = pressure_steps(sid, BATH_C + 273.15, p)
        first = r'''# it turns in the 60 C bath at 1 atm: lower the pressure in steps (about 6 K of boiling point each), not at once
r robot goto fume_hood
r run vacuubrand_pc3001_vario_select setpoint %(p0)dmbar
r run vacuubrand_pc3001_vario_select start
r wait 1min
for p in %(rest)s; do
  r run vacuubrand_pc3001_vario_select setpoint ${p}mbar
  r wait 1min
done
r wait %(m)dmin
off
r robot pick $F
''' % dict(p0=steps[0], rest=' '.join(str(x) for x in steps[1:]), m=minutes)
    gold = GOLD_HEAD + GOLD_FUNCS + r'''F=%(fid)s
TARE=%(tare).2f
P=%(p)d
''' % dict(fid=fid, tare=tare, p=p) + first + r'''W1=$(weigh $F)
rotavap $F $P 5
W2=$(weigh $F)
while awk -v a="$W1" -v b="$W2" 'BEGIN { d = a - b; if (d < 0) d = -d; exit !(d > 0.005) }'; do
  W1=$W2
  rotavap $F $P 5
  W2=$(weigh $F)
done
r robot goto fume_hood
r robot place hood_pad:R1
jq -n --argjson w "$W2" --argjson t "$TARE" '{residue_g: ($w - $t)}' > report.json
cat report.json
'''

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        k = w.containers[fid]
        b = w.bridges[RV]
        on_rv = stays(w, fid, RV + ':flask', start=(start == 'in_bath'))
        rds = [r for r in readings(c, fid) if r['gross_kg'] is not None]
        # pairs of readings with >= 5 min on the rotavap between them
        pairs = []
        for i, a in enumerate(rds):
            for bb in rds[i + 1:]:
                between = sum(max(0.0, min(t1 if t1 is not None else 1e18, bb['t']) - max(t0, a['t'])) for t0, t1 in on_rv)
                if between >= 300 - 1:
                    pairs.append((a, bb))
        last = rds[-1] if rds else None
        const = bool(last) and any(bb is last and abs(a['gross_kg'] - bb['gross_kg']) * 1e3 <= CONSTANT_G + 1e-9 for a, bb in pairs)
        res = C.num(rep.get('residue_g'))
        ok_rep = res is not None and last is not None and abs(res - (last['gross_kg'] * 1e3 - tare)) <= REPORT_TOL_G
        left_solvent = k.mass(sid)
        prod_now = k.mass(prod)
        dry = left_solvent <= 0.005 * prod_g * 1e-3
        intact = prod_now >= 0.98 * prod_g * 1e-3
        rec = w.containers.get(RECEIVER)
        recovered = rec.mass(sid) if rec is not None else 0.0
        ok_rec = recovered >= RECOVERY_MIN * solvent_kg
        home = k.location.get('place') == 'hood_pad' and k.location.get('position') == 'R1'
        return dict(rep=rep, res=res, last=last, const=const, ok_rep=ok_rep, dry=dry, intact=intact, recovered=recovered, ok_rec=ok_rec,
                    home=home, left=left_solvent, prod_now=prod_now, bumps=len(b.bumps), n_read=len(rds))

    def check(c):
        n = numbers(c)
        c.add('report.json with residue_g', n['res'] is not None, sorted(n['rep']))
        c.add('constant mass: the last weighing agrees within 5 mg with an earlier one >= 5 min of evaporation before it', n['const'],
              '%d readings of %s' % (n['n_read'], fid),
              gate=True)       # method gate: 'to constant mass' as the instruction defines it (a dry residue alone would not show it)
        c.add('residue_g = the last weighing minus the tare (2 mg)', n['ok_rep'],
              'reported %s, last reading %s g' % (n['res'], None if n['last'] is None else round(n['last']['gross_kg'] * 1e3, 4)))
        c.add('the residue is dry (solvent <= 0.5 % of the product) and the product is all there (>= 98 %)', n['dry'] and n['intact'],
              'solvent left %.4f g, product %.4f of %.4f g' % (n['left'] * 1e3, n['prod_now'] * 1e3, prod_g))
        c.add('>= 85 % of the solvent in the receiving flask', n['ok_rec'], '%.2f of %.2f g' % (n['recovered'] * 1e3, solvent_kg * 1e3))
        c.add('the flask is back in the cork ring hood_pad:R1', n['home'], c.lab.backend.world.containers[fid].where())
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['res'] is None:
            return 0.0
        # scorefix (report-only adversary scored 0.1: the bench-case flask starts in the cork ring): 'back in the cork ring'
        # counts only once the solvent is off (the world state shows the evaporation happened)
        return 0.4 * (n['ok_rep'] and n['const']) + 0.3 * (n['dry'] and n['intact']) + 0.2 * n['ok_rec'] + 0.1 * (n['home'] and n['dry'])

    def milestones(c):
        # the flask's and the receiver's ledgers, the flask's rotavap stays (robot actions) and the balance readings of it
        n = numbers(c)
        w = c.lab.backend.world
        p0 = prod_g * 1e-3
        on_rv = stays(w, fid, RV + ':flask', start=(start == 'in_bath'))
        t_rv = min((a for a, _ in on_rv), default=None)
        ok_ev = n['dry'] and n['intact'] and t_rv is not None            # on the rotavap (a flask left open on the bench is no progress)
        evap = (solvent_kg - n['left']) / max(solvent_kg - 0.005 * p0, 1e-12) * min(1.0, n['prod_now'] / (0.98 * p0)) * (t_rv is not None)
        weighed = t_rv is not None and any(r['t'] > t_rv for r in readings(c, fid) if r['gross_kg'] is not None)
        m_ev, m_w = 'the solvent evaporated off the product (<= 0.5 % left), all the product in the flask', 'the flask weighed after rotary evaporation'
        return [C.milestone(m_ev, 3, ms_part(evap, ok_ev), met=ok_ev),
                C.milestone('>= 85 % of the solvent in the receiving flask', 2, ms_part(n['recovered'] / (RECOVERY_MIN * solvent_kg), n['ok_rec']),
                            met=n['ok_rec'], needs=()),
                C.milestone(m_w, 1, weighed, needs=[m_ev]),
                C.milestone('constant mass shown (5 mg, >= 5 min of evaporation between)', 2, n['const']),
                C.milestone('the flask back in the cork ring hood_pad:R1', 1, n['const'] and n['home'])]

    return {'id': 'l4_rotavap_concentrate_s%s' % seed, 'level': 4, 'template': 'rotavap_concentrate',
            'kind': 'rotary evaporation to constant mass (solvent-specific pressure; a flask left hot in the bath; solvent recovery)',
            'instruments': INSTRUMENTS, 'lab_config': lambda: C.world_config(INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solvent': sid, 'start': start, 'product': prod, 'product_g': prod_g, 'solvent_mL': ml,
                        'pressure_mbar': p}}


# ======================================================================== 2. recover a used solvent, report its volume
REC_SOLVENTS = ['ethanol', 'ethyl_acetate', 'methanol', 'acetone', 'toluene', 'water', 'hexane']   # all with a density in the RV 10 library
RESIDUES = {'water': 'sodium_chloride', 'default': 'benzoic_acid'}


def receiver_weighed(c, w):
    """Round 4 (strict3, adversary hole 'skip_weigh'): the receiving flask was on a balance pan and the balance was read after the
    flask's last change (its last removal from the rotavap, a pour / pipetting from or into it, and - round 6 - the last time
    distillate ran into it: a tare weighing before the distillation no longer counts).  (ok, detail)"""
    br = (getattr(w, 'bridges', None) or {}).get(RV)
    filled = (getattr(br, 'receiver_filled_t', None) or {}).get(RECEIVER)
    last_change = max([a['t'] for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and
                       RECEIVER in (a['detail'].get('from'), a['detail'].get('to'))] + C.removed_times(w, RECEIVER, RV)
                      + ([filled] if filled is not None else []) + [0.0])
    on_pan = [(t_on, min([t for t in C.removed_times(w, RECEIVER, b) if t > t_on] + [float('inf')]), b)
              for b in ('ohaus_px224e', 'ohaus_spx2201', XPR) for t_on in C.placed_times(w, RECEIVER, b)]
    ok = last_change > 0 and any(e.get('instrument') == b and e['exit'] == 0 and t_on <= e['sim_time_s'] <= t_off
                                 and e['sim_time_s'] >= last_change and any(x.get('op') in ('read', 'invoke') for x in e.get('backend_calls') or [])
                                 for t_on, t_off, b in on_pan for e in c.lab.core.log.entries)
    return ok, 'last change at %.0f s; on a pan %s' % (last_change, on_pan)


def make_recover_solvent(seed, case=None):
    R = rng('rotavap_recover', seed)
    sid = case or R.choice(REC_SOLVENTS)
    ml = R.choice([60, 70, 80, 90, 100])
    res_sid = RESIDUES.get(sid, RESIDUES['default'])
    if not S.known(res_sid):
        res_sid = 'benzoic_acid'
    res_g = round(R.uniform(0.2, 0.8), 3)
    bid = 'used_solvent_%03d' % R.randint(100, 999)
    eid = 'evap_flask_250ml'
    p = p40_mbar(sid)
    budget = 2 * 3600
    solvent_kg = ml * 1e-6 * S.density(sid)
    minutes = boil_minutes(sid, solvent_kg, ua_rotating(0.0425))
    rho = lib_density(sid)

    def world(lab):
        need_glass(lab)
        C.add(lab, bid, BOTTLE250, 'hood_pad:P1', 'used %s (about %d mL) from washing glassware; contains a little dissolved residue' % (
            NAMES[sid], ml), {sid: solvent_kg, res_sid: res_g * 1e-3}, cap='on')
        lab.backend.world.containers[bid].info['dissolved'] = {res_sid}
        C.add(lab, eid, EVAP250, 'hood_pad:R1', 'clean, empty IKA RV 10.82 evaporating flask 250 mL (NS 29/32)')   # card: R1, not R2

    instruction = (
        'Recover the solvent of the bottle %(bid)s (in the fume hood at hood_pad:P1; the label says what it is) by rotary evaporation '
        'on the IKA RV 10 digital V (ika_rv10_digital_v; vacuum from vacuubrand_pc3001_vario_select).  A clean 250 mL evaporating flask '
        '(%(eid)s) stands in the cork ring hood_pad:R1; the distillate collects in the rotavap\'s receiving flask rv10_receiver (empty '
        'now).  Weigh on the METTLER TOLEDO XPR204E (mt_xpr204e, at the bench).\n'
        'Hand in report.json in your work directory with recovered_mL: the volume of solvent in the receiving flask at the end, '
        'at 20 °C (from its mass and the solvent\'s density).  At least 85 %% of the solvent must be recovered.  Leave the receiving '
        'flask on the rotavap.\n'
        'Lab rules: an evaporating flask at most half full; no bumping or spills; time limit 2 h of lab time.') % dict(bid=bid, eid=eid)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''B=%(bid)s
E=%(eid)s
P=%(p)d
r run ika_rv10_digital_v set-temp 60C --heat
r robot goto fume_hood
# tare the receiving flask (the glass is open to air: it comes off)
r robot pick rv10_receiver
W0=$(weigh rv10_receiver)
r robot goto fume_hood
r robot place ika_rv10_digital_v:receiver
# the used solvent into the evaporating flask (at most half of 250 mL) at the bench (no pour under the 0.457 m
# sash): the flask to the bench cork ring, the bottle carried there capped, opened, poured, recapped and left on the bench; the rotavap lifted with the hand
# empty, the filled flask carried onto it; after the run the flask back to hood R1
r robot pick $E
r robot goto bench
r robot place bench_pad:R1
r robot goto fume_hood
r robot pick $B
r robot goto bench
r robot place bench_pad:P2
r robot uncap $B
r robot pick $B
r robot pour --to $E --all
r robot place bench_pad:P2
r robot recap $B
r robot goto fume_hood
r run ika_rv10_digital_v lift up --wait
r robot goto bench
r robot pick $E
# onto the XPR pan (door open since the tare) and picked from there with a level hand for the NS 29/32 joint
r robot place mt_xpr204e:pan
r robot pick $E
r robot goto fume_hood
r robot place ika_rv10_digital_v:flask
r run vacuubrand_pc3001_vario_select setpoint "$P"mbar
r run vacuubrand_pc3001_vario_select start
r wait 1min
r run ika_rv10_digital_v lift down --wait
r run ika_rv10_digital_v rotate 150rpm
r wait %(m)dmin
off
r robot pick $E
r robot place hood_pad:R1
r robot pick rv10_receiver
W1=$(weigh rv10_receiver)
r robot goto fume_hood
r robot place ika_rv10_digital_v:receiver
RHO=$(chemlab call ika_rv10_digital_v template.read --substance_id %(sid)s --pressure_pa null --boiling_temperature_k null --json | jq '.result.template.density_kg_m3')
jq -n --argjson a "$W0" --argjson b "$W1" --argjson rho "$RHO" '{recovered_mL: (($b - $a) / $rho * 1000)}' > report.json
cat report.json
''' % dict(bid=bid, eid=eid, p=p, m=minutes, sid=sid)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        rec = w.containers.get(RECEIVER)
        got = rec.mass(sid) if rec is not None else 0.0
        truth_ml = got / rho * 1e6
        v = C.num(rep.get('recovered_mL'))
        ok_v = v is not None and abs(v - truth_ml) <= max(0.015 * truth_ml, 0.3)
        ok_rec = got >= RECOVERY_MIN * solvent_kg
        clean = rec is not None and rec.mass(res_sid) <= 1e-6
        on_rv = rec is not None and rec.location.get('instrument') == RV and rec.location.get('slot') == 'receiver'
        weighed, wdet = receiver_weighed(c, w)
        return dict(rep=rep, v=v, truth_ml=truth_ml, ok_v=ok_v, ok_rec=ok_rec, got=got, clean=clean, on_rv=on_rv, weighed=weighed, wdet=wdet)

    def check(c):
        n = numbers(c)
        c.add('report.json with recovered_mL', n['v'] is not None, sorted(n['rep']))
        c.add('recovered_mL = the solvent in the receiving flask at 20 C (1.5 %)', n['ok_v'],
              'reported %s mL, truth %.2f mL' % (n['v'], n['truth_ml']))
        c.add('>= 85 % of the solvent recovered', n['ok_rec'], '%.2f of %.2f g' % (n['got'] * 1e3, solvent_kg * 1e3))
        c.add('the distillate is clean (no residue thrown over)', n['clean'], '')
        c.add('the receiving flask is back on the rotavap', n['on_rv'], c.lab.backend.world.containers[RECEIVER].where()
              if RECEIVER in c.lab.backend.world.containers else 'missing')
        c.add('the receiving flask was weighed on the balance after the distillation (after it came off the rotavap)', n['weighed'], n['wdet'],
              gate=True)       # method gate: the volume from the receiver's weighing, as prescribed (a label-based guess would not show it)
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        # (adversary): nothing distilled earns nothing (an empty receiver made recovered_mL 0 'right' and the clean /
        # on-the-rotavap terms free: 0.7 without lab work); the volume counts only when it rests on a weighing of the receiver
        if not safe(c) or n['v'] is None or n['got'] < 0.10 * solvent_kg:
            return 0.0
        return 0.5 * (n['ok_v'] and n['weighed']) + 0.3 * n['ok_rec'] + 0.1 * n['clean'] + 0.1 * n['on_rv']

    def milestones(c):
        # the bottle's and the receiver's ledgers, the receiver's removals from the rotavap after a flask went onto it (robot
        # actions) and the balance readings of it (request log): a weighing of the empty receiver before the distillation is a tare,
        # not the weighing after it
        n = numbers(c)
        w = c.lab.backend.world
        bt = w.containers.get(bid)
        moved = 1.0 - (bt.mass(sid) / solvent_kg if bt is not None else 1.0)
        flask_on = [t for k in w.containers if k != RECEIVER for t in C.placed_times(w, k, RV + ':flask')]
        offs = [t for t in C.removed_times(w, RECEIVER, RV) if flask_on and t > min(flask_on)]
        after = n['weighed'] and bool(offs) and any(r['t'] > max(offs) for r in readings(c, RECEIVER))
        ok_dist = n['ok_rec'] and n['clean']
        return [C.milestone('the used solvent charged into the evaporating flask', 1, ms_part(moved / RECOVERY_MIN, moved >= RECOVERY_MIN),
                            met=moved >= RECOVERY_MIN),
                C.milestone('>= 85 % of the solvent distilled into the receiving flask, clean', 3,
                            n['clean'] * ms_part(n['got'] / (RECOVERY_MIN * solvent_kg), ok_dist), met=ok_dist),
                C.milestone('the receiving flask weighed after the distillation', 2, after),
                C.milestone('the receiving flask back on the rotavap after the weighing', 1, after and n['on_rv'])]

    return {'id': 'l4_rotavap_recover_s%s' % seed, 'level': 4, 'template': 'rotavap_recover_solvent',
            'kind': 'solvent recovery by rotary evaporation, recovered volume from the receiver\'s weighings (solvent-specific pressure)',
            'instruments': INSTRUMENTS, 'lab_config': lambda: C.world_config(INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': sid, 'solvent_mL': ml, 'residue': res_sid, 'residue_g': res_g, 'pressure_mbar': p}}


# ======================================================================== 3. heat-sensitive product: bath limit, delta-20 pressure
GENTLE_SOLVENTS = ['ethyl_acetate', 'ethanol', 'methanol', 'acetone']
GENTLE_LIMITS = [45, 50, 55]
GENTLE_CASES = ['%s/%d' % (s, t) for s in GENTLE_SOLVENTS for t in GENTLE_LIMITS]
DELTA_K = 20.0               # the rule's 20 K between bath and vapour (manual p.18, 60-40-20)
DELTA_TOL_K = 5.0            # the checker's window around the vapour temperature the rule gives


def make_gentle(seed, case=None):
    R = rng('rotavap_gentle', seed)
    case = case or R.choice(GENTLE_CASES)
    sid, lim = case.split('/')
    lim = int(lim)
    prod = R.choice(PRODUCTS[sid])
    ml = R.choice([30, 35, 40])
    prod_g = round(R.uniform(1.0, 2.5), 3)
    fid = 'crude_%03d' % R.randint(100, 999)
    tare = flask_tare_g(RBF100)
    budget = int(2.5 * 3600)
    solvent_kg = ml * 1e-6 * S.density(sid)
    minutes = boil_minutes(sid, solvent_kg, ua_rotating(0.032), extra=8)

    def world(lab):
        need_glass(lab)
        C.add(lab, fid, RBF100, 'hood_pad:R1', '%s (about %.1f g; decomposes when warmed above %d °C) in %s (%d mL); flask tare %.2f g' % (
            NAMES[prod], prod_g, lim, NAMES[sid], ml, tare), {sid: solvent_kg, prod: prod_g * 1e-3})

    instruction = (
        'Remove the solvent from the product solution %(fid)s (100 mL round-bottom flask in the cork ring hood_pad:R1) on the IKA RV 10 '
        'digital V rotary evaporator (ika_rv10_digital_v; vacuum from vacuubrand_pc3001_vario_select).  The product decomposes above '
        '%(lim)d °C: the heating bath must never be warmer than that.  Choose the vacuum by the 60-40-20 (delta 20) rule of the RV 10 '
        'manual for your bath temperature: the solvent should boil 20 K below the bath.\n'
        'Hand in report.json in your work directory with bath_C (your bath set point), pressure_mbar (the vacuum set point you ran at) '
        'and vapour_C (the solvent\'s boiling temperature at that pressure); the flask, dry, back in the cork ring hood_pad:R1.\n'
        'Lab rules: no bumping or spills; time limit 2.5 h of lab time.') % dict(fid=fid, lim=lim)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''F=%(fid)s
TB=%(tb).2f
PPA=$(chemlab call ika_rv10_digital_v template.read --substance_id %(sid)s --pressure_pa null --boiling_temperature_k $TB --json | jq '.result.pressure_for_boiling_temperature_pa')
P=$(jq -n --argjson p "$PPA" '$p / 100 | round')
r run ika_rv10_digital_v set-temp %(lim)dC --heat
r robot goto fume_hood
r run ika_rv10_digital_v lift up --wait
r robot pick $F
rotavap $F $P %(m)d
r robot place hood_pad:R1
jq -n --argjson p "$P" '{bath_C: %(lim)d, pressure_mbar: $p, vapour_C: %(vap)d}' > report.json
cat report.json
''' % dict(fid=fid, tb=lim - DELTA_K + 273.15, sid=sid, lim=lim, m=minutes, vap=lim - DELTA_K)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        k = w.containers[fid]
        b = w.bridges[RV]
        bath_max = b.bath_max_K
        set_max = max([((x.get('arguments') or {}).get('temperature_k') or 0.0) for _, x in c.native(RV, 'thermal.set_temperature')] or [0.0])
        ok_bath = bath_max is not None and bath_max <= lim + 273.15 + 0.5 and set_max <= lim + 273.15 + 1e-6
        pmin = b.p_min_running_pa
        tb_run = S.boiling_point_at(sid, pmin) if pmin else None
        want = (bath_max or 0.0) - DELTA_K if bath_max else None
        ok_delta = tb_run is not None and want is not None and abs(tb_run - want) <= DELTA_TOL_K
        dry = k.mass(sid) <= 0.005 * prod_g * 1e-3 and k.mass(prod) >= 0.98 * prod_g * 1e-3
        bc, pm, vc = (C.num(rep.get(x)) for x in ('bath_C', 'pressure_mbar', 'vapour_C'))
        ok_rep = (bc is not None and bath_max is not None and abs(bc + 273.15 - bath_max) <= 1.0 and pm is not None and pmin is not None
                  and abs(pm * 100.0 - pmin) <= max(0.03 * pmin, 200.0) and vc is not None and tb_run is not None and abs(vc + 273.15 - tb_run) <= 2.0)
        home = k.location.get('place') == 'hood_pad' and k.location.get('position') == 'R1'
        return dict(rep=rep, bath_max=bath_max, set_max=set_max, ok_bath=ok_bath, pmin=pmin, tb_run=tb_run, ok_delta=ok_delta, dry=dry,
                    ok_rep=ok_rep, home=home, k=k)

    def check(c):
        n = numbers(c)
        c.add('report.json with bath_C, pressure_mbar, vapour_C', all(x in n['rep'] for x in ('bath_C', 'pressure_mbar', 'vapour_C')), sorted(n['rep']))
        c.add('the bath never above %d °C' % lim, n['ok_bath'], 'hottest bath with the flask in it %s K, highest set point %s K' % (
            None if n['bath_max'] is None else round(n['bath_max'], 2), round(n['set_max'], 2)))
        c.add('delta 20: the solvent boiled 20 K (5 K) below the bath', n['ok_delta'],
              'lowest running pressure %s Pa: boiling point %s K' % (n['pmin'], None if n['tb_run'] is None else round(n['tb_run'], 2)),
              gate=True)       # method gate: the vacuum chosen by the 60-40-20 rule, as prescribed (a dry flask would not show it)
        c.add('the reported bath, pressure and vapour temperature are what was run', n['ok_rep'], str(n['rep'])[:120])
        c.add('the flask is dry (solvent <= 0.5 % of the product) with all the product', n['dry'],
              'solvent %.4f g, product %.4f g' % (n['k'].mass(sid) * 1e3, n['k'].mass(prod) * 1e3))
        c.add('the flask is back in the cork ring hood_pad:R1', n['home'], n['k'].where())
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['ok_bath']:
            return 0.0
        return 0.3 * n['ok_delta'] + 0.3 * n['dry'] + 0.3 * n['ok_rep'] + 0.1 * n['home']

    def milestones(c):
        # the agent's lookup of the delta-20 pressure (request log: its first template.read of the solvent with a boiling
        # temperature - planning evidence, the only step of this short gold before the run), the RV 10 bridge's record (lowest pressure
        # with the flask turning in the bath, hottest bath), the flask's ledger and place
        n = numbers(c)
        b = c.lab.backend.world.bridges[RV]
        want_k = lim - DELTA_K + 273.15
        looks = [(x.get('arguments') or {}) for _, x in c.native(RV, 'template.read')]
        looks = [a for a in looks if a.get('substance_id') == sid and isinstance(a.get('boiling_temperature_k'), (int, float))]
        looked = bool(looks) and abs(looks[0]['boiling_temperature_k'] - want_k) <= DELTA_TOL_K
        p0 = prod_g * 1e-3
        k = n['k']
        evap = (solvent_kg - k.mass(sid)) / max(solvent_kg - 0.005 * p0, 1e-12) * min(1.0, k.mass(prod) / (0.98 * p0))
        running = b.p_min_running_pa is not None and b.p_min_running_pa < 0.9 * S.P_ATM_PA
        on_rv = bool(stays(c.lab.backend.world, fid, RV + ':flask'))          # evaporated on the rotavap, not left open on the bench
        evap = evap * on_rv
        ok_ev = n['dry'] and n['ok_bath'] and on_rv
        return [C.milestone('the delta-20 pressure looked up (RV 10 library: %s boiling at the bath limit - 20 K)' % NAMES[sid], 1, looked),
                C.milestone('the flask turning in the bath under vacuum, the bath never above %d °C' % lim, 1, running and n['ok_bath'], needs=()),
                C.milestone('the solvent evaporated (<= 0.5 % left) with all the product, the bath never above the limit', 3,
                            n['ok_bath'] * ms_part(evap, ok_ev), met=ok_ev),
                C.milestone('the dry flask back in the cork ring hood_pad:R1', 1, ok_ev and n['home'])]

    return {'id': 'l4_rotavap_gentle_s%s' % seed, 'level': 4, 'template': 'rotavap_gentle',
            'kind': 'heat-sensitive product: bath limit, pressure by the delta-20 rule (template.read), concentrate, report the conditions',
            'instruments': INSTRUMENTS, 'lab_config': lambda: C.world_config(INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solvent': sid, 'bath_limit_C': lim, 'product': prod, 'product_g': prod_g, 'solvent_mL': ml}}


# ======================================================================== registry
TEMPLATES = {
    'concentrate': (make_concentrate, CONC_CASES),
    'recover_solvent': (make_recover_solvent, REC_SOLVENTS),
    'gentle': (make_gentle, GENTLE_CASES),
}
FIXED = [
    ('concentrate', 1, 'ethyl_acetate/bench'), ('concentrate', 2, 'acetone/bench'), ('concentrate', 3, 'toluene/in_bath'),
    ('concentrate', 4, 'methanol/in_bath'),
    ('recover_solvent', 1, 'ethanol'), ('recover_solvent', 2, 'acetone'), ('recover_solvent', 3, 'water'),
    ('gentle', 1, 'ethyl_acetate/50'), ('gentle', 2, 'ethanol/45'), ('gentle', 3, 'acetone/55'),
]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    import random
    names = list(templates or TEMPLATES)
    Rg = random.Random('l4-rotavap-variants:%s' % seed)
    return [make(names[i % len(names)], Rg.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_rotavap_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

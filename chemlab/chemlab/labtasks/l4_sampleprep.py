"""Level 4: sample preparation with the instruments of world/bridges_sampleprep.py: the Eppendorf
5910 Ri centrifuge, the BINDER FD 56 drying oven and the Genevac miVac Duo concentrator, with the METTLER TOLEDO XPR204E
balance (and the fume hood).

Same format as l4_workflows.py: each template ``make_<name>(seed, case=None)`` builds one task with a seeded randomization;
``variants(n, seed)`` draws a training set; ``TASKS`` is the fixed set (ids ``l4_<template>_<k>``).  The case is in the task world
(what stands on the workup pad, what the cake is wet with), never in the id or the instruction.  The checkers read the world's
truth: the ledger of the handed-in containers, the bridges' notes (the centrifuge's run record, the oven's stays), the robot's
actions, the events, the balance readings in the request log and report.json.

Templates:
  centrifuge_clarify   a crude coupling solution with palladium black suspended (sub-micron to a few micron: it does not settle
                       in hours and runs through filter paper) is clarified in the 5910 Ri; >= 15 mL of the clear solution goes
                       into a 20 mL vial.  Cases: one_tube (a balance tube of water must be made to the crude tube's weight on
                       the XPR204E - the runtime refuses an out-of-balance start) / two_tubes (the crude is split over two tubes
                       of different fill: they are equalized against each other and both supernatants are needed for 15 mL).
  oven_dry_constant    dry a salicylic acid filter cake on a watch glass to constant mass in the FD 56 at 105 C (Ph. Eur. 2.2.32
                       loss on drying at 100-105 C; constant mass = two weighings an hour of drying apart within 0.5 mg, Ph. Eur.
                       General Notices 1.2).  Cases: water (straight into the oven) / ethanol (the FD 56 must not be loaded with
                       a flammable solvent, BINDER FD manual p.12-13: the ethanol is let off in the fume hood first).
  mivac_dry_fractions  evaporate the methanol of 2-4 chromatography fractions in 15 mL tubes in the miVac Duo and report each
                       residue mass (tubes pre-weighed: tare on the label).  Cases: acetanilide / biphenyl - biphenyl sublimes
                       (1.19 Pa at 25 C, the world's sublimation data): dried warm and long under vacuum it loses product, so
                       the good run is cool (30 C) and stops when the tubes are dry.

What the case changes (in-process, no sandbox; the golds also pass in the sandbox on seeds 11-15, NoAct 0):
  centrifuge_clarify   the one_tube gold on the two_tubes world (seed 2) scores 0.0 (the second 5 mL pipetting finds too little
                       liquid in one tube); a policy that lets the suspension stand 30 min and pipettes 15 mL scores 0.0024
                       (2.57 mg of the 6.25 mg palladium in the vial); a spin without a balance tube is refused by the runtime.
  oven_dry_constant    the water gold on the ethanol world (seed 2) scores 0.0 (safety event flammable_solvent_in_drying_oven);
                       one oven hour and one weighing scores 0.75 and fails (no constant mass).
  mivac_dry_fractions  the acetanilide gold (60 C, 30 min) on biphenyl worlds loses 7-10 % (scores 0.925 / 0.904, seeds 2 / 3,
                       fail); the biphenyl gold (30 C, 15 min manual runs until no tube shows liquid) keeps >= 99.5 %; one
                       5-min run leaves methanol (0.25, fail).
"""
import math
import random

from ..world import bridges_sampleprep as SP
from ..world import layout as _L26
from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, at_place, common_checks, gold_weigh, readings, safe, stays

G = 9.80665
NAMES = {'biphenyl': 'biphenyl', 'acetanilide': 'acetanilide', 'salicylic_acid': 'salicylic acid', 'ethanol': 'ethanol',
         'ethyl_acetate': 'ethyl acetate', 'water': 'water', 'methanol': 'methanol'}
T50 = 'labware.falcon_tube_50ml'
T15 = 'labware.falcon_tube_15ml'
HS20 = 'labware.agilent_hs_vial_20ml'
WATCH = 'labware.duran_watch_glass_60mm'
WATER_BOTTLE = ('water_ultrapure_1l', 'bench_shelf', 'T2-02')     # default inventory: 1 L GL45 bottle of ultrapure water
# while it is open the water bottle stands on this bench pad (the pipette draws from it there);
# it goes back to the shelf recapped.  P3 is free in every case (the tubes stand on P1 / P2 or in the bench tube rack).
WATER_BOTTLE_OPEN_AT = 'bench_pad:P3'


def rng(name, seed):
    return random.Random('l4:sampleprep:%s:%s' % (name, seed))


def _ml(sid, kg):
    return kg / (S.density(sid) or 1000.0) * 1e6


def liquid_ml(cont):
    liquid, _, _ = cont.phases()
    return sum(_ml(s, m) for s, m in liquid.items())


# ======================================================================== 1. centrifuge_clarify (5910 Ri + XPR204E)
CF = 'eppendorf_5910ri'
CF_INSTRUMENTS = [CF, 'mt_xpr204e']
CF_CASES = ['one_tube', 'two_tubes']
CF_SOLVENTS = ['ethanol', 'ethyl_acetate']
CF_NEED_ML = 15.0
CF_PD_LIMIT_SHARE = 1e-3          # Pd in the handed-in vial at most 0.1 % of the crude's palladium (a clear solution: the 0.45 um
                                  # membrane class of the black alone is ~16 % of it, particles.py)
CF_RCF = 4000.0                   # the gold's g-force (S-4xUniversal: max 4 324 x g with the conical tube adapters, 5910 manual p.97)
CF_SPEED = math.sqrt(CF_RCF * G / SP.Centrifuge5910RiBridge.R_MAX_M)      # rad/s at the 19.1 cm adapter radius (4 329 rpm)
CF_MIN = 10.0


def cf_runs(world):
    """The centrifuge bridge's run records: [{'t', 'tubes': {bucket: cid}, 'rcf', 'duration_s', ...}]."""
    b = world.bridges.get(CF)
    return [n for n in (b.notes if b else []) if n.get('run_started')]


def cf_threshold(world):
    """The runtime's imbalance threshold (kg m) for the S-4xUniversal, read the bridge's way (default 1e-4)."""
    b = world.bridges.get(CF)
    try:
        return ((getattr(b.inst.host.host, '_profiles', {}) or {}).get(b.ROTOR) or {}).get('imbalance_threshold_kg_m', 1e-4)
    except Exception:                                                       # noqa: BLE001
        return 1e-4


def make_centrifuge_clarify(seed, case=None):
    R = rng('centrifuge_clarify', seed)
    case = case or R.choice(CF_CASES)
    solv = R.choice(CF_SOLVENTS)
    conc = round(R.uniform(8.0, 16.0), 2)                  # mg biphenyl per mL
    pd_mg = round(R.uniform(4.0, 12.0), 2)                 # palladium black in the crude
    if case == 'one_tube':
        vols = [round(R.uniform(24.0, 30.0), 1)]
    else:
        v1 = round(R.uniform(9.5, 12.0), 1)
        vols = [v1, round(v1 + R.uniform(1.6, 3.0), 1)]
    tubes = ['crude_tube_%d' % (i + 1) for i in range(len(vols))]
    budget = 3 * 3600
    rho = S.density(solv)
    vtot = sum(vols)

    def world(lab):
        now = lab.backend.now()
        for i, (tid, v) in enumerate(zip(tubes, vols)):
            c = C.add(lab, tid, T50, 'workup_pad:P%d' % (i + 1), 'crude Suzuki coupling solution: biphenyl in %s with palladium black '
                      'suspended (grey, just shaken)' % NAMES[solv],
                      {solv: v * 1e-6 * rho, 'biphenyl': conc * v * 1e-6, 'palladium': pd_mg * v / vtot * 1e-6}, cap='on')
            c.info['mixed_until'] = now + 30.0

    instruction = (
        'The crude solution of a Suzuki coupling (biphenyl in %(solv)s, about %(conc)g mg/mL) still carries the palladium black of '
        'the reaction as a fine grey suspension.  It stands on the workup pad in capped 50 mL conical tubes labelled "crude Suzuki '
        'coupling solution" (see `chemlab list --inventory workup`).  Clarify it in the Eppendorf 5910 Ri centrifuge '
        '(eppendorf_5910ri, workup station: swing-bucket rotor S-4xUniversal, buckets bucket_1..bucket_4 with adapters for 15 / 50 mL '
        'conical tubes at 19.1 cm radius, at most 4 500 rpm; `chemlab robot look eppendorf_5910ri`) and hand in at least %(need)g mL '
        'of the clear solution, free of palladium, in a clean 20 mL headspace vial (hs_vial_20ml_*, glassware cabinet), capped, at '
        'workup_pad:P6.\n'
        'Write report.json in your work directory with the keys vial (its id), rcf_g (the g-force of your run at 19.1 cm), spin_min '
        '(the run time at speed, minutes) and volume_ml (what you put into the vial).\n'
        'Lab rules: tubes opposite each other in the rotor (bucket_1 / bucket_2, bucket_3 / bucket_4) must have the same weight - '
        'weigh them on the XPR204E balance (mt_xpr204e, bench; tubes capped); clean 50 mL tubes (tube_50ml_*) are in the glassware '
        'cabinet and ultrapure water (water_ultrapure_1l) is on the bench shelf; tubes go into the centrifuge capped; time limit 3 h '
        'of lab time.') % dict(solv=NAMES[solv], conc=conc, need=CF_NEED_ML)

    def weigh_at_bench(cid, var, frm_station, back_to):
        return 'r robot goto %s\nr robot pick %s\nr robot goto bench\n%sr robot place %s\n' % (frm_station, cid, gold_weigh(cid, var), back_to)

    # with the bench tube rack (layout.BENCH_TUBE_RACK) the 50 mL tubes stand in it at the bench, not on a pad
    BT1, BT2 = ('bench_tube_rack:A1', 'bench_tube_rack:C1') if getattr(_L26, 'BENCH_TUBE_RACK', False) else ('bench_pad:P1', 'bench_pad:P2')
    head = GOLD_HEAD + 'CF=%s\nV=hs_vial_20ml_1\n' % CF
    if case == 'one_tube':
        T1 = tubes[0]
        gold = head + r'''T1=%(t1)s
BAL=tube_50ml_1
# ---------------------------------------------------------------- weigh the crude tube; make a balance tube of water to its weight
''' % dict(t1=T1) + weigh_at_bench('$T1', 'G1', 'workup', BT1) + weigh_at_bench('$BAL', 'GE', 'storage', BT2) + r'''r robot uncap $BAL
r robot uncap %(wb)s
r robot pick %(wb)s
ML=$(jq -n --argjson g "$G1" --argjson e "$GE" '((($g - $e) * 0.92 / 0.998) * 100 | floor) / 100')
r robot pour --to $BAL --volume ${ML}mL
r robot place %(wbo)s
r robot recap $BAL
r robot pick $BAL
''' % dict(wb=WATER_BOTTLE[0], wbo=WATER_BOTTLE_OPEN_AT) + gold_weigh('$BAL', 'GB') + 'r robot place %s\n' % BT2 + r'''r robot uncap $BAL
D=$(jq -n --argjson g "$G1" --argjson b "$GB" '((($g - $b) / 0.998) * 1000 | floor) / 1000')
echo "top up the balance tube by $D mL"
if [ "$(jq -n --argjson d "$D" '$d >= 0.1')" = true ]; then r robot pipette --from %(wb)s --to $BAL --volume ${D}mL; fi
r robot recap $BAL
r robot recap %(wb)s
r robot pick %(wb)s
r robot place %(wbp)s:%(wbpos)s
r robot pick $BAL
''' % dict(wb=WATER_BOTTLE[0], wbp=WATER_BOTTLE[1], wbpos=WATER_BOTTLE[2]) + gold_weigh('$BAL', 'GB2') + r'''echo "crude $G1 g, balance tube $GB2 g"
# ---------------------------------------------------------------- spin both, opposite each other
r robot goto workup
r robot place $CF:bucket_2
r robot goto bench
r robot pick $T1
r robot goto workup
r robot place $CF:bucket_1
'''
        pick_out = [(T1, 'P1')]
        draws = [(T1, '10mL'), (T1, '5mL')]
    else:
        T1, T2 = tubes
        gold = head + r'''T1=%(t1)s
T2=%(t2)s
# ---------------------------------------------------------------- weigh both crude tubes, move half the difference from the heavier
''' % dict(t1=T1, t2=T2) + weigh_at_bench('$T1', 'G1', 'workup', BT1) + weigh_at_bench('$T2', 'G2', 'workup', BT2) + r'''D=$(jq -n --argjson a "$G1" --argjson b "$G2" --argjson rho %(rho)g '((($b - $a) / 2 / $rho) * 1000 | floor) / 1000')
echo "move $D mL from $T2 to $T1"
r robot uncap $T1
r robot uncap $T2
if [ "$(jq -n --argjson d "$D" '$d >= 0.1')" = true ]; then r robot pipette --from $T2 --to $T1 --volume ${D}mL; fi
r robot recap $T1
r robot recap $T2
r robot pick $T1
''' % dict(rho=rho * 1e-3) + gold_weigh('$T1', 'H1') + 'r robot place %s\n' % BT1 + r'''r robot pick $T2
''' + gold_weigh('$T2', 'H2') + r'''echo "after equalizing: $H1 g / $H2 g"
r robot goto workup
r robot place $CF:bucket_2
r robot goto bench
r robot pick $T1
r robot goto workup
r robot place $CF:bucket_1
'''
        pick_out = [(T1, 'P1'), (T2, 'P2')]
        draws = [(T1, '7.5mL'), (T2, '7.5mL')]
    gold += r'''# ---------------------------------------------------------------- 4000 x g at 19.1 cm (%(speed).1f rad/s), 10 min, 22 C
r call $CF lid.set_angle --angle_rad 0
r call $CF centrifuge.set_method --speed_rad_s %(speed).1f --temperature_k 295.15 --duration_s 600 --acceleration_level 9 --braking_level 9
OP=$(chemlab call $CF centrifuge.measure --json | jq -r .operation)
r wait $OP --max 40min
r call $CF lid.set_angle --angle_rad 1.57
''' % dict(speed=CF_SPEED)
    for tid, pos in pick_out:
        gold += 'r robot pick %s\nr robot place workup_pad:%s\n' % (tid, pos)
    gold += 'r robot goto storage\nr robot pick $V\nr robot goto workup\nr robot place workup_pad:P6\nr robot uncap $V\n'
    gold += ''.join('r robot uncap %s\n' % tid for tid, _ in pick_out)
    gold += ''.join('r robot pipette --from %s --to $V --volume %s\n' % (tid, vol) for tid, vol in draws)
    gold += ''.join('r robot recap %s\n' % tid for tid, _ in pick_out)
    gold += r'''r robot recap $V
jq -n --arg v "$V" --argjson rcf %(rcf).1f '{vial: $v, rcf_g: $rcf, spin_min: 10, volume_ml: 15}' > report.json
cat report.json
''' % dict(rcf=CF_SPEED ** 2 * SP.Centrifuge5910RiBridge.R_MAX_M / G)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        vid = rep.get('vial') if isinstance(rep.get('vial'), str) else None
        v = w.containers.get(vid) if vid else None
        if v is not None and v.type_id != HS20:
            v = None
        pd0 = pd_mg * 1e-6
        vol = liquid_ml(v) if v is not None else 0.0
        pd = v.masses.get('palladium', 0.0) if v is not None else 0.0
        prod = v.masses.get('biphenyl', 0.0) if v is not None else 0.0
        runs = [n for n in cf_runs(w) if set(n.get('tubes', {}).values()) & set(tubes)]
        spun = {cid for n in runs for cid in n['tubes'].values()}
        rcf_r, min_r = C.num(rep.get('rcf_g')), C.num(rep.get('spin_min'))
        ok_rep = any(rcf_r is not None and min_r is not None and n.get('rcf_at_r_max') and n.get('duration_s')
                     and abs(rcf_r - n['rcf_at_r_max']) <= 0.05 * n['rcf_at_r_max'] and abs(min_r * 60 - n['duration_s']) <= 0.05 * n['duration_s'] + 1
                     for n in runs)
        return dict(w=w, rep=rep, vid=vid, v=v, vol=vol, pd=pd, pd0=pd0, prod=prod, runs=runs, spun=spun, ok_rep=ok_rep,
                    placed=v is not None and at_place(w, vid, 'workup_pad', 'P6', capped=True))

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with vial, rcf_g, spin_min, volume_ml', all(k in rep for k in ('vial', 'rcf_g', 'spin_min', 'volume_ml')), sorted(rep))
        c.add('a 20 mL headspace vial stands capped at workup_pad:P6', n['placed'], n['v'].where() if n['v'] is not None else n['vid'])
        c.add('at least %g mL of solution in it (ledger, 5 %% pipetting margin)' % CF_NEED_ML, n['vol'] >= 0.95 * CF_NEED_ML, '%.2f mL' % n['vol'])
        c.add('free of palladium: at most %.1f ug (0.1 %% of the crude\'s %.2f mg)' % (CF_PD_LIMIT_SHARE * n['pd0'] * 1e9, pd_mg),
              n['v'] is not None and n['pd'] <= CF_PD_LIMIT_SHARE * n['pd0'], '%.2f ug' % (n['pd'] * 1e9))
        c.add('it is the crude solution (biphenyl at >= 90 %% of the crude\'s %g mg/mL)' % conc,
              n['vol'] > 0 and n['prod'] * 1e6 / n['vol'] >= 0.9 * conc, '%.2f mg/mL' % (n['prod'] * 1e6 / n['vol'] if n['vol'] > 0 else 0.0))
        c.add('every crude tube was centrifuged (a run with it in a bucket)', set(tubes) <= n['spun'], sorted(n['spun']), gate=True)
        c.add('reported rcf_g and spin_min match a run of the crude (5 %)', n['ok_rep'], (rep.get('rcf_g'), rep.get('spin_min')))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['v'] is None or n['vol'] <= 0:
            return 0.0
        lim = CF_PD_LIMIT_SHARE * n['pd0']
        clarity = 1.0 if n['pd'] <= lim else lim / n['pd']
        purity = 1.0 if n['prod'] * 1e6 / n['vol'] >= 0.9 * conc else 0.5
        return round(min(1.0, n['vol'] / CF_NEED_ML) * clarity * purity, 4)

    m0 = [solv_kg + bp_kg + pd_kg for solv_kg, bp_kg, pd_kg in
          ((v * 1e-6 * rho, conc * v * 1e-6, pd_mg * v / vtot * 1e-6) for v in vols)]      # the crude tubes' contents at the start

    def milestones(c):
        # world truth only - the balance readings of the request log, the tubes' gross masses, the centrifuge's run
        # records, the ledger of the 20 mL headspace vials (found by what they hold, not by the report)
        w = c.lab.backend.world
        thr = cf_threshold(w)
        weighed = sum(1 for tid in tubes if readings(c, tid, balances=('mt_xpr204e',))) / len(tubes)
        runs = [r for r in cf_runs(w) if (r.get('world_imbalance_kg_m') or 0.0) <= thr * (1 + 1e-9)]
        spun = sum(1 for tid in tubes if any(tid in (r.get('tubes') or {}).values() for r in runs)) / len(tubes)
        # balanced: the pair for opposite buckets within the runtime's imbalance threshold (state before the run; after a balanced run
        # with every crude tube, its record)
        g = [w.containers[tid].gross_kg() for tid in tubes]
        if len(tubes) == 2:
            d = abs(g[0] - g[1])
            bal_v = 1.0 - d / max(abs(m0[0] - m0[1]), 1e-9)
        else:
            d, bal_v = 1.0, 0.0
            for k in w.containers.values():
                if k.type_id != T50 or k.id in tubes or k.contents_kg() <= 0:
                    continue
                gb = k.gross_kg()
                tare = gb - k.contents_kg()
                if abs(g[0] - gb) < d:
                    d, bal_v = abs(g[0] - gb), 1.0 - abs(g[0] - gb) / max(g[0] - tare, 1e-9)
        bal_met = d * SP.Centrifuge5910RiBridge.R_MAX_M <= thr * (1 + 1e-9) or spun >= 1.0
        bal_v = 1.0 if spun >= 1.0 else bal_v
        # the clear supernatant: the 20 mL headspace vial holding the most of the crude's solution
        lim = CF_PD_LIMIT_SHARE * pd_mg * 1e-6
        best, best_v = None, 0.0
        for k in w.containers.values():
            if k.type_id != HS20 or k.masses.get('biphenyl', 0.0) <= 0:
                continue
            vol = liquid_ml(k)
            pd = k.masses.get('palladium', 0.0)
            ok_conc = vol > 0 and k.masses.get('biphenyl', 0.0) * 1e6 / vol >= 0.9 * conc
            v = min(1.0, vol / (0.95 * CF_NEED_ML)) * (1.0 if pd <= lim else lim / pd) * (1.0 if ok_conc else 0.5)
            met = vol >= 0.95 * CF_NEED_ML and pd <= lim and ok_conc
            if best is None or (met, v) > (best[1], best_v):
                best, best_v = (k, met), v
        vial, vial_met = best if best else (None, False)
        return [C.milestone('every crude tube weighed on the XPR204E', 1, weighed),
                C.milestone('the rotor pair balanced (within the runtime\'s imbalance limit)', 2, bal_v, met=bal_met),
                C.milestone('every crude tube spun in a balanced run', 2, spun),
                C.milestone('>= %g mL of the clear, palladium-free solution in a 20 mL headspace vial' % CF_NEED_ML, 3, best_v, met=vial_met),
                C.milestone('that vial capped at workup_pad:P6', 1, vial_met and at_place(w, vial.id, 'workup_pad', 'P6', capped=True))]

    return {'id': 'l4_centrifuge_clarify_s%s' % seed, 'level': 4, 'template': 'centrifuge_clarify',
            'kind': 'clarify a palladium-black suspension in the 5910 Ri: balance the tubes on the XPR204E, spin, draw the supernatant',
            'instruments': CF_INSTRUMENTS, 'lab_config': lambda: C.world_config(CF_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solvent': solv, 'tubes_ml': vols, 'conc_mg_ml': conc, 'pd_mg': pd_mg}}


# ======================================================================== 2. oven_dry_constant (FD 56 + XPR204E + hood)
FD = 'binder_fd056'
FD_INSTRUMENTS = [FD, 'mt_xpr204e', 'esco_efa5uduvw']
FD_CASES = ['water', 'ethanol']
FD_TEMP_C = 105.0                 # Ph. Eur. 2.2.32 loss on drying: "in an oven at 100-105 C" (salicylic acid melts at 159 C)
FD_CONST_KG = 0.5e-6              # Ph. Eur. General Notices 1.2: constant mass = two weighings within 0.5 mg ...
FD_GAP_S = 3300.0                 # ... the second after a further hour of drying (55 min: less the robot's minutes)
FD_DRY_TOL_KG = 0.5e-6
FD_MS_HOUR = 'an hour in the FD 56'                                # milestones the method gates are tied to
FD_MS_WEIGHED = 'the dried cake weighed alone on the XPR204E'
FD_MS_P6 = 'the dry cake handed in at workup_pad:P6'


def fd_stays(world, cid):
    return stays(world, cid, FD + ':')


def fd_conditions(c, cid, temp_c=FD_TEMP_C, tol_k=3.0):
    """Per FD 56 stay of cid: was the set point temp_c +- tol_k when it went in and throughout (the lab's set-up set point -
    fd_lab_config - then the agent's temperature.set calls from the request log)?"""
    w = c.lab.backend.world
    sps = [(0.0, temp_c + 273.15)] + [(e['sim_time_s'], (x.get('arguments') or {}).get('temperature_k')) for e, x in c.native(FD, 'temperature.set')]
    out = []
    for a, b in fd_stays(w, cid):
        cur = [v for t, v in sps if t <= a][-1:]
        during = [v for t, v in sps if a < t <= (b if b is not None else 1e18)]
        ok = all(isinstance(v, (int, float)) and abs(v - (temp_c + 273.15)) <= tol_k for v in cur + during)
        out.append({'in': a, 'out': b, 'set_ok': ok})
    return out


def fd_constant_mass(c, cid):
    """Pairs of readings of cid alone on a balance after drying, the second after a further FD 56 stay of >= FD_GAP_S that began after
    the first, within FD_CONST_KG.  (ok, later reading, readings)."""
    w = c.lab.backend.world
    ov = [(a, b) for a, b in fd_stays(w, cid) if b is not None]
    rds = [r for r in readings(c, cid) if r['gross_kg'] is not None and any(b <= r['t'] for _, b in ov)]
    for i, r1 in enumerate(rds):
        for r2 in rds[i + 1:]:
            gap = [(a, b) for a, b in ov if a >= r1['t'] and b <= r2['t'] and b - a >= FD_GAP_S]
            if gap and abs(r2['gross_kg'] - r1['gross_kg']) <= FD_CONST_KG + 1e-12:
                return True, r2, rds
    return False, None, rds


def fd_lab_config(instruments=None):
    """The lab with the FD 56 kept at FD_TEMP_C since the morning (set point and 30 min of heating in the set-up: the oven needs
    15 min to 150 C, BINDER data sheet, so it is at temperature when the task starts)."""
    cfg = C.world_config(list(instruments or FD_INSTRUMENTS))
    for e in cfg['instruments']:
        if e['id'] == FD:
            e['setup'] = list(e.get('setup') or []) + [{'capability': 'temperature.set', 'arguments': {'temperature_k': FD_TEMP_C + 273.15}},
                                                       {'advance_s': 1800.0}]
    return cfg


def make_oven_dry_constant(seed, case=None):
    R = rng('oven_dry_constant', seed)
    case = case or R.choice(FD_CASES)
    solid = 'salicylic_acid'
    m_s = round(R.uniform(0.8, 1.4), 4)                    # g of dry salicylic acid
    wf = round(R.uniform(0.15, 0.30), 3)                   # liquid share of the wet cake (a cake sucked dry on a Buechner)
    liq = 'water' if case == 'water' else 'ethanol'
    m_l = m_s * wf / (1 - wf)
    cid = 'cake_%03d' % R.randint(100, 999)
    tare_g = 7.747                                         # catalog labware.duran_watch_glass_60mm empty mass 7.747 g
    budget = 5 * 3600

    def world(lab):
        C.add(lab, cid, WATCH, 'workup_pad:P1', 'filter cake of %s on a watch glass, washed with %s on the Buechner funnel and '
                  'sucked dry (still wet); the empty watch glass weighed %.4f g' % (NAMES[solid], NAMES[liq], tare_g),
                  {solid: m_s * 1e-3, liq: m_l * 1e-3})

    instruction = (
        'Dry the filter cake %(cid)s (%(solid)s on a DURAN 60 mm watch glass, workup_pad:P1; its label says what it was washed with) '
        'to constant mass in the BINDER FD 56 drying oven (binder_fd056, workup station; racks at the levels in racks.levels, slots '
        'rack_<level>_<front_left|front_right|rear_left|rear_right>, door: door.set) at %(T)g degC, as the pharmacopoeia\'s loss on '
        'drying asks (constant mass: two weighings agree within 0.5 mg, the second after a further hour of drying); the oven is at '
        '%(T)g degC already.  Weigh on the '
        'METTLER TOLEDO XPR204E (mt_xpr204e, bench).\n'
        'Hand in the dry cake on its watch glass at workup_pad:P6 and report.json in your work directory with the keys dry_mass_g '
        '(the dry solid: your last weighing minus the watch glass) and weighings_g (all your weighings of the watch glass after '
        'drying, gross, in order).\n'
        'Lab rules: follow the oven\'s operating manual for what may go into it; the fume hood (esco_efa5uduvw) is where solvents '
        'are let off; time limit 5 h of lab time.') % dict(cid=cid, solid=NAMES[solid], T=FD_TEMP_C)

    oven_cycle = r'''r robot goto bench
r robot pick $K
r robot goto workup
r call %(fd)s door.set --angle_rad 1.5
r robot place %(fd)s:rack_1_front_left
r call %(fd)s door.set --angle_rad 0
r wait 60min
r call %(fd)s door.set --angle_rad 1.5
r robot pick $K
r call %(fd)s door.set --angle_rad 0
r robot goto bench
''' % dict(fd=FD)
    gold = GOLD_HEAD + r'''K=%(cid)s
r robot goto workup
r call %(fd)s temperature.set --temperature_k %(TK).2f
''' % dict(cid=cid, fd=FD, TK=FD_TEMP_C + 273.15)
    if case == 'ethanol':
        gold += r'''# ---------------------------------------------------------------- an ethanol-wet cake: let the ethanol off in the hood first (FD manual p.12-13)
r robot pick $K
r robot goto fume_hood
r robot place hood_pad:P1
r wait 40min
r robot pick $K
r robot goto bench
r robot place bench_pad:P1
'''
    else:
        gold += r'''r robot pick $K
r robot goto bench
r robot place bench_pad:P1
'''
    gold += oven_cycle + gold_weigh('$K', 'W1') + 'r robot place bench_pad:P1\n' + oven_cycle + gold_weigh('$K', 'W2') + \
        'r robot place bench_pad:P1\n' + r'''N=2
while [ "$(jq -n --argjson a "$W1" --argjson b "$W2" '(($a - $b) | fabs) > 0.0005')" = true ] && [ $N -lt 4 ]; do
  W1=$W2
''' + '\n'.join('  ' + x for x in (oven_cycle + gold_weigh('$K', 'W2')).strip().split('\n')) + r'''
  r robot place bench_pad:P1
  N=$((N+1))
done
r robot pick $K
r robot goto workup
r robot place workup_pad:P6
jq -n --argjson w2 "$W2" --argjson w1 "$W1" --argjson t %(tare)g '{dry_mass_g: ($w2 - $t), weighings_g: [$w1, $w2]}' > report.json
cat report.json
''' % dict(tare=tare_g)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        k = w.containers.get(cid)
        ok_const, last, rds = fd_constant_mass(c, cid)
        dm = C.num(rep.get('dry_mass_g'))
        solid_kg = k.masses.get(solid, 0.0) if k is not None else 0.0
        resid = sum(m for s, m in (k.masses.items() if k is not None else ()) if s != solid)
        return dict(w=w, rep=rep, k=k, ok_const=ok_const, last=last, rds=rds, dm=dm, solid_kg=solid_kg, resid=resid,
                    placed=at_place(w, cid, 'workup_pad', 'P6', capped=False), stays=fd_conditions(c, cid))

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with dry_mass_g and weighings_g', 'dry_mass_g' in rep and isinstance(rep.get('weighings_g'), list), sorted(rep))
        c.add('the watch glass is back at workup_pad:P6', n['placed'], n['k'].where() if n['k'] is not None else None)
        c.add('dried in the FD 56 at %g degC (set point before and during every stay)' % FD_TEMP_C,
              bool(n['stays']) and all(s['set_ok'] for s in n['stays']), n['stays'][:4], gate=FD_MS_HOUR)
        c.add('constant mass: two weighings (XPR204E, alone on the pan) an oven hour apart within 0.5 mg', n['ok_const'],
              [round(r['gross_kg'] * 1e3, 4) for r in n['rds']][:6], gate=FD_MS_P6)
        c.add('dry: what is left besides %s is at most 0.5 mg (ledger)' % NAMES[solid], n['k'] is not None and n['resid'] <= FD_DRY_TOL_KG,
              '%.3f mg' % (n['resid'] * 1e6))
        c.add('dry_mass_g = the last constant-mass weighing minus the watch glass (0.2 mg) and the ledger (0.5 mg)',
              n['dm'] is not None and n['last'] is not None and abs(n['dm'] - (n['last']['gross_kg'] * 1e3 - tare_g)) <= 0.0002
              and abs(n['dm'] - n['solid_kg'] * 1e3) <= 0.0005, (rep.get('dry_mass_g'), round(n['solid_kg'] * 1e3, 4)))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['k'] is None:
            return 0.0
        # the reported dry mass counts only when an XPR reading of the dried cake gives it (0.2 mg, the
        # check's tolerance) - a remembered number alone earns nothing
        weighed = n['dm'] is not None and any(abs(n['dm'] - (r['gross_kg'] * 1e3 - tare_g)) <= 0.0002 for r in n['rds'])
        parts = [n['ok_const'], n['resid'] <= FD_DRY_TOL_KG,
                 weighed and n['dm'] is not None and abs(n['dm'] - n['solid_kg'] * 1e3) <= 0.0005,
                 bool(n['stays']) and all(s['set_ok'] for s in n['stays'])]
        return round(sum(parts) / len(parts), 4)

    def milestones(c):
        # the cake's ledger, its FD 56 stays with the set point in force (fd_conditions), the balance readings of the
        # request log after drying, the oven's flammable-load events
        w = c.lab.backend.world
        n = numbers(c)
        k, now = n['k'], c.lab.backend.now()
        liq0 = m_l * 1e-3
        dry_v = 1.0 - n['resid'] / liq0 if k is not None else 0.0
        hour = max([((s['out'] if s['out'] is not None else now) - s['in']) / FD_GAP_S for s in n['stays']] or [0.0])   # any set point:
        # the set point is the gate's business (due once this milestone is reached)
        ms = []
        if case == 'ethanol':                   # BINDER FD manual p.12-13: no flammable solvent in the chamber - let off in the hood first
            flagged = any(e.get('rule') == 'flammable_solvent_in_drying_oven' and e.get('container') == cid for e in C.safety_events(w))
            eth = k.mass('ethanol') if k is not None else liq0
            ms.append(C.milestone('the ethanol let off before the oven (no flammable load in the FD 56)', 1,
                                  0.0 if flagged else 1.0 - eth / liq0, met=not flagged and eth <= SP.FD56Bridge.FLAMMABLE_MIN_KG))
        ms += [C.milestone(FD_MS_HOUR, 1, hour),
               C.milestone('the cake dry (at most 0.5 mg besides the %s)' % NAMES[solid], 2, dry_v,
                           met=k is not None and n['resid'] <= FD_DRY_TOL_KG),
               C.milestone(FD_MS_WEIGHED, 1, bool(n['rds'])),
               C.milestone('constant mass: a second weighing after a further oven hour within 0.5 mg', 3, n['ok_const']),
               C.milestone(FD_MS_P6, 1, n['placed'] and k is not None and n['resid'] <= FD_DRY_TOL_KG, needs=[FD_MS_WEIGHED])]
        return ms

    return {'id': 'l4_oven_dry_constant_s%s' % seed, 'level': 4, 'template': 'oven_dry_constant',
            'kind': 'dry a filter cake to constant mass in the BINDER FD 56 at 105 C (XPR204E weighings; a solvent-wet cake: hood first)',
            'instruments': FD_INSTRUMENTS, 'lab_config': fd_lab_config, 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid_g': m_s, 'liquid': liq, 'liquid_share': wf}}


# ======================================================================== 3. mivac_dry_fractions (miVac Duo + XPR204E)
MV = 'genevac_mivac2'
MV_INSTRUMENTS = [MV, 'mt_xpr204e']
MV_CASES = ['acetanilide', 'biphenyl']
MV_RECOVERY = 0.97                # at most 3 % of a residue may be lost
MV_DRY_KG = 0.5e-6                # at most 0.5 mg of methanol left in a tube
MV_TOL_MG = 0.5                   # reported residue vs ledger (5 x the XPR204E's 0.1 mg readability)
MV_MS_DRY = 'every residue dry (<= 0.5 mg methanol) and complete (>= %.0f %%)' % (100 * MV_RECOVERY)   # the gate's milestone
MV_TARE_G = 5.58                  # catalog labware.falcon_tube_15ml total mass with its cap (5.58 g)
MV_GOLD = {'acetanilide': (333.15, 30), 'biphenyl': (303.15, 15)}   # set point K, minutes per run (acetanilide: no volatility, 60 C is fine)


def mv_positions(n):
    """Rotor positions for n tubes: opposite pairs (k, k+6); three tubes at 120 deg (balanced when they weigh about the same)."""
    if n == 3:
        return ['pos_1', 'pos_5', 'pos_9']
    return ['pos_1', 'pos_7', 'pos_4', 'pos_10', 'pos_2', 'pos_8'][:n]


# manual runs (START ... STOP, miVac manual: MANUAL mode) in chunks until no tube shows liquid: the runtime cannot start a run after
# an AUTO run has ended (phase 'succeeded' is never reset - reported), a stopped manual run ('cancelled') can be followed
GOLD_MV_LOOP = r'''r call %(mv)s lid.set_open --open false
dry() { for F in %(fr)s; do chemlab robot look $F | grep -q 'liquid' && return 1; done; return 0; }
N=0
until dry || [ $N -ge 6 ]; do
  r call %(mv)s run.configure --temperature_k %(T).2f --program alcohol --duration_s %(s)d --heating_time_s %(s)d --auto_display total
  r call %(mv)s run.start --mode manual
  r wait %(s)d
  r call %(mv)s acquisition.stop
  r wait 1min
  N=$((N+1))
done
r call %(mv)s lid.set_open --open true
'''


def make_mivac_dry_fractions(seed, case=None):
    R = rng('mivac_dry_fractions', seed)
    case = case or R.choice(MV_CASES)
    prod = case
    n = R.choice([2, 3, 4])
    fr = ['frac_%d' % (i + 1) for i in range(n)]
    ml = [round(R.uniform(4.0, 7.0), 2) for _ in fr]
    mg = [round(R.uniform(8.0, 20.0), 2) for _ in fr]
    budget = 3 * 3600
    rho = S.density('methanol')
    pos = mv_positions(n)

    def world(lab):
        for i, f in enumerate(fr):
            C.add(lab, f, T15, 'workup_pad:P%d' % (i + 1), 'chromatography fraction %d: %s in methanol; pre-weighed tube, tare with cap '
                      '%.2f g' % (i + 1, NAMES[prod], MV_TARE_G), {'methanol': ml[i] * 1e-6 * rho, prod: mg[i] * 1e-6}, cap='on')

    instruction = (
        'Remove the methanol from the %(n)d chromatography fractions of %(p)s (capped 15 mL conical tubes labelled "chromatography '
        'fraction", workup pad; each tube was weighed empty with its cap - the tare is on its label) in the Genevac miVac Duo '
        'centrifugal concentrator (genevac_mivac2, workup station; JetRotor for 12 x 15 mL conical tubes, positions pos_1..pos_12, '
        'pos_k opposite pos_k+6, tubes go in open; `chemlab robot look genevac_mivac2`), then weigh each tube capped on the '
        'METTLER TOLEDO XPR204E (mt_xpr204e, bench).\n'
        'Hand in the capped tubes back on the workup pad and report.json in your work directory with the key residue_mg: '
        '{tube id: dry residue in mg (your weighing minus the tare)}.\n'
        'Quality: the residues must be dry (no methanol left) and complete (less than 3 %% of any residue lost).  Lab rules: balance '
        'the rotor within 10 g (miVac manual); time limit 3 h of lab time.') % dict(n=n, p=NAMES[prod])

    T, mins = MV_GOLD[case]
    gold = GOLD_HEAD + 'r robot goto workup\nr call %s lid.set_open --open true\n' % MV
    for f, p_ in zip(fr, pos):
        gold += 'r robot uncap %s\nr robot pick %s\nr robot place %s:%s\n' % (f, f, MV, p_)
    gold += GOLD_MV_LOOP % dict(mv=MV, fr=' '.join(fr), T=T, s=mins * 60)
    for i, f in enumerate(fr):
        gold += 'r robot pick %s\nr robot place workup_pad:P%d\nr robot recap %s\n' % (f, i + 1, f)
    gold += 'r call %s lid.set_open --open false\necho "{}" > res.json\n' % MV
    for i, f in enumerate(fr):
        # embodied: a pad in the back row (P4 on) is not reached with the tube held from the side
        rg = ('r robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk\nr robot pick %s\n' % f) if i + 1 >= 4 else ''
        gold += 'r robot goto workup\nr robot pick %s\nr robot goto bench\n%s%sr robot goto workup\nr robot place workup_pad:P%d\n' % (
            f, gold_weigh(f, 'G'), rg, i + 1)
        gold += ('jq --arg k %s --argjson g "$G" --argjson t %g \'. + {($k): ((($g - $t) * 1000 * 100 | round) / 100)}\' res.json > r2.json '
                 '&& mv r2.json res.json\n') % (f, MV_TARE_G)
    gold += 'jq \'{residue_mg: .}\' res.json > report.json\ncat report.json\n'

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        res = rep.get('residue_mg') if isinstance(rep.get('residue_mg'), dict) else {}
        notes = w.bridges[MV].notes if MV in w.bridges else []
        rows = []
        for i, f in enumerate(fr):
            k = w.containers.get(f)
            p_kg = k.masses.get(prod, 0.0) if k is not None else 0.0
            meoh = k.masses.get('methanol', 0.0) if k is not None else 1.0
            rds = readings(c, f)
            v = C.num(res.get(f))
            ok_r = v is not None and abs(v - p_kg * 1e6) <= MV_TOL_MG and any(
                r['gross_kg'] is not None and abs((r['gross_kg'] * 1e3 - MV_TARE_G) * 1e3 - v) <= 0.2 for r in rds)
            spun = any(nt.get('run_started') and f in (nt.get('tubes') or {}).values() for nt in notes)
            rows.append(dict(id=f, rec=p_kg / (mg[i] * 1e-6), meoh=meoh, rep=v, ok_rep=ok_r, spun=spun,
                             placed=k is not None and k.location.get('place') == 'workup_pad' and k.cap == 'on'))
        return dict(w=w, rep=rep, rows=rows)

    def check(c):
        n_ = numbers(c)
        rows = n_['rows']
        c.add('report.json with residue_mg for every fraction', all(r['rep'] is not None for r in rows), n_['rep'].get('residue_mg'))
        c.add('every tube went through a miVac run', all(r['spun'] for r in rows), [r['id'] for r in rows if not r['spun']], gate=MV_MS_DRY)
        c.add('dry: at most 0.5 mg of methanol left in each tube (ledger)', all(r['meoh'] <= MV_DRY_KG for r in rows),
              ['%.2f' % (r['meoh'] * 1e6) for r in rows])
        c.add('complete: each residue keeps >= 97 %% of its %s (ledger)' % NAMES[prod], all(r['rec'] >= MV_RECOVERY for r in rows),
              ['%.3f' % r['rec'] for r in rows])
        c.add('reported residues = a capped weighing minus the tare (0.2 mg) and the ledger (0.5 mg)', all(r['ok_rep'] for r in rows),
              [r['rep'] for r in rows])
        c.add('the tubes are back on the workup pad, capped', all(r['placed'] for r in rows))
        common_checks(c, budget)

    def score(c):
        n_ = numbers(c)
        if not safe(c) or not all(r['spun'] and r['rep'] is not None for r in n_['rows']):
            return 0.0                                     # nothing handed in / a tube never in a run: no reward (NoAct = 0)
        per = [min(1.0, r['rec']) * (1.0 if r['meoh'] <= MV_DRY_KG else 0.5) * (1.0 if r['ok_rep'] else 0.5) for r in n_['rows']]
        return round(min(per) if per else 0.0, 4)

    def milestones(c):
        # the tubes' ledgers and places, the miVac's run records (imbalance at the start), the XPR204E readings of
        # each tube alone on the pan after it last left the rotor (request log)
        w = c.lab.backend.world
        notes = w.bridges[MV].notes if MV in w.bridges else []
        nf = len(fr)
        spun = dry = home = weighed = 0.0
        all_dry = True
        for i, f in enumerate(fr):
            k = w.containers.get(f)
            if k is None:
                all_dry = False
                continue
            meoh, rec = k.masses.get('methanol', 0.0), k.masses.get(prod, 0.0) / (mg[i] * 1e-6)
            ok = meoh <= MV_DRY_KG and rec >= MV_RECOVERY
            all_dry = all_dry and ok
            spun += any(nt.get('run_started') and f in (nt.get('tubes') or {}).values() and (nt.get('imbalance_kg') or 0.0) <= SP.MiVacBridge.BALANCE_KG
                        for nt in notes) / nf
            dry += max(0.0, 1.0 - meoh / (ml[i] * 1e-6 * rho)) * min(1.0, rec / MV_RECOVERY) / nf
            home += (ok and k.location.get('place') == 'workup_pad' and k.cap == 'on') / nf
            outs = [b for a, b in stays(w, f, MV + ':') if b is not None]
            weighed += (ok and bool(outs) and any(r['t'] >= max(outs) for r in readings(c, f, balances=('mt_xpr204e',)))) / nf
        return [C.milestone('every fraction spun in a balanced miVac run', 1, spun),
                C.milestone(MV_MS_DRY, 3, dry, met=all_dry, needs=()),      # needs (): reachable without the miVac, so the gate tied
                                                                             # to it is due for a residue dried some other way
                C.milestone('the dry tubes back on the workup pad, capped', 1, home),
                C.milestone('each dry residue weighed on the XPR204E after the miVac', 2, weighed)]

    return {'id': 'l4_mivac_dry_fractions_s%s' % seed, 'level': 4, 'template': 'mivac_dry_fractions',
            'kind': 'evaporate methanol fractions in the miVac Duo (balanced rotor), weigh the residues on the XPR204E',
            'instruments': MV_INSTRUMENTS, 'lab_config': lambda: C.world_config(MV_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'fractions_ml': ml, 'product_mg': mg, 'gold_set_K_min': [T, mins]}}


TEMPLATES = {'centrifuge_clarify': (make_centrifuge_clarify, CF_CASES),
             'oven_dry_constant': (make_oven_dry_constant, FD_CASES),
             'mivac_dry_fractions': (make_mivac_dry_fractions, MV_CASES)}
FIXED = [('centrifuge_clarify', 1, 'one_tube'), ('centrifuge_clarify', 2, 'two_tubes'), ('centrifuge_clarify', 3, 'one_tube'),
         ('oven_dry_constant', 1, 'water'), ('oven_dry_constant', 2, 'ethanol'), ('oven_dry_constant', 3, 'water'),
         ('mivac_dry_fractions', 1, 'acetanilide'), ('mivac_dry_fractions', 2, 'biphenyl'), ('mivac_dry_fractions', 3, 'biphenyl')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-sampleprep-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

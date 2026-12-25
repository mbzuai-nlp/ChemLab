"""Level 4: flow hydrogenation on the ThalesNano H-Cube Pro (world/bridges_hcube.py) with the conversion followed by GC (Agilent
8890, world/bridges.py).  A first pass decides the conditions: the conversion of cinnamyl alcohol to 3-phenyl-1-propanol on the
H-Cube is limited by how fast hydrogen dissolves in the catalyst bed (the bridge's kLa fitted to the measured H-Cube Pro labels
100 / 73 / 40 % at 1 / 2 / 3 mL/min), so a short CatCart or a concentrated feed needs a lower flow (or, in the twin, a higher
pressure - its pressure dependence is the runtime's Henry-law structure, not calibrated: the gold lowers the flow, the lever
the measured labels cover), and the agent finds that out only by measuring.

Template ``hcube_hydrogenation`` (``make_hcube_hydrogenation(seed, case=None)``, cases in ``CASES``): the hidden case is the
CatCart in the clamp (70 x 4 mm or 30 x 4 mm, CatCart size chart p.1) and the water left in the H-Cube's reservoir (enough, or
so little that the electrolysis runs dry within about 18 min of hydrogen at 42 mL/min); the seed draws the feed concentration
and the conversion target.  ``TASKS`` lists a fixed set (``l4_hcube_hydrogenation_<k>``).

The checker reads the truth: the product container's ledger (its GC area ratio computed from the masses with the 8890B
template's FID responses), the H-Cube bridge's run records (which run filled it, at which conditions), the GC bridge's
registrations and the request log (the GC run the reported conversion comes from), the robot's actions and the events.

Score (reward, 0 on a spill or safety event, with no report or no H-Cube product): 0.6 x conversion quality (1 at the target,
falling to 0 ten points below) x amount (1 from 20 mL, 0 at 10 mL) + 0.2 reported conversion = a GC run of the finished product
(1 point) + 0.1 reported conditions = the run that made it + 0.1 housekeeping (bottles home capped, product capped at P4, H-Cube
stopped); halved over the time limit.

Numbers that are not data: the 20 mL product volume, the 95-98 % targets, the 4 h time budget and the score weights are task
design choices.
"""
import math

from ..world import substances as S
from ..world.bridges_hcube import RESERVOIR_ID
from . import common as C
from . import strict45 as K
from .l4_workflows import GOLD_HEAD, at_place, gc_response, gc_runs, ms_part, rng, safe, sources

H = 'thalesnano_hcube'
HCUBE_INSTRUMENTS = ['thalesnano_hcube', 'agilent_gc8890b', 'mt_xpr204e']
CASES = ['c70', 'c30', 'c70_lowwater', 'c30_lowwater']
CONCS = [0.30, 0.40, 0.45]            # mol/L cinnamyl alcohol in methanol (the twin's model covers up to 0.50)
TARGETS = [95, 97, 98]                # GC area % of 3-phenyl-1-propanol in (3-phenyl-1-propanol + cinnamyl alcohol)
PRODUCT_ML = 20.0                     # product solution to hand in
FEED_HOME = ('flammables_cabinet', 'S3-03')      # column 6 -> column 3 (scene S2-03: a level way back)
METHANOL = ('methanol_hplc_2_5l', 'flammables_cabinet', 'S1-04')
WATER = ('water_ultrapure_1l', 'bench_shelf', 'T2-02')
WATER_OK_KG = 0.150                   # 150 mL in the reservoir: about 70 h of hydrogen at 42 mL/min
WATER_LOW_KG = 0.0006                 # 0.6 mL: the electrolysis (H2O -> H2 + 1/2 O2, 33.8 mg water per min at 42 mL/min) runs dry in ~18 min
GC_METHOD = 'oven=80C:1min..250C@20C/min:2min inlet=250C split=50'   # elutes methanol (~96 s), the product (~428 s), the substrate (~519 s)
FEED_LABEL = 'cinnamyl alcohol %.2f mol/L in methanol (HPLC grade), %d mL'
# L6: the same task (same seed, case, feed, checks and score) in an L6 lab's world - listed only while an inventory with that
# lab id is switched on (chemlab/lab_inventory.py: CHEMLAB_INVENTORY); with the switch off the task list, golds and instructions are as
# before.  Lab 1 (configs/l6/lab1v2/inventory_lab1v2.json, lab id 'l6_lab1v2'): the HPLC methanol stands at flammables_cabinet:S1-01
# (S1-04 holds acetone_2_5l), the ultrapure water on the synthesis island's reagent shelf rshelf_A1:T1-03 (a storage place: no bench
# shelf in lab 1), and the cabinet's small-bottle shelf S3 is full (S3-03 is bromobenzene_100ml): the feed, a task sample the task makes
# at its start, stands at the cabinet's free position S2-04.  The H-Cube's waste line goes into the lab's own non-halogenated organic waste
# bottle waste_org_rotavap (inventory_lab1v2.ledger.json: DURAN GL 45 1 L, 'for' the RV 10 and the H-Cube; at ws_rotavap:P6 beside the
# rotary evaporators, fume-hood station) instead of a task-made bottle: the gold sets it open under the waste port and takes it back capped.
HCUBE_LABS = {
    'l6_lab1v2': {'feed_home': ('flammables_cabinet', 'S2-04'), 'methanol': ('methanol_hplc_2_5l', 'flammables_cabinet', 'S1-01'),
                  'water': ('water_ultrapure_1l', 'rshelf_A1', 'T1-03'), 'water_station': 'storage',
                  'water_words': 'on the reagent shelf rshelf_A1 (storage)',
                  'waste': ('waste_org_rotavap', 'ws_rotavap', 'P6'),
                  'waste_words': "the lab's organic waste bottle waste_org_rotavap (ws_rotavap:P6, beside the rotary evaporators) open under "
                                 "the H-Cube's waste port for waste (back to its place, capped, afterwards)"},
}

# L6 lab version: the lab's waste bottle %(X)s from its place %(Xp)s:%(Xq)s (fume-hood station) onto the H-Cube's waste port, and back
GOLD_WASTE_ON = r'''# the lab's organic waste bottle (%(X)s, %(Xp)s:%(Xq)s) open under the H-Cube's waste port
r robot goto fume_hood
r robot pick %(X)s
r robot place hood_pad:P6
r robot uncap %(X)s
r robot pick %(X)s
r robot place %(H)s:waste_out
'''
GOLD_WASTE_OFF = r'''# the waste bottle off the waste port, capped, back to its place (the H-Cube is stopped)
r robot goto fume_hood
r robot pick %(X)s
r robot place hood_pad:P6
r robot recap %(X)s
r robot pick %(X)s
r robot place %(Xp)s:%(Xq)s
'''


def l6_lab():
    """The lab id of the switched-on L6 inventory (chemlab/lab_inventory.py), or None (switch off or an unreadable inventory)."""
    from .. import lab_inventory as LI
    if not LI.active():
        return None
    try:
        return LI.load().get('lab')
    except Exception:                                                        # noqa: BLE001 - an unreadable inventory: no lab tasks
        return None


def feed_masses(conc, ml):
    """kg of cinnamyl alcohol and methanol in ml of a conc mol/L solution (volumes additive, the table's densities)."""
    v = ml * 1e-6
    ca = conc * 1000.0 * v * S.molar_mass('cinnamyl_alcohol')
    return {'cinnamyl_alcohol': ca, 'methanol': (v - ca / S.density('cinnamyl_alcohol')) * S.density('methanol')}


def area_pct(masses):
    """GC area % of 3-phenyl-1-propanol in (3-phenyl-1-propanol + cinnamyl alcohol) for masses {sid: kg} (8890B FID responses)."""
    b = masses.get('phenylpropanol', 0.0) * gc_response('phenylpropanol')
    a = masses.get('cinnamyl_alcohol', 0.0) * gc_response('cinnamyl_alcohol')
    return 100.0 * b / (a + b) if a + b > 0 else None


# ======================================================================== gold (bash)
def gold_fetch_open(cid, station_from, pad):
    return r'''r robot goto %(st)s
r robot pick %(c)s
r robot goto fume_hood
r robot place %(pad)s
r robot uncap %(c)s
''' % dict(st=station_from, c=cid, pad=pad)


GOLD_WATER = r'''# the reservoir must hold enough deionised water for the electrolysis (it uses ~2 g per hour at 42 mL/min of hydrogen)
WML=$(chemlab read %(H)s water.volume_m3 --json | jq '.observations["water.volume_m3"].value * 1e6')
echo "water in the reservoir: $WML mL"
if [ "$(jq -n --argjson v "$WML" '$v < 30')" = true ]; then
  r robot goto bench
  r robot pick %(W)s
  r robot goto fume_hood
  r robot place hood_pad:P5
  r robot uncap %(W)s
  r run %(H)s open water_lid
  r robot pick %(W)s
  r robot pour --to %(R)s --volume 150mL
  r robot place hood_pad:P5
  r run %(H)s close water_lid
  r robot recap %(W)s
  r robot pick %(W)s
  r robot goto bench
  r robot place %(Wp)s:%(Wq)s
fi
'''

# L6 lab version: the water bottle lives at a place of station %(Ws)s (lab 1: the reagent shelf rshelf_A1, storage)
GOLD_WATER_LAB = r'''# the reservoir must hold enough deionised water for the electrolysis (it uses ~2 g per hour at 42 mL/min of hydrogen)
WML=$(chemlab read %(H)s water.volume_m3 --json | jq '.observations["water.volume_m3"].value * 1e6')
echo "water in the reservoir: $WML mL"
if [ "$(jq -n --argjson v "$WML" '$v < 30')" = true ]; then
  r robot goto %(Ws)s
  r robot pick %(W)s
  r robot goto fume_hood
  r robot place hood_pad:P5
  r robot uncap %(W)s
  r run %(H)s open water_lid
  r robot pick %(W)s
  r robot pour --to %(R)s --volume 150mL
  r robot place hood_pad:P5
  r run %(H)s close water_lid
  r robot recap %(W)s
  r robot pick %(W)s
  r robot goto %(Ws)s
  r robot place %(Wp)s:%(Wq)s
fi
'''

GOLD_SETUP = r'''# solvent line: 60 mL HPLC methanol in a clean 100 mL bottle; sample line: the feed; the open waste bottle stands under the waste port
# (the 2.5 L bottle is opened in the bench clamp, outside the hood - it does not fit the hood clamp or an uncap under the
#  457 mm sash; the 60 mL are pipetted there and go into the hood in the capped 100 mL bottle)
r robot goto storage
r robot pick bottle_100ml_1
r robot goto bench
r robot place bench_pad:P1
r robot uncap bottle_100ml_1
r robot goto storage
r robot pick %(M)s
r robot goto bench
r robot place bench_clamp:C1
r robot uncap %(M)s
for K in 1 2 3 4 5 6; do
  r robot pipette --from %(M)s --to bottle_100ml_1 --volume 10mL
done
r robot recap %(M)s
r robot pick %(M)s
r robot goto storage
r robot place %(Mp)s:%(Mq)s
r robot goto bench
r robot recap bottle_100ml_1
r robot pick bottle_100ml_1
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap bottle_100ml_1
r robot pick bottle_100ml_1
r robot place %(H)s:solvent_inlet
''' + gold_fetch_open('%(F)s', 'storage', 'hood_pad:P2') + r'''r robot pick %(F)s
r robot place %(H)s:sample_inlet
'''

GOLD_PASS = r'''# a check pass at $Q mL/min, $P bar: about 1 mL of the steady-state product into an open GC vial at the product port
V=vial_2ml_$I
r robot goto storage
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap $V
r robot pick $V
r robot place %(H)s:product_out
r run %(H)s method flow=${Q}mL/min h2=42mL/min temp=40C pressure=${P}bar time=180min
r call %(H)s inlet.set --route solvent
r call %(H)s outlet.set --route waste
r run %(H)s start
r wait 1min
r call %(H)s inlet.set --route sample
r wait $(jq -n --argjson q "$Q" '(2 / $q + 1) * 60 | ceil')s
r call %(H)s outlet.set --route product
r wait $(jq -n --argjson q "$Q" '1 / $q * 60 | ceil')s
r call %(H)s outlet.set --route waste
r call %(H)s inlet.set --route solvent
r run %(H)s stop
r robot pick $V
r robot place hood_pad:P3
r robot recap $V
r robot pick $V
''' + r'''r robot goto analysis
r robot place analysis_pad
GCV=$V; GCO=gc_$I.json
''' + r'''%(GC)s'''

GOLD_GC = r'''r robot uncap $GCV
r run agilent_gc8890b open
r robot pick $GCV
r robot place agilent_gc8890b:vial
r run agilent_gc8890b method %(m)s
r run agilent_gc8890b load $GCV
JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
r wait "$JOB" --max 1h
chemlab run agilent_gc8890b chromatogram --json > $GCO
chemlab run agilent_gc8890b chromatogram
# after methanol: 3-phenyl-1-propanol first, then cinnamyl alcohol (non-polar column)
X=$(jq '[.chromatogram.peaks[] | select(.rt_s > 300)] | sort_by(.rt_s) as $p |
  if ($p | length) >= 2 then ($p[0].area / ($p[0].area + $p[1].area) * 100)
  elif ($p | length) == 1 then (if $p[0].rt_s < 473 then 100 else 0 end) else 0 end' $GCO)
echo "conversion by GC: $X %%"
r run agilent_gc8890b open
r robot pick $GCV
r robot place analysis_pad
r robot recap $GCV
r run agilent_gc8890b close
''' % dict(m=GC_METHOD)

GOLD_DECIDE = r'''# the conversion is limited by how much hydrogen the bed takes up per minute: at a fixed pressure it grows about in
# proportion to 1 / flow until it saturates (the measured H-Cube Pro labels: 100 / 73 / 40 % at 1 / 2 / 3 mL/min); lower the flow
# with a margin, and only below the pump's 0.3 mL/min raise the pressure
read Q P <<< "$(jq -nr --argjson x "$X" --argjson t %(T)d --argjson q "$Q" --argjson p "$P" '
  if $x >= $t + 1 then [$q, $p]
  else ((1.3 * $t / ([$x, 5] | max)) as $f |
        if $q / $f >= 0.3 then [$q / $f, $p] else [0.3, ([90, $p * $f * 0.3 / $q] | min)] end) end
  | map(. * 100 | round / 100) | "\(.[0]) \(.[1])"')"
echo "next: $Q mL/min, $P bar"
'''

GOLD_MAIN = r'''# collect the product at the chosen conditions into a clean 100 mL bottle
r robot goto storage
r robot pick bottle_100ml_2
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap bottle_100ml_2
r robot pick bottle_100ml_2
r robot place %(H)s:product_out
r run %(H)s method flow=${Q}mL/min h2=42mL/min temp=40C pressure=${P}bar time=180min
r call %(H)s inlet.set --route solvent
r call %(H)s outlet.set --route waste
r run %(H)s start
r wait 1min
r call %(H)s inlet.set --route sample
r wait $(jq -n --argjson q "$Q" '(2 / $q + 1) * 60 | ceil')s
r call %(H)s outlet.set --route product
r wait $(jq -n --argjson q "$Q" '24 / $q * 60 | ceil')s
r call %(H)s inlet.set --route solvent
r wait $(jq -n --argjson q "$Q" '1 / $q * 60 | ceil')s
r call %(H)s outlet.set --route waste
r run %(H)s stop
r run %(H)s status
# the feed bottle off the sample line and back to its cabinet, capped, before the product is sampled (three caps at most lie in the hood at once)
r robot pick %(F)s
r robot place hood_pad:P2
r robot recap %(F)s
r robot pick %(F)s
r robot goto storage
r robot place %(Fp)s:%(Fq)s
r robot goto fume_hood
r robot pick bottle_100ml_2
r robot place hood_pad:P4
r robot goto storage
r robot pick vial_2ml_4
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap vial_2ml_4
r robot pipette --from bottle_100ml_2 --to vial_2ml_4 --volume 1mL
r robot recap vial_2ml_4
r robot recap bottle_100ml_2
r robot pick vial_2ml_4
r robot goto analysis
r robot place analysis_pad
GCV=vial_2ml_4; GCO=gc_product.json
'''

GOLD_TAIL = r'''# (the feed bottle went back to its cabinet, capped, before the product was sampled); the H-Cube is stopped
jq -n --argjson x "$X" --argjson q "$Q" --argjson p "$P" '{product_container: "bottle_100ml_2", conversion_percent: $x,
  flow_mL_min: $q, pressure_bar: $p, temperature_C: 40}' > report.json
cat report.json
'''


def make_gold(feed_id, target, lab=None):
    """lab: None = the default lab; a key of HCUBE_LABS = the same gold with that L6 lab's places."""
    L6 = HCUBE_LABS[lab] if lab else None
    fh, me, wa = (L6['feed_home'], L6['methanol'], L6['water']) if L6 else (FEED_HOME, METHANOL, WATER)
    v = dict(H=H, F=feed_id, Fp=fh[0], Fq=fh[1], M=me[0], Mp=me[1], Mq=me[2], W=wa[0], Wp=wa[1],
             Wq=wa[2], R=RESERVOIR_ID, T=target)
    gc = GOLD_GC.replace('%%', '%')
    first = (GOLD_PASS % dict(v, GC='@GC@')).replace('@GC@', gc)
    water = GOLD_WATER_LAB % dict(v, Ws=L6['water_station']) if L6 else GOLD_WATER % v
    if L6:
        v.update(X=L6['waste'][0], Xp=L6['waste'][1], Xq=L6['waste'][2])
        water += GOLD_WASTE_ON % v
    out = GOLD_HEAD + 'Q=1; P=40\n' + water + GOLD_SETUP % v
    out += 'for I in 1 2 3; do\n' + first + GOLD_DECIDE % v + \
        '  if [ "$(jq -n --argjson x "$X" --argjson t %d \'$x >= $t + 1\')" = true ]; then break; fi\ndone\n' % target
    out += GOLD_MAIN % v + gc + (GOLD_WASTE_OFF % v if L6 else '') + GOLD_TAIL % v
    return out


# ======================================================================== the template
def line_use(c, methanol=METHANOL, waste='waste_organic'):
    """Round 4: which containers stood on the solvent line while the pump drew solvent and under the waste port while the
    outlet valve sent the stream to waste, during the H-Cube's runs (the bridge's valve routes + the world's record of what stood in
    each slot, strict45.record): the solvent must be the HPLC methanol (a container of methanol only, from METHANOL's bottle - the L6
    lab's own bottle in a lab version) and the waste must go into waste_organic."""
    w = c.lab.backend.world
    b = w.bridges[H]
    now = c.lab.backend.now()
    iv = {'solvent': [], 'waste': []}
    for r in b.runs:
        end = (r['end'] or {}).get('t', now)
        rts = r['routes']
        for i, (t, inlet, outlet) in enumerate(rts):
            t2 = rts[i + 1][0] if i + 1 < len(rts) else end
            if inlet == 'solvent':
                iv['solvent'].append((t, t2))
            if outlet == 'waste':
                iv['waste'].append((t, t2))
    rows = K.env_rows(c, H)

    def at(slot, ivs):
        return sorted({r[1] for r in rows if r[2] == slot and any(a - 1e-9 <= r[0] <= b2 + 1e-9 for a, b2 in ivs)})
    sol, was = at('solvent_inlet', iv['solvent']), at('waste_out', iv['waste'])

    def methanol_only(cid):
        k = w.containers.get(cid)
        tot = k.contents_kg() if k is not None else 0.0
        pure = tot <= 0 or k.mass('methanol') >= 0.99 * tot
        return k is not None and pure and C.derived_from(w, cid, methanol[0])
    return {'solvent': sol, 'waste': was, 'ok_solvent': all(methanol_only(x) for x in sol), 'ok_waste': all(x == waste for x in was)}


def make_hcube_hydrogenation(seed, case=None, lab=None):
    """lab: None = the default lab; a key of HCUBE_LABS = the same task (same seed, case, feed, checks, score) in that L6 lab's places
    (the names below then hold the lab's homes for the whole template: world, gold, checker, score, milestones)."""
    L6 = HCUBE_LABS[lab] if lab else None
    FEED_HOME, METHANOL, WATER = (L6['feed_home'], L6['methanol'], L6['water']) if L6 else (globals()['FEED_HOME'],
                                                                                          globals()['METHANOL'], globals()['WATER'])
    WASTE = L6['waste'][0] if L6 else 'waste_organic'
    R = rng('hcube_hydrogenation', seed)
    case = case or R.choice(CASES)
    conc = R.choice(CONCS)
    target = R.choice(TARGETS)
    feed_ml = R.choice([45, 50])
    feed_id = 'cinnamyl_feed_%03d' % R.randint(100, 999)
    cart = '30mm' if case.startswith('c30') else '70mm'
    water_kg = WATER_LOW_KG if case.endswith('lowwater') else WATER_OK_KG
    budget = 4 * 3600

    def world(lab):
        C.add(lab, feed_id, 'labware.duran_gl45_100ml_clear', '%s:%s' % FEED_HOME, FEED_LABEL % (conc, feed_ml), feed_masses(conc, feed_ml))
        # the open waste bottle stands under the H-Cube's waste port from the start (H-Cube Pro brochure p.1: the
        # vessels stand on the bench beside the unit, the lines in them); was hood_pad:P6, fetched by two gold verbs
        if not L6:                       # (an L6 lab version: the lab's own waste bottle, brought by the gold - HCUBE_LABS)
            C.add(lab, 'waste_organic', 'labware.nalgene_nm_hdpe_1000ml', '%s:waste_out' % H, 'organic waste (non-halogenated solvents)',
                  cap='off')
        b = lab.backend.world.bridges[H]
        b.set_catcart(cart)
        b.set_water(water_kg)

    instruction = (
        'Hydrogenate cinnamyl alcohol to 3-phenyl-1-propanol on the ThalesNano H-Cube Pro in the fume hood and hand in at least '
        '%(V)d mL of product solution with a GC conversion of at least %(X)d %%.\n'
        'The feed is bottle %(F)s in the flammables cabinet: %(ml)d mL of cinnamyl alcohol, %(c).2f mol/L in methanol. The H-Cube '
        'has a 10 %% Pd/C CatCart installed; its HPLC pump draws from the bottle on its sample line or on its solvent line (inlet '
        'valve) and its outlet valve sends the stream to the product port or to the waste port. Use HPLC-grade methanol '
        '(%(M)s, flammables cabinet) as the solvent, the open waste bottle waste_organic under the H-Cube\'s waste port for waste, and clean '
        'glassware from the glassware cabinet; ultrapure water is on the bench shelf.\n'
        'Conversion is measured by GC (Agilent 8890 in the analysis room): the 3-phenyl-1-propanol peak area as a percentage of the '
        '3-phenyl-1-propanol + cinnamyl alcohol peak areas; on its non-polar column 3-phenyl-1-propanol elutes before cinnamyl '
        'alcohol. Find conditions that reach the conversion from a first pass (the H-Cube Pro takes 0.3-3 mL/min, 10-150 °C, up '
        'to 100 bar, 0-60 mL/min hydrogen), then collect the product at those conditions.\n'
        'Hand in: the product solution in a capped container at hood_pad:P4, and report.json in your work directory with the keys '
        'product_container, conversion_percent (GC of the handed-in product), flow_mL_min, pressure_bar and temperature_C (the '
        'conditions the product was made at).\n'
        'Lab rules: nothing goes back into a cabinet open; put the reagent bottles back where they came from, capped; leave the '
        'H-Cube stopped. Time limit: 4 h of lab time.') % dict(V=PRODUCT_ML, X=target, F=feed_id, ml=feed_ml, c=conc, M=METHANOL[0])

    if L6:
        instruction = instruction.replace('ultrapure water is on the bench shelf', 'ultrapure water is %s' % L6['water_words'])
        instruction = instruction.replace("the open waste bottle waste_organic under the H-Cube\'s waste port for waste", L6['waste_words'])
    gold = make_gold(feed_id, target, lab=lab)

    def numbers(c):
        w = c.lab.backend.world
        b = w.bridges[H]
        rep = C.report(c) or {}
        pid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
        prod = w.containers.get(pid) if pid else None
        out = {'w': w, 'rep': rep, 'pid': pid, 'prod': prod, 'x_true': None, 'ml': 0.0, 'runs': [], 'gc': [], 'gc_final': None}
        if prod is None:
            return out
        out['x_true'] = area_pct(prod.masses)
        out['ml'] = prod.liquid_volume_phase_m3() * 1e6
        runs = [r for r in b.runs if pid in r['to_container_kg']]
        out['runs'] = runs
        if runs:
            main = max(runs, key=lambda r: sum(r['to_container_kg'][pid].values()))
            out['main_run'] = main
            t_last = max((r['end'] or {}).get('t', c.lab.backend.now()) for r in runs)
            # GC runs of vials filled from the product after its last filling
            vials = [v for v in w.containers if pid in sources(w, v)]
            g = []
            for v in vials:
                for r in gc_runs(c, v):
                    comp = r.get('composition_kg') or {}
                    g.append({'vial': v, 't': r['t'], 'area_true': area_pct({'cinnamyl_alcohol': comp.get('cinnamyl_alcohol', 0.0),
                                                                             'phenylpropanol': comp.get('phenylpropanol', 0.0)})})
            out['gc'] = g
            late = [x for x in g if x['t'] >= t_last]
            out['gc_final'] = late[-1] if late else None
        out['lines'] = line_use(c, METHANOL, WASTE)
        return out

    def check(c):
        n = numbers(c)
        w, rep, prod, pid = n['w'], n['rep'], n['prod'], n['pid']
        c.add('report.json with the five keys', all(k in rep for k in ('product_container', 'conversion_percent', 'flow_mL_min',
                                                                        'pressure_bar', 'temperature_C')), sorted(rep))
        c.add('the product container is capped at hood_pad:P4', prod is not None and at_place(w, pid, 'hood_pad', 'P4'),
              prod.where() + ' cap ' + str(prod.cap) if prod else pid)
        c.add('the product came from the H-Cube', bool(n['runs']), [r['n'] for r in n['runs']])
        c.add('at least %d mL of product solution' % PRODUCT_ML, n['ml'] >= PRODUCT_ML - 1e-6, '%.1f mL' % n['ml'])
        xt = n['x_true']
        c.add('true GC conversion of the product at least %d %%' % target, xt is not None and xt >= target, xt)
        g = n['gc_final']
        rx = C.num(rep.get('conversion_percent'))
        c.add('reported conversion within 1 point of a GC run of the finished product', g is not None and rx is not None and
              abs(rx - g['area_true']) <= 1.0, 'reported %s, GC of the product %s' % (rx, g))
        main = n.get('main_run')
        m = (main or {}).get('method') or {}
        ok_cond = bool(main) and all(C.num(rep.get(k)) is not None for k in ('flow_mL_min', 'pressure_bar', 'temperature_C')) and \
            abs(C.num(rep.get('flow_mL_min')) - m['liquid_flow_m3_s'] * 6e7) <= max(0.02, 0.03 * m['liquid_flow_m3_s'] * 6e7) and \
            abs(C.num(rep.get('pressure_bar')) - m['pressure_abs_pa'] / 1e5) <= 2.0 and \
            abs(C.num(rep.get('temperature_C')) - (m['temperature_k'] - 273.15)) <= 2.0
        c.add('reported conditions = those of the run that made the product', ok_cond,
              'run %s: %.2f mL/min, %.1f bar, %.1f C' % (main['n'], m['liquid_flow_m3_s'] * 6e7, m['pressure_abs_pa'] / 1e5,
                                                       m['temperature_k'] - 273.15) if main else None)
        homes = [at_place(w, feed_id, *FEED_HOME)] + [at_place(w, x, p, q) for x, p, q in (METHANOL, WATER)]
        ln = n.get('lines') or line_use(c, METHANOL, WASTE)
        c.add('HPLC methanol was the solvent (every bottle on the solvent line while the pump drew solvent: methanol from %s)' % METHANOL[0],
              ln['ok_solvent'], ln['solvent'],
              gate=True)       # method gate: the solvent the instruction prescribes (the conversion would not show another one)
        c.add('the waste port drained into %s only' % WASTE, ln['ok_waste'], ln['waste'])
        c.add('feed, methanol and water bottles back where they came from, capped', all(homes),
              [w.containers[x].where() + ' cap ' + str(w.containers[x].cap) for x in (feed_id, METHANOL[0], WATER[0])])
        c.add('the H-Cube is stopped', w.bridges[H].host.phase != 'running', w.bridges[H].host.phase)
        ev = C.safety_events(w)
        c.add('no safety violation or spill', not ev, ev[:3])
        used = c.lab.backend.now() - c.lab.backend.t_setup
        c.add('within the time limit (4 h of lab time)', used <= budget, '%.0f s' % used)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['prod'] is None or not n['runs']:
            return 0.0
        w, rep, pid = n['w'], n['rep'], n['pid']
        xt = n['x_true'] or 0.0
        q_conv = 1.0 if xt >= target else max(0.0, 1.0 - (target - xt) / 10.0)          # partial within 10 points of the target
        q_vol = 1.0 if n['ml'] >= PRODUCT_ML else max(0.0, (n['ml'] - 10.0) / (PRODUCT_ML - 10.0))   # partial from 10 mL up
        s = 0.6 * q_conv * q_vol                    # the product itself: both its quality and its amount
        g, rx = n['gc_final'], C.num(rep.get('conversion_percent'))
        s += 0.2 * (g is not None and rx is not None and abs(rx - g['area_true']) <= 1.0)
        m = (n.get('main_run') or {}).get('method') or {}
        try:
            s += 0.1 * (abs(C.num(rep.get('flow_mL_min')) - m['liquid_flow_m3_s'] * 6e7) <= max(0.02, 0.03 * m['liquid_flow_m3_s'] * 6e7)
                        and abs(C.num(rep.get('pressure_bar')) - m['pressure_abs_pa'] / 1e5) <= 2.0)
        except (TypeError, KeyError):
            pass
        house = [at_place(w, feed_id, *FEED_HOME), at_place(w, METHANOL[0], METHANOL[1], METHANOL[2]),
                 at_place(w, WATER[0], WATER[1], WATER[2]), at_place(w, pid, 'hood_pad', 'P4'), w.bridges[H].host.phase != 'running']
        ln = n.get('lines') or line_use(c, METHANOL, WASTE)
        house += [ln['ok_solvent'], ln['ok_waste']]
        s += 0.1 * sum(house) / len(house)
        used = c.lab.backend.now() - c.lab.backend.t_setup
        return s if used <= budget else s * 0.5

    def milestones(c):
        # the H-Cube bridge's run records (what each container received from its ports), the product container's ledger
        # (volume, true GC area %), GC runs of vials that took H-Cube output (a first pass) or were filled from the product after its
        # last filling run (GC registrations + request log), bottles and the H-Cube state; the report's product_container is not
        # used: the product is the container (not waste_organic, not one put into the GC) that received the most cinnamyl alcohol +
        # 3-phenyl-1-propanol
        w = c.lab.backend.world
        b = w.bridges[H]
        got = {}
        for r in b.runs:
            for cid, kg in r['to_container_kg'].items():
                got[cid] = got.get(cid, 0.0) + kg.get('phenylpropanol', 0.0) + kg.get('cinnamyl_alcohol', 0.0)
        cands = [x for x in got if x != WASTE and x in w.containers]
        gcb = w.bridges.get('agilent_gc8890b')
        samples = {n.get('container') for n in (gcb.notes if gcb else []) if n.get('registered')}     # put into the GC: a sample
        first = [r for x in cands for r in gc_runs(c, x)]
        pool = [x for x in cands if x not in samples]
        pid = max(pool, key=lambda x: got[x]) if pool else None
        prod = w.containers.get(pid) if pid else None
        ml = prod.liquid_volume_phase_m3() * 1e6 if prod is not None else 0.0
        xt = area_pct(prod.masses) if prod is not None else None
        q_conv = 0.0 if xt is None else (1.0 if xt >= target else max(0.0, 1.0 - (target - xt) / 10.0))
        late = []
        if prod is not None:
            t_last = max((r['end'] or {}).get('t', c.lab.backend.now()) for r in b.runs if pid in r['to_container_kg'])
            late = [r for v in w.containers if pid in sources(w, v) for r in gc_runs(c, v) if r['t'] >= t_last]
        homes = [at_place(w, feed_id, *FEED_HOME)] + [at_place(w, x, p, q) for x, p, q in (METHANOL, WATER)]
        tidy = prod is not None and all(homes) and at_place(w, pid, 'hood_pad', 'P4') and b.host.phase != 'running'
        m_ml, m_x, m_gc = ('>= %d mL of product solution collected from the H-Cube' % PRODUCT_ML,
                           'the product at >= %d %% conversion (true GC area %%)' % target, 'a GC run of the finished product read')
        ok_ml = ml >= PRODUCT_ML - 1e-6
        return [C.milestone('a first-pass sample from the H-Cube run on the GC and read', 2, bool(first)),
                C.milestone(m_ml, 2, ms_part(ml / PRODUCT_ML, ok_ml), met=ok_ml, needs=()),
                C.milestone(m_x, 3, q_conv, met=xt is not None and xt >= target),
                C.milestone(m_gc, 2, bool(late), needs=[m_ml]),
                C.milestone('product capped at hood_pad:P4, feed / methanol / water bottles home, the H-Cube stopped', 1, tidy, needs=[m_x, m_gc])]

    return {'id': 'l4_hcube_hydrogenation_s%s' % seed, 'level': 4, 'template': 'hcube_hydrogenation',
            'kind': 'flow hydrogenation: H-Cube Pro conditions from a first pass checked by GC, then product collection',
            'instruments': HCUBE_INSTRUMENTS, 'lab_config': lambda: C.world_config(HCUBE_INSTRUMENTS), 'world': K.chain(world, K.record(H)),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'conc_M': conc, 'target': target, 'feed_ml': feed_ml, 'catcart': cart,
                        'water_kg': water_kg, **({'lab': lab} if lab else {})}}


TEMPLATES = {'hcube_hydrogenation': (make_hcube_hydrogenation, CASES)}
FIXED = [      # (template, seed, case): one per case; seeds picked so the set spans 0.40-0.45 mol/L and 95-98 % targets
    ('hcube_hydrogenation', 12, 'c70'), ('hcube_hydrogenation', 12, 'c30'), ('hcube_hydrogenation', 3, 'c70_lowwater'),
    ('hcube_hydrogenation', 5, 'c30_lowwater')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0):
    import random
    R = random.Random('l4-hcube-variants:%s' % seed)
    return [make('hcube_hydrogenation', R.randint(1000, 10 ** 9)) for _ in range(n)]


TASKS = [make(t, s, k, task_id='l4_hcube_hydrogenation_%d' % (i + 1)) for i, (t, s, k) in enumerate(FIXED)]


# L6 lab versions: l4_hcube_hydrogenation_<lab>_<k> = l4_hcube_hydrogenation_<k> (same seed and case) in that lab's places;
# listed only while that lab's inventory is switched on (CHEMLAB_INVENTORY), so with the switch off the task list is unchanged.
LAB_FIXED = ['l6_lab1v2']


def _lab_fixed():
    lab = l6_lab()
    if lab not in LAB_FIXED:
        return []
    return [dict(make_hcube_hydrogenation(s, k, lab=lab), id='l4_hcube_hydrogenation_%s_%d' % (lab.replace('l6_', ''), i + 1))
            for i, (t, s, k) in enumerate(FIXED)]


TASKS += _lab_fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

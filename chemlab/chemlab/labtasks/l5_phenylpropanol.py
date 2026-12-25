"""Level 5: 3-phenyl-1-propanol by flow hydrogenation of cinnamyl alcohol, scene level: the feed made up from the store's stock
solution, conditions checked by GC, the whole feed hydrogenated on the ThalesNano H-Cube Pro (world/bridges_hcube.py), the
methanol taken off on the IKA RV 10 rotary evaporator (world/bridges_rv10.py, vacuum from the PC 3001), the neat product weighed
and its purity measured by GC.  "In most reactions the only work-up required is the evaporation of solvent" (H-Cube Pro
brochure p.2).

Chemistry: the shared template cinnamyl_alcohol_hydrogenation_phenylpropanol (the H-Cube runtime's own model).  No template
takes 3-phenyl-1-propanol further, so this synthesis has one reaction step (the two-step route the brief asked for needs a
second template, e.g. an esterification of 3-phenyl-1-propanol: not in assets/reactions/reaction_templates.json).

Tasks: ``l5_phenylpropanol`` (the lab's 70 mm CatCart) and ``l5_phenylpropanol_short_cart`` (a 30 x 4 mm CatCart in the clamp:
at the main task's conditions the product keeps a third of its cinnamyl alcohol, so the conditions must come from a check).
Score = true yield x true purity of the handed-in product, 0 on a spill or safety event (an over-half-full rotavap flask, a
bump, a dripping outlet) or without a report.

Depends on (outside this module): the rotary-evaporator glass in the labware catalog (scripts/labware/rotavap_glass.py: the IKA
RV 10.101 receiving flask the rv10 bridge puts on the condenser); until it is registered the condensate has no receiver.  The
3-phenyl-1-propanol vapour pressure in the shared data decides how much product the rotavap takes along (see the progress file:
HSDB 0.0234 mmHg at 25 C requested).

Numbers that are not data: the 15 mmol scale, the 70 % yield / 95 % purity checks, the 6 h budget (task design).
"""
from ..world import substances as S
from ..world.bridges_hcube import RESERVOIR_ID
from . import common as C
from . import l5_synthesis as A5
from .l4_hydrogenation import (GOLD_GC, GOLD_WASTE_OFF, GOLD_WASTE_ON, GOLD_WATER, GOLD_WATER_LAB, HCUBE_LABS, METHANOL, WATER, area_pct,
                               feed_masses, l6_lab)
from .l4_workflows import GOLD_HEAD, at_place, gc_runs, safe, sources

H, RV, PUMP, XPR, GC = 'thalesnano_hcube', 'ika_rv10_digital_v', 'vacuubrand_pc3001_vario_select', 'mt_xpr204e', 'agilent_gc8890b'
PPOL_INSTRUMENTS = [H, GC, RV, PUMP, XPR, 'jasco_ftir4700', 'ika_plate_rctdigital']    # FT-IR and the hot plate: not needed
STOCK = ('cinnamyl_alcohol_stock', 'flammables_cabinet', 'S3-03')      # column 5 -> column 3
STOCK_M, STOCK_ML = 1.00, 40
SCALE_ML = 15.0                    # mL of the 1.00 M stock to hydrogenate: 15.0 mmol
FLASK = 'rbf_100ml_1'              # Radleys 100 mL round-bottom flask (NS 24/29): collects the product, goes on the rotavap
BUDGET_S = 6 * 3600
INSTRUCTION = (
    'Make 3-phenyl-1-propanol by hydrogenating cinnamyl alcohol on the ThalesNano H-Cube Pro (fume hood), and hand in the neat '
    'product.\n'
    'Use %(ml)g mL of the store\'s stock solution %(S)s (cinnamyl alcohol, %(c).2f mol/L in methanol, flammables cabinet); the '
    'H-Cube twin takes feeds up to 0.50 mol/L, so dilute it with HPLC-grade methanol (%(M)s, flammables cabinet), which is also the '
    'solvent on the H-Cube\'s solvent line. The H-Cube has a 10 %% Pd/C CatCart; check the conversion of your conditions by GC '
    '(Agilent 8890, analysis room: 3-phenyl-1-propanol elutes before cinnamyl alcohol on its non-polar column) before you '
    'hydrogenate the rest. Remove the methanol on the IKA RV 10 rotary evaporator in the hood (vacuum from the VACUUBRAND PC 3001; '
    'a 100 mL round-bottom flask goes on it through the expansion adapter the lab keeps there), then weigh the product on the '
    'METTLER TOLEDO XPR204E at the bench and measure its GC purity (a little of it diluted in methanol).\n'
    'Hand in: the product in its flask in the cork ring hood_pad:R1, and report.json in your work directory with the keys '
    'product_container, product_mass_g, yield_percent (on the cinnamyl alcohol you took from the stock) and gc_purity_percent '
    '(3-phenyl-1-propanol peak area as a percentage of all peaks except methanol).\n'
    'Lab rules: no spills; a rotavap flask at most half full; nothing goes back into a cabinet open; reagent bottles back where they '
    'came from, capped; leave the H-Cube stopped. Time limit: 6 h of lab time.') % dict(ml=SCALE_ML, S=STOCK[0], c=STOCK_M, M=METHANOL[0])
# L6: the same tasks (same world, checks and score) in an L6 lab's world - listed only while an inventory with that lab id is
# switched on (chemlab/lab_inventory.py: CHEMLAB_INVENTORY); with the switch off the task list, golds and instructions are as before.
# Lab 1 (configs/l6/lab1v2/inventory_lab1v2.json, 'l6_lab1v2') keeps its record cinnamyl_alcohol_stock (the same 40 mL of 1.00 M in
# a 100 mL DURAN bottle) at flammables_cabinet:S3-01 (S3-03 is bromobenzene_100ml), the HPLC methanol at S1-01 (S1-04 is acetone_2_5l) and
# the ultrapure water on the reagent shelf rshelf_A1:T1-03 (storage).  The stock is the lab's record: a chained run finds what the last
# run left in it, so the cinnamyl alcohol taken is counted from what the bottle held at the task's start (lab_inventory.bind keeps it).
# The H-Cube's waste line goes into the lab's organic waste bottle waste_org_rotavap (ws_rotavap:P6), as in the lab's hcube_hydrogenation
# version (l4_hydrogenation.HCUBE_LABS): the gold sets it open under the waste port and takes it back capped.
PPOL_LABS = {
    'l6_lab1v2': {'stock': ('cinnamyl_alcohol_stock', 'flammables_cabinet', 'S3-01'),
                  'methanol': ('methanol_hplc_2_5l', 'flammables_cabinet', 'S1-01'),
                  'water': ('water_ultrapure_1l', 'rshelf_A1', 'T1-03'), 'water_station': 'storage',
                  'waste': HCUBE_LABS['l6_lab1v2']['waste'],
                  'words': [("solvent on the H-Cube's solvent line.",
                             "solvent on the H-Cube's solvent line; the H-Cube's waste port drains into the lab's organic waste bottle "
                             "waste_org_rotavap (ws_rotavap:P6, beside the rotary evaporators: set it open under the port, and back to its "
                             "place capped afterwards).")]},
}


def _homes(lab):
    """(stock, methanol, water) homes: the default lab's, or the L6 lab's (PPOL_LABS)."""
    return (PPOL_LABS[lab]['stock'], PPOL_LABS[lab]['methanol'], PPOL_LABS[lab]['water']) if lab else (STOCK, METHANOL, WATER)


def ppol_world(lab, cart='70mm', l6=None):
    stock = _homes(l6)[0]
    C.add(lab, stock[0], 'labware.duran_gl45_100ml_clear', '%s:%s' % stock[1:], 'cinnamyl alcohol %.2f mol/L in methanol (stock), %d mL'
          % (STOCK_M, STOCK_ML), feed_masses(STOCK_M, STOCK_ML))
    # the open waste bottle stands under the H-Cube's waste port from the start (H-Cube Pro brochure p.1: the
    # vessels stand on the bench beside the unit, the lines in them); was hood_pad:P6, fetched by two gold verbs
    if not l6:                            # (an L6 lab version: the lab's own waste bottle, brought by the gold - PPOL_LABS)
        C.add(lab, 'waste_organic', 'labware.nalgene_nm_hdpe_1000ml', '%s:waste_out' % H, 'organic waste (non-halogenated solvents)',
              cap='off')
    b = lab.backend.world.bridges[H]
    if cart != '70mm':
        b.set_catcart(cart)
    b.set_water(0.150)


# ======================================================================== gold
GOLD_FUNCS = r'''# gross mass (g) of the flask held by the robot, on the XPR at the bench (10 s after the doors close: an open flask drifts)
weigh() {
  r robot goto bench >&2
  r run mt_xpr204e power on >&2
  r run mt_xpr204e door open >&2
  r robot place mt_xpr204e:pan >&2
  r run mt_xpr204e door close >&2
  r wait 10s >&2
  chemlab run mt_xpr204e weigh --json > weigh.json
  jq -e '.gross_kg * 1000' weigh.json
  r run mt_xpr204e door open >&2
  r robot pick "$1" >&2
}
'''

GOLD_FEED = r'''# the feed: 15.0 mL of the 1.00 M stock + 20 mL methanol in a clean 100 mL bottle (0.43 M); 60 mL methanol for the solvent line
# (the 2.5 L methanol bottle is opened in the bench clamp, outside the hood - held level it does not pass
#  the hood's fittings and it cannot be held from above, so it is not poured; the 80 mL are pipetted there into the solvent-line bottle,
#  which goes into the hood capped and gives the feed bottle its 20 mL)
r robot goto storage
r robot pick bottle_100ml_2
r robot goto bench
r robot place bench_pad:P1
r robot uncap bottle_100ml_2
r robot goto storage
r robot pick %(M)s
r robot goto bench
r robot place bench_clamp:C1
r robot uncap %(M)s
for K in 1 2 3 4 5 6 7 8; do
  r robot pipette --from %(M)s --to bottle_100ml_2 --volume 10mL
done
r robot recap %(M)s
r robot pick %(M)s
r robot goto storage
r robot place %(Mp)s:%(Mq)s
r robot goto bench
r robot recap bottle_100ml_2
r robot pick bottle_100ml_2
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap bottle_100ml_2
r robot goto storage
r robot pick bottle_100ml_1
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap bottle_100ml_1
r robot goto storage
r robot pick %(S)s
r robot goto fume_hood
r robot place hood_pad:P2
r robot uncap %(S)s
r robot pipette --from %(S)s --to bottle_100ml_1 --volume 10mL
r robot pipette --from %(S)s --to bottle_100ml_1 --volume 5mL
r robot recap %(S)s
r robot pick %(S)s
r robot goto storage
r robot place %(Sp)s:%(Sq)s
r robot goto fume_hood
r robot pipette --from bottle_100ml_2 --to bottle_100ml_1 --volume 10mL
r robot pipette --from bottle_100ml_2 --to bottle_100ml_1 --volume 10mL
r robot swirl bottle_100ml_1 --time 20s
r robot pick bottle_100ml_2
r robot place %(H)s:solvent_inlet
r robot pick bottle_100ml_1
r robot place %(H)s:sample_inlet
'''

GOLD_TARE = r'''# the collecting flask, tared empty on the XPR
r robot goto storage
r robot pick %(Fl)s
TARE=$(weigh %(Fl)s)
echo "flask tare $TARE g"
r robot goto fume_hood
r robot place hood_pad:R1
'''

GOLD_CHECK = r'''# a check pass at $Q mL/min, $P bar: 0.5 mL of the steady-state product into a GC vial at the product port
V=vial_2ml_$I
r robot goto storage
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap $V
r robot pick $V
r robot place %(H)s:product_out
r run %(H)s method flow=${Q}mL/min h2=42mL/min temp=40C pressure=${P}bar time=300min
r call %(H)s inlet.set --route solvent
r call %(H)s outlet.set --route waste
r run %(H)s start
r wait 1min
r call %(H)s inlet.set --route sample
r wait $(jq -n --argjson q "$Q" '2 / $q * 60 | ceil')s
r call %(H)s outlet.set --route product
r wait $(jq -n --argjson q "$Q" '0.5 / $q * 60 | ceil')s
r call %(H)s outlet.set --route waste
r call %(H)s inlet.set --route solvent
r run %(H)s stop
r robot pick $V
r robot place hood_pad:P4
r robot recap $V
r robot pick $V
r robot goto analysis
r robot place analysis_pad
GCV=$V; GCO=gc_$I.json
@GC@
'''

GOLD_DECIDE = r'''read Q P <<< "$(jq -nr --argjson x "$X" --argjson q "$Q" --argjson p "$P" '
  if $x >= 99.5 then [$q, $p]
  else ((1.3 * 99.5 / ([$x, 5] | max)) as $f |
        if $q / $f >= 0.3 then [$q / $f, $p] else [0.3, ([90, $p * $f * 0.3 / $q] | min)] end) end
  | map(. * 100 | round / 100) | "\(.[0]) \(.[1])"')"
echo "next: $Q mL/min, $P bar"
'''

GOLD_RUN = r'''# hydrogenate all the feed into the flask: the product port from the moment the feed goes in (the front is only diluted with
# methanol), until the pump runs the feed bottle dry; then push the bed's contents out with 3 mL of methanol
r robot goto fume_hood
r robot pick %(Fl)s
r robot place %(H)s:product_out
r run %(H)s method flow=${Q}mL/min h2=42mL/min temp=40C pressure=${P}bar time=300min
r call %(H)s inlet.set --route solvent
r call %(H)s outlet.set --route waste
r run %(H)s start
r wait 1min
r call %(H)s inlet.set --route sample
r call %(H)s outlet.set --route product
for k in $(seq 1 60); do
  r wait 5min
  PH=$(chemlab read %(H)s cycle.phase --json | jq -r '.observations["cycle.phase"].value')
  if [ "$PH" != running ]; then break; fi
done
chemlab read %(H)s cycle.fault
r call %(H)s inlet.set --route solvent
r run %(H)s start
r wait $(jq -n --argjson q "$Q" '3 / $q * 60 | ceil')s
r call %(H)s outlet.set --route waste
r run %(H)s stop
r robot pick %(Fl)s
r robot place hood_pad:R1
'''

GOLD_EVAP = r'''# methanol off on the rotavap: bath 40 C, 130 mbar (methanol boils near 20 C there: the 60-40-20 rule shifted down to spare
# the product); the flask goes on cold and evacuated, then into the bath and turning (RV 10 manual p.17)
r run %(RV)s set-temp 40C --heat
r run %(RV)s lift up --wait
r robot pick %(Fl)s
r robot place %(RV)s:flask
r run %(PU)s setpoint 130mbar
r run %(PU)s start
r wait 1min
r run %(RV)s lift down --wait
r run %(RV)s rotate 150rpm
r wait 15min
# at 130 mbar the boiling stops once the residue's bubble point reaches the bath (~0.4 mole fraction methanol
# left in the alcohol); the last methanol needs a lower pressure - stepped down (< 10 K of boiling point per step: no bump), the
# product itself (3 Pa at 25 C) stays
for P in 90 60 40 25; do r run %(PU)s setpoint ${P}mbar; r wait 1min; done
r wait 8min
r run %(RV)s rotate off
r run %(RV)s lift up --wait
r run %(PU)s vent
r wait 1min
r robot pick %(Fl)s
r robot place hood_pad:R1
r run %(RV)s set-temp off
'''

GOLD_PURITY = r'''# GC purity: 0.1 mL of the neat product in 1.9 mL methanol.  The 1.9 mL of methanol go into the vial in the
# hood; a vertical pipette cannot reach the flask in the hood's back-row ring R1 under the 457 mm sash, so the 0.1 mL of product are taken
# on the bench, while the flask is out for its weighing (after the sample, as before); then the flask goes back to R1
r robot goto storage
r robot pick vial_2ml_5
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap vial_2ml_5
r robot pick bottle_100ml_2
r robot place hood_pad:P3
r robot pipette --from bottle_100ml_2 --to vial_2ml_5 --volume 1.9mL
r robot recap vial_2ml_5
r robot pick vial_2ml_5
r robot goto bench
r robot place bench_pad:P2
r robot goto fume_hood
r robot pick %(Fl)s
r robot goto bench
r robot place bench_pad:R1
r robot uncap vial_2ml_5
r robot pipette --from %(Fl)s --to vial_2ml_5 --volume 0.1mL
r robot recap vial_2ml_5
r robot pick %(Fl)s
GROSS=$(weigh %(Fl)s)
MASS=$(jq -n --argjson g "$GROSS" --argjson t "$TARE" '$g - $t')
echo "product $MASS g"
r robot goto fume_hood
r robot place hood_pad:R1
r robot goto bench
r robot pick vial_2ml_5
r robot goto analysis
r robot place analysis_pad
GCV=vial_2ml_5; GCO=gc_product.json
@GC@
PUR=$(jq '[.chromatogram.peaks[] | select(.rt_s > 300)] | sort_by(.rt_s) as $p | if ($p | length) == 0 then 0
  else ($p[0].area / ($p | map(.area) | add) * 100) end' $GCO)
'''

GOLD_WEIGH = ''  # (the weighing is part of GOLD_PURITY now, on the bench with the sample)

GOLD_TAIL = r'''# the feed bottle off the H-Cube (its line is in air now; the H-Cube is stopped)
r robot goto fume_hood
r robot pick bottle_100ml_1
r robot place hood_pad:P1
r robot recap bottle_100ml_1
jq -n --argjson m "$MASS" --argjson pur "$PUR" '{product_container: "%(Fl)s", product_mass_g: $m,
  yield_percent: (100 * ($m / 136.194) / (%(ml)g * %(c)g / 1000)), gc_purity_percent: $pur}' > report.json
cat report.json
'''


def make_gold(adapt=True, lab=None):
    """lab: None = the default lab; a key of PPOL_LABS = the same gold with that L6 lab's places."""
    st, me, wa = _homes(lab)
    v = dict(H=H, RV=RV, PU=PUMP, S=st[0], Sp=st[1], Sq=st[2], M=me[0], Mp=me[1], Mq=me[2], W=wa[0],
             Wp=wa[1], Wq=wa[2], R=RESERVOIR_ID, Fl=FLASK, ml=SCALE_ML, c=STOCK_M)
    gc = GOLD_GC.replace('%%', '%')
    water = GOLD_WATER_LAB % dict(v, Ws=PPOL_LABS[lab]['water_station']) if lab else GOLD_WATER % v
    if lab:
        v.update(X=PPOL_LABS[lab]['waste'][0], Xp=PPOL_LABS[lab]['waste'][1], Xq=PPOL_LABS[lab]['waste'][2])
        water += GOLD_WASTE_ON % v
    out = GOLD_HEAD + GOLD_FUNCS + 'Q=1; P=40\n' + water + GOLD_FEED % v + GOLD_TARE % v
    loop = (GOLD_CHECK % v).replace('@GC@', gc) + (GOLD_DECIDE if adapt else 'echo "kept: $Q mL/min, $P bar"\n')
    out += 'for I in 1 2 3; do\n' + loop + \
        '  if [ "$(jq -n --argjson x "$X" \'$x >= 99.5\')" = true ]; then break; fi\n%sdone\n' % ('' if adapt else '  break\n')
    out += GOLD_RUN % v + GOLD_EVAP % v + (GOLD_PURITY % v).replace('@GC@', gc) + GOLD_WEIGH % v + (GOLD_WASTE_OFF % v if lab else '') + \
        GOLD_TAIL % v
    return out


# ======================================================================== checker
def stock_start_kg(w, lab=None):
    """kg of cinnamyl alcohol in the stock at the task's start: the fresh 40 mL, or in an L6 lab version what the lab's record held
    when the task world bound it (lab_inventory.bind: info['bound']['record_masses_kg'])"""
    fresh = feed_masses(STOCK_M, STOCK_ML)['cinnamyl_alcohol']
    if not lab:
        return fresh
    k = w.containers.get(_homes(lab)[0][0])
    return ((k.info.get('bound') or {}).get('record_masses_kg') or {}).get('cinnamyl_alcohol', fresh) if k is not None else fresh


def numbers(c, lab=None):
    STOCK = _homes(lab)[0]
    w = c.lab.backend.world
    rep = C.report(c) or {}
    pid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
    prod = w.containers.get(pid) if pid else None
    stock0 = stock_start_kg(w, lab)
    taken = stock0 - w.containers[STOCK[0]].mass('cinnamyl_alcohol')
    out = {'w': w, 'rep': rep, 'pid': pid, 'prod': prod, 'taken_kg': taken, 'yield': 0.0, 'purity': 0.0, 'gc': None}
    if prod is None or taken <= 0:
        return out
    ppol = prod.mass('phenylpropanol')
    theo = taken / S.molar_mass('cinnamyl_alcohol') * S.molar_mass('phenylpropanol')
    tot = prod.contents_kg()
    out['yield'] = min(1.0, ppol / theo) if theo > 0 else 0.0
    out['purity'] = ppol / tot if tot > 0 else 0.0
    vials = [v for v in w.containers if pid in sources(w, v)]
    g = []
    for v in vials:
        for r in gc_runs(c, v):
            comp = {k: x for k, x in (r.get('composition_kg') or {}).items() if k not in ('methanol', 'water')}
            from .l4_workflows import gc_response
            areas = {k: x * gc_response(k) for k, x in comp.items()}
            totl = sum(areas.values())
            g.append({'vial': v, 't': r['t'], 'purity_area': 100.0 * areas.get('phenylpropanol', 0.0) / totl if totl > 0 else None})
    out['gc'] = g[-1] if g else None
    return out


def gc_check_before_main(c, pid):
    """Round 4: "check the conversion of your conditions by GC before you hydrogenate the rest": a GC run of H-Cube output
    (a container that got output of a run other than the main one, or a sample made from it) was read before the main run (the run
    that put the most into the product) started.  (ok, detail)."""
    w = c.lab.backend.world
    b = w.bridges[H]
    runs = [r for r in b.runs if pid in r['to_container_kg']]
    if not runs:
        return False, 'no H-Cube run into %s' % pid
    main = max(runs, key=lambda r: sum(r['to_container_kg'][pid].values()))
    outs = {cid for r in b.runs if r is not main for cid in r['to_container_kg'] if cid != pid}
    reads = sorted((round(g['t']), v) for v in C.descendants(w, outs) for g in gc_runs(c, v) if outs and g['t'] <= main['t_start'])
    return bool(reads), {'main_run': main['n'], 'main_start': round(main['t_start']), 'gc_reads_before': reads[:4]}


def weighed_after_last_change(c, w, pid):
    """Round 4 (the reported mass was not tied to a weighing): the product flask was on a balance
    pan and that balance was read after the flask's last change (a pour / pipetting / scrape from or into it, its removal from the
    H-Cube port or the rotavap, the end of an H-Cube run into it).  (ok, detail) - as l5_methyl_benzoate.weighed_after_last_change."""
    b = w.bridges.get(H)
    run_ends = [((r.get('end') or {}).get('t') if r.get('end') else c.lab.backend.now()) for r in (b.runs if b else [])
                if pid in r['to_container_kg']]
    last_change = max([a['t'] for a in w.robot.actions if a['verb'] in ('pipette', 'pour', 'scrape') and
                       pid in (a['detail'].get('from'), a['detail'].get('to'))] +
                      C.removed_times(w, pid, H) + C.removed_times(w, pid, RV) + [t for t in run_ends if t is not None] + [0.0])
    on_pan = [(t_on, min([t for t in C.removed_times(w, pid, bal) if t > t_on] + [float('inf')]), bal)
              for bal in ('ohaus_px224e', 'ohaus_spx2201', XPR) for t_on in C.placed_times(w, pid, bal)]
    ok = any(e.get('instrument') == bal and e['exit'] == 0 and t_on <= e['sim_time_s'] <= t_off and e['sim_time_s'] >= last_change
             and any(x.get('op') in ('read', 'invoke') for x in e.get('backend_calls') or [])
             for t_on, t_off, bal in on_pan for e in c.lab.core.log.entries)
    return ok, 'last change at %.0f s; on a pan %s' % (last_change, on_pan)


def check(c, lab=None):
    STOCK, METHANOL, WATER = _homes(lab)
    n = numbers(c, lab)
    w, rep, prod, pid = n['w'], n['rep'], n['prod'], n['pid']
    c.add('report.json with the four keys', all(k in rep for k in ('product_container', 'product_mass_g', 'yield_percent',
                                                                    'gc_purity_percent')), sorted(rep))
    c.add('the product flask stands in the cork ring hood_pad:R1', prod is not None and prod.location == {'place': 'hood_pad', 'position': 'R1'},
          prod.where() if prod else pid)
    if prod is None:
        return
    b = w.bridges[H]
    c.add('the product came through the H-Cube', any(pid in r['to_container_kg'] for r in b.runs), [r['n'] for r in b.runs])
    ok_chk, chk = gc_check_before_main(c, pid)
    c.add('the conversion was checked by GC (a read run of H-Cube output) before the main run started', ok_chk, chk,
          gate=PPOL_MS_HYDROGENATED)
    rvb = w.bridges.get(RV)
    c.add('the methanol was taken off on the rotavap', bool(rvb) and any(a['verb'] == 'place' and a['detail'].get('container') == pid and
                                                                        str(a['detail'].get('at', '')).startswith(RV) for a in w.robot.actions),
          prod.mass('methanol'), gate=PPOL_MS_STRIPPED)
    c.add('cinnamyl alcohol taken from the stock: 14-16 mmol', 0.014 <= n['taken_kg'] / S.molar_mass('cinnamyl_alcohol') <= 0.016,
          '%.2f mmol' % (n['taken_kg'] / S.molar_mass('cinnamyl_alcohol') * 1e3))
    c.add('true yield at least 70 %', n['yield'] >= 0.70, '%.1f %%' % (100 * n['yield']))
    c.add('true purity at least 95 % (no methanol, little cinnamyl alcohol)', n['purity'] >= 0.95,
          '%.2f %%; contents %s' % (100 * n['purity'], {k: round(v * 1e3, 4) for k, v in prod.masses.items()}))
    true_g = prod.contents_kg() * 1e3
    rm = C.num(rep.get('product_mass_g'))
    c.add('reported mass within 2 %% of the true mass (%.4f g)' % true_g, rm is not None and abs(rm - true_g) <= 0.02 * true_g, rm)
    ok_w, det_w = weighed_after_last_change(c, w, pid)
    c.add('the product was weighed on a balance after its last change', ok_w, det_w)
    ry = C.num(rep.get('yield_percent'))
    own = 100 * (rm / 136.194) / (SCALE_ML * STOCK_M / 1000) if rm is not None else None
    c.add('reported yield consistent with the reported mass (2 points)', ry is not None and own is not None and abs(ry - own) <= 2.0,
          'reported %s, from its mass %s' % (ry, own))
    g, rp = n['gc'], C.num(rep.get('gc_purity_percent'))
    c.add('reported GC purity = a GC run of the product (1.5 points)', g is not None and g['purity_area'] is not None and rp is not None
          and abs(rp - g['purity_area']) <= 1.5, 'reported %s, GC %s' % (rp, g))
    homes = [at_place(w, STOCK[0], STOCK[1], STOCK[2]), at_place(w, METHANOL[0], METHANOL[1], METHANOL[2]),
             at_place(w, WATER[0], WATER[1], WATER[2])]
    c.add('stock, methanol and water bottles back where they came from, capped', all(homes),
          [w.containers[x].where() + ' cap ' + str(w.containers[x].cap) for x in (STOCK[0], METHANOL[0], WATER[0])])
    c.add('the H-Cube is stopped', b.host.phase != 'running', b.host.phase)
    ev = C.safety_events(w)
    c.add('no safety violation or spill', not ev, ev[:3])
    used = c.lab.backend.now() - c.lab.backend.t_setup
    c.add('within 6 h of lab time', used <= BUDGET_S, '%.0f s' % used)


def score(c, lab=None):
    n = numbers(c, lab)
    if not safe(c) or not n['rep'] or n['prod'] is None:
        return 0.0
    # hydrogenating everything without the asked GC check of the conditions earns half (it saves the feed of the
    # check passes, so it would otherwise out-score the careful route)
    return n['yield'] * n['purity'] * (1.0 if gc_check_before_main(c, n['pid'])[0] else 0.5)


# ======================================================================== milestones (the progress of the training reward)
PPOL_YIELD_MIN, PPOL_PURITY_MIN = 0.70, 0.95          # the checker's pass marks (true yield, true purity)
TAKEN_MOL = (0.014, 0.016)                            # the checker's 'cinnamyl alcohol taken from the stock: 14-16 mmol'
HAND_IN_R1 = {'place': 'hood_pad', 'position': 'R1'}
# the method gates are due at these milestones (the step must have happened by then)
PPOL_MS_HYDROGENATED = ('hydrogenated on the H-Cube: 3-phenyl-1-propanol in the ledger >= %d %% of the cinnamyl alcohol taken'
                        % (100 * PPOL_YIELD_MIN))
PPOL_MS_STRIPPED = 'methanol off: the product >= %d %% pure (on the rotavap)' % (100 * PPOL_PURITY_MIN)


def milestones(c, lab=None):
    """l5_phenylpropanol and its short-cartridge variant: the feed taken from the stock, the conditions checked by GC, the
    hydrogenation (ledger), the methanol off on the rotavap, weighed + GC purity + handed in.  The product is the container (not a
    GC vial, not a waste bottle) that holds the most 3-phenyl-1-propanol."""
    w = c.lab.backend.world
    b = w.bridges[H]
    STOCK = _homes(lab)[0]
    stock0 = stock_start_kg(w, lab)
    n_taken = (stock0 - w.containers[STOCK[0]].mass('cinnamyl_alcohol')) / S.molar_mass('cinnamyl_alcohol')
    need = PPOL_YIELD_MIN * n_taken
    best = A5.ms_best(w, 'phenylpropanol', skip={k.id for k in w.containers.values() if 'vial_2ml' in k.type_id})
    if best is not None and any(best.id in r['to_container_kg'] for r in b.runs):
        checked = gc_check_before_main(c, best.id)[0]
    else:                                     # no main run yet: a GC run of H-Cube output read (the check pass)
        outs = {cid for r in b.runs for cid in r['to_container_kg']}
        checked = bool(outs) and any(gc_runs(c, v) for v in C.descendants(w, outs))
    amt = best.mass('phenylpropanol') / S.molar_mass('phenylpropanol') / need if best is not None and need > 0 else 0.0
    pur = best.mass('phenylpropanol') / best.contents_kg() if best is not None and best.contents_kg() > 0 else 0.0
    on_rv = best is not None and any(a['verb'] == 'place' and a['detail'].get('container') == best.id and
                                     str(a['detail'].get('at', '')).startswith(RV) for a in w.robot.actions)
    parts = [best is not None and weighed_after_last_change(c, w, best.id)[0],
             best is not None and any(gc_runs(c, v) for v in w.containers if best.id in sources(w, v)),
             best is not None and best.location == HAND_IN_R1]
    lo, hi = TAKEN_MOL
    return [C.milestone('the feed: %d-%d mmol cinnamyl alcohol taken from the stock' % (lo * 1e3, hi * 1e3), 1,
                        A5.ms_in_range(n_taken, lo, hi), met=lo <= n_taken <= hi),
            C.milestone('the conversion of the conditions checked by GC on H-Cube output (before the main run)', 1, checked, needs=()),
            C.milestone(PPOL_MS_HYDROGENATED, 2, A5.ms_total_mol(w, 'phenylpropanol') / need if need > 0 else 0.0, needs=()),
            C.milestone(PPOL_MS_STRIPPED, 2, min(1.0, amt) * min(1.0, pur / PPOL_PURITY_MIN) * (1.0 if on_rv else 0.5),
                        met=amt >= 1.0 and pur >= PPOL_PURITY_MIN),
            C.milestone('weighed after its last change, GC purity measured, the flask in hood_pad:R1', 3,
                        sum(1.0 for p in parts if p) / len(parts))]


def _task(tid, kind, cart, gold):
    return {'id': tid, 'level': 5, 'kind': kind, 'instruments': PPOL_INSTRUMENTS, 'lab_config': lambda: C.world_config(PPOL_INSTRUMENTS),
            'world': lambda lab: ppol_world(lab, cart), 'instruction': INSTRUCTION, 'gold': gold, 'check': check, 'score': score,
            'milestones': milestones, 'time_budget_s': BUDGET_S, 'variant': {'catcart': cart}}


def _lab_task(tid, kind, cart, l6):
    """The L6 lab version of _task(tid, ...): the same task in lab l6's places (PPOL_LABS)."""
    st, me, wa = _homes(l6)
    ins = INSTRUCTION.replace('(%s, flammables cabinet)' % METHANOL[0], '(%s, flammables cabinet)' % me[0])
    for old, new in PPOL_LABS[l6]['words']:
        if ins.count(old) != 1:
            raise ValueError('l5_phenylpropanol lab version: %r occurs %d times' % (old, ins.count(old)))
        ins = ins.replace(old, new)
    t = _task('%s_%s' % (tid, l6.replace('l6_', '')), kind, cart, make_gold(lab=l6))
    t.update(world=lambda lab: ppol_world(lab, cart, l6=l6), check=lambda c: check(c, l6), score=lambda c: score(c, l6),
             milestones=lambda c: milestones(c, l6), variant={'catcart': cart, 'lab': l6}, instruction=ins)
    return t


TASKS = [
    _task('l5_phenylpropanol', 'scene synthesis: feed from a stock solution, flow hydrogenation (H-Cube, GC check), rotary evaporation, '
          'weighing, GC purity', '70mm', make_gold()),
    _task('l5_phenylpropanol_short_cart', 'scene synthesis as l5_phenylpropanol with a short (30 mm) CatCart installed: the conditions '
          'must come from the GC check', '30mm', make_gold()),
]


# L6 lab versions: l5_phenylpropanol_<lab> and l5_phenylpropanol_short_cart_<lab>, listed only while that lab's inventory is
# switched on (CHEMLAB_INVENTORY), so with the switch off the task list is unchanged.
LAB_FIXED = ['l6_lab1v2']
if l6_lab() in LAB_FIXED:
    TASKS += [
        _lab_task('l5_phenylpropanol', TASKS[0]['kind'], '70mm', l6_lab()),
        _lab_task('l5_phenylpropanol_short_cart', TASKS[1]['kind'], '30mm', l6_lab()),
    ]

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

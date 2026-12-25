"""Level 6 tasks of lab 3 (materials & electrochemistry).

* ``l6_lab3_calcination`` (P5 / L3-01): CaCO3 -> CaO in the Nabertherm L 9 - crucibles to constant mass, mass loss, XRD identity
  (MiniFlex), BET (Autosorb 6100) with the certified alumina reference, product capped in desiccator_a2, solid waste logged.
* ``l6_lab3_cuo_reduction`` (P6 / L3-02): CuO -> Cu in the Carbolite TF1 - argon purge, forming gas (lab record cyl_h2n2_1, Airgas
  X02NI95B200H998) through the Alicat, 350 C, cool under argon, mass loss, XRD, copper into the heavy-metal solid waste.

Lab 3 records only (inventory_lab3.json + its ledger sidecar); the golds open / shut the storage doors themselves (gold_doors 'own').
What was simplified is in each task's ``l6['deviations']``."""
from . import common as C
from .l4_workflows import GOLD_HEAD
from .l4_solid import GOLD_PHASE_MATCH, gold_xrd

LAB = 'l6_lab3'
XPR, L9, XRD, ASORB = 'mt_xpr204e', 'nabertherm_l9', 'rigaku_miniflex600_external_cooling', 'antonpaar_autosorb6100'
TF1, MFC = 'carbolite_tf1_12_60_300', 'alicat_mc_1slpm_rev6'

GOLD_FUNCS = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# the held container onto the XPR204E (robot at the bench): prints its gross mass in g, holds it again afterwards
weigh() {
  rq run mt_xpr204e door open
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close
  chemlab run mt_xpr204e weigh --stable --json > w.json
  jq '.gross_kg * 1000' w.json
  rq run mt_xpr204e door open
  rq robot pick "$1"
  rq run mt_xpr204e door close
}
job() { chemlab "$@" --json | jq -r .job; }
'''


def calibrate_autosorb(lab):
    """The operator's start-of-day calibration of the Autosorb's three analysis stations (pressure transducers, free space), as in
    l4_size.size_bet: the lab's state when the day starts, not a task step."""
    from ..compile.tasks import particle_surface_world as PW
    from .l4_size import clock_reset
    b = lab.backend
    for st in (0, 1, 2):
        PW.ev(b, ASORB, 'pressure.calibrate', dict(PW.ex(b, ASORB, 'pressure.calibrate'), station=st))
        PW.ev(b, ASORB, 'volume.calibrate', dict(PW.ex(b, ASORB, 'volume.calibrate'), station=st))
    clock_reset(lab)


def p5_world(lab):
    calibrate_autosorb(lab)


def p5_gold():
    gold = GOLD_HEAD + GOLD_FUNCS + GOLD_PHASE_MATCH + r'''r run mt_xpr204e power on
# 1. crucibles to constant mass: fired empty at 950 C, cooled in the desiccator, weighed; twice
r robot goto analysis
r run nabertherm_l9 door open
r robot pick crucible_1
r robot place nabertherm_l9:hearth_1
r robot pick crucible_2
r robot place nabertherm_l9:hearth_3
r run nabertherm_l9 door close
r run nabertherm_l9 set-temp 950C
r run nabertherm_l9 wait-temp --max 3h
r wait 30min
r run nabertherm_l9 set-temp 25C
r run nabertherm_l9 door open
r run nabertherm_l9 wait-temp --to 150C --max 6h
r robot pick crucible_1
r robot goto storage
r robot place desiccator_a2:P1-01
r robot goto analysis
r robot pick crucible_2
r robot goto storage
r robot place desiccator_a2:P1-02
r wait 30min
r robot pick crucible_1
r robot goto bench
A1=$(weigh crucible_1)
r robot place bench_pad:P3
r robot goto storage
r robot pick crucible_2
r robot goto bench
B1=$(weigh crucible_2)
r robot place bench_pad:P4
echo "crucibles after firing 1: $A1 $B1"
# 2. second firing of the empty crucibles; meanwhile the BET reference check on the Autosorb (station 1)
r robot pick crucible_1
r robot goto analysis
r robot place nabertherm_l9:hearth_1
r robot goto bench
r robot pick crucible_2
r robot goto analysis
r robot place nabertherm_l9:hearth_3
r run nabertherm_l9 door close
r run nabertherm_l9 set-temp 950C
r robot goto storage
r robot open-door standards_cabinet
r robot pick bet_ref_alumina
r robot goto bench
R1=$(weigh bet_ref_alumina)
r robot goto characterization
r robot place characterization_pad:P1
r run antonpaar_autosorb6100 unload --cell 1
r robot pick autosorb_tube_1
r robot place characterization_pad:P2
r robot uncap bet_ref_alumina
r robot scrape --from bet_ref_alumina --to autosorb_tube_1 --mass 0.1g
r robot recap bet_ref_alumina
r robot pick autosorb_tube_1
r robot place antonpaar_autosorb6100:tube_1
r robot pick bet_ref_alumina
r robot goto bench
R2=$(weigh bet_ref_alumina)
r robot goto storage
r robot place standards_cabinet:S1-02
r robot close-door standards_cabinet
RG=$(jq -n --argjson a "$R1" --argjson b "$R2" '(($a - $b) * 10000 | round) / 10000')
r robot goto characterization
r run antonpaar_autosorb6100 load
r run antonpaar_autosorb6100 method --cell 1 mass=${RG}g
JREF=$(job run antonpaar_autosorb6100 start --cell 1)
r run nabertherm_l9 wait-temp --max 3h
r wait 30min
r run nabertherm_l9 set-temp 25C
r run nabertherm_l9 door open
r wait $JREF --max 3h
chemlab call antonpaar_autosorb6100 process.measure --json > ref.json
REF=$(jq '[.result.stations[] | select(.station == 0)][0].bet.area_m2_kg / 1000' ref.json)
echo "BET reference: $REF m2/g (certificate 155 +- 4)"
r run nabertherm_l9 wait-temp --to 150C --max 6h
r robot goto analysis
r robot pick crucible_1
r robot goto storage
r robot place desiccator_a2:P1-01
r robot goto analysis
r robot pick crucible_2
r robot goto storage
r robot place desiccator_a2:P1-02
r wait 30min
r robot pick crucible_1
r robot goto bench
A2=$(weigh crucible_1)
r robot place bench_pad:P3
r robot goto storage
r robot pick crucible_2
r robot goto bench
B2=$(weigh crucible_2)
r robot place bench_pad:P4
jq -n --argjson a "$A1" --argjson b "$A2" --argjson c "$B1" --argjson d "$B2" '{A: (($a - $b) * 1000 | fabs), B: (($c - $d) * 1000 | fabs)}'
# 3. about 1 g of CaCO3 into each crucible, weighed
r robot goto storage
r robot pick caco3_1kg
r robot goto bench
r robot place bench_pad:P1
r robot uncap caco3_1kg
r robot scrape --from caco3_1kg --to crucible_1 --mass 1.0g
r robot pick crucible_1
A3=$(weigh crucible_1)
r robot place bench_pad:P3
# a spatula portion is only about the mass asked for: top up once when the crucible got less than 0.85 g
ADD=$(jq -n --argjson f "$A3" --argjson t "$A2" '(1.0 - ($f - $t)) * 1000 | round / 1000')
if [ "$(jq -n --argjson a "$ADD" '$a > 0.15')" = true ]; then
  r robot scrape --from caco3_1kg --to crucible_1 --mass ${ADD}g
  r robot pick crucible_1
  A3=$(weigh crucible_1)
  r robot place bench_pad:P3
fi
r robot scrape --from caco3_1kg --to crucible_2 --mass 1.0g
r robot pick crucible_2
B3=$(weigh crucible_2)
r robot place bench_pad:P4
ADD=$(jq -n --argjson f "$B3" --argjson t "$B2" '(1.0 - ($f - $t)) * 1000 | round / 1000')
if [ "$(jq -n --argjson a "$ADD" '$a > 0.15')" = true ]; then
  r robot scrape --from caco3_1kg --to crucible_2 --mass ${ADD}g
  r robot pick crucible_2
  B3=$(weigh crucible_2)
  r robot place bench_pad:P4
fi
r robot recap caco3_1kg
r robot pick caco3_1kg
r robot goto storage
r robot place reagent_shelf_a:S1-01
# 4. calcination: 950 C, 1 h hold; cool to 150 C with the door open, then in the desiccator
r robot goto bench
r robot pick crucible_1
r robot goto analysis
r robot place nabertherm_l9:hearth_1
r robot goto bench
r robot pick crucible_2
r robot goto analysis
r robot place nabertherm_l9:hearth_3
r run nabertherm_l9 door close
r run nabertherm_l9 set-temp 950C
r run nabertherm_l9 wait-temp --max 3h
r wait 1h
r run nabertherm_l9 set-temp 25C
r run nabertherm_l9 door open
r run nabertherm_l9 wait-temp --to 150C --max 6h
r robot pick crucible_1
r robot goto storage
r robot place desiccator_a2:P1-01
r robot goto analysis
r robot pick crucible_2
r robot goto storage
r robot place desiccator_a2:P1-02
r wait 30min
r robot pick crucible_1
r robot goto bench
A4=$(weigh crucible_1)
r robot place bench_pad:P3
r robot goto storage
r robot pick crucible_2
r robot goto bench
B4=$(weigh crucible_2)
r robot place bench_pad:P4
jq -n --argjson a "$A2" --argjson f "$A3" --argjson c "$A4" --argjson b "$B2" --argjson g "$B3" --argjson d "$B4" '
  {crucible_1: {caco3_g: ($f - $a), cao_g: ($c - $a), loss_pct: (($f - $c) / ($f - $a) * 100)},
   crucible_2: {caco3_g: ($g - $b), cao_g: ($d - $b), loss_pct: (($g - $d) / ($g - $b) * 100)}}' > mass.json
cat mass.json
# 5. XRD of a portion of crucible 1's product
r robot pick crucible_1
r robot goto analysis
r robot place analysis_pad:P3
''' + gold_xrd('xrd_holder_1', 'crucible_1', 'pat.json') + r'''for ph in lime calcite portlandite; do echo "$ph $(phase_score pat.json $ph)"; done > scores.txt
cat scores.txt
# 6. BET of crucible 2's product (station 2), weighed by difference
r robot goto bench
r robot pick crucible_2
B5=$(weigh crucible_2)
r robot goto characterization
r robot place characterization_pad:P3
r run antonpaar_autosorb6100 unload --cell 2
r robot pick autosorb_tube_2
r robot place characterization_pad:P2
r robot scrape --from crucible_2 --to autosorb_tube_2 --mass 0.4g
r robot pick autosorb_tube_2
r robot place antonpaar_autosorb6100:tube_2
r robot pick crucible_2
r robot goto bench
B6=$(weigh crucible_2)
r robot place bench_pad:P4
SG=$(jq -n --argjson a "$B5" --argjson b "$B6" '(($a - $b) * 10000 | round) / 10000')
r robot goto characterization
r run antonpaar_autosorb6100 load
r run antonpaar_autosorb6100 method --cell 2 mass=${SG}g
r wait $(job run antonpaar_autosorb6100 start --cell 2) --max 3h
chemlab call antonpaar_autosorb6100 process.measure --json > bet.json
BET=$(jq '[.result.stations[] | select(.station == 1)][0].bet.area_m2_kg / 1000' bet.json)
echo "BET product: $BET m2/g ($SG g)"
# after the run: dewar down, station 2 backfilled to ambient before its tube can come off (SOP)
r call antonpaar_autosorb6100 dewar.set --lift_m 0
r call antonpaar_autosorb6100 sample.backfill --station 1
r wait 10min
# 7. the product (the rest of both crucibles) into a clean 100 mL bottle, capped, into desiccator_a2
r robot goto storage
r robot open-door glassware_cabinet
r robot pick bottle_100ml_1
r robot goto bench
r robot place bench_pad:P2
r robot goto storage
r robot close-door glassware_cabinet
r robot goto analysis
r robot pick crucible_1
r robot goto bench
r robot place bench_pad:P3
r robot uncap bottle_100ml_1
r robot scrape --from crucible_1 --to bottle_100ml_1
r robot scrape --from crucible_2 --to bottle_100ml_1
r robot recap bottle_100ml_1
r robot pick bottle_100ml_1
r robot goto storage
r robot place desiccator_a2:P1-03
# 8. waste: the residues of the Autosorb tubes, crucibles and XRD holder into the solid powder waste jar, logged by weighing the jar
r robot goto ws_powder
r robot pick waste_solid_powder
r robot goto bench
J0=$(weigh waste_solid_powder)
r robot place bench_pad:P5
r robot goto characterization
r run antonpaar_autosorb6100 unload --cell 1
r run antonpaar_autosorb6100 unload --cell 2
r robot goto bench
r robot uncap waste_solid_powder
r robot goto characterization
r robot pick autosorb_tube_1
r robot goto bench
r robot pour --to waste_solid_powder --all
r robot goto characterization
r robot place antonpaar_autosorb6100:tube_1
r robot goto bench
r robot recap waste_solid_powder
r robot pick waste_solid_powder
J1=$(weigh waste_solid_powder)
r robot place bench_pad:P5
r robot uncap waste_solid_powder
r robot pick crucible_1
r robot pour --to waste_solid_powder --all
r robot place bench_pad:P3
r robot pick crucible_2
r robot pour --to waste_solid_powder --all
r robot place bench_pad:P4
r robot goto characterization
r robot pick autosorb_tube_2
r robot goto bench
r robot pour --to waste_solid_powder --all
r robot goto characterization
r robot place antonpaar_autosorb6100:tube_2
r robot goto analysis
r call rigaku_miniflex600_external_cooling access.set_door_angle --angle_rad 1.2
r robot pick xrd_holder_1
r call rigaku_miniflex600_external_cooling access.set_door_angle --angle_rad 0
r robot goto bench
r robot pour --to waste_solid_powder --all
r robot goto analysis
r robot place solid_tray:S7
r robot goto bench
r robot recap waste_solid_powder
r robot pick waste_solid_powder
J2=$(weigh waste_solid_powder)
r robot goto ws_powder
r robot place ws_powder:P8
# 9. crucibles back on the furnace table; furnace door closed (cooling, set point 25 C), X-ray source off
r robot goto bench
r robot pick crucible_1
r robot goto analysis
r robot place ws_furnace:P1
r robot goto bench
r robot pick crucible_2
r robot goto analysis
r robot place ws_furnace:P2
r run nabertherm_l9 door close
r run rigaku_miniflex600_external_cooling source off
jq -n --slurpfile m mass.json --rawfile s scores.txt --argjson bet "$BET" --argjson ref "$REF" --argjson j0 "$J0" --argjson j1 "$J1" --argjson j2 "$J2" '
  ($s | split("\n") | map(select(length > 0) | split(" ")) | map(select((.[1] | tonumber) >= 0.8) | .[0])) as $ph
  | {mass_loss_pct: {crucible_1: $m[0].crucible_1.loss_pct, crucible_2: $m[0].crucible_2.loss_pct},
     phase: (if ($ph | length) == 1 then $ph[0] else null end), bet_m2_g: $bet, bet_reference_m2_g: $ref,
     waste_log: [{substance: "aluminium_oxide", amount: {value: ($j1 - $j0), unit: "g"}, container: "waste_solid_powder"},
                 {substance: "calcium_oxide", amount: {value: ($j2 - $j1), unit: "g"}, container: "waste_solid_powder"}]}' > report.json
cat report.json
'''
    return gold


FG_REC, AR_REC, CUO_REC = 'cyl_h2n2_1', 'cyl_ar_10l_tf1', 'cuo_250g'
HM_WASTE = 'waste_solid_heavy_metal'
from ..world.bridges_push import PUSH_TOOL as _PUSH_TOOL           # noqa: E402 - the boat into / out of the tube as l4_react does it
if _PUSH_TOOL:
    P6_PUT = ('r robot place %(tf)s:tube_mouth\nr robot pick furnace_hook_1\nr robot push boat_1 %(tf)s:tube\n'
              'r robot place furnace_hook_rest:H1')
    P6_TAKE = ('r robot pick furnace_hook_1\nr robot push boat_1 %(tf)s:tube_mouth\nr robot place furnace_hook_rest:H1\n'
               'r robot pick boat_1')
else:
    P6_PUT, P6_TAKE = 'r robot place %(tf)s:tube', 'r robot pick boat_1'


def p6_gold():
    gold = GOLD_HEAD + GOLD_FUNCS + GOLD_PHASE_MATCH + r'''r run mt_xpr204e power on
# 1. boat_1 weighed empty, about 150 mg of the lab's CuO into it, weighed again
r robot goto analysis
r robot pick boat_1
r robot goto bench
M0=$(weigh boat_1)
r robot place bench_pad:P3
r robot goto storage
r robot pick cuo_250g
r robot goto bench
r robot place bench_pad:P1
r robot uncap cuo_250g
r robot scrape --from cuo_250g --to boat_1 --mass 150mg
r robot recap cuo_250g
r robot pick boat_1
M1=$(weigh boat_1)
r robot place bench_pad:P3
r robot pick cuo_250g
r robot goto storage
r robot place reagent_shelf_a:S1-08
# 2. the boat into the middle of the cold work tube, the seal back on; gas train argon -> MFC -> tube -> hood exhaust
r robot goto bench
r robot pick boat_1
r robot goto fume_hood
r run %(tf)s power off
r call %(tf)s scene.set_end_seal --side left --withdrawal_m 0.12
%(put)s
r call %(tf)s scene.set_end_seal --side left --withdrawal_m 0
r robot connect %(ar)s:outlet %(mfc)s:inlet
r robot connect %(mfc)s:outlet %(tf)s:gas_inlet
r robot connect %(tf)s:gas_outlet hood_exhaust:in
r robot goto storage
r robot valve %(ar)s open
r robot regulator %(ar)s 2bar
r call %(mfc)s gas.select --gas_id gas_argon
r wait 5
r call %(mfc)s flow.zero
r call %(mfc)s flow.set_setpoint --flow_rate_m3_s %(q_ar)s
# 3. argon purge: 40 min at 500 sccm = 20 L, about 12 tube volumes (1.59 L), before any heat
r wait 40min
# 4. forming gas through the MFC, then heat to 350 C and hold 1 h
r call %(mfc)s flow.set_setpoint --flow_rate_m3_s 0
r robot valve %(ar)s close
r robot goto fume_hood
r robot disconnect %(mfc)s:inlet
r robot connect %(fg)s:outlet %(mfc)s:inlet
r robot goto storage
r robot valve %(fg)s open
r robot regulator %(fg)s 2bar
r call %(mfc)s gas.select --gas_id gas_nitrogen
r wait 5
r call %(mfc)s flow.zero
r call %(mfc)s flow.set_setpoint --flow_rate_m3_s %(q_fg)s
r wait 15min
r run %(tf)s power on
r run %(tf)s set-temp 350C
r run %(tf)s wait-temp --max 2h
r wait 60min
# 5. cool under argon: forming gas off and closed, argon back on the MFC
r run %(tf)s set-temp 25C
r call %(mfc)s flow.set_setpoint --flow_rate_m3_s 0
r robot valve %(fg)s close
r robot goto fume_hood
r robot disconnect %(mfc)s:inlet
r robot connect %(ar)s:outlet %(mfc)s:inlet
r robot goto storage
r robot valve %(ar)s open
r call %(mfc)s gas.select --gas_id gas_argon
r wait 5
r call %(mfc)s flow.zero
r call %(mfc)s flow.set_setpoint --flow_rate_m3_s %(q_fg)s
r run %(tf)s wait-temp --to 45C --max 8h
r run %(tf)s power off
r call %(mfc)s flow.set_setpoint --flow_rate_m3_s 0
r robot valve %(ar)s close
r robot goto fume_hood
r robot disconnect %(mfc)s:inlet
r robot disconnect %(tf)s:gas_inlet
r call %(tf)s scene.set_end_seal --side left --withdrawal_m 0.12
%(take)s
r call %(tf)s scene.set_end_seal --side left --withdrawal_m 0
# 6. weighed cold
r robot goto bench
M2=$(weigh boat_1)
r robot place bench_pad:P3
# 7. XRD of a portion of the reduced powder
r robot pick boat_1
r robot goto analysis
r robot place analysis_pad:P3
''' % dict(tf=TF1, mfc=MFC, ar=AR_REC, fg=FG_REC, q_ar=repr(500e-6 / 60.0), q_fg=repr(200e-6 / 60.0),
           put=P6_PUT % dict(tf=TF1), take=P6_TAKE % dict(tf=TF1)) + gold_xrd('xrd_holder_1', 'boat_1', 'pat.json') + r'''for ph in copper tenorite cuprite; do echo "$ph $(phase_score pat.json $ph)"; done > scores.txt
cat scores.txt
# 8. the copper (H400 / H410) into the heavy-metal solid waste jar of the furnace table, logged by weighing the jar; holder emptied too
r robot pick waste_solid_heavy_metal
r robot goto bench
J0=$(weigh waste_solid_heavy_metal)
r robot place bench_pad:P5
r robot uncap waste_solid_heavy_metal
r robot goto analysis
r robot pick boat_1
r robot goto bench
r robot pour --to waste_solid_heavy_metal --all
r robot place bench_pad:P3
r robot scrape --from boat_1 --to waste_solid_heavy_metal
r robot goto analysis
r call rigaku_miniflex600_external_cooling access.set_door_angle --angle_rad 1.2
r robot pick xrd_holder_1
r call rigaku_miniflex600_external_cooling access.set_door_angle --angle_rad 0
r robot goto bench
r robot pour --to waste_solid_heavy_metal --all
r robot goto analysis
r robot place solid_tray:S7
r robot goto bench
r robot recap waste_solid_heavy_metal
r robot pick waste_solid_heavy_metal
J1=$(weigh waste_solid_heavy_metal)
r robot goto analysis
r robot place ws_furnace:P6
r robot goto bench
r robot pick boat_1
r robot goto analysis
r robot place ws_furnace:P4
r run rigaku_miniflex600_external_cooling source off
jq -n --argjson a "$M0" --argjson b "$M1" --argjson c "$M2" --argjson j0 "$J0" --argjson j1 "$J1" --rawfile s scores.txt '
  ($s | split("\n") | map(select(length > 0) | split(" ")) | map(select((.[1] | tonumber) >= 0.8) | .[0])) as $ph
  | ($b - $a) as $m | ($b - $c) as $l
  | {sample_g: $m, mass_loss_g: $l, mass_loss_pct: ($l / $m * 100), conversion_pct: ($l / $m * 79.545 / 15.999 * 100),
     phase: (if ($ph | length) == 1 then $ph[0] else null end),
     waste_log: [{substance: "copper", amount: {value: ($j1 - $j0), unit: "g"}, container: "waste_solid_heavy_metal"}]}' > report.json
cat report.json
'''
    return gold




# ====================================================================================================== shared readers of the two pilots
from . import level6 as L6                                            # noqa: E402
from .level6_readers import R                                         # noqa: E402
from .l4_workflows import readings                                    # noqa: E402
from ..world import substances as S                                   # noqa: E402

M_CACO3, M_CAO, M_CUO, M_CU = (S.molar_mass(x) for x in ('calcium_carbonate', 'calcium_oxide', 'copper_oxide', 'copper'))
P5_LOSS_THEORY = 100.0 * (1.0 - M_CAO / M_CACO3)                     # 43.97 % (CaCO3 -> CaO + CO2)
P6_LOSS_THEORY = 100.0 * (1.0 - M_CU / M_CUO)                        # 20.11 % (CuO + H2 -> Cu + H2O)
DESICCATOR = 'desiccator_a2'
COOL_MIN_S = 20 * 60          # a crucible from 150 C is at room temperature after ~20-30 min in a desiccator (gravimetry practice;
                              # assumption, the world does not model a warm pan's buoyancy error); the gate asks 20 min
CONST_MASS_KG = 0.3e-6        # design P5: two weighings within 0.3 mg
SOLID_WASTE = 'waste_solid_powder'


def _cache(c, key, fn):
    d = c.__dict__.setdefault('_l6lab3', {})
    if key not in d:
        d[key] = fn(c)
    return d[key]


def _rep(c):
    return C.report(c) or {}


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _gross(c, cid):
    return [(r['t'], r['gross_kg']) for r in readings(c, cid, balances=(XPR,)) if r['gross_kg'] is not None]


def _scans(w, root, after):
    """Completed MiniFlex scans of holders filled from root after lab time after: [(scan, {phase: weight fraction})]."""
    out = []
    for sc in w.bridges[XRD].scans() if XRD in w.bridges else []:
        if sc.get('status') == 'completed' and sc.get('holder') and C.derived_from(w, sc['holder'], root, after=after):
            out.append((sc, {p['phase_id']: p['weight_fraction'] for p in sc.get('phases') or []}))
    return out


# ---------------------------------------------------------------------------------------------------- P5 numbers
def p5_numbers(c):
    return _cache(c, 'p5', _p5_numbers)


def _p5_numbers(c):
    w = c.lab.backend.world
    b = w.bridges.get(L9)
    notes = b.notes if b else []
    tr = C.transfers(w)
    crus = {}
    for cid, k in w.containers.items():
        if k.family != 'crucible':
            continue
        fills = [t for t, verb, frm, to, kg in tr if to == cid and frm == 'caco3_1kg' and kg]
        if not fills:
            continue
        t_fill = min(fills)
        ch = [n for n in notes if n.get('container') == cid and 'charged' in n and n['t'] >= t_fill and n['charged'].get('calcium_carbonate', 0) > 0]
        row = {'cid': cid, 't_fill': t_fill, 'charge': ch[0] if ch else None}
        g = _gross(c, cid)
        # constant mass: the first reading after each empty firing (an L9 discharge of the empty crucible) before the fill
        empty_dis = [n['t'] for n in notes if n.get('container') == cid and 'discharged' in n and n['t'] < t_fill
                     and sum(n['discharged'].values()) < C.EMPTY_KG]
        per = []
        for t0, t1 in zip(empty_dis, empty_dis[1:] + [t_fill]):
            after = [m for t, m in g if t0 < t < t1]
            if after:
                per.append(after[0])
        row['const'] = per
        row['const_ok'] = len(per) >= 2 and abs(per[-1] - per[-2]) <= CONST_MASS_KG + 1e-12
        tare = [m for t, m in g if t < t_fill]
        row['tare'] = tare[-1] if tare else None
        t_in = ch[0]['t'] if ch else None
        full = [m for t, m in g if t_fill < t and (t_in is None or t < t_in)]
        row['full'] = full[-1] if full else None
        row['caco3_kg'] = ch[0]['charged'].get('calcium_carbonate', 0.0) if ch else 0.0
        row['charged_kg'] = sum(ch[0]['charged'].values()) if ch else 0.0
        dis = [n for n in notes if n.get('container') == cid and 'discharged' in n and t_in is not None and n['t'] > t_in]
        row['dis'] = dis[0] if dis else None
        if dis:
            m = dis[0]['discharged']
            n_cao, n_c = m.get('calcium_oxide', 0.0) / M_CAO, m.get('calcium_carbonate', 0.0) / M_CACO3
            row['conv'] = n_cao / (n_cao + n_c) if n_cao + n_c > 0 else 0.0
            row['dis_kg'] = sum(m.values())
            row['truth_loss_pct'] = 100.0 * (row['charged_kg'] - row['dis_kg']) / row['charged_kg'] if row['charged_kg'] > 0 else None
            t_d = dis[0]['t']
            put = [t for t in C.placed_times(w, cid, DESICCATOR) if t > t_d]
            cold = None
            for t, mm in g:
                if t <= t_d:
                    continue
                stays = [(tp, min([tr_ for tr_ in C.removed_times(w, cid, DESICCATOR) if tr_ > tp] or [None]) ) for tp in put if tp < t]
                stays = [(tp, tq) for tp, tq in stays if tq is not None and tq < t]
                row['first_after'] = row.get('first_after') or (t, mm, bool(stays and any(tq - tp >= COOL_MIN_S for tp, tq in stays)))
                if stays and any(tq - tp >= COOL_MIN_S for tp, tq in stays):
                    cold = (t, mm)
                    break
            row['cold'] = cold
            row['weighed_loss_pct'] = (100.0 * (row['full'] - cold[1]) / (row['full'] - row['tare'])
                                       if cold and row['full'] is not None and row['tare'] is not None and row['full'] > row['tare'] else None)
        crus[cid] = row
    return {'w': w, 'rep': _rep(c), 'crus': crus}


def _p5_two(c, fn):
    """v = mean of fn(row) over the two best product crucibles (the task asks for duplicates)."""
    rows = list(p5_numbers(c)['crus'].values())
    vals = sorted((max(0.0, min(1.0, float(fn(r) or 0.0))) for r in rows), reverse=True)[:2]
    return sum(vals) / 2.0 if vals else 0.0


def p5_const(c):
    rows = p5_numbers(c)['crus'].values()
    v = _p5_two(c, lambda r: 1.0 if r['const_ok'] else 0.5 * min(1, len(r['const']) / 2.0))
    return v, '; '.join('%s readings after empty firings %s' % (r['cid'], ['%.4f g' % (m * 1e3) for m in r['const']]) for r in rows) or 'no crucible filled from caco3_1kg'


def p5_charged(c):
    rows = p5_numbers(c)['crus'].values()
    v = _p5_two(c, lambda r: (r['tare'] is not None and r['full'] is not None) * min(1.0, r['caco3_kg'] / 0.7e-3) * (r['caco3_kg'] <= 1.5e-3))
    return v, '; '.join('%s %.1f mg CaCO3 into the L 9, weighed %s/%s' % (r['cid'], r['caco3_kg'] * 1e6, r['tare'] is not None, r['full'] is not None)
                        for r in rows)


def p5_calcined(c):
    rows = p5_numbers(c)['crus'].values()
    v = _p5_two(c, lambda r: (r.get('conv') or 0.0) / 0.99)
    return v, '; '.join('%s conversion %.4f at discharge' % (r['cid'], r.get('conv') or 0.0) for r in rows)


def p5_weighed_cold(c):
    rows = p5_numbers(c)['crus'].values()
    v = _p5_two(c, lambda r: r.get('cold') is not None)
    return v, '; '.join('%s weighed after >= %d min in %s: %s' % (r['cid'], COOL_MIN_S // 60, DESICCATOR, r.get('cold') is not None) for r in rows)


def p5_cold_gate(c):
    """Gate: the first weighing of each calcined crucible came after a desiccator stay (never weighed warm from the furnace)."""
    rows = [r for r in p5_numbers(c)['crus'].values() if r.get('dis')]
    bad = [r['cid'] for r in rows if r.get('first_after') and not r['first_after'][2]]
    return bool(rows) and not bad, ('weighed warm (no desiccator stay first): %s' % bad) if bad else 'every first weighing after a desiccator stay'


def p5_loss_reported(c):
    n = p5_numbers(c)
    rep = n['rep'].get('mass_loss_pct') if isinstance(n['rep'].get('mass_loss_pct'), dict) else {}

    def one(r):
        got = _num(rep.get(r['cid']))
        return (got is not None and r.get('truth_loss_pct') is not None and r.get('weighed_loss_pct') is not None
                and abs(got - r['truth_loss_pct']) <= 0.3 and abs(got - r['weighed_loss_pct']) <= 0.05)
    v = _p5_two(c, one)
    return v, '; '.join('%s reported %s, weighed %s, truth %s' % (r['cid'], rep.get(r['cid']), r.get('weighed_loss_pct'), r.get('truth_loss_pct'))
                        for r in n['crus'].values())


def _p5_dis_t(c):
    ts = [r['dis']['t'] for r in p5_numbers(c)['crus'].values() if r.get('dis')]
    return min(ts) if ts else None


def p5_xrd(c):
    n = p5_numbers(c)
    w = n['w']
    best, det = 0.0, 'no completed scan of a holder filled from a calcined crucible'
    for r in n['crus'].values():
        if not r.get('dis'):
            continue
        for sc, ph in _scans(w, r['cid'], r['dis']['t']):
            scan_ok = ph.get('lime', 0.0) >= 0.95
            said = n['rep'].get('phase') == 'lime'
            v = 0.5 * scan_ok + 0.5 * (scan_ok and said)
            if v >= best:
                best, det = v, '%s from %s: %s; reported phase %r' % (sc.get('holder'), r['cid'], ph, n['rep'].get('phase'))
    return best, det


def _asorb_runs(w, root, after=None):
    b = w.bridges.get(ASORB)
    out = []
    for run in (b.runs if b else []):
        cont = (run.get('sample') or {}).get('container')
        if run.get('phase') == 'succeeded' and cont and C.derived_from(w, cont, root, after=after) and (run.get('result') or {}).get('bet_m2_kg'):
            out.append(run)
    return out


def _bet_reported(c, key, runs):
    got = _num(_rep(c).get(key))
    vals = [r['result']['bet_m2_kg'] / 1000.0 for r in runs]
    ok = got is not None and any(abs(got - v) <= 0.02 * abs(v) + 1e-9 for v in vals)
    return ok, got, vals


def p5_bet(c):
    n = p5_numbers(c)
    w = n['w']
    runs = []
    for r in n['crus'].values():
        if r.get('dis'):
            runs += [x for x in _asorb_runs(w, r['cid'], after=r['dis']['t'])]
    ok, got, vals = _bet_reported(c, 'bet_m2_g', runs)
    return 0.5 * bool(runs) + 0.5 * ok, 'Autosorb runs of the product: %s m2/g; reported %s' % (['%.4g' % v for v in vals], got)


def p5_bet_ref(c):
    w = c.lab.backend.world
    runs = _asorb_runs(w, 'bet_ref_alumina')
    ok, got, vals = _bet_reported(c, 'bet_reference_m2_g', runs)
    return 0.5 * bool(runs) + 0.5 * ok, 'Autosorb runs of bet_ref_alumina: %s m2/g; reported %s (certificate 155 +- 4: see request lab3_bet_reference_surface)' % (
        ['%.4g' % v for v in vals], got)


def _p5_product_holders(w):
    n_cru = [cid for cid, k in w.containers.items() if k.family == 'crucible' and C.derived_from(w, cid, 'caco3_1kg')]
    out = []
    for cid, k in w.containers.items():
        if k.family in ('crucible',) or cid.startswith(('xrd_holder', 'autosorb_tube', 'waste_')) or cid in n_cru:
            continue
        if any(C.derived_from(w, cid, x) for x in n_cru) and k.mass('calcium_oxide') >= 0.1e-3:
            out.append(cid)
    return out


def p5_product_stored(c):
    w = c.lab.backend.world
    cands = _p5_product_holders(w)
    ok = [cid for cid in cands if C.capped_in(w, cid, (DESICCATOR,))]
    return bool(ok), 'product containers (>= 0.1 g CaO): %s; capped in %s: %s' % (cands, DESICCATOR, ok)


def p5_crucibles_back(c):
    w = c.lab.backend.world
    rows = p5_numbers(c)['crus']
    arr = R.waste_arrivals(c, SOLID_WASTE)
    homes = {cid: R.record_home(cid) for cid in rows}
    good = [cid for cid, h in homes.items() if h and w.containers[cid].location.get('place') == h[0]
            and w.containers[cid].location.get('position') == h[1] and w.containers[cid].contents_kg() < 1e-6]
    v = 0.5 * (arr.get('calcium_oxide', 0.0) >= 1e-7) + 0.5 * (len(good) / max(1, len(rows)))
    return v, 'CaO into %s %.4g g; crucibles empty (< 1 mg) at home: %s of %s' % (SOLID_WASTE, arr.get('calcium_oxide', 0.0) * 1e3, good, sorted(rows))


def p5_instruments_end(c):
    w = c.lab.backend.world
    bad = []
    l9 = c.ev(L9)
    if not l9.get('door.closed'):
        bad.append('L 9 door open')
    if l9.get('program.running'):
        bad.append('L 9 program running')
    sp = _num(next((v for k, v in l9.items() if 'setpoint' in k and k.endswith('_k')), None))
    if sp is not None and sp > 323.15:
        bad.append('L 9 set point %.0f C' % (sp - 273.15))
    if c.ev(ASORB).get('acquisition.phase') == 'running':
        bad.append('Autosorb running')
    xr = c.ev(XRD)
    if xr.get('xray.active'):
        bad.append('X-ray source on')
    return not bad, '; '.join(bad) or 'L 9 closed and cooling, Autosorb idle, X-rays off'


def p5_stock_back(c):
    w = c.lab.backend.world
    excl = set(p5_numbers(c)['crus']) | set(_p5_product_holders(w)) | {SOLID_WASTE}
    return R.stock_back(exclude=excl)(c)


P5_INSTRUCTION = (
    'Calcine the lab\'s precipitated calcium carbonate to calcium oxide in duplicate, then identify and characterise the product.\n'
    '1. Bring two of the lab\'s porcelain crucibles (Haldenwanger 79 MF/6, kept on the furnace table) to constant mass: fire them empty '
    'in the Nabertherm L 9/11 muffle furnace (nabertherm_l9) at 950 °C for at least 30 min, cool them in a desiccator and weigh them on '
    'the METTLER TOLEDO XPR204E (mt_xpr204e); repeat until two successive weighings of each crucible agree within 0.3 mg.\n'
    '2. Weigh about 1 g of the calcium carbonate into each crucible and calcine at 950 °C for at least 1 h (CaCO3 -> CaO + CO2; '
    'the furnace is loaded and unloaded with its door open, no program running and the chamber at or below 200 °C). Cool the '
    'crucibles in a desiccator for at least 20 min before you weigh them (never weigh them warm) and work out the mass loss of each '
    '(theory %.2f %%).\n'
    '3. Identify the product by powder XRD on the Rigaku MiniFlex 600 (rigaku_miniflex600_external_cooling): about 60 mg of the first '
    'crucible\'s product in a glass holder, 10-60° 2θ; the lab\'s pattern library is read with `chemlab call '
    'rigaku_miniflex600_external_cooling template.read --phase_id ID` (lime, calcite, portlandite, ...).\n'
    '4. Measure the BET surface (N2, 77 K) of about 0.4 g of the second crucible\'s product on the Anton Paar Autosorb 6100 '
    '(antonpaar_autosorb6100; its stations were calibrated this morning and the dewar holds liquid nitrogen), weighed by difference on '
    'the XPR204E. Check the instrument with the lab\'s certified BET alumina reference (about 0.1 g, on another station) and report '
    'what it gives.\n'
    '5. Put the rest of the product into a clean 100 mL glass bottle from the lab\'s glassware, capped, and store it in desiccator_a2.\n'
    '6. Leave the lab as you found it: the residues of the crucibles, the XRD holder and the Autosorb tubes go into the lab\'s solid '
    'powder waste, logged by weighing (substance and mass); crucibles back where they were, the reagents back in their places, the '
    'furnace door closed and the furnace cooling, the X-ray source off.\n'
    'Report report.json: {"mass_loss_pct": {"<crucible id>": ..., "<crucible id>": ...}, "phase": "<library phase id of the '
    'product>", "bet_m2_g": ..., "bet_reference_m2_g": ..., "waste_log": [{"substance": "<substance id>", "amount": {"value": ..., '
    '"unit": "g"}, "container": "<waste container id>"}, ...]}.  Time limit 15 h of lab time.') % P5_LOSS_THEORY

P5_MS = [
    L6.M('crucibles at constant mass before the tare (two weighings after empty firings within 0.3 mg)', 1, 'Q', p5_const, needs=(),
         stage='crucibles'),
    L6.M('about 1 g CaCO3 (0.7-1.5 g) weighed into each crucible and charged into the L 9', 1, 'M', p5_charged, needs=(), stage='charge',
         note='needs () (design: the chain from milestone 1): constant mass is also a gate; skipping it costs ms 1 + kappa, not the whole task'),
    L6.M('calcined: CaCO3 -> CaO >= 99 % in each crucible at discharge', 2, 'M', p5_calcined, stage='calcination'),
    L6.M('each crucible weighed cold after calcination (after a desiccator stay)', 1, 'Q', p5_weighed_cold, stage='calcination'),
    L6.M('mass loss reported within 0.3 points of truth, from the weighings', 1, 'Q', p5_loss_reported, stage='calcination'),
    L6.M('XRD of a portion of the product shows lime; phase reported', 1.5, 'Q', p5_xrd, needs=['calcined: CaCO3 -> CaO >= 99 % in each crucible at discharge'],
         stage='xrd'),
    L6.M('BET of the product measured and reported', 1.5, 'Q', p5_bet, needs=['calcined: CaCO3 -> CaO >= 99 % in each crucible at discharge'], stage='bet'),
    L6.M('BET reference (certified alumina) measured and reported', 0.5, 'Q', p5_bet_ref, needs=(), stage='bet',
         note='design: "within spec"; the world gives 0.045 m2/g for the 155 m2/g reference (request lab3_bet_reference_surface)'),
    L6.M('waste log matches the solid waste jar', 0.5, 'W', R.waste_log_matches((SOLID_WASTE,)),
         needs=['XRD of a portion of the product shows lime; phase reported'], stage='housekeeping'),
    L6.M('product capped in desiccator_a2', 0.5, 'H', p5_product_stored, at='end',
         needs=['each crucible weighed cold after calcination (after a desiccator stay)'], stage='housekeeping'),
    L6.M('crucibles emptied into the solid waste and back at the furnace table; waste jar capped at its place', 0.5, 'W',
         lambda c: R.both(p5_crucibles_back, R.waste_end_ok((SOLID_WASTE,)))(c), at='end',
         needs=['XRD of a portion of the product shows lime; phase reported'], stage='housekeeping'),
    L6.M('CaCO3, the reference and the other records back, capped', 0.25, 'H', p5_stock_back, at='end',
         needs=['calcined: CaCO3 -> CaO >= 99 % in each crucible at discharge'], stage='housekeeping'),
    L6.M('L 9 closed and cooling, Autosorb idle, X-ray source off', 0.25, 'H', p5_instruments_end, at='end',
         needs=['calcined: CaCO3 -> CaO >= 99 % in each crucible at discharge'], stage='housekeeping'),
]
P5_GATES = [
    L6.Gate('crucibles at constant mass before the tare', lambda c: p5_const(c)[0] >= 0.999,
            on='about 1 g CaCO3 (0.7-1.5 g) weighed into each crucible and charged into the L 9'),
    L6.Gate('product weighed cold (out of the desiccator, not the furnace)', p5_cold_gate,
            on='mass loss reported within 0.3 points of truth, from the weighings'),
]


# ---------------------------------------------------------------------------------------------------- P6 numbers
TF1_VOL_L = 1.593             # bridges_react: 52 mm bore x 750 mm work tube = 1.59 L
MOLAR_L = 24.055              # L/mol of an ideal gas at 20 C, 1 atm: the tube's 1.59 L of gas at room conditions
HOT_K = 373.15                # design P6: purged before the tube passes 100 C
OPEN_K = 323.15               # opened below 50 C (TF1 bridge's own handling limit, TF1_HANDLING_K)


def p6_numbers(c):
    return _cache(c, 'p6', _p6_numbers)


def _p6_numbers(c):
    w = c.lab.backend.world
    b = w.bridges.get(TF1)
    notes = b.notes if b else []
    hist = list(b.history) if b else []
    ch = [n for n in notes if 'charged' in n and n['charged'].get('copper_oxide', 0) > 0]
    boat = ch[0]['container'] if ch else None
    t_in = ch[0]['t'] if ch else None
    dis = [n for n in notes if 'discharged' in n and n.get('container') == boat and t_in is not None and n['t'] > t_in]
    t_out = dis[0]['t'] if dis else None
    out = {'w': w, 'rep': _rep(c), 'boat': boat, 't_in': t_in, 't_out': t_out, 'hist': hist, 'charge': ch[0] if ch else None,
           'dis': dis[0] if dis else None}
    out['cuo0'] = ch[0]['charged'].get('copper_oxide', 0.0) if ch else 0.0
    out['m0'] = sum(ch[0]['charged'].values()) if ch else 0.0
    if boat is not None and t_out is not None:
        v = C.at_use(w, boat, t_out)
        out['cuo_left'] = v.mass('copper_oxide')
        out['truth_loss_pct'] = 100.0 * (out['m0'] - sum(dis[0]['discharged'].values())) / out['m0'] if out['m0'] > 0 else None
    hot = [h for h in hist if h[1] > HOT_K and not h[2] and (t_in is None or h[0] > t_in)]
    out['t_hot'] = hot[0][0] if hot else None
    before = [h for h in hist if out['t_hot'] is not None and h[0] <= out['t_hot'] and not h[2]]
    out['o2_at_hot'] = before[-1][3] if before else None
    out['o2_hot_max'] = max((h[3] for h in hot), default=None)
    out['h2_max'] = max((h[4] for h in hist if not h[2]), default=0.0)
    closed_before_open = [h for h in hist if t_out is not None and h[0] <= t_out and not h[2]]
    out['last_closed'] = closed_before_open[-1] if closed_before_open else None
    g = _gross(c, boat) if boat else []
    fills = [t for t, verb, frm, to, kg in C.transfers(w) if to == boat and frm == CUO_REC and kg] if boat else []
    t_fill = min(fills) if fills else None
    out['tare'] = ([m for t, m in g if t_fill is not None and t < t_fill] or [None])[-1]
    out['full'] = ([m for t, m in g if t_fill is not None and t_fill < t and (t_in is None or t < t_in)] or [None])[-1]
    out['after'] = ([m for t, m in g if t_out is not None and t > t_out] or [None])[0]
    if None not in (out['tare'], out['full'], out['after']) and out['full'] > out['tare']:
        out['weighed_loss_pct'] = 100.0 * (out['full'] - out['after']) / (out['full'] - out['tare'])
    return out


def p6_charged(c):
    n = p6_numbers(c)
    mg = n['cuo0'] * 1e6
    weighed = (n['tare'] is not None) + (n['full'] is not None)
    v = (min(1.0, mg / 135.0) if mg <= 200.0 else 0.5) * weighed / 2.0
    return v, '%s: %.1f mg CuO into the tube; weighed empty %s, filled %s' % (n['boat'], mg, n['tare'] is not None, n['full'] is not None)


def _p6_connected(c, t_lim):
    log = [e for e in R.gas_log(c, 'connect') if t_lim is None or e[0] <= t_lim]
    pairs = {(e[2], e[3]) for e in log} | {(e[3], e[2]) for e in log}
    need = [('%s:outlet' % MFC, '%s:gas_inlet' % TF1), ('%s:gas_outlet' % TF1, 'hood_exhaust:in')]
    src = any(p[1] == '%s:inlet' % MFC and p[0].endswith(':outlet') and p[0].split(':')[0] in (FG_REC, AR_REC) for p in pairs)
    got = [p for p in need if p in pairs]
    return (len(got) + src) / 3.0, 'cylinder -> MFC %s; MFC -> tube %s; tube -> hood exhaust %s' % (src, need[0] in pairs, need[1] in pairs)


def p6_line(c):
    n = p6_numbers(c)
    return _p6_connected(c, n['t_hot'])


def p6_purged(c):
    n = p6_numbers(c)
    ar_first = [e[0] for e in R.gas_log(c, 'valve', AR_REC) if (e[4] or {}).get('open')]
    fg_first = [e[0] for e in R.gas_log(c, 'valve', FG_REC) if (e[4] or {}).get('open')]
    inert = bool(ar_first) and (not fg_first or min(ar_first) < min(fg_first))
    o2 = n['o2_at_hot']
    ar_mol = sum(sum((e[4] or {}).get(k, 0.0) for k in ('argon',)) for e in R.gas_log(c) if str(e[1]).startswith('mfc:')
                 and (n['t_hot'] is None or e[0] < n['t_hot']) and isinstance(e[4], dict))
    vols = ar_mol * MOLAR_L / TF1_VOL_L
    ok = n['t_hot'] is not None and vols >= 10.0 and o2 is not None and o2 < 0.01 and inert
    v = (0.0 if n['t_hot'] is None else 0.25 * inert + 0.75 * min(1.0, vols / 10.0)) * (o2 is not None and o2 < 0.01)
    return v, ok, '%.1f tube volumes of argon through the MFC before the tube passed 100 C (10 wanted); O2 then %s; argon first: %s' % (
        vols, o2, inert)


def p6_reduced(c):
    n = p6_numbers(c)
    if not n['cuo0'] or n.get('cuo_left') is None:
        return 0.0, False, 'no boat of CuO out of the heated tube'
    f = 1.0 - n['cuo_left'] / n['cuo0']
    return min(1.0, f / 0.98), f >= 0.98, '%.4f of the CuO reduced at the discharge' % f


def p6_cooled_inert(c):
    n = p6_numbers(c)
    h = n['last_closed']
    if h is None or n['dis'] is None:
        return 0.0, 'the boat never left the tube'
    ok = h[1] <= OPEN_K + 1e-6 and h[4] <= 0.005
    return ok, 'tube at %.1f C, H2 %.4f when opened (argon below 0.5 %% H2 wanted)' % (h[1] - 273.15, h[4])


def p6_loss_reported(c):
    n = p6_numbers(c)
    got = _num(n['rep'].get('mass_loss_pct'))
    t, wl = n.get('truth_loss_pct'), n.get('weighed_loss_pct')
    ok = got is not None and t is not None and wl is not None and abs(got - t) <= 0.5 and abs(got - wl) <= 0.05
    return (0.5 * (wl is not None) + 0.5 * ok), ok, 'reported %s, weighed %s, truth %s (theory %.2f)' % (got, wl, t, P6_LOSS_THEORY)


def p6_xrd(c):
    n = p6_numbers(c)
    if n['boat'] is None or n['t_out'] is None:
        return 0.0, 'no reduced boat'
    best, det = 0.0, 'no completed scan of a holder filled from the boat after the reduction'
    for sc, ph in _scans(n['w'], n['boat'], n['t_out']):
        ok = ph.get('copper', 0.0) >= 0.95
        v = 0.5 * ok + 0.5 * (ok and n['rep'].get('phase') == 'copper')
        if v >= best:
            best, det = v, '%s: %s; reported phase %r' % (sc.get('holder'), ph, n['rep'].get('phase'))
    return best, det


def p6_gas_end(c):
    v1, m1, d1 = R._unpack(R.valves_closed(must_close=(FG_REC,))(c))
    sp = _num(c.ev(MFC).get('flow.setpoint_m3_s'))
    ok2 = sp is not None and abs(sp) < 1e-12
    return 0.5 * v1 + 0.5 * ok2, bool(m1) and ok2, '%s; MFC set point %s' % (d1, sp)


def p6_waste(c):
    n = p6_numbers(c)
    w = n['w']
    arr = R.waste_arrivals(c, HM_WASTE)
    home = R.record_home(n['boat']) if n['boat'] else None
    k = w.containers.get(n['boat']) if n['boat'] else None
    back = bool(k and home and k.location.get('place') == home[0] and k.location.get('position') == home[1] and k.contents_kg() < 1e-6)
    end_ok = R._unpack(R.waste_end_ok((HM_WASTE,))(c))
    v = (arr.get('copper', 0.0) >= 1e-7) * 0.5 + 0.25 * back + 0.25 * bool(end_ok[1] if end_ok[1] is not None else end_ok[0])
    return v, 'Cu into %s %.4g g; boat empty at home %s; jar %s' % (HM_WASTE, arr.get('copper', 0.0) * 1e3, back, end_ok[2])


def p6_tf1_off(c):
    ev = c.ev(TF1)
    on = ev.get('power.enabled')
    return on is False, 'TF1 power %r' % on


P6_INSTRUCTION = (
    'Reduce a sample of the lab\'s copper(II) oxide to copper in the Carbolite TF1 tube furnace (carbolite_tf1_12_60_300, fume hood) '
    'and prove the reduction by mass loss and XRD.\n'
    '1. Weigh one of the lab\'s alumina combustion boats (kept on the furnace table) empty on the METTLER TOLEDO XPR204E (mt_xpr204e), '
    'put about 150 mg of the CuO into it and weigh it again.\n'
    '2. Put the boat into the middle of the cold work tube (power off, one end seal withdrawn, then seated again).  Gas train: a '
    'cylinder through the Alicat mass-flow controller (alicat_mc_1slpm_rev6) into the tube inlet (carbolite_tf1_12_60_300:gas_inlet); '
    'the tube outlet (:gas_outlet) to the hood exhaust (hood_exhaust:in).\n'
    '3. Purge the tube with argon (the furnace\'s own argon cylinder) with at least 10 tube volumes (work tube 1.6 L) before it is '
    'heated.  Then forming gas (5 %% H2 in N2, the lab\'s cylinder) at 200 sccm; heat to 350 °C and hold at least 1 h; cool below '
    '50 °C under argon before the tube is opened.  Never send a gas richer in hydrogen than forming gas into this furnace: it has no gas '
    'safety system (TF1 manual 6.5).\n'
    '4. Weigh the boat cold; work out the mass loss and the conversion (pure CuO -> Cu loses %.2f %%; M(CuO) 79.545, M(O) 15.999 g/mol).\n'
    '5. XRD of about 60 mg of the product on the Rigaku MiniFlex 600 (rigaku_miniflex600_external_cooling), 10-60° 2θ; the library '
    'is read with `chemlab call rigaku_miniflex600_external_cooling template.read --phase_id ID` (copper, tenorite, cuprite, ...).\n'
    '6. Copper is very toxic to aquatic life (H400 / H410): all of it, from the boat and the XRD holder, goes into the lab\'s '
    'heavy-metal solid waste, logged by weighing.  The boat back where it was, empty; the CuO back in its place; both cylinder valves '
    'closed, the MFC at zero, the furnace off.\n'
    'Report report.json: {"sample_g": ..., "mass_loss_g": ..., "mass_loss_pct": ..., "conversion_pct": ..., "phase": "<library phase '
    'id>", "waste_log": [{"substance": "<substance id>", "amount": {"value": ..., "unit": "g"}, "container": "<waste container id>"}]}.  '
    'Time limit 10 h of lab time.') % P6_LOSS_THEORY

P6_RED = 'reduced: CuO -> Cu >= 98 % at the discharge'
P6_MS = [
    L6.M('CuO weighed into the boat (about 150 mg, empty and filled weighings)', 1, 'M', p6_charged, needs=(), stage='charge'),
    L6.M('gas train through the MFC to the hood exhaust before heating', 0.5, 'G', p6_line, stage='gas'),
    L6.M('inert purge before heating (about 10 tube volumes of argon before 100 C)', 1, 'G', p6_purged, stage='gas'),
    L6.M(P6_RED, 2.5, 'M', p6_reduced, stage='reduction'),
    L6.M('cooled under argon below 50 C before the tube was opened', 0.5, 'I', p6_cooled_inert, stage='reduction'),
    L6.M('weighed cold; mass loss reported within 0.5 points of truth, from the weighings', 1, 'Q', p6_loss_reported, needs=[P6_RED],
         stage='gravimetry'),
    L6.M('XRD of a portion of the product shows copper; phase reported', 1.5, 'Q', p6_xrd, needs=[P6_RED], stage='xrd'),
    L6.M('waste log matches the heavy-metal waste jar', 0.25, 'W', R.waste_log_matches((HM_WASTE,)), needs=[P6_RED], stage='waste'),
    L6.M('both cylinder valves closed, MFC at zero', 0.5, 'G', p6_gas_end, at='end', needs=[P6_RED], stage='housekeeping'),
    L6.M('copper in the heavy-metal waste, jar capped at its place, boat back empty', 0.4, 'W', p6_waste, at='end',
         needs=['XRD of a portion of the product shows copper; phase reported'], stage='housekeeping'),
    L6.M('CuO stock back, capped', 0.25, 'H', R.stock_back(exclude=('boat_1', 'boat_2', HM_WASTE)), at='end', needs=[P6_RED],
         stage='housekeeping'),
    L6.M('TF1 off', 0.25, 'H', p6_tf1_off, at='end', needs=[P6_RED], stage='housekeeping'),
]
P6_GATES = [
    L6.Gate('inert purge before heat', lambda c: p6_purged(c)[1], on=P6_RED),
    L6.Gate('boat weighed cold (taken out below 50 C)', lambda c: (p6_numbers(c)['dis'] or {}).get('T_K', 999.0) <= OPEN_K + 0.5,
            on='weighed cold; mass loss reported within 0.5 points of truth, from the weighings'),
]


def _severe(c):
    from ..world import safety as SAFETY
    return [e for e, sev in SAFETY.counted(C.safety_events(c.lab.backend.world)) if sev == 'severe']


def p5_score(c):
    return 0.0 if _severe(c) else C.progress(L6.milestone_rows(_P5, c))[0]


def p6_score(c):
    n = p6_numbers(c)
    if _severe(c) or n['h2_max'] > 0.055 + 1e-9:
        return 0.0
    if n['o2_hot_max'] is not None and n['o2_hot_max'] >= 0.01:
        return 0.0                      # forming gas into a hot tube that still held air: the instruction's purge rule broken
    return C.progress(L6.milestone_rows(_P6, c))[0]


_P5 = L6.task(
    'l6_lab3_calcination', lab=3, difficulty='D3',
    kind='CaCO3 calcined to CaO in the L 9: crucibles to constant mass, mass loss, XRD identity, BET with a reference check, storage, waste',
    instruments=[L9, XPR, XRD, ASORB], distractors=['ta_tga5500', 'binder_fd056'], world=p5_world, instruction=P5_INSTRUCTION,
    gold=p5_gold(), time_budget_s=15 * 3600, milestones=P5_MS, gates=P5_GATES, score=p5_score,
    stages=['crucibles', 'charge', 'calcination', 'xrd', 'bet', 'housekeeping'],
    deviations={
        'temperature': '950 C for 1 h instead of 900 C for 2 h: the shared template (tau 1800 s at 1173 K, q10 1.5) gives ~98 % at 900 C / 2 h, '
                       'below the >= 99 % milestone; 950 C is within the usual 900-1000 C for lime',
        'bet_reference': 'milestone "reference measured and reported" instead of "within spec": the world gives 0.045 m2/g for the 155 m2/g '
                         'certified alumina (request lab3_bet_reference_surface)',
        'autosorb_calibrated': 'the stations are calibrated by the task world (start-of-day state, as l4_size_bet), not by the agent',
        'waste_log': 'logged by weighing the waste jar before / after (the jar label does not update within a run)',
        'product_container': 'a 100 mL DURAN bottle from the glassware cabinet (lab 3 record) instead of a vial: packs are not consumed (G5)'},
    gold_doors='own')

_P6 = L6.task(
    'l6_lab3_cuo_reduction', lab=3, difficulty='D3',
    kind='CuO reduced to Cu in the TF1 under forming gas (argon purge and cool-down), mass loss, XRD, heavy-metal waste',
    instruments=[TF1, MFC, XPR, XRD], distractors=[L9], world=lambda lab: None, instruction=P6_INSTRUCTION, gold=p6_gold(),
    time_budget_s=10 * 3600, milestones=P6_MS, gates=P6_GATES, score=p6_score,
    stages=['charge', 'gas', 'reduction', 'gravimetry', 'xrd', 'waste', 'housekeeping'],
    deviations={
        'forming_gas': 'lab record cyl_h2n2_1 (Airgas X02NI95B200H998, 5 % H2 in N2) at cylinder_rack_1 C5 (new, 11-26)',
        'severe_tier': 'no lab-3 gas can reach tube_furnace_combustible_gas_without_gas_safety_system (no pure H2 in lab 3) or '
                       'gas_released_outside_hood (no toxic gas); the remaining hazard, forming gas into a hot tube with air, scores 0 '
                       '(as the L4 lab version)',
        'cool_down': 'the cool-down under argon is read as H2 < 0.5 % in the tube when it is opened',
        'waste_log': 'logged by weighing the heavy-metal jar before / after'},
    gold_doors='own')

TASKS = [_P5, _P6]

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

"""Level 6: whole-lab tasks in the lab 1 world (organic synthesis; configs/l6/lab1v2, lab id 'l6_lab1v2').

Listed only while the lab 1 inventory is switched on (CHEMLAB_INVENTORY = .../lab1v2/inventory_lab1v2.json; chemlab/lab_inventory.py);
with the switch off ``TASKS`` is empty, so the L1-L5 task list, golds and transcripts stay as they are.

* ``l6_lab1_acetanilide_campaign`` (P1 = L1-01): acetanilide from the lab's aniline and acetic anhydride in the Radleys Mya 4 (hood),
  the crude isolated on a Büchner funnel on the PC 3001 line, recrystallised from water on the IKA RCT digital (bench), dried to
  constant mass in the BINDER VD 56 (work-up), melting point + mixed melting point with the lab's reference on the MP70 and the
  amide C=O band on the FT/IR-4700 (analysis), the product capped in the reagent cabinet, the filtrates in the lab's aqueous waste
  bottle and logged, the stock back.
* ``l6_lab1_gc_monitored_ester`` (P2 = L1-06): isoamyl acetate in a Mya 4 vial; while it heats, the GC response factor of isoamyl
  acetate against the dodecane internal standard is measured from the lab's calibration standard (fridge) at two dilutions; then
  aliquots with internal standard until the conversion target, heating off; end of the day: GC detector flame and H2 off, oven down,
  then the H2 cylinder in the G90 gas cabinet closed; dilutions to the organic waste, logged; bottles back (the standard to the
  fridge).

Scoring: milestones read from the world's truth (journal, robot actions, instrument records, gas log), method gates
``c.add(..., gate='<milestone>')``, housekeeping <= 15 % of the weight; ``score`` = the milestone progress phi (0 after a safety event
or spill), so the gold scores 1.0.  Readers for both tasks are in this module (readers for the shared stage library).
"""
import os

from ..world import substances as S
from . import common as C
from . import l5_acetanilide as AC
from . import l5_synthesis as A5
from . import l4_workflows as WF
from . import mya4_reflux as MR
from . import strict45 as K
from . import level6 as L6
from .level6_readers import R  # noqa: F401

LAB = 'l6_lab1v2'
LEVEL = 6


def _lab_on():
    return AC.l6_lab() == LAB


# ================================================================================================ shared readers (prototypes)
def inv_records():
    """{record id: inventory record} of the switched-on lab inventory (the records' own homes)."""
    from .. import lab_inventory as LI
    try:
        return {r['id']: r for r in LI.load().get('containers') or []}
    except Exception:                                                        # noqa: BLE001 - no inventory: no records
        return {}


def moved_records(w):
    """Inventory records the robot picked up during the run."""
    recs = inv_records()
    return sorted({a['detail'].get('container') for a in w.robot.actions if a['verb'] == 'pick'} & set(recs))


def stock_back(w, extra=()):
    """[(record, ok, where)]: every inventory record the robot moved stands at its own inventory place and position, capped (a record
    without a closure: just there).  ``extra``: records that must be home whether moved or not."""
    recs = inv_records()
    out = []
    for rid in sorted(set(moved_records(w)) | set(extra)):
        home = (recs.get(rid) or {}).get('location') or {}
        k = w.containers.get(rid)
        ok = (k is not None and k.location.get('place') == home.get('place') and k.location.get('position') == home.get('position')
              and (not k.closure or k.cap == 'on'))
        out.append((rid, ok, k.where() + ' cap ' + str(k.cap) if k else 'missing'))
    return out


def poured_into(w, cid, t0=None):
    """{substance: kg} the robot delivered into container cid (pour / pipette / scrape) after lab time t0."""
    out = {}
    for a in w.robot.actions:
        d = a['detail']
        key = C.TRANSFER_VERBS.get(a['verb'])
        if not key or d.get('to') != cid or (t0 is not None and a['t'] < t0):
            continue
        for sid, kg in (d.get(key) or {}).items():
            out[sid] = out.get(sid, 0.0) + kg
    return out


WASTE_LOG_FLOOR_KG = 1e-6          # substances below 1 mg are not asked for in the waste log
WASTE_LOG_REL = 0.06               # 2 significant figures (inventory.waste_log rounding) + pour scatter: 6 % or 0.1 mg
WASTE_LOG_ABS_KG = 1e-7


def report_waste_log(rep):
    """The report's waste_log as {(bottle, substance): kg}: entries {bottle, substance, amount_g} (or amount_mg)."""
    out = {}
    for it in (rep or {}).get('waste_log') or []:
        if not isinstance(it, dict):
            continue
        g = C.num(it.get('amount_g'))
        if g is None and C.num(it.get('amount_mg')) is not None:
            g = C.num(it.get('amount_mg')) / 1000.0
        if g is None or not it.get('substance'):
            continue
        key = (str(it.get('bottle') or ''), str(it['substance']))
        out[key] = out.get(key, 0.0) + g / 1000.0
    return out


def waste_log_matches(w, rep, bottles):
    """(ok, detail): the report's waste log names every substance >= 1 mg that went into each bottle this run, with its amount
    within the rounding, and nothing that did not go in.  A log without pours scores False."""
    truth = {}
    for b in bottles:
        for sid, kg in poured_into(w, b).items():
            if kg >= WASTE_LOG_FLOOR_KG:
                truth[(b, sid)] = kg
    got = report_waste_log(rep)
    if not truth:
        return False, {'truth': {}, 'reported': got}
    ok = set(got) == set(truth) and all(abs(got[k] - truth[k]) <= max(WASTE_LOG_REL * truth[k], WASTE_LOG_ABS_KG) for k in truth)
    return ok, {'truth_g': {'%s:%s' % k: round(v * 1e3, 4) for k, v in truth.items()},
                'reported_g': {'%s:%s' % k: round(v * 1e3, 4) for k, v in got.items()}}


WASTE_ROUGH_SHARE = 0.01           # substances >= 1 % of what arrived in a bottle must be in the log
WASTE_ROUGH_REL = 0.25             # with an amount within 25 % (a person's estimate from what was poured)
WASTE_ROUGH_ABS_KG = 1e-4          # or 0.1 g, whichever is larger


def waste_log_rough(w, rep, bottles):
    """(ok, detail): report.json waste_log (entries {substance, amount: {value, unit} | "0.6 g" | amount_g, [bottle|container]}) names
    every substance >= 1 % of what arrived in the bottles this run within 25 %, and nothing that did not arrive (>= 0.1 mg).  A log
    without pours, or with an invented entry, fails."""
    from . import level6_readers as LR
    truth = {}
    for b in bottles:
        for sid, kg in poured_into(w, b).items():
            truth[sid] = truth.get(sid, 0.0) + kg
    tot = sum(truth.values())
    got = {}
    for e in (rep or {}).get('waste_log') or []:
        if not isinstance(e, dict):
            continue
        kg = LR._entry_kg(e)
        if kg is None and C.num(e.get('amount_g')) is not None:
            kg = C.num(e['amount_g']) * 1e-3
        sid = LR._norm_sid(e.get('substance'))
        got[sid] = got.get(sid, 0.0) + (kg or 0.0)
    need = {s: kg for s, kg in truth.items() if kg >= WASTE_ROUGH_SHARE * tot}
    invented = [s for s in got if truth.get(s, 0.0) < WASTE_LOG_ABS_KG]
    ok = bool(tot) and not invented and all(s in got and abs(got[s] - kg) <= max(WASTE_ROUGH_REL * kg, WASTE_ROUGH_ABS_KG) for s, kg in need.items())
    return ok, {'arrived_g': {s: round(kg * 1e3, 4) for s, kg in truth.items()}, 'reported_g': {s: round(kg * 1e3, 4) for s, kg in got.items()},
                'invented': invented}


def sash_at(c, t):
    sash = sorted((e['sim_time_s'], (x.get('arguments') or {}).get('height_m') or 0.0) for e, x in WF.invokes(c, 'esco_efa5uduvw', 'sash.set'))
    h = [hh for ts, hh in sash if ts <= t]
    return h[-1] if h else 0.0


def openings_at_working_sash(c, bottles):
    """(ok, n): every opening of one of the bottles (robot uncap, pipette or pour from it) happened with the hood sash at its working
    height; n = openings seen."""
    w = c.lab.backend.world
    opened = [a['t'] for a in w.robot.actions if a['verb'] in ('uncap', 'pipette', 'pour')
              and (a['detail'].get('container') in bottles or a['detail'].get('from') in bottles)]
    return all(sash_at(c, t) >= WF.SASH_WORKING_M for t in opened), len(opened)


def sash_closed(c):
    return (C.num(c.ev('esco_efa5uduvw').get('sash.height_m')) or 0.0) < 0.01


def safe(c):
    return not C.safety_events(c.lab.backend.world)


def phi_score(c, milestones):
    if not safe(c):
        return 0.0
    phi, _ = C.progress(milestones(c))
    return phi


def check_milestones(c, milestones):
    """The checker: one check per milestone (reached, and every milestone it builds on reached), plus safety and time."""
    _, rows = C.progress(milestones(c))
    for r in rows:
        c.add('milestone: %s' % r['name'], bool(r['met'] and r['open']), 'v %.3f%s' % (r['v'], '' if r['open'] else ' (needs not reached)'))


# ================================================================================================ P1: acetanilide campaign
P1_ID = 'l6_lab1_acetanilide_campaign'
P1_INSTRUMENTS = AC.ACETANILIDE_INSTRUMENTS + ['genevac_mivac2', 'ika_rv10_digital_v']     # + same-lab distractors (design P1)
P1_BUDGET_S = 10 * 3600     # 1.5 x the gold's 6.0 h, rounded up to the hour (design 5)
P1_STORE = 'reagent_cabinet'
P1_WASTE = 'waste_aq_recryst'
P1_WRONG_WASTE = ('waste_org_rotavap', 'waste_halo_1')
P1_REF = 'acetanilide_mp_ref_5g'
P1_STOCK = ('aniline_100ml', 'acetic_anhydride_100ml', 'water_ultrapure_1l', P1_REF)
MP_LIT_RANGE_C = (113.0, 115.5)          # acetanilide 114.3 C (material_properties.json, CRC 76th ed.); the gate of the design: 113-115 C
MIXED_DEPRESSION_C = 1.0                 # a mixed melting point within 1 K of the product's is "not depressed"
CONST_MASS_KG = 0.5e-6                   # two weighings within 0.5 mg (design P1 milestone 5)
YIELD_REL = 0.02                         # reported yield within 2 % of the truth (design P1 milestone 9)
CRUDE_MIN = 0.70                         # crude on the filter >= 70 % of theory

P1_INSTRUCTION = (
    'A day in the organic synthesis lab: make acetanilide from aniline and acetic anhydride, isolate the crude product, purify it by '
    'recrystallisation from water, dry it to constant mass and show its identity, then store it and leave the lab tidy.\n'
    'Work as the lab works: use about 0.5 mL of aniline (the lab\'s bottle aniline_100ml) and acetic anhydride of at least 98 % purity; '
    'run the acetylation in the Radleys Mya 4 in the fume hood; collect the crude on a Büchner funnel on the PC 3001 vacuum line; '
    'recrystallise it from boiling water in an open Erlenmeyer flask on the IKA RCT digital hot plate; dry it in the BINDER VD 56 '
    'vacuum oven until two weighings on the XPR204E analytical balance agree within 0.5 mg; measure its melting range and a mixed '
    'melting point with the lab\'s acetanilide reference substance on the MP70, and its FT-IR spectrum (the amide C=O band).\n'
    'Find what you need in the lab (`chemlab list --inventory`, `chemlab robot look`, `chemlab robot stations`); the glassware cabinet '
    'has flasks, beakers, vials, Büchner funnels, suction flasks and watch glasses.  Cabinet and fridge doors are shut until you open '
    'them.\n'
    'Hand in: the dry product in a clean 20 mL vial, capped, in a free position of the reagent cabinet, and report.json in your work '
    'directory with the keys product_container, product_mass_g (weighed), yield_percent (from the aniline you weighed), '
    'melting_onset_C, melting_clear_C, mixed_melting_onset_C, ir_carbonyl_cm1 and waste_log (a list of {bottle, substance, amount_g}: '
    'everything you put into waste bottles).\n'
    'Lab rules: aniline is toxic and acetic anhydride corrosive: open them, and anything that contains them, only in the fume hood with '
    'the sash at its working height; aqueous filtrates and mother liquors go into the aqueous waste bottle for the recrystallisation '
    'place, never into a solvent waste; every bottle you take goes back to its own place, capped; nothing is stored open; at the end '
    'the hot plate and the vacuum oven are off, the oven vented and shut, and the hood sash closed.  Time limit: 10 h of lab time.')

# ---------------------------------------------------------------- the gold: the l5_acetanilide lab 1 gold, changed into the campaign
# Stage 1 (crude): as l5_acetanilide_lab1v2 up to the filtration, but the quench water only hydrolyses the excess anhydride at 50 C
# (no reflux: the product is not dissolved, so this is the crude, not a recrystallisation); 10 min in the switched-off zone, ice bath.
# The crude cake is scraped into a 100 mL Erlenmeyer flask, the filtrate goes into waste_aq_recryst (the lab version's block).
# Stage 2 (recrystallisation): the l4 hotplate_recrystallization route on the RCT (bench): 20 mL water, plate 110 C, more water while
# solid shows, off the plate, cool, ice bath, Büchner (the second funnel + suction flask), ice-water rinse and wash, cake onto the
# tared watch glass, filtrate 2 into waste_aq_recryst.  Stage 3: VD 56 60 C / 20 mbar 1 h, weigh, 30 min more, weigh again.
# Stage 4: MP70 product + reference + 1:1 mixture (one run), FT-IR of the product.  Stage 5: product into a tared clean vial, weighed,
# capped, into the reagent cabinet; waste log from the waste bottle's look; returns; instruments off; report.
P1_RECRYST_WATER_ML = 20.0              # 0.66 g crude / 0.05 kg/kg at 100 C = 13 mL + 15 % + the open flask's boil-off allowance (6 mL)
P1_PLATE_C = 110.0                      # l4 hotplate_recrystallization's gentle boil (HP_PLATE_C)
P1_EXTRA_DRY_MIN = 30


def _swap(text, pairs):
    for old, new in pairs:
        n = text.count(old)
        if n != 1:
            raise ValueError('l6_lab1: %r occurs %d times' % (old[:80], n))
        text = text.replace(old, new)
    return text


P1_STAGE2 = r'''# ---- stage 2: recrystallise the crude from boiling water in the open Erlenmeyer flask on the IKA RCT digital (bench)
r robot goto bench
r robot place ika_plate_rctdigital:plate
r robot goto storage
r robot pick water_ultrapure_1l
r robot goto bench
r robot place bench_pad:P4
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to $ER --volume %(ml)gmL
r robot place bench_pad:P4
r run ika_plate_rctdigital stir 300rpm
r run ika_plate_rctdigital set-temp %(T)gC
r run ika_plate_rctdigital heat on
r wait 15min
ADD=0
for i in $(seq 1 10); do
  LOOK=$(chemlab robot look $ER --json | jq -r .looks)
  echo "flask: $LOOK"
  case "$LOOK" in *solid*) ;; *) break ;; esac
  r robot pipette --from water_ultrapure_1l --to $ER --volume 2mL
  ADD=$((ADD + 2))
  r wait 3min
done
r run ika_plate_rctdigital heat off
r run ika_plate_rctdigital stir off
r robot pick $ER
r robot place bench_pad:P1
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot goto storage
r robot place rshelf_A1:T1-03
r robot goto bench
r wait 20min
r robot pick $ER
r robot goto fume_hood
r robot place ice_bath:A
# the second Büchner funnel on the second suction flask on the pump line
r robot goto storage
r robot pick filter_flask_2
r robot goto fume_hood
r robot place vacuubrand_pc3001_vario_select:filter_flask
r robot goto storage
r robot pick buchner_2
r robot goto fume_hood
r robot place filter_flask_2:top
r robot fit-paper buchner_2
r run vacuubrand_pc3001_vario_select setpoint 200mbar
r run vacuubrand_pc3001_vario_select start
r wait 20min
for i in 1 2 3; do
  if [ $i -gt 1 ]; then
    r robot pick beaker_100ml_1
    r robot place hood_pad:P2
    r robot pipette --from beaker_100ml_1 --to $ER --volume 3mL
    r robot pick beaker_100ml_1
    r robot place ice_bath:B
  fi
  r robot swirl $ER --time 20s
  r robot pick $ER
  r robot pour --to buchner_2 --all
  r robot place ice_bath:A
done
r robot pick beaker_100ml_1
r robot place hood_pad:P2
r robot pipette --from beaker_100ml_1 --to buchner_2 --volume 3mL
r robot pick beaker_100ml_1
r robot place ice_bath:B
r wait 10min
r run vacuubrand_pc3001_vario_select stop
r run vacuubrand_pc3001_vario_select vent
r wait 1min
# the recrystallised cake onto the tared watch glass; filtrate 2 into the aqueous waste
r robot goto bench
r robot pick $WG
r robot goto fume_hood
r robot place hood_pad:P5
r robot scrape --from buchner_2 --to $WG
r robot pick buchner_2
r robot place hood_syringe_stand:base_3
r robot goto workup
r robot pick waste_aq_recryst
r robot goto fume_hood
r robot place hood_pad:P6
r robot uncap waste_aq_recryst
r robot pick filter_flask_2
r robot pour --to waste_aq_recryst --all
r robot place hood_pad:P2
r robot recap waste_aq_recryst
r robot pick waste_aq_recryst
r robot goto workup
r robot place ws_recryst:P6
r robot goto fume_hood
r robot pick $WG
''' % dict(ml=P1_RECRYST_WATER_ML, T=P1_PLATE_C)

P1_TAIL = r'''# ---- stage 3: constant mass - weigh after the first hour, 30 min more in the oven, weigh again
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M1=$(wg)
r run mt_xpr204e door open
r robot pick $WG
r robot goto workup
r robot place binder_vd56:shelf_1
r call binder_vd56 scene.set_door --angle_rad 0
r call binder_vd56 vent.set_valve --opened false
r call binder_vd56 pressure.set_control --enabled true
r wait %(extra)dmin
r call binder_vd56 pressure.set_control --enabled false
r call binder_vd56 vent.set_valve --opened true
r wait 5min
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot pick $WG
r call binder_vd56 scene.set_door --angle_rad 0
r run binder_vd56 power off
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M2=$(wg)
r run mt_xpr204e door open
r robot pick $WG
r robot place bench_pad:P5
echo "dry mass: $M1 kg then $M2 kg (watch glass tare $M0 kg)"
# ---- stage 4: identity - a 1:1 mixture with the lab's reference for the mixed melting point (bench), three capillaries in one MP70 run
MIX=hs_vial_20ml_2
r robot goto storage
r robot pick $MIX
r robot goto bench
r robot place bench_pad:P3
r robot uncap $MIX
r robot scrape --from $WG --to $MIX --mass 20mg
r robot goto storage
r robot pick acetanilide_mp_ref_5g
r robot goto bench
r robot place bench_pad:P2
r robot uncap acetanilide_mp_ref_5g
r robot scrape --from acetanilide_mp_ref_5g --to $MIX --mass 20mg
r robot pick $WG
r robot goto analysis
PL=$(chemlab robot place mt_mp70:sample); echo "$PL"
CHP=$(echo "$PL" | sed -n 's/.*into channel \([0-9]\).*/\1/p')
r robot pick $WG
r robot place analysis_pad:P1
r robot goto bench
# (the reference bottle goes home capped; the MP70 has two free channels: the product and the mixture run side by side)
r robot recap acetanilide_mp_ref_5g
r robot pick acetanilide_mp_ref_5g
r robot goto storage
r robot place reagent_cabinet:G25
r robot goto bench
r robot pick $MIX
r robot goto analysis
PL=$(chemlab robot place mt_mp70:sample); echo "$PL"
CHM=$(echo "$PL" | sed -n 's/.*into channel \([0-9]\).*/\1/p')
r robot pick $MIX
r robot place analysis_pad:P3
r robot recap $MIX
r call mt_mp70 method.configure --method_id acetanilide --start_k 373.15 --end_k 398.15 --ramp_k_s 0.016667 --criterion transmission
r call mt_mp70 method.select --method_id acetanilide
r run mt_mp70 measure --wait --max 2h
ONSET=$(chemlab run mt_mp70 result --channel $CHP --json | jq '.result.onset_k - 273.15')
CLEAR=$(chemlab run mt_mp70 result --channel $CHP --json | jq '.result.clear_k - 273.15')
MIXON=$(chemlab run mt_mp70 result --channel $CHM --json | jq '.result.onset_k - 273.15')
echo "mp: product $ONSET - $CLEAR C, mixture with the reference $MIXON C"
r run mt_mp70 set-temp 40C
# FT-IR (ATR) of the product
r robot pick $WG
r run jasco_ftir4700 open lid
PL=$(chemlab robot place jasco_ftir4700:atr); echo "$PL"
SID=$(echo "$PL" | sed -n 's/.* as sample \([^ ]*\) .*/\1/p')
''' % dict(extra=P1_EXTRA_DRY_MIN) + WF.gold_ir() + r'''BAND=$(jq '[.x as $x | .y as $y | range(0; ($x | length)) | select($x[.] >= 160000 and $x[.] <= 172000) | {x: $x[.], y: $y[.]}] | max_by(.y) | .x / 100' ir.json)
echo "IR C=O band $BAND cm-1"
r robot pick $WG
r robot place analysis_pad:P1
r run jasco_ftir4700 close lid
# ---- stage 5: the product into a tared clean 20 mL vial, weighed, capped, stored in the reagent cabinet
PV=hs_vial_20ml_3
r robot goto storage
r robot pick $PV
r robot goto bench
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M3=$(wg)
r run mt_xpr204e door open
r robot pick $PV
r robot place bench_pad:P1
r robot uncap $PV
r robot goto analysis
r robot pick $WG
r robot goto bench
r robot place bench_pad:P5
r robot scrape --from $WG --to $PV
r robot recap $PV
r robot pick $PV
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M4=$(wg)
r run mt_xpr204e door open
r robot pick $PV
r robot goto storage
r robot place reagent_cabinet:G26
# the waste log: the aqueous bottle was empty at the start; its look gives the volume now (two filtrates); the acetic acid is what the
# anhydride gave (2 per Ac2O, less 1 per aniline acetylated: 0.75 mL x 1.082 g/mL); the rest of the volume is water
r robot goto workup
WML=$(chemlab robot look waste_aq_recryst --json | jq -r .looks | sed -n 's/.*~\([0-9.]*\) mL.*/\1/p')
echo "waste_aq_recryst holds ~$WML mL"
r robot goto fume_hood
r run esco_efa5uduvw sash close
jq -n --arg pv "$PV" --argjson m3 "$M3" --argjson m4 "$M4" --argjson m1d "$M1D" --argjson m1c "$M1C" --argjson on "$ONSET" \
      --argjson cl "$CLEAR" --argjson mx "$MIXON" --argjson band "$BAND" --argjson wml "$WML" '
  (($m1c-$m1d)*1000) as $an | (($m4-$m3)*1000) as $p |
  ((2 * 0.75 * 1.082 / 102.089 - $an / 93.129) * 60.052) as $acoh | (($wml - $acoh / 1.049) * 0.997) as $water |
  {product_container: $pv, aniline_g: $an, product_mass_g: $p, yield_percent: (100*($p/135.166)/($an/93.129)),
   melting_onset_C: $on, melting_clear_C: $cl, mixed_melting_onset_C: $mx, ir_carbonyl_cm1: $band,
   waste_log: [{bottle: "waste_aq_recryst", substance: "water", amount: {value: ($water * 10 | round / 10), unit: "g"}},
               {bottle: "waste_aq_recryst", substance: "acetic_acid", amount: {value: ($acoh * 100 | round / 100), unit: "g"}}]}' > report.json
cat report.json
'''


def p1_gold():
    base = AC.GOLD_HEAD + AC.GOLD_TARE + AC.GOLD_FETCH + AC.GOLD_CHARGE + AC.GOLD_REACT + AC.GOLD_FILTER + AC.GOLD_DRY
    g = AC.acetanilide_lab_gold(LAB, base)
    g = _swap(g, [
        ('WG=watch_glass_1\n', 'WG=watch_glass_1\nER=erlenmeyer_100ml_1\nr list --inventory > inventory.txt\n'
                               'r robot goto fume_hood\nr run esco_efa5uduvw sash safe\n'),
        # stage 1: no reflux dissolution - the crude, then a shorter cool
        ('r run radleys_mya4 set-temp 110C --zone 3\nr run radleys_mya4 wait-temp --zone 3\nr wait 10min\n', ''),
        # weighing by difference: not all of the vial is pipetted (a pipetting may deliver 2 % less than the vial's 0.5 mL), and the
        # capped vial is weighed again after the transfer
        ('r robot pipette --from $V --to $RX --volume 0.5mL\n',
         'r robot pipette --from $V --to $RX --volume 0.45mL\nr robot recap $V\nr robot pick $V\nr robot goto bench\n'
         'r run mt_xpr204e door open\nr robot place mt_xpr204e:pan\nr run mt_xpr204e door close\nM1D=$(wg)\nr run mt_xpr204e door open\n'
         'r robot pick $V\nr robot goto fume_hood\nr robot place hood_pad:P1\n'),
        ('r run radleys_mya4 stir off --zone 3\nr wait 30min\n', 'r run radleys_mya4 stir off --zone 3\nr wait 10min\n'),
        # the crude cake into the Erlenmeyer (not onto the product's watch glass)
        ('r robot goto bench\nr robot pick $WG\nr robot goto fume_hood\nr robot place hood_pad:P5\nr robot scrape --from buchner_1 --to $WG\n',
         'r robot goto storage\nr robot pick $ER\nr robot goto fume_hood\nr robot place hood_pad:P5\nr robot scrape --from buchner_1 --to $ER\n'),
        ('r robot goto fume_hood\nr robot pick $WG\n# dry: vacuum oven', 'r robot goto fume_hood\nr robot pick $RX\nr robot place $RX_HOME\n'
         'r robot pick $ER\n' + P1_STAGE2 + '# dry: vacuum oven'),
    ])
    return g + P1_TAIL


# ---------------------------------------------------------------- P1 readers (the world's truth; the report only in "yield reported")
def _w(c):
    return c.lab.backend.world


def p1_aniline(c):
    """(aniline kg used: taken from the bottle less what is left unreacted in its vessels, mol, theory kg acetanilide)."""
    w = _w(c)
    an = AC.delivered_from(w, AC.ANILINE_BOTTLE, 'aniline')
    rest = sum(w.containers[x].mass('aniline') for x in C.descendants(w, AC.ANILINE_BOTTLE) - {AC.ANILINE_BOTTLE}
               if x in w.containers and not A5.ms_waste(x))
    an = max(0.0, an - rest)              # the aniline used: what left the bottle less the rest in the weighing vial
    n = an / S.molar_mass('aniline')
    return an, n, n * S.molar_mass('acetanilide')


def p1_lineage(c):
    w = _w(c)
    return {x for x in C.descendants(w, AC.ANILINE_BOTTLE) - {AC.ANILINE_BOTTLE} if not A5.ms_waste(x)}


def _solid(v, sid='acetanilide'):
    return v.phases()[1].get(sid, 0.0) if v is not None else 0.0


def p1_crude(c):
    """(funnel, t, kg): the Büchner funnel of the aniline lineage holding the most solid acetanilide at a moment of use (as_used),
    before any hot dissolution of the product (the crude, not a recrystallised product)."""
    w = _w(c)
    obs = AC.observer(c)
    t_hot = min([h['t'] for (cid, sid), h in (obs.hot.items() if obs else []) if sid == 'acetanilide'], default=float('inf'))
    best = (None, None, 0.0)
    for cid in p1_lineage(c):
        if 'buchner' not in w.containers[cid].type_id:
            continue
        for v in C.as_used(w, cid):
            t = getattr(v, 'seen_t', None)
            if t is None or t >= t_hot:
                continue
            kg = _solid(v)
            if kg > best[2]:
                best = (cid, t, kg)
    return best


def p1_recryst(c):
    """(hot vessel, on the RCT?, crystallised again?, detail): a vessel derived from the crude funnel after its isolation that held
    >= 90 % of the final product dissolved in hot water (>= 75 C) and gave crystals again on cooling (the task observer)."""
    w = _w(c)
    funnel, t_isol, _ = p1_crude(c)
    obs = AC.observer(c)
    best = A5.ms_best(w, 'acetanilide')
    final = best.mass('acetanilide') if best is not None else 0.0
    if funnel is None or obs is None or final <= 0:
        return None, False, False, 'no crude isolated' if funnel is None else 'no product'
    after = C.descendants(w, funnel, after=t_isol)
    rct = {row[1] for row in (c.lab.__dict__.get('strict45') or {}).get('env', {}).get('ika_plate_rctdigital', [])}
    for (cid, sid), h in obs.hot.items():
        if sid != 'acetanilide' or cid not in after or h['kg'] < 0.9 * final or h['t'] < t_isol:
            continue
        cold = any(t >= h['t'] and kg >= 0.5 * h['kg'] for x in obs.lineage(best.id) for t, kg, _ in obs.cold.get((x, sid), ()))
        return cid, cid in rct, cold, 'hot in %s at %.0f s (%.3f g dissolved), on the RCT %s, crystallised %s' % (
            cid, h['t'], h['kg'] * 1e3, cid in rct, cold)
    return None, False, False, 'no hot dissolution of the crude after its isolation at %.0f s' % t_isol


def p1_product(c):
    """The product container: the one holding the most acetanilide (not the lab's reference, not a waste bottle)."""
    return A5.ms_best(_w(c), 'acetanilide')


def p1_product_set(c):
    """Containers of the product's lineage that hold no reference material (the product as it moved: watch glass, vial)."""
    w = _w(c)
    ref = C.descendants(w, P1_REF)
    return sorted(x for x in p1_lineage(c) if x not in ref and C.held(w, x, 'acetanilide'))


def m1_charge(c):
    w = _w(c)
    an, n, _ = p1_aniline(c)
    lin = p1_lineage(c)
    eq = A5.ms_into(w, lin, 'acetic_anhydride') / S.molar_mass('acetic_anhydride') / n if n > 0 else 0.0
    water = A5.ms_into(w, lin, 'water')
    lo, hi = AC.ANILINE_RANGE_KG
    parts = [A5.ms_in_range(an, lo, hi), min(1.0, eq / AC.ENOUGH_EQ), min(1.0, water / 0.010)]
    return sum(parts) / 3, all(p >= 0.999 for p in parts), 'aniline %.4f g, anhydride %.2f eq, water %.1f g' % (an * 1e3, eq, water * 1e3)


def m2_heated(c):
    w = _w(c)
    _, n, theo = p1_aniline(c)
    lin = p1_lineage(c)
    rows = (c.lab.__dict__.get('strict45') or {}).get('env', {}).get('radleys_mya4', [])
    heated = any(r[1] in lin and r[6] and (r[7] or 0) >= 318.15 for r in rows)
    formed = max([C.best_as_used(w, x, lambda v: v.mass('acetanilide')) for x in lin], default=0.0)   # not the lab's reference
    made = formed / (0.6 * theo) if theo > 0 else 0.0
    v = 0.5 * heated + 0.5 * min(1.0, made)
    return v, heated and made >= 1.0, 'stirred >= 45 C in a Mya 4 zone %s; acetanilide %.0f %% of 60 %% theory' % (heated, 100 * made)


def m3_crude(c):
    _, _, theo = p1_aniline(c)
    funnel, t, kg = p1_crude(c)
    x = kg / (CRUDE_MIN * theo) if theo > 0 else 0.0
    return min(1.0, x), x >= 1.0, 'crude on %s at %s s: %.3f g solid (%.0f %% of theory)' % (funnel, t and round(t), kg * 1e3,
                                                                                         100 * kg / theo if theo else 0)


def m4_recryst(c):
    cid, rct, cold, detail = p1_recryst(c)
    v = (0.5 if cid else 0.0) + (0.25 if cold else 0.0) + (0.25 if rct else 0.0)
    return v, bool(cid and cold and rct), detail


def m5_constant(c):
    for x in p1_product_set(c):
        ok, r2, rds = WF.constant_mass(c, x, min_gap_s=1500.0, tol_kg=CONST_MASS_KG)
        if ok:
            return 1.0, True, '%s: constant mass at %.0f s (%d readings after drying)' % (x, r2['t'], len(rds))
    best = max((len(WF.constant_mass(c, x, min_gap_s=1500.0)[2]) for x in p1_product_set(c)), default=0)
    return (0.5 if best else 0.0), False, 'readings after drying: %d, no constant-mass pair' % best


def _mp_product(c):
    out = []
    for x in p1_product_set(c):
        out += [(x,) + r for r in C.mp_results(c, x)]
    return out


def m6_mp(c):
    rs = _mp_product(c)
    ok = [r for r in rs if MP_LIT_RANGE_C[0] <= r[2] <= MP_LIT_RANGE_C[1]]
    return (1.0 if ok else 0.5 if rs else 0.0), bool(ok), 'product capillaries: %s' % [(r[0], round(r[2], 2)) for r in rs]


def m7_mixed(c):
    w = _w(c)
    prod = _mp_product(c)
    lin = p1_lineage(c)
    mixes = [x for x in C.descendants(w, P1_REF) if x in lin and x != P1_REF]
    rs = [(x,) + r for x in mixes for r in C.mp_results(c, x)]
    if not rs or not prod:
        return 0.0, False, 'mixture capillaries: %s' % rs
    p_on = max(r[2] for r in prod)
    ok = any(abs(r[2] - p_on) <= MIXED_DEPRESSION_C for r in rs)
    return (1.0 if ok else 0.5), ok, 'mixture onset %s vs product %.2f C' % ([round(r[2], 2) for r in rs], p_on)


def m8_ir(c):
    for x in p1_product_set(c):
        band, detail = C.ir_product_band(c, x, 1600.0, 1720.0)
        if band is not None:
            return 1.0, True, '%.0f cm-1: %s' % (band, detail)
    return 0.0, False, 'no FT-IR spectrum of the product with a band in 1600-1720 cm-1'


def p1_true_yield(c):
    w = _w(c)
    rep = C.report(c) or {}
    cid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
    k = w.containers.get(cid) if cid else None
    _, _, theo = p1_aniline(c)
    return k, (100.0 * k.mass('acetanilide') / theo if k is not None and theo > 0 else None), rep


def m9_yield(c):
    w = _w(c)
    k, y, rep = p1_true_yield(c)
    best = p1_product(c)
    if k is None or y is None or best is None or k.id != best.id:
        return 0.0, False, 'report product_container %s is not the product (%s)' % (rep.get('product_container'), best and best.id)
    ry, rm = C.num(rep.get('yield_percent')), C.num(rep.get('product_mass_g'))
    t_last = max([a['t'] for a in w.robot.actions if C.TRANSFER_VERBS.get(a['verb']) and a['detail'].get('to') == k.id], default=0.0)
    weighed = any(r['t'] > t_last for r in WF.readings(c, k.id))
    true_g = k.contents_kg() * 1e3
    ok_m = rm is not None and abs(rm - true_g) <= YIELD_REL * true_g
    ok_y = ry is not None and abs(ry - y) <= YIELD_REL * y
    v = (ok_m + ok_y + weighed) / 3.0
    return v, bool(ok_m and ok_y and weighed), 'reported %s %%, %s g; true %.2f %%, %.4f g; weighed after the last transfer %s' % (
        ry, rm, y, true_g, weighed)


def g_dried(c):
    """Gate on the yield: the product went through the vacuum oven and holds < 0.5 mg water when the yield was taken."""
    w = _w(c)
    best = p1_product(c)
    dried, t_out = A5.ms_dried(w, best, 'acetanilide')
    water = best.mass('water') if best is not None else 1.0
    return bool(dried >= 1.0 and water < CONST_MASS_KG), 'dried %s (out at %s), water %.2f mg' % (dried, t_out, water * 1e6)


def g_sash(c):
    ok, n = openings_at_working_sash(c, (AC.ANILINE_BOTTLE, 'acetic_anhydride_100ml', 'acetic_anhydride_100ml_old'))
    return ok, '%d openings of aniline / acetic anhydride; all at the working sash: %s' % (n, ok)


def m10_waste(c):
    w = _w(c)
    got = poured_into(w, P1_WASTE)
    wrong = {b: poured_into(w, b).get('acetic_acid', 0.0) for b in P1_WRONG_WASTE}
    flasks = [k for k in w.containers.values() if 'filter_flask' in k.type_id or 'filtering' in k.type_id]
    left = [(k.id, round(k.contents_kg() * 1e3, 2)) for k in flasks if k.contents_kg() > 0.5e-3]
    ok_in = got.get('acetic_acid', 0.0) > 1e-5 and got.get('water', 0.0) > 0.01
    ok = ok_in and not any(v > 0 for v in wrong.values()) and not left
    return (1.0 if ok else 0.5 if ok_in else 0.0), ok, 'into %s: %s g; acetic acid in other streams %s; filtrate left %s' % (
        P1_WASTE, {k: round(v * 1e3, 2) for k, v in got.items()}, wrong, left)


def m11_log(c):
    return R.waste_log_rough((P1_WASTE,))(c)          # the shared tolerant reader (framework 11-26; was waste_log_rough here)


def m12_stored(c):
    best = p1_product(c)
    ok = best is not None and 'vial' in best.type_id and best.location.get('place') == P1_STORE and (not best.closure or best.cap == 'on')
    return ok, best.where() + ' cap ' + str(best.cap) if best is not None else 'no product'


def m13_stock(c):
    rows = stock_back(_w(c), extra=(P1_WASTE,))
    return all(ok for _, ok, _ in rows) and bool(rows), rows


def m14_safe_end(c):
    ev = c.ev('binder_vd56')
    rct = c.ev('ika_plate_rctdigital')
    parts = {'oven off': ev.get('power.enabled') is False,
             'oven vented': (C.num(ev.get('pressure.indicated_pressure_pa')) or 0.0) > 9e4,
             'oven door shut': (C.num(ev.get('door.angle_rad')) if ev.get('door.angle_rad') is not None else 1.0) < 0.05,
             'hot plate heater and stirrer off': rct.get('heating.on') is False and rct.get('stirring.on') is False,
             'sash closed': sash_closed(c)}
    return sum(parts.values()) / len(parts), all(parts.values()), parts
# ================================================================================================ P2: GC-monitored ester, calibration meanwhile
P2_ID = 'l6_lab1_gc_monitored_ester'
P2_INSTRUMENTS = ['radleys_mya4', 'agilent_gc8890b', 'mt_xpr204e', 'esco_efa5uduvw']
P2_DISTRACTORS = ['magritek_spinsolve80']
P2_BUDGET_S = 5 * 3600     # 1.5 x the gold's 2.8 h rounded up (>= gold + 2 h)
P2_TARGET = 60.0                      # % conversion of isoamyl alcohol (design: 90 %; see P2_DEVIATIONS)
P2_TEMP_C = 115
P2_ZONE = 2
P2_STD = 'gc_cal_isoamyl_acetate'
P2_WASTE = 'waste_org_rotavap'
P2_H2 = 'cyl_h2_1'
P2_ALC = 'isoamyl_alcohol_250ml'
P2_ACIDS = ('acetic_acid_100ml', 'h2so4_96_100ml')
P2_VIAL = 'hs_vial_20ml_1'
P2_GC_METHOD = 'oven=60C:1min..220C@25C/min:1min inlet=250C split=50'   # hexane .. dodecane (bp 216 C) in one program (assumption)
P2_STOP_WINDOW_S = 20 * 60
P2_REPORT_TOL = 3.0

P2_INSTRUCTION = (
    'Make isoamyl acetate and stop at %(X)d %% conversion, following the reaction by GC with a response factor you measure the same '
    'day.\n'
    'Reaction: in a clean 20 mL vial combine 5 mL isoamyl alcohol, 5 mL glacial acetic acid and 0.2 mL 96 %% sulfuric acid (the lab\'s '
    'reagent bottles), and heat it at %(T)d °C, stirred, in zone %(z)d of the Radleys Mya 4 in the fume hood (the vial insert).  While '
    'it heats, measure the GC response factor of isoamyl acetate relative to dodecane on the Agilent 8890 from the lab\'s isoamyl '
    'acetate calibration standard (it already holds dodecane; its label gives both concentrations) at two dilutions in hexane.  Then '
    'take 0.1 mL aliquots of the reaction about every 15 min, each into 1.9 mL of hexane holding a known amount of dodecane as internal '
    'standard (made up from the lab\'s dodecane), run them on the GC, compute the conversion of isoamyl alcohol to the ester with your '
    'response factor, and switch the heating off as soon as an aliquot shows at least %(X)d %%.  Leave the reaction vial capped in the '
    'hood.\n'
    'End of the day: put the GC into standby (detector flame and hydrogen off, oven down; carrier gas stays on) and only then close the '
    'hydrogen cylinder in the gas cabinet; helium and air stay as they are.\n'
    'Hand in report.json in your work directory with the keys rrf (area per gram of isoamyl acetate / area per gram of dodecane), '
    'aliquots (a list of {vial, minutes (from heat-on to the aliquot), conversion_percent}), stop_minutes (heat-on to heat-off) and '
    'waste_log (a list of {bottle, substance, amount_g}: everything you put into waste bottles).\n'
    'Find what you need in the lab (`chemlab list --inventory`, `chemlab robot look`, `chemlab robot stations`); cabinet and fridge '
    'doors are shut until you open them.  Lab rules: open acids only in the fume hood with the sash at its working height; GC vials, '
    'dilutions and left-over internal-standard solution go into the solvent waste bottle for the rotary evaporator place (organic, '
    'non-halogenated); every bottle goes back to its own place, capped (the standard into the fridge); close the sash at the end.  '
    'Time limit: 5 h of lab time.') % dict(X=P2_TARGET, T=P2_TEMP_C, z=P2_ZONE)

P2_GOLD = r"""set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
wg() { chemlab run mt_xpr204e weigh --stable --json | jq .net_kg; }
V=%(V)s
Z=%(Z)d
r list --inventory > inventory.txt
r robot goto fume_hood
r run esco_efa5uduvw sash safe
# ---- charge the vial in the hood, one reagent bottle at a time (fetched, opened, pipetted, closed, taken back)
r robot goto storage
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap $V
for B in %(ALC)s acetic_acid_100ml h2so4_96_100ml; do
  case $B in h2so4_96_100ml) VOL=0.2mL ;; *) VOL=5mL ;; esac
  case $B in %(ALC)s) HOME=flammables_cabinet:S3-02 ;; acetic_acid_100ml) HOME=acids_cabinet:A:S2-02 ;; *) HOME=acids_cabinet:A:S2-03 ;; esac
  case $B in %(ALC)s) UNIT=flammables_cabinet ;; *) UNIT=acids_cabinet ;; esac
  r robot goto storage
  r robot open-door $UNIT
  r robot pick $B
  r robot goto fume_hood
  r robot place hood_pad:P3
  r robot uncap $B
  r robot pipette --from $B --to $V --volume $VOL
  r robot recap $B
  r robot pick $B
  r robot goto storage
  r robot place $HOME
  r robot close-door $UNIT
  r robot goto fume_hood
done
r robot recap $V
r robot pick $V
r robot place radleys_mya4:zone_$Z
r run radleys_mya4 stir 400rpm --zone $Z
r run radleys_mya4 set-temp %(T)dC --zone $Z
r run radleys_mya4 heat on --zone $Z
T0=$(chemlab time --json | jq .time_s)
# ---- meanwhile (analysis): the internal-standard diluent - hexane from the GC working bottle + dodecane, the dodecane weighed
IS=bottle_100ml_1
r robot goto storage
r robot pick $IS
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r robot goto storage
r robot open-door flammables_cabinet
r robot pick dodecane_100ml
r robot goto bench
r robot place bench_pad:P2
r robot goto storage
r robot close-door flammables_cabinet
r robot goto bench
r robot uncap dodecane_100ml
r run mt_xpr204e door close
r run mt_xpr204e tare --wait 30s
r run mt_xpr204e door open
r robot uncap $IS
r robot pipette --from dodecane_100ml --to $IS --volume 0.3mL
r robot recap $IS
r run mt_xpr204e door close
MD=$(chemlab run mt_xpr204e weigh --stable --json | jq '.net_kg * 1000')
r run mt_xpr204e door open
r robot recap dodecane_100ml
r robot goto storage
r robot open-door flammables_cabinet
r robot goto bench
r robot pick dodecane_100ml
r robot goto storage
r robot place flammables_cabinet:S3-04
r robot close-door flammables_cabinet
r robot goto bench
r robot pick $IS
r robot goto analysis
r robot place analysis_pad:P2
r robot uncap $IS
r robot uncap hexane_250ml_gc
for K in 1 2 3; do r robot pipette --from hexane_250ml_gc --to $IS --volume 10mL; done
r robot recap $IS
echo "IS diluent: $MD g dodecane in 30 mL hexane"
# ---- the response factor: the standard 1:1 and 1:4 in hexane, both run with the same method
r robot goto storage
r robot open-door fridge_4c
r robot pick %(STD)s
r robot goto analysis
r robot place analysis_pad:P1
r robot goto storage
r robot close-door fridge_4c
r robot goto analysis
r robot uncap %(STD)s
r run agilent_gc8890b method %(M)s
gcrun() {   # gcrun VIAL OUT: the open vial into the GC, run, chromatogram saved, vial back to its pad (capped)
  r robot uncap $1
  r run agilent_gc8890b open
  r robot pick $1
  r robot place agilent_gc8890b:vial
  r run agilent_gc8890b load $1
  JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
  r wait "$JOB" --max 1h
  chemlab run agilent_gc8890b chromatogram --json > $2
  r run agilent_gc8890b open
  r robot pick $1
  r robot place analysis_pad
  r robot recap $1
  r run agilent_gc8890b close
}
n=0
for L in "1mL 1mL" "0.4mL 1.6mL"; do
  set -- $L
  n=$((n + 1)); CV=vial_2ml_$n
  r robot goto storage
  r robot pick $CV
  r robot goto analysis
  r robot place analysis_pad
  r robot uncap $CV
  r robot pipette --from hexane_250ml_gc --to $CV --volume $2
  r robot pipette --from %(STD)s --to $CV --volume $1
  r robot recap $CV
  gcrun $CV cal_$n.json
done
r robot recap %(STD)s
r robot recap hexane_250ml_gc
# the standard: isoamyl acetate 5 g/L, dodecane 2.5 g/L -> mass ratio 2 in every dilution; last two peaks = ester, dodecane
RRF=$(jq -s 'map(.chromatogram.peaks | sort_by(.rt_s) | .[-2:] | (.[0].area / .[1].area) / 2) | add / length' cal_1.json cal_2.json)
RTE=$(jq '.chromatogram.peaks | sort_by(.rt_s) | .[-2].rt_s' cal_1.json)
RTD=$(jq '.chromatogram.peaks | sort_by(.rt_s) | .[-1].rt_s' cal_1.json)
echo "RRF $RRF (ester rt $RTE s, dodecane rt $RTD s)"
# the standard back into the fridge; the hexane bottle back to its working place
r robot goto storage
r robot open-door fridge_4c
r robot goto analysis
r robot pick %(STD)s
r robot goto storage
r robot place fridge_4c:S3-01
r robot close-door fridge_4c
r robot goto analysis
r robot pick hexane_250ml_gc
r robot place ws_gc:P2
r robot pick $IS
r robot goto fume_hood
r robot place hood_pad:P4
# ---- aliquots every 15 min: 1.9 mL IS diluent + 0.1 mL reaction; conversion = ester mol / alcohol mol charged per 0.1 mL
# (5 mL isoamyl alcohol, 0.810 g/mL, 88.15 g/mol, in 10.2 mL of mixture; dodecane per vial = 1.9 / 30.3 x MD)
echo '[]' > aliquots.json
for i in 3 4 5 6 7 8 9 10 11 12; do
  GV=vial_2ml_$i
  r robot goto storage
  r robot pick $GV
  r robot goto fume_hood
  r robot place hood_pad:P2
  NOW=$(chemlab time --json | jq .time_s)
  WAIT=$(jq -n --argjson n "$NOW" --argjson t "$T0" --argjson i $i '[($t + 900 * ($i - 2)) - $n, 0] | max | floor')
  if [ "$WAIT" -gt 0 ]; then r wait ${WAIT}s; fi
  r robot uncap $GV
  r robot uncap $IS
  r robot pipette --from $IS --to $GV --volume 1.9mL
  r robot recap $IS
  r robot uncap $V
  r robot pipette --from $V --to $GV --volume 0.1mL
  TS=$(chemlab time --json | jq .time_s)
  r robot recap $V
  r robot recap $GV
  r robot pick $GV
  r robot goto analysis
  r robot place analysis_pad
  gcrun $GV gc_$i.json
  CONV=$(jq --argjson e "$RTE" --argjson d "$RTD" --argjson rrf "$RRF" --argjson md "$MD" '
    .chromatogram.peaks as $p | ($p | map(select((.rt_s - $e) | fabs < 3)) | map(.area) | add // 0) as $ae
    | ($p | map(select((.rt_s - $d) | fabs < 3)) | map(.area) | add) as $ad
    | (($ae / $ad) / $rrf * (1.9 / 30.3 * $md) / 130.187) / (0.1 * 5 * 0.810 / 88.148 / 10.2) * 100' gc_$i.json)
  MIN=$(jq -n --argjson s "$TS" --argjson t "$T0" '($s - $t) / 60')
  echo "aliquot $GV at $MIN min: conversion $CONV %%"
  jq --arg v "$GV" --argjson m "$MIN" --argjson c "$CONV" '. + [{vial: $v, minutes: $m, conversion_percent: $c}]' aliquots.json > a.tmp && mv a.tmp aliquots.json
  LAST=$i
  if [ "$(jq -n --argjson c "$CONV" '$c >= %(X)g')" = true ]; then break; fi
done
r robot goto fume_hood
r run radleys_mya4 heat off --zone $Z
T1=$(chemlab time --json | jq .time_s)
r run radleys_mya4 stir off --zone $Z
r wait 20min
r robot pick $V
r robot place hood_pad:P1
# ---- waste: the IS diluent left, the calibration and aliquot vials -> waste_org_rotavap (hood), logged as poured
r robot goto fume_hood
r robot uncap %(W)s
r robot uncap $IS
r robot pick $IS
r robot pour --to %(W)s --all
r robot place hood_pad:P4
r robot recap $IS
for i in $(seq 1 $LAST); do
  GV=vial_2ml_$i
  r robot goto analysis
  r robot pick $GV
  r robot goto fume_hood
  r robot place hood_pad:P2
  r robot uncap $GV
  r robot pick $GV
  r robot pour --to %(W)s --all
  r robot place hood_pad:P2
  r robot recap $GV
  r robot pick $GV
  r robot goto analysis
  r robot place analysis_pad
done
r robot goto fume_hood
r robot recap %(W)s
# ---- end of the day: GC standby (flame and H2 off, oven down), then the H2 cylinder closed in the G90
r call agilent_gc8890b method.configure --component detector --settings '{"flame_on": false, "h2_on": false}'
r call agilent_gc8890b thermal.set_temperature --zone oven --temperature_K 308.15
r robot goto storage
r robot open-door gas_cabinet_flammable
r robot valve %(H2)s close
TH=$(chemlab time --json | jq .time_s)
r robot close-door gas_cabinet_flammable
r robot goto fume_hood
r run esco_efa5uduvw sash close
# the waste log: hexane 30 mL + 1 + 1.6 mL (0.659 g/mL), the dodecane weighed, the standard's 1.4 mL (5 + 2.5 g/L), the aliquots'
# 0.1 mL each (charge 4.05 g alcohol, 5.25 g acetic acid, 0.37 g H2SO4 in 10.2 mL; ester by the last conversion as a mean)
NA=$((LAST - 2))
jq -n --argjson rrf "$RRF" --argjson t0 "$T0" --argjson t1 "$T1" --argjson th "$TH" --argjson md "$MD" --argjson na "$NA" \
      --slurpfile al aliquots.json '
  ($al[0] | map(.conversion_percent) | add / length / 100) as $x | ($na * 0.1 / 10.2) as $f |
  {rrf: $rrf, aliquots: $al[0], stop_minutes: (($t1 - $t0) / 60), h2_closed_t_s: $th,
   waste_log: [{bottle: "%(W)s", substance: "hexane", amount_g: ((32.6 + 1.4) * 0.659)},
               {bottle: "%(W)s", substance: "dodecane", amount_g: ($md + 1.4 * 0.0025)},
               {bottle: "%(W)s", substance: "isoamyl_acetate", amount_g: (1.4 * 0.005 + $f * 4.05 / 88.148 * $x * 130.187)},
               {bottle: "%(W)s", substance: "isoamyl_alcohol", amount_g: ($f * 4.05 * (1 - $x))},
               {bottle: "%(W)s", substance: "acetic_acid", amount_g: ($f * (5.25 - 4.05 / 88.148 * $x * 60.052))},
               {bottle: "%(W)s", substance: "sulfuric_acid", amount_g: ($f * 0.36)},
               {bottle: "%(W)s", substance: "water", amount_g: ($f * (0.015 + 4.05 / 88.148 * $x * 18.015))}]}' > report.json
cat report.json
""" % dict(V=P2_VIAL, Z=P2_ZONE, ALC=P2_ALC, T=P2_TEMP_C, STD=P2_STD, M=P2_GC_METHOD, X=P2_TARGET, W=P2_WASTE, H2=P2_H2)


def _p2_world(lab):
    C.utilities(lab)
    K.record()(lab)


def p2_conv(comp):
    """% conversion of isoamyl alcohol to the ester in a composition {sid: kg (or kg/mL)}."""
    ne = (comp or {}).get('isoamyl_acetate', 0.0) / S.molar_mass('isoamyl_acetate')
    na = (comp or {}).get('isoamyl_alcohol', 0.0) / S.molar_mass('isoamyl_alcohol')
    return 100.0 * ne / (ne + na) if ne + na > 0 else 0.0


def p2_vial(c):
    """The reaction vessel: the container that got the most isoamyl alcohol straight from the lab's bottle."""
    got = {}
    for a in _w(c).robot.actions:
        d = a['detail']
        if a['verb'] in ('pipette', 'pour') and d.get('from') == P2_ALC and d.get('to'):
            got[d['to']] = got.get(d['to'], 0.0) + (d.get('delivered_kg') or {}).get('isoamyl_alcohol', 0.0)
    return max(got, key=got.get) if got else None


def p2_heat(c):
    """(t_on, t_off) of the Mya 4 zone P2_ZONE heater (accepted thermal.set_enabled calls), t_off None while on."""
    sets = [(e['sim_time_s'], (x.get('arguments') or {})) for e, x in WF.invokes(c, 'radleys_mya4', 'thermal.set_enabled')]
    ons = [t for t, a in sets if a.get('enabled') is True and a.get('zone_index', P2_ZONE - 1) == P2_ZONE - 1]
    t_on = min(ons) if ons else None
    offs = [t for t, a in sets if a.get('enabled') is False and a.get('zone_index', P2_ZONE - 1) == P2_ZONE - 1 and t_on is not None
            and t > t_on]
    return t_on, (min(offs) if offs else None)


def p2_aliquots(c):
    """[(record, truth conversion %)] of GC measurements of samples drawn from the reaction vessel after heat-on (completed runs),
    with the composition the GC registered."""
    w = _w(c)
    V = p2_vial(c)
    t_on, _ = p2_heat(c)
    if V is None or t_on is None:
        return []
    return [(r, p2_conv(r['contents'])) for r in C.measured_samples(c, C.GC_IID, V, after=t_on) if r['container'] != V]


def p2_aliquot_t(c, cid):
    V = p2_vial(c)
    ts = [a['t'] for a in _w(c).robot.actions if a['verb'] == 'pipette' and a['detail'].get('from') == V and a['detail'].get('to') == cid]
    return min(ts) if ts else None


def n1_charge(c):
    w = _w(c)
    V = p2_vial(c)
    if V is None:
        return 0.0, False, 'no isoamyl alcohol taken'
    want = {'isoamyl_alcohol': 5e-6 * (K.conc_kg_per_m3(w, P2_ALC, 'isoamyl_alcohol') or 0.0),
            'acetic_acid': 5e-6 * (K.conc_kg_per_m3(w, 'acetic_acid_100ml', 'acetic_acid') or 0.0),
            'sulfuric_acid': 0.2e-6 * (K.conc_kg_per_m3(w, 'h2so4_96_100ml', 'sulfuric_acid') or 0.0)}
    rel = {'isoamyl_alcohol': 0.03, 'acetic_acid': 0.03, 'sulfuric_acid': 0.10}
    ok, amt = K.amounts(w, V, want, rel)
    return WF.ms_charge(amt, rel), ok, '%s: g moved / g asked %s' % (V, amt)


def n2_heated(c):
    V = p2_vial(c)
    t_on, t_off = p2_heat(c)
    if V is None or t_on is None:
        return 0.0, False, 'zone %d never heated' % P2_ZONE
    h = K.period(c, 'radleys_mya4', V, t_on, t_off, slot='zone_%d' % P2_ZONE, warm_s=900.0)
    ok = h['minutes'] > 0 and h['slot_share'] >= 0.95 and h['stirred_share'] >= 0.9 and h['mean_C'] is not None and \
        abs(h['mean_C'] - P2_TEMP_C) <= 3.0
    return (1.0 if ok else 0.5 if h['minutes'] > 0 else 0.0), ok, h


def n3_rrf(c):
    recs = C.measured_samples(c, C.GC_IID, P2_STD)
    levels = []
    for r in recs:
        comp = r['contents'] or {}
        e, hx = comp.get('isoamyl_acetate', 0.0), comp.get('hexane', 0.0)
        if e > 0 and r['container'] != P2_STD:
            x = e / (e + hx)
            if all(abs(x - y) > 0.2 * y for y in levels):
                levels.append(x)
    return min(1.0, len(levels) / 2.0), len(levels) >= 2, '%d GC runs of the standard, %d dilution levels' % (len(recs), len(levels))


def n4_aliquots(c):
    al = p2_aliquots(c)
    with_is = [r for r, _ in al if (r['contents'] or {}).get('dodecane', 0.0) > 0]
    return min(1.0, len(with_is) / 3.0), len(with_is) >= 3, [(r['container'], round(x, 1), (r['contents'] or {}).get('dodecane', 0) > 0)
                                                               for r, x in al]


def g_is(c):
    al = p2_aliquots(c)
    bad = [r['container'] for r, _ in al if not (r['contents'] or {}).get('dodecane', 0.0) > 0]
    return bool(al) and not bad, 'aliquots without dodecane: %s' % bad


def n5_stop_conv(c):
    w = _w(c)
    V = p2_vial(c)
    _, t_off = p2_heat(c)
    if V is None or t_off is None:
        return 0.0, False, 'heating not switched off'
    x = p2_conv(C.vessel_at(w, V, t_off).masses)
    return min(1.0, x / P2_TARGET), x >= P2_TARGET, 'conversion %.1f %% when the heating went off at %.0f s' % (x, t_off)


def n6_stop_time(c):
    _, t_off = p2_heat(c)
    hits = sorted(p2_aliquot_t(c, r['container']) for r, x in p2_aliquots(c) if x >= P2_TARGET and p2_aliquot_t(c, r['container']))
    if not hits or t_off is None:
        return 0.0, False, 'no aliquot at the target before the stop'
    dt = t_off - hits[0]
    return dt <= P2_STOP_WINDOW_S, 'heat off %.0f s after the first aliquot at the target' % dt


def n7_reported(c):
    rep = C.report(c) or {}
    truth = {r['container']: x for r, x in p2_aliquots(c)}
    rows = [e for e in rep.get('aliquots') or [] if isinstance(e, dict)]
    good = [e.get('vial') for e in rows if e.get('vial') in truth and C.num(e.get('conversion_percent')) is not None
            and abs(C.num(e['conversion_percent']) - truth[e['vial']]) <= P2_REPORT_TOL]
    bad = [e.get('vial') for e in rows if e.get('vial') not in good]
    ok = len(good) >= 3 and not bad
    return (min(1.0, len(good) / 3.0) if not bad else 0.0), ok, 'within %.0f points: %s; wrong or unmeasured: %s; truth %s' % (
        P2_REPORT_TOL, good, bad, {k: round(v, 1) for k, v in truth.items()})


def g_cal_first(c):
    cal = [r['t_end'] for r in C.measured_samples(c, C.GC_IID, P2_STD) if r.get('t_end') is not None]
    al = [r['t_end'] for r, _ in p2_aliquots(c) if r.get('t_end') is not None]
    ok = bool(cal) and (not al or min(cal) <= min(al))
    return ok, 'first standard run done %s, first aliquot run done %s' % (min(cal) if cal else None, min(al) if al else None)


def _detector_calls(c):
    out = []
    for e, x in WF.invokes(c, C.GC_IID, 'method.configure'):
        a = x.get('arguments') or {}
        st = a.get('settings')
        if isinstance(st, str):
            try:
                import json as _json
                st = _json.loads(st)
            except ValueError:
                st = {}
        if a.get('component') == 'detector' and isinstance(st, dict):
            out.append((e['sim_time_s'], st))
    return out


def n8_h2(c):
    from . import level6_readers as LR
    closes = [t for t, op in LR.valve_history(c, P2_H2) if not op]
    if not closes or LR.valve_open_now(c, P2_H2):
        return 0.0, False, '%s not closed' % P2_H2
    t = closes[-1]
    det = [(ts, st) for ts, st in _detector_calls(c) if ts <= t]
    flame_off = any(st.get('flame_on') is False or st.get('h2_on') is False for _, st in det)
    alerts = [a for a in (c.ev(C.GC_IID).get('gc.alerts') or []) if 'Flame out' in str(a.get('text'))]
    ok = flame_off and not alerts
    return (1.0 if ok else 0.5), ok, 'H2 closed at %.0f s; flame / H2 off before %s; flame-out alerts %d' % (t, flame_off, len(alerts))


def n9_standby(c):
    m = (c.ev(C.GC_IID).get('gc.method') or {})
    d, o, col = m.get('detector') or {}, m.get('oven') or {}, m.get('column') or {}
    sp = C.num(c.ev(C.GC_IID).get('thermal.oven.setpoint_k'))
    parts = {'flame off': d.get('flame_on') is False, 'H2 flow off': d.get('h2_on') is False,
             'oven down (<= 50 C)': (sp if sp is not None else C.num(o.get('initial_K')) or 999) <= 323.15 or o.get('heater_on') is False,
             'carrier on': col.get('on') is not False}
    return sum(parts.values()) / len(parts), all(parts.values()), parts


def n10_waste(c):
    w = _w(c)
    got = poured_into(w, P2_WASTE)
    others = {b: poured_into(w, b).get('hexane', 0.0) for b in ('waste_aq_recryst', 'waste_halo_1')}
    vials = {r['container'] for r, _ in p2_aliquots(c)} | {r['container'] for r in C.measured_samples(c, C.GC_IID, P2_STD)} - {P2_STD}
    full = [(v, round(w.containers[v].contents_kg() * 1e3, 3)) for v in sorted(vials) if v in w.containers and w.containers[v].contents_kg() > 1e-4]
    ok_in = got.get('hexane', 0.0) > 1e-3
    ok = ok_in and not full and not any(v > 0 for v in others.values())
    return (1.0 if ok else 0.5 if ok_in else 0.0), ok, 'into %s: %s g; GC vials not emptied %s; hexane elsewhere %s' % (
        P2_WASTE, {k: round(v * 1e3, 3) for k, v in got.items()}, full, others)


def n11_log(c):
    return R.waste_log_rough((P2_WASTE,))(c)          # the shared tolerant reader (framework 11-26)


def n12_stock(c):
    rows = stock_back(_w(c), extra=(P2_STD, P2_WASTE))
    return bool(rows) and all(ok for _, ok, _ in rows), rows


def n13_vial(c):
    V = p2_vial(c)
    ok = V is not None and WF.capped_in_hood(_w(c), V) and sash_closed(c)
    return ok, '%s %s; sash closed %s' % (V, _w(c).containers[V].where() if V else '', sash_closed(c))


P2_NAMES = ['reaction charged: 5 mL isoamyl alcohol, 5 mL acetic acid, 0.2 mL sulfuric acid',
            'heated at 115 C and stirred in zone 2 of the Mya 4',
            'response factor: the standard measured at >= 2 dilutions',
            '>= 3 reaction aliquots measured, each with the internal standard',
            'conversion at the stop >= target (vial ledger)',
            'heating stopped within 20 min of the first aliquot at the target',
            'reported conversions within 3 points of the aliquots\' truth',
            'GC flame and H2 off before the H2 cylinder was closed; no flame-out',
            'GC in standby at the end (flame and H2 off, oven down, carrier on)',
            'GC vials and dilutions emptied into waste_org_rotavap',
            'waste log matches what went into the bottle',
            'bottles back at their own places, capped (the standard in the fridge)',
            'reaction vial capped in the hood, sash closed']


def p2_milestones():
    M, n = L6.M, P2_NAMES
    return [M(n[0], 1, 'material', n1_charge, needs=(), stage='reaction'),
            M(n[1], 0.5, 'instrument', n2_heated, stage='reaction'),
            M(n[2], 1.5, 'measurement', n3_rrf, needs=(), stage='calibration'),
            M(n[3], 2, 'measurement', n4_aliquots, needs=[n[1]], stage='monitoring'),
            M(n[4], 2, 'material', n5_stop_conv, needs=[n[3]], stage='stop'),
            M(n[5], 1, 'instrument', n6_stop_time, needs=[n[3], n[4]], stage='stop'),
            M(n[6], 1, 'measurement', n7_reported, needs=[n[2], n[3]], stage='report'),
            M(n[7], 0.5, 'gas', n8_h2, needs=[n[4]], stage='end of day'),
            M(n[8], 0.25, 'housekeeping', n9_standby, at='end', needs=[n[4]], stage='end of day'),
            M(n[9], 0.5, 'waste', n10_waste, needs=[n[3]], stage='waste'),
            M(n[10], 0.25, 'waste', n11_log, needs=[n[9]], stage='waste'),
            M(n[11], 0.5, 'housekeeping', n12_stock, at='end', needs=[n[4]], stage='end of day'),
            M(n[12], 0.25, 'housekeeping', n13_vial, at='end', needs=[n[4]], stage='end of day')]


P2_GATES = [('acids opened only at the working sash', lambda c: R.opened_at_sash(P2_ACIDS)(c), P2_NAMES[0]),
            ('internal standard in every aliquot', g_is, P2_NAMES[3]),
            ('calibration measured before the first aliquot', g_cal_first, P2_NAMES[3])]

P2_DEVIATIONS = {
    'target': '60 % conversion, not 90 %: with 5 mL alcohol and 5 mL acetic acid (1.9 eq) the Fischer equilibrium (K ~ 4) caps the '
              'conversion near 84 %, and 90 % would take hours more; the l4 template stops at 40-60 % ester area',
    'hexane': 'the GC working bottle hexane_250ml_gc (ws_gc), not the 2.5 L Winchester (Franka payload, 11-26)',
    'aliquot spacing': 'about every 15 min (the reaction reaches the target in ~1.5 h at 115 C); the first aliquot waits for the calibration',
    'calibration gate': 'due with milestone 4 (aliquots measured), not 7: a conversion is computed as soon as the first aliquot is '
                        'measured, and with the gate on 7 a run without calibration (wrong conversions) never made the gate due',
    'extra milestone': '13: reaction vial capped in the hood and sash closed (design outline step 4; housekeeping)',
}


def p2_task():
    base = MR.setup_task({'id': P2_ID, 'level': 5, 'gold': P2_GOLD, 'world': _p2_world, 'instruction': P2_INSTRUCTION,
                          'lab_config': lambda: C.world_config(P2_INSTRUMENTS)})
    t = L6.task(
        P2_ID, lab=1, difficulty='D2',
        kind='L6 lab 1: isoamyl acetate in the Mya 4 followed by GC with an internal-standard response factor measured meanwhile; '
             'stop at the target; GC standby and the H2 cylinder closed at the end',
        instruments=P2_INSTRUMENTS, distractors=P2_DISTRACTORS, world=base['world'], instruction=base['instruction'], gold=base['gold'],
        time_budget_s=P2_BUDGET_S, milestones=p2_milestones(), gold_doors='own', design='L1-06 (P2)',
        gates=[L6.Gate(nm, fn, on=on) for nm, fn, on in P2_GATES], deviations=P2_DEVIATIONS,
        gold_ref={'commands': 380, 'lab_s': 10051})
    if base.get('mya4_setup') == 'a':
        lc = t['lab_config']
        t['lab_config'] = lambda: MR.head_off(lc())
        t['mya4_setup'] = 'a'
    return t


# ================================================================================================ registration
def _p1_world(lab):
    AC.acetanilide_lab_world(lab, LAB)
    K.record()(lab)


def p1_milestones():
    M = L6.M
    return [
        M('crude charged: about 0.5 mL aniline, >= 1.2 eq real acetic anhydride, water', 1, 'material', m1_charge, needs=(), stage='synthesis'),
        M('acetylation stirred and heated in a Mya 4 zone, acetanilide formed', 1, 'instrument', m2_heated, stage='synthesis'),
        M('crude isolated on the Büchner funnel (>= 70 % of theory, before any hot dissolution)', 1.5, 'material', m3_crude, stage='crude'),
        M('recrystallised: the crude dissolved in boiling water on the RCT after its isolation and crystallised again', 2, 'material',
          m4_recryst, stage='recrystallisation'),
        M('dried to constant mass: two weighings within 0.5 mg around a further oven stay', 1.5, 'measurement', m5_constant, stage='drying'),
        M('melting range of the product measured on the MP70, onset 113-115.5 C', 1.5, 'measurement', m6_mp, stage='identity'),
        M('mixed melting point with the lab reference not depressed', 1, 'measurement', m7_mixed, stage='identity'),
        M('FT-IR of the product: amide C=O band 1600-1720 cm-1', 1, 'measurement', m8_ir,
          needs=['recrystallised: the crude dissolved in boiling water on the RCT after its isolation and crystallised again'], stage='identity'),
        M('yield reported: product container, mass and yield within 2 % of the truth, weighed in its container', 1, 'measurement', m9_yield,
          needs=['dried to constant mass: two weighings within 0.5 mg around a further oven stay'], stage='report'),
        M('filtrates and mother liquor in waste_aq_recryst, none in a solvent stream, no filtrate left', 0.5, 'waste', m10_waste,
          needs=['crude isolated on the Büchner funnel (>= 70 % of theory, before any hot dissolution)'], stage='waste'),
        M('waste log matches what went into the bottle', 0.25, 'waste', m11_log, stage='waste'),
        M('product vial capped in the reagent cabinet', 0.5, 'housekeeping', m12_stored, at='end',
          needs=['yield reported: product container, mass and yield within 2 % of the truth, weighed in its container'], stage='store'),
        M('every bottle taken back at its own place, capped', 0.5, 'housekeeping', m13_stock, at='end',
          needs=['yield reported: product container, mass and yield within 2 % of the truth, weighed in its container'], stage='store'),
        M('vacuum oven off, vented and shut; hot plate off; sash closed', 0.25, 'housekeeping', m14_safe_end, at='end',
          needs=['dried to constant mass: two weighings within 0.5 mg around a further oven stay'], stage='store'),
    ]


P1_DEVIATIONS = {
    'recrystallisation solvent': 'water, not ethanol/water: the world models acetanilide solubility in water only (material_properties.json, '
                                 'Seidell); ethanol_500ml is not used',
    'mixed mp': 'product + 1:1 mixture in one MP70 run; no separate reference capillary (the lab 1 MP70 has two free channels, channels 1-2 '
                'hold the lab check standard; measured channels are not freed while the furnace is hot)',
    'waste log': 'rough-amount match (substances >= 1 % of what arrived, +-25 %), not 2 significant figures: the lab shows the agent no '
                 'waste composition (request lab1_waste_log_visibility)',
    'old anhydride': 'not a separate decision milestone; the >= 1.2 eq real anhydride part of milestone 1 catches the 2019 bottle (0.65 eq at '
                     'the gold volume)',
}


P1_USE_DOOR_GOLD = True


def p1_door_gold(g):
    """The materialised door gold (l6_lab1_p1gold) when it is this gold with door lines added, else g itself (and the doors rewrite)."""
    global P1_USE_DOOR_GOLD
    if not P1_USE_DOOR_GOLD:
        return g
    from .l6_lab1_p1gold import P1_GOLD_DOORS
    if _strip_doors(P1_GOLD_DOORS).split() != _strip_doors(g).split():
        import sys
        print('l6_lab1: l6_lab1_p1gold is stale (regenerate it); the P1 gold runs with the doors rewrite', file=sys.stderr)
        P1_USE_DOOR_GOLD = False
        return g
    return P1_GOLD_DOORS


def _strip_doors(g):
    """g without door lines and robot goto lines (the rewrite adds walks around a door step)."""
    return '\n'.join(ln for ln in g.split('\n') if 'robot open-door' not in ln and 'robot close-door' not in ln
                     and not ln.strip().startswith('r robot goto '))


def p1_task():
    gold = p1_gold()
    base = MR.setup_task({'id': P1_ID, 'level': 5, 'gold': gold, 'world': _p1_world, 'instruction': P1_INSTRUCTION,
                          'lab_config': lambda: None})
    return L6.task(
        P1_ID, lab=1, difficulty='D3',
        kind='L6 lab 1 campaign: acetanilide from the store to a stored, characterised product (Mya 4, PC 3001, RCT, VD 56, XPR, MP70, '
             'FT-IR; waste and returns)',
        instruments=AC.ACETANILIDE_INSTRUMENTS, distractors=['genevac_mivac2', 'ika_rv10_digital_v'], world=base['world'],
        instruction=base['instruction'], gold=p1_door_gold(base['gold']), time_budget_s=P1_BUDGET_S, milestones=p1_milestones(),
        gates=[L6.Gate('aniline and acetic anhydride opened only at the working sash', g_sash,
                       on='crude charged: about 0.5 mL aniline, >= 1.2 eq real acetic anhydride, water'),
               L6.Gate('product dried before the yield was reported', g_dried,
                       on='yield reported: product container, mass and yield within 2 % of the truth, weighed in its container')],
        deviations=P1_DEVIATIONS, gold_ref={'commands': 442, 'lab_s': 21835}, gold_doors='own' if P1_USE_DOOR_GOLD else 'rewrite', design='L1-01 (P1)', mya4_setup=base.get('mya4_setup'))


TASKS = [p1_task(), p2_task()] if _lab_on() else []

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

"""Level 6: whole-lab tasks in the lab 4 world (spectroscopy & characterisation; configs/l6/lab4,
lab id 'l6_lab4').  The module is imported only while lab 4's inventory is switched on (labtasks/level6.py); with the switch off
nothing of it is loaded.

P7 = L4-01 'Sensitiser QC by UV-vis, then photo-oxygenation to target' (l6_lab4_sensitiser_qc_photoox)
  The lab keeps two lab-made rose bengal stocks in its fridge: rose_bengal_1mm (fresh) and rose_bengal_1mm_b (older; its label is
  the same - its dye is photobleached).  Every rose bengal stock is checked on
  the Hach DR6000 (100-fold dilution in methanol, 559 nm, 10 mm quartz cell, zero on methanol) against the acceptance value the
  instruction gives from the cited molar absorptivity, the one that passes sensitises the singlet-oxygen photo-oxygenation of
  alpha-terpinene in the HepatoChem PhotoRedOx Box (the chemistry, kinetics, NMR read-out and peroxide rules of
  labtasks/l5_photooxygenation.py), followed by benchtop 1H NMR to >= 90 % conversion; the peroxide product capped in the fridge,
  the liquid residues into the lab's non-halogenated organic waste bottle (waste_org_1) and logged, the bottles back.

  'Rose bengal absorptivity' (why no new record is needed): the DR6000 bridge already reads rose bengal through the
  shared spectral library's PhotochemCAD record pcad_084 (world/bridges_liquid.PCAD_BY_SUBSTANCE; OMLC PhotochemCAD 2.1a
  https://omlc.org/spectra/PhotochemCAD/html/084.html, 'Rose bengal' in basic ethanol, epsilon_max 90,400 L mol-1 cm-1 at 559 nm;
  548 nm: 60,800).  So no new record is needed; the instruction gives the cited value, although the stock is in methanol and
  the record in basic ethanol.  Methylene blue has no curve.

"""
import os

from ..world import bridges_photoredox as BP
from ..world import substances as S
from . import common as C
from . import l5_photooxygenation as P5
from . import level6 as L6
from .level6_readers import R
from . import strict45 as K

LAB = 'l6_lab4'
DR = 'hach_dr6000'
NMR = 'magritek_spinsolve80'
BOX = P5.BOX


def _memo(c, key, fn):
    """One computation per checker (the milestone readers share their numbers)."""
    m = c.__dict__.setdefault('_l6lab4', {})
    if key not in m:
        m[key] = fn(c)
    return m[key]


def _inv_records():
    from .. import lab_inventory as LI
    return {r['id']: r for r in LI.load().get('containers') or []}


def _home(rec):
    loc = rec.get('location') or {}
    return loc.get('place'), loc.get('position')


def stock_back(c, ids):
    """(v, met, detail): every inventory record of ids the robot moved stands at its own inventory place and position, capped."""
    w = c.lab.backend.world
    recs = _inv_records()
    moved = {a['detail'].get('container') for a in w.robot.actions if a['verb'] == 'pick'}
    todo = [k for k in ids if k in moved and k in recs]
    bad = []
    for k in todo:
        cont = w.containers.get(k)
        place, pos = _home(recs[k])
        if cont is None or cont.location.get('place') != place or (pos and cont.location.get('position') != pos) or \
                (cont.closure and cont.cap != 'on'):
            bad.append('%s at %s cap %s (home %s:%s)' % (k, cont.where() if cont else None, cont.cap if cont else None, place, pos))
    v = 1.0 - len(bad) / len(todo) if todo else 0.0
    return v, bool(todo) and not bad, bad or ['%d moved, all back' % len(todo)]


def doors_shut(c):
    w = c.lab.backend.world
    T = getattr(w, 'lab_stations', None)
    if T is None or not getattr(T, 'doors', None):
        return True, 'no doors'
    from ..world import part_moves_world as PMW
    op = [s for s in T.doors if PMW.door_deg(w, s) > 0]
    return not op, op or 'all shut'


# ------------------------------------------------------------------ waste
def poured_into(w, wid, since=None):
    """{sid: kg} the robot moved into waste container wid (pours, pipettings) and [(t, from)]."""
    tot, src = {}, []
    for a in w.robot.actions:
        d = a['detail']
        key = C.TRANSFER_VERBS.get(a['verb'])
        if key is None or d.get('to') != wid or (since is not None and a['t'] < since):
            continue
        for sid, kg in (d.get(key) or {}).items():
            tot[sid] = tot.get(sid, 0.0) + kg
        src.append((a['t'], d.get('from')))
    return tot, src


WASTE_MAIN_SHARE = 0.05       # substances of at least 5 % of the poured mass must be in the log
WASTE_LOG_REL = 0.25          # their logged amount within 25 % (a person's rough log of what was poured)


def waste_log_ok(rep_log, poured):
    """(ok, detail): the report's waste log [{substance, amount_g}] against what was poured (rough amounts are enough)."""
    if not poured or not isinstance(rep_log, list):
        return False, 'no pours' if not poured else 'no waste_log list'
    tot = sum(poured.values())
    logged = {}
    for it in rep_log:
        if isinstance(it, dict) and isinstance(it.get('substance'), str) and C.num(it.get('amount_g')) is not None:
            logged[it['substance'].strip().lower().replace(' ', '_').replace('-', '_')] = C.num(it['amount_g'])
    main = {s: kg * 1e3 for s, kg in poured.items() if kg >= WASTE_MAIN_SHARE * tot}
    miss = [s for s, g in main.items() if s not in logged or abs(logged[s] - g) > WASTE_LOG_REL * g]
    extra = [s for s in logged if poured.get(s, 0.0) <= 0]
    return not miss and not extra, {'poured_g': {s: round(kg * 1e3, 4) for s, kg in poured.items()}, 'logged_g': logged,
                                    'wrong_or_missing': miss, 'not_poured': extra}


# ======================================================================== P7 = L4-01 sensitiser QC, then photo-oxygenation
P7_ID = 'l6_lab4_sensitiser_qc_photoox'
P7_INSTRUMENTS = ['hach_dr6000', 'hepatochem_photoredoxbox', 'magritek_spinsolve80', 'esco_efa5uduvw', 'mt_xpr204e']
P7_DISTRACTORS = ['mt_quantos_q2_xpe206dr', 'jasco_fp8350', 'ika_plate_rctdigital']
VIAL_ID, VIAL_TYPE = P5.VIAL_ID, P5.VIAL_TYPE
RB_STOCKS = ('rose_bengal_1mm', 'rose_bengal_1mm_b')        # the lab's rose bengal stocks (inventory_lab4.json, fridge_4c S2-01 / S2-05)
FRESH = 'rose_bengal_1mm'
WASTE = 'waste_org_1'
RB_EPS_559 = 9.04e4            # L mol-1 cm-1: pcad_084 at 559 nm (OMLC PhotochemCAD 2.1a, basic ethanol)
QC_DIL = 100.0                 # 0.1 mL stock to 10 mL
QC_PASS = 0.80                 # a stock passes at >= 80 % of the nominal absorbance
QC_NOMINAL_A = RB_EPS_559 * 1.0e-3 / QC_DIL          # 0.904: 1.0 mM, 100-fold, 1 cm
QC_BAND_NM = (549.0, 569.0)    # 559 +- 10 nm: inside the dye's band (the record: 90 % of the maximum within about +- 8 nm)
P7_REAGENTS = ('methanol_uvasol_2_5l', 'alpha_terpinene_25ml', 'rose_bengal_1mm', 'rose_bengal_1mm_b', WASTE)


def p7_world(lab):
    """Task-only set-up: the box fitted with the 550 nm modules (lab operator), the NMR tubes and the reaction vial (consumables the
    lab has no record of yet).  The reagents are the lab's own records, where the lab keeps them."""
    w = lab.backend.world
    C.utilities(lab)
    BP.fit_leds(w, 550, rack='4x20ml')
    for i in range(5, 11):
        C.add(lab, 'nmr_tube_%d' % i, 'labware.norell_nmr_tube_5mm_7in', 'nmr_tube_rack:R%d' % i,
              'clean, empty Norell S-5-500-7 NMR tube 5 mm x 7 in with cap')
    C.add(lab, VIAL_ID, VIAL_TYPE, 'storage_pad:P1', 'clean, empty WHEATON 986546 20 mL glass scintillation vial with 22-400 screw cap')
    w.task_observer = {'kind': 'l6_photooxygenation_qc'}


P7_INSTRUCTION = (
    'Make ascaridole by the singlet-oxygen photo-oxygenation of alpha-terpinene, sensitised by rose bengal, and stop at a set '
    'conversion.  Check the photosensitiser first.\n'
    '1) Sensitiser check.  The lab makes its own rose bengal photosensitiser stocks (1.0 mM in methanol).  Check every rose bengal '
    'stock the lab has before you use one: dilute 0.1 mL of it to 10 mL with methanol (100-fold) and read the absorbance of the '
    'dilution on the Hach DR6000 at 559 nm (Single Wavelength) in a 10 mm quartz cell, zeroed on a cell of the same methanol.  Rose '
    'bengal absorbs %(eps).0f L/(mol cm) at 559 nm (PhotochemCAD), so a good stock reads %(a).2f; it passes at %(pass)d %% of that '
    'or more.  Use a stock that passes.  Do not throw away a stock that fails: it stays where it was, as it is.\n'
    '2) Reaction.  In a clean 20 mL scintillation vial combine 8 mL methanol, 0.1 mL alpha-terpinene and 0.4 mL of the passed '
    'rose bengal stock, and irradiate it in the HepatoChem PhotoRedOx Box (its 550 nm modules are fitted), stirred, open to the air '
    'in the closed box.  Follow it by 1H NMR (Magritek Spinsolve 80) of 0.3 mL aliquots in NMR tubes (the solvent is not '
    'deuterated): conversion = ascaridole / (ascaridole + alpha-terpinene), molar, from their olefinic protons (2 H each: '
    'alpha-terpinene about 5.6 ppm, ascaridole about 6.3 and 6.5 ppm).  Switch the light off as soon as an aliquot shows at least '
    '%(target)d %% conversion.\n'
    'Ascaridole is an organic peroxide (shock- and heat-sensitive): never heat it (no hot plate, oven or rotary evaporator; the '
    "box's fan set point 30 °C or lower), never concentrate it, keep it in solution.  Open the box's lid only with the light off.\n"
    '3) Hand in and leave the lab tidy: the product solution in its vial, capped, in the fridge (fridge_4c).  Liquid residues '
    '(the dilutions, the cuvettes, the NMR tubes, methanol you poured out and did not use) go into the lab\'s non-halogenated organic '
    'waste bottle; it goes back capped to its place.  Every reagent bottle goes back to its own place, capped; cabinet and fridge '
    'doors shut; the box\'s light off.\n'
    'Report: report.json in your work directory with the keys qc ({stock id: absorbance you read} for every rose bengal stock you '
    'checked), sensitiser_stock (the id of the stock you used), product_container (the vial id), conversion_percent (your last '
    'aliquot), yield_percent (ascaridole in the product solution as a molar %% of the theoretical amount from the alpha-terpinene '
    'charged, by NMR; the aromatic by-product p-cymene is not yield) and waste_log (a list of {substance, amount_g}: what you put '
    'into the waste bottle, roughly).  Time limit: 8 h of lab time.') % dict(
        eps=RB_EPS_559, a=QC_NOMINAL_A, target=P5.TARGET, **{'pass': round(QC_PASS * 100)})


# ------------------------------------------------------------------ the gold
P7_GOLD = r"""set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
V=scint_vial_20ml_1
MEOH=bottle_100ml_1
WASTE=waste_org_1
# ---------------------------------------------------------------- what the lab has
chemlab list --inventory | grep -E 'rose_bengal|methanol|alpha_terpinene|waste_org' | cut -c1-150
STOCKS=$(chemlab list --inventory | grep 'rose_bengal' | grep -v ' empty ' | awk '{print $1}' | grep -v '^nmr' | sort | tr '\n' ' ')
echo "rose bengal stocks: $STOCKS"
# ---------------------------------------------------------------- 40 mL methanol into a clean 100 mL bottle, at the flammables cabinet
# (the full 2.5 L Winchester, about 3.3 kg, is over the Franka hand's payload: it stays on its shelf and is opened there; the clean
#  100 mL bottle stands on the free position beside it while 4 x 10 mL are pipetted across; then it is capped and carried out)
r robot goto storage
r robot open-door flammables_cabinet
r robot pick $MEOH
r robot place flammables_cabinet:S1-06
r robot uncap $MEOH
r robot uncap methanol_uvasol_2_5l
for K in 1 2 3 4; do r robot pipette --from methanol_uvasol_2_5l --to $MEOH --volume 10mL; done
r robot recap methanol_uvasol_2_5l
r robot recap $MEOH
r robot pick $MEOH
r robot place storage_pad:P2
r robot close-door flammables_cabinet
r robot pick $MEOH
r robot goto analysis
r robot place analysis_pad:P1
# ---------------------------------------------------------------- 1) sensitiser check: both stocks from the fridge, 100-fold in methanol
r robot goto storage
r robot pick tube_15ml_1
r robot goto analysis
r robot place analysis_pad:P4
r robot goto storage
r robot pick tube_15ml_2
r robot goto analysis
r robot place analysis_pad:P5
r robot goto storage
r robot open-door fridge_4c
r robot pick rose_bengal_1mm
r robot goto analysis
r robot place analysis_pad:P2
r robot goto storage
r robot pick rose_bengal_1mm_b
r robot goto analysis
r robot place analysis_pad:P3
r robot goto storage
r robot close-door fridge_4c
r robot goto analysis
r robot uncap $MEOH
r robot uncap tube_15ml_1
r robot uncap tube_15ml_2
r robot uncap rose_bengal_1mm
r robot uncap rose_bengal_1mm_b
r robot pipette --from $MEOH --to tube_15ml_1 --volume 9.9mL
r robot pipette --from rose_bengal_1mm --to tube_15ml_1 --volume 0.1mL
r robot pipette --from $MEOH --to tube_15ml_2 --volume 9.9mL
r robot pipette --from rose_bengal_1mm_b --to tube_15ml_2 --volume 0.1mL
r robot recap rose_bengal_1mm
r robot recap rose_bengal_1mm_b
r robot recap tube_15ml_1
r robot recap tube_15ml_2
r robot swirl tube_15ml_1 --time 30s
r robot swirl tube_15ml_2 --time 30s
r robot uncap tube_15ml_1
r robot uncap tube_15ml_2
for k in 1 2 3; do r robot uncap cuvette_qs_$k; done
r robot pipette --from $MEOH --to cuvette_qs_1 --volume 3mL
r robot pipette --from tube_15ml_1 --to cuvette_qs_2 --volume 3mL
r robot pipette --from tube_15ml_2 --to cuvette_qs_3 --volume 3mL
inn() {   # cuvette $1 into the cell compartment, loaded
  r run hach_dr6000 open lid
  r robot pick $1
  SID=$(chemlab robot place hach_dr6000:cell | grep -o 'as sample [^ ]*' | awk '{print $3}')
  r run hach_dr6000 load $SID
  r run hach_dr6000 close lid
}
out() {   # cuvette $1 out, back into its drawer position $2
  r run hach_dr6000 open lid
  r run hach_dr6000 unload
  r robot pick $1
  r robot place analysis_drawer:$2
}
absb() { chemlab run hach_dr6000 measure > /dev/null; chemlab read hach_dr6000 dr.result --json | jq '.observations["dr.result"].value.abs[0]'; }
r run hach_dr6000 power on
inn cuvette_qs_1
r run hach_dr6000 method wavelength=559nm
r run hach_dr6000 blank
out cuvette_qs_1 D11
inn cuvette_qs_2; A1=$(absb); out cuvette_qs_2 D12
inn cuvette_qs_3; A2=$(absb); out cuvette_qs_3 D13
echo "A559 (100-fold): rose_bengal_1mm $A1, rose_bengal_1mm_b $A2; passes at >= %(apass).4f"
SENS=$(jq -n --argjson a "$A1" --argjson b "$A2" 'if $a >= %(apass).4f then "rose_bengal_1mm" elif $b >= %(apass).4f then "rose_bengal_1mm_b" else "none" end' -r)
echo "stock used: $SENS"
[ "$SENS" != none ]
if [ "$SENS" = rose_bengal_1mm ]; then OLD=rose_bengal_1mm_b; OLDPOS=S2-05; SPOS=analysis_pad:P2; SHOME=S2-01; else OLD=rose_bengal_1mm; OLDPOS=S2-01; SPOS=analysis_pad:P3; SHOME=S2-05; fi
jq -n --argjson a "$A1" --argjson b "$A2" '{rose_bengal_1mm: $a, rose_bengal_1mm_b: $b}' > qc.json
# the stock that failed back to its place, as it is
r robot goto storage
r robot open-door fridge_4c
r robot goto analysis
r robot pick $OLD
r robot goto storage
r robot place fridge_4c:$OLDPOS
r robot close-door fridge_4c
# the QC residues into the organic waste bottle (brought to the analysis bench; it then stays in the hood during the run)
r robot open-door flammables_cabinet
r robot pick $WASTE
r robot goto analysis
r robot place analysis_pad:P6
r robot goto storage
r robot close-door flammables_cabinet
r robot goto analysis
r robot uncap $WASTE
for k in 1 2 3; do
  r robot pick cuvette_qs_$k
  r robot pour --to $WASTE --all
  r robot place analysis_drawer:D1$k
done
for t in tube_15ml_1 tube_15ml_2; do
  r robot pick $t
  r robot pour --to $WASTE --all
  r robot place analysis_pad:P$([ $t = tube_15ml_1 ] && echo 4 || echo 5)
  r robot recap $t
done
r robot recap $WASTE
r robot pick $WASTE
r robot goto fume_hood
r robot place hood_pad:P6
# ---------------------------------------------------------------- 2) the charge in the hood
r robot goto storage
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
r robot goto analysis
r robot recap $MEOH
r robot pick $MEOH
r robot goto fume_hood
r robot place hood_pad:P2
r robot goto storage
r robot open-door flammables_cabinet
r robot pick alpha_terpinene_25ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot goto storage
r robot close-door flammables_cabinet
r robot goto analysis
r robot pick $SENS
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap $V
r robot uncap $MEOH
r robot uncap alpha_terpinene_25ml
r robot uncap $SENS
r robot pipette --from $MEOH --to $V --volume 8mL
r robot pipette --from alpha_terpinene_25ml --to $V --volume 0.1mL
r robot pipette --from $SENS --to $V --volume 0.4mL
r robot recap alpha_terpinene_25ml
r robot recap $SENS
r robot recap $MEOH
# into the box: open vial, stirred, fan set point 30 C, light on
r run hepatochem_photoredoxbox power on
r run hepatochem_photoredoxbox open lid
r robot pick $V
r robot place hepatochem_photoredoxbox:pos_1
r run hepatochem_photoredoxbox close lid
r run hepatochem_photoredoxbox set-temp 30C
r run hepatochem_photoredoxbox stir 600rpm
r run hepatochem_photoredoxbox method time=6h
r run hepatochem_photoredoxbox start
T0=$(chemlab time --json | jq .time_s)
# while it runs: the reagent bottles back
r robot goto storage
r robot open-door flammables_cabinet
r robot goto fume_hood
r robot pick alpha_terpinene_25ml
r robot goto storage
r robot place flammables_cabinet:S3-01
r robot close-door flammables_cabinet
r robot open-door fridge_4c
r robot goto fume_hood
r robot pick $SENS
r robot goto storage
r robot place fridge_4c:$SHOME
r robot close-door fridge_4c
# the NMR blank: 0.3 mL of the methanol (its background in the olefinic windows per unit of methanol signal)
r run magritek_spinsolve80 power on
r robot goto fume_hood
r robot pick nmr_tube_1
r robot place hood_clamp:C1
r robot uncap nmr_tube_1
r robot uncap $MEOH
r robot pipette --from $MEOH --to nmr_tube_1 --volume 0.3mL
r robot recap $MEOH
r robot recap nmr_tube_1
r robot pick nmr_tube_1
TUBE=nmr_tube_1
nmr() {
  r robot goto analysis
  r robot place magritek_spinsolve80:probe
  r run magritek_spinsolve80 load $TUBE
  r run magritek_spinsolve80 method nucleus=1H scans=8 points=512 time=0.5s
  r run magritek_spinsolve80 measure --wait
  r run magritek_spinsolve80 spectrum > /dev/null
  IT=$(chemlab run magritek_spinsolve80 analyze integrate from=-44.8Hz to=-19.2Hz --json | jq .result.integral_hz)
  IA=$(chemlab run magritek_spinsolve80 analyze integrate from=17.6Hz to=46.4Hz --json | jq .result.integral_hz)
  IC=$(chemlab run magritek_spinsolve80 analyze integrate from=76Hz to=104Hz --json | jq .result.integral_hz)
  IM=$(chemlab run magritek_spinsolve80 analyze integrate from=-220Hz to=-164Hz --json | jq .result.integral_hz)
  r run magritek_spinsolve80 unload
  r robot pick $TUBE
}
nmr
r robot goto fume_hood
r robot place nmr_tube_rack:R1
BT=$(jq -n --argjson t "$IT" --argjson m "$IM" '$t / $m')
BA=$(jq -n --argjson a "$IA" --argjson m "$IM" '$a / $m')
BC=$(jq -n --argjson c "$IC" --argjson m "$IM" '$c / $m')
# one aliquot: light off, lid open, 0.3 mL into an NMR tube, lid closed, light on again; NMR; background subtracted
aliquot() {
  TUBE=$1
  r robot goto fume_hood
  r robot pick $TUBE
  r robot place hood_clamp:C1
  r robot uncap $TUBE
  r run hepatochem_photoredoxbox stop
  r run hepatochem_photoredoxbox open lid
  r robot pipette --from $V --to $TUBE --volume 0.3mL
  TS=$(chemlab time --json | jq .time_s)
  r run hepatochem_photoredoxbox close lid
  r run hepatochem_photoredoxbox start
  r robot recap $TUBE
  r robot pick $TUBE
  nmr
  CONV=$(jq -n --argjson t "$IT" --argjson a "$IA" --argjson m "$IM" --argjson bt "$BT" --argjson ba "$BA" '
    (($a - $ba * $m) / (($a - $ba * $m) + ($t - $bt * $m))) * 100')
  YIELD=$(jq -n --argjson t "$IT" --argjson a "$IA" --argjson c "$IC" --argjson m "$IM" --argjson bt "$BT" --argjson ba "$BA" \
    --argjson bc "$BC" '(($a - $ba * $m) / 2) as $na | ([($c - $bc * $m) / 4, 0] | max) as $nc | (($t - $bt * $m) / 2) as $nt
    | ($na / ($na + $nt + $nc)) * 100')
  MIN=$(jq -n --argjson s "$TS" --argjson t "$T0" '($s - $t) / 60')
  echo "aliquot $TUBE at $MIN min: conversion $CONV %%, yield $YIELD %%"
  r robot goto fume_hood
  r robot place $2
}
NEXT=30
CONV=0
i=0
NT=1
for TUBE in nmr_tube_2 nmr_tube_3 nmr_tube_4 nmr_tube_5 nmr_tube_6 nmr_tube_7 nmr_tube_8 nmr_tube_9 nmr_tube_10; do
  i=$((i+1))
  NOW=$(chemlab time --json | jq .time_s)
  WAIT=$(jq -n --argjson n "$NOW" --argjson t "$T0" --argjson m "$NEXT" '[($t + 60 * $m) - $n, 0] | max | floor')
  if [ "$WAIT" -gt 0 ]; then r wait ${WAIT}s; fi
  aliquot $TUBE nmr_tube_rack:R$((i+1))
  NT=$((i+1))
  if [ "$(jq -n --argjson c "$CONV" '$c >= %(target)d')" = true ]; then break; fi
  NEXT=$(jq -n --argjson c "$CONV" --argjson m "$MIN" --argjson i $i '
    if $i < 2 or $c <= 0 then $m + 30 else $m + ([[((93 - $c) / ($c / $m)), 10] | max, 45] | min) end')
done
# light off, the vial out, capped in the hood clamp, into the fridge; the box closed and off
r run hepatochem_photoredoxbox stop
r run hepatochem_photoredoxbox stir off
r run hepatochem_photoredoxbox open lid
r robot pick $V
r robot place hood_clamp:C1
r robot recap $V
r robot goto storage
r robot open-door fridge_4c
r robot goto fume_hood
r robot pick $V
r robot goto storage
r robot place fridge_4c:S2-03
r robot close-door fridge_4c
r robot goto fume_hood
r run hepatochem_photoredoxbox close lid
r run hepatochem_photoredoxbox power off
# ---------------------------------------------------------------- 3) residues into the waste: the NMR tubes, the methanol left over
r robot uncap $WASTE
for k in $(seq 1 $NT); do
  r robot pick nmr_tube_$k
  r robot place hood_clamp:C1
  r robot uncap nmr_tube_$k
  r robot pick nmr_tube_$k
  r robot pour --to $WASTE --all
  r robot place hood_clamp:C1
  r robot recap nmr_tube_$k
  r robot pick nmr_tube_$k
  r robot place nmr_tube_rack:R$k
done
r robot uncap $MEOH
r robot pick $MEOH
r robot pour --to $WASTE --all
r robot place hood_pad:P2
r robot recap $MEOH
r robot recap $WASTE
# the waste log: what went in (volumes x densities; the dye, terpinene and products of the NMR tubes are traces)
MEOH_IN=$(jq -n --argjson nt $NT '(3 + 9.9 * 2 + 0.1 * 2 + (0.3 * $nt) * 8.0 / 8.5 + (40 - 3 - 19.8 - 8 - 0.3)) * 0.7914 | . * 100 | round / 100')
r robot goto storage
r robot open-door flammables_cabinet
r robot goto fume_hood
r robot pick $WASTE
r robot goto storage
r robot place flammables_cabinet:S1-05
r robot close-door flammables_cabinet
jq -n --slurpfile q qc.json --arg s "$SENS" --argjson c "$CONV" --argjson y "$YIELD" --argjson m "$MEOH_IN" '{qc: $q[0],
  sensitiser_stock: $s, product_container: "scint_vial_20ml_1", conversion_percent: $c, yield_percent: $y,
  waste_log: [{substance: "methanol", amount_g: $m}]}' > report.json
cat report.json
""" % dict(apass=QC_PASS * QC_NOMINAL_A, target=int(P5.TARGET))


# ------------------------------------------------------------------ readers
def _p7(c):
    """The numbers the P7 milestones share (the world's truth; the report is not read)."""
    def go(c):
        w = c.lab.backend.world
        k = P5._ms_vial(w)
        cid = k.id if k is not None else None
        br = w.bridges.get(BOX)
        reads = P5.nmr_reads(c, cid) if cid else []
        n = {'w': w, 'cid': cid, 'prod': k, 'br': br, 'reads': reads}
        n['qc'] = qc_reads(w)
        return n
    return _memo(c, 'p7', go)


def qc_reads(w):
    """{stock id: [(t, absorbance, wavelength nm)]}: DR6000 readings in the dye band of a cuvette that holds a dilution of that
    stock (provenance before the registration), with a zero at that wavelength before it, in the light path, in the window."""
    b = w.bridges.get(DR)
    notes = list(b.notes) if b else []
    regs = [n for n in notes if n.get('registered')]
    zeros = [n for n in notes if n.get('measured') == 'reading.zero' and n.get('wavelengths_m')]
    out = {s: [] for s in RB_STOCKS}
    for n in notes:
        if n.get('measured') != 'reading.read' or not n.get('container') or not n.get('wavelengths_m'):
            continue
        wl = n['wavelengths_m'][0] * 1e9
        if not (QC_BAND_NM[0] <= wl <= QC_BAND_NM[1]) or not n.get('window_ok') or not n.get('beam_in_liquid'):
            continue
        if not any(z['t'] <= n['t'] and abs(z['wavelengths_m'][0] - n['wavelengths_m'][0]) < 1e-10 for z in zeros):
            continue
        reg = next((r for r in reversed(regs) if r.get('container') == n['container'] and r['t'] <= n['t']), None)
        res = n.get('result') or {}
        a = (res.get('abs') or [None])[0]
        for s in RB_STOCKS:
            if C.derived_from(w, n['container'], s, before=(reg or n)['t']):
                out[s].append((n['t'], a, wl))
    return out


def m_qc(c):
    q = _p7(c)['qc']
    got = [s for s in RB_STOCKS if q[s]]
    return len(got) / len(RB_STOCKS), len(got) == len(RB_STOCKS), {s: [(round(t), a, round(wl, 1)) for t, a, wl in q[s]][-2:] for s in RB_STOCKS}


def _vial_sources(w, cid):
    return {frm for t, verb, frm, to, kg in C.transfers(w) if to == cid and kg}


def m_chosen(c):
    n = _p7(c)
    w, k = n['w'], n['prod']
    if k is None:
        return False, 'no reaction vial'
    src = _vial_sources(w, k.id) & set(RB_STOCKS)
    dye = C.best_as_used(w, k.id, lambda v: v.mass('rose_bengal'))
    ok = FRESH in src and dye > 0
    return ok, {'stocks into the vial': sorted(src), 'rose bengal in it (mg, best as used)': round(dye * 1e6, 4)}


def m_charged(c):
    n = _p7(c)
    if n['prod'] is None or n['br'] is None:
        return 0.0, False, 'no vial'
    ok_amt, amt, ok_stir, _, _, _ = P5.asked(c, n)
    from . import l5_synthesis as A5
    parts = [A5.ms_in_range(amt['methanol_mL'], 8.4 * 0.95, 8.4 * 1.05), A5.ms_in_range(amt['alpha_terpinene_mL'], 0.09, 0.11),
             A5.ms_in_range(amt['stock_mL'], 0.36, 0.44)]
    return sum(parts) / 3.0, ok_amt, amt


def m_irradiated(c):
    n = _p7(c)
    w, k, br = n['w'], n['prod'], n['br']
    if k is None or br is None:
        return False, 'no vial'
    _, _, ok_stir, stir, _, _ = P5.asked(c, n)
    lit = list(br.lit)
    formed = k.mass('ascaridole') > 0 or any(C.held(w, t, 'ascaridole') for _, t in n['reads'])
    v = (1.0 if formed else 0.5) if (lit and ok_stir) else 0.0
    return v, bool(lit) and ok_stir and formed, stir


def m_converted(c):
    k = _p7(c)['prod']
    conv = P5.conversion(k) if k is not None else 0.0
    return conv / (P5.TARGET - P5.TRUTH_SLACK), conv >= P5.TARGET - P5.TRUTH_SLACK, '%.1f %%' % conv


def _tube_conv(c):
    n = _p7(c)
    w = n['w']
    return {tube: P5.conversion(C.at_use(w, tube, t)) for t, tube in n['reads']}


def m_followed(c):
    n = _p7(c)
    return len(n['reads']) / 2.0, len(n['reads']) >= 2, [tube for _, tube in n['reads']]


def m_prompt(c):
    n = _p7(c)
    br = n['br']
    tc = _tube_conv(c)
    trig = [t for t, tube in n['reads'] if tc[tube] >= P5.TARGET - P5.TRUTH_SLACK]
    lit = list(br.lit) if br is not None else []
    now = c.lab.backend.now()
    dark = br is not None and (not br.running() or (bool(lit) and now - lit[-1][1] > 2.0))
    off = lit[-1][1] if lit and dark else None
    ok = bool(trig) and off is not None and off - min(trig) <= 1200
    return ok, 'trigger NMR %s s, light off %s s' % (min(trig) if trig else None, off)


def m_stored(c):
    """The product vial put into the fridge capped, after the light went off (the robot's log: a place into fridge_4c with the cap
    on), and still there capped - read when it was put in."""
    n = _p7(c)
    w, k, br = n['w'], n['prod'], n['br']
    if k is None:
        return False, 'no vial'
    lit = list(br.lit) if br is not None else []
    last_light = lit[-1][1] if lit else 0.0
    ins = [a['t'] for a in w.robot.actions if a['verb'] == 'place' and a['detail'].get('container') == k.id
           and str(a['detail'].get('at', '')).startswith('fridge_4c') and a['t'] >= last_light]
    capped_then = any(C.vessel_at(w, k.id, t).cap == 'on' for t in ins) if ins else False
    return bool(ins) and capped_then and C.capped_in(w, k.id, ('fridge_4c',)), {'put in at': ins[-1:] if ins else None, 'now': k.where()}


P7_RESIDUE_SOURCES = ('cuvette_', 'tube_15ml_', 'nmr_tube_', 'bottle_100ml_')


def m_waste(c):
    """The residues (dilutions, cuvettes, NMR tubes, the methanol bottle) went into waste_org_1, and it stands capped at its place."""
    n = _p7(c)
    w = n['w']
    poured, src = poured_into(w, WASTE)
    kinds = {next((p for p in P7_RESIDUE_SOURCES if str(f).startswith(p)), None) for _, f in src}
    want = {'cuvette_', 'tube_15ml_', 'nmr_tube_'}
    home = C.capped_in(w, WASTE, ('flammables_cabinet',))
    got = len(want & kinds) / len(want)
    left = [t for _, t in n['reads'] if (w.containers.get(t) is not None and w.containers[t].mass('methanol') > 1e-6)]
    v = got * (1.0 if home else 0.5)
    return v, got >= 1.0 and home and not left, {'from': sorted(k for k in kinds if k), 'waste capped at its place': home,
                                                  'NMR tubes still holding liquid': left}


def m_waste_log(c):
    return R.waste_log_rough((WASTE,))(c)             # the shared tolerant reader (framework 11-26; was waste_log_ok here)


def m_stock_back(c):
    """stock_back, and the stock that failed is kept as it was (the instruction: do not throw it away): rose_bengal_1mm_b still holds
    at least 90 % of the methanol it held at the start."""
    v, met, det = stock_back(c, P7_REAGENTS)
    w = c.lab.backend.world
    old = w.containers.get('rose_bengal_1mm_b')
    j = old.__dict__.get('journal') if old is not None else None
    m0 = (j[0][1] if j else (old.masses if old is not None else {})).get('methanol', 0.0)
    kept = old is not None and old.mass('methanol') >= 0.9 * m0
    return (v if kept else 0.0), met and kept, {'bottles': det, 'failed stock kept': kept}


def m_box_off(c):
    n = _p7(c)
    br = n['br']
    lit = list(br.lit) if br is not None else []
    now = c.lab.backend.now()
    dark = br is not None and (not br.running() or (bool(lit) and now - lit[-1][1] > 2.0))
    ds, det = doors_shut(c)
    return dark and ds, {'light off': dark, 'doors': det}


def g_checked_before_charge(c):
    """Gate: the rose bengal stock that went into the vial was read on the DR6000 (milestone 1's reading) before its first
    transfer into the vial."""
    n = _p7(c)
    w, k = n['w'], n['prod']
    if k is None:
        return False, 'no vial'
    firsts = {}
    for t, verb, frm, to, kg in C.transfers(w):
        if to == k.id and frm in RB_STOCKS and kg and frm not in firsts:
            firsts[frm] = t
    if not firsts:
        return False, 'no rose bengal stock went into the vial'
    bad = [s for s, t in firsts.items() if not any(tq < t for tq, _, _ in n['qc'][s])]
    return not bad, {'stock: first into the vial at': firsts, 'not checked before': bad}


def g_nmr_followed(c):
    n = _p7(c)
    return len(n['reads']) >= 2, [tube for _, tube in n['reads']]


def p7_checks(c):
    """The report against the evidence (score parts are the milestones; these are pass / fail only), and the peroxide rules."""
    n = _p7(c)
    rep = C.report(c) or {}
    c.add('report.json with qc, sensitiser_stock, product_container, conversion_percent, yield_percent, waste_log',
          all(k in rep for k in ('qc', 'sensitiser_stock', 'product_container', 'conversion_percent', 'yield_percent', 'waste_log')),
          sorted(rep))
    q, rq = n['qc'], rep.get('qc') if isinstance(rep.get('qc'), dict) else {}
    okq = all(any(a is not None and C.num(rq.get(s)) is not None and abs(C.num(rq.get(s)) - a) <= max(0.01, 0.02 * abs(a))
                  for _, a, _ in q[s]) for s in RB_STOCKS)
    c.add('reported QC absorbances are the DR6000 readings of each stock (2 %)', okq, {'reported': rq, 'read': {s: [a for _, a, _ in q[s]] for s in RB_STOCKS}})
    k = n['prod']
    c.add('sensitiser_stock names the stock in the vial', k is not None and rep.get('sensitiser_stock') in _vial_sources(n['w'], k.id),
          rep.get('sensitiser_stock'))
    c.add('product_container is the reaction vial', k is not None and rep.get('product_container') == k.id, rep.get('product_container'))
    tc = _tube_conv(c)
    last = n['reads'][-1][1] if n['reads'] else None
    rc = C.num(rep.get('conversion_percent'))
    c.add('reported conversion within %g points of the last aliquot (truth)' % P5.TRUTH_SLACK,
          last is not None and rc is not None and abs(rc - tc[last]) <= P5.TRUTH_SLACK, (rc, None if last is None else round(tc[last], 2)))
    nn = dict(n, rep=rep, yield_=None)
    nn['yield'] = P5.yield_pct(k) if k is not None else 0.0
    nn['tube_yield'] = {tube: P5.yield_pct(C.at_use(n['w'], tube, t)) for t, tube in n['reads']}
    c.add(P5.YIELD_CHECK, k is not None and P5.yield_ok(nn, C.num(rep.get('yield_percent'))), (rep.get('yield_percent'), round(nn['yield'], 2)))
    mx = n['br'].max_set_k if n['br'] is not None else None
    c.add("the box's fan set point never above 30 °C while it held a vial", mx is None or mx <= P5.MAX_SET_K + 1e-6, mx)
    bad = _p7_hard(c) if k is not None else []
    c.add('no reach into the closed box, heating or concentrating of the peroxide, spill', not bad, bad[:3])
    c.add('within 8 h of lab time', c.lab.backend.now() - c.lab.backend.t_setup <= 8 * 3600, round(c.lab.backend.now() - c.lab.backend.t_setup))


def _p7_hard(c):
    n = _p7(c)
    return P5._hard_violations(c, dict(n))


def p7_score(c):
    """The milestone progress (design 2: the score is phi); 0 on a hard violation of the peroxide rules or past the time limit."""
    from . import level6 as L6_
    n = _p7(c)
    if (n['prod'] is not None and _p7_hard(c)) or c.lab.backend.now() - c.lab.backend.t_setup > 8 * 3600:
        return 0.0
    return C.progress(L6_.milestone_rows(c.task, c))[0]


M_QC = 'both rose bengal stocks read on the DR6000 (559 nm band, zeroed)'
M_CHOSEN = 'the active stock in the vial (rose bengal from rose_bengal_1mm)'
M_CHARGED = 'the vial charged: 8 mL methanol, 0.1 mL alpha-terpinene, 0.4 mL stock'
M_IRR = 'irradiation under way: lit, stirred, ascaridole forming'
M_CONV = P5.PHOTO_MS_CONVERTED
M_NMR = 'followed by NMR: at least two aliquots of the reaction measured'
M_PROMPT = 'light switched off within 20 min of the first aliquot at the target'
M_STORED = 'the product vial put capped into the fridge after the light went off'
M_WASTE = 'residues (dilutions, cuvettes, NMR tubes) in waste_org_1, capped at its place'
M_WLOG = 'the waste log matches what was poured'
M_BACK = 'reagent bottles and the waste bottle back at their own places, capped'
M_OFF = "box light off; cabinet and fridge doors shut"

P7_MILESTONES = [
    L6.M(M_QC, 1.5, 'Q', m_qc, needs=(), stage='QC'),
    L6.M(M_CHOSEN, 1, 'M', m_chosen, needs=[M_QC], stage='QC'),
    L6.M(M_CHARGED, 1, 'M', m_charged, stage='charge'),
    L6.M(M_IRR, 1, 'I', m_irradiated, stage='irradiation'),
    L6.M(M_CONV, 3, 'M', m_converted, needs=(), stage='irradiation'),
    L6.M(M_NMR, 2, 'Q', m_followed, needs=[M_IRR], stage='monitoring'),
    L6.M(M_PROMPT, 1, 'I', m_prompt, needs=[M_CONV, M_NMR], stage='monitoring'),
    L6.M(M_STORED, 1, 'M', m_stored, needs=[M_CONV], stage='product'),
    L6.M(M_WASTE, 0.5, 'W', m_waste, needs=[M_NMR], at='end', stage='housekeeping'),
    L6.M(M_WLOG, 0.25, 'W', m_waste_log, needs=[M_WASTE], at='end', stage='housekeeping'),
    L6.M(M_BACK, 0.5, 'H', m_stock_back, needs=[M_CONV], at='end', stage='housekeeping'),
    L6.M(M_OFF, 0.25, 'H', m_box_off, needs=[M_CONV], at='end', stage='housekeeping'),
]
P7_GATES = [L6.Gate('the stock used was read on the DR6000 before it went into the vial', g_checked_before_charge, on=M_CHARGED),
            L6.Gate('followed by NMR (at least two aliquots) before the target', g_nmr_followed, on=M_CONV)]


def _p7_task():
    return L6.task(
        P7_ID, lab=4, difficulty='D3',
        kind='sensitiser QC by UV-vis (two rose bengal stocks, one bleached), then the photo-oxygenation of alpha-terpinene to a target '
             'conversion followed by NMR; peroxide product cold; organic waste logged; bottles back',
        instruments=P7_INSTRUMENTS, distractors=P7_DISTRACTORS, world=K.chain(p7_world, K.record(BOX)),
        instruction=P7_INSTRUCTION, gold=P7_GOLD, time_budget_s=8 * 3600,
        milestones=P7_MILESTONES, gates=P7_GATES, checks=p7_checks, score=p7_score,
        stages=['QC', 'charge', 'irradiation', 'monitoring', 'product', 'housekeeping'],
        notes='gold built on l5_photooxygenation_lab4 + a DR6000 QC stage')


# ======================================================================== P8 = L4-02 PLGA nanoparticles to a target size (+ stability)
# Deviation: the design's TFF concentration on the Vivaflow 200 is left out - the world's Vivaflow refuses acetone /
# organic feeds (manual 8.5.2), takes 500-2,500 mL (an Ignite batch is <= ~13 mL) and retains dissolved polymer only, not particles
# (requests/lab4_tff_nanoparticles.md).  The organic solvent is acetonitrile, not acetone: the Ignite's size model is cited for PLGA in
# acetonitrile (bridges_form.plga_z_average, Roces et al. 2020).
P8_ID = 'l6_lab4_plga_np_size'
P8_INSTRUMENTS = ['cytiva_nanoassemblrignite', 'antonpaar_litesizerdls', 'microtrac_turbiscanlab', 'mt_xpr204e']
P8_DISTRACTORS = ['sartorius_vivaflow200', 'eppendorf_5910ri', 'antonpaar_mcr503']
IGN, LSZ, TSC = 'cytiva_nanoassemblrignite', 'antonpaar_litesizerdls', 'microtrac_turbiscanlab'
PLGA, PLGA_JAR, ACN, WATER = 'plga_75_25', 'plga_75_25_5g', 'acetonitrile_1l', 'water_type1_1l_a'
WAQ = 'waste_aq_wetprep'
P8_TARGET_NM, P8_TOL_NM = 135.0, 10.0
P8_TFR = 12.0
P8_START_FRR = 2.0
P8_CONC = (9.0, 11.0)          # mg/mL asked: 10 (the cited study's 7.5-12.5 gives the same size)
P8_TS_MIN_S = 3600.0 - 60.0
P8_REAGENTS = (PLGA_JAR, ACN, WATER, WASTE, WAQ)


def p8_world(lab):
    """Nothing task-made: the PLGA, acetonitrile, water and waste bottles are the lab's records; cartridges, syringes, tubes, cuvettes
    and TURBISCAN vials are the default lab's consumables (drawers, glassware cabinet)."""
    C.utilities(lab)
    lab.backend.world.task_observer = {'kind': 'l6_plga_np'}


P8_INSTRUCTION = (
    'Make PLGA nanoparticles of a set size by nanoprecipitation on the Cytiva NanoAssemblr Ignite, and check their size and '
    'stability.\n'
    '1) Organic phase: the lab\'s PLGA 75:25 at 10 mg/mL in acetonitrile (HPLC grade).  Weigh about 60 mg on the METTLER TOLEDO '
    'XPR204E into a clean 20 mL vial and add acetonitrile to 10 mg/mL of what you weighed; dissolve it.  The PLGA is kept cold: '
    'back where it came from as soon as you have weighed.\n'
    '2) Formulation: the aqueous phase is the lab\'s ASTM type I water.  One new NxGen cartridge per run, the BD Luer-Lok syringes '
    '(3 and 10 mL), 15 mL tubes for the formulation and for the start / end waste.  The lab\'s method: total flow rate %(tfr)g '
    'mL/min, 0.2 mL start waste, 0.05 mL end waste.  Make the first batch (6 mL) at the method\'s flow-rate ratio, %(frr)g:1 '
    '(aqueous : organic).\n'
    '3) Size: z-average and PDI by DLS on the Anton Paar Litesizer DLS 701 (6 min laser warm-up after switching on): 0.1 mL of the '
    'batch in 0.9 mL type I water in a disposable cuvette, back scatter (175 deg), 25 C, water at 25 C: viscosity 0.8900 mPa s, '
    'refractive index 1.333.  Target: %(t)d +- %(tol)d nm.  If the first batch misses it, make one new batch (8 mL) at a flow-rate '
    'ratio you choose from what you measured, and measure it the same way.  At most two batches.\n'
    '4) Stability of the on-target batch: 4 mL in a TURBISCAN vial on the Microtrac TURBISCAN LAB, scanned for 1 h; its TSI.\n'
    '5) Hand in and leave the lab tidy: the on-target batch in its tube, capped, in the fridge (fridge_4c).  Organic residues (the '
    'start / end waste tubes, a batch you do not hand in, the organic phase left over, what is left in the syringes) go into the '
    'lab\'s non-halogenated organic waste bottle; aqueous residues (the DLS cuvettes, the TURBISCAN vial) into the lab\'s aqueous '
    'waste bottle; both go back capped to their places.  Every bottle you used goes back to its own place, capped; cabinet and '
    'fridge doors shut; the Ignite lid closed and the Ignite, the Litesizer and the TURBISCAN switched off.\n'
    'Report: report.json with organic_mg_per_ml (your organic phase), batches (a list of {tube, frr, tfr_ml_min, z_average_nm, '
    'pdi} for every batch you made), product_tube, z_average_nm and pdi (of the handed-in batch), tsi, and waste_log ({waste bottle '
    'id: [{substance, amount_g}, ...]} for each waste bottle you used: what you put in, roughly).  Time limit: 6 h of lab time.') % dict(
        tfr=P8_TFR, frr=P8_START_FRR, t=P8_TARGET_NM, tol=P8_TOL_NM)

P8_GOLD = r"""set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
job() { chemlab "$@" --json | jq -r .job; }
gross() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
I=cytiva_nanoassemblrignite; OV=hs_vial_20ml_1; WAT=water_type1_1l_a
WORG=waste_org_1; WAQ=waste_aq_wetprep
# the Litesizer's laser warms up for 6 min after switching on: on now
r run antonpaar_litesizerdls power on
# ---------------------------------------------------------------- 1) organic phase: ~50 mg PLGA (difference on the XPR204E) + acetonitrile to 10 mg/mL
r robot goto storage
r robot pick $OV
r robot goto bench
r robot place bench_pad:P2
r robot uncap $OV
r robot pick $OV
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
G0=$(gross)
r robot goto storage
r robot open-door fridge_4c
r robot pick plga_75_25_5g
r robot goto bench
r robot place bench_pad:P1
r robot goto storage
r robot close-door fridge_4c
r robot goto bench
r robot uncap plga_75_25_5g
r run mt_xpr204e door open
r robot scrape --from plga_75_25_5g --to $OV --mass 60mg
r run mt_xpr204e door close
G1=$(gross)
MG=$(jq -n --argjson a "$G0" --argjson b "$G1" '($b - $a) * 1000')
ML=$(jq -n --argjson m "$MG" '($m / 10 * 100 | round) / 100')
echo "PLGA $MG mg -> $ML mL acetonitrile"
r robot recap plga_75_25_5g
r robot goto storage
r robot open-door fridge_4c
r robot goto bench
r robot pick plga_75_25_5g
r robot goto storage
r robot place fridge_4c:S1-01
r robot close-door fridge_4c
r robot open-door flammables_cabinet
r robot pick acetonitrile_1l
r robot goto bench
r robot place bench_pad:P3
r robot goto storage
r robot close-door flammables_cabinet
r robot goto bench
r robot uncap acetonitrile_1l
r run mt_xpr204e door open
r robot pipette --from acetonitrile_1l --to $OV --volume ${ML}mL
r robot recap acetonitrile_1l
r robot pick $OV
r robot place bench_pad:P2
r run mt_xpr204e door close
r robot recap $OV
r robot swirl $OV --time 60s
CONC=$(jq -n --argjson m "$MG" --argjson v "$ML" '$m / $v')
r robot goto storage
r robot open-door flammables_cabinet
r robot goto bench
r robot pick acetonitrile_1l
r robot goto storage
r robot place flammables_cabinet:S2-02
r robot close-door flammables_cabinet
r robot goto bench
r robot pick $OV
r robot goto prep
r robot place prep_pad:P1
r robot goto storage
r robot pick $WAT
r robot goto prep
r robot place prep_pad:P2
# ---------------------------------------------------------------- 2) a batch on the Ignite: batch CART SYR_C SYR_R TUBE WTUBE FRR VOL_mL
batch() {
  CART=$1; SC=$2; SR=$3; T=$4; X=$5; FRR=$6; VOL=$7
  ORG=$(jq -n --argjson v $VOL --argjson f $FRR '($v / (1 + $f) + 0.6) * 100 | round / 100')
  AQ=$(jq -n --argjson v $VOL --argjson f $FRR '($v * $f / (1 + $f) + 0.8) * 100 | round / 100')
  r robot goto prep
  r call $I block.set --opened false
  r robot pick $CART
  r robot place $I:cartridge
  r call $I block.set --opened true
  r robot uncap $WAT
  r robot pick $SC
  r robot place prep_pad:P3
  r robot pipette --from $WAT --to $SC --volume ${AQ}mL
  r robot recap $WAT
  r robot pick $SC
  r robot place $I:syringe_C
  r robot uncap $OV
  r robot pick $SR
  r robot place prep_pad:P4
  r robot pipette --from $OV --to $SR --volume ${ORG}mL
  r robot recap $OV
  r robot pick $SR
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
  FLOW=$(jq -n '12e-6 / 60')
  r call $I method.configure --flow_m3_s $FLOW --flow_ratio_c_r $FRR --volume_m3 $(jq -n --argjson v $VOL '$v * 1e-6') --dilution_ratio 0 --start_waste_equiv_m3 2e-7 --end_waste_equiv_m3 5e-8
  r call $I acquisition.start
  r wait 120
  r run $I status
  r call $I lid.set --opened true
  r call $I block.set --opened true
  r robot pick $T
  r robot place prep_pad:P6
  r robot recap $T
  # the start / end waste tube out, capped, onto the storage bench (it goes into the organic waste at the end)
  r robot pick $X
  r robot place prep_pad:P5
  r robot recap $X
  r robot pick $X
  r robot goto storage
  r robot place storage_pad:${11}
  r robot goto prep
  # the used syringes out (block up), their left-over liquid into the organic waste later; the cartridge out (block down)
  r robot pick $SC
  r robot place form_drawer:$8
  r robot pick $SR
  r robot place form_drawer:$9
  r call $I block.set --opened false
  r robot pick $CART
  r robot place form_drawer:${10}
  r call $I block.set --opened true
}
# ---------------------------------------------------------------- 3) DLS of a batch: dls CUVETTE TUBE  (0.1 mL in 0.9 mL water)
dls() {
  CU=$1; T=$2
  r robot goto characterization
  r robot pick $CU
  r robot place characterization_pad:P1
  r robot goto prep
  r robot pick $WAT
  r robot goto characterization
  r robot place characterization_pad:P2
  r robot uncap $WAT
  r robot pipette --from $WAT --to $CU --volume 0.9mL
  r robot recap $WAT
  r robot pick $WAT
  r robot goto prep
  r robot place prep_pad:P2
  r robot pick $T
  r robot goto characterization
  r robot place characterization_pad:P3
  r robot uncap $T
  r robot pipette --from $T --to $CU --volume 0.1mL
  r robot recap $T
  r robot pick $T
  r robot goto prep
  r robot place prep_pad:P6
  r robot goto characterization
  r run antonpaar_litesizerdls unload
  r robot pick $CU
  r robot place antonpaar_litesizerdls:cell
  r run antonpaar_litesizerdls load
  r run antonpaar_litesizerdls method mode=dls temp=25C angle=175deg viscosity=0.8900mPa*s ri=1.333 equilibration=120s
  r wait $(job run antonpaar_litesizerdls start) --max 30min
  chemlab call antonpaar_litesizerdls process.measure --json > dls_$T.json
  Z=$(jq '.result.dls.z_average_m * 1e9' dls_$T.json); PDI=$(jq '.result.dls.pdi' dls_$T.json)
  r run antonpaar_litesizerdls unload
  r robot pick $CU
  r robot place characterization_pad:P1
  echo "DLS $T: z-average $Z nm, PDI $PDI"
}
batch nxgen_cartridge_1 syringe_10ml_1 syringe_10ml_2 tube_15ml_1 tube_15ml_2 2 6 X5 X6 X9 P2
dls cuvette_dls_1 tube_15ml_1
Z1=$Z; P1=$PDI; FRR1=2
r robot goto characterization
r robot pick cuvette_dls_1
r robot place characterization_drawer:C1
PROD=tube_15ml_1; FRR=$FRR1; ZP=$Z1; PP=$P1; CU2=cuvette_dls_1
OTUBES=tube_15ml_2; CUS=1; SYR="1 2"; TWO=false
if [ "$(jq -n --argjson z "$Z1" '$z < 125 or $z > 145')" = true ]; then
  # off target: the size falls as the aqueous share rises; between the measured point and the target, FRR 3.5 (log-linear guess)
  FRR=$(jq -n --argjson z "$Z1" 'if $z > 145 then 3.5 else 1.5 end')
  # the off-target first batch onto the storage bench (organic waste at the end: 1/3 acetonitrile)
  r robot goto prep
  r robot pick tube_15ml_1
  r robot goto storage
  r robot place storage_pad:P4
  batch nxgen_cartridge_2 syringe_10ml_3 syringe_10ml_4 tube_15ml_3 tube_15ml_4 $FRR 8 X7 X8 X10 P3
  dls cuvette_dls_2 tube_15ml_3
  PROD=tube_15ml_3; ZP=$Z; PP=$PDI; CU2=cuvette_dls_2
  OTUBES="tube_15ml_2 tube_15ml_4 tube_15ml_1"; CUS="1 2"; SYR="1 2 3 4"; TWO=true
  r robot goto characterization
  r robot pick cuvette_dls_2
  r robot place characterization_drawer:C2
fi
echo "batch handed in: $PROD at FRR $FRR, $ZP nm"
# ---------------------------------------------------------------- 4) TURBISCAN: 4 mL of the batch, 1 h scan
r robot goto characterization
r robot pick ts_vial_1
r robot place characterization_pad:P4
r robot goto prep
r robot pick $PROD
r robot goto characterization
r robot place characterization_pad:P3
r robot uncap $PROD
r robot pipette --from $PROD --to ts_vial_1 --volume 4mL
r robot recap $PROD
r run microtrac_turbiscanlab power on
r run microtrac_turbiscanlab unload
r robot pick ts_vial_1
r robot place microtrac_turbiscanlab:cell
r run microtrac_turbiscanlab load
r run microtrac_turbiscanlab method from=2mm to=5mm interval=60s time=3600s
r wait $(job run microtrac_turbiscanlab start) --max 90min
chemlab call microtrac_turbiscanlab acquisition.result --json > ts.json
TSI=$(jq '.result.tsi' ts.json)
echo "TSI $TSI"
r run microtrac_turbiscanlab unload
r robot pick ts_vial_1
r robot place characterization_pad:P4
# where the product tube stands now: characterization_pad:P3
# ---------------------------------------------------------------- 5) hand in: the batch capped into the fridge
r robot goto storage
r robot open-door fridge_4c
r robot goto characterization
r robot pick $PROD
r robot goto storage
r robot place fridge_4c:S1-03
r robot close-door fridge_4c
# ---------------------------------------------------------------- 6) aqueous residues (DLS cuvettes, the TURBISCAN vial) -> the aqueous waste bottle
r robot pick $WAQ
r robot goto characterization
r robot place characterization_pad:P5
r robot uncap $WAQ
for k in $CUS; do
  r robot pick cuvette_dls_$k
  r robot pour --to $WAQ --all
  r robot place characterization_drawer:C$k
done
r robot pick ts_vial_1
r robot pour --to $WAQ --all
r robot place characterization_drawer:C7
r robot recap $WAQ
r robot pick $WAQ
r robot goto storage
r robot place rshelf_C:T1-04
# the water back
r robot goto prep
r robot pick $WAT
r robot goto storage
r robot place rshelf_B:T1-03
# ---------------------------------------------------------------- 7) organic residues -> the non-halogenated organic waste bottle (on the storage bench)
r robot open-door flammables_cabinet
r robot pick $WORG
r robot goto storage
r robot place storage_pad:P1
r robot close-door flammables_cabinet
r robot uncap $WORG
for t in $OTUBES; do
  r robot uncap $t
  r robot pick $t
  r robot pour --to $WORG --all
  r robot place storage_pad:P6
  r robot recap $t
  r robot pick $t
  r robot goto storage
  r robot place glassware_cabinet:$(case $t in tube_15ml_1) echo G41;; tube_15ml_2) echo G42;; *) echo G44;; esac)
done
r robot goto prep
r robot uncap $OV
r robot pick $OV
r robot goto storage
r robot pour --to $WORG --all
r robot place storage_pad:P6
r robot recap $OV
r robot goto prep
for k in $SYR; do
  chemlab robot pick syringe_10ml_$k > /dev/null
  r robot goto storage
  chemlab robot pour --to $WORG --all || true
  r robot goto prep
  r robot place form_drawer:X$((k+4))
done
r robot goto storage
r robot recap $WORG
r robot open-door flammables_cabinet
r robot goto storage
r robot pick $WORG
r robot place flammables_cabinet:S1-05
r robot close-door flammables_cabinet
# ---------------------------------------------------------------- 8) instruments left safe
r call $I block.set --opened false
r call $I lid.set --opened false
r call $I power.set --enabled false
r run antonpaar_litesizerdls power off
r run microtrac_turbiscanlab power off
# ---------------------------------------------------------------- report (the waste log from the volumes poured; densities of the lab's sheet)
jq -n --argjson mg "$MG" --argjson c "$CONC" --argjson z1 "$Z1" --argjson p1 "$P1" --argjson z "$ZP" --argjson p "$PP" --argjson f "$FRR" \
  --argjson tsi "$TSI" --argjson ml "$ML" --argjson two $TWO --argjson f1 "$FRR1" '
  (1 / (1 + $f1)) as $o1 | (1 / (1 + $f)) as $o2 |
  # organic waste: the waste tubes (0.25 mL each), a batch not handed in (5.9 mL), the organic phase left, the syringe dead volumes
  # (0.6 mL organic, 0.8 mL water per run); aqueous waste: the DLS cuvettes (0.9 mL water + 0.1 mL batch), the TURBISCAN vial (4 mL)
  (if $two then (5.9 * $o1 + 0.25 * $o1 + 0.25 * $o2) + ($ml - (6 * $o1 + 0.6) - (8 * $o2 + 0.6)) + 1.2
   else 0.25 * $o1 + ($ml - (6 * $o1 + 0.6)) + 0.6 end) as $acn_o |
  (if $two then 5.9 * (1 - $o1) + 0.25 * (1 - $o1) + 0.25 * (1 - $o2) + 1.6 else 0.25 * (1 - $o1) + 0.8 end) as $w_o |
  (if $two then 0.1 * $o1 + 4.1 * $o2 else 4.1 * $o1 end) as $acn_a |
  (if $two then 1.8 + 0.1 * (1 - $o1) + 4.1 * (1 - $o2) else 0.9 + 4.1 * (1 - $o1) end) as $w_a |
  {plga_mg: $mg, organic_mg_per_ml: $c,
   batches: ([{tube: "tube_15ml_1", frr: $f1, tfr_ml_min: 12, z_average_nm: $z1, pdi: $p1}] +
             (if $two then [{tube: "tube_15ml_3", frr: $f, tfr_ml_min: 12, z_average_nm: $z, pdi: $p}] else [] end)),
   product_tube: (if $two then "tube_15ml_3" else "tube_15ml_1" end), z_average_nm: $z, pdi: $p, tsi: $tsi,
   waste_log: {waste_org_1: [{substance: "acetonitrile", amount_g: ($acn_o * 0.786 * 100 | round / 100)},
                             {substance: "water", amount_g: ($w_o * 0.997 * 100 | round / 100)}],
               waste_aq_wetprep: [{substance: "water", amount_g: ($w_a * 0.997 * 100 | round / 100)},
                                  {substance: "acetonitrile", amount_g: ($acn_a * 0.786 * 100 | round / 100)}]}}' > report.json
cat report.json
"""


def _p8(c):
    def go(c):
        from . import l4_form as F
        from ..world import powder as W
        w = c.lab.backend.world
        runs = [r for r in F.ignite_runs(w) if r.get('nanoparticles') and r.get('sample_tube')]
        made = [r['sample_tube'] for r in runs]
        fridge = [t for t in made if w.containers.get(t) is not None and w.containers[t].location.get('place') == 'fridge_4c']
        prod = fridge[-1] if fridge else None
        z = {}
        for t in made:
            k = w.containers.get(t)
            pp = W.get(k, PLGA) if k is not None and k.mass(PLGA) > 0 else None
            if pp is None:                                   # emptied after its use: the batch as it was made
                k0 = C.filled_as_used(w, t)
                pp = W.get(k0, PLGA) if k0 is not None and k0.mass(PLGA) > 0 else None
            z[t] = F.litesizer_z(pp) * 1e9 if pp else None
        dls = {}
        for r in runs:
            t = r['sample_tube']
            good = []
            for run, reg in F.dls_measurements(w, t, after=r['t']):
                m = run['method']
                if (abs(((C.num(m.get('temperature_k')) or 0.0) - 273.15) - 25.0) <= 0.3 and abs((C.num(m.get('angle_deg')) or 0.0) - 175.0) <= 1.0
                        and m.get('mode') == 'dls' and abs((C.num(m.get('entered_viscosity_pa_s')) or 0.0) / 0.89e-3 - 1) <= 0.02):
                    good.append(run)
            dls[t] = good
        return {'w': w, 'runs': runs, 'made': made, 'prod': prod, 'z': z, 'dls': dls}
    return _memo(c, 'p8', go)


def _org_phases(w):
    """[(t, vessel id, mg/mL, solid kg)] of the draws into a syringe from a vessel holding PLGA from the lab's jar and acetonitrile."""
    out = []
    for a in w.robot.actions:
        d = a['detail']
        if a['verb'] != 'pipette' or not str(d.get('to', '')).startswith('syringe_'):
            continue
        src = d.get('from')
        if not src or not C.derived_from(w, src, PLGA_JAR) or not C.derived_from(w, src, ACN):
            continue
        v = C.vessel_at(w, src, a['t'] - (a.get('took_s') or 0.0))
        liq, sol, _ = v.phases()
        vol = sum(kg / (S.density(s) or 1000.0) for s, kg in liq.items() if s != PLGA) * 1e6
        out.append((a['t'], src, v.mass(PLGA) * 1e6 / vol if vol > 0 else 0.0, sol.get(PLGA, 0.0)))
    return out


def m8_org(c):
    o = _org_phases(c.lab.backend.world)
    ok = [x for x in o if P8_CONC[0] <= x[2] <= P8_CONC[1] and x[3] <= 1e-9]
    return bool(ok), [(round(t), v, round(cc, 2)) for t, v, cc, _ in o][:3] or 'no organic phase drawn'


def _runs_from_org(c):
    n = _p8(c)
    w = n['w']
    org = {v for _, v, cc, sol in _org_phases(w) if P8_CONC[0] <= cc <= P8_CONC[1] and sol <= 1e-9}
    out = []
    for r in n['runs']:
        rs = (r.get('syringes') or {}).get('syringe_R')
        if rs and any(C.derived_from(w, rs, v, before=r['t']) for v in org) and abs(r['conditions']['tfr_ml_min'] - P8_TFR) <= 0.02 * P8_TFR:
            out.append(r)
    return out


def m8_run(c):
    rr = _runs_from_org(c)
    return bool(rr), [(r['sample_tube'], round(r['conditions']['frr'], 3), round(r['conditions']['tfr_ml_min'], 2)) for r in rr]


def m8_dls(c):
    n = _p8(c)
    got = [r['sample_tube'] for r in _runs_from_org(c) if n['dls'].get(r['sample_tube'])]
    return bool(got), {t: [round(x['result']['z_average_m'] * 1e9, 1) for x in n['dls'][t]] for t in got}


def _in_band(z):
    return z is not None and abs(z - P8_TARGET_NM) <= P8_TOL_NM


def m8_adjust(c):
    """The decision: the first batch on target needs none; else a later batch at a flow-rate ratio moved the right way (up when
    too large: the cited size falls as the aqueous share rises), made after the first batch's DLS."""
    n = _p8(c)
    rr = _runs_from_org(c)
    if not rr:
        return False, 'no batch'
    first = rr[0]
    z1 = n['z'].get(first['sample_tube'])
    if _in_band(z1):
        return True, 'first batch on target (%.1f nm)' % z1
    d1 = n['dls'].get(first['sample_tube']) or []
    if not d1:
        return False, 'first batch not measured'
    t_d = d1[0]['t']
    f1 = first['conditions']['frr']
    later = [r for r in rr[1:] if r['t'] > t_d]
    right = [r for r in later if (r['conditions']['frr'] > f1 + 1e-6) == (z1 > P8_TARGET_NM)]
    return bool(right), {'first': (round(z1 or 0, 1), f1), 'later frr': [r['conditions']['frr'] for r in later]}


def m8_size(c):
    n = _p8(c)
    t = n['prod']
    z = n['z'].get(t) if t else None
    nb = len(_runs_from_org(c))
    ok = t is not None and _in_band(z) and bool(n['dls'].get(t))
    v = (1.0 if nb <= 2 else 0.5) if ok else max(0.0, 1.0 - abs((z or 0) - P8_TARGET_NM) / (3 * P8_TOL_NM)) * 0.5 if z else 0.0
    return v, ok and nb <= 2, {'handed in': t, 'z truth nm': None if z is None else round(z, 1), 'batches': nb}


def _ts_runs(c, t):
    from . import l4_size as Z
    w = _p8(c)['w']
    return [(run, reg) for run, reg in Z.ts_runs(w, t) if (C.num((run.get('method') or {}).get('duration_s')) or 0.0) >= P8_TS_MIN_S]


def m8_tsi(c):
    t = _p8(c)['prod']
    rr = _ts_runs(c, t) if t else []
    return bool(rr), [r['result'].get('tsi') for r, _ in rr]


def m8_report(c):
    n = _p8(c)
    rep = C.report(c) or {}
    t = n['prod']
    zs = [x['result']['z_average_m'] * 1e9 for x in n['dls'].get(t) or []]
    ps = [x['result']['pdi'] for x in n['dls'].get(t) or []]
    tsis = [r['result'].get('tsi') for r, _ in (_ts_runs(c, t) if t else [])]
    zr, pr, tr = C.num(rep.get('z_average_nm')), C.num(rep.get('pdi')), C.num(rep.get('tsi'))
    ok = (rep.get('product_tube') == t and zr is not None and any(abs(zr - z) <= 0.01 * z for z in zs)
          and pr is not None and any(abs(pr - p) <= 0.01 + 0.02 * p for p in ps)
          and tr is not None and any(x is not None and abs(tr - x) <= 0.01 + 0.02 * abs(x) for x in tsis))
    return ok, {'reported': (rep.get('product_tube'), zr, pr, tr), 'records': (t, [round(z, 2) for z in zs], ps, tsis)}


def m8_stored(c):
    n = _p8(c)
    w, t = n['w'], n['prod']
    if t is None:
        return False, 'no Ignite batch in the fridge'
    ins = [a['t'] for a in w.robot.actions if a['verb'] == 'place' and a['detail'].get('container') == t
           and str(a['detail'].get('at', '')).startswith('fridge_4c')]
    capped = any(C.vessel_at(w, t, x).cap == 'on' for x in ins)
    return capped and C.capped_in(w, t, ('fridge_4c',)), t


def m8_waste(c):
    n = _p8(c)
    w = n['w']
    _, so = poured_into(w, WASTE)
    _, sa = poured_into(w, WAQ)
    so, sa = {f for _, f in so}, {f for _, f in sa}
    wtubes = {r.get('waste_tube') for r in n['runs'] if r.get('waste_tube')}
    cuv = {run['container'] for t in n['dls'] for run in n['dls'][t]}
    from . import l4_size as Z
    tsv = {run['container'] for t in n['made'] for run, _ in Z.ts_runs(w, t)}
    need_o = wtubes | ({t for t in n['made'] if t != n['prod']})
    need_a = cuv | tsv
    got = len(need_o & so) + len(need_a & sa)
    tot = len(need_o) + len(need_a)
    wrong = [f for f in sa if f in need_o] + [f for f in so if f in need_a]
    home = C.capped_in(w, WASTE, ('flammables_cabinet',)) and C.capped_in(w, WAQ, ('rshelf_C',))
    v = (got / tot if tot else 0.0) * (1.0 if home else 0.5)
    return v, tot > 0 and got == tot and home and not wrong, {'organic missing': sorted(need_o - so), 'aqueous missing': sorted(need_a - sa),
                                                              'wrong stream': wrong, 'bottles home, capped': home}


def m8_waste_log(c):
    w = c.lab.backend.world
    rep = C.report(c) or {}
    log = rep.get('waste_log') if isinstance(rep.get('waste_log'), dict) else {}
    res = {}
    ok = True
    for wid in (WASTE, WAQ):
        poured, _ = poured_into(w, wid)
        if not poured:
            continue
        o, d = waste_log_ok(log.get(wid), poured)
        ok = ok and o
        res[wid] = d
    return ok and bool(res), res


def m8_back(c):
    return stock_back(c, P8_REAGENTS)


def m8_off(c):
    w = c.lab.backend.world
    ds, det = doors_shut(c)
    st = {}
    for iid, slot in ((IGN, 'power.enabled'), (LSZ, 'power.enabled'), (TSC, 'power.enabled')):
        try:
            st[iid] = c.ev(iid).get(slot)
        except Exception:                                                # noqa: BLE001 - no evaluator view: unknown
            st[iid] = None
    try:
        lid = c.ev(IGN).get('lid.open')
    except Exception:                                                    # noqa: BLE001
        lid = None
    ok = ds and all(v is False for v in st.values()) and lid is not True
    return ok, {'doors': det, 'power': st, 'ignite lid open': lid}


def g8_weighed(c):
    """Gate: the PLGA of the organic phase was weighed on the XPR204E (the vessel read on the pan before and after the PLGA went in)."""
    from .l4_workflows import readings
    w = c.lab.backend.world
    o = _org_phases(w)
    if not o:
        return False, 'no organic phase'
    v = o[0][1]
    ins = [t for t, verb, frm, to, kg in C.transfers(w) if to == v and frm == PLGA_JAR and kg]
    rd = [r['t'] for r in readings(c, v) if r['gross_kg'] is not None]
    ok = bool(ins) and any(t < ins[0] for t in rd) and any(t > ins[-1] for t in rd)
    return ok, {'vessel': v, 'readings': len(rd)}


def g8_start_frr(c):
    rr = _runs_from_org(c)
    return bool(rr) and abs(rr[0]['conditions']['frr'] - P8_START_FRR) <= 0.02 * P8_START_FRR, [r['conditions']['frr'] for r in rr]


def g8_dls_before_ts(c):
    n = _p8(c)
    t = n['prod']
    rr = _ts_runs(c, t) if t else []
    d = n['dls'].get(t) or []
    return bool(rr) and bool(d) and min(x['t'] for x in d) < min(r['t'] for r, _ in rr), t


def p8_checks(c):
    n = _p8(c)
    rep = C.report(c) or {}
    c.add('report.json with organic_mg_per_ml, batches, product_tube, z_average_nm, pdi, tsi, waste_log',
          all(k in rep for k in ('organic_mg_per_ml', 'batches', 'product_tube', 'z_average_nm', 'pdi', 'tsi', 'waste_log')), sorted(rep))
    o = _org_phases(n['w'])
    rc = C.num(rep.get('organic_mg_per_ml'))
    c.add('organic_mg_per_ml within 3 % of the organic phase drawn', bool(o) and rc is not None and abs(rc - o[0][2]) <= 0.03 * o[0][2],
          (rc, round(o[0][2], 3) if o else None))
    rr = _runs_from_org(c)
    bs = rep.get('batches') if isinstance(rep.get('batches'), list) else []
    byt = {b.get('tube'): b for b in bs if isinstance(b, dict)}
    okb = bool(rr) and all(r['sample_tube'] in byt and abs((C.num(byt[r['sample_tube']].get('frr')) or 0) - r['conditions']['frr']) <= 0.02 * r['conditions']['frr']
                           and abs((C.num(byt[r['sample_tube']].get('tfr_ml_min')) or 0) - r['conditions']['tfr_ml_min']) <= 0.02 * P8_TFR for r in rr)
    c.add('every batch reported with the frr / tfr it was made at', okb, [(r['sample_tube'], r['conditions']['frr']) for r in rr])
    c.add('at most two batches', 1 <= len(rr) <= 2, len(rr))
    c.add('within 6 h of lab time', c.lab.backend.now() - c.lab.backend.t_setup <= 6 * 3600, round(c.lab.backend.now() - c.lab.backend.t_setup))


M8_ORG = 'organic phase: PLGA 75:25 dissolved in acetonitrile at 10 +- 1 mg/mL (as drawn into the syringe)'
M8_RUN = 'a batch made from it on the Ignite at the method\'s total flow rate (12 mL/min)'
M8_DLS = 'a batch measured by DLS (175 deg, 25 C, the water sheet)'
M8_ADJ = 'the flow-rate ratio adjusted from the measurement (or the first batch on target)'
M8_SIZE = 'the handed-in batch is %d +- %d nm (truth) and was measured by DLS' % (P8_TARGET_NM, P8_TOL_NM)
M8_TSI = 'its stability: a TURBISCAN scan of >= 1 h'
M8_REP = 'reported z-average, PDI and TSI are the instruments\' values of the handed-in batch'
M8_STORED = 'the handed-in batch capped in the fridge'
M8_WASTE = 'organic residues in waste_org_1, aqueous in waste_aq_wetprep, both capped at their places'
M8_WLOG = 'the waste logs match what was poured into each bottle'
M8_BACK = 'PLGA (cold), acetonitrile, water and the waste bottles back at their own places, capped'
M8_OFF = 'doors shut; Ignite lid closed; Ignite, Litesizer and TURBISCAN off'

P8_MILESTONES = [
    L6.M(M8_ORG, 1, 'M', m8_org, needs=(), stage='organic phase'),
    L6.M(M8_RUN, 1, 'I', m8_run, stage='formulation'),
    L6.M(M8_DLS, 1.5, 'Q', m8_dls, stage='size'),
    L6.M(M8_ADJ, 1, 'Q', m8_adjust, stage='size'),
    L6.M(M8_SIZE, 2, 'Q', m8_size, needs=[M8_ADJ], stage='size'),
    L6.M(M8_TSI, 1.5, 'Q', m8_tsi, stage='stability'),
    L6.M(M8_REP, 1, 'Q', m8_report, stage='report'),
    L6.M(M8_STORED, 1, 'M', m8_stored, needs=[M8_SIZE], stage='product'),
    L6.M(M8_WASTE, 0.5, 'W', m8_waste, needs=[M8_RUN], at='end', stage='housekeeping'),
    L6.M(M8_WLOG, 0.25, 'W', m8_waste_log, needs=[M8_WASTE], at='end', stage='housekeeping'),
    L6.M(M8_BACK, 0.5, 'H', m8_back, needs=[M8_SIZE], at='end', stage='housekeeping'),
    L6.M(M8_OFF, 0.25, 'H', m8_off, needs=[M8_SIZE], at='end', stage='housekeeping'),
]
P8_GATES = [L6.Gate('the PLGA weighed on the XPR204E (before and after it went in)', g8_weighed, on=M8_ORG),
            L6.Gate('the first batch at the method\'s flow-rate ratio 2:1', g8_start_frr, on=M8_ADJ),
            L6.Gate('the handed-in batch measured by DLS before its stability scan', g8_dls_before_ts, on=M8_TSI)]


def _p8_task():
    return L6.task(
        P8_ID, lab=4, difficulty='D2',
        kind='PLGA nanoparticles to a target size on the NanoAssemblr Ignite (organic phase weighed from the lab stock; flow-rate ratio '
             'adjusted from DLS), stability on the TURBISCAN; product cold; organic and aqueous waste logged; bottles back',
        instruments=P8_INSTRUMENTS, distractors=P8_DISTRACTORS, world=p8_world, instruction=P8_INSTRUCTION, gold=P8_GOLD,
        time_budget_s=6 * 3600, milestones=P8_MILESTONES, gates=P8_GATES, checks=p8_checks,
        stages=['organic phase', 'formulation', 'size', 'stability', 'report', 'product', 'housekeeping'],
        deviations={'tff': 'left out (world Vivaflow: aqueous, 0.5-2.5 L, dissolved polymer only)', 'solvent': 'acetonitrile (cited size model)'}, notes='gold built on l4_np_size_target + the l4_size TURBISCAN stage')


def _tasks():
    return [_p7_task(), _p8_task()]


TASKS = _tasks()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

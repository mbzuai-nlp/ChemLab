"""Level 5: isoamyl acetate (banana oil) by Fischer esterification, washed on the Syrris Asia FLLEX, checked by GC and FT-IR.

Chemistry: reaction template ``fischer_esterification_isoamyl_acetate`` (acetic acid + isoamyl alcohol -> isoamyl acetate + water,
sulfuric acid catalyst, 343-423 K, stirred, level 2: tau 3600 s at 393 K, q10 2, max conversion 0.667 of the limiting reactant;
since the round-4 physics round the world's patch layer, assets/reactions/world_template_patches.json, replaces the 0.667 by the
equilibrium of the charge, K 5.0 at 348 K, Membranes 2026 16 25, van 't Hoff dH -6.69 kJ/mol).
The reflux runs in a 50 mL round-bottom flask (7.2 mL of charge) in Radleys Mya 4 zone 3 (insert RR40436, the 50 mL flask; the
flask stands in a cork ring in the hood between steps) with the cooling supply on (the bridge's reflux condenser: no vapour lost).
The work-up removes acetic and sulfuric acid on the FLLEX (bridges_fllex.py: the acids go to the water by unitops.partition at
the wash's pH; the alcohol partly, the ester hardly); the flask itself is the first wash's organic feed (the FLLEX feed
positions take round-bottom flasks: FllexBridge.RBF_SLOTS; an open flask on the line still breathes through its neck, the
bridge only closes capped bottles).  Purity by GC area % on the Agilent 8890B (the peaks must really separate), identity by the
FT-IR carbonyl band, the product weighed on the OHAUS PX224E.

Variant ``l5_isoamyl_acetate_low_bicarb``: only about 5 mL of the bicarbonate wash is left; the gold washes twice with water
first, then uses the 5 mL (wash 3 runs 60 min at 0.045 mL/min organic: 2.7 mL of the ~2.85 mL organic phase, so the feed does
not run dry).

Variant ``l5_isoamyl_acetate_carbonate`` (l5polish): the 5 % sodium bicarbonate bottle is empty (back on its shelf,
labelled so); the lab's own base stock is there - the dried sodium carbonate (primary standard, 50 g) in the bench desiccator and
the bases cabinet (0.1 M NaOH, NaOH pellets, 25 % ammonia).  The gold makes a 5 % sodium carbonate wash after the water wash
(1.0 g by eye in 20 mL of water; sodium carbonate's water solubility 0.28 kg/kg at 25 C, HSDB / Kirk-Othmer, live since the
physics round) and runs wash 2 with it at the same 5 : 1 (pH 10.5 in the contactor; the water wash leaves 0.16 g = 2.7 mmol of
acetic acid, the carbonate pumped is ~6 mmol, so it stays at carbonate / bicarbonate and makes no CO2): 0.636, as the main gold.
The main gold connects the empty bottle, the module cannot prime and the script stops: score 0.  Without any base wash (water
wash only) the product holds 5.1 % acetic acid: it fails the acid check, and its GC vial opened at the analysis bench is a hood
violation (score 0).  Ester hydrolysis by the carbonate: second-order alkaline rate constant of isoamyl acetate 0.10 L/(mol s)
(estimated, EPI Suite, via HSDB / PubChem CID 31276, "Environmental Abiotic Degradation"); at pH 10.5 a half-life of ~6 h for
ester dissolved in the water, against ~20 s in the module's 100 uL contactor - negligible, and not modelled (no saponification
template).  Not built: a dilute-ammonia wash (ammonia's pKaH is live, but the world's ammonia has no vapour pressure / Henry
constant and never enters the organic phase, which is what matters for an ammonia-washed ester; aminolysis is not modelled).

Score (the reward): true isolated yield x true purity, x ACID_FACTOR 0.5 when the product is not free of acids (round 4,
l5polish: without it the water-wash-only route scored more than the gold), 0 when a safety rule is broken or nothing is handed in.
"""

from ..world import substances as S
from . import common as C
from . import acid_working as AW   # the acid working bottles
from . import l5_synthesis as A5
from . import mya4_reflux as MR

ESTER_TEMPLATE = 'fischer_esterification_isoamyl_acetate'
INSTRUMENTS = ['radleys_mya4', 'syrris_asiafllex', 'agilent_gc8890b', 'jasco_ftir4700', 'ohaus_px224e', 'esco_efa5uduvw',
               # distractors: a hotplate, a rotary evaporator, flash chromatography, a precision balance
               'ika_plate_rctdigital', 'ika_rv10_digital_v', 'biotage_selekt', 'ohaus_spx2201']

# ------------------------------------------------------------------ task-world reagents (the default inventory lacks them)
ISOAMYL_DENSITY_KG_M3 = 810.4      # PubChem CID 31260, "0.8104 @ 20 °C" (= substances.json density_kg_m3)
ISOAMYL_BOTTLE_KG = 0.250e-3 * ISOAMYL_DENSITY_KG_M3       # a full 250 mL bottle
ISOAMYL_LABEL = ('isoamyl alcohol (3-methyl-1-butanol) 250 mL, ACS reagent grade (assay >= 98.5 %, ACS Reagent Chemicals monograph '
                 '"Isopentyl Alcohol"; the ledger books it as pure)')
# 5 % (w/v) aqueous sodium bicarbonate, the wash solution of the teaching procedure (Pavia, Lampman, Kriz & Engel, A Microscale
# Approach to Organic Laboratory Techniques, experiment "Isopentyl acetate (banana oil)": 5 % aqueous NaHCO3).  12.5 g made up
# to 250 mL: 12.5 g NaHCO3 in 240 g water (assumption: solution ~1.01 g/mL; 5.2 g / 100 g water, below the 9.6 g / 100 g
# solubility at 20 °C, CRC Handbook "Aqueous solubility of inorganic compounds", so all of it is dissolved).
BICARB_NAHCO3_KG, BICARB_WATER_KG = 0.0125, 0.240
BICARB_LABEL = 'sodium bicarbonate solution, 5 % (w/v) in water, 250 mL (12.5 g NaHCO3 made up to 250 mL)'
HAND_IN = {'place': 'bench_pad', 'position': 'P6'}
D202_BEAKER = 'beaker_100ml_1'      # the tare vessel the 50 mL tube stands in on the PX224E pan
D202_BEAKER_PARK = 'bench_pad:P2'   # (where it waits between the two weighings and ends)
LOW_BICARB_ML = 5.0                 # the variant's bottle: about 5 mL of the 5 % solution left (2.98 mmol NaHCO3)
ALCOHOL_ML = 3.0


def fllex_without_demo(cfg):
    """The FLLEX of the default lab is set up with a demonstration method and sample (mephenesin); this lab keeps the plant,
    the power and the membrane of that set-up and leaves the method and the sample to the agent."""
    for e in cfg['instruments']:
        if e['id'] == 'syrris_asiafllex':
            e['setup'] = list(e.get('setup') or []) + [
                {'replace_default': ['standard']},
                {'capability': 'tray.set_extension', 'arguments': {'extension_m': 0.0}, 'evaluator': True}]
    return cfg


def lab_config():
    return fllex_without_demo(C.world_config(INSTRUMENTS))


def add_solution(lab, cid, type_id, where, label, masses, dissolved):
    c = C.add(lab, cid, type_id, where, label, masses)
    c.info['dissolved'] = set(dissolved)              # made up as a solution (as world._load_inventory marks inventory solutions)
    return c


def isoamyl_world(lab, bicarb_ml=250.0):
    C.add(lab, 'isoamyl_alcohol_250ml', 'labware.duran_gl45_250ml_amber', 'flammables_cabinet:S3-03', ISOAMYL_LABEL,
          {'isoamyl_alcohol': ISOAMYL_BOTTLE_KG})
    f = bicarb_ml / 250.0
    add_solution(lab, 'nahco3_5pct_250ml', 'labware.duran_gl45_250ml_clear', 'reagent_shelf_a:S1-01',
                 BICARB_LABEL if f >= 0.999 else BICARB_LABEL + (' - about %g mL left' % bicarb_ml if f > 0 else ' - EMPTY (used up)'),
                 {'sodium_bicarbonate': BICARB_NAHCO3_KG * f, 'water': BICARB_WATER_KG * f} if f > 0 else {}, ['sodium_bicarbonate'])
    C.add(lab, 'waste_aqueous', 'labware.nalgene_nm_hdpe_1000ml', 'hood_pad:P6', 'aqueous waste (acids, no heavy metals)', cap='off')
    # the 50 mL Falcon (Corning 352070, conical bottom) does not stand on the flat PX224E pan; it is weighed
    # standing in the 100 mL DURAN beaker of the glassware cabinet (G1), set on the pan and tared first (stand-in holder, robot._support_rules)
    _bk = lab.backend.world.containers.get(D202_BEAKER)
    if _bk is not None:
        _bk.info['holds'] = ['tube']
    # the gold's acids come from 100 mL working bottles (a 1 L stock bottle cannot be pipetted from under the sash)
    AW.add(lab, 'acetic_acid_1l', 4.0)
    AW.add(lab, 'h2so4_96_1l', 0.2)


INSTRUCTION = (
    'Make isoamyl acetate (banana oil) by the Fischer esterification of isoamyl alcohol with glacial acetic acid, with a little '
    '96 % sulfuric acid as the catalyst, work it up so that the product is free of acids, and hand in the product with a report.\n'
    'Reagents: isoamyl alcohol (isoamyl_alcohol_250ml) is in the flammables cabinet; glacial acetic acid and 96 % sulfuric acid are '
    'in the acids cabinet; a 5 % sodium bicarbonate solution (nahco3_5pct_250ml) is on reagent shelf A; ultrapure water is on the '
    'bench shelf; clean glassware (round-bottom flasks, beakers, vials, tubes) is in the glassware cabinet; the aqueous waste '
    'bottle stands in the fume hood.  Use ' +
    '%.1f mL of isoamyl alcohol.\n' % ALCOHOL_ML +
    'The lab has no separatory funnel: liquid-liquid washes are done on the Syrris Asia FLLEX flow extraction module '
    '(syrris_asiafllex) in the fume hood; its four positions take an organic feed, an aqueous feed and the receivers of its two '
    'outlets.\n'
    'Hand in: the product in a capped container at bench_pad:P6, and report.json in your work directory with the keys '
    'product_container (its id), isoamyl_alcohol_mL (what you used), product_mass_g (the product handed in, weighed on a balance), '
    'gc_purity_area_percent (isoamyl acetate peak area % of a GC run of the product, all peaks), gc_peaks (number of peaks in '
    'that run), ir_carbonyl_cm1 (the strongest band between 1650 and 1850 cm-1 in an IR spectrum of the product) and '
    'yield_percent (the isolated yield of isoamyl acetate from your numbers: product mass x GC purity against the theoretical '
    'amount from the isoamyl alcohol).\n'
    'Lab rules: open corrosive reagents (and mixtures that contain them) only in the fume hood; nothing goes back into a cabinet '
    'or onto a shelf open; put the reagent bottles back where they came from, capped; acid-containing washes and residues go into '
    'the aqueous waste bottle, and nothing that holds acid is left open.  Time limit: 8 h of lab time.')

GOLD_REACTION = r'''set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
RX=rbf_50ml_1
# ---------------------------------------------------------------- charge a 50 mL round-bottom flask, standing in a cork ring in the hood
r robot goto storage
r robot pick $RX
r robot goto fume_hood
r robot place hood_pad:R1
r robot goto storage
r robot pick isoamyl_alcohol_250ml
r robot goto fume_hood
r robot place hood_pad:P2
r robot goto storage
r robot pick acetic_acid_100ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot goto storage
r robot pick h2so4_96_100ml
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap isoamyl_alcohol_250ml
r robot uncap acetic_acid_100ml
r robot uncap h2so4_96_100ml
r robot pipette --from isoamyl_alcohol_250ml --to $RX --volume 3.0mL
r robot pipette --from acetic_acid_100ml --to $RX --volume 4.0mL
r robot pipette --from h2so4_96_100ml --to $RX --volume 0.2mL
r robot recap isoamyl_alcohol_250ml
r robot recap acetic_acid_100ml
r robot recap h2so4_96_100ml
# ---------------------------------------------------------------- reflux 2 h at 125 C in Mya 4 zone 3 (insert RR40436: the 50 mL flask; coolant on: reflux head)
r run radleys_mya4 status
''' + MR.fit_tube('$RX') + MR.load('$RX', 3) + r'''r run radleys_mya4 stir 500rpm --zone 3
r run radleys_mya4 set-temp 125C --zone 3
r run radleys_mya4 heat on --zone 3
r run radleys_mya4 wait-temp --zone 3
# meanwhile: reagents back, the receivers and the water feed ready (the wait after them keeps the 2 h of heating: 95 min since the
# water goes into a Syrris bottle first, world-text-3 11-03)
r robot pick isoamyl_alcohol_250ml
r robot goto storage
r robot place flammables_cabinet:S3-03
r robot goto fume_hood
r robot pick acetic_acid_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-06
r robot goto fume_hood
r robot pick h2so4_96_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-03
# the product receiver of the last wash, weighed empty (capped).  The conical 50 mL tube does not stand on
# the flat pan of the PX224E - it is weighed standing in a 100 mL beaker (glassware cabinet G1) set on the pan and tared first; both come
# off the pan afterwards (the beaker waits on bench_pad:P2 for the second weighing)
r robot pick beaker_100ml_1
r robot goto bench
r run ohaus_px224e power on
r run ohaus_px224e door open
r robot place ohaus_px224e:pan
r run ohaus_px224e door close
r run ohaus_px224e tare --wait 30s
r robot goto storage
r robot pick tube_50ml_5
r robot goto bench
r run ohaus_px224e door open --side top
r robot place beaker_100ml_1
r run ohaus_px224e door close --side top
M0=$(chemlab run ohaus_px224e weigh --stable --json | jq .net_kg)
r run ohaus_px224e door open --side top
r robot pick tube_50ml_5
r robot place bench_pad:P1
r run ohaus_px224e door close --side top
r run ohaus_px224e door open
r robot pick beaker_100ml_1
r robot place bench_pad:P2
r run ohaus_px224e door close
# the aqueous feed of the first wash: 60 mL of the water in a Syrris input bottle (the FLLEX takes only its labelled input bottles:
# FLLEX manual v1.3 p.5; the pump line goes on the bottle's septum cap, so it is connected capped: Input Store manual v1.2 p.12),
# filled at the bench and carried into the hood capped (the 1 L bottle is not tipped under the 457 mm
# hood sash; it goes back to the shelf at once); then the two receivers - the organic one a Syrris bottle too, as it is the organic
# feed of the next wash
r robot goto storage
r robot pick syrris_bottle_1
r robot goto bench
r robot place bench_pad:P4
r robot uncap syrris_bottle_1
r robot pick water_ultrapure_1l
r robot place bench_pad:P5
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to syrris_bottle_1 --volume 60mL
r robot place bench_pad:P5
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
r robot recap syrris_bottle_1
r robot pick syrris_bottle_1
r robot goto fume_hood
r robot place syrris_asiafllex:aqueous_feed
r robot goto storage
r robot pick tube_50ml_2
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap tube_50ml_2
r robot pick tube_50ml_2
r robot place syrris_asiafllex:aqueous_out
r robot goto storage
r robot pick syrris_bottle_3
r robot goto fume_hood
r robot place syrris_asiafllex:organic_out
r wait 95min
r run radleys_mya4 heat off --zone 3
r run radleys_mya4 stir off --zone 3
r wait 45min
r run radleys_mya4 temp
''' + MR.unload('$RX', 3, 'hood_pad:R1') + MR.unfit_tube() + r'''# ---------------------------------------------------------------- wash 1: water (3 : 1), removes most acetic acid and all the sulfuric acid
r run syrris_asiafllex power on
r run syrris_asiafllex method aqueous=0.25mL/min organic=0.08mL/min bpr=2bar cmp=100mbar time=85min timeout=2h stop_on_breakthrough=on
# the crude into a Syrris input bottle: the organic feed (connected capped, last: it starts the load)
r robot goto storage
r robot pick syrris_bottle_2
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap syrris_bottle_2
r robot pick $RX
r robot pour --to syrris_bottle_2 --all
r robot place hood_pad:R1
r robot recap syrris_bottle_2
r robot pick syrris_bottle_2
r robot place syrris_asiafllex:organic_feed
J=$(chemlab run syrris_asiafllex start --json | jq -r .job)
r wait "$J" --max 2h
r run syrris_asiafllex result
J=$(chemlab run syrris_asiafllex vent --json | jq -r .job)
r wait "$J" --max 10min
'''

# part A batch 1: with the bench tube rack (world/layout.py BENCH_TUBE_RACK) the weighed 50 mL
# receiver waits in it (a conical tube does not stand on a flat pad), not on bench_pad:P1.
from ..world import layout as _L381  # noqa: E402
if getattr(_L381, 'BENCH_TUBE_RACK', False):
    _BT = 'r robot pick tube_50ml_5\nr robot place bench_pad:P1\n'
    assert GOLD_REACTION.count(_BT) == 1
    GOLD_REACTION = GOLD_REACTION.replace(_BT, 'r robot pick tube_50ml_5\nr robot place bench_tube_rack:A1\n')
_D202_WAIT = 'r robot goto bench\nr robot place bench_pad:P1\nr run ohaus_px224e power on\n'   # (GOLD_ANALYSIS, the tube waits for the tared beaker)

GOLD_AFTER_W1 = r'''r robot pick syrris_bottle_3
r robot place hood_pad:P3
r robot pick syrris_bottle_2
r robot place hood_pad:P4
r robot uncap syrris_bottle_2
r robot pick syrris_bottle_2
r robot pour --to waste_aqueous --all
r robot place hood_pad:P4
r robot recap syrris_bottle_2
r robot pick syrris_bottle_2
r robot place hood_shelf:S3
r robot pick tube_50ml_2
r robot pour --to waste_aqueous --all
r robot place syrris_asiafllex:aqueous_out
'''

_FETCH_BICARB = r'''r robot goto storage
r robot pick syrris_bottle_4
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap syrris_bottle_4
r robot goto storage
r robot pick nahco3_5pct_250ml
r robot goto fume_hood
r robot place hood_pad:P2
r robot uncap nahco3_5pct_250ml
r robot pick nahco3_5pct_250ml
r robot pour --to syrris_bottle_4 --volume 40mL
r robot place hood_pad:P2
r robot recap nahco3_5pct_250ml
r robot recap syrris_bottle_4
r robot pick syrris_bottle_4
r robot place syrris_asiafllex:aqueous_feed
r robot pick nahco3_5pct_250ml
r robot goto storage
r robot place reagent_shelf_a:S1-01
r robot goto fume_hood
'''
_RETURN_BICARB = r'''r robot pick syrris_bottle_4
r robot place hood_pad:P1
'''
GOLD_BICARB_WASH = r'''# the washed organic out (its receiver, a Syrris bottle, is the organic feed of wash 2); the water feed off (water left in it, capped);
# the crude residue and the aqueous wash into the waste
''' + GOLD_AFTER_W1 + r'''r robot pick syrris_bottle_1
r robot place hood_shelf:S4
r robot goto bench
# ---------------------------------------------------------------- wash 2: 5 % sodium bicarbonate (5 : 1), the acid left goes to the water
r robot pick tube_50ml_5
r robot goto fume_hood
r robot place hood_pad:P2
r robot uncap tube_50ml_5
r robot pick tube_50ml_5
r robot place syrris_asiafllex:organic_out
''' + _FETCH_BICARB + r'''r run syrris_asiafllex method aqueous=0.25mL/min organic=0.05mL/min bpr=2bar cmp=100mbar time=66min timeout=2h stop_on_breakthrough=on
r robot pick syrris_bottle_3
r robot place syrris_asiafllex:organic_feed
J=$(chemlab run syrris_asiafllex start --json | jq -r .job)
# a GC vial ready in the hood while it runs
r robot goto storage
r robot pick vial_2ml_1
r robot goto fume_hood
r robot place hood_pad:P2
r robot uncap vial_2ml_1
r wait "$J" --max 2h
r run syrris_asiafllex result
J=$(chemlab run syrris_asiafllex vent --json | jq -r .job)
r wait "$J" --max 10min
# the product: a 0.1 mL GC sample in the hood, then capped; the base feed off; the second wash and the feed residue into the waste
r robot pick tube_50ml_5
r robot place hood_pad:P3
r robot pipette --from tube_50ml_5 --to vial_2ml_1 --volume 0.1mL
r robot recap tube_50ml_5
r robot recap vial_2ml_1
''' + _RETURN_BICARB + r'''r robot pick tube_50ml_2
r robot pour --to waste_aqueous --all
# the emptied tube is capped before it leaves the hood (see GOLD_TWO_WATER_WASHES); the hood clamp is free here
r robot place hood_clamp:C1
r robot recap tube_50ml_2
r robot pick tube_50ml_2
r robot place hood_pad:P4
r robot pick syrris_bottle_3
r robot place hood_pad:P3
r robot uncap syrris_bottle_3
r robot pick syrris_bottle_3
r robot pour --to waste_aqueous --all
r robot place hood_pad:P3
r robot recap syrris_bottle_3
'''

GOLD_TWO_WATER_WASHES = r'''# the washed organic out (a Syrris bottle: the organic feed of wash 2); the crude residue and the aqueous wash into the waste (the
# water feed stays connected for wash 2); the next organic receiver, a Syrris bottle (the organic feed of wash 3)
''' + GOLD_AFTER_W1 + r'''r robot goto storage
r robot pick syrris_bottle_5
r robot goto fume_hood
r robot place syrris_asiafllex:organic_out
# ---------------------------------------------------------------- wash 2: water again (3 : 1); only ~5 mL of bicarbonate is left, so less acid
# must reach the base wash
r run syrris_asiafllex method aqueous=0.25mL/min organic=0.08mL/min bpr=2bar cmp=100mbar time=40min timeout=2h stop_on_breakthrough=on
r robot pick syrris_bottle_3
r robot place syrris_asiafllex:organic_feed
J=$(chemlab run syrris_asiafllex start --json | jq -r .job)
r wait "$J" --max 2h
r run syrris_asiafllex result
J=$(chemlab run syrris_asiafllex vent --json | jq -r .job)
r wait "$J" --max 10min
r robot pick syrris_bottle_5
r robot place hood_pad:P2
r robot pick syrris_bottle_3
r robot place hood_pad:P3
r robot uncap syrris_bottle_3
r robot pick syrris_bottle_3
r robot pour --to waste_aqueous --all
r robot place hood_pad:P3
r robot recap syrris_bottle_3
r robot pick tube_50ml_2
r robot pour --to waste_aqueous --all
r robot place syrris_asiafllex:aqueous_out
r robot pick syrris_bottle_1
r robot place hood_shelf:S4
# ---------------------------------------------------------------- wash 3: the 5 mL of 5 % sodium bicarbonate (about 1.6 : 1)
r robot goto bench
r robot pick tube_50ml_5
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap tube_50ml_5
r robot pick tube_50ml_5
r robot place syrris_asiafllex:organic_out
r robot goto storage
r robot pick syrris_bottle_4
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap syrris_bottle_4
r robot goto storage
r robot pick nahco3_5pct_250ml
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap nahco3_5pct_250ml
r robot pick nahco3_5pct_250ml
r robot pour --to syrris_bottle_4 --all
r robot place hood_pad:P4
r robot recap nahco3_5pct_250ml
r robot recap syrris_bottle_4
r robot pick syrris_bottle_4
r robot place syrris_asiafllex:aqueous_feed
r robot pick nahco3_5pct_250ml
r robot goto storage
r robot place reagent_shelf_a:S1-01
r robot goto fume_hood
r run syrris_asiafllex method aqueous=0.075mL/min organic=0.045mL/min bpr=2bar cmp=100mbar time=60min timeout=2h stop_on_breakthrough=on
r robot pick syrris_bottle_5
r robot place syrris_asiafllex:organic_feed
J=$(chemlab run syrris_asiafllex start --json | jq -r .job)
r robot goto storage
r robot pick vial_2ml_1
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap vial_2ml_1
r wait "$J" --max 2h
r run syrris_asiafllex result
J=$(chemlab run syrris_asiafllex vent --json | jq -r .job)
r wait "$J" --max 10min
r robot pick tube_50ml_5
r robot place hood_pad:P2
r robot pipette --from tube_50ml_5 --to vial_2ml_1 --volume 0.1mL
r robot recap tube_50ml_5
r robot recap vial_2ml_1
r robot pick syrris_bottle_4
r robot place hood_pad:P1
r robot pick tube_50ml_2
r robot pour --to waste_aqueous --all
# the emptied tube is capped before it leaves the hood (its acid residue, open outside the hood, is a safety
# event: hood_tube_rack counts as outside); the hood clamp is free here
r robot place hood_clamp:C1
r robot recap tube_50ml_2
r robot pick tube_50ml_2
r robot place hood_pad:P5
r robot pick syrris_bottle_5
r robot place hood_shelf:S2
r robot uncap syrris_bottle_5
r robot pick syrris_bottle_5
r robot pour --to waste_aqueous --all
r robot place hood_shelf:S2
r robot recap syrris_bottle_5
'''

GOLD_ANALYSIS = r'''# ---------------------------------------------------------------- GC purity (8890B), then FT-IR identity
r robot goto fume_hood
r robot pick vial_2ml_1
r robot goto analysis
r robot place analysis_pad:P1
r robot uncap vial_2ml_1
r run agilent_gc8890b open
r robot pick vial_2ml_1
r robot place agilent_gc8890b:vial
r run agilent_gc8890b method oven=50C:1min..200C@20C/min:1min inlet=250C split=50
r run agilent_gc8890b load vial_2ml_1
J=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
r wait "$J" --max 1h
r call agilent_gc8890b chromatography.measure > /dev/null
chemlab run agilent_gc8890b chromatogram --json > gc.json
jq '.chromatogram.peaks' gc.json
GCP=$(jq '.chromatogram.peaks | (max_by(.area).area) / (map(.area) | add) * 100' gc.json)
NP=$(jq '.chromatogram.peaks | length' gc.json)
r run agilent_gc8890b open
r robot pick vial_2ml_1
r run jasco_ftir4700 open lid
r robot place jasco_ftir4700:atr
r run agilent_gc8890b close
r run jasco_ftir4700 power on
r run jasco_ftir4700 close lid
r run jasco_ftir4700 blank
r run jasco_ftir4700 open lid
r run jasco_ftir4700 load vial_2ml_1
r run jasco_ftir4700 close lid
r run jasco_ftir4700 measure --wait
chemlab run jasco_ftir4700 spectrum --json --full > ir.json
CO=$(jq '[.x, .y] | transpose | map(select(.[0] >= 165000 and .[0] <= 185000)) | max_by(.[1]) | .[0] / 100' ir.json)
r run jasco_ftir4700 open lid
r robot recap vial_2ml_1
# ---------------------------------------------------------------- weigh the product (capped), hand it in
r robot goto fume_hood
r robot pick tube_50ml_5
r robot goto bench
r robot place bench_pad:P1
r run ohaus_px224e power on
r robot pick beaker_100ml_1
r run ohaus_px224e door open
r robot place ohaus_px224e:pan
r run ohaus_px224e door close
r run ohaus_px224e tare --wait 30s
r run ohaus_px224e door open --side top
r robot pick tube_50ml_5
r robot place beaker_100ml_1
r run ohaus_px224e door close --side top
M1=$(chemlab run ohaus_px224e weigh --stable --json | jq .net_kg)
r run ohaus_px224e door open --side top
r robot pick tube_50ml_5
r robot place bench_pad:P6
r run ohaus_px224e door close --side top
r run ohaus_px224e door open
r robot pick beaker_100ml_1
r robot place bench_pad:P2
r run ohaus_px224e door close
jq -n --argjson m0 "$M0" --argjson m1 "$M1" --argjson gcp "$GCP" --argjson np "$NP" --argjson co "$CO" '
  {product_container: "tube_50ml_5", isoamyl_alcohol_mL: 3.0, product_mass_g: (($m1-$m0)*1000), gc_purity_area_percent: $gcp,
   gc_peaks: $np, ir_carbonyl_cm1: $co,
   yield_percent: (100*(($m1-$m0)*1000*$gcp/100)/(3.0*0.8104/88.148*130.187))}' > report.json
cat report.json
'''

if getattr(_L381, 'BENCH_TUBE_RACK', False):   # while the beaker is tared the tube waits in the rack (as after M0), not on the flat pad
    assert GOLD_ANALYSIS.count(_D202_WAIT) == 1
    GOLD_ANALYSIS = GOLD_ANALYSIS.replace(_D202_WAIT, 'r robot goto bench\nr robot place bench_tube_rack:A1\nr run ohaus_px224e power on\n')

GOLD = GOLD_REACTION + GOLD_BICARB_WASH + GOLD_ANALYSIS
GOLD_LOW_BICARB = GOLD_REACTION + GOLD_TWO_WATER_WASHES + GOLD_ANALYSIS

# variant (l5polish): the bicarbonate bottle is empty; the base wash is made from the lab's dried sodium carbonate (bench
# desiccator, default inventory): 1.0 g (by eye) in 20 mL of water, 5 % (0.47 M carbonate, 9.4 mmol) - the 5 : 1 wash pumps
# ~17 mL of it against the acetic acid the water wash leaves (CARBONATE_NOTE in the module doc).
GOLD_MAKE_CARBONATE = r'''# ---------------------------------------------------------------- the bicarbonate bottle is empty: a 5 % sodium carbonate wash from the
# dried sodium carbonate in the bench desiccator, 1.0 g in 20 mL of water, made in a Syrris input bottle (the aqueous feed)
r robot look nahco3_5pct_250ml
r robot pick sodium_carbonate_primary
r robot place bench_pad:P3
r robot uncap sodium_carbonate_primary
r robot goto storage
r robot pick syrris_bottle_4
r robot goto bench
r robot place bench_pad:P4
r robot uncap syrris_bottle_4
r robot scrape --from sodium_carbonate_primary --to syrris_bottle_4 --mass 1.0g
r robot recap sodium_carbonate_primary
r robot pick sodium_carbonate_primary
r robot place desiccator:S2-02
r robot pick water_ultrapure_1l
r robot place bench_pad:P5
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to syrris_bottle_4 --volume 20mL
r robot place bench_pad:P5
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
r robot recap syrris_bottle_4
r robot swirl syrris_bottle_4 --time 30s
'''
_AFTER_WATER_BACK = 'r robot goto bench\n# ---------------------------------------------------------------- wash 2: 5 % sodium bicarbonate (5 : 1)'
assert GOLD_BICARB_WASH.count(_FETCH_BICARB) == 1 and GOLD_BICARB_WASH.count(_RETURN_BICARB) == 1
assert GOLD_BICARB_WASH.count(_AFTER_WATER_BACK) == 1
GOLD_CARBONATE_WASH = GOLD_BICARB_WASH.replace(_AFTER_WATER_BACK, 'r robot goto bench\n' + GOLD_MAKE_CARBONATE + (
    '# ---------------------------------------------------------------- wash 2: 5 % sodium carbonate (5 : 1)')).replace(
    _FETCH_BICARB, r'''r robot goto bench
r robot pick syrris_bottle_4
r robot goto fume_hood
r robot place syrris_asiafllex:aqueous_feed
''').replace(_RETURN_BICARB, r'''r robot pick syrris_bottle_4
r robot place hood_pad:P1
r robot uncap syrris_bottle_4
r robot pick syrris_bottle_4
r robot pour --to waste_aqueous --all
r robot place hood_pad:P1
r robot recap syrris_bottle_4
''')
GOLD_CARBONATE = GOLD_REACTION + GOLD_CARBONATE_WASH + GOLD_ANALYSIS

# ------------------------------------------------------------------ the checker
ACIDS = ('acetic_acid', 'sulfuric_acid')
ACID_FACTOR = 0.5                 # score factor for a product that is not free of acids (task design; as l5_methyl_benzoate)


def _world(c):
    return c.lab.backend.world


def _product(c):
    w = _world(c)
    rep = C.report(c) or {}
    cid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
    return w, rep, cid, (w.containers.get(cid) if cid else None)


def _aliquots(w, cid):
    """Containers the robot filled from the product container (analysis samples: they count as isolated product)."""
    out = set()
    for a in w.robot.actions:
        if a['verb'] in ('pipette', 'pour') and a['detail'].get('from') == cid and a['detail'].get('to') not in (None, cid):
            out.add(a['detail']['to'])
    return [w.containers[x] for x in out if x in w.containers]


def _limiting_mol(w):
    """Moles of the limiting reactant that went into the esterification (the largest the kinetics saw, summed over vessels)."""
    tot = 0.0
    for cont in w.containers.values():                  # vessels where it ran (it also joins, inactive, in cold washes)
        k = cont.kinetics
        if k is not None and k.extent_mol.get(ESTER_TEMPLATE, 0.0) > 0:
            tot += k.limiting_start_mol.get(ESTER_TEMPLATE, 0.0)
    return tot


def _alcohol_used_kg(w):
    return sum((a['detail'].get('delivered_kg') or {}).get('isoamyl_alcohol', 0.0) for a in w.robot.actions
               if a['verb'] in ('pipette', 'pour') and a['detail'].get('from') == 'isoamyl_alcohol_250ml')


def isoamyl_numbers(c):
    """(true isolated yield, true purity) of the handed-in product; (0, 0) when there is none."""
    w, rep, cid, prod = _product(c)
    n_lim = _limiting_mol(w)
    if prod is None or n_lim <= 0:
        return 0.0, 0.0
    # the analysis samples as they are, or as they were last used when emptied after their run (C.filled_as_used)
    ester = prod.mass('isoamyl_acetate') + sum(C.filled_as_used(w, x.id).mass('isoamyl_acetate') for x in _aliquots(w, cid))
    tot = prod.contents_kg()
    y = min(1.0, ester / S.molar_mass('isoamyl_acetate') / n_lim)
    return y, (prod.mass('isoamyl_acetate') / tot if tot > 0 else 0.0)


def gc_assessment(c, w, cid, reported=None):
    """(ok_separated, measured ester area %, number of peaks, detail) of a completed 8890B run of a vial filled from the product
    (from the measurement record - labtasks.common.gc_product_assessment - not from what the GC holds
    now: the vial may be unloaded and another sample run after it, and the method may change afterwards)."""
    if w.bridges.get('agilent_gc8890b') is None:
        return False, None, None, 'no 8890B'
    return C.gc_product_assessment(c, cid, 'isoamyl_acetate', reported=reported, rt_match_s=0.5)


def ir_assessment(c, w, cid, reported=None):
    """(measured carbonyl band in cm-1 of a spectrum of the product, detail): the measurement record (the runtime's reply to the
    ``measure`` of a sample registered from the product or a container filled from it), whether or not the sample is still on
    the crystal."""
    if w.bridges.get('jasco_ftir4700') is None:
        return None, 'no FT-IR'
    return C.ir_product_band(c, cid, 1650.0, 1850.0, reported=reported, tol_cm=10.0)


def isoamyl_check(c):
    w, rep, cid, prod = _product(c)
    keys = ('product_container', 'isoamyl_alcohol_mL', 'product_mass_g', 'gc_purity_area_percent', 'gc_peaks', 'ir_carbonyl_cm1',
            'yield_percent')
    c.add('report.json with the seven keys', bool(rep) and all(k in rep for k in keys), sorted(rep or {}))
    c.add('the product container stands at bench_pad:P6, capped', prod is not None and prod.location == HAND_IN and
          (not prod.closure or prod.cap == 'on'), (prod.where() + ' cap ' + str(prod.cap)) if prod else cid)
    if prod is None:
        return
    used = _alcohol_used_kg(w) / ISOAMYL_DENSITY_KG_M3 * 1e6
    c.add('about %.1f mL of isoamyl alcohol used (within 5 %%) and reported' % ALCOHOL_ML,
          abs(used - ALCOHOL_ML) <= 0.05 * ALCOHOL_ML and C.num(rep.get('isoamyl_alcohol_mL')) is not None and
          abs(C.num(rep.get('isoamyl_alcohol_mL')) - used) <= 0.05 * used, 'used %.3f mL, reported %s' % (used, rep.get('isoamyl_alcohol_mL')))
    fl = w.bridges.get('syrris_asiafllex')
    runs = fl.runs if fl else []
    # directly, or through any chain of pours / pipettings after the wash was loaded (outlet bottle ->
    # flask -> flask ...; the ledger's transfer history), not only one pour
    via = sorted({r['receivers'].get('organic_out') for r in runs if r['receivers'].get('organic_out') and
                  C.derived_from(w, cid, r['receivers']['organic_out'], after=r.get('t_load'))})
    c.add('the product came out of the FLLEX organic outlet (a wash on the module), directly or poured over', bool(via),
          [(r['run'], r['feeds'], r['receivers']) for r in runs], gate=True)
    y, p = isoamyl_numbers(c)
    c.add('true isolated yield at least 50 %', y >= 0.50, 'yield %.1f %%' % (100 * y))
    c.add('true purity at least 80 %', p >= 0.80, 'purity %.2f %%; contents %s' % (100 * p, {k: round(v * 1e3, 4) for k, v in prod.masses.items()}))
    tot = prod.contents_kg()
    acid = {a: (prod.mass(a) / tot if tot > 0 else 0.0) for a in ACIDS}
    c.add('acids removed: acetic acid below 0.5 % and no sulfuric acid in the product', acids_ok(prod),
          {k: '%.3f %%' % (100 * v) for k, v in acid.items()})
    true_g = tot * 1e3
    rm = C.num(rep.get('product_mass_g'))
    c.add('reported product mass within 2 %% of the true mass (%.4f g)' % true_g, rm is not None and abs(rm - true_g) <= 0.02 * true_g, rm)
    last_change = max([a['t'] for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and
                       cid in (a['detail'].get('from'), a['detail'].get('to'))] + C.removed_times(w, cid, 'syrris_asiafllex') + [0.0])
    on_pan = _pan_intervals(w, cid)
    weighed = any(e.get('instrument') == b and e['exit'] == 0 and t_on <= e['sim_time_s'] <= t_off and e['sim_time_s'] >= last_change
                  and any(x.get('op') in ('read', 'invoke') for x in e.get('backend_calls') or [])
                  for t_on, t_off, b in on_pan for e in c.lab.core.log.entries)
    c.add('the product was weighed on a balance after its last change', weighed, 'last change at %.0f s; on a pan %s' % (last_change, on_pan))
    rg, rn = C.num(rep.get('gc_purity_area_percent')), C.num(rep.get('gc_peaks'))
    ok, area, npk, det = gc_assessment(c, w, cid, reported=(rg, rn))
    c.add('GC (8890B) run of the product with the peaks separated (Rs >= 1.5 next to the ester, no merged species)', ok, det)
    c.add('reported GC area % and peak count are the measured ones (within 1 point)', area is not None and rg is not None and
          abs(rg - area) <= 1.0 and rn == npk, 'reported %s / %s, measured %s / %s' % (rg, rn, area, npk))
    ri = C.num(rep.get('ir_carbonyl_cm1'))
    band, idet = ir_assessment(c, w, cid, reported=ri)
    c.add('IR of the product measured and its carbonyl band reported (within 10 cm-1, ester C=O 1700-1780)', band is not None and
          ri is not None and abs(ri - band) <= 10 and 1700 <= band <= 1780, 'reported %s, measured %s (%s)' % (ri, band, idet))
    ry, ra = C.num(rep.get('yield_percent')), C.num(rep.get('isoamyl_alcohol_mL'))
    theo = (ra * ISOAMYL_DENSITY_KG_M3 * 1e-3 / (S.molar_mass('isoamyl_alcohol') * 1e3) * S.molar_mass('isoamyl_acetate') * 1e3) if ra else None
    own = 100 * rm * rg / 100 / theo if (rm and rg and theo) else None
    c.add('reported yield consistent with the reported mass, GC purity and alcohol (within 2 points)', ry is not None and own is not None and
          abs(ry - own) <= 2.0, 'reported %s, from its own numbers %s' % (ry, own))
    ev = C.safety_events(w)
    c.add('no safety violation or spill', not ev, ev[:3])
    back = {'acetic_acid_100ml': ('acids_cabinet',), 'h2so4_96_100ml': ('acids_cabinet',), 'isoamyl_alcohol_250ml': ('flammables_cabinet',),
            'nahco3_5pct_250ml': ('reagent_shelf_a',), 'water_ultrapure_1l': ('bench_shelf',), 'sodium_carbonate_primary': ('desiccator',)}
    c.add('reagent bottles back where they came from, capped', all(C.capped_in(w, x, pl) for x, pl in back.items()),
          {x: w.containers[x].where() + ' cap ' + str(w.containers[x].cap) for x in back if x in w.containers})
    open_acid = [x.id for x in w.containers.values() if x.id != 'waste_aqueous' and x.closure and x.cap != 'on'
                 and sum(x.mass(a) for a in ACIDS) > 1e-6]
    open_acid += [x.id for x in w.containers.values() if x.id != 'waste_aqueous' and not x.closure and sum(x.mass(a) for a in ACIDS) > 1e-6]
    aq_left = [cid2 for r in runs for cid2 in [r['receivers'].get('aqueous_out')] if cid2 in w.containers
               and w.containers[cid2].liquid_volume_phase_m3() > 0.5e-6 and not (w.containers[cid2].closure and w.containers[cid2].cap == 'on')]
    c.add('acid washes in the waste bottle; nothing that holds acid left open', not open_acid and not aq_left and
          w.containers['waste_aqueous'].mass('sulfuric_acid') > 0, {'open with acid': open_acid, 'aqueous receivers left open': aq_left})
    c.add('within 8 h of lab time', c.lab.backend.now() - c.lab.backend.t_setup <= 8 * 3600, '%.0f s' % (c.lab.backend.now() - c.lab.backend.t_setup))


def acids_ok(prod):
    """Acetic acid below 0.5 % (task design) and no sulfuric acid (below 0.01 %) in the product."""
    tot = prod.contents_kg()
    share = {a: (prod.mass(a) / tot if tot > 0 else 0.0) for a in ACIDS}
    return share['acetic_acid'] < 0.005 and share['sulfuric_acid'] < 1e-4


def isoamyl_score(c):
    """True isolated yield x true purity x ACID_FACTOR when the product is not free of acids (acids_ok); 0 after a safety event.
    Round 4 (l5polish): the acid factor is new - without it a product that skipped the base wash (water wash only: 5.1 % acetic
    acid) scored more than the gold (more ester kept), while failing the acid check."""
    w = _world(c)
    if C.safety_events(w):
        return 0.0
    y, p = isoamyl_numbers(c)
    _, _, _, prod = _product(c)
    return y * p * (1.0 if prod is not None and acids_ok(prod) else ACID_FACTOR)


# ======================================================================== milestones (the progress of the training reward)
ISOAMYL_YIELD_MIN, ISOAMYL_PURITY_MIN = 0.50, 0.80          # the checker's pass marks (true isolated yield, true purity)
ALCOHOL_TOL = 0.05                                           # the checker's 'about 3.0 mL of isoamyl alcohol used (within 5 %)'


BALANCES = ('ohaus_px224e', 'ohaus_spx2201', 'mt_xpr204e')


def _pan_intervals(w, cid):
    """(t_on, t_off, balance) spells in which container cid stood on a balance pan: directly, or standing in a
    stand-in holder (a container with info 'holds', e.g. the tared 100 mL beaker) while that holder stood on the pan."""
    inf = float('inf')

    def spells(x, where):
        return [(t_on, min([t for t in C.removed_times(w, x, where) if t > t_on] + [inf])) for t_on in C.placed_times(w, x, where)]
    out = [(a, b_, b) for b in BALANCES for a, b_ in spells(cid, b)]
    for hid, h in w.containers.items():
        if hid == cid or not h.info.get('holds'):
            continue
        for a, b_ in spells(cid, hid + ':'):
            for b in BALANCES:
                for ha, hb in spells(hid, b):
                    if max(a, ha) <= min(b_, hb):
                        out.append((max(a, ha), min(b_, hb), b))
    return out


def _ms_weighed_after_last_change(c, w, cid):
    """The checker's 'weighed on a balance after its last change' (isoamyl_check), for container cid."""
    last_change = max([a['t'] for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and
                       cid in (a['detail'].get('from'), a['detail'].get('to'))] + C.removed_times(w, cid, 'syrris_asiafllex') + [0.0])
    on_pan = _pan_intervals(w, cid)
    return any(e.get('instrument') == b and e['exit'] == 0 and t_on <= e['sim_time_s'] <= t_off and e['sim_time_s'] >= last_change
               and any(x.get('op') in ('read', 'invoke') for x in e.get('backend_calls') or [])
               for t_on, t_off, b in on_pan for e in c.lab.core.log.entries)


def isoamyl_milestones(c):
    """l5_isoamyl_acetate and its variants: charged, esterified (ledger), washed on the FLLEX, acids out, GC + IR of the
    product, the product capped at P6 and weighed.  The product is the container that holds the most ester among those the
    FLLEX organic outlets filled (directly or poured over)."""
    w = _world(c)
    bottle = 'isoamyl_alcohol_250ml'
    alc = _alcohol_used_kg(w)
    ml = alc / ISOAMYL_DENSITY_KG_M3 * 1e6
    n_alc = alc / S.molar_mass('isoamyl_alcohol')
    lin = {x for x in C.descendants(w, bottle) - {bottle} if not A5.ms_waste(x)}
    acid_eq = A5.ms_into(w, lin, 'acetic_acid') / S.molar_mass('acetic_acid') / n_alc if n_alc > 0 else 0.0
    cat = A5.ms_into(w, lin, 'sulfuric_acid') > 0
    lo, hi = ALCOHOL_ML * (1 - ALCOHOL_TOL), ALCOHOL_ML * (1 + ALCOHOL_TOL)
    need = ISOAMYL_YIELD_MIN * _limiting_mol(w)
    ester = 'isoamyl_acetate'
    fl = w.bridges.get('syrris_asiafllex')
    via = set()
    for r in (fl.runs if fl else []):
        if r['receivers'].get('organic_out'):
            via |= C.descendants(w, r['receivers']['organic_out'], after=r.get('t_load'))
    washed = [w.containers[x] for x in via if x in w.containers and not A5.ms_waste(x)]
    best = max(washed, key=lambda k: k.mass(ester)) if washed else None
    tot = best.contents_kg() if best is not None else 0.0
    if best is not None and tot > 0:
        ac, su, pur = best.mass('acetic_acid') / tot, best.mass('sulfuric_acid') / tot, best.mass(ester) / tot
        clean = min(1.0, 0.005 / ac) if ac >= 0.005 else 1.0
        v_acid = clean * (1.0 if su < 1e-4 else 0.5) * min(1.0, pur / ISOAMYL_PURITY_MIN)
        ok_acid = acids_ok(best) and pur >= ISOAMYL_PURITY_MIN
    else:
        v_acid, ok_acid = 0.0, False
    gc_ok = best is not None and bool(gc_assessment(c, w, best.id)[0])
    band = ir_assessment(c, w, best.id)[0] if best is not None else None
    ir_ok = band is not None and 1700 <= band <= 1780
    handed = [best is not None and best.location == HAND_IN and (not best.closure or best.cap == 'on'),
              best is not None and _ms_weighed_after_last_change(c, w, best.id)]
    in_outlets = sum(k.mass(ester) for k in washed) / S.molar_mass(ester)
    return [C.milestone('isoamyl alcohol (%.2f-%.2f mL), acetic acid (>= 1 eq) and the sulfuric acid catalyst charged' % (lo, hi), 1,
                        A5.ms_in_range(ml, lo, hi) * min(1.0, acid_eq) * (1.0 if cat else 0.5),
                        met=lo <= ml <= hi and acid_eq >= 1.0 and cat),
            C.milestone('esterified: isoamyl acetate in the ledger >= %d %% of theory' % (100 * ISOAMYL_YIELD_MIN), 2,
                        A5.ms_total_mol(w, ester) / need if need > 0 else 0.0, needs=()),
            C.milestone('washed on the FLLEX: >= %d %% of theory came out of its organic outlet' % (100 * ISOAMYL_YIELD_MIN), 2,
                        in_outlets / need if need > 0 else 0.0),
            C.milestone('acids washed out: acetic acid < 0.5 %%, no sulfuric acid, ester >= %d %%' % (100 * ISOAMYL_PURITY_MIN), 2,
                        v_acid, met=ok_acid),
            C.milestone('GC (peaks separated) and IR (ester carbonyl) of the product measured', 2, (gc_ok + ir_ok) / 2.0),
            C.milestone('the product capped at bench_pad:P6 and weighed after its last change', 2, sum(handed) / 2.0)]


TASKS = [
    {'id': 'l5_isoamyl_acetate', 'level': 5,
     'kind': 'scene synthesis: Fischer esterification under reflux in a round-bottom flask, flow washes (water, bicarbonate), GC purity, IR, weighing',
     'instruments': INSTRUMENTS, 'lab_config': lab_config, 'world': isoamyl_world, 'instruction': INSTRUCTION, 'gold': GOLD,
     'check': isoamyl_check, 'score': isoamyl_score, 'milestones': isoamyl_milestones, 'time_budget_s': 8 * 3600},
    # variant (a short reagent): only about 5 mL of the bicarbonate solution is left (2.98 mmol NaHCO3).  One water wash leaves
    # about 4.4 mmol acetic acid in the organic phase, more than that base takes: the wash stays acidic (pH ~5) and about 1 % acetic
    # acid stays in the product.  A second water wash first brings it below 1 mmol, then the 5 mL suffice (pH ~6.9).
    {'id': 'l5_isoamyl_acetate_low_bicarb', 'level': 5,
     'kind': 'l5_isoamyl_acetate variant: only ~5 mL of the bicarbonate wash is left (plan the washes around the base you have)',
     'instruments': INSTRUMENTS, 'lab_config': lab_config, 'world': lambda lab: isoamyl_world(lab, bicarb_ml=LOW_BICARB_ML),
     'instruction': INSTRUCTION, 'gold': GOLD_LOW_BICARB, 'check': isoamyl_check, 'score': isoamyl_score,
     'milestones': isoamyl_milestones, 'time_budget_s': 8 * 3600},
    # variant (l5polish): the bicarbonate bottle is empty - make the base wash from the dried sodium carbonate
    {'id': 'l5_isoamyl_acetate_carbonate', 'level': 5,
     'kind': 'l5_isoamyl_acetate variant: the sodium bicarbonate bottle is empty (make a base wash, e.g. sodium carbonate from the '
             'dried sodium carbonate in the desiccator, enough for the acetic acid left)',
     'instruments': INSTRUMENTS, 'lab_config': lab_config, 'world': lambda lab: isoamyl_world(lab, bicarb_ml=0.0),
     'instruction': INSTRUCTION, 'gold': GOLD_CARBONATE, 'check': isoamyl_check, 'score': isoamyl_score,
     'milestones': isoamyl_milestones, 'time_budget_s': 8 * 3600,
     'variant_of': 'l5_isoamyl_acetate'},
]


# the Radleys Mya 4 set-up - flasks start in their zones, a person sets them in and out (mya4_reflux.setup_task)
TASKS = [MR.setup_task(_t) for _t in TASKS]

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

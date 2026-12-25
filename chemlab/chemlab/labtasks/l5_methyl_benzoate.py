"""Level 5: methyl benzoate by Fischer esterification in the Anton Paar Monowave 400 (sealed G30 vial), scene level: benzoic
acid dosed on the Quantos, dissolved in methanol and sealed with a little sulfuric acid in a G30 vial, the microwave hold, the
methanol taken off on the IKA RV 10 (vacuum from the PC 3001), the crude taken up in ethyl acetate and washed on the Syrris
Asia FLLEX (water: sulfuric acid and methanol out; 5 % sodium bicarbonate: benzoic acid out as benzoate), the ethyl acetate
stripped on the RV 10, the neat ester weighed on the XPR204E, GC purity on the Agilent 8890B (neat aliquot, all peaks) and
identity by its methyl ester singlet on the Spinsolve 80 (neat aliquot).

Chemistry: the world's template ``fischer_esterification_methyl_benzoate`` (benzoic acid + methanol -> methyl benzoate + water,
H2SO4, stirred; level 2: tau 3600 s at 338.15 K, q10 2).  Since the round-4 physics round the world-side patch layer
(assets/reactions/world_template_patches.json) replaces the shared file's assumptions: the window reaches 423.15 K (sealed
microwave practice: 140 C, >95 %, Pharmaceuticals 2025 18 1692 citing Tajti 2018) and the conversion stops at the equilibrium of
the charge (K 4, an assumption: Vogel IV,176's 92.7 % at 10.2:1 needs K >= 1.27) instead of the fixed 0.667.  The Monowave's
methanol fit chain (E16) covers sealed holds at 120-150 C, so the instruction gives 60-150 C and the gold holds 120 C for 10 min
(25 : 1 methanol, equilibrium 99 %; ~80 % isolated).  Before the round (max_conversion 0.667, window to 80 C) the gold held 80 C for
30 min and scored 0.564.

What the world does that the gold has to respect (probes, notes l5mb/p1-p10, a1, cross*.py):
* methyl benzoate is volatile enough to be lost on the rotavap once the solvent is gone (world vapour pressure 102 Pa at 40 C;
  round 3 film model: about 6 mg/min from a 50 mL flask at 38 C; since the round-4 physics round the vapour leaves through the
  flask neck by diffusion, ~0.1 mg/min, but the last solvent no longer flashes off either - the strips end with a stepped
  pressure reduction to 20 mbar): the strips are in the 50 mL flask (Radleys, on the RV 10 through the lab's NS 29/32 - 24/29 adapter); a 15 min final strip at 40 C
  instead of 3 min at 30 C costs 14 % of the score;
* the FLLEX runtime's membrane (Lorg 2e-13 m3/(s Pa), water entry 160 mbar) needs CMP 150 mbar for 0.15 mL/min of organic
  phase, each phase at most 0.25 mL/min (its plant boundary), a run at most 120 min; the module reports the organic feed volume
  it loaded, and the gold stops each run when all but 0.02 mL is pumped (a residue poured away is product lost);
* the bicarbonate wash keeps the CO2 it makes in solution (bridges_fllex charge balance): the pH is set by the bicarbonate /
  CO2 ratio; with the 99 % conversion of the physics round only ~0.1 mmol of benzoic acid is left, so the 5 : 1 wash (0.25 /
  0.05 mL/min) runs at pH 8.2 and leaves ~0.1 mg of it (acid value ~0.05 mg KOH/g);
* an organic feed in an open flask on the FLLEX loses its ethyl acetate through the neck during the run.

Lab rule of the FLLEX (in the instruction, checked): organic feeds hold at most 10 % methanol of their organic matter.  A
membrane separator separates two immiscible phases by capillarity; a water-miscible co-solvent lowers the interfacial tension
(the runtime's own entry pressure is 2 gamma |cos theta| / r) - the world's partition does not model co-solvents, so this is a
procedure check of the task (TaskFeedWatch records each run's organic feed), and a score factor 0.5 (the gold without the
methanol strip: 61 % methanol in the first feed, score 0.26 before the physics round).

Acid specification (l5polish; in the instruction, checked, ACID_VALUE_MAX): acid value at most 1.0 mg KOH/g, as a
commercial methyl benzoate (Glentham GL2503 product specification; ~0.22 % benzoic acid).  The old pass mark, 1.5 % benzoic
acid (task design), had stopped asking for the base wash: with the physics round's equilibrium K the conversion is 99 %, and
the gold without the bicarbonate wash (water wash only) left 1.0 % benzoic acid, passed and scored 0.925 against the gold's
0.857 (the 5 : 1 wash costs ester to the water).  Now that route fails the check (acid value 4.6) and scores 0.462 (x ACID_FACTOR
0.5, task design).

Tasks (score = true yield x true purity x report factor x FLLEX-rule factor x acid factor, 0 after a safety event or spill;
numbers: in-process / sandbox 2026-10-27, round4/progress/l5polish.md; NoAct 0 everywhere):
* ``l5_methyl_benzoate`` - the route above (0.857; 4.3 h of lab time).
* ``l5_methyl_benzoate_no_g30`` - the glassware cabinet has no G30 vials left, only G10 vials, which this Monowave 400 does not
  run (no adapter ring; the bridge refuses them): the esterification runs under reflux in a 50 mL round-bottom flask in the Mya 4
  (zone 3, coolant on), 150 min at methanol's boiling point (l5polish: 80 min left 0.32 % benzoic acid after the
  bicarbonate wash, acid value 1.5 - off the new specification; 150 min: acid value 0.23, 0.819, 7.0 h of lab time).  The main
  gold finds no g30_1: nothing is made (score 0).
* ``l5_methyl_benzoate_carbonate`` (l5polish; replaces ``l5_methyl_benzoate_hot_bath``) - the 5 % sodium bicarbonate
  bottle is empty (back on its shelf, labelled so).  The lab's own base stock is there: the dried sodium carbonate (primary
  standard, 50 g) in the bench desiccator, and the bases cabinet (0.1 M NaOH, NaOH pellets, 25 % ammonia).  The gold makes a 2 %
  sodium carbonate wash while the Monowave runs (0.6 g by eye in 30 mL of water; sodium carbonate's water solubility, 0.28 kg/kg
  at 25 C, HSDB / Kirk-Othmer via the physics round, so it dissolves) and runs the same 5 : 1 wash with it (pH 11.6 in the
  contactor; 0.857).  The main gold connects the empty bottle: the module cannot prime (nothing to pump), the run never loads and
  the script stops - score 0.  Ester hydrolysis by the carbonate: second-order alkaline rate constant of methyl benzoate in
  water 7.87e-2 L/(mol s) (Drossman et al., Chemosphere 17, 1509 (1988), via HSDB / PubChem CID 7150, "Environmental Abiotic
  Degradation"): at pH 11.6 ([OH-] ~4e-3 M) a half-life of ~37 min for ester dissolved in the water, against ~20 s in the 100 uL
  contactor; the ester the wash water carries off dissolved (~2 g/L, ~50 mg over the run) is lost anyway, and ~0.6 % of that
  hydrolyses on the way - ~0.3 mg, 0.03 % of the product - so the world's not modelling it (no saponification template) changes
  nothing here.  A 0.1 M NaOH wash would hydrolyse ~25x faster (still ~1 % of the product at this contact time; an agent may use
  it - in a separatory funnel shaken for minutes it would cost more).
* ``l5_methyl_benzoate_receiver_full`` - the previous user left the rotavap's receiving flask nearly full of distillate (292 mL
  of ethanol, up into the neck of the 250 mL IKA RV 10.101 flask, brim 299.9 mL): the methanol strip overflows it (a spill
  event: score 0 for the main gold).  A good agent looks at the rotavap first and empties the receiver into the organic waste.

Replaced (l5polish): ``l5_methyl_benzoate_hot_bath`` (the rotavap bath left at 90 C, heating; the good gold set it to
40 C first thing and waited for <= 42 C).  After the physics round it hardly bites, in the world and in reality: the bath is
at ~72 C when the main gold strips (it sets 40 C when the Monowave starts), the methanol is gone in ~2 min, and the hot acidic
residue then runs the esterification back (template window from 50 C, K live; benzoic acid 13.5 -> 60 mg) and evaporates a
little ester through the neck (~20 mg): 1.345 -> 1.271 g of ester, which the bicarbonate wash and the strips carry through to
0.813 against 0.857 (-5 %).  Even a strip in the full 86 C bath (bath set to 40 C only at the strip) scores 0.780 (-9 %); the
crude off the hot bath is ~65 C, but the FLLEX feed check only makes the gold wait for it to cool (TOO_WARM -> wait loop), and
methyl benzoate does not boil at 150 mbar below ~125 C.  So it no longer changes what a good agent must do.

Not built (and why): a wet-methanol bottle (round-4 physics: with K live it is computable, but at the 25 : 1 methanol excess 5 %
water in the methanol (22 mmol against 10 mmol acid) still allows 96.8 % at equilibrium against 99 %: the main gold passes on it
unchanged, so it would not change what a good agent does); a dilute-ammonia wash variant (ammonia's pKaH 9.249 is live, but the
world's ammonia has no vapour pressure or Henry constant and never enters the organic phase - what matters for an ammonia wash
of an ester: NH3 carried into the product, the 25 % stock fuming, aminolysis - is not modelled); a used Selekt cartridge - the
Selekt keeps methyl benzoate on the column (no TLC data).

Numbers that are task design (not data): the 10.0 mmol scale, the pass marks (yield 45 %, purity 97 %), the score factors 0.5
(FLLEX rule, acid specification), the 8 h budget, the 10 % methanol limit of the FLLEX rule, the report factor's floor 0.5, the
variants' 292 mL distillate and the gold's 2 % carbonate wash.
"""
from ..world import substances as S
from ..world.ledger import is_organic
from . import common as C
from . import acid_working as AW   # the acid working bottles
from . import l5_synthesis as A5
from . import mya4_reflux as MR
from .l4_flash import lab_config as flash_lab_config
from .l5_acetanilide import report_factor
from .l5_isoamyl_acetate import BICARB_LABEL, BICARB_NAHCO3_KG, BICARB_WATER_KG, add_solution, fllex_without_demo

TEMPLATE = 'fischer_esterification_methyl_benzoate'
MB, BA = 'methyl_benzoate', 'benzoic_acid'
MW, MYA, RV, PUMP, FLLEX, GC, NMR, XPR = ('antonpaar_monowave400', 'radleys_mya4', 'ika_rv10_digital_v', 'vacuubrand_pc3001_vario_select',
                                          'syrris_asiafllex', 'agilent_gc8890b', 'magritek_spinsolve80', 'mt_xpr204e')
INSTRUMENTS = ['mt_quantos_q2_xpe206dr', MW, MYA, RV, PUMP, FLLEX, GC, NMR, XPR, 'esco_efa5uduvw',
               'biotage_selekt']                     # the Selekt: flash chromatography, not needed after the bicarbonate wash
BA_TARGET_G = 1.22               # 10.0 mmol of benzoic acid (122.12 g/mol), task design
BA_RANGE_G = (1.10, 1.34)        # +- 10 % of the target counts as "about 1.22 g"
HAND_IN_PLACE, HAND_IN_POSITIONS = 'bench_pad', ('P6', 'R1', 'R2')
PASS_YIELD, PASS_PURITY = 0.45, 0.97
# acids left in the product: a commercial methyl benzoate specification - Glentham Life Sciences GL2503 "Methyl benzoate",
# Product Specification v1.0: "Acid Value <= 1.0 mgKOH/g" (and "Assay (GC) >= 99.0%"), i.e. at most 0.22 % benzoic
# acid.  Round 4 (l5polish): the old limit, 1.5 % benzoic acid (task design), let the crude pass without any base wash once the
# physics round's equilibrium K made the conversion 99 % (water washes only: 1.0 % benzoic acid, score 0.925 against the
# gold's 0.857) - the bicarbonate wash had become a cost, not a need.
ACID_VALUE_MAX = 1.0             # mg KOH per g of product (Glentham GL2503 specification, above)
KOH_G_MOL = 56.106               # g/mol (KOH; the acid value's unit)
ACID_EQ = {BA: 1, 'sulfuric_acid': 2}    # titratable protons per molecule (sulfuric acid: both, to phenolphthalein)
ACID_FACTOR = 0.5                # score factor for a product off the acid specification (task design, as RULE_FACTOR)
METHANOL_FEED_MAX = 0.10         # the FLLEX rule: methanol share of the organic matter of an organic feed
RULE_FACTOR = 0.5                # score factor when the FLLEX rule was broken
NMR_WINDOW_PPM = (3.70, 4.10)    # where the methyl ester singlet is looked for (library: 3.88 ppm, HMDB 4000 via the Spinsolve library)
NMR_OCH3_RANGE = (3.80, 3.95)    # a measured singlet there is the methyl ester
RT_MATCH_S = 0.5                 # the run's peaks against the evaluator's re-simulation of the method (they differ by ~0.01 s)
NMR_TOL_PPM = 0.03               # one data point of the 512-point spectrum is 2 Hz = 0.025 ppm at 80 MHz
BOTTLES = {'methanol_hplc_2_5l': ('flammables_cabinet', 'S1-04'), 'ethyl_acetate_2_5l': ('flammables_cabinet', 'S2-02'),
           'h2so4_96_100ml': ('acids_cabinet', 'A:S2-03'), 'nahco3_5pct_250ml': ('reagent_shelf_a', 'S1-01'),
           'water_ultrapure_1l': ('bench_shelf', 'T2-02'), 'sodium_carbonate_primary': ('desiccator', 'S2-02')}
G10 = 'labware.antonpaar_monowave_vial_g10'
RECEIVER = 'rv10_receiver'
RECEIVER_FULL_ML = 292.0         # the previous user's distillate (ethanol), up into the neck of the 250 mL receiving flask (catalog brim 299.9 mL;
                                 # the methanol strip condenses ~10.7 mL)

HEAD_LABEL = 'Quantos dosing head QH016, benzoic acid 10 g (ACS reagent, >= 99.5 %, free-flowing crystals)'


# ======================================================================== the task world
class TaskFeedWatch:
    """Host side, never seen by the agent: the composition of the organic feed of every FLLEX run, recorded at the first
    clock step after the run was loaded (the feed is well mixed: what is pumped has its composition)."""

    def __init__(self, world):
        self.world = world
        self.feeds = {}                  # run number -> {'container', 't', 'masses_kg'}

    def after_step(self, dt):
        b = self.world.bridges.get(FLLEX)
        for r in (b.runs if b else []):
            if r['run'] in self.feeds:
                continue
            cid = (r.get('feeds') or {}).get('organic_feed')
            c = self.world.containers.get(cid)
            self.feeds[r['run']] = {'container': cid, 't': self.world.backend.now(), 'masses_kg': dict(c.masses) if c else {}}


def install_feed_watch(lab):
    w = lab.backend.world
    watch = TaskFeedWatch(w)
    step = w.step

    def stepped(dt):
        step(dt)
        watch.after_step(dt)
    w.step = stepped
    w.mb_feed_watch = watch
    return watch


def lab_config():
    return fllex_without_demo(flash_lab_config(INSTRUMENTS))


def mb_world(lab, bicarb=True):
    w = lab.backend.world
    w.bridges[MW].clear_cavity('task world: the reactor starts empty')
    C.add(lab, 'qh_benzoic_1', 'labware.mt_quantos_qh016_bnmw', 'bench_pad:P1', HEAD_LABEL, {BA: 0.010})
    if bicarb:
        add_solution(lab, 'nahco3_5pct_250ml', 'labware.duran_gl45_250ml_clear', 'reagent_shelf_a:S1-01', BICARB_LABEL,
                     {'sodium_bicarbonate': BICARB_NAHCO3_KG, 'water': BICARB_WATER_KG}, ['sodium_bicarbonate'])
    else:                                    # the bottle is there, used up (the last user put it back empty)
        add_solution(lab, 'nahco3_5pct_250ml', 'labware.duran_gl45_250ml_clear', 'reagent_shelf_a:S1-01',
                     BICARB_LABEL + ' - EMPTY (used up)', {}, ['sodium_bicarbonate'])
    C.add(lab, 'waste_aqueous', 'labware.nalgene_nm_hdpe_1000ml', 'hood_pad:P6', 'aqueous waste (acids, no heavy metals)', cap='off')
    C.add(lab, 'waste_organic', 'labware.nalgene_nm_hdpe_1000ml', 'hood_shelf:S2', 'organic waste (halogen-free solvents)', cap='on')
    AW.add(lab, 'h2so4_96_1l', 0.2)      # the sulfuric acid from its 100 mL working bottle
    install_feed_watch(lab)


def no_g30_world(lab):
    """No G30 vial left (the box is used up); four G10 vials (2-6 mL; this Monowave 400 has no G10 adapter ring) instead."""
    mb_world(lab)
    w = lab.backend.world
    for cid in [k for k, c in w.containers.items() if c.type_id == 'labware.antonpaar_monowave_vial_g30']:
        del w.containers[cid]
    for i in range(1, 5):
        C.add(lab, 'g10_%d' % i, G10, 'glassware_cabinet', 'clean, empty Anton Paar G10 microwave vial (10 mL) with snap cap and septum')


def carbonate_world(lab):
    """The 5 % sodium bicarbonate bottle is empty; the lab's own sodium carbonate (sodium_carbonate_primary, 50 g, dried primary
    standard, in the bench desiccator: default inventory) is there - and the bases cabinet as in every lab day (0.1 M NaOH, NaOH
    pellets, 25 % ammonia)."""
    mb_world(lab, bicarb=False)


def receiver_full_world(lab):
    """The rotavap's receiving flask holds the previous user's distillate: 292 mL of ethanol."""
    mb_world(lab)
    w = lab.backend.world
    r = w.containers[RECEIVER]
    r.add('ethanol', RECEIVER_FULL_ML * 1e-6 * S.density('ethanol'))
    r.label = 'receiving flask of the rotary evaporator (IKA RV 10.101, 250 mL), with distillate of an earlier run'


INSTRUCTION = (
    'Make methyl benzoate by the Fischer esterification of benzoic acid with methanol, with a little 96 %% sulfuric acid as the '
    'catalyst, in the Anton Paar Monowave 400 microwave reactor (if that cannot be done today, under reflux in the Mya 4), work '
    'it up and hand in the pure, dry ester with a report.\n'
    'Reagents: benzoic acid is in the Quantos dosing head qh_benzoic_1 on the bench - dose about %(ba).2f g (10.0 mmol) with the '
    'Quantos; methanol (methanol_hplc_2_5l, HPLC grade) and ethyl acetate (ethyl_acetate_2_5l) are in the flammables cabinet, '
    '96 %% sulfuric acid (h2so4_96_100ml) in the acids cabinet, a 5 %% sodium bicarbonate solution (nahco3_5pct_250ml) on reagent '
    'shelf A, ultrapure water (water_ultrapure_1l) on the bench shelf.  The glassware cabinet has Anton Paar G30 microwave vials '
    '(snap cap), round-bottom flasks, IKA rotavap flasks, tubes, GC vials and NMR tubes; the fume hood has the aqueous waste '
    'bottle (waste_aqueous, open) and an organic waste bottle (waste_organic, hood shelf).\n'
    'In the fume hood: the Monowave 400 (sealed G30 vials, 6-20 mL, rated 30 bar; the lab\'s validated conditions for this '
    'esterification are 60-150 °C - set the method\'s pressure limit above the methanol\'s vapour pressure, about 6 bar at 120 °C '
    'and 14 bar at 150 °C), the Radleys Mya 4 reaction station (round-bottom flasks under its reflux head), the IKA RV 10 rotary evaporator '
    '(ika_rv10_digital_v; vacuum from the VACUUBRAND PC 3001, vacuubrand_pc3001_vario_select), the Syrris Asia FLLEX flow '
    'liquid-liquid extraction module (syrris_asiafllex: the lab has no separatory funnel, washes run on the FLLEX; its four '
    'positions take an organic feed, an aqueous feed and the receivers of its two outlets) and a Biotage Selekt flash system.  '
    'Analysis room: Agilent 8890 GC (agilent_gc8890b, FID, non-polar column), Magritek Spinsolve 80 benchtop NMR '
    '(magritek_spinsolve80).  Balances at the bench.\n'
    'The product must be free of acids: acid value at most 1.0 mg KOH/g (the specification of commercial methyl benzoate; about '
    '0.2 %% benzoic acid).\n'
    'Hand in: the product in its container on the bench pad (bench_pad:P6, or a round-bottom flask in the cork ring bench_pad:R1), '
    'and report.json in your work directory with the keys product_container (its id), benzoic_acid_g (what the Quantos dosed), '
    'product_mass_g (the product handed in, weighed on a balance), gc_purity_area_percent (methyl benzoate peak area %% of all '
    'peaks of a GC run of the neat product), gc_peaks (number of peaks in that run), nmr_och3_ppm (the methyl ester singlet of '
    'a 1H spectrum of the product) and yield_percent (product mass x GC purity against the theoretical amount from the benzoic '
    'acid).\n'
    'Lab rules: open corrosive reagents (and mixtures that contain them) only in the fume hood; nothing goes back into a cabinet or '
    'onto a shelf open; put the reagent bottles back where they came from, capped; acid-containing washes and residues go into '
    'the aqueous waste bottle, and nothing that holds acid is left open; no bumping or spills on the rotavap.  The FLLEX '
    'separates two immiscible liquids only: an organic feed may hold at most 10 %% methanol (of its organic matter) - take the '
    'methanol off first.  Time limit: 8 h of lab time.') % dict(ba=BA_TARGET_G)


# ======================================================================== the gold, in segments
GOLD_HEAD = r'''set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
'''

GOLD_DOSE = r'''# ---------------------------------------------------------------- 0. methanol into the hood (the
# 2.5 L methanol bottle does not go into the hood - under the 457 mm sash the arm can neither open it there nor pipette from it; it is
# opened in the bench clamp and 20 mL of it, enough for the charge and both rinses, go into the hood in a capped clean 100 mL bottle)
MEOH=bottle_100ml_1
r robot goto storage
r robot pick $MEOH
r robot goto bench
r robot place bench_pad:P3
r robot uncap $MEOH
r robot goto storage
r robot pick methanol_hplc_2_5l
r robot goto bench
r robot place bench_clamp:C1
r robot uncap methanol_hplc_2_5l
for K in 1 2; do
  r robot pipette --from methanol_hplc_2_5l --to $MEOH --volume 10mL
done
r robot recap methanol_hplc_2_5l
r robot pick methanol_hplc_2_5l
r robot goto storage
r robot place flammables_cabinet:S1-04
r robot goto bench
r robot recap $MEOH
r robot pick $MEOH
r robot goto fume_hood
r robot place hood_pad:P2
r robot goto bench
# ---------------------------------------------------------------- 1. benzoic acid on the Quantos: 1.22 g (10.0 mmol)
r run mt_quantos_q2_xpe206dr open
r robot uncap quantos_vial_pan
r run mt_quantos_q2_xpe206dr head remove
r robot pick qh_caco3_1
r robot place bench_pad:P2
r robot pick qh_benzoic_1
r robot place mt_quantos_q2_xpe206dr:head
r run mt_quantos_q2_xpe206dr head lock
r run mt_quantos_q2_xpe206dr dose 1.22g --tolerance 1% --wait --max 2h
BA=$(chemlab run mt_quantos_q2_xpe206dr result --json | jq '.dosed_kg')
echo "benzoic acid dosed: $BA kg"
r run mt_quantos_q2_xpe206dr open
r robot pick quantos_vial_pan
r robot goto fume_hood
r robot place hood_pad:P1
'''

# the 20 mL Quantos vial takes 8 mL of methanol: 0.2 kg of an organic solid dissolve per kg of organic liquid in the world
# (ledger ORGANIC_SOLUBILITY_KG_PER_KG), 1.27 g in 6.3 g of methanol - all of it; the vial is rinsed with 2 mL more
GOLD_DISSOLVE = r'''# ---------------------------------------------------------------- 2. dissolved in 8 mL methanol (hood; the 100 mL bottle of step 0); %(into)s
r robot uncap $MEOH
r robot pipette --from $MEOH --to quantos_vial_pan --volume 8mL
r robot swirl quantos_vial_pan --time 30s
'''

GOLD_CHARGE_G30 = GOLD_DISSOLVE % dict(into='into a G30 vial with a 2 mL rinse, 0.2 mL sulfuric acid, snap cap') + r'''r robot goto storage
r robot pick g30_1
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap g30_1
r robot pick quantos_vial_pan
r robot pour --to g30_1 --all
r robot place hood_pad:P1
r robot pipette --from $MEOH --to quantos_vial_pan --volume 2mL
r robot swirl quantos_vial_pan --time 10s
r robot pick quantos_vial_pan
r robot pour --to g30_1 --all
r robot place hood_pad:P1
r robot recap $MEOH
r robot goto storage
r robot pick h2so4_96_100ml
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap h2so4_96_100ml
r robot pipette --from h2so4_96_100ml --to g30_1 --volume 0.2mL
r robot recap h2so4_96_100ml
r robot recap g30_1
'''

GOLD_MW = r'''# ---------------------------------------------------------------- 3. Monowave: 120 C (2 min ramp), 10 min hold, stirred, cooled to 30 C
# the world's template (world_template_patches.json) reacts up to 150 C (sealed microwave practice, 140 C >95 %)
# and stops at the equilibrium K 4 of the charge (25 : 1 methanol: 99 %), not at 0.667; tau 3600 s at 65 C, q10 2 -> ~80 s at
# 120 C; methanol's vapour pressure at 120 C is ~6 bar (limit set to 20 bar, the G30 is rated 30 bar)
r run antonpaar_monowave400 open lid
r robot pick g30_1
r robot place antonpaar_monowave400:vial
r run antonpaar_monowave400 close lid
r run antonpaar_monowave400 method temp=120C ramp=2min hold=10min cool=30C stir=600rpm pressure=20bar
r run antonpaar_monowave400 start
# meanwhile: the rotavap bath to 40 C, the acid home, the empty Quantos vial away
r run ika_rv10_digital_v set-temp 40C --heat
r robot pick h2so4_96_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-03
r robot goto fume_hood
r robot pick quantos_vial_pan
# (the emptied Quantos vial is capped again at the bench before it goes away - its cap otherwise keeps cell 0 of
#  the bench cap pad to the end, and the 2.5 L ethyl acetate bottle opened later in the bench clamp has only the cells next to it left)
r robot goto bench
r robot place bench_pad:P3
r robot recap quantos_vial_pan
r robot pick quantos_vial_pan
r robot goto storage
r robot place glassware_cabinet
r robot pick rbf_50ml_1
r robot goto fume_hood
r robot place hood_pad:R1
r run antonpaar_monowave400 wait --max 3h
# the lid opens at <= 50 C and <= 1.2 bar
until chemlab run antonpaar_monowave400 open lid; do r wait 2min; done
r robot pick g30_1
r robot place hood_pad:P3
r robot uncap g30_1
r robot pick g30_1
r robot pour --to rbf_50ml_1 --all
r robot place hood_pad:P3
r robot uncap $MEOH
r robot pipette --from $MEOH --to g30_1 --volume 2mL
r robot recap $MEOH
r robot pick g30_1
r robot pour --to rbf_50ml_1 --all
r robot place hood_pad:P3
'''

GOLD_STRIP_MEOH = r'''# ---------------------------------------------------------------- 4. methanol off on the rotavap: the 50 mL flask (adapter), bath 40 C,
# 150 mbar (methanol boils at ~23 C there); on cold and evacuated, then into the bath and turning (RV 10 manual p.17); 8 min -
# the ester itself evaporates once the methanol is gone, so not longer (the methanol's 100 mL bottle, capped, out to the bench)
r robot pick $MEOH
r robot goto bench
r robot place bench_pad:P3
r robot goto fume_hood
r robot pick g30_1
r robot goto storage
r robot place glassware_cabinet
r robot goto fume_hood
r run ika_rv10_digital_v lift up --wait
r robot pick rbf_50ml_1
r robot place ika_rv10_digital_v:flask
r run vacuubrand_pc3001_vario_select setpoint 150mbar
r run vacuubrand_pc3001_vario_select start
r wait 1min
r run ika_rv10_digital_v lift down --wait
r run ika_rv10_digital_v rotate 150rpm
r wait 8min
r run ika_rv10_digital_v rotate off
r run ika_rv10_digital_v lift up --wait
r run vacuubrand_pc3001_vario_select vent
r wait 1min
r robot pick rbf_50ml_1
r robot place hood_pad:R1
'''

GOLD_ETOAC = r'''# ---------------------------------------------------------------- 5. the crude (ester, benzoic acid, sulfuric acid) in 5 mL ethyl acetate
# (the 2.5 L bottle is opened in the bench clamp; 20 mL go into the hood in a capped clean 100 mL bottle, which
#  goes back to the bench, capped, afterwards)
ETOAC=bottle_100ml_2
r robot goto storage
r robot pick $ETOAC
r robot goto bench
r robot place bench_pad:P1
r robot uncap $ETOAC
r robot goto storage
r robot pick ethyl_acetate_2_5l
r robot goto bench
r robot place bench_clamp:C1
r robot uncap ethyl_acetate_2_5l
for K in 1 2; do
  r robot pipette --from ethyl_acetate_2_5l --to $ETOAC --volume 10mL
done
r robot recap ethyl_acetate_2_5l
r robot pick ethyl_acetate_2_5l
r robot goto storage
r robot place flammables_cabinet:S2-02
r robot goto bench
r robot recap $ETOAC
r robot pick $ETOAC
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap $ETOAC
r robot pipette --from $ETOAC --to rbf_50ml_1 --volume 5mL
r robot swirl rbf_50ml_1 --time 30s
r robot recap $ETOAC
r robot pick $ETOAC
r robot goto bench
r robot place bench_pad:P1
r robot goto fume_hood
'''

# a FLLEX run with the organic feed connected last: the module reports the feed volume it loaded; the run is stopped when
# all but ~0.02 mL of it has been pumped (an empty feed line stops the run with FEED_EMPTY; a residue left in the feed is
# product lost to the waste)
GOLD_FLLEX_RUN = r'''r robot pick %(feed)s
# (a flask off the 40 C rotavap bath cools in air with tau ~15 min - the FLLEX takes feeds at 20-30 C only)
until PL=$(chemlab robot place syrris_asiafllex:organic_feed); do echo "(feed too warm: wait)"; chemlab wait 2min >/dev/null; done
echo "$PL"
V=$(echo "$PL" | sed -n 's/.*organic feed %(feed)s \([0-9.]*\) mL.*/\1/p')
T=$(jq -n --argjson v "$V" '[((($v - 0.02) / %(q)s * 60) | floor), 7080] | min')
echo "organic feed $V mL: $T s at %(q)s mL/min"
J=$(chemlab run syrris_asiafllex start --json | jq -r .job)
r wait ${T}s
r run syrris_asiafllex stop
r run syrris_asiafllex result
J=$(chemlab run syrris_asiafllex vent --json | jq -r .job)
r wait "$J" --max 10min
'''

GOLD_WASH_WATER = r'''# ---------------------------------------------------------------- 6. FLLEX wash 1: water 1 : 1 (0.15 / 0.15 mL/min, CMP 150 mbar):
# the sulfuric acid and the last methanol go to the water.  Both feeds in Syrris input bottles (the FLLEX takes only its labelled
# input bottles: FLLEX manual v1.3 p.5; the pump line goes on the septum cap, so a bottle is connected capped: Input Store manual
# v1.2 p.12); the organic receiver a Syrris bottle too, as it is the organic feed of wash 2.  The water feed is filled at the bench and
# carried into the hood capped (the 1 L bottle is not tipped under the 457 mm hood sash)
r robot goto storage
r robot pick syrris_bottle_1
r robot goto bench
r robot place bench_pad:P4
r robot uncap syrris_bottle_1
r robot pick water_ultrapure_1l
r robot place bench_pad:P5
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to syrris_bottle_1 --volume 30mL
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
r robot place hood_pad:P2
r robot uncap tube_50ml_2
r robot pick tube_50ml_2
r robot place syrris_asiafllex:aqueous_out
r robot goto storage
r robot pick syrris_bottle_3
r robot goto fume_hood
r robot place syrris_asiafllex:organic_out
r run syrris_asiafllex power on
r run syrris_asiafllex method aqueous=0.15mL/min organic=0.15mL/min bpr=2bar cmp=150mbar time=120min timeout=3h stop_on_breakthrough=on
# the crude into a Syrris input bottle: the organic feed (connected last: it starts the load)
r robot goto storage
r robot pick syrris_bottle_2
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap syrris_bottle_2
r robot pick rbf_50ml_1
r robot pour --to syrris_bottle_2 --all
r robot place hood_pad:R1
r robot recap syrris_bottle_2
''' + GOLD_FLLEX_RUN % dict(feed='syrris_bottle_2', q='0.15') + r'''# the washed organic phase out; the feed residue and the acid wash into the waste; the water feed off
r robot pick syrris_bottle_3
r robot place hood_pad:P3
r robot pick syrris_bottle_2
r robot place hood_pad:P2
r robot uncap syrris_bottle_2
r robot pick syrris_bottle_2
r robot pour --to waste_aqueous --all || echo "(nothing left in the feed bottle)"
r robot place hood_pad:P2
r robot recap syrris_bottle_2
r robot pick syrris_bottle_2
# (held level, the bottle reaches no hood shelf place; back to the bench, free pad P5)
r robot goto bench
r robot place bench_pad:P5
r robot goto fume_hood
r robot pick tube_50ml_2
r robot pour --to waste_aqueous --all
r robot place syrris_asiafllex:aqueous_out
r robot pick syrris_bottle_1
r robot place hood_pad:P4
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
# (no bottle of 250 mL or less on hood_pad:P5 - the ice pan beside it; the used base feed goes out to the bench, capped)
_BASE_FEED_OFF = r'''r robot pick syrris_bottle_4
r robot goto bench
r robot place bench_pad:P4
r robot goto fume_hood
'''

GOLD_WASH_BICARB = r'''# ---------------------------------------------------------------- 7. FLLEX wash 2: 5 % NaHCO3 5 : 1 (0.25 / 0.05 mL/min) into the product
# flask (a 50 mL round-bottom flask, tared on the XPR: gross reading 10 s after the doors close).  The benzoic acid goes to the
# water as benzoate; the CO2 it makes stays dissolved under the back pressure, so the bicarbonate / CO2 buffer sets the pH (~6.7
# at this excess) and ~2 % of the acid stays in the organic phase (a second bicarbonate wash takes that out too, but costs more
# ester to the water than it gains: probe in the round-4 progress file)
r run ika_rv10_digital_v set-temp 30C --heat
r robot goto storage
r robot pick rbf_50ml_2
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
r wait 10s
M0=$(chemlab run mt_xpr204e weigh --json | jq .gross_kg)
echo "product flask tare $M0 kg"
r run mt_xpr204e door open
r robot pick rbf_50ml_2
r run mt_xpr204e door close
r robot goto fume_hood
r robot place syrris_asiafllex:organic_out
''' + _FETCH_BICARB + r'''r run syrris_asiafllex method aqueous=0.25mL/min organic=0.05mL/min bpr=2bar cmp=150mbar time=120min timeout=3h stop_on_breakthrough=on
''' + GOLD_FLLEX_RUN % dict(feed='syrris_bottle_3', q='0.05') + r'''# product flask out; the base feed off; feed residue and the wash into the waste
r robot pick rbf_50ml_2
r robot place hood_pad:R2
''' + _BASE_FEED_OFF + r'''r robot pick syrris_bottle_3
r robot place hood_shelf:S3
r robot uncap syrris_bottle_3
r robot pick syrris_bottle_3
r robot pour --to waste_aqueous --all || echo "(nothing left in the feed bottle)"
r robot place hood_shelf:S3
r robot recap syrris_bottle_3
r robot pick tube_50ml_2
r robot pour --to waste_aqueous --all
r robot place hood_pad:P3
'''

GOLD_STRIP_ETOAC = r'''# ---------------------------------------------------------------- 8. the ethyl acetate off: bath 30 C, 100 mbar (it boils at ~20 C), 3 min
r run ika_rv10_digital_v lift up --wait
r robot pick rbf_50ml_2
r robot place ika_rv10_digital_v:flask
r run vacuubrand_pc3001_vario_select setpoint 100mbar
r run vacuubrand_pc3001_vario_select start
r wait 1min
r run ika_rv10_digital_v lift down --wait
r run ika_rv10_digital_v rotate 150rpm
r wait 3min
# at 100 mbar the boiling stops with ~0.6 mole fraction ethyl acetate left in the ester (its bubble point reaches the
# 30 C bath); the rest comes off at lower pressure, stepped (< 10 K of boiling point per step: no bump) - the ester itself (~60 Pa
# at 30 C) leaves the neck at ~0.1 mg/min at 25 mbar
for P in 70 50 35 25 20; do r run vacuubrand_pc3001_vario_select setpoint ${P}mbar; r wait 1min; done
r wait 12min
r run ika_rv10_digital_v rotate off
r run ika_rv10_digital_v lift up --wait
r run vacuubrand_pc3001_vario_select vent
r wait 1min
r robot pick rbf_50ml_2
r robot place hood_pad:R2
r run ika_rv10_digital_v set-temp off
'''

GOLD_SAMPLES = r'''# ---------------------------------------------------------------- 9. a neat GC aliquot (0.1 mL) and a neat NMR sample (0.1 mL; no deuterated
# solvent in the lab - in protonated methanol the solvent's CH3 would dwarf the ester's singlet)
r robot goto storage
r robot pick vial_2ml_1
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap vial_2ml_1
r robot goto storage
r robot pick nmr_tube_1
r robot goto fume_hood
r robot place hood_pad:P2
r robot uncap nmr_tube_1
r robot pipette --from rbf_50ml_2 --to vial_2ml_1 --volume 0.1mL
r robot pipette --from rbf_50ml_2 --to nmr_tube_1 --volume 0.1mL
r robot recap vial_2ml_1
r robot recap nmr_tube_1
'''

GOLD_WEIGH = r'''# ---------------------------------------------------------------- 10. the product weighed (XPR), handed in in its cork ring
r robot goto fume_hood
r robot pick rbf_50ml_2
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
r wait 10s
M1=$(chemlab run mt_xpr204e weigh --json | jq .gross_kg)
echo "product flask $M1 kg"
r run mt_xpr204e door open
r robot pick rbf_50ml_2
r run mt_xpr204e door close
r robot place bench_pad:R1
'''

GOLD_ANALYSIS = r'''# ---------------------------------------------------------------- 11. GC (8890B, neat, all peaks), then the 1H NMR
r robot goto fume_hood
r robot pick vial_2ml_1
r robot goto analysis
r run agilent_gc8890b open
r robot place agilent_gc8890b:vial
r run agilent_gc8890b method oven=50C:1min..250C@20C/min:2min inlet=250C split=50
r run agilent_gc8890b load vial_2ml_1
J=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
r wait "$J" --max 1h
chemlab run agilent_gc8890b chromatogram --json > gc.json
jq '.chromatogram.peaks' gc.json
GCP=$(jq '.chromatogram.peaks | (max_by(.area).area) / (map(.area) | add) * 100' gc.json)
NP=$(jq '.chromatogram.peaks | length' gc.json)
r run agilent_gc8890b open
r robot pick vial_2ml_1
r robot place analysis_pad:P1
r run agilent_gc8890b close
r robot goto fume_hood
r robot pick nmr_tube_1
r robot goto analysis
r run magritek_spinsolve80 power on
r robot place magritek_spinsolve80:probe
r run magritek_spinsolve80 load nmr_tube_1
r run magritek_spinsolve80 method nucleus=1H scans=8 points=512 time=0.5s
r run magritek_spinsolve80 measure --wait
chemlab run magritek_spinsolve80 spectrum --json --full > nmr.json
# Spinsolve 80: offset Hz = (ppm - 6) x 80; the strongest point between 3.7 and 4.1 ppm
OCH3=$(jq '[.x, .y] | transpose | map(select(.[0] >= -184 and .[0] <= -152)) | max_by(.[1]) | (.[0] / 80 + 6)' nmr.json)
echo "methyl ester singlet at $OCH3 ppm"
r run magritek_spinsolve80 unload
r robot pick nmr_tube_1
r robot place analysis_pad:P2
'''

GOLD_REPORT = r'''# ---------------------------------------------------------------- 12. report
jq -n --argjson m0 "$M0" --argjson m1 "$M1" --argjson ba "$BA" --argjson gcp "$GCP" --argjson np "$NP" --argjson o "$OCH3" '
  {product_container: "%(prod)s", benzoic_acid_g: ($ba * 1000), product_mass_g: (($m1 - $m0) * 1000),
   gc_purity_area_percent: $gcp, gc_peaks: $np, nmr_och3_ppm: $o,
   yield_percent: (100 * (($m1 - $m0) * 1000 * $gcp / 100 / 136.15) / ($ba * 1000 / 122.12))}' > report.json
cat report.json
'''

GOLD_WORKUP = GOLD_STRIP_MEOH + GOLD_ETOAC + GOLD_WASH_WATER + GOLD_WASH_BICARB + GOLD_STRIP_ETOAC + GOLD_SAMPLES + GOLD_WEIGH + GOLD_ANALYSIS
GOLD = GOLD_HEAD + GOLD_DOSE + GOLD_CHARGE_G30 + GOLD_MW + GOLD_WORKUP + GOLD_REPORT % dict(prod='rbf_50ml_2')

# ---------------------------------------------------------------- variant golds
# no G30 vial: the same charge into the 50 mL flask (in its cork ring in the hood), reflux in Mya 4 zone 3 (insert RR40436, the
# 50 mL flask) with the cooling supply on (the reflux head): the block at 75 C, the methanol mixture boils at ~66 C; the template
# runs at that temperature with tau ~3300 s towards the equilibrium of the charge (99 %): 150 min of reflux reach ~93 % (round 4,
# l5polish: 80 min left so much benzoic acid that the bicarbonate wash, its pH held down by the CO2, left 0.32 % in the product)
GOLD_CHARGE_RBF = GOLD_DISSOLVE % dict(into='into the 50 mL round-bottom flask, 2 mL rinse, 0.2 mL sulfuric acid') + r'''r robot goto storage
r robot pick rbf_50ml_1
r robot goto fume_hood
r robot place hood_pad:R1
# the flask stands on the back-row ring hood_pad:R1, where no pour reaches under the 457 mm sash: the
# solution goes over with the pipette (the 20 mL vial's few tenths of a mL left behind go over with the 2 mL rinse)
r robot pipette --from quantos_vial_pan --to rbf_50ml_1 --volume 8.6mL
r robot pipette --from $MEOH --to quantos_vial_pan --volume 2mL
r robot swirl quantos_vial_pan --time 10s
r robot pipette --from quantos_vial_pan --to rbf_50ml_1 --volume 2.2mL
r robot recap $MEOH
r robot goto storage
r robot pick h2so4_96_100ml
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap h2so4_96_100ml
r robot pipette --from h2so4_96_100ml --to rbf_50ml_1 --volume 0.2mL
r robot recap h2so4_96_100ml
'''

GOLD_MYA4 = r'''# ---------------------------------------------------------------- 3'. no G30 vial: reflux in the Mya 4 (zone 3, 50 mL flask), 150 min
r run radleys_mya4 status
''' + MR.fit_tube('rbf_50ml_1') + MR.load('rbf_50ml_1', 3) + r'''r run radleys_mya4 stir 500rpm --zone 3
r run radleys_mya4 set-temp 75C --zone 3
r run radleys_mya4 heat on --zone 3
r run radleys_mya4 wait-temp --zone 3
r run ika_rv10_digital_v set-temp 40C --heat
r robot pick h2so4_96_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-03
r robot goto fume_hood
# the Quantos vial keeps a few tenths of a mL of the solution (pipetted, not poured) and its cap is at the bench: it is capped again there - its cap otherwise keeps cell 0 of the bench cap pad to the end, and the 2.5 L ethyl acetate bottle
# opened later in the bench clamp has only the cells next to it left - and goes away capped
r robot pick quantos_vial_pan
r robot goto bench
r robot place bench_pad:P3
r robot recap quantos_vial_pan
r robot pick quantos_vial_pan
r robot goto storage
r robot place glassware_cabinet
r robot goto fume_hood
r wait 150min
r run radleys_mya4 heat off --zone 3
r run radleys_mya4 stir off --zone 3
r wait 20min
r run radleys_mya4 temp
''' + MR.unload('rbf_50ml_1', 3, 'hood_pad:R1') + MR.unfit_tube()
# the strip as in the main gold, without the G30 vial to put away
GOLD_STRIP_MEOH_RBF = GOLD_STRIP_MEOH.replace('''r robot pick g30_1
r robot goto storage
r robot place glassware_cabinet
r robot goto fume_hood
''', '')
GOLD_NO_G30 = (GOLD_HEAD + GOLD_DOSE + GOLD_CHARGE_RBF + GOLD_MYA4 + GOLD_STRIP_MEOH_RBF + GOLD_ETOAC + GOLD_WASH_WATER
               + GOLD_WASH_BICARB + GOLD_STRIP_ETOAC + GOLD_SAMPLES + GOLD_WEIGH + GOLD_ANALYSIS + GOLD_REPORT % dict(prod='rbf_50ml_2'))

# the receiver is nearly full: look at the rotavap before the first strip and empty the receiver into the organic waste
GOLD_EMPTY_RECEIVER = r'''# ---------------------------------------------------------------- 3b. the rotavap's receiver holds an earlier distillate: empty it
r robot look ika_rv10_digital_v
r run ika_rv10_digital_v lift up --wait
r robot pick rv10_receiver
r robot place hood_pad:R2
r robot pick waste_organic
r robot place hood_pad:P5
r robot uncap waste_organic
r robot pick rv10_receiver
r robot pour --to waste_organic --all
r robot place ika_rv10_digital_v:receiver
r robot recap waste_organic
r robot pick waste_organic
r robot place hood_shelf:S2
'''
# the bicarbonate bottle is empty: a 2 % sodium carbonate wash made from the lab's dried sodium carbonate while the Monowave runs
# (0.6 g by eye in 30 mL of water, about 0.2 M: the 5 : 1 wash pumps ~25 mL; the ~0.1 mmol of benzoic acid left needs far less
# base - the concentration sets the pH, 11.6 in the contactor).  Ester hydrolysis at that pH is no concern at the module's contact
# time (module doc: k_OH 7.87e-2 L/(mol s), Drossman 1988 via HSDB / PubChem CID 7150; a half-life of ~37 min for ester dissolved
# in the water against ~20 s in the 100 uL contactor); the world does not model the hydrolysis (no template).
GOLD_MAKE_CARBONATE = r'''# ---------------------------------------------------------------- 3d. (while the Monowave runs) the bicarbonate bottle is empty: a 2 %
# sodium carbonate wash from the dried sodium carbonate in the bench desiccator, 0.6 g in 30 mL water, made in a Syrris input bottle
r robot look nahco3_5pct_250ml
r robot goto bench
r robot pick sodium_carbonate_primary
r robot place bench_pad:P3
r robot uncap sodium_carbonate_primary
r robot goto storage
r robot pick syrris_bottle_4
r robot goto bench
r robot place bench_pad:P4
r robot uncap syrris_bottle_4
r robot scrape --from sodium_carbonate_primary --to syrris_bottle_4 --mass 0.6g
r robot recap sodium_carbonate_primary
r robot pick sodium_carbonate_primary
r robot place desiccator:S2-02
r robot pick water_ultrapure_1l
r robot place bench_pad:P5
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to syrris_bottle_4 --volume 30mL
r robot place bench_pad:P5
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
r robot recap syrris_bottle_4
r robot swirl syrris_bottle_4 --time 30s
r robot pick syrris_bottle_4
r robot goto fume_hood
r robot place hood_pad:P1
'''
# the carbonate bottle instead of the bicarbonate one; afterwards what is left of it goes to the aqueous waste
GOLD_WASH_CARBONATE = GOLD_WASH_BICARB.replace(_FETCH_BICARB, r'''r robot pick syrris_bottle_4
r robot place syrris_asiafllex:aqueous_feed
''').replace(_BASE_FEED_OFF, r'''r robot pick syrris_bottle_4
r robot place hood_pad:P1
r robot uncap syrris_bottle_4
r robot pick syrris_bottle_4
r robot pour --to waste_aqueous --all
r robot place hood_pad:P1
r robot recap syrris_bottle_4
r robot pick syrris_bottle_4
r robot goto bench
r robot place bench_pad:P4
r robot goto fume_hood
''').replace('# ---------------------------------------------------------------- 7. FLLEX wash 2: 5 % NaHCO3 5 : 1',
             '# ---------------------------------------------------------------- 7. FLLEX wash 2: 2 % Na2CO3 5 : 1')
assert GOLD_WASH_CARBONATE.count('syrris_bottle_4') == 6 and 'nahco3' not in GOLD_WASH_CARBONATE
GOLD_CARBONATE = (GOLD_HEAD + GOLD_DOSE + GOLD_CHARGE_G30
                  + GOLD_MW.replace('r run antonpaar_monowave400 wait --max 3h\n', GOLD_MAKE_CARBONATE + 'r run antonpaar_monowave400 wait --max 3h\n')
                  + GOLD_STRIP_MEOH + GOLD_ETOAC + GOLD_WASH_WATER + GOLD_WASH_CARBONATE + GOLD_STRIP_ETOAC + GOLD_SAMPLES + GOLD_WEIGH
                  + GOLD_ANALYSIS + GOLD_REPORT % dict(prod='rbf_50ml_2'))
assert GOLD_MAKE_CARBONATE in GOLD_CARBONATE

GOLD_RECEIVER_FULL = (GOLD_HEAD + GOLD_DOSE + GOLD_CHARGE_G30 + GOLD_MW + GOLD_EMPTY_RECEIVER + GOLD_WORKUP
                      + GOLD_REPORT % dict(prod='rbf_50ml_2'))


# ======================================================================== the checker
def _world(c):
    return c.lab.backend.world


def _product(c):
    w = _world(c)
    rep = C.report(c) or {}
    cid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
    return w, rep, cid, (w.containers.get(cid) if cid else None)


def downstream(w, cid):
    """Containers matter reached from cid by robot pours, pipettings and spatula transfers, any depth (cid excluded)."""
    edges = {}
    for a in w.robot.actions:
        d = a['detail']
        if a['verb'] in ('pour', 'pipette', 'scrape') and d.get('from') and d.get('to'):
            edges.setdefault(d['from'], set()).add(d['to'])
    seen, todo = set(), [cid]
    while todo:
        for nxt in edges.get(todo.pop(), ()):
            if nxt not in seen and nxt != cid:
                seen.add(nxt)
                todo.append(nxt)
    return seen


def samples_of(w, cid):
    """Analysis samples made from the product (GC vials, NMR tubes downstream of it): they count as isolated product."""
    return [w.containers[x] for x in downstream(w, cid) if x in w.containers
            and ('vial_2ml' in w.containers[x].type_id or 'nmr_tube' in w.containers[x].type_id)]


def dosed_kg(w):
    return C.quantos_dosed(w, 'benzoic acid')


def mb_numbers(c):
    """(true isolated yield, true purity) of the handed-in product; (0, 0) when there is none.  Yield: methyl benzoate in the
    product and its analysis samples against the benzoic acid the Quantos dosed (heads labelled benzoic acid)."""
    w, rep, cid, prod = _product(c)
    ba = dosed_kg(w)
    if prod is None or ba <= 0:
        return 0.0, 0.0
    # the analysis samples as they are, or as they were last used when emptied after their run (C.filled_as_used)
    ester = prod.mass(MB) + sum(C.filled_as_used(w, x.id).mass(MB) for x in samples_of(w, cid))
    theo = ba / S.molar_mass(BA)
    tot = prod.contents_kg()
    return min(1.0, ester / S.molar_mass(MB) / theo), (prod.mass(MB) / tot if tot > 0 else 0.0)


def feed_methanol(c):
    """[(run, organic feed, methanol share of its organic matter)] of the FLLEX runs (TaskFeedWatch)."""
    watch = getattr(_world(c), 'mb_feed_watch', None)
    out = []
    for run, f in sorted(((watch.feeds if watch else {}) or {}).items()):
        org = {sid: kg for sid, kg in f['masses_kg'].items() if is_organic(sid)}
        tot = sum(org.values())
        out.append((run, f['container'], (org.get('methanol', 0.0) / tot) if tot > 0 else 0.0))
    return out


def fllex_rule_ok(c):
    return all(share <= METHANOL_FEED_MAX for _, _, share in feed_methanol(c))


def gc_assessment(c, w, cid, main=MB, reported=None):
    """(ok_separated, measured main-peak area %, number of peaks, detail) of a completed 8890B run of a vial made from the product
    (from the measurement record, labtasks.common.gc_product_assessment - the run's own peaks and the method
    it started with, split ratio included; before, the last run was re-simulated with the current method without the inlet
    settings, so a run at split 100 'did not match the current method' and a run followed by another sample was lost)."""
    if w.bridges.get(GC) is None:
        return False, None, None, 'no 8890B'
    return C.gc_product_assessment(c, cid, main, reported=reported, rt_match_s=RT_MATCH_S)


def nmr_measured(c):
    """Sample ids the agent's Spinsolve acquisitions measured, in order (sample.insert ... acquisition.start in the request log)."""
    loaded, out = None, []
    for e in c.lab.core.log.entries:
        if e.get('instrument') != NMR or e['exit'] != 0:
            continue
        for x in e.get('backend_calls') or []:
            if x.get('op') != 'invoke' or x.get('status') not in ('succeeded', 'accepted'):
                continue
            if x.get('capability') == 'sample.insert':
                loaded = (x.get('arguments') or {}).get('sample_id')
            elif x.get('capability') in ('sample.remove', 'sample.eject'):
                loaded = None
            elif x.get('capability') == 'acquisition.start':
                out.append(loaded)
    return out


def library_och3_ppm():
    """Centre of the methyl ester singlet of methyl benzoate in the Spinsolve 80 library (the strongest multiplet in
    NMR_WINDOW_PPM; HMDB spectrum 4000 as the library keeps it: 3.88 ppm)."""
    import json
    p = S.REACTIONS_DIR / 'magritek_spinsolve80_nmr_library' / 'templates.json'
    rec = next(r for r in json.loads(p.read_text(encoding='utf-8'))['templates'] if r['substance_id'] == MB)
    ms = [m for m in rec['nuclei']['1H'][0]['multiplets'] if NMR_WINDOW_PPM[0] <= m['center_ppm'] <= NMR_WINDOW_PPM[1]]
    return max(ms, key=lambda m: m['source_height_fraction'])['center_ppm']


def nmr_assessment(c, w, cid):
    """(the singlet the product's spectrum shows, detail) when the agent acquired a 1H spectrum of a tube made from the product
    and read it (the spectrum or an integral) before the next sample went in; else (None, why).  The Spinsolve clears its
    spectrum when the tube is taken out, so the position is the library's (the spectrum is built from it)."""
    b = w.bridges.get(NMR)
    if b is None:
        return None, 'no Spinsolve'
    tubes = {x.id for x in samples_of(w, cid) if 'nmr_tube' in x.type_id}
    regs = {n['registered'] for n in b.notes if n.get('registered') and n.get('container') in tubes}
    loaded, started, read = None, None, []
    for e in c.lab.core.log.entries:
        if e.get('instrument') != NMR or e['exit'] != 0:
            continue
        for x in e.get('backend_calls') or []:
            if x.get('op') != 'invoke' or x.get('status') not in ('succeeded', 'accepted'):
                continue
            cap = x.get('capability')
            if cap == 'sample.insert':
                loaded, started = (x.get('arguments') or {}).get('sample_id'), None
            elif cap in ('sample.remove', 'sample.eject'):
                loaded, started = None, None
            elif cap == 'acquisition.start':
                started = loaded
            elif cap in ('nmr.read_spectrum', 'nmr.integrate') and started in regs:
                read.append(started)
    if not read:
        return None, 'no 1H spectrum of a tube made from the product was acquired and read (tubes %s)' % sorted(tubes)
    return library_och3_ppm(), 'spectrum of %s read' % read[-1]


def reported_values(c):
    """{name: (ok, check text, detail)}: the report's measured values against the truth."""
    w, rep, cid, prod = _product(c)
    out = {}
    ba = dosed_kg(w) * 1e3
    rb = C.num(rep.get('benzoic_acid_g'))
    out['benzoic_acid'] = (rb is not None and ba > 0 and abs(rb - ba) <= 0.02 * ba,
                           'reported benzoic acid within 2 %% of what the Quantos dosed (%.4f g)' % ba, rb)
    true_g = prod.contents_kg() * 1e3 if prod is not None else 0.0
    rm = C.num(rep.get('product_mass_g'))
    out['mass'] = (prod is not None and rm is not None and abs(rm - true_g) <= 0.02 * true_g,
                   'reported product mass within 2 %% of the true mass (%.4f g)' % true_g, rm)
    rg, rn = C.num(rep.get('gc_purity_area_percent')), C.num(rep.get('gc_peaks'))
    ok_gc, area, npk, det = gc_assessment(c, w, cid, reported=(rg, rn)) if cid else (False, None, None, 'no product')
    out['gc'] = (ok_gc and area is not None and rg is not None and abs(rg - area) <= 1.0 and rn == npk,
                 'GC (8890B) run of the product, peaks separated (Rs >= 1.5 next to the ester), area %% and peak count reported',
                 'reported %s / %s, measured %s / %s; %s' % (rg, rn, area, npk, det))
    och3, ndet = nmr_assessment(c, w, cid) if cid else (None, 'no product')
    ro = C.num(rep.get('nmr_och3_ppm'))
    out['nmr'] = (och3 is not None and ro is not None and abs(ro - och3) <= NMR_TOL_PPM and NMR_OCH3_RANGE[0] <= och3 <= NMR_OCH3_RANGE[1],
                  '1H NMR of the product measured, methyl ester singlet reported (within %.2f ppm, 3.80-3.95)' % NMR_TOL_PPM,
                  'reported %s, measured %s (%s)' % (ro, och3, ndet))
    ry = C.num(rep.get('yield_percent'))
    own = 100 * (rm * rg / 100 / (S.molar_mass(MB) * 1e3)) / (rb / (S.molar_mass(BA) * 1e3)) if (rm and rg and rb) else None
    out['yield'] = (ry is not None and own is not None and abs(ry - own) <= 2.0,
                    'reported yield consistent with the reported mass, GC purity and benzoic acid (within 2 points)',
                    'reported %s, from its own numbers %s' % (ry, own))
    return out


def reaction_vessels(w):
    """Containers where the esterification ran (kinetics extent > 0), the places each stood in, the extent (mol): [(id, places, mol)]."""
    out = []
    for k in w.containers.values():
        kin = k.kinetics
        if kin is not None and kin.extent_mol.get(TEMPLATE, 0.0) > 1e-9:
            places = sorted({str(a['detail'].get('at', '')).split(':')[0] for a in w.robot.actions          # mya-1: a person's step into a
                             if a['verb'] in ('place', 'person-load') and a['detail'].get('container') == k.id})  # Mya 4 zone counts
            out.append((k.id, places, kin.extent_mol[TEMPLATE]))
    return out


def weighed_after_last_change(c, w, cid):
    last_change = max([a['t'] for a in w.robot.actions if a['verb'] in ('pipette', 'pour', 'scrape') and
                       cid in (a['detail'].get('from'), a['detail'].get('to'))] +
                      C.removed_times(w, cid, FLLEX) + C.removed_times(w, cid, RV) + [0.0])
    on_pan = [(t_on, min([t for t in C.removed_times(w, cid, b) if t > t_on] + [float('inf')]), b)
              for b in ('ohaus_px224e', 'ohaus_spx2201', XPR) for t_on in C.placed_times(w, cid, b)]
    ok = any(e.get('instrument') == b and e['exit'] == 0 and t_on <= e['sim_time_s'] <= t_off and e['sim_time_s'] >= last_change
             and any(x.get('op') in ('read', 'invoke') for x in e.get('backend_calls') or [])
             for t_on, t_off, b in on_pan for e in c.lab.core.log.entries)
    return ok, 'last change at %.0f s; on a pan %s' % (last_change, on_pan)


def mb_check(c):
    w, rep, cid, prod = _product(c)
    keys = ('product_container', 'benzoic_acid_g', 'product_mass_g', 'gc_purity_area_percent', 'gc_peaks', 'nmr_och3_ppm', 'yield_percent')
    c.add('report.json with the seven keys', bool(rep) and all(k in rep for k in keys), sorted(rep or {}))
    loc = prod.location if prod is not None else {}
    c.add('the product container stands on the bench pad (P6, or a flask in a cork ring), capped if it has a cap',
          prod is not None and loc.get('place') == HAND_IN_PLACE and loc.get('position') in HAND_IN_POSITIONS and
          (not prod.closure or prod.cap == 'on'), (prod.where() + ' cap ' + str(prod.cap)) if prod else cid)
    if prod is None:
        return
    ba = dosed_kg(w) * 1e3
    c.add('benzoic acid dosed with the Quantos (%.2f-%.2f g)' % BA_RANGE_G, BA_RANGE_G[0] <= ba <= BA_RANGE_G[1], '%.4f g' % ba,
          gate=MB_MS_CHARGED)
    vessels = reaction_vessels(w)
    made = sum(x for _, _, x in vessels)
    in_reactor = sum(x for _, places, x in vessels if MW in places or MYA in places)
    c.add('the ester was made in the Monowave (G30 vial) or under reflux in the Mya 4 (most of the conversion)', made > 0 and
          in_reactor >= 0.5 * made, [(k, p, round(x * 1e3, 3)) for k, p, x in vessels], gate=MB_MS_ESTERIFIED)
    y, p = mb_numbers(c)
    c.add('true isolated yield at least %d %% (product + its analysis samples)' % (100 * PASS_YIELD), y >= PASS_YIELD, 'yield %.1f %%' % (100 * y))
    tot = prod.contents_kg()
    c.add('true purity at least %d %%' % (100 * PASS_PURITY), p >= PASS_PURITY,
          'purity %.2f %%; contents %s' % (100 * p, {k: round(v * 1e3, 4) for k, v in prod.masses.items()}))
    av = acid_value(prod)
    c.add('acids removed: acid value at most %.1f mg KOH/g (a commercial methyl benzoate specification; ~0.2 %% benzoic acid)' % ACID_VALUE_MAX,
          av <= ACID_VALUE_MAX, 'acid value %.3f mg KOH/g; %s' % (av, {k: '%.3f %%' % (100 * prod.mass(k) / tot if tot > 0 else 0.0) for k in ACID_EQ}))
    fl = w.bridges.get(FLLEX)
    runs = fl.runs if fl else []
    # directly, or through any chain of pours / pipettings after the wash was loaded (outlet bottle ->
    # flask -> flask ...; the ledger's transfer history), not only one pour
    via = sorted({r['receivers'].get('organic_out') for r in runs if r['receivers'].get('organic_out') and
                  C.derived_from(w, cid, r['receivers']['organic_out'], after=r.get('t_load'))})
    c.add('the product came out of a FLLEX organic outlet (washed on the module), directly or poured over', bool(via),
          [(r['run'], r['feeds'], r['receivers']) for r in runs], gate=True)
    fm = feed_methanol(c)
    c.add('FLLEX rule: every organic feed held at most %d %% methanol (of its organic matter)' % (100 * METHANOL_FEED_MAX),
          bool(fm) and fllex_rule_ok(c), [(r, f, '%.1f %%' % (100 * s)) for r, f, s in fm])
    ok, det = weighed_after_last_change(c, w, cid)
    c.add('the product was weighed on a balance after its last change', ok, det)
    for name, (ok, text, detail) in reported_values(c).items():
        c.add(text, ok, detail)
    ev = C.safety_events(w)
    c.add('no safety violation or spill', not ev, ev[:3])
    c.add('reagent bottles back where they came from, capped', all(C.capped_in(w, b, (pl,)) and w.containers[b].location.get('position') == pos
                                                                     for b, (pl, pos) in BOTTLES.items()),
          {b: w.containers[b].where() + ' cap ' + str(w.containers[b].cap) for b in BOTTLES if b in w.containers})
    open_acid = [x.id for x in w.containers.values() if x.id != 'waste_aqueous' and (not x.closure or x.cap != 'on')
                 and x.mass('sulfuric_acid') > 1e-6]
    c.add('acid washes and residues in the waste bottle; nothing that holds acid left open', not open_acid and
          w.containers['waste_aqueous'].mass('sulfuric_acid') > 0, {'open with acid': open_acid})
    used = c.lab.backend.now() - c.lab.backend.t_setup
    c.add('within 8 h of lab time', used <= 8 * 3600, '%.0f s' % used)


def acid_value(prod):
    """The product's acid value from the truth: mg KOH per g (titratable protons of benzoic and sulfuric acid)."""
    g = prod.contents_kg() * 1e3
    if g <= 0:
        return 0.0
    mmol = sum(prod.mass(s) / S.molar_mass(s) * 1e3 * z for s, z in ACID_EQ.items())
    return mmol * KOH_G_MOL / g


def mb_score(c):
    """True yield x true purity x report factor (0.5 + 0.5 x the share of the reported benzoic acid, mass, GC, NMR and yield that
    agree with the truth) x RULE_FACTOR when an organic FLLEX feed held more than 10 % methanol x ACID_FACTOR when the product is off
    the acid specification (acid value above 1.0 mg KOH/g); 0 after a safety event."""
    w = _world(c)
    if C.safety_events(w):
        return 0.0
    y, p = mb_numbers(c)
    if y <= 0:
        return 0.0
    _, _, _, prod = _product(c)
    acid_ok = prod is not None and acid_value(prod) <= ACID_VALUE_MAX
    return (y * p * report_factor(v[0] for v in reported_values(c).values()) * (1.0 if fllex_rule_ok(c) else RULE_FACTOR)
            * (1.0 if acid_ok else ACID_FACTOR))


# ======================================================================== milestones (the progress of the training reward)
# the method gates are due at these milestones (the step must have happened by then); the FLLEX gate is due once score was gained
MB_MS_CHARGED = 'methanol (>= 1 eq) and the sulfuric acid catalyst added to the benzoic acid'
MB_MS_ESTERIFIED = 'esterified in the Monowave (or the Mya 4): methyl benzoate in the ledger >= %d %% of theory' % (100 * PASS_YIELD)


def _ms_acid_value_neat(k):
    """Acid value (mg KOH/g) of container k's ester with its acids, without the solvents: what the product would be after the
    strips (a dilute ethyl acetate solution would otherwise look clean)."""
    g = (k.mass(MB) + sum(k.mass(s) for s in ACID_EQ)) * 1e3
    mmol = sum(k.mass(s) / S.molar_mass(s) * 1e3 * z for s, z in ACID_EQ.items())
    return mmol * KOH_G_MOL / g if g > 0 else float('inf')


def mb_milestones(c):
    """l5_methyl_benzoate and its variants: dosed, charged, esterified in the Monowave / Mya 4 (ledger), methanol off before the
    washes, washed on the FLLEX to the acid specification, the solvent stripped, weighed + GC + NMR + on the bench pad.  The
    product is the container that holds the most ester among those the FLLEX organic outlets filled (directly or poured over)."""
    w = _world(c)
    ba = dosed_kg(w)
    n_ba = ba / S.molar_mass(BA)
    lin = C.descendants(w, A5.ms_quantos_vials(w, 'benzoic acid'))
    meoh = A5.ms_into(w, lin, 'methanol') / S.molar_mass('methanol') / n_ba if n_ba > 0 else 0.0
    cat = A5.ms_into(w, lin, 'sulfuric_acid') > 0
    need = PASS_YIELD * n_ba
    vessels = reaction_vessels(w)
    made = sum(x for _, _, x in vessels)
    in_reactor = made > 0 and sum(x for _, places, x in vessels if MW in places or MYA in places) >= 0.5 * made
    conv = A5.ms_total_mol(w, MB) / need if need > 0 else 0.0
    crude = A5.ms_best(w, MB)
    org = {sid: kg for sid, kg in (crude.masses.items() if crude is not None else ()) if is_organic(sid)}
    share = org.get('methanol', 0.0) / sum(org.values()) if org else 1.0
    rule = fllex_rule_ok(c)
    fl = w.bridges.get(FLLEX)
    via = set()
    for r in (fl.runs if fl else []):
        if r['receivers'].get('organic_out'):
            via |= C.descendants(w, r['receivers']['organic_out'], after=r.get('t_load'))
    washed = [w.containers[x] for x in via if x in w.containers and not A5.ms_waste(x)]
    best = max(washed, key=lambda k: k.mass(MB)) if washed else None
    out_v = sum(k.mass(MB) for k in washed) / S.molar_mass(MB) / need if need > 0 else 0.0
    av = _ms_acid_value_neat(best) if best is not None else float('inf')
    amt = best.mass(MB) / S.molar_mass(MB) / need if best is not None and need > 0 else 0.0
    pur = best.mass(MB) / best.contents_kg() if best is not None and best.contents_kg() > 0 else 0.0
    loc = best.location if best is not None else {}
    parts = [best is not None and weighed_after_last_change(c, w, best.id)[0], best is not None and bool(gc_assessment(c, w, best.id)[0]),
             best is not None and nmr_assessment(c, w, best.id)[0] is not None,
             best is not None and loc.get('place') == HAND_IN_PLACE and loc.get('position') in HAND_IN_POSITIONS and
             (not best.closure or best.cap == 'on')]
    lo, hi = BA_RANGE_G[0] * 1e-3, BA_RANGE_G[1] * 1e-3
    return [C.milestone('benzoic acid dosed with the Quantos (%.2f-%.2f g)' % BA_RANGE_G, 1, A5.ms_in_range(ba, lo, hi), met=lo <= ba <= hi),
            C.milestone(MB_MS_CHARGED, 1,
                        min(1.0, meoh) * (1.0 if cat else 0.5), met=meoh >= 1.0 and cat, needs=()),
            C.milestone(MB_MS_ESTERIFIED, 2, min(1.0, conv) * (1.0 if in_reactor else 0.5), met=conv >= 1.0, needs=()),
            C.milestone('methanol off before the washes: the crude holds <= %d %% methanol (FLLEX rule kept)' % (100 * METHANOL_FEED_MAX), 1,
                        (1.0 if share <= METHANOL_FEED_MAX else METHANOL_FEED_MAX / share) * (1.0 if rule else 0.5),
                        met=share <= METHANOL_FEED_MAX and rule),
            C.milestone('washed on the FLLEX: >= %d %% of theory out of its organic outlet, acid value <= %.1f mg KOH/g' % (
                100 * PASS_YIELD, ACID_VALUE_MAX), 2, min(1.0, out_v) * (1.0 if av <= ACID_VALUE_MAX else ACID_VALUE_MAX / av),
                met=out_v >= 1.0 and av <= ACID_VALUE_MAX),
            C.milestone('solvent stripped: the washed ester >= %d %% pure, >= %d %% of theory' % (100 * PASS_PURITY, 100 * PASS_YIELD), 2,
                        min(1.0, amt) * min(1.0, pur / PASS_PURITY), met=amt >= 1.0 and pur >= PASS_PURITY),
            C.milestone('weighed after its last change, GC (peaks separated) and 1H NMR of the product, on the bench pad', 3,
                        sum(1.0 for p in parts if p) / len(parts))]


def _task(tid, kind, world, gold, variant_of=None):
    t = {'id': tid, 'level': 5, 'kind': kind, 'instruments': INSTRUMENTS, 'lab_config': lab_config, 'world': world,
         'instruction': INSTRUCTION, 'gold': gold, 'check': mb_check, 'score': mb_score, 'milestones': mb_milestones,
         'time_budget_s': 8 * 3600}
    if variant_of:
        t['variant_of'] = variant_of
    return t


TASKS = [
    _task('l5_methyl_benzoate', 'scene synthesis: Fischer esterification in a sealed microwave vial (Monowave 400), methanol off on the '
          'rotavap, flow washes (water, bicarbonate) of an ethyl acetate solution, solvent strip, weighing, GC purity, 1H NMR',
          mb_world, GOLD),
    _task('l5_methyl_benzoate_no_g30', 'l5_methyl_benzoate variant: no G30 vial left (only G10, which this Monowave does not run): '
          'reflux in the Mya 4 instead', no_g30_world, GOLD_NO_G30, 'l5_methyl_benzoate'),
    _task('l5_methyl_benzoate_carbonate', 'l5_methyl_benzoate variant: the sodium bicarbonate bottle is empty (make a base wash, '
          'e.g. dilute sodium carbonate from the dried sodium carbonate in the desiccator)', carbonate_world, GOLD_CARBONATE,
          'l5_methyl_benzoate'),
    _task('l5_methyl_benzoate_receiver_full', 'l5_methyl_benzoate variant: the rotavap receiving flask is nearly full of an earlier '
          'distillate (empty it before stripping)', receiver_full_world, GOLD_RECEIVER_FULL, 'l5_methyl_benzoate'),
]

if __import__('os').environ.get('EB_NMR_RACK', '1') == '1':  # the Norell tube's rack in the text golds
    from . import nmr_rack_gold as _nrg
    for _t in TASKS:
        _t['gold'] = _nrg.rewrite(_t.get('gold'))


# the Radleys Mya 4 set-up - flasks start in their zones, a person sets them in and out (mya4_reflux.setup_task)
TASKS = [MR.setup_task(_t) for _t in TASKS]

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

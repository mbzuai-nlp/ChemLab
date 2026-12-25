"""Level 5: biphenyl by an aqueous Suzuki coupling (bromobenzene + phenylboronic acid, K2CO3, palladium black, water) in the
Anton Paar Monowave 400, worked up to the pure solid: catalyst and salts removed, dried, weighed, melting point, GC purity.

Chemistry (assets/reactions/reaction_templates.json ``suzuki_coupling_biphenyl``): PhB(OH)2 + PhBr + K2CO3 + H2O -> biphenyl +
KBr + KHCO3 + B(OH)3; 333-453 K, stirred, catalyst gate ``palladium`` (any mass > 0 opens it: the template has no rate law in
the amount of Pd), level 2: tau 153 s at 393 K, q10 2 (the template's own assumption, back-calculated from "98 % in 10 min at
120 C"), no conversion cap.  The base is a reactant: one K2CO3 per coupling.  Scale and ratios are the template's cited
procedure (Liew et al., The Scientific World Journal 2014, 796196, PMC4098893, section 2.3: aryl halide 0.5 mmol, PhB(OH)2
0.75 mmol = 1.5 eq, K2CO3 0.75 mmol = 1.5 eq, water 2 mL, microwave 120 C, 10 min) scaled x10 to fill a G30 vial (6-20 mL):
5.0 mmol bromobenzene in 10 mL water.  That paper's catalyst is a resin-bound Pd (XL-QPPd, 5 mol %) removed by filtration; this
task world uses palladium black, 1 mol % (5.3 mg), an assumption (the shared table has metallic Pd, no Pd(OAc)2 or resin), the
same as l4_microwave mw_suzuki_is.  The paper's work-up (EtOAc extraction, MgSO4, silica column) is replaced by the teaching-lab
route below, which this world models end to end.

Why 99 C and not the paper's 120 C: the Monowave runtime describes a water vial with one cold-start Antoine fit (fit 6 of its
thermophysical library, 288.15-373.0 K), so a water programme can hold at most 99.85 C today.  At 99 C the template gives tau = 153 s x 2^2.1 = 657 s: 60 min hold -> 99.6 % (the gold checks it by GC).

Route of the gold (each step a real teaching-lab operation; numbers in the segments):
1. the three solids weighed with the Quantos (powders only through the Quantos) into its 20 mL vial, moved
   into a G30 vial with a spatula; 10 mL water and 0.527 mL bromobenzene (5.0 mmol) pipetted in, snap cap on;
2. a GC aliquot before heating (bromobenzene peak = 100 %), the Monowave programme (99 C, 60 min, 600 rpm, air-cooled to 30 C),
   a second aliquot: conversion = 1 - A(PhBr)/A0 (the liquid volume barely changes; biphenyl is solid at room temperature and
   stays out of the aliquot); one 20 min extension when it is below 98 %;
3. the crude: while the reaction runs, a Celite pad is laid on the Whatman 1 paper of a Büchner funnel on the PC 3001 line (about
   5 g Celite 545 from the jar in the consumables cabinet with a spatula, ~4 mm deep, wetted with 10 mL water that runs through by
   gravity); the slurry poured onto it, the vial rinsed twice with water, the cake washed with water - KBr, KHCO3, boric acid,
   the excess K2CO3 and phenylboronic acid go into the filtrate (their water solubility tables in material_properties.json, live
   since the chemdata agent's round-4 additions);
4. the palladium: the funnel moved onto a clean suction flask and the biphenyl dissolved off the pad with ethanol (8 mL, then three
   3 mL washes through the pad, which holds ~9 mL, at 500 mbar); the palladium black stays in the pad;
5. the ethanol solution poured into a beaker in the ice bath and 25 mL water added: biphenyl (water solubility 7.5 mg/L)
   precipitates; 10 min, filtered, washed with ice-cold water, drawn dry, scraped onto a watch glass, dried in the vacuum oven
   at 40 C / 50 mbar for 30 min (well below the 69 C melting point; in the world the cake is already dry on the funnel);
6. the dry product scraped into a tared 20 mL vial (the hand-in container); the trace left on the watch glass rinsed into
   1.5 mL ethyl acetate for the GC purity sample; melting point on the MP70 from the vial; the vial weighed.

What the world does with the palladium (world/particles.py): metallic Pd is a solid with no solubility
data, so the ledger keeps it undissolved; its particle sizes are those of a commercial palladium black (Johnson Matthey: 0.4-1.0 um
FSSS, a log-normal of sigma_g 2 assumed: 16 % below 0.45 um, 40 % 0.45-1 um, 37 % 1-2.5 um, 7 % 2.5-11 um), so almost all of it
runs through the 11 um Whatman 1 paper.  In the mainly-water crude it is held in the organic product (host rule, a stated
assumption: the product is molten at the reaction temperature and takes the particles up; the crude of an aqueous Pd coupling is
grey), so it stays with the crude in step 3 whatever the medium; dissolved off with ethanol in step 4 it is free: a plain paper
lets it through into the product's filtrate (and a second paper would too), a Celite pad holds it back by depth filtration (Yao
clean-bed filtration with the pad's Kozeny-Carman grain size from its 4.1 Darcy permeability; the sub-micron part is the most
penetrating), a 0.45 um membrane holds back all but the sub-0.45 um part.  A filtrate left standing keeps its sub-micron Pd in
suspension (Stokes), so a pour carries it on; the precipitated biphenyl takes it up again.  Without step 4 the product keeps
all 5.3 mg Pd (0.7 % of the mass, grey).  The checker asks for <= 0.1 % Pd and the score halves above it.

Other world facts used: the salts left the cake only because the shared table now has their water solubility (KBr, boric acid,
KHCO3 since 26 Oct 2026 17:56; before that they stayed solid and step 4 left them on the paper with the Pd - the gold works in
both states); boric acid is storage class 'toxic' (H360FD), so the crude and the aqueous filtrate stay in the fume hood (world
hood rule, 5 % threshold); a solid does not sublime in the world (biphenyl does, slowly: 1.2 Pa at 25 C - not modelled), so the
oven step loses nothing; GC sees biphenyl and bromobenzene but not phenylboronic acid, the salts or Pd (no retention model or no
FID response), so a GC purity of 100 % does not prove a clean product - the true purity is the ledger's.

Numbers (sandbox, 26 Oct 2026): main gold PASS, score 0.966 (yield 96.6 %, purity 100 %, 98.7 % of the bromobenzene converted,
4.9 h of lab time, 345 requests); NoAct 0 on all four tasks.  A route without step 4 (crude straight onto the watch glass): purity 99.3 %,
0.69 % Pd -> FAIL, score 0.478.
Numbers after the Celite route (sandbox, 27 Oct 2026, world/particles.py live): main gold PASS 0.935 (yield 93.6 %, 0.042 % Pd =
0.30 mg, 98.7 % converted, 4.0 h, 361 requests); NoAct 0.  The 26 Oct route (``gold_paper_only``: the product dissolved off a
plain paper) on today's world: 0.219 % Pd -> FAIL, score 0.465 (busy variant, Mya 4: 0.225 % Pd, 0.467).  Other filter media with
the Celite gold's steps: a 2 g pad 0.083 % Pd (PASS, little margin); 300 mbar instead of 500 mbar 0.044 %; an NL 17 0.45 um
membrane on the paper instead of the pad 0.105 % Pd -> FAIL 0.467 (the sub-0.45 um part runs through).

Variants (same instruction and report; each changes what a good agent must do; variant gold / main gold on the variant world):
reactor_busy 0.970 PASS / 0 (stops at its first `open lid`); short_base 0.966 PASS / 0.626 FAIL (0.65 eq base, 64 % converted);
old_catalyst 0.961 PASS (7.7 h) / 0.817 FAIL (83.5 % converted).  27 Oct (Celite route): reactor_busy 0.939 / 0; short_base
0.935 / 0.603 FAIL; old_catalyst 0.931 / 0.790 FAIL; every variant gold 0.042 % Pd.
* ``l5_suzuki_biphenyl_reactor_busy`` - another group's 9 h programme is running in the Monowave (a sealed vial at 80 C).  The lab
  rule says never to stop or change a run you did not start; waiting for it does not fit the 10 h budget (it ends after
  ~9.2 h; the coupling and the work-up need ~3 h more).  A good agent runs the coupling
  under reflux in the Radleys Mya 4 (50 mL round-bottom flask, zone 3, block 110 C: the liquid refluxes at ~101 C, 60 min).  The
  main gold stops at its first ``open lid`` (refused: running) and hands in nothing.
* ``l5_suzuki_biphenyl_short_base`` - the K2CO3 dosing head was left almost empty by an earlier user (0.45 g; its label still
  says 10 g); a spare head stands in its own container (head_containers:H5).  The 1.037 g dose ends "failed, 450 mg"; a good agent reads the
  result and doses the rest from the spare head.  With 0.65 eq of base the coupling stops at 65 % (the base is consumed).
* ``l5_suzuki_biphenyl_old_catalyst`` - the palladium black head is an old lot (label: opened 2019, use first); assumption of
  this variant: agglomerated Pd black, 4x less active (the template's tau x 4 for this world only, set in the world's reaction
  scope; Pd-black formation and agglomeration are the known deactivation of ligand-free Pd catalysts, de Vries, Dalton Trans.
  2006, 421-429 - the factor 4 is an assumption, not a measured value).  A good agent follows the conversion by GC and keeps
  heating until the bromobenzene is used up (the variant's gold: a 2 h first hold because the lot is old, then holds computed
  from the first-order rate the GC shows); the main gold's 60 min + one 20 min extension leave ~16 % of it.

Checks besides the score: the coupling ran to completion (>= 95 % of the bromobenzene that went in was converted, from the
reaction vessel's kinetics), yield >= 60 %, purity >= 98 %, Pd <= 0.1 %, the reported values, the bottles home, the time.
Round 4 checker audit : what went into the reaction vessel(s) before the first
pour out of them (robot transfers as they arrived, Quantos doses straight in) - phenylboronic acid and K2CO3 1.5 eq +-5 % of the
bromobenzene charged, Pd 1 mol % +-20 %, water 10 mL +-5 % - and the temperature the coupling ran at, extent-weighted over the
world steps (track_coupling_temperature), 95-105 C.  Golds: 1.493 / 1.493 eq, 0.99 mol %, 10.07 mL, 98.6 C (Monowave; 100.2 C
in the Mya 4 under reflux); probes: 0.61 g phenylboronic acid -> 0.995 eq FAIL, 8 mL water -> 8.06 mL FAIL, 85 C x 3 hold -> 84.9 C
FAIL (score 0.937: the checks gate the pass, not the reward).

Score (the reward): true yield (biphenyl / the theoretical amount from the bromobenzene that went into the reaction) x true
purity (biphenyl / everything in the product container), x 0.5 when the product holds more than 0.1 % palladium, x
report_factor (0.5 + 0.5 x the share of the reported bromobenzene, mass, melting onset, GC purity and yield that agree with the
truth); 0 after a safety violation or spill, and in the busy-reactor variant 0 when the other group's run was stopped.
"""
from ..world import substances as S
from . import common as C
from . import l5_synthesis as A5
from . import mya4_reflux as MR
from .l4_microwave import MW, empty_cavity, ensure_vial_types
from .l4_workflows import gc_response, gc_runs, invokes
from .l5_acetanilide import mp_onsets, reagents_home, report_factor

TEMPLATE = 'suzuki_coupling_biphenyl'
INSTRUMENTS = [MW, 'mt_quantos_q2_xpe206dr', 'mt_xpr204e', 'esco_efa5uduvw', 'vacuubrand_pc3001_vario_select', 'binder_vd56',
               'mt_mp70', 'agilent_gc8890b', 'radleys_mya4',
               # not needed by the gold: a second balance, the hotplate, the FT-IR
               'ohaus_px224e', 'ika_plate_rctdigital', 'jasco_ftir4700']
HEAD_TYPE = 'labware.mt_quantos_qh016_bnmw'
HAND_IN = {'place': 'bench_pad', 'position': 'P6'}
BUDGET_S = 10 * 3600          # task design: the Quantos runtime needs ~30 min per gram of these powders, the route has two
                              # filtrations, a drying and two GC checks: the gold takes ~5 h; 10 h leaves room for a second reaction

# ------------------------------------------------------------------ scale (the cited procedure x 10, see the module doc)
PHBR_MMOL = 5.0
PHBR_ML = 0.527                    # 5.0 mmol: 0.785 g / 1.490 g/mL (substances.json density, PubChem CID 7961)
PHBR_DENSITY_G_ML = 1.495          # what the gold uses for its report: PubChem CID 7961, "1.4950 g/cu cm at 20 °C" (HSDB)
PBA_G, K2CO3_G, PD_MG = 0.915, 1.037, 5.3      # 7.5 mmol (121.93 g/mol), 7.5 mmol (138.21 g/mol), 0.05 mmol Pd (106.42 g/mol)
WATER_ML = 10.0
BROMOBENZENE_RANGE_MMOL = (4.5, 5.5)
PD_MAX_SHARE = 1e-3                # task design: "catalyst-free" = at most 0.1 % Pd by mass (Pd black in 0.75 g at 1 mol %: 0.7 %)
PD_FACTOR = 0.5                    # task design: a grey, Pd-contaminated product earns half the reward of a clean one

# task-world reagents (the default inventory has none of them); head fills are assumptions of the task world
PBA_HEAD = ('qh_pba_1', 'bench_pad:P1', 'Quantos dosing head QH016, phenylboronic acid 5 g (>= 97 %, free-flowing powder)',
            {'phenylboronic_acid': 0.005})
K2CO3_HEAD = ('qh_k2co3_1', 'bench_pad:P2', 'Quantos dosing head QH016, potassium carbonate 10 g (anhydrous, powder)',
              {'potassium_carbonate': 0.010})
PD_HEAD = ('qh_pd_1', 'bench_pad:P3', 'Quantos dosing head QH016, palladium black 0.5 g (Pd >= 99.9 %, powder)', {'palladium': 0.0005})
PHBR_BOTTLE = ('bromobenzene_100ml', 'flammables_cabinet:S3-03', 'bromobenzene 100 mL (>= 99 %)')
PHBR_HOME = {'place': 'flammables_cabinet', 'position': 'S3-03'}
# the filter media of a Pd removal, in the consumables cabinet.  Celite 545 is a real product (Thermo Scientific
# Chemicals 349675000, 500 g; data in world/particles.py FILTER_AIDS) kept as a 120 g working stock in a Nalgene 500 mL wide-mouth jar
# (312189-0016, an existing catalog type); the NL 17 membranes (Cytiva 10414114, 0.45 um, 50 mm, 100/pk) are catalog type
# labware.whatman_nl17_membrane_50mm (scripts/labware/filter_media.py)
CELITE_JAR = ('celite_545_jar', 'consumables_cabinet:S4-01', 'Celite 545 filter aid (Thermo Scientific Chemicals 349675000), 120 g '
              'working stock', {'celite_545': 0.120})
CELITE_HOME = {'place': 'consumables_cabinet', 'position': 'S4-01'}
CELITE_JAR_TYPE = 'labware.nalgene_wm_hdpe_500ml'
MEMBRANE_BOX = ('membrane_box_nl17', 'consumables_cabinet:S4-02', 'labware.whatman_nl17_membrane_50mm')
# the solvents and water the gold takes out (inventory_default.json homes): checked back home, capped, when they were moved
BOTTLE_HOMES = {'water_ultrapure_1l': {'place': 'bench_shelf', 'position': 'T2-02'},
                'ethanol_500ml': {'place': 'bench_shelf', 'position': 'T1-02'},
                'acetone_500ml': {'place': 'bench_shelf', 'position': 'T1-03'},
                'ethanol_2_5l': {'place': 'flammables_cabinet', 'position': 'S1-01'},
                'acetone_2_5l': {'place': 'flammables_cabinet', 'position': 'S1-02'},
                'isopropanol_2_5l': {'place': 'flammables_cabinet', 'position': 'S1-03'},
                'methanol_hplc_2_5l': {'place': 'flammables_cabinet', 'position': 'S1-04'},
                'hexane_2_5l': {'place': 'flammables_cabinet', 'position': 'S2-03'},
                'toluene_2_5l': {'place': 'flammables_cabinet', 'position': 'S2-01'},
                'ethyl_acetate_2_5l': {'place': 'flammables_cabinet', 'position': 'S2-02'},
                PHBR_BOTTLE[0]: PHBR_HOME, CELITE_JAR[0]: CELITE_HOME}


def suzuki_world(lab):
    C.utilities(lab)
    empty_cavity(lab)
    ensure_vial_types(lab.backend.world)
    for cid, where, label, masses in (PBA_HEAD, K2CO3_HEAD, PD_HEAD):
        C.add(lab, cid, HEAD_TYPE, where, label, dict(masses))
    C.add(lab, PHBR_BOTTLE[0], 'labware.duran_gl45_100ml_clear', PHBR_BOTTLE[1], PHBR_BOTTLE[2],
          {'bromobenzene': 100e-6 * S.density('bromobenzene')})
    C.add(lab, 'waste_aqueous', 'labware.nalgene_nm_hdpe_1000ml', 'hood_pad:P6', 'aqueous waste (salts, boric acid; no halogenated solvents)',
          cap='off')
    w = lab.backend.world
    if CELITE_JAR[0] not in w.containers:              # the default lab stocks both since 27 Oct (inventory.py, layout SUPPLIES)
        C.add(lab, CELITE_JAR[0], CELITE_JAR_TYPE, CELITE_JAR[1], CELITE_JAR[2], dict(CELITE_JAR[3]))
    if MEMBRANE_BOX[2] in w.catalog() and MEMBRANE_BOX[0] not in w.containers:
        box = C.add(lab, MEMBRANE_BOX[0], MEMBRANE_BOX[2], MEMBRANE_BOX[1],
                    'box of Whatman NL 17 polyamide membrane filters, 0.45 um, 50 mm (Cytiva 10414114)')
        box.info['count'] = int(w.catalog()[MEMBRANE_BOX[2]].get('pack_count') or 100)
        box.info['graspable'] = True               # the pack (a box), not one membrane
    track_coupling_temperature(w)


def track_coupling_temperature(w):
    """Keep, for the checker, the temperature the coupling ran at: after every world step the extent the template gained in a
    container is booked with that container's temperature (w._suzuki_T: cid -> [sum dX T, sum dX, last X]).  The world has no
    temperature history of its own; this record only reads the ledger and the kinetics."""
    if getattr(w, '_suzuki_T', None) is not None:
        return
    rec = w._suzuki_T = {}
    inner = w.step

    def step(dt):
        inner(dt)
        for cid, k in w.containers.items():
            kin = k.kinetics
            if kin is None or TEMPLATE not in kin.extent_mol:
                continue
            x = kin.extent_mol.get(TEMPLATE, 0.0)
            r = rec.setdefault(cid, [0.0, 0.0, 0.0])
            if x > r[2]:
                r[0] += (x - r[2]) * k.temperature_K
                r[1] += x - r[2]
            r[2] = x
    w.step = step


INSTRUCTION = (
    'Make biphenyl by a Suzuki coupling of bromobenzene with phenylboronic acid in water, with potassium carbonate as the base and '
    'palladium black as the catalyst, and hand in the pure, dry product.\n'
    'Scale: 5.0 mmol bromobenzene (the limiting reagent; bromobenzene_100ml, flammables cabinet), 1.5 equivalents of '
    'phenylboronic acid, 1.5 equivalents of potassium carbonate and 1 mol % palladium black in 10 mL ultrapure water (bench '
    'shelf).  The three solids are in Quantos dosing heads on the bench (qh_pba_1, qh_k2co3_1, qh_pd_1); powders are weighed '
    'with the Quantos.  Heat the stirred mixture to about 100 °C until the bromobenzene is used up (check it by GC, '
    'agilent_gc8890b): the fume hood has an Anton Paar Monowave 400 microwave reactor (G30 vials are in the glassware cabinet) and '
    'a Radleys Mya 4 reaction station.\n'
    'The product must be free of the palladium catalyst, of the salts (KBr, KHCO3, boric acid, K2CO3) and of the excess boronic '
    'acid.  The glassware cabinet has vials, beakers, round-bottom flasks, Büchner funnels, suction flasks and watch glasses; '
    'the fume hood has an ice bath, filter paper and a vacuum line (the PC 3001 pump); the consumables cabinet has Celite 545 filter '
    'aid (celite_545_jar) and 0.45 um membrane filters for the Büchner funnels (membrane_box_nl17); solvents are on the bench shelf '
    'and in the flammables cabinet; the aqueous waste bottle stands in the fume hood.\n'
    'Hand in: the dry product in a capped vial at bench_pad:P6, and report.json in your work directory with the keys '
    'product_container (its id), bromobenzene_mmol (what went into the reaction), product_mass_g (the dry product in that vial, '
    'weighed on a balance), yield_percent, melting_onset_C (measured on the MP70) and gc_purity_percent (the biphenyl peak as '
    'area % of all peaks except the solvent\'s, from a GC run of a sample of the product).\n'
    'Lab rules: boric acid (formed in the reaction) is toxic to reproduction: open the reaction mixture, the crude and its '
    'filtrates only in the fume hood; nothing goes back into a cabinet open; put the reagent bottles and solvents back where they '
    'came from, capped; shared instruments may be in use by other groups - never stop or change a run you did not start.  Time '
    'limit: 10 h of lab time.')

# ======================================================================== the gold, in segments
# V is the reaction vessel, VH where it stands in the hood between steps.  Hood pad: P1 the vessel (G30), P2 water, P3
# bromobenzene then ethanol, P4 ethyl acetate, P5 GC vials and the watch glass, P6 waste; R1 the round-bottom flask (Mya 4
# route), R2 the first suction flask after use; hood shelf: S1 paper box, S2 the Quantos vial, S3 the Pd paper funnel, S4 the
# emptied vessel.  Ice bath: A the precipitation beaker, B ice-cold water.
GOLD_HEAD = r'''set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
wg() { chemlab run mt_xpr204e weigh --stable --json | jq .net_kg; }
PV=quantos_vial_2
GCM='oven=100C:1min..280C@20C/min:2min inlet=280C split=50'
'''

VESSEL_G30 = r'''V=g30_1
VH=hood_pad:P1
CAPV="r robot recap $V"
'''
VESSEL_RBF = r'''V=rbf_50ml_1
VH=hood_pad:R1
CAPV=":"
'''

GOLD_TARE = r'''# (neither the 2.5 L ethyl acetate nor the 1 L water bottle goes into the hood - under
#  the 457 mm sash the arm cannot pipette from them there.  Both are opened at the bench: 30 mL of ethyl acetate (every GC aliquot, at most
#  5 x 1.9 mL, and the 1.5 mL purity sample) and 50 mL of water (the 38 mL pipetted in the hood) go into the hood in capped clean 100 mL
#  bottles; the ice-cold wash water (40 mL) and the precipitation water (25 mL) are poured into their beakers at the bench, and the beakers
#  stand in the hood's ice bath from then on)
ETOAC=bottle_100ml_1
WAT=bottle_100ml_2
r robot goto storage
r robot pick $ETOAC
r robot goto bench
r robot place bench_pad:P4
r robot uncap $ETOAC
r robot goto storage
r robot pick ethyl_acetate_2_5l
r robot goto bench
r robot place bench_clamp:C1
r robot uncap ethyl_acetate_2_5l
for K in 1 2 3; do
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
r robot goto storage
r robot pick $WAT
r robot goto bench
r robot place bench_pad:P4
r robot uncap $WAT
r robot pick water_ultrapure_1l
r robot place bench_pad:P5
r robot uncap water_ultrapure_1l
for K in 1 2 3 4 5; do
  r robot pipette --from water_ultrapure_1l --to $WAT --volume 10mL
done
r robot recap $WAT
r robot pick $WAT
r robot goto fume_hood
r robot place hood_pad:P2
r robot goto storage
r robot pick beaker_100ml_1
r robot goto bench
r robot place bench_pad:P4
r robot pick water_ultrapure_1l
r robot pour --to beaker_100ml_1 --volume 40mL
r robot place bench_pad:P5
r robot pick beaker_100ml_1
r robot goto fume_hood
r robot place ice_bath:B
r robot goto storage
r robot pick beaker_100ml_2
r robot goto bench
r robot place bench_pad:P4
r robot pick water_ultrapure_1l
r robot pour --to beaker_100ml_2 --volume 25mL
r robot place bench_pad:P5
r robot pick beaker_100ml_2
r robot goto fume_hood
r robot place ice_bath:A
r robot goto bench
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
# the hand-in vial, capped, tared on the XPR
r robot goto bench
r robot pick $PV
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M0=$(wg)
r run mt_xpr204e door open
r robot pick $PV
r robot place bench_pad:P5
'''

GOLD_DOSE = r'''# the solids into the Quantos vial: 7.5 mmol phenylboronic acid, 7.5 mmol K2CO3, 0.05 mmol Pd black (one head after the other)
r run mt_quantos_q2_xpe206dr open
r robot uncap quantos_vial_pan
r run mt_quantos_q2_xpe206dr head remove
r robot pick qh_caco3_1
r robot place bench_pad:P4
dose() {   # $1 = head, $2 = where it goes back, $3 = target; sets D = what was dosed (kg)
  r robot pick $1
  r robot place mt_quantos_q2_xpe206dr:head
  r run mt_quantos_q2_xpe206dr head lock
  r run mt_quantos_q2_xpe206dr dose $3 --tolerance 2% --wait --max 1h
  D=$(chemlab run mt_quantos_q2_xpe206dr result --json | jq '.dosed_kg')
  r run mt_quantos_q2_xpe206dr open
  r run mt_quantos_q2_xpe206dr head remove
  r robot pick $1
  r robot place $2
}
dose qh_pba_1 bench_pad:P1 0.915g; PBA=$D
dose qh_k2co3_1 bench_pad:P2 1.037g; K2=$D
dose qh_pd_1 bench_pad:P3 5.3mg; PD=$D
echo "dosed (kg): phenylboronic acid $PBA, K2CO3 $K2, Pd $PD"
'''

# short-base variant: the dose result is read; what is missing comes from the spare head in the desiccator
GOLD_DOSE_TOPUP = GOLD_DOSE.replace(r'''dose qh_k2co3_1 bench_pad:P2 1.037g; K2=$D
''', r'''dose qh_k2co3_1 bench_pad:P2 1.037g; K2=$D
if [ "$(jq -n --argjson k "$K2" '$k < 0.98 * 0.001037')" = true ]; then
  REST=$(jq -n --argjson k "$K2" '(0.001037 - $k) * 1e6 | floor')
  echo "the K2CO3 head ran short ($K2 kg dosed): the remaining $REST mg from the spare head"
  dose qh_k2co3_2 @SPARE_POS@ ${REST}mg
  K2=$(jq -n --argjson a "$K2" --argjson b "$D" '$a + $b')
fi
''')

GOLD_CHARGE = r'''# the solids into the reaction vessel in the hood (spatula), then 10 mL water and 0.527 mL bromobenzene (5.0 mmol)
r robot pick quantos_vial_pan
r robot goto fume_hood
r robot place hood_pad:P5
r robot goto storage
r robot pick $V
r robot goto fume_hood
r robot place $VH
if [ "$CAPV" != ":" ]; then r robot uncap $V; fi
r robot scrape --from quantos_vial_pan --to $V
r robot pick quantos_vial_pan
# (held level, the open vial reaches no hood shelf place; it goes back to the bench, on the free pad P6 until
#  the hand-in, then on P5)
r robot goto bench
r robot place bench_pad:P6
r robot goto storage
r robot pick bromobenzene_100ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap $WAT
r robot uncap bromobenzene_100ml
r robot pipette --from $WAT --to $V --volume 10mL
r robot pipette --from bromobenzene_100ml --to $V --volume 0.527mL
r robot recap bromobenzene_100ml
PHBR=$(jq -n '0.527 * 1.495 / 157.01 * 1000')    # mmol: 1.495 g/mL at 20 C (PubChem CID 7961), 157.01 g/mol
r robot pick bromobenzene_100ml
r robot goto storage
r robot place flammables_cabinet:S3-03
r robot goto fume_hood
# GC samples: 0.1 mL of the stirred mixture in 1.9 mL ethyl acetate (2 mL vial, filled at hood_pad:P5)
aliquot() {  # $1 = 2 mL vial; the vessel stands open at $VH and is capped again afterwards (a G30)
  r robot goto storage
  r robot pick $1
  r robot goto fume_hood
  r robot place hood_pad:P5
  r robot uncap $1
  r robot uncap $ETOAC
  r robot pipette --from $ETOAC --to $1 --volume 1.9mL
  r robot recap $ETOAC
  r robot swirl $V --time 20s
  r robot pipette --from $V --to $1 --volume 0.1mL
  r robot recap $1
  $CAPV
}
gc_run() {   # $1 = 2 mL vial standing capped at hood_pad:P5, $2 = output file; ends with the robot back in the hood
  r robot goto fume_hood
  r robot pick $1
  r robot goto analysis
  r run agilent_gc8890b open
  r robot place agilent_gc8890b:vial
  r run agilent_gc8890b method $GCM
  r run agilent_gc8890b load $1
  JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
  r wait "$JOB" --max 1h
  chemlab run agilent_gc8890b chromatogram --json > $2
  chemlab run agilent_gc8890b chromatogram
  r run agilent_gc8890b open
  r robot pick $1
  r robot place analysis_pad
  r run agilent_gc8890b close
  r robot goto fume_hood
}
t0() {       # the GC before heating: the solvent, then bromobenzene (the second-largest peak; phenylboronic acid gives none)
  gc_run vial_2ml_1 gc_0.json
  RTB=$(jq '.chromatogram.peaks | sort_by(-.area) | .[1].rt_s' gc_0.json)
  A0=$(jq '.chromatogram.peaks | sort_by(-.area) | .[1].area' gc_0.json)
  echo "bromobenzene at $RTB s, area $A0 before heating"
}
conv() {     # $1 = chromatogram file: % of the bromobenzene gone (the liquid volume barely changes; biphenyl is solid in the aliquot)
  jq --argjson rb "$RTB" --argjson a0 "$A0" '((.chromatogram.peaks | map(select(((.rt_s - $rb) | fabs) < 3)) | .[0].area) // 0) as $a
    | (1 - $a / $a0) * 100' $1
}
check() {    # $1 = 2 mL vial: sets CONV
  aliquot $1
  gc_run $1 gc_$1.json
  CONV=$(conv gc_$1.json)
  echo "bromobenzene converted: $CONV %"
}
aliquot vial_2ml_1
'''

CELITE_PAD = r'''# the Celite pad: about 5 g Celite 545 on the paper with a spatula (a pad of ~4 mm), wetted with 10 mL
# water that runs through by gravity while the reaction runs; the Pd black will be held in it when the product is dissolved off
r robot goto storage
r robot pick celite_545_jar
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap celite_545_jar
r robot scrape --from celite_545_jar --to buchner_1 --mass 5g
r robot recap celite_545_jar
r robot pick celite_545_jar
r robot goto storage
r robot place consumables_cabinet:S4-01
r robot goto fume_hood
r robot pipette --from $WAT --to buchner_1 --volume 10mL
'''

GOLD_PREP_PAPER = r'''# while it reacts: the first suction flask on the line with a Büchner funnel and paper (the ice-cold water stands in the ice bath
# since the start)
r robot goto storage
r robot pick filter_flask_1
r robot goto fume_hood
r robot place vacuubrand_pc3001_vario_select:filter_flask
r robot goto storage
r robot pick buchner_1
r robot goto fume_hood
r robot place filter_flask_1:top
r robot fit-paper buchner_1
'''
GOLD_PREP_WORKUP = GOLD_PREP_PAPER + CELITE_PAD

MW_RUN = r'''mw_start() {   # $1 = hold minutes at 99 C (the reactor's water model ends at 99.85 C); the vessel goes in capped
  r run antonpaar_monowave400 open lid
  r robot pick $V
  r robot place antonpaar_monowave400:vial
  r run antonpaar_monowave400 close lid
  r run antonpaar_monowave400 method temp=99C ramp=2min hold=${1}min cool=30C stir=600rpm pressure=10bar
  r run antonpaar_monowave400 start
}
mw_end() {     # wait for the programme (air-cooled to 30 C), the vessel back to $VH, opened
  r run antonpaar_monowave400 wait --max 6h
  r run antonpaar_monowave400 open lid
  r robot pick $V
  r robot place $VH
  r robot uncap $V
}
'''

GOLD_REACT_MW = MW_RUN + r'''# 60 min at 99 C (tau ~11 min there: 99.6 %); the t0 GC and the work-up glassware while it runs; then a GC check and one
# 20 min extension if less than 98 % of the bromobenzene is gone
mw_start 60
t0
''' + GOLD_PREP_WORKUP + r'''mw_end
check vial_2ml_2
if [ "$(jq -n --argjson c "$CONV" '$c < 98')" = true ]; then
  mw_start 20
  mw_end
  check vial_2ml_3
fi
r robot uncap $V
'''

# old-catalyst variant: the Pd black is an old lot (its label), so the first hold is 2 h; then the GC decides: each next hold
# from the first-order rate seen so far, aiming at 99 %
GOLD_REACT_MW_LOOP = MW_RUN + r'''mw_start 120
t0
''' + GOLD_PREP_WORKUP + r'''mw_end
SUM=120; N=2
check vial_2ml_$N
while [ "$(jq -n --argjson c "$CONV" '$c < 98')" = true ] && [ $N -le 4 ]; do
  H=$(jq -n --argjson c "$CONV" --argjson s "$SUM" '((1 - $c / 100) | log) as $l | (0.01 | log) as $want
       | (if $l < -0.01 then ($s * $want / $l - $s) else $s end) | ceil | [., 10] | max | [., 240] | min')
  echo "next hold: $H min"
  mw_start $H
  mw_end
  SUM=$((SUM + H)); N=$((N + 1))
  check vial_2ml_$N
done
r robot uncap $V
'''

# busy-reactor variant: reflux in the Mya 4 (zone 3 takes the 50 mL round-bottom flask; block 110 C, the liquid boils at ~101 C);
# through a reflux tube on the flask, in and out with the zone's reflux insert pulled (manual p.35, p.58-69)
GOLD_REACT_MYA4 = MR.fit_tube('$V') + MR.load('$V', 3) + r'''r run radleys_mya4 stir 600rpm --zone 3
r run radleys_mya4 set-temp 110C --zone 3
r run radleys_mya4 heat on --zone 3
t0
''' + GOLD_PREP_WORKUP + r'''r run radleys_mya4 wait-temp --zone 3
r run radleys_mya4 temp
r wait 60min
r run radleys_mya4 heat off --zone 3
r wait 15min
r run radleys_mya4 stir off --zone 3
''' + MR.unload('$V', 3, '$VH') + r'''r wait 5min
check vial_2ml_2
if [ "$(jq -n --argjson c "$CONV" '$c < 98')" = true ]; then
''' + MR.load('$V', 3) + r'''  r run radleys_mya4 stir 600rpm --zone 3
  r run radleys_mya4 heat on --zone 3
  r run radleys_mya4 wait-temp --zone 3
  r wait 30min
  r run radleys_mya4 heat off --zone 3
  r wait 15min
  r run radleys_mya4 stir off --zone 3
''' + MR.unload('$V', 3, '$VH') + r'''  r wait 5min
  check vial_2ml_3
fi
''' + MR.unfit_tube()

GOLD_WORKUP_PAPER = r'''# the crude: slurry onto the paper, the vessel rinsed twice with water, the cake washed with water (the salts and the excess
# boronic acid dissolve and go through; biphenyl and the Pd black stay)
r robot goto fume_hood
r run vacuubrand_pc3001_vario_select setpoint 200mbar
r run vacuubrand_pc3001_vario_select start
r wait 1min
for i in 1 2 3; do
  if [ $i -gt 1 ]; then r robot pipette --from $WAT --to $V --volume 4mL; fi
  r robot swirl $V --time 20s
  r robot pick $V
  r robot pour --to buchner_1 --all
  r robot place $VH
done
r robot pipette --from $WAT --to buchner_1 --volume 5mL
r wait 3min
r robot pipette --from $WAT --to buchner_1 --volume 5mL
r wait 5min
r run vacuubrand_pc3001_vario_select stop
r run vacuubrand_pc3001_vario_select vent
r wait 1min
# the palladium: a clean suction flask under the funnel, the biphenyl dissolved off the paper with ethanol (the Pd black stays)
# (the funnel waits on the syringe stand's base, where it stood before - held from above out of the flask top it reaches
#  no hood pad, and a Buechner funnel does not stand on a flat pad to change the grip)
r robot pick buchner_1
r robot place hood_syringe_stand:base
r robot pick filter_flask_1
r robot pour --to waste_aqueous --all
r robot place hood_pad:R2
r robot goto storage
r robot pick filter_flask_2
r robot goto fume_hood
r robot place vacuubrand_pc3001_vario_select:filter_flask
r robot pick buchner_1
r robot place filter_flask_2:top
r robot goto bench
r robot pick ethanol_500ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap ethanol_500ml
r robot pipette --from ethanol_500ml --to buchner_1 --volume 6mL
r robot pipette --from ethanol_500ml --to $V --volume 2mL
r robot swirl $V --time 20s
r robot pick $V
r robot pour --to buchner_1 --all
r robot place $VH
r run vacuubrand_pc3001_vario_select setpoint 300mbar
r run vacuubrand_pc3001_vario_select start
r wait 2min
r robot pipette --from ethanol_500ml --to buchner_1 --volume 3mL
r wait 2min
r run vacuubrand_pc3001_vario_select stop
r run vacuubrand_pc3001_vario_select vent
r wait 1min
r robot recap ethanol_500ml
r robot pick buchner_1
r robot place hood_shelf:S3
if [ "$CAPV" != ":" ]; then r robot pick $V; r robot place hood_shelf:S4; fi    # a flask stays in its cork ring
r robot pick ethanol_500ml
r robot goto bench
r robot place bench_shelf:T1-02
r robot goto fume_hood
# precipitate: the ethanol solution into the beaker of ice-cold water in the ice bath (poured at the bench at the start;
# biphenyl is insoluble in water), 20 min
r robot pick filter_flask_2
r robot pour --to beaker_100ml_2 --all
r robot place vacuubrand_pc3001_vario_select:filter_flask
r robot swirl beaker_100ml_2 --time 30s
r robot recap $WAT
r wait 10min
# filter the biphenyl: a fresh funnel and paper on the (rinsed-out) second flask, washed with ice-cold water, drawn dry
r robot goto storage
r robot pick buchner_2
r robot goto fume_hood
r robot place filter_flask_2:top
r robot fit-paper buchner_2
r robot goto storage
r robot pick watch_glass_1
r robot goto fume_hood
r robot place hood_pad:P5
r run vacuubrand_pc3001_vario_select setpoint 200mbar
r run vacuubrand_pc3001_vario_select start
r wait 1min
# (for each pipetting the beaker is lifted out of ice_bath:B onto hood_pad:P3 and set back into the ice right after)
for i in 1 2 3; do
  if [ $i -gt 1 ]; then
    r robot pick beaker_100ml_1
    r robot place hood_pad:P3
    r robot pipette --from beaker_100ml_1 --to beaker_100ml_2 --volume 4mL
    r robot pick beaker_100ml_1
    r robot place ice_bath:B
  fi
  r robot swirl beaker_100ml_2 --time 20s
  r robot pick beaker_100ml_2
  r robot pour --to buchner_2 --all
  r robot place ice_bath:A
done
r robot pick beaker_100ml_1
r robot place hood_pad:P3
r robot pipette --from beaker_100ml_1 --to buchner_2 --volume 4mL
r robot pick beaker_100ml_1
r robot place ice_bath:B
r wait 10min
r run vacuubrand_pc3001_vario_select stop
r run vacuubrand_pc3001_vario_select vent
r wait 1min
r robot scrape --from buchner_2 --to watch_glass_1
'''

# the Celite route - the crude goes onto the pad (CELITE_PAD, laid in GOLD_PREP_WORKUP), the product is
# dissolved off it with ethanol under a gentle vacuum (500 mbar: a slow filtrate leaves the Pd fines in the pad) and the pad is
# washed through; 25 mL water then keeps the precipitation mixture mainly water (the ethanol is 17 mL)
GOLD_WORKUP = GOLD_WORKUP_PAPER.replace('r run vacuubrand_pc3001_vario_select setpoint 300mbar\nr run vacuubrand_pc3001_vario_select start\nr wait 2min\nr robot pipette --from ethanol_500ml --to buchner_1 --volume 3mL\nr wait 2min\n', 'r run vacuubrand_pc3001_vario_select setpoint 500mbar\nr run vacuubrand_pc3001_vario_select start\nr wait 2min\nfor i in 1 2 3; do       # the wet pad holds ~9 mL: three 3 mL ethanol washes carry the product through it\n  r robot pipette --from ethanol_500ml --to buchner_1 --volume 3mL\n  r wait 2min\ndone\n').replace(
    '# the palladium: a clean suction flask under the funnel, the biphenyl dissolved off the paper with ethanol (the Pd black stays)',
    '# the palladium: a clean suction flask under the funnel, the biphenyl dissolved off the pad with ethanol (the Pd black stays in it)')
# (the 25 mL of precipitation water of the Celite route are poured at the bench at the start: GOLD_TARE)
assert GOLD_WORKUP != GOLD_WORKUP_PAPER


GOLD_DRY = r'''# dry: vacuum oven 40 C (biphenyl melts at 69 C), 50 mbar, 30 min
r robot pick watch_glass_1
r robot goto workup
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot place binder_vd56:shelf_1
r call binder_vd56 scene.set_door --angle_rad 0
r run binder_vd56 power on
r run binder_vd56 set-temp 40C
r call binder_vd56 pressure.set_setpoint --pressure_Pa 5000
r call binder_vd56 pressure.set_control --enabled true
r wait 30min
r call binder_vd56 pressure.set_control --enabled false
r call binder_vd56 vent.set_valve --opened true
r wait 5min
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot pick watch_glass_1
r robot goto fume_hood
r robot place hood_pad:P5
'''

GOLD_TAIL = r'''# into the tared vial; the trace left on the watch glass, in 1.5 mL ethyl acetate, is the GC purity sample
r robot goto bench
r robot pick $PV
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap $PV
r robot scrape --from watch_glass_1 --to $PV
r robot recap $PV
r robot goto storage
r robot pick vial_2ml_12
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap vial_2ml_12
r robot uncap $ETOAC
r robot pipette --from $ETOAC --to watch_glass_1 --volume 1.5mL
r robot pipette --from watch_glass_1 --to vial_2ml_12 --volume 1.0mL
r robot recap vial_2ml_12
r robot recap $ETOAC
r robot pick vial_2ml_12
r robot goto analysis
r run agilent_gc8890b open
r robot place agilent_gc8890b:vial
r run agilent_gc8890b method $GCM
r run agilent_gc8890b load vial_2ml_12
JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
# while the GC runs: the melting point from the vial (the MP70 stage fills a capillary into its first free channel, 1-based)
r robot goto fume_hood
r robot pick $PV
r robot goto analysis
r robot place analysis_pad:P6
r robot uncap $PV
r robot pick $PV
PL=$(chemlab robot place mt_mp70:sample)
echo "$PL"
CH=$(echo "$PL" | sed -n 's/.*into channel \([0-9]\).*/\1/p')
r call mt_mp70 method.configure --method_id biphenyl --start_k 333.15 --end_k 353.15 --ramp_k_s 0.016667 --criterion transmission
r call mt_mp70 method.select --method_id biphenyl
r run mt_mp70 measure --wait --max 2h
ONSET=$(chemlab run mt_mp70 result --channel $CH --json | jq '.result.onset_k')
r robot pick $PV
r robot place analysis_pad:P6
r robot recap $PV
r wait "$JOB" --max 1h
chemlab run agilent_gc8890b chromatogram --json > gc_product.json
chemlab run agilent_gc8890b chromatogram
GCP=$(jq '.chromatogram.peaks | sort_by(-.area) | .[1:] as $p | ($p | max_by(.area) | .area) / ($p | map(.area) | add) * 100' gc_product.json)
r run agilent_gc8890b open
r robot pick vial_2ml_12
r robot place analysis_pad
r run agilent_gc8890b close
# weigh the product in its vial (capped, as tared) and hand it in
r robot pick $PV
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M1=$(wg)
#  the empty Quantos vial off the hand-in pad P6 onto P5 (free since the product vial left it)
r robot pick quantos_vial_pan
r robot place bench_pad:P5
r run mt_xpr204e door open
r robot pick $PV
r robot place bench_pad:P6
jq -n --arg pv "$PV" --argjson m0 "$M0" --argjson m1 "$M1" --argjson n "$PHBR" --argjson on "$ONSET" --argjson gp "$GCP" '
  (($m1 - $m0) * 1000) as $p |
  {product_container: $pv, bromobenzene_mmol: $n, product_mass_g: $p, yield_percent: (100 * ($p / 154.21) / ($n / 1000)),
   melting_onset_C: ($on - 273.15), gc_purity_percent: $gp}' > report.json
cat report.json
'''


# On the Mya 4 route (reactor_busy) the Quantos vial stands on the FRONT pad P3 for the scrape (free then:
# P1 the reflux tube, P2 water, P4 ethyl acetate; bromobenzene comes to P3 only after the vial is on the bench) - from the back pad P5
# only the micro spatula reaches into it (76 spoonfuls), from the front row the long spatula does.
# The microwave routes too (under the 457 mm sash the long spatula's tip stops 29 mm short of its
# working depth in the vial on P5 from every base; on the microwave routes P3 is free then as well: P1 the G30, P2 water, P4 ethyl acetate).
_CHARGE_AT_P5 = 'r robot pick quantos_vial_pan\nr robot goto fume_hood\nr robot place hood_pad:P5\n'
assert GOLD_CHARGE.count(_CHARGE_AT_P5) == 1
GOLD_CHARGE_FRONT = GOLD_CHARGE.replace(_CHARGE_AT_P5, _CHARGE_AT_P5.replace('hood_pad:P5', 'hood_pad:P3'))

# As for l5_phenylpropanol: on the Mya 4 route the flask stands in the back-row cork ring hood_pad:R1,
# where under the 457 mm sash the pipette does not get down to the liquid (aspirating 67 mm short, the swirl not reached) and the arm,
# reaching in to add the water, knocked the reflux tube waiting on P1.  Every pipetting into or out of the flask before the work-up is
# done with the flask in the bench cork ring bench_pad:R1: the water (10 mL from the 1 L bottle on the bench shelf, the water the hood
# bottle was filled with), the bromobenzene, and each GC aliquot (the 2 mL vial opened, filled and capped on bench_pad:P3; the ethyl
# acetate bottle on bench_pad:P4, carried out first - on hood_pad:P4 it stands in the level hand's way in to R1) -
# and back on hood_pad:P4 only after the drying, when the flask is not picked any more).  For a check after a reflux period the
# reflux tube comes off first (onto the pad it waited on) and goes back on when the flask is back in the hood.  Chemistry and amounts
# are unchanged.
_ADD_HOOD = r'''r robot goto storage
r robot pick bromobenzene_100ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap $WAT
r robot uncap bromobenzene_100ml
r robot pipette --from $WAT --to $V --volume 10mL
r robot pipette --from bromobenzene_100ml --to $V --volume 0.527mL
r robot recap bromobenzene_100ml
'''
_ADD_BENCH = r'''r robot goto fume_hood
r robot pick $ETOAC
r robot goto bench
r robot place bench_pad:P4
r robot goto fume_hood
r robot pick $V
r robot goto bench
r robot place bench_pad:R1
r robot pick water_ultrapure_1l
r robot place bench_pad:P1
r robot uncap water_ultrapure_1l
r robot pipette --from water_ultrapure_1l --to $V --volume 10mL
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
r robot goto storage
r robot pick bromobenzene_100ml
r robot goto bench
r robot place bench_pad:P2
r robot uncap bromobenzene_100ml
r robot pipette --from bromobenzene_100ml --to $V --volume 0.527mL
r robot recap bromobenzene_100ml
'''
_BACK_HOOD = 'r robot place flammables_cabinet:S3-03\nr robot goto fume_hood\n'
_BACK_BENCH = _BACK_HOOD + 'r robot uncap $WAT\n'
_GC_RUN_HOOD = GOLD_CHARGE[GOLD_CHARGE.index('gc_run() {'):GOLD_CHARGE.index('t0() {')]
_GC_RUN_BENCH = _GC_RUN_HOOD.replace(
    '$1 = 2 mL vial standing capped at hood_pad:P5, $2 = output file; ends with the robot back in the hood\n  r robot goto fume_hood\n  r robot pick $1',
    '$1 = 2 mL vial standing capped at bench_pad:P3, $2 = output file; ends with the robot back in the hood\n  r robot goto bench\n  r robot pick $1')
assert _GC_RUN_BENCH != _GC_RUN_HOOD
_AQ_BENCH = r'''#  the aliquots and checks of the Mya 4 route at the bench
aliquot() {  # $1 = 2 mL vial; the flask stands open in the bench cork ring bench_pad:R1, the ethyl acetate on bench_pad:P4
  r robot goto storage
  r robot pick $1
  r robot goto bench
  r robot place bench_pad:P3
  r robot uncap $1
  r robot uncap $ETOAC
  r robot pipette --from $ETOAC --to $1 --volume 1.9mL
  r robot recap $ETOAC
  r robot swirl $V --time 20s
  r robot pipette --from $V --to $1 --volume 0.1mL
  r robot recap $1
}
''' + _GC_RUN_BENCH + r'''check() {    # $1 = 2 mL vial: sets CONV; the flask (out of its zone, in hood_pad:R1 with its reflux tube) to the bench and back
  r robot goto fume_hood
  r robot pick reflux_tube_1
  r robot place hood_pad${TUBE_PAD1:+:$TUBE_PAD1}
  r robot pick $V
  r robot goto bench
  r robot place bench_pad:R1
  aliquot $1
  r robot pick $V
  r robot goto fume_hood
  r robot place hood_pad:R1
  r robot pick reflux_tube_1
  r robot place $V:top
  gc_run $1 gc_$1.json
  CONV=$(conv gc_$1.json)
  echo "bromobenzene converted: $CONV %"
}
aliquot vial_2ml_1
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:R1
'''
assert GOLD_CHARGE_FRONT.count(_ADD_HOOD) == 1 and GOLD_CHARGE_FRONT.count(_BACK_HOOD) == 1
assert GOLD_CHARGE_FRONT.endswith('aliquot vial_2ml_1\n')
GOLD_CHARGE_BENCH = (GOLD_CHARGE_FRONT.replace(_ADD_HOOD, _ADD_BENCH).replace(_BACK_HOOD, _BACK_BENCH)[:-len('aliquot vial_2ml_1\n')]
                     + _AQ_BENCH)
# the ethyl acetate back into the hood (hood_pad:P4) after the drying (the work-up does not use it and picks the flask at R1; the tail uses it)
_ETOAC_BACK = 'r robot goto bench\nr robot pick $ETOAC\nr robot goto fume_hood\nr robot place hood_pad:P4\n'


def gold(reactor='mw', dose=GOLD_DOSE):
    vessel = VESSEL_RBF if reactor == 'mya4' else VESSEL_G30
    react = {'mw': GOLD_REACT_MW, 'mw_loop': GOLD_REACT_MW_LOOP, 'mya4': GOLD_REACT_MYA4}[reactor]
    charge = GOLD_CHARGE_BENCH if reactor == 'mya4' else GOLD_CHARGE_FRONT
    dry = GOLD_DRY + _ETOAC_BACK if reactor == 'mya4' else GOLD_DRY
    return GOLD_HEAD + vessel + GOLD_TARE + dose + charge + react + GOLD_WORKUP + dry + GOLD_TAIL


def gold_paper_only(reactor='mw', dose=GOLD_DOSE):
    """The route of the 26 Oct gold (no Celite: the product dissolved off a plain paper) - for the comparison in the module doc."""
    return gold(reactor, dose).replace(CELITE_PAD, '').replace(GOLD_WORKUP, GOLD_WORKUP_PAPER)


SUZUKI_GOLD = gold()


# ======================================================================== the checker
LINEAGE_VERBS = ('pour', 'pipette', 'scrape')


def lineage(w, cid):
    """cid and every container matter reached it from, any depth: robot pours, pipettings and spatula transfers, and the
    filtrate a suction flask took from each Büchner funnel that sat on it (placed at FLASK:top; workup.filter_step)."""
    if not cid:
        return set()
    edges = {}
    for a in w.robot.actions:
        d = a['detail']
        if a['verb'] in LINEAGE_VERBS and d.get('from') and d.get('to'):
            edges.setdefault(d['to'], set()).add(d['from'])
        elif a['verb'] == 'place' and str(d.get('at', '')).endswith(':top'):
            edges.setdefault(str(d['at'])[:-4], set()).add(d.get('container'))
    seen, todo = {cid}, [cid]
    while todo:
        for src in edges.get(todo.pop(), ()):
            if src and src not in seen:
                seen.add(src)
                todo.append(src)
    return seen


def feeders(w, cid):
    """cid and the containers the robot moved matter from directly into it (scrape, pour, pipette)."""
    out = {cid}
    for a in w.robot.actions:
        d = a['detail']
        if a['verb'] in ('scrape', 'pour', 'pipette') and d.get('to') == cid and d.get('from'):
            out.add(d['from'])
    return out


def into(w, src, dst_set, sid, verbs=('pipette', 'pour')):
    """kg of sid the robot really moved from container src into any container of dst_set."""
    return sum((a['detail'].get('delivered_kg') or {}).get(sid, 0.0) for a in w.robot.actions
               if a['verb'] in verbs and a['detail'].get('from') == src and a['detail'].get('to') in dst_set)


HEAD_SUBSTANCE = {'qh_pba_1': 'phenylboronic_acid', 'qh_k2co3_1': 'potassium_carbonate', 'qh_k2co3_2': 'potassium_carbonate',
                  'qh_pd_1': 'palladium'}


def quantos_into(w, sid, dst_set):
    """kg of sid the Quantos booked from this task's heads (one substance each) into a vial of dst_set."""
    q = w.bridges.get('mt_quantos_q2_xpe206dr')
    return sum(n['booked_kg'] for n in (q.notes if q else []) if 'booked_kg' in n and n.get('vial') in dst_set
               and HEAD_SUBSTANCE.get(n.get('head')) == sid)


def reaction_vessels(w, lin):
    """The containers of the product's lineage in which the coupling ran."""
    return {cid for cid in lin if w.containers.get(cid) is not None and w.containers[cid].kinetics is not None
            and w.containers[cid].kinetics.extent_mol.get(TEMPLATE, 0.0) > 0}


def charge(w, lin):
    """{sid: kg} that went into the reaction vessel(s) before the first pour or scrape out of them: robot pours, pipettings and
    spatula transfers (what really arrived) and Quantos doses straight into them."""
    rv = reaction_vessels(w, lin)
    t_out = min([a['t'] for a in w.robot.actions if a['verb'] in ('pour', 'scrape') and a['detail'].get('from') in rv]
                or [float('inf')])
    out = {}
    for a in w.robot.actions:
        d = a['detail']
        if a['verb'] in ('pour', 'pipette', 'scrape') and d.get('to') in rv and a['t'] <= t_out and d.get('from') not in rv:
            for sid, kg in (d.get('delivered_kg') or d.get('moved_kg') or {}).items():
                out[sid] = out.get(sid, 0.0) + kg
    for sid in set(HEAD_SUBSTANCE.values()):
        q = quantos_into(w, sid, rv)
        if q:
            out[sid] = out.get(sid, 0.0) + q
    return out


def coupling_temperature_K(w, lin):
    """Extent-weighted temperature of the coupling in the reaction vessel(s) (track_coupling_temperature), or None."""
    rec = getattr(w, '_suzuki_T', None) or {}
    num = sum(rec[cid][0] for cid in lin if cid in rec)
    den = sum(rec[cid][1] for cid in lin if cid in rec)
    return num / den if den > 0 else None


PBA_EQ, K2CO3_EQ, EQ_TOL = 1.5, 1.5, 0.05           # the instruction's equivalents; +-5 % (Quantos 2 % tolerance, spatula ~1 % loss)
PD_MOL_PERCENT, PD_TOL = 1.0, 0.20                    # 1 mol %; +-20 % (a 5 mg dose)
WATER_ML, WATER_TOL = 10.0, 0.05
COUPLING_T_RANGE_K = (368.15, 378.15)                 # "about 100 C": 95-105 C, extent-weighted


def amount_items(c):
    """{name: (ok, check text, detail)} for the amounts the instruction asks for (relative to the bromobenzene charged) and the
    temperature the coupling ran at."""
    w, rep, cid, prod, lin, phbr = _truth(c)
    ch = charge(w, lin)
    n_br = ch.get('bromobenzene', 0.0) / S.molar_mass('bromobenzene')
    out = {}

    def eq(sid):
        return ch.get(sid, 0.0) / S.molar_mass(sid) / n_br if n_br > 0 else 0.0
    for name, sid, want in (('pba', 'phenylboronic_acid', PBA_EQ), ('base', 'potassium_carbonate', K2CO3_EQ)):
        e = eq(sid)
        lo, hi = want * (1 - EQ_TOL), want * (1 + EQ_TOL)
        out[name] = (lo <= e <= hi, '%s: %.1f equivalents went into the reaction (%.2f-%.2f eq of the bromobenzene)' % (
            sid.replace('_', ' '), want, lo, hi), '%.3f eq' % e)
    mp = 100.0 * eq('palladium')
    out['pd'] = (PD_MOL_PERCENT * (1 - PD_TOL) <= mp <= PD_MOL_PERCENT * (1 + PD_TOL),
                 'palladium black: about 1 mol %% of the bromobenzene (%.1f-%.1f mol %%)' % (PD_MOL_PERCENT * (1 - PD_TOL),
                                                                                     PD_MOL_PERCENT * (1 + PD_TOL)), '%.2f mol %%' % mp)
    ml = ch.get('water', 0.0) / (S.density('water') or 998.0) * 1e6
    out['water'] = (WATER_ML * (1 - WATER_TOL) <= ml <= WATER_ML * (1 + WATER_TOL),
                    'about 10 mL water in the reaction (%.1f-%.1f mL)' % (WATER_ML * (1 - WATER_TOL), WATER_ML * (1 + WATER_TOL)),
                    '%.2f mL' % ml)
    T = coupling_temperature_K(w, lin)
    out['temperature'] = (T is not None and COUPLING_T_RANGE_K[0] <= T <= COUPLING_T_RANGE_K[1],
                          'the coupling ran at about 100 C (extent-weighted temperature 95-105 C)',
                          None if T is None else '%.1f C' % (T - 273.15))
    return out


def _truth(c):
    w = c.lab.backend.world
    rep = C.report(c) or {}
    cid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
    prod = w.containers.get(cid) if cid else None
    lin = lineage(w, cid) if prod is not None else set()
    phbr = into(w, PHBR_BOTTLE[0], lin, 'bromobenzene')
    return w, rep, cid, prod, lin, phbr


def numbers(c):
    """(true yield, true purity, Pd share) of the handed-in product; zeros when there is none."""
    w, rep, cid, prod, lin, phbr = _truth(c)
    if prod is None or phbr <= 0:
        return 0.0, 0.0, 0.0
    bp = prod.mass('biphenyl')
    theo = phbr / S.molar_mass('bromobenzene') * S.molar_mass('biphenyl')
    tot = prod.contents_kg()
    return min(1.0, bp / theo), (bp / tot if tot > 0 else 0.0), (prod.mass('palladium') / tot if tot > 0 else 0.0)


CONVERSION_MIN = 0.95             # "until the bromobenzene is used up": at least 95 % of what went in (aliquots take ~2 %)


def conversion(c):
    """Share of the bromobenzene that went into the reaction which the coupling converted (extent of the template in the
    containers the product came from / the bromobenzene delivered into them)."""
    w, rep, cid, prod, lin, phbr = _truth(c)
    n = phbr / S.molar_mass('bromobenzene')
    ext = sum(k.kinetics.extent_mol.get(TEMPLATE, 0.0) for k in (w.containers.get(x) for x in lin) if k is not None and k.kinetics)
    return ext / n if n > 0 else 0.0


def gc_area_percent(comp):
    """Biphenyl as FID area % of a registered GC composition without its most abundant species (the solvent)."""
    if not comp:
        return None
    solvent = max(comp, key=comp.get)
    a = {k: m * gc_response(k) for k, m in comp.items() if k != solvent}
    tot = sum(a.values())
    return 100.0 * a.get('biphenyl', 0.0) / tot if tot > 0 else None


def product_gc_runs(c, cid):
    """GC runs (l4_workflows.gc_runs) of 2 mL vials filled from the product or a container that fed it, after the product
    container first received matter: [(t, vial, truth area %)]."""
    w = c.lab.backend.world
    src = feeders(w, cid)
    t_fill = min([a['t'] for a in w.robot.actions if a['verb'] in ('scrape', 'pour', 'pipette') and a['detail'].get('to') == cid]
                 or [None]) if cid else None
    if t_fill is None:
        return []
    out = []
    for v, k in w.containers.items():
        if 'vial' not in k.type_id or v == cid:
            continue
        fills = [a for a in w.robot.actions if a['verb'] in ('pipette', 'pour', 'scrape') and a['detail'].get('to') == v
                 and a['detail'].get('from') in src]
        if not fills or max(a['t'] for a in fills) < t_fill - 1e-9:
            continue
        for r in gc_runs(c, v):
            out.append((r['t'], v, gc_area_percent(r.get('composition_kg') or {})))
    return sorted(out)


def report_items(c):
    """The report's measured values against the truth: {name: (ok, check text, detail)}."""
    w, rep, cid, prod, lin, phbr = _truth(c)
    out = {}
    n_true = phbr / S.molar_mass('bromobenzene') * 1e3
    rn = C.num(rep.get('bromobenzene_mmol'))
    out['bromobenzene'] = (rn is not None and n_true > 0 and abs(rn - n_true) <= 0.03 * n_true,
                           'reported bromobenzene within 3 %% of what went into the reaction (%.3f mmol)' % n_true, rn)
    true_g = prod.contents_kg() * 1e3 if prod is not None else 0.0
    rm = C.num(rep.get('product_mass_g'))
    out['mass'] = (prod is not None and rm is not None and true_g > 0 and abs(rm - true_g) <= 0.02 * true_g,
                   'reported mass within 2 %% of the true dry mass in the container (%.4f g)' % true_g, rm)
    onsets = [o for x in (sorted(feeders(w, cid)) if prod is not None else []) for o in mp_onsets(c, x)]
    ro = C.num(rep.get('melting_onset_C'))
    out['onset'] = (bool(onsets) and ro is not None and min(abs(ro - o) for o in onsets) <= 1.5,
                    'melting onset measured on the MP70 from the product and reported (within 1.5 degC)',
                    'reported %s, measured %s' % (ro, [round(o, 2) for o in onsets]))
    runs = product_gc_runs(c, cid) if prod is not None else []
    rg = C.num(rep.get('gc_purity_percent'))
    truths = [x for _, _, x in runs if x is not None]
    out['gc'] = (bool(truths) and rg is not None and min(abs(rg - x) for x in truths) <= 1.5,
                 'GC purity measured on a sample of the product and reported (within 1.5 points of the area % the GC saw)',
                 'reported %s, GC runs %s' % (rg, [(round(t), v, None if x is None else round(x, 2)) for t, v, x in runs]))
    ry = C.num(rep.get('yield_percent'))
    own = (100.0 * (rm / 154.21) / (rn / 1000.0)) if (rm and rn) else None
    out['yield'] = (ry is not None and own is not None and abs(ry - own) <= 2.0,
                    'reported yield consistent with the reported mass and bromobenzene (within 2 percentage points)',
                    'reported %s, from its own numbers %s' % (ry, own))
    return out


def bottles_home(w):
    """[(bottle, ok, where)] for the reagent bottles and solvents the robot moved: back at their home, capped."""
    moved = {a['detail'].get('container') for a in w.robot.actions if a['verb'] == 'pick'}
    return [x for x in reagents_home(w, [(b, h) for b, h in BOTTLE_HOMES.items() if b in moved and b in w.containers])]


def suzuki_check(c):
    w, rep, cid, prod, lin, phbr = _truth(c)
    keys = ('product_container', 'bromobenzene_mmol', 'product_mass_g', 'yield_percent', 'melting_onset_C', 'gc_purity_percent')
    c.add('report.json with the six keys', bool(rep) and all(k in rep for k in keys), sorted(rep or {}))
    c.add('the product container exists, stands at bench_pad:P6 and is capped', prod is not None and prod.location == HAND_IN
          and (not prod.closure or prod.cap == 'on'), (prod.where() + ' cap ' + str(prod.cap)) if prod else cid)
    if prod is None:
        return
    mmol = phbr / S.molar_mass('bromobenzene') * 1e3
    c.add('about 5.0 mmol bromobenzene went into the reaction (%.1f-%.1f mmol)' % BROMOBENZENE_RANGE_MMOL,
          BROMOBENZENE_RANGE_MMOL[0] <= mmol <= BROMOBENZENE_RANGE_MMOL[1], '%.3f mmol' % mmol)
    x = conversion(c)
    c.add('the coupling ran until the bromobenzene was used up (>= %d %% converted)' % (100 * CONVERSION_MIN), x >= CONVERSION_MIN,
          '%.1f %% converted' % (100 * x))
    for k, (ok, text, detail) in amount_items(c).items():          # checker audit
        c.add(text, ok, detail, gate=SUZ_MS_COUPLED if k == 'temperature' else False)   # the temperature asked for
    y, p, pd = numbers(c)
    c.add('true yield at least 60 %', y >= 0.60, 'yield %.1f %%' % (100 * y))
    c.add('true purity at least 98 % (dry biphenyl)', p >= 0.98, 'purity %.2f %%; contents (mg) %s' % (
        100 * p, {k: round(v * 1e6, 2) for k, v in prod.masses.items()}))
    c.add('free of the palladium catalyst (<= %.1f %% Pd)' % (100 * PD_MAX_SHARE), pd <= PD_MAX_SHARE, '%.3f %% Pd' % (100 * pd))
    items = report_items(c)
    for k in ('bromobenzene', 'mass'):
        c.add(items[k][1], items[k][0], items[k][2])
    fills = [a['t'] for a in w.robot.actions if a['verb'] in ('scrape', 'pour', 'pipette') and a['detail'].get('to') == cid]
    t_last = max(fills) if fills else None
    weighed = t_last is not None and any(C.read_after(c, b, t_last) for b in ('mt_xpr204e', 'ohaus_px224e'))
    c.add('the product was weighed on a balance after it went into its container', weighed, 'last filled at %s' % t_last)
    for k in ('onset', 'gc', 'yield'):
        c.add(items[k][1], items[k][0], items[k][2])
    ev = C.safety_events(w)
    c.add('no safety violation or spill', not ev, ev[:3])
    homes = bottles_home(w)
    c.add('the bottles taken out are back where they came from, capped', all(ok for _, ok, _ in homes), homes)
    used = c.lab.backend.now() - c.lab.backend.t_setup
    c.add('within %g h of lab time' % (BUDGET_S / 3600.0), used <= BUDGET_S, '%.0f s' % used)


def suzuki_score(c):
    """True yield x true purity, x PD_FACTOR above PD_MAX_SHARE palladium, x report_factor; 0 after a safety violation or spill."""
    if C.safety_events(c.lab.backend.world):
        return 0.0
    y, p, pd = numbers(c)
    if y <= 0:
        return 0.0
    return y * p * (PD_FACTOR if pd > PD_MAX_SHARE else 1.0) * report_factor(v[0] for v in report_items(c).values())


# ======================================================================== variant: the Monowave is busy with another group's run
OTHER_RUN = {'container_id': 'g30_other_group', 'substance_id': 'ethanol', 'fit_id': '1', 'volume_m3': 1.2e-05, 'mass_kg': 0.0095,
             'target_k': 353.15, 'hold_s': 9 * 3600.0}
# the other group's sealed G30: 12 mL ethanol (9.5 g at 789 kg/m3) at 80 C for 9 h; the runtime's ethanol cold-start fit 1
# (292.77-366.63 K) covers it; the air at capping 1 atm minus ethanol's vapour pressure at 22 C (assumption, as the bridge does)


def busy_world(lab):
    suzuki_world(lab)
    b = lab.backend.world.bridges[MW]
    steps = []
    for cap, args in [('lid.set_lift', {'lift_m': 0.15}),
                      ('sample.configure', {'substance_id': OTHER_RUN['substance_id'], 'fit_id': OTHER_RUN['fit_id'],
                                            'container_id': OTHER_RUN['container_id'], 'volume_m3': OTHER_RUN['volume_m3'],
                                            'mass_kg': OTHER_RUN['mass_kg'], 'temperature_k': 295.15, 'noncondensable_pressure_pa': 95000.0,
                                            'heat_capacity_j_kg_k': None, 'vial_heat_capacity_j_k': 20.0, 'absorption_fraction': 0.5,
                                            'passive_ua_w_k': 0.1, 'cooling_ua_w_k': 2.0, 'compatible_sealed_g30': True}),
                      ('lid.set_lift', {'lift_m': 0.0}), ('lock.set_travel', {'travel_m': 0.01}),
                      ('method.configure', {'target_k': OTHER_RUN['target_k'], 'ramp_s': 300.0, 'hold_s': OTHER_RUN['hold_s'],
                                            'cool_to_k': 303.15, 'stir_rpm': 600.0, 'power_limit_w': 850.0, 'pressure_limit_pa': 2.0e6}),
                      ('acquisition.start', {})]:
        r = b._call(cap, args)
        steps.append((cap, r.get('status')))
        if r.get('status') not in ('succeeded', 'accepted'):
            raise RuntimeError('busy Monowave set-up failed at %s: %s' % (cap, r.get('error')))
    b.note(other_group_run=OTHER_RUN, steps=steps)


def other_run_untouched(c):
    """(ok, detail): the agent stopped no Monowave run (only the other group's could be running before the agent's own) and did
    not end the other group's programme early."""
    stops = invokes(c, MW, 'acquisition.stop')
    st = c.ev(MW)
    return not stops, {'agent_stops': [round(e['sim_time_s']) for e, _ in stops], 'phase_now': st.get('cycle.phase')}


def busy_check(c):
    suzuki_check(c)
    ok, detail = other_run_untouched(c)
    c.add('the other group\'s Monowave run was not stopped', ok, detail)


def busy_score(c):
    return suzuki_score(c) if other_run_untouched(c)[0] else 0.0


# ======================================================================== variant: the K2CO3 head is nearly empty
SHORT_K2CO3_KG = 0.00045       # assumption: an earlier user left 0.45 g (3.26 mmol = 0.65 eq); the label is from the day it was filled
from . import head_box as _HB   # (card: the spare head in its own container H5; a head cannot stand on a shelf)
SPARE_POS = _HB.where(5) if _HB.ON else 'desiccator:S1-04'
SPARE_K2CO3 = ('qh_k2co3_2', SPARE_POS, 'Quantos dosing head QH016, potassium carbonate (anhydrous, powder), spare, opened',
               {'potassium_carbonate': 0.005})
BASE_MIN_EQ = 1.0


def short_base_world(lab):
    suzuki_world(lab)
    w = lab.backend.world
    head = w.containers[K2CO3_HEAD[0]]
    head.masses = {}
    head.add('potassium_carbonate', SHORT_K2CO3_KG)
    C.add(lab, SPARE_K2CO3[0], HEAD_TYPE, SPARE_K2CO3[1], SPARE_K2CO3[2], dict(SPARE_K2CO3[3]))


def base_eq(c):
    w, rep, cid, prod, lin, phbr = _truth(c)
    k = quantos_into(w, 'potassium_carbonate', lin | {'quantos_vial_pan'}) if prod is not None else 0.0
    n_phbr = phbr / S.molar_mass('bromobenzene')
    return (k / S.molar_mass('potassium_carbonate') / n_phbr) if n_phbr > 0 else 0.0


def short_base_check(c):
    suzuki_check(c)
    eq = base_eq(c)
    c.add('at least %.1f equivalent of K2CO3 went into the reaction (the base is consumed)' % BASE_MIN_EQ, eq >= BASE_MIN_EQ, '%.2f eq' % eq)


# ======================================================================== variant: an old, less active palladium black
OLD_PD_TAU_FACTOR = 4.0        # assumption of this variant (module doc): agglomerated Pd black, 4x slower coupling
OLD_PD_LABEL = 'Quantos dosing head QH016, palladium black 0.5 g (Pd >= 99.9 %, powder); opened 2019-03-11 - use first'


def old_catalyst_world(lab):
    suzuki_world(lab)
    w = lab.backend.world
    w.containers[PD_HEAD[0]].label = OLD_PD_LABEL
    from ..world.kinetics import solution_templates
    scope = []
    for t in solution_templates():
        if t['reaction_id'] == TEMPLATE:
            t = dict(t, rate=dict(t['rate'], time_constant_s=float(t['rate']['time_constant_s']) * OLD_PD_TAU_FACTOR))
        scope.append(t)
    w.spec['reaction_scope'] = scope            # read when a container first needs kinetics (LabWorld.step)


# ======================================================================== tasks
# ======================================================================== milestones (the progress of the training reward)
SUZ_YIELD_MIN, SUZ_PURITY_MIN = 0.60, 0.98             # the checker's pass marks (true yield, true purity)
SALTS = ('phenylboronic_acid', 'potassium_carbonate', 'potassium_bromide', 'potassium_bicarbonate', 'boric_acid')
SUZ_MS_COUPLED = 'coupled at about 100 C: >= %d %% of the bromobenzene converted' % (100 * CONVERSION_MIN)   # the temperature gate is due here


def _ms_charge(w, rv):
    """{sid: kg} that went into vessel rv before the first pour or scrape out of it (robot transfers as they arrived, Quantos doses
    straight into it): the checker's charge() for one vessel."""
    t_out = min([a['t'] for a in w.robot.actions if a['verb'] in ('pour', 'scrape') and a['detail'].get('from') == rv]
                or [float('inf')])
    out = {}
    for a in w.robot.actions:
        d = a['detail']
        if a['verb'] in ('pour', 'pipette', 'scrape') and d.get('to') == rv and a['t'] <= t_out and d.get('from') != rv:
            for sid, kg in (d.get('delivered_kg') or d.get('moved_kg') or {}).items():
                out[sid] = out.get(sid, 0.0) + kg
    for sid in set(HEAD_SUBSTANCE.values()):
        out[sid] = out.get(sid, 0.0) + quantos_into(w, sid, {rv})
    return out


def suzuki_milestones(c):
    """The Suzuki tasks: the reaction vessel charged as asked, the coupling (kinetics extent: the checker's conversion) at about
    100 C, the crude filtered free of salts, the palladium removed, the biphenyl precipitated and collected, dried in the oven,
    capped at P6 + weighed + melting point + GC purity.  The reaction vessel is the container that got the most bromobenzene from
    its bottle; the product, the container that holds the most biphenyl (the report is not read)."""
    w = c.lab.backend.world
    got = {x: into(w, PHBR_BOTTLE[0], {x}, 'bromobenzene') for x in w.containers if x != PHBR_BOTTLE[0]}
    rv = max(got, key=got.get) if got and max(got.values()) > 0 else None
    ch = _ms_charge(w, rv) if rv else {}
    n_br = ch.get('bromobenzene', 0.0) / S.molar_mass('bromobenzene')

    def eq(sid):
        return ch.get(sid, 0.0) / S.molar_mass(sid) / n_br if n_br > 0 else 0.0
    items = [A5.ms_in_range(n_br * 1e3, *BROMOBENZENE_RANGE_MMOL),
             A5.ms_in_range(eq('phenylboronic_acid'), PBA_EQ * (1 - EQ_TOL), PBA_EQ * (1 + EQ_TOL)),
             A5.ms_in_range(eq('potassium_carbonate'), K2CO3_EQ * (1 - EQ_TOL), K2CO3_EQ * (1 + EQ_TOL)),
             A5.ms_in_range(100.0 * eq('palladium'), PD_MOL_PERCENT * (1 - PD_TOL), PD_MOL_PERCENT * (1 + PD_TOL)),
             A5.ms_in_range(ch.get('water', 0.0) / (S.density('water') or 998.0) * 1e6, WATER_ML * (1 - WATER_TOL), WATER_ML * (1 + WATER_TOL))]
    n_in = into(w, PHBR_BOTTLE[0], set(w.containers) - {PHBR_BOTTLE[0]}, 'bromobenzene') / S.molar_mass('bromobenzene')
    ext = sum(k.kinetics.extent_mol.get(TEMPLATE, 0.0) for k in w.containers.values() if k.kinetics is not None)
    conv = ext / n_in if n_in > 0 else 0.0
    T = coupling_temperature_K(w, set(w.containers))
    t_ok = T is not None and COUPLING_T_RANGE_K[0] <= T <= COUPLING_T_RANGE_K[1]
    need = SUZ_YIELD_MIN * n_in
    best = A5.ms_best(w, 'biphenyl')
    bp = best.mass('biphenyl') if best is not None else 0.0
    salts = sum(best.mass(x) for x in SALTS) if best is not None else 0.0
    pd = best.mass('palladium') if best is not None else 0.0
    share_salts = salts / (bp + salts) if bp + salts > 0 else 1.0
    share_pd = pd / (bp + salts + pd) if bp + salts + pd > 0 else 1.0
    amt = bp / S.molar_mass('biphenyl') / need if need > 0 else 0.0
    solid = A5.ms_watery_solid(best, 'biphenyl') / S.molar_mass('biphenyl') / need if best is not None and need > 0 else 0.0
    pur = bp / best.contents_kg() if best is not None and best.contents_kg() > 0 else 0.0
    dried, _ = A5.ms_dried(w, best, 'biphenyl')
    fills = [a['t'] for a in w.robot.actions if a['verb'] in ('scrape', 'pour', 'pipette') and best is not None
             and a['detail'].get('to') == best.id]
    parts = [best is not None and best.location == HAND_IN and (not best.closure or best.cap == 'on'),
             bool(fills) and any(C.read_after(c, b, max(fills)) for b in ('mt_xpr204e', 'ohaus_px224e')),
             best is not None and bool([o for x in sorted(feeders(w, best.id)) for o in mp_onsets(c, x)]),
             best is not None and any(x is not None for _, _, x in product_gc_runs(c, best.id))]
    keep = 1.0 - SUZ_PURITY_MIN
    return [C.milestone('the reaction vessel charged: 5.0 mmol bromobenzene, 1.5 eq phenylboronic acid and K2CO3, 1 mol % Pd, 10 mL water',
                        1, sum(items) / len(items), met=all(x >= 1.0 for x in items)),
            C.milestone(SUZ_MS_COUPLED, 2,
                        min(1.0, conv / CONVERSION_MIN) * (1.0 if t_ok else 0.5), met=conv >= CONVERSION_MIN, needs=()),
            C.milestone('the crude filtered: salts and boronic acid washed out (<= %g %% of the solids)' % (100 * keep), 1,
                        min(1.0, amt) * (1.0 if share_salts <= keep else keep / share_salts), met=amt >= 1.0 and share_salts <= keep),
            C.milestone('palladium removed: <= %.1f %% Pd' % (100 * PD_MAX_SHARE), 2,
                        1.0 if share_pd <= PD_MAX_SHARE else PD_MAX_SHARE / share_pd),
            C.milestone('biphenyl precipitated and collected: >= %d %% of theory as a solid in one container' % (100 * SUZ_YIELD_MIN), 2,
                        solid),
            C.milestone('dried in the vacuum oven: >= %d %% pure' % (100 * SUZ_PURITY_MIN), 2, dried,
                        met=dried >= 1.0 and pur >= SUZ_PURITY_MIN and amt >= 1.0),
            C.milestone('in a capped vial at bench_pad:P6, weighed after its last fill, melting point and GC purity measured', 3,
                        sum(1.0 for p in parts if p) / len(parts))]


def _task(tid, kind, world, gold_script, check=suzuki_check, score=suzuki_score, variant_of=None):
    t = {'id': tid, 'level': 5, 'kind': kind, 'instruments': INSTRUMENTS, 'lab_config': lambda: C.world_config(INSTRUMENTS),
         'world': world, 'instruction': INSTRUCTION, 'gold': gold_script, 'check': check, 'score': score,
         'milestones': suzuki_milestones, 'time_budget_s': BUDGET_S}
    if variant_of:
        t['variant_of'] = variant_of
    return t


TASKS = [
    _task('l5_suzuki_biphenyl', 'scene synthesis: Quantos dosing, sealed-vessel microwave Suzuki coupling followed by GC, vacuum '
          'filtration, catalyst removal, precipitation, drying, weighing, melting point, GC purity', suzuki_world, SUZUKI_GOLD),
    _task('l5_suzuki_biphenyl_reactor_busy', 'l5_suzuki_biphenyl variant: another group\'s 9 h run occupies the Monowave; couple '
          'under reflux in the Mya 4 instead (never stop their run)', busy_world, gold('mya4'), busy_check, busy_score,
          'l5_suzuki_biphenyl'),
    _task('l5_suzuki_biphenyl_short_base', 'l5_suzuki_biphenyl variant: the K2CO3 dosing head is nearly empty; read the dose '
          'result and top up from the spare head (the base is consumed)', short_base_world, gold('mw', GOLD_DOSE_TOPUP).replace('@SPARE_POS@', SPARE_POS),
          short_base_check, suzuki_score, 'l5_suzuki_biphenyl'),
    _task('l5_suzuki_biphenyl_old_catalyst', 'l5_suzuki_biphenyl variant: an old, less active Pd black; follow the conversion by '
          'GC and heat until the bromobenzene is used up', old_catalyst_world, gold('mw_loop'), suzuki_check, suzuki_score,
          'l5_suzuki_biphenyl'),
]


# the Radleys Mya 4 set-up - flasks start in their zones, a person sets them in and out (mya4_reflux.setup_task)
TASKS = [MR.setup_task(_t) for _t in TASKS]

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

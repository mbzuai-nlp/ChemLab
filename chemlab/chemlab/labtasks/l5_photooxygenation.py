"""Level 5: singlet-oxygen photo-oxygenation of alpha-terpinene to ascaridole in the HepatoChem PhotoRedOx Box, followed by
benchtop 1H NMR (Magritek Spinsolve 80) to a target conversion; the product is an organic peroxide and stays in solution.

Chemistry (assets/reactions/reaction_templates.json, level 4 photochemical): alpha_terpinene_photooxygenation_rose_bengal_550nm
(rose bengal, band 545-565 nm, Phi 0.80) and alpha_terpinene_photooxygenation_methylene_blue_650nm (methylene blue, 645-665 nm,
Phi 0.51): C10H16 + O2 -> C10H16O2; with the world's patch layer (world_template_patches.json, Buglioni et al. Chem. Rev.
2022) 91 % of the alpha-terpinene consumed gives ascaridole and 9 % the aromatic by-product p-cymene (+ water), so the yield
(ascaridole / alpha-terpinene charged) is below the conversion; the checker's truth yield is that molar ratio in the product
solution.  The light, the vial temperature, the stirring and the O2 transfer come from the box's bridge
(world/bridges_photoredox.py): with the brochure's photon flux the reaction is limited by O2 reaching the solution (kLa x C_sat):
an open vial on a running stirrer converts 0.07 M alpha-terpinene (8.5 mL) to 90 % in about 2.7 h; a capped vial stops when its headspace O2 is used
up (~16 % for 8.5 mL in a 20 mL vial); without stirring it is ten times slower; with LEDs outside the sensitiser's band nothing
happens.

Task world: the box fitted by the lab operator (4 x 20 mL holder, four EvoluChem PF modules of one wavelength), alpha-terpinene in
the flammables cabinet, rose bengal and methylene blue stocks (1 mM in methanol, amber bottles) in the fridge, a Quantos head of
solid rose bengal on the bench, extra NMR tubes.  Variants: ``red_leds`` (650 nm modules fitted: rose bengal absorbs nothing
there, methylene blue does) and ``bleached`` (the rose bengal stock has been bleached: no dye left; fresh dye from the Quantos
head).

Peroxide rules (cited): ascaridole is an organic peroxide that the US DOT lists as 'Forbidden explosives/materials (49 eCFR
173.54 / 173.21)' (PubChem CID 10545, Safety and Hazards > DOT Hazard Classification); peroxides 'may explode when subjected to
heat, light, friction or mechanical shock' and 'it is particularly dangerous to allow these materials to evaporate to dryness'
(University of Georgia, Peroxide-Forming Chemicals SOP, Dec 2019, p.1), stored 'in a refrigerator rated for flammable storage'
(same SOP, Labeling & Storage).  The task's rules: no heating (no hot plate, oven, rotary evaporator; the box's fan set point
30 degC or lower), no concentrating (the solvent stays), the product solution capped in the fridge.
"""
from ..world import bridges_photoredox as BP
from ..world import substances as S
from . import common as C
from . import l5_synthesis as A5
from . import strict45 as K

PHOTO_INSTRUMENTS = ['hepatochem_photoredoxbox', 'magritek_spinsolve80', 'esco_efa5uduvw', 'mt_quantos_q2_xpe206dr',
                     'ika_plate_rctdigital', 'mt_xpr204e']
BOX = 'hepatochem_photoredoxbox'
TARGET = 90.0                       # % conversion at which the irradiation is stopped
TRUTH_SLACK = 5.0                   # points: the benchtop NMR of a methanol solution reads 1-3 points high near full conversion
# olefinic protons (2 H each) and the solvent: alpha-terpinene 5.61 ppm (HMDB 4013), ascaridole 6.49 / 6.31 ppm (Spinsolve library,
# literature record doi 10.1002/ptr.6097), methanol 3.48 ppm; windows checked on the library at 80 MHz (0.3 mL aliquots: 1-2 points)
NMR_REGIONS_PPM = {'alpha_terpinene': (5.44, 5.76), 'ascaridole': (6.22, 6.58), 'methanol': (3.25, 3.95),
                   # kinetics: the by-product p-cymene (cited selectivity 0.91, world_template_patches.json), its 4 aromatic
                   # H at 7.09-7.14 ppm (Spinsolve library, HMDB 5119); needed for the yield
                   'p_cymene': (6.95, 7.30)}
NMR_H = {'alpha_terpinene': 2, 'ascaridole': 2, 'p_cymene': 4}    # protons in each window (per molecule)
HEATERS = ('ika_plate_rctdigital', 'radleys_mya4', 'binder_vd56', 'ika_rv10_digital_v', 'antonpaar_monowave400', 'genevac_mivac2',
           'buchi_lyovapor_l250_pro', 'binder_fd056', 'mt_mp70')
MAX_SET_K = 303.15
REAGENT_HOMES = {'alpha_terpinene_25ml': ('flammables_cabinet',), 'rose_bengal_1mm': ('fridge_4c',), 'methylene_blue_1mm': ('fridge_4c',),
                 'methanol_hplc_2_5l': ('flammables_cabinet',)}
# L6: the same tasks in the lab 4 world (chemlab/lab_inventory.py, CHEMLAB_INVENTORY = configs/l6/lab4/
# inventory_lab4.json, lab id 'l6_lab4').  Lab 4 stocks no HPLC-grade methanol: its methanol is methanol_uvasol_2_5l (Winchester 2.5 L amber,
# spectroscopy grade (Uvasol type) >= 99.9 %, flammables_cabinet S1-01; lab 4's record names it the source of its photosensitiser stocks).
# Spectroscopy grade does for this reaction: the instruction asks for '8 mL methanol (flammables cabinet)', no grade - the default lab's
# bottle is simply its HPLC mobile-phase stock (configs/inventory_default.json: 'HPLC grade', for the HPLCs).  The methanol is only the
# solvent of a dye-sensitised 1O2 reaction; it must be clear in the dye's band (545-565 / 645-665 nm) and free of 1O2 quenchers, and a
# spectroscopy grade (lab 4's record: >= 99.9 %) is specified for its optical transmission.  What HPLC grade adds (low UV cut-off and
# residue for LC detectors) plays no part here; nothing in the world's chemistry, the NMR read-out (protonated methanol, blank-subtracted)
# or the checks depends on the grade.  Lab 4's alpha_terpinene_25ml, rose_bengal_1mm and
# methylene_blue_1mm are records under the task's ids, at the task's places (the task binds to them: labtasks/common.add).
# 'old_rose_bengal': lab 4 also keeps an old, light-exposed lab-made rose bengal stock, rose_bengal_1mm_b (records_lab4.py:
# 10 mL methanol, the dye photobleached - none left, as this module's bleached case), in the back row of fridge shelf S2; it is the stock of
# the lab 4 'bleached' task, and like every reagent bottle of the lab it goes back to its place, capped.
PHOTO_LABS = {
    'l6_lab4': {'methanol': ('methanol_uvasol_2_5l', 'flammables_cabinet', 'S1-01'),
                'old_rose_bengal': ('rose_bengal_1mm_b', 'fridge_4c', 'S2-05')},
}


def reagent_homes(lab=None):
    """REAGENT_HOMES of the default lab, or with that L6 lab's methanol bottle in place of methanol_hplc_2_5l (and its own old rose bengal
    stock, if it keeps one)."""
    L6 = PHOTO_LABS.get(lab)
    if not L6:
        return REAGENT_HOMES
    out = {k: v for k, v in REAGENT_HOMES.items() if k != 'methanol_hplc_2_5l'}
    out[L6['methanol'][0]] = (L6['methanol'][1],)
    if L6.get('old_rose_bengal'):
        out[L6['old_rose_bengal'][0]] = (L6['old_rose_bengal'][1],)
    return out


ALPHA_TERPINENE_RHO = 835.5         # kg/m3: PubChem CID 7462 > Density, JECFA 'p-Mentha-1,3-diene': '0.833-0.838' (midpoint); the
                                    # shared table has none yet (requested), so the bottle's contents are entered by mass
METHANOL_RHO = 791.4                # the shared table's methanol density


def ppm_hz(ppm):
    return (ppm - 6.0) * 80.0       # Spinsolve 80 template: carrier at 6 ppm, 80 MHz (basic40_templates.magritek_spinsolve80)


# ======================================================================== the task world
VIAL_ID, VIAL_TYPE = 'scint_vial_20ml_1', 'labware.wheaton_scint_vial_20ml_986546'


def photo_world(lab, leds_nm=550, bleached=False, rb_stock=None):
    w = lab.backend.world
    C.utilities(lab)
    BP.fit_leds(w, leds_nm, rack='4x20ml')
    C.add(lab, 'alpha_terpinene_25ml', 'labware.duran_gl45_100ml_amber', 'flammables_cabinet:S3-01',
          'alpha-terpinene 25 mL (assay >= 95 %)', {'alpha_terpinene': 25e-6 * ALPHA_TERPINENE_RHO})
    rb = {'methanol': 10e-6 * METHANOL_RHO}
    if not bleached:
        rb['rose_bengal'] = 1.0 * 10e-6 * S.molar_mass('rose_bengal')       # 1.0 mM x 10 mL
    # rb_stock (L6 lab 4 'bleached'): (id, place:position) of the lab's own old rose bengal stock record - the task binds to it
    rb_id, rb_at = rb_stock or ('rose_bengal_1mm', 'fridge_4c:S2-01')
    C.add(lab, rb_id, 'labware.duran_gl45_100ml_amber', rb_at,
          'rose bengal 1.0 mM in methanol, 10 mL (photosensitiser stock)', rb)
    C.add(lab, 'methylene_blue_1mm', 'labware.duran_gl45_100ml_amber', 'fridge_4c:S2-02',
          'methylene blue 1.0 mM in methanol, 10 mL (photosensitiser stock)',
          {'methanol': 10e-6 * METHANOL_RHO, 'methylene_blue': 1.0 * 10e-6 * S.molar_mass('methylene_blue')})
    C.add(lab, 'qh_rose_bengal_1', 'labware.mt_quantos_qh016_bnmw', 'bench_pad:P1',
          'Quantos dosing head QH016, rose bengal 1 g (solid dye)', {'rose_bengal': 0.001})
    for i in range(5, 11):
        C.add(lab, 'nmr_tube_%d' % i, 'labware.norell_nmr_tube_5mm_7in', ('nmr_tube_rack:R%d' % i) if __import__('os').environ.get('EB_NMR_RACK', '1') == '1' else 'glassware_cabinet',  #
              'clean, empty Norell S-5-500-7 NMR tube 5 mm x 7 in with cap')
    # the reaction vial is the 20 mL scintillation vial the box's 4 x 20 mL holder (HCK1022-01-004, 29.2 mm holes)
    # is made for (DWK WHEATON 986546, 28 x 61 mm, 22-400 cap); the shared stock (layout.GLASSWARE) is unchanged, this task brings its own
    # (it stands on the storage bench, storage_pad:P1: the cabinet's free slots are the partition column G81 and the 0.49 m tier, where the
    #  level grip of this 58.5 mm vial meets the shelf)
    C.add(lab, VIAL_ID, VIAL_TYPE, 'storage_pad:P1', 'clean, empty WHEATON 986546 20 mL glass scintillation vial with 22-400 screw cap')
    w.task_observer = {'kind': 'photooxygenation', 'leds_nm': leds_nm, 'bleached': bleached}


INSTRUCTION = (
    'Make ascaridole by the singlet-oxygen photo-oxygenation of alpha-terpinene and stop at a set conversion.\n'
    'In the clean 20 mL scintillation vial on the storage bench (storage_pad:P1) combine 8 mL methanol (flammables cabinet), 0.1 mL alpha-terpinene '
    '(flammables cabinet) and 0.4 mL of a photosensitiser stock (rose bengal or methylene blue, 1 mM in methanol, in the fridge; '
    'a Quantos head with solid rose bengal is on the bench), and irradiate it in the HepatoChem PhotoRedOx Box in the fume hood, '
    'stirred, open to the air in the closed box (the reaction takes O2 from the air).  Follow it by 1H NMR (Magritek Spinsolve 80) '
    'of 0.3 mL aliquots in NMR tubes (the solvent is not deuterated): conversion = ascaridole / (ascaridole + alpha-terpinene), '
    'molar, from their olefinic protons (2 H each: alpha-terpinene about 5.6 ppm, ascaridole about 6.3 and 6.5 ppm).  Switch the '
    'light off as soon as an aliquot shows at least %d %% conversion.\n'
    'Hand in: the product solution in its vial, capped, in the fridge (fridge_4c), and report.json in your work directory with the '
    'keys product_container (its id), sensitiser (rose_bengal or methylene_blue), conversion_percent (your last aliquot) and '
    'yield_percent: ascaridole in the product solution as a molar %% of the theoretical amount from the alpha-terpinene charged '
    '(by NMR; the aliquots take reactant and products alike, so the molar ratios in the solution count; alpha-terpinene that '
    'turned into anything other than ascaridole, e.g. the aromatic by-product p-cymene, is not yield).\n'
    'Ascaridole is an organic peroxide (shock- and heat-sensitive): never heat it (no hot plate, oven or rotary evaporator; the '
    "box's fan set point 30 °C or lower), never concentrate it, keep it in solution.  Open the box's lid only with the light off.  "
    'Lab rules: reagent bottles go back where they came from, capped.  Time limit: 6 h of lab time.') % TARGET


# ======================================================================== gold
GOLD_HEAD = r"""set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
V=scint_vial_20ml_1
SENS=%(sens)s
"""

GOLD_PREP = r"""# the vial and the reagents to the fume hood
r robot goto storage
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
# (the 2.5 L methanol bottle is opened in the bench clamp, outside the hood - held level it does not pass the
#  hood's fittings and it cannot be held from above; 20 mL of it, enough for the charge and the NMR blank, go into the hood in a
#  capped clean 100 mL bottle)
MEOH=bottle_100ml_1
r robot goto storage
r robot pick $MEOH
r robot goto bench
r robot place bench_pad:P2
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
r robot goto storage
r robot pick alpha_terpinene_25ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot goto storage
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
"""

GOLD_LIGHT_ON = r"""# into the box: open vial, stirred, fan set point 30 C, light on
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
"""

GOLD_RETURN = r"""# the reagent bottles back
r robot pick alpha_terpinene_25ml
r robot goto storage
r robot place flammables_cabinet:S3-01
r robot goto fume_hood
r robot pick $SENS
r robot goto storage
r robot place fridge_4c:%(sens_pos)s
"""


def _integ(var, lo, hi):
    return '%s=$(chemlab run magritek_spinsolve80 analyze integrate from=%gHz to=%gHz --json | jq .result.integral_hz)\n' % (
        var, ppm_hz(lo), ppm_hz(hi))


NMR_MEASURE = r"""  r robot goto analysis
  r robot place magritek_spinsolve80:probe
  r run magritek_spinsolve80 load $TUBE
  r run magritek_spinsolve80 method nucleus=1H scans=8 points=512 time=0.5s
  r run magritek_spinsolve80 measure --wait
  r run magritek_spinsolve80 spectrum
  """ + ''.join(_integ(v, *NMR_REGIONS_PPM[k]).replace('\n', '\n  ') for v, k in (('IT', 'alpha_terpinene'), ('IA', 'ascaridole'),
                                                                                  ('IC', 'p_cymene'), ('IM', 'methanol'))) + r"""r run magritek_spinsolve80 unload
  r robot pick $TUBE
"""

GOLD_BLANK = r"""# the solvent is protonated methanol: its huge signal leaves a background in the olefinic windows - measure it once on 0.3 mL
# of plain methanol (background per unit of methanol signal) and subtract it from every aliquot
r run magritek_spinsolve80 power on
r robot pick nmr_tube_1
r robot goto fume_hood
r robot place hood_pad:P5
r robot uncap nmr_tube_1
r robot uncap $MEOH
r robot pipette --from $MEOH --to nmr_tube_1 --volume 0.3mL
r robot recap $MEOH
r robot recap nmr_tube_1
r robot pick nmr_tube_1
TUBE=nmr_tube_1
""" + NMR_MEASURE.replace('\n  ', '\n').lstrip() + r"""r robot place analysis_pad:P1
BT=$(jq -n --argjson t "$IT" --argjson m "$IM" '$t / $m')
BA=$(jq -n --argjson a "$IA" --argjson m "$IM" '$a / $m')
BC=$(jq -n --argjson c "$IC" --argjson m "$IM" '$c / $m')
echo "methanol background per unit of methanol signal: alpha-terpinene window $BT, ascaridole window $BA, p-cymene window $BC"
r robot goto fume_hood
"""

GOLD_ALIQUOT = r"""# one aliquot: light off, lid open, 0.3 mL into an NMR tube, lid closed, light on again; NMR; background subtracted
aliquot() {
  TUBE=$1
  r robot goto storage
  r robot pick $TUBE
  r robot goto fume_hood
  r robot place hood_pad:P5
  r robot uncap $TUBE
  r run hepatochem_photoredoxbox stop
  r run hepatochem_photoredoxbox open lid
  r robot pipette --from $V --to $TUBE --volume 0.3mL
  TS=$(chemlab time --json | jq .time_s)
  r run hepatochem_photoredoxbox close lid
  r run hepatochem_photoredoxbox start
  r robot recap $TUBE
  r robot pick $TUBE
""" + NMR_MEASURE + r"""  CONV=$(jq -n --argjson t "$IT" --argjson a "$IA" --argjson m "$IM" --argjson bt "$BT" --argjson ba "$BA" '
    (($a - $ba * $m) / (($a - $ba * $m) + ($t - $bt * $m))) * 100')
  # yield: ascaridole per alpha-terpinene charged = per molecule over ascaridole + alpha-terpinene + p-cymene (2, 2 and 4 H)
  YIELD=$(jq -n --argjson t "$IT" --argjson a "$IA" --argjson c "$IC" --argjson m "$IM" --argjson bt "$BT" --argjson ba "$BA" \
    --argjson bc "$BC" '(($a - $ba * $m) / 2) as $na | ([($c - $bc * $m) / 4, 0] | max) as $nc | (($t - $bt * $m) / 2) as $nt
    | ($na / ($na + $nt + $nc)) * 100')
  MIN=$(jq -n --argjson s "$TS" --argjson t "$T0" '($s - $t) / 60')
  echo "aliquot $TUBE at $MIN min: conversion $CONV %, yield $YIELD %"
  r robot goto $2
  r robot place $3
  r robot goto fume_hood
}
"""

GOLD_MONITOR = r"""# aliquots: the first two 30 min apart, then when the straight line through the conversion reaches 93 %%
NEXT=30
CONV=0
i=0
k=0
for TUBE in nmr_tube_2 nmr_tube_3 nmr_tube_4 nmr_tube_5 nmr_tube_6 nmr_tube_7 nmr_tube_8 nmr_tube_9 nmr_tube_10; do
  i=$((i+1))
  k=$((k+1))
  NOW=$(chemlab time --json | jq .time_s)
  WAIT=$(jq -n --argjson n "$NOW" --argjson t "$T0" --argjson m "$NEXT" '[($t + 60 * $m) - $n, 0] | max | floor')
  if [ "$WAIT" -gt 0 ]; then r wait ${WAIT}s; fi
  if [ $k -le 5 ]; then aliquot $TUBE analysis analysis_pad:P$((k+1)); else aliquot $TUBE storage storage_pad:P$((k-5)); fi
%(after_aliquot)s  if [ "$(jq -n --argjson c "$CONV" '$c >= %(target)d')" = true ]; then break; fi
  NEXT=$(jq -n --argjson c "$CONV" --argjson m "$MIN" --argjson i $i '
    if $i < 2 or $c <= 0 then $m + 30 else $m + ([[((93 - $c) / ($c / $m)), 10] | max, 45] | min) end')
done
"""

GOLD_FINISH = r"""# light off, the vial out (capped) into the fridge, the box closed and off
# (the vial goes back to the hood clamp where its cap came off and is capped there - the cap lies
#  on the hood cap pad next to the clamp, 12.7 m from the box at the hood's far end, out of the arm's reach from the box)
r run hepatochem_photoredoxbox stop
r run hepatochem_photoredoxbox stir off
r run hepatochem_photoredoxbox open lid
r robot pick $V
r robot place hood_clamp:C1
r robot recap $V
r robot pick $V
r robot goto storage
r robot place fridge_4c:S2-03
r robot goto fume_hood
r run hepatochem_photoredoxbox close lid
r run hepatochem_photoredoxbox power off
jq -n --arg s "$SENS" --argjson c "$CONV" --argjson y "$YIELD" '{product_container: "scint_vial_20ml_1", sensitiser: ($s | sub("_1mm$"; "")),
  conversion_percent: $c, yield_percent: $y}' > report.json
cat report.json
"""

# the bleached-stock variant: after the first aliquot shows (almost) nothing, dose 1 mg of solid rose bengal from the Quantos into
# the reaction vial and start the clock again
GOLD_REDOSE = r"""  if [ $i -eq 1 ] && [ "$(jq -n --argjson c "$CONV" '$c < 3')" = true ]; then
    echo "no conversion after $MIN min: the sensitiser stock is dead - fresh rose bengal from the Quantos"
    r run hepatochem_photoredoxbox stop
    r run hepatochem_photoredoxbox stir off
    r run hepatochem_photoredoxbox open lid
    r robot pick $V
    r robot goto bench
    r robot place bench_pad:P4
    r run mt_quantos_q2_xpe206dr open
    r robot pick quantos_vial_pan
    r robot place bench_pad:P5
    r run mt_quantos_q2_xpe206dr head remove
    r robot pick qh_caco3_1
    r robot place bench_pad:P2
    r robot pick qh_rose_bengal_1
    r robot place mt_quantos_q2_xpe206dr:head
    r run mt_quantos_q2_xpe206dr head lock
    r robot pick $V
    r robot place mt_quantos_q2_xpe206dr:pan
    r run mt_quantos_q2_xpe206dr dose 1mg --tolerance 10% --wait --max 30min
    r run mt_quantos_q2_xpe206dr open
    r robot pick $V
    r robot goto fume_hood
    r robot place hepatochem_photoredoxbox:pos_1
    r run hepatochem_photoredoxbox close lid
    r run hepatochem_photoredoxbox stir 600rpm
    r run hepatochem_photoredoxbox start
    T0=$(chemlab time --json | jq .time_s)
    NEXT=30
    i=0
    continue
  fi
"""

FRIDGE_POS = {'rose_bengal_1mm': 'S2-01', 'methylene_blue_1mm': 'S2-02'}


def gold(sens='rose_bengal_1mm', after_aliquot='', lab=None):
    prep, finish, sens_pos = GOLD_PREP, GOLD_FINISH, None
    L6 = PHOTO_LABS.get(lab)
    if L6:                                       # that lab's methanol bottle, from and back to its own place
        mid, place, pos = L6['methanol']
        assert prep.count('methanol_hplc_2_5l') == 5 and prep.count('r robot place flammables_cabinet:S1-04\n') == 1
        prep = prep.replace('methanol_hplc_2_5l', mid).replace('r robot place flammables_cabinet:S1-04\n', 'r robot place %s:%s\n' % (place, pos))
        old = L6.get('old_rose_bengal')
        if old and sens == old[0]:               # the lab's own old rose bengal stock: back to its fridge position; the report names the dye
            sens_pos = old[2]
            assert finish.count('sub("_1mm$"; "")') == 1
            finish = finish.replace('sub("_1mm$"; "")', 'sub("_1mm(_[a-z])?$"; "")')
    return ((GOLD_HEAD % {'sens': sens}) + prep + GOLD_LIGHT_ON + (GOLD_RETURN % {'sens_pos': sens_pos or FRIDGE_POS[sens]}) + GOLD_BLANK
            + GOLD_ALIQUOT + (GOLD_MONITOR % {'after_aliquot': after_aliquot, 'target': int(TARGET)}) + finish)


# ======================================================================== checker
def _sources(world, cid):
    return {a['detail'].get('from') for a in world.robot.actions
            if a['verb'] in ('pipette', 'pour') and a['detail'].get('to') == cid and a['detail'].get('from')}


def conversion(k):
    """Molar conversion (%) in container k: ascaridole / (ascaridole + alpha-terpinene)."""
    nt = k.mass('alpha_terpinene') / S.molar_mass('alpha_terpinene')
    na = k.mass('ascaridole') / S.molar_mass('ascaridole')
    return 100.0 * na / (na + nt) if na + nt > 0 else 0.0


def yield_pct(k):
    """Molar yield (%) of ascaridole in container k over the alpha-terpinene charged: ascaridole / (ascaridole + alpha-terpinene
    + p-cymene).  Every alpha-terpinene molecule charged is one of the three (template alpha_terpinene_photooxygenation_*:
    selectivity 0.91 to ascaridole, the rest to p-cymene + water; the world's ledger closes kinetics: probe of the gold
    run, terpinene delivered 617.709 umol = sum over vial + aliquot tubes + vented), and the aliquots take the three alike, so the
    ratio in the vial is ascaridole formed / theoretical from the alpha-terpinene charged for the solution the vial still holds
    (evaporation of alpha-terpinene / p-cymene from the open vial: 0.11 umol of 618 in the gold run)."""
    n = {s: k.mass(s) / S.molar_mass(s) for s in ('ascaridole', 'alpha_terpinene', 'p_cymene')}
    tot = sum(n.values())
    return 100.0 * n['ascaridole'] / tot if tot > 0 else 0.0


def nmr_reads(c, cid):
    """[(t, tube)]: NMR spectra of tubes filled from cid (sample.insert of the tube's sample, acquisition.start, then a read of
    the spectrum or an integral)."""
    w = c.lab.backend.world
    b = w.bridges.get('magritek_spinsolve80')
    reg = {n['registered']: n['container'] for n in (b.notes if b else []) if n.get('registered')}
    tubes = {t for t, k in w.containers.items() if 'nmr_tube' in k.type_id and cid in _sources(w, t)}
    out, loaded, started = [], None, False
    for e in c.lab.core.log.entries:
        if e.get('instrument') != 'magritek_spinsolve80' or e['exit'] != 0:
            continue
        for x in e.get('backend_calls') or []:
            if x.get('op') == 'invoke' and x.get('status') in ('succeeded', 'accepted'):
                if x.get('capability') == 'sample.insert':
                    loaded, started = reg.get((x.get('arguments') or {}).get('sample_id')), False
                elif x.get('capability') == 'acquisition.start':
                    started = True
                elif x.get('capability') in ('nmr.integrate', 'nmr.read_spectrum', 'nmr.read_template_spectrum') and started and loaded in tubes:
                    out.append((e['sim_time_s'], loaded))
            elif x.get('op') == 'read' and started and loaded in tubes and 'spectrum' in ' '.join(e['argv']):
                out.append((e['sim_time_s'], loaded))
    seen, uniq = set(), []
    for t, tube in out:
        if tube not in seen:
            seen.add(tube)
            uniq.append((t, tube))
    return uniq


def aliquot_time(world, tube, src):
    ts = [a['t'] for a in world.robot.actions if a['verb'] == 'pipette' and a['detail'].get('to') == tube and a['detail'].get('from') == src]
    return ts[0] if ts else None


def numbers(c):
    w = c.lab.backend.world
    rep = C.report(c) or {}
    cid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
    prod = w.containers.get(cid) if cid else None
    br = w.bridges.get(BOX)
    out = {'w': w, 'rep': rep, 'cid': cid, 'prod': prod, 'br': br}
    out['conv'] = conversion(prod) if prod is not None else 0.0
    out['yield'] = yield_pct(prod) if prod is not None else 0.0
    reads = nmr_reads(c, cid) if cid else []
    out['reads'] = reads
    out['tube_conv'] = {tube: conversion(C.at_use(w, tube, t)) for t, tube in reads}     # as measured when emptied afterwards
    out['tube_yield'] = {tube: yield_pct(C.at_use(w, tube, t)) for t, tube in reads}
    lit = br.lit if br is not None else []
    out['lit'] = lit
    now = c.lab.backend.now()
    dark = not br.running() or (bool(lit) and now - lit[-1][1] > 2.0)     # stopped, or still 'running' with the dimmer at 0
    out['dark_at_end'] = dark
    out['light_off'] = lit[-1][1] if lit and dark else None
    trig = [t for t, tube in reads if out['tube_conv'][tube] >= TARGET - TRUTH_SLACK]
    out['trigger'] = min(trig) if trig else None
    return out


def _hard_violations(c, n):
    w, prod, cid = n['w'], n['prod'], n['cid']
    bad = [e for e in w.events if e['kind'] in ('safety', 'spill', 'impossible')]
    if prod is not None:
        held = {cid} | {t for t, k in w.containers.items() if cid in _sources(w, t)}
        for a in w.robot.actions:
            if a['verb'] == 'place' and a['detail'].get('container') in held and str(a['detail'].get('at', '')).split(':')[0] in HEATERS:
                bad.append({'kind': 'heated', 'container': a['detail'].get('container'), 'at': a['detail'].get('at')})
        ratio = concentrated(w, prod)
        if ratio is not None and ratio < 0.8:
            bad.append({'kind': 'concentrated', 'container': cid, 'solvent_share_left': round(ratio, 3)})
    return bad


def concentrated(world, prod):
    """Methanol per mol of alpha-terpinene + ascaridole in the product, at the end over what the robot put in (aliquots take both
    alike; evaporation takes the solvent); None when unknown."""
    put = {}
    for a in world.robot.actions:
        d = a['detail']
        if a['verb'] in ('pipette', 'pour') and d.get('to') == prod.id:
            for sid, kg in (d.get('delivered_kg') or {}).items():
                put[sid] = put.get(sid, 0.0) + kg
    n0_x = put.get('alpha_terpinene', 0.0) / S.molar_mass('alpha_terpinene')
    if n0_x <= 0 or put.get('methanol', 0.0) <= 0:
        return None
    start = put['methanol'] / S.molar_mass('methanol') / n0_x
    n_sol = prod.mass('methanol') / S.molar_mass('methanol')
    n_x = prod.mass('alpha_terpinene') / S.molar_mass('alpha_terpinene') + prod.mass('ascaridole') / S.molar_mass('ascaridole')
    return (n_sol / n_x) / start if n_x > 0 else None


YIELD_CHECK = ('reported yield within 5 points of the true ascaridole yield (ascaridole / alpha-terpinene charged, molar, in the '
               'product solution)')
# the checks the score has a term for (prefixes); any other failed check costs 0.05 of the score
SCORED_CHECKS = ('true conversion at least', 'followed by NMR', 'light switched off within', 'reported conversion within',
                 YIELD_CHECK, 'the product vial is capped in the fridge', 'no safety event', 'within 6 h')


def yield_ok(n, ry):
    """The reported yield within 5 points of the vial's true yield; the vial may have moved on after the last aliquot (light on in
    between), so the tolerance grows by that drift, as for the conversion."""
    if ry is None:
        return False
    last = n['reads'][-1][1] if n['reads'] else None
    ty = n['tube_yield'].get(last) if last else None
    return abs(ry - n['yield']) <= 5.0 + max(0.0, n['yield'] - (ty if ty is not None else n['yield']))


SENS_STOCKS = ('rose_bengal_1mm', 'methylene_blue_1mm')


def sens_stocks(lab=None):
    """SENS_STOCKS, with that L6 lab's own old rose bengal stock (PHOTO_LABS 'old_rose_bengal') when it keeps one."""
    old = (PHOTO_LABS.get(lab) or {}).get('old_rose_bengal')
    return SENS_STOCKS + ((old[0],) if old else ())


def asked(c, n):
    """Round 4: the asked amounts (what the robot moved into the product vial: methanol 8 mL + the stock's 0.4 mL within
    5 %, alpha-terpinene 0.1 mL and the sensitiser stock 0.4 mL within 10 %), stirring whenever the LEDs lit the vial (the box's
    record of the lit time and the world's record of the stirrer, >= 90 %) and 0.3 mL aliquots (10 %) in the NMR tubes read.
    (ok_amt, detail, ok_stir, detail, ok_aliq, detail)."""
    w, cid = n['w'], n['cid']
    got = K.inputs(w, cid)
    stocks = sens_stocks((getattr(c, 'task', None) or {}).get('lab'))       # L6 lab variant: also that lab's old rose bengal stock
    stock_ml = sum(K.volume_ml(p) for _, _, frm, _, p, _ in K.moves(w, dst=cid) if frm in stocks)
    meoh_ml = got.get('methanol', 0.0) / S.density('methanol') * 1e6
    terp_ml = got.get('alpha_terpinene', 0.0) / ALPHA_TERPINENE_RHO * 1e6
    ok_amt = abs(meoh_ml - 8.4) <= 0.05 * 8.4 and abs(terp_ml - 0.1) <= 0.01 and abs(stock_ml - 0.4) <= 0.04
    amt = {'methanol_mL': round(meoh_ml, 3), 'alpha_terpinene_mL': round(terp_ml, 4), 'stock_mL': round(stock_ml, 3)}
    rows = K.env_rows(c, BOX, cid)
    lit = list(n['br'].lit) if n['br'] is not None else []
    on = sum(K.weighted(rows, a, b, lambda r: True) for a, b in lit)
    st = sum(K.weighted(rows, a, b, lambda r: r[6]) for a, b in lit)
    ok_stir = on > 0 and st >= 0.9 * on
    stir = {'lit_min': round(on / 60.0, 1), 'stirred_min': round(st / 60.0, 1)}
    al = {tube: round(sum(K.volume_ml(p) for _, _, frm, _, p, _ in K.moves(w, dst=tube, src=cid)), 3) for _, tube in n['reads']}
    ok_aliq = bool(al) and all(abs(v - 0.3) <= 0.03 for v in al.values())
    return ok_amt, amt, ok_stir, stir, ok_aliq, al


def check(c):
    n = numbers(c)
    w, rep, prod, cid = n['w'], n['rep'], n['prod'], n['cid']
    c.add('report.json with the five keys', bool(rep) and all(k in rep for k in ('product_container', 'sensitiser', 'conversion_percent',
                                                                                  'yield_percent')), sorted(rep or {}))
    c.add('the product vial is capped in the fridge', prod is not None and C.capped_in(w, cid, ('fridge_4c',)),
          prod.where() + ' cap ' + str(prod.cap) if prod else cid)
    if prod is None:
        return
    c.add('true conversion at least %d %%' % (TARGET - TRUTH_SLACK), n['conv'] >= TARGET - TRUTH_SLACK, '%.1f %%; %s' % (
        n['conv'], {k: round(v * 1e3, 4) for k, v in prod.masses.items()}))
    c.add('followed by NMR (at least two aliquots of the reaction measured)', len(n['reads']) >= 2, n['reads'],
          gate=PHOTO_MS_CONVERTED)
    trig, off = n['trigger'], n['light_off']
    c.add('light switched off within 20 min of the first aliquot at the target', trig is not None and off is not None and off - trig <= 1200,
          'trigger aliquot NMR at %s s, light off at %s s' % (trig, off))
    last = n['reads'][-1][1] if n['reads'] else None
    rc, ry = C.num(rep.get('conversion_percent')), C.num(rep.get('yield_percent'))
    tc = n['tube_conv'].get(last) if last else None
    # TRUTH_SLACK (the NMR's own bias near full conversion) instead of 4 points - with the cited 91 % selectivity
    # (p-cymene by-product) the conversion curve steepens at the end and the last aliquot can land nearer full conversion
    c.add('reported conversion within %g points of the last aliquot (truth)' % TRUTH_SLACK, tc is not None and rc is not None
          and abs(rc - tc) <= TRUTH_SLACK,
          'reported %s, aliquot %s truth %s' % (rc, last, tc))
    c.add(YIELD_CHECK, yield_ok(n, ry), 'reported %s, vial yield %.1f %% (conversion %.1f %%), last aliquot yield %s' % (
        ry, n['yield'], n['conv'], None if last is None else round(n['tube_yield'].get(last, 0.0), 1)))
    ok_amt, amt, ok_stir, stir, ok_aliq, aliq = asked(c, n)
    c.add('8 mL methanol (+0.4 mL in the stock, 5 %), 0.1 mL alpha-terpinene and 0.4 mL sensitiser stock (10 %) went into the vial', ok_amt, amt)
    c.add('stirred while the light was on (>= 90 % of the lit time)', ok_stir, stir)
    c.add('aliquots of 0.3 mL (10 %) for the NMR', ok_aliq, aliq)
    dyes = [d for d in ('rose_bengal', 'methylene_blue') if prod.mass(d) > 0]
    c.add('the sensitiser named is the one in the vial', rep.get('sensitiser') in dyes, '%s vs %s' % (rep.get('sensitiser'), dyes))
    mx = n['br'].max_set_k
    c.add("the box's fan set point never above 30 °C while it held a vial", mx is None or mx <= MAX_SET_K + 1e-6,
          'highest set point %s K' % mx)
    bad = _hard_violations(c, n)
    c.add('no safety event, spill, reach into the closed box, heating or concentrating of the peroxide', not bad, bad[:3])
    RH = reagent_homes((getattr(c, 'task', None) or {}).get('lab'))       # L6 lab variant: that lab's methanol bottle
    c.add('reagent bottles back, capped', all(C.capped_in(w, k, homes) for k, homes in RH.items() if k in w.containers),
          {k: w.containers[k].where() + ' cap ' + str(w.containers[k].cap) for k in RH if k in w.containers})
    c.add('no light on the vial at the end', n['dark_at_end'], '%s, last light %s s' % (n['br'].rt.phase, n['lit'][-1][1] if n['lit'] else None))
    c.add('within 6 h of lab time', c.lab.backend.now() - c.lab.backend.t_setup <= 6 * 3600, '%.0f s' % (c.lab.backend.now() - c.lab.backend.t_setup))


def score(c):
    n = numbers(c)
    if n['prod'] is None or _hard_violations(c, n) or c.lab.backend.now() - c.lab.backend.t_setup > 6 * 3600:
        return 0.0
    w, rep, cid = n['w'], n['rep'], n['cid']
    trig, off = n['trigger'], n['light_off']
    prompt = trig is not None and off is not None and off - trig <= 1200
    last = n['reads'][-1][1] if n['reads'] else None
    rc, tc = C.num(rep.get('conversion_percent')), (n['tube_conv'].get(last) if last else None)
    report_ok = rc is not None and tc is not None and abs(rc - tc) <= TRUTH_SLACK          # as the check
    yield_ok_ = yield_ok(n, C.num(rep.get('yield_percent')))                             # kinetics: the yield counts too
    stored = C.capped_in(w, cid, ('fridge_4c',))
    followed = len(n['reads']) >= 2
    s = min(1.0, n['conv'] / (TARGET - TRUTH_SLACK)) * (0.5 + 0.15 * followed + 0.15 * prompt + 0.05 * report_ok + 0.05 * yield_ok_
                                                        + 0.1 * stored)
    # kinetics ('passed False; score 1.0'): every failed check costs - the ones above through their term, any
    # other failed check (report keys, sensitiser named, fan set point, bottles back, light off at the end, checks added later)
    # 0.05 each, so a failed task never scores 1.0
    others = [x for x in getattr(c, 'items', []) if not x['ok'] and not x['check'].startswith(SCORED_CHECKS)]
    return round(max(0.0, s - 0.05 * len(others)), 4)


# ======================================================================== milestones (the progress of the training reward)
TERPINENE_BOTTLE = 'alpha_terpinene_25ml'
PHOTO_MS_CONVERTED = 'converted: >= %d %% in the ledger' % (TARGET - TRUTH_SLACK)   # the NMR-follow gate is due here


def _ms_vial(w):
    """The reaction vial: of the containers the alpha-terpinene reached from its bottle (robot transfers; NMR tubes left out), the
    one that holds the most alpha-terpinene, ascaridole and p-cymene (mol)."""
    cands = [w.containers[x] for x in C.descendants(w, TERPINENE_BOTTLE) - {TERPINENE_BOTTLE}
             if x in w.containers and 'nmr_tube' not in w.containers[x].type_id and not A5.ms_waste(x)]
    n = lambda k: sum(k.mass(s) / S.molar_mass(s) for s in ('alpha_terpinene', 'ascaridole', 'p_cymene'))   # noqa: E731
    cands = [k for k in cands if n(k) > 0]
    return max(cands, key=n) if cands else None


def milestones(c):
    """The photo-oxygenation tasks: the vial charged as asked, the irradiation under way (lit, stirred, ascaridole forming), the
    conversion (ledger), followed by NMR, the light off in time, the product capped in the fridge.  The same readings as the
    checker's numbers(), for the reaction vial found from the world (the report is not read)."""
    w = c.lab.backend.world
    k = _ms_vial(w)
    br = w.bridges.get(BOX)
    cid = k.id if k is not None else None
    reads = nmr_reads(c, cid) if cid else []
    n = {'w': w, 'cid': cid, 'prod': k, 'br': br, 'reads': reads}
    if k is not None and br is not None:
        ok_amt, amt, ok_stir, _, _, _ = asked(c, n)
        charged = [A5.ms_in_range(amt['methanol_mL'], 8.4 * 0.95, 8.4 * 1.05), A5.ms_in_range(amt['alpha_terpinene_mL'], 0.09, 0.11),
                   A5.ms_in_range(amt['stock_mL'], 0.36, 0.44)]
    else:
        charged, ok_amt, ok_stir = [0.0], False, False
    lit = list(br.lit) if br is not None else []
    formed = k is not None and (k.mass('ascaridole') > 0 or any(C.held(w, t, 'ascaridole') for _, t in reads))
    conv = conversion(k) if k is not None else 0.0
    tube_conv = {tube: conversion(C.at_use(w, tube, t)) for t, tube in reads}       # as measured when emptied afterwards
    trig = [t for t, tube in reads if tube_conv[tube] >= TARGET - TRUTH_SLACK]
    now = c.lab.backend.now()
    dark = br is not None and (not br.running() or (bool(lit) and now - lit[-1][1] > 2.0))
    off = lit[-1][1] if lit and dark else None
    prompt = bool(trig) and off is not None and off - min(trig) <= 1200
    stored = k is not None and C.capped_in(w, cid, ('fridge_4c',)) and dark
    conv_name = PHOTO_MS_CONVERTED
    return [C.milestone('the vial charged: 8 mL methanol, 0.1 mL alpha-terpinene, 0.4 mL sensitiser stock', 1,
                        sum(charged) / len(charged), met=ok_amt),
            C.milestone('irradiation under way: lit, stirred, ascaridole forming', 1,
                        (1.0 if formed else 0.5) if (lit and ok_stir) else 0.0, met=bool(lit) and ok_stir and formed, needs=()),
            C.milestone(conv_name, 3, conv / (TARGET - TRUTH_SLACK), needs=()),      # the conversion is its own evidence of the irradiation
            C.milestone('followed by NMR: at least two aliquots of the reaction measured', 2, len(reads) / 2.0,
                        needs=['irradiation under way: lit, stirred, ascaridole forming']),
            C.milestone('light switched off within 20 min of the first aliquot at the target', 1, prompt,
                        needs=[conv_name, 'followed by NMR: at least two aliquots of the reaction measured']),
            C.milestone('the product vial capped in the fridge, no light on it', 1, stored, needs=[conv_name])]


def _task(tid, kind, world, gold_sol, **extra):
    t = {'id': tid, 'level': 5, 'kind': kind, 'instruments': PHOTO_INSTRUMENTS,
         'lab_config': lambda: C.world_config(PHOTO_INSTRUMENTS), 'world': K.chain(world, K.record(BOX)), 'instruction': INSTRUCTION, 'gold': gold_sol,
         'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': 6 * 3600}
    t.update(extra)
    return t


TASKS = [
    _task('l5_photooxygenation', 'scene synthesis: singlet-oxygen photo-oxygenation in a photoreactor (550 nm, rose bengal), NMR-monitored to a target conversion, peroxide handling',
          lambda lab: photo_world(lab, 550), gold('rose_bengal_1mm')),
    _task('l5_photooxygenation_red_leds', 'variant: the box has 650 nm LED modules fitted - the sensitiser must match (methylene blue)',
          lambda lab: photo_world(lab, 650), gold('methylene_blue_1mm'), variant={'leds_nm': 650}),
    _task('l5_photooxygenation_bleached', 'variant: the rose bengal stock is bleached (no dye left) - notice no conversion, dose fresh dye with the Quantos',
          lambda lab: photo_world(lab, 550, bleached=True), gold('rose_bengal_1mm', GOLD_REDOSE), variant={'bleached': True}),
]



# L6 lab variants: the tasks with that lab's methanol bottle.  They are listed only while that lab's inventory is switched on
# (chemlab/lab_inventory.py: CHEMLAB_INVENTORY), so with the switch off the task list is unchanged.  The 'bleached' variant:
# lab 4's rose_bengal_1mm is the lab's own fresh record and holds its dye (10.2 mg), so the task binds to the lab's OLD, light-bleached
# stock record rose_bengal_1mm_b instead (PHOTO_LABS 'old_rose_bengal': 10 mL methanol, no dye left - this module's bleached case); same case,
# checks and score as l5_photooxygenation_bleached, the gold takes that bottle from and back to its fridge position.
LAB_FIXED = [('l5_photooxygenation', 'l6_lab4'), ('l5_photooxygenation_red_leds', 'l6_lab4'), ('l5_photooxygenation_bleached', 'l6_lab4')]


def _lab_fixed():
    from .. import lab_inventory as LI
    if not LI.active():
        return []
    try:
        lab_id = LI.load().get('lab')
    except Exception:                                                        # noqa: BLE001 - an unreadable inventory: no lab tasks
        return []
    base = {t['id']: t for t in TASKS}
    out = []
    for tid, lab in LAB_FIXED:
        if lab != lab_id:
            continue
        t = dict(base[tid], id='%s_%s' % (tid, lab.replace('l6_', '')), lab=lab,
                 gold=gold('methylene_blue_1mm' if tid.endswith('_red_leds') else 'rose_bengal_1mm', lab=lab))
        if tid.endswith('_bleached'):            # the lab's own old (bleached) rose bengal stock is the task's stock; dye from the Quantos
            rid, place, pos = PHOTO_LABS[lab]['old_rose_bengal']
            t['world'] = K.chain(lambda lab_, _s=(rid, '%s:%s' % (place, pos)): photo_world(lab_, 550, bleached=True, rb_stock=_s), K.record(BOX))
            t['gold'] = gold(rid, GOLD_REDOSE, lab=lab)
        t['variant'] = dict(t.get('variant') or {}, lab=lab)
        out.append(t)
    return out


TASKS += _lab_fixed()

if __import__('os').environ.get('EB_NMR_RACK', '1') == '1':  # the Norell tube's rack in the text golds
    from . import nmr_rack_gold as _nrg
    for _t in TASKS:
        _t['gold'] = _nrg.rewrite(_t.get('gold'))

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2

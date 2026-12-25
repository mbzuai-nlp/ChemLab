"""Electrodes and electrolysis vials for the electrochemistry instruments (2026-10-28).

The chemlab material world (chemlab/chemlab/world/echem.py, bridges_echem.py) treats an electrode as an object the robot moves
(catalog family 'electrode': it is not a vessel, robot.PARTS_FAMILIES) and reads its electrochemical data from the "electrode" entry
of each type below (role, material, geometric area, the reference electrode's potential and fill).

* labware.chi_chi104_gc_disk_3mm - CH Instruments CHI104 "3 mm diameter Glassy Carbon Working Electrode" (CHI accessories page;
  CHI brochure accessories table p.40 of the local copy).  The 3 mm disk (area pi (1.5 mm)^2 = 7.07 mm^2) is documented; the body
  (6.0 mm across, 75 mm long, a 2 mm contact pin) is not published: stated assumption.
  UPDATE 2026-11-13 (new-208): the CH Instruments brochure p.41 gives the drawings of both electrodes (source chi_brochure_p41):
  CHI101-104 = 6.35 mm black Kel-F x 55 mm + 1.6 mm brass x 25 mm (80 mm); CHI115 = 0.5 mm Pt wire x 32 mm + 6.35 mm Teflon x 25 mm +
  1.3 mm pin x 8 mm (65 mm).  The 6.0 x 75 mm / 115 mm assumptions below are replaced by these; what the drawing does not state
  (disk thickness, densities) stays a labelled assumption (source chi104_chi115_unstated_assumption).
* labware.chi_chi115_pt_wire_counter - CHI115 "Platinum Wire Counter Electrode" (same sources).  Wire and holder sizes are not
  published: assumption (Pt wire 0.5 mm x 50 mm below a 6.0 mm x 65 mm glass holder; wire area ~0.79 cm^2, about 11 x the CHI104 disk:
  the counter electrode is larger than the working electrode, as it should be).
* labware.chi_chi150_sce - CHI150 Saturated Calomel Electrode: CHI document "CHI150 Saturated Calomel Electrode (SCE)"
  (https://www.chinstruments.com/accessory_pdf/CHI150.pdf, one page): Hg2Cl2 + 2e = 2Hg + 2Cl-, E = 0.241 V vs NHE at 25 C, saturated
  KCl with KCl crystals, ceramic liquid junction; body 9.0 mm x 37 mm (Hg/Hg2Cl2 chamber, filling port) on a 5.3 mm x 50 mm tube.
  These dimensions are the drawing's; the contact pin (2 mm x 6 mm) is an assumption.
* labware.pine_afe6r1pt_gc_rrde - Pine Research ChangeDisk RRDE tip AFE6R1PT (PTFE shroud, platinum ring, accepts 5 mm OD disks)
  with the glassy-carbon disk insert AFE5T050GC: WaveVortex 10 user guide DRU10158 rev 002 (Dec 2017) section 5.5 p.53 and 5.10
  (disk OD 5.0 mm, ring ID 6.5 mm, ring OD 7.5 mm, shroud OD 15.0 mm, theoretical collection efficiency 25 %, at most 3000 rpm,
  10-30 C; 5 mm OD x 4 mm thick disk inserts), p.32 (tips are at least 25 mm long; immerse 5-10 mm).  Tip length 30 mm: assumption.
* labware.ika_electrasyn_electrode_graphite - IKA "Electrode graphite (12 pcs.)" 0040002858 for ElectraSyn 2.0 (brochure 2021
  'Accessories' p.15).  Plate size not published: assumption 52.5 x 8.0 x 2.0 mm.  The ElectraSyn lid holds two of them about 3 mm
  apart (core-facility guide of Vilnius University GMC: 'inter-electrode gap ... ~3 mm', fetched 2026-10-28).
* labware.ika_electrasyn_vial_10ml - IKA "Glass vial complete 10 ml" 0040003170 ('Glass vial 10 ml incl. lid, glass and magnetic
  bar', brochure p.14); stir bar 10 mm (technical data 'Stirring bar length 10 mm').  The lid of the set is the ElectraSyn's electrode
  lid, which the world models as part of the instrument's electrode cap (cap.set_lift), so the vial here is the open glass vessel.
  Outer size not published: assumption 21 mm x 60 mm, 1.2 mm wall, flat 1.5 mm bottom (brim ~16 mL for the nominal 10 mL).

Manufacturer documents read on this machine are cited by page and not copied.  No Isaac / USD conversion here.

Register: "echem_ware" in build_labware.registries() (one small edit).
"""
from __future__ import annotations

import math

import trimesh

from glassware import BORO, FINGER_PAD_HALF_M, GLASS_CLEAR
from labware_kit import (FRANKA_MAX_GRASP_M, HAND_ABOVE_TCP_M, LabwareAsset, Link, Prim, fill_height, frame, inner_volume_below, transform_prim,
                         profile_volume, revolve, ring_boxes, top_down_frames)
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-28"
PEEK = 1300.0                       # PEEK (typical 1.30-1.32 g/cm3), electrode bodies (assumption)
PTFE = 2200.0                       # PTFE (typical 2.1-2.2 g/cm3)
PCTFE = 2130.0                      # PCTFE / Kel-F (typical 2.10-2.17 g/cm3), CHI104 body (material: brochure p.41; density value: assumption)
GLASSY_CARBON = 1500.0              # glassy carbon (typical 1.4-1.5 g/cm3)
GRAPHITE = 1800.0                   # isostatic graphite (typical 1.7-1.85 g/cm3)
PLATINUM = 21450.0                  # platinum (CRC Handbook, density of the elements, 21.45 g/cm3)
BRASS = 8500.0                      # contact pins (assumption)
MERCURY_CALOMEL_FILL = 2500.0       # mean density of the SCE's Hg / Hg2Cl2 / sat. KCl filling (assumption, only the mass uses it)
BODY_DARK = (0.12, 0.12, 0.13, 1.0)
PEEK_TAN = (0.80, 0.72, 0.56, 1.0)
PTFE_WHITE = (0.95, 0.95, 0.94, 1.0)
PT_GREY = (0.80, 0.80, 0.78, 1.0)
GC_BLACK = (0.05, 0.05, 0.06, 1.0)
PIN_GOLD = (0.82, 0.68, 0.30, 1.0)
GRAPHITE_GREY = (0.25, 0.25, 0.27, 1.0)

CHI_ACCESSORIES = "https://www.chinstruments.com/accessories.shtml"
CHI_BROCHURE = "Chemistry-Sim/references/manuals/ch_chi440c/datasheet__chi_brochure.pdf (local copy, accessories table)"
PINE_GUIDE = "Chemistry-Sim/references/manuals/pine_wavevortex10/operating_manual__wavevortex10_user_guide.pdf (DRU10158 rev 002, Dec 2017)"
IKA_BROCHURE = "Chemistry-Sim/references/manuals/ika_electrasyn2/datasheet__electrasyn2_brochure.pdf (IKA 202101 brochure ElectraSyn 2.0)"

LOCAL = {
    "chi_accessories": {
        "kind": "manufacturer",
        "reference": "CH Instruments, Accessories page (%s, %s); same part list in the CHI brochure 'Accessories' table (%s)"
                     % (CHI_ACCESSORIES, ACCESS, CHI_BROCHURE),
        "locator": "CHI104 '3 mm diameter Glassy Carbon Working Electrode'; CHI115 'Platinum Wire Counter Electrode'; CHI150 'Calomel Reference "
                   "Electrode' (PDF); CHI220 Simple Cell Stand 'made of stainless steel and Teflon', 'Four glass cells are included'; CHI120 "
                   "electrode polishing kit (alumina 1.0 / 0.3 / 0.05 um)",
        "note": "Identity and part numbers of the CH Instruments electrodes; only the CHI104 disk diameter is given.",
        "licence": "facts"},
    "chi150_sheet": {
        "kind": "manufacturer",
        "reference": "CH Instruments, 'CHI150 Saturated Calomel Electrode (SCE)' (https://www.chinstruments.com/accessory_pdf/CHI150.pdf, one page, %s)" % ACCESS,
        "locator": "'Hg2Cl2 + 2e = 2Hg + 2Cl-', 'Eo = 0.241V vs NHE at 25oC for saturated calomel electrode (SCE)'; drawing: upper body phi 9.0 mm x "
                   "L 37 mm (Hg, Hg2Cl2, solution filling port), lower tube phi 5.3 mm x L 50 mm, saturated KCl solution with KCl crystal, ceramic liquid "
                   "junction, cap; notes 1-4 (remove the cap before first use, keep the liquid level, store in saturated KCl)",
        "note": "Potential, fill and body dimensions of the SCE.",
        "licence": "facts"},
    "chi_electrode_geometry_assumption": {
        "kind": "assumption",
        "reference": "body sizes of the CHI104 and CHI115 electrodes and of the contact pins (not published by CH Instruments)",
        "locator": "CHI104: 6.0 mm body x 75 mm, 2 mm x 6 mm pin; CHI115: 6.0 mm glass holder x 65 mm with 0.5 mm Pt wire x 50 mm below; CHI150 pin "
                   "2 mm x 6 mm",
        "note": "Only grasping, the drawer slot and the empty mass depend on them; the electrochemistry uses the documented disk diameter.",
        "licence": "n/a"},
    "chi_brochure_p41": {
        "kind": "manufacturer",
        "reference": "CH Instruments brochure, p.41 'Accessories and Instrument Chassis', dimensioned drawings (Chemistry-Sim/references/manuals/"
                     "ch_chi440c/datasheet__chi_brochure.pdf, local copy; read 2026-11-13)",
        "locator": "drawing 'CHI101/102/103/104 Working Electrodes': 'Metal Disk', 'phi 6.35 mm Black Kel-F' 55mm, 'phi 1.6mm Brass' 25mm; drawing "
                   "'CHI115 Pt Wire Counter Electrode': 'phi 0.5mm Pt Wire' 32mm, 'phi 6.35mm Teflon' 25mm, 'phi 1.3mm' [pin] 8mm; drawing 'CHI220 Cell "
                   "Stand': cap holes phi 6.35mm / 5.8mm / 6.35mm and two phi 2mm, 'phi 30mm Teflon Cap', 'phi 25mm x 40mm Glass Cell'",
        "note": "Lengths, diameters and materials of the CHI104 and CHI115 electrodes (replaces the 75 mm / 115 mm x 6.0 mm assumptions, "
                "2026-11-13); a 6.35 mm body sits in a 6.35 mm hole of the CHI220 cap.",
        "licence": "facts (page cited; the brochure is not redistributed)"},
    "chi104_chi115_unstated_assumption": {
        "kind": "assumption",
        "reference": "what the brochure drawings of the CHI104 / CHI115 electrodes (p.41) do not state",
        "locator": "CHI104: thickness of the glassy-carbon disk insert 0.4 mm (its 3 mm diameter is documented), PCTFE (Kel-F) density 2130 kg/m3, "
                   "brass 8500 kg/m3, the brass rod solid and coaxial; CHI115: PTFE 2200 kg/m3, the body a solid Teflon rod, the pin brass, the "
                   "wire straight and coaxial",
        "note": "Only the empty mass depends on them.",
        "licence": "n/a"},
    "pine_rrde_e6r1": {
        "kind": "manufacturer",
        "reference": "Pine Research, WaveVortex 10 Electrode Rotator User Guide DRU10158 rev 002 (Dec 2017), %s" % PINE_GUIDE,
        "locator": "section 5.5 p.53 'RRDE Tips (ChangeDisk E6R1 Series with PTFE shroud)': AFE6R1PT 'ChangeDisk RRDE tip (15 mm OD PTFE shroud, platinum "
                   "ring, accepts 5 mm OD disks)'; disk OD 5.0 mm, ring ID 6.5 mm, ring OD 7.5 mm, shroud OD 15.0 mm, theoretical collection efficiency "
                   "25 %, maximum rotation rate 3000 RPM, 10-30 C; accepts 5 mm OD x 4 mm thick disk inserts (section 5.10: glassy carbon AFE5T050GC); "
                   "p.32 'Most electrode tips are at least twenty-five millimeters (25 mm) long', immerse the electrode surface 5-10 mm below the "
                   "solution surface; p.31-32 friction mat under the cell, centre port aligned with the shaft",
        "note": "Geometry, limits and immersion of the RRDE tip on the WaveVortex 10 shaft.",
        "licence": "facts (page numbers cited; the guide is not redistributed)"},
    "pine_tip_length_assumption": {
        "kind": "assumption",
        "reference": "length of the AFE6R1PT tip (the guide gives 'at least 25 mm')",
        "locator": "30 mm",
        "note": "Only the drawer slot and the grasp depend on it.",
        "licence": "n/a"},
    "ika_electrasyn_accessories": {
        "kind": "manufacturer",
        "reference": "IKA, ElectraSyn 2.0 brochure (202101, %s)" % IKA_BROCHURE,
        "locator": "p.14 'VIALS / ELECTRODES': 'Glass vial complete 10 ml' 0040003170 'Glass vial 10 ml incl. lid, glass and magnetic bar'; p.15 "
                   "'ELECTRODES': 'Electrode graphite (12 pcs.)' 0040002858; technical data p.12: stirring bar length 10 mm, current output 100 mA, "
                   "voltage output 30 / 10 V",
        "note": "Identity and part numbers of the ElectraSyn vial and graphite electrodes.",
        "licence": "facts"},
    "electrasyn_gap_vu": {
        "kind": "publication",
        "reference": "Vilnius University GMC core facility, 'IKA ElectraSyn 2.0' instrument page (https://www.gmc.vu.lt/en/lsc-services/core-facilities/"
                     "continuous-flow-synthesis-core-facility/5848-ika-electrasyn-2-0-electrochemical-synthesis-device-potentiostat-cyclic-voltammetry-"
                     "analyzer-and-magnetic-stirrer-in-one, %s)" % ACCESS,
        "locator": "operating notes: electrodes 'immersed in the solution but not touching the bottom of the vial'; 'inter-electrode gap within "
                   "recommended range (~3 mm)'",
        "note": "Electrode spacing and immersion in the ElectraSyn vial lid.",
        "licence": "facts"},
    "ika_lid_geometry_assumption": {
        "kind": "assumption",
        "reference": "sizes of the IKA ElectraSyn 10 mL vial's electrode lid (not published by IKA): taken from the project's ElectraSyn 2.0 "
                     "instrument asset (CHEM-016, outputs/expansion_batch03/t5_automation/ika_electrasyn2/build_geometry.py), whose cap block and "
                     "knob were measured on the manufacturer product photo (IKA brochure 202101; knob top at the documented 150 mm overall height)",
        "locator": "cap block r 22 mm x 32.5 mm standing on the vial rim (photo: 2.7 x 2.0 vial diameters; the asset's collision proxy r 21.975 mm, "
                   "32.5 mm); knob r 9.8 mm, top 17.3 mm over the block (photo: 1.05 vial diameters) on a neck ring r 7.5 mm x 6.2 mm and a boss "
                   "r 9.0 mm x 2.2 mm; plug r 8.5 mm, 8 mm into the vial mouth; mass 21 g = a 2.5 mm polypropylene shell (905 kg/m3) + solid plug, "
                   "neck and knob",
        "note": "2026-11-13 : the lid is modelled so that the capped vial is carried by the lid's knob from above "
                "and clears the instrument's C-shaped holder head (ElectraSyn 2.0 operating instructions 06/2018 p.14 'Prepare vial ... attach lid to "
                "vial, place vial on plate (connection)').",
        "licence": "n/a"},
    "ika_geometry_assumption": {
        "kind": "assumption",
        "reference": "sizes of the IKA ElectraSyn 10 mL vial and graphite electrode (not published)",
        "locator": "vial 21 mm OD x 60 mm, 1.2 mm wall, 1.5 mm flat bottom; graphite plate 52.5 x 8.0 x 2.0 mm, lower end 5 mm above the vial floor "
                   "when the lid is on",
        "note": "Set the vial interior (brim ~16 mL for 10 mL nominal), the immersed electrode area for a given fill and the empty masses.",
        "licence": "n/a"},
    "chi220_cell_size": {
        "kind": "manufacturer",
        "reference": "PalmSens, 'PS220 Simple Cell Stand' product page (https://www.palmsens.com/product/ps220-simple-cell-stand/, accessed 2026-11-03), "
                     "the same simple cell stand design as the CHI220 (CH Instruments gives no sizes: brochure p.40 'Simple Cell Stand', "
                     "'stainless steel and Teflon', 'Four glass cells are included'; CHI222 'Glass Cell', CHI223 'Teflon Cap')",
        "locator": "glass cells 25 mm diameter x 40 mm high; cell top: two 6.35 mm and one 5.8 mm electrode holes, two 2 mm purge holes; "
                   "Teflon stand block 30 mm x 40 mm, 6 x 150 mm rod, 150 x 100 mm Teflon base plate",
        "note": "Outer size of the stand's glass cell (CH Instruments publishes none; world-text-3 2026-11-03, : real CV kit).",
        "licence": "facts"},
    "chi222_wall_assumption": {
        "kind": "assumption",
        "reference": "wall and bottom of the CHI222 glass cell (not published)",
        "locator": "1.2 mm wall, 1.5 mm flat bottom (as the ElectraSyn vial assumption)",
        "note": "Set the interior (22.6 mm across, brim ~15 mL) and the empty mass.",
        "licence": "n/a"},
    # new-86 (2026-11-10, user decision D17: a real RDE / RRDE cell with side ports for the WaveVortex 10 golds)
    "pine_rrpg022_cell": {
        "kind": "manufacturer",
        "reference": "Pine Research, 'Rotating Disk/Ring-Disk Standard Volume Cell Kit Component: Cell (Cell Only)' part RRPG022 "
                     "(https://pineresearch.com/products/rde-rrde-cell-only-standard); kit AKCELL2 'Rotating Disk/Ring-Disk Cell Kit, Standard Volume' "
                     "(https://pineresearch.com/products/standard-rde-rrde-cell-kit/); Pine document DRP10070 REV001 (Jun 2017) 'RDE and RRDE Cell without "
                     "Water Jacket Overview' (https://pineresearch.com/wp-content/uploads/2017/06/DRP10070-RDE-and-RRDE-Cell-without-Water-Jacket-Overview-REV001.pdf); "
                     "accessed 2026-11-10",
        "locator": "product specifications: '14/20 ports 4', '24/25 ports 1', 'Cell material Borosilicate glass', 'Cell volume (overall, max) 150 mL', "
                   "'Cell water jacket No', 'Cell diameter Varies (tapered)', 'Cell height 10 cm', application 'Stationary, Rotating Disk (RDE), "
                   "Rotating Ring-Disk (RRDE)'; add-ons list 'WaveVortex 10 Electrode Rotator AF01WV10'; DRP10070 p.1: 'accommodates the shaft of a "
                   "rotating disk or ring-disk electrode through its center ground glass port (24/25) and provides four (14/20) ports to mount reference "
                   "and counter electrodes as well as other accessories', p.3 'Mount the electrodes (rotating disk or rotating ring-disk in the center "
                   "port, reference and/or counter in the side ports)'",
        "note": "The only published sizes are the height (10 cm), the maximum volume (150 mL) and the joint sizes.",
        "licence": "facts"},
    "pine_port_adapters": {
        "kind": "manufacturer",
        "reference": "Pine Research, Reference Electrode RREF0021 page (https://pineresearch.com/products/reference-ag-agcl-standard-single) and Counter "
                     "Electrode Assembly AFCTR5 page (https://pineresearch.com/products/counter-platinum-14-20), accessed 2026-11-10",
        "locator": "RREF0021: 'The reference electrode is designed to be pass through a 14/20 ground glass joint and held in place by the included PTFE "
                   "adapter, which can be adjusted to control the immersion depth' ('Standard Reference Electrode Adapter, 14/20 Taper', PTFE, electrode "
                   "body 9.5 mm); AFCTR5: 'seated ... by means of a 7 mm OD 14/20 PTFE adapter' (RRPG036K3 'Adapter, 7 mm OD to 14/20 Port, PTFE'), "
                   "'Both adapters enable adjusting the immersion depth'",
        "note": "What holds an electrode in a side port of the cell: a PTFE adapter in the joint gripping the electrode body. Adapter outer sizes are not published.",
        "licence": "facts"},
    "taper_joint_sizes": {
        "kind": "publication",
        "reference": "Standard taper ground joints, 1:10 taper (ASTM E676 / ISO 383 designation 'large-end diameter / ground length')",
        "locator": "14/20: 14.5 mm at the large end, 20 mm ground length (12.5 mm at the small end); 24/25: 24 mm at the large end, 25 mm ground length "
                   "(21.5 mm at the small end)",
        "note": "Bore of the cell's ports.",
        "licence": "facts"},
    "pine_rrpg022_shape_assumption": {
        "kind": "assumption",
        "reference": "body and neck shape of the Pine RRPG022 cell (not published; read off Pine's product renders of the cell with electrodes, "
                     "scaled by the published 10 cm height: images AFEX152-...RRPG022...RREF0021_2.webp and RRPG359AKCELL2_3.webp of pineresearch.com)",
        "locator": "inverted cone frustum: base O 55 mm, shoulder O 85 mm at 60 mm; flat shoulder; centre 24/25 neck O 28 mm up to 100 mm; four 14/20 "
                   "side necks O 18 mm on a 28 mm radius, axes 20 deg from vertical leaning outward (renders: 14-23 deg), rims at 92 mm; wall 2 mm, floor "
                   "3 mm; mass = modelled glass volume x 2230 kg/m3; the modelled interior holds ~190 mL to the shoulder (maker: 150 mL maximum)",
        "note": "Every number here is an estimate from pictures, not maker data.",
        "licence": "n/a"},
    "pine_rref0021": {
        "kind": "manufacturer",
        "reference": "Pine Research, 'Reference Electrode, Silver/Silver Chloride, Single Junction' RREF0021 product page "
                     "(https://pineresearch.com/products/reference-ag-agcl-standard-single), accessed 2026-11-10",
        "locator": "specifications: 'Reference size type Standard (9.5 mm OD)', 'Reference electrode body diameter 9.5 mm', 'Reference electrode "
                   "length 19 cm', 'Reference frit material Ceramic', 'External fill solution 4 M KCl with AgCl', 'Refillable yes', 'Typical variance "
                   "+-3 - 5 mV', 'Reference electrode connection style 1.6 mm OD x 8.5 mm long brass pin', 'Reference electrode body material "
                   "borosilicate glass', 'Reference chemistry Ag/AgCl', 'Standard potential +199 mV vs NHE'; text: 'designed to be pass through a "
                   "14/20 ground glass joint and held in place by the included PTFE adapter, which can be adjusted to control the immersion depth'",
        "note": "Potential, fill, body diameter, length and pin are maker data.",
        "licence": "facts"},
    "pine_afctr5": {
        "kind": "manufacturer",
        "reference": "Pine Research, 'Counter Electrode Assembly, Platinum (Pt), 14/20' AFCTR5 product page "
                     "(https://pineresearch.com/products/counter-platinum-14-20), accessed 2026-11-10",
        "locator": "specifications: 'Counter body diameter 6.5 +- 0.5 mm (shroud)', 'Counter length 180 mm', 'Counter electrode material Platinum "
                   "Wire', 'Counter electrode connection style 1.5 mm OD x 7 mm long gold-plated pin', 'Counter electrode wire diameter 0.5 mm', "
                   "'Counter electrode wire surface area 4.7 cm2', 'Counter electrode platinum mass 1.3 g', 'Counter electrode adapter 6.4 mm to "
                   "14/20 Joint, 12 mm to 14/20 Joint', 'Counter electrode isolation tube diameter 12 mm', 'Counter shroud material Epoxy'; kit "
                   "parts: Fritted Isolation Tube RRPG097, Adapter 7 mm OD to 14/20 Port PTFE RRPG036K3, PTFE Mount for Fritted Tube ACEP1420R12, "
                   "Platinum (Pt) Coil Counter Electrode AFCTR187PT",
        "note": "Shroud diameter, length, wire diameter, wire area, platinum mass and pin are maker data (0.5 mm wire with 4.7 cm2 is 0.30 m of "
                "wire = 1.26 g of platinum: the maker's 1.3 g).",
        "licence": "facts"},
    "pine_long_electrode_assumption": {
        "kind": "assumption",
        "reference": "what Pine does not publish for RREF0021 and AFCTR5 (read off the maker's product pictures where a size is given here)",
        "locator": "RREF0021: the 19 cm taken as the length with the pin; one 9.5 mm cylinder (the black top cap of the pictures is drawn in the "
                   "visual only, at the body diameter); glass wall 1 mm, filled with 4 M KCl (1180 kg/m3). AFCTR5: the 180 mm taken as the length "
                   "with the pin; the platinum coil drawn as a 6.5 mm x 25 mm envelope at the lower end; shroud epoxy 1150 kg/m3 solid; the kit's "
                   "12 mm fritted isolation tube RRPG097 and its mount are not modelled (the electrode alone, as it mounts with the 7 mm adapter)",
        "note": "Only the masses and the look depend on these.",
        "licence": "n/a"},
    "material_densities_echem": {
        "kind": "assumption",
        "reference": "typical densities: PEEK 1300, PTFE 2200, glassy carbon 1500, isostatic graphite 1800, brass 8500 kg/m3; platinum 21450 kg/m3 "
                     "(CRC Handbook of Chemistry and Physics, density of the elements)",
        "locator": "engineering values",
        "note": "Only the empty masses use them.",
        "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


def _cyl(r, h, z0):
    return Prim("cylinder", [r, h], [0.0, 0.0, z0 + h / 2])


def _mesh(prims):
    return trimesh.util.concatenate([p.mesh() for p in prims])


def _vol(prims):
    return sum(p.mesh().volume for p in prims)


def _rod_frames(top, width, note):
    z_g = top - HAND_ABOVE_TCP_M + 0.003
    if z_g < FINGER_PAD_HALF_M:
        # round E2 fix: a short tip (Pine RRDE, 30 mm) - the hand-clearance rule put the grasp below the body (z -0.004 m); the pad on
        # the body's middle instead (the hand bottom, 37 mm above the TCP, still clears the top)
        z_g = top / 2
    fr = top_down_frames(z_g, top, width, yaw_free=True, contact_z=(max(z_g - FINGER_PAD_HALF_M, 0.0), z_g + FINGER_PAD_HALF_M), note_zh=note)
    fr["tip"] = frame([0.0, 0.0, 0.0], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="电极工作端（资产原点）：插入电解池时朝下")
    return fr


def _electrode_common(a, family_class, fits, maker, model, catalogue, electrode, top, width, mass, note_store):
    a.labware = {
        "type_id": a.asset_type_id, "family": "electrode", "labware_class": family_class, "fits": ["electrode"] + list(fits),
        "maker": maker, "model": model, "catalogue_no": catalogue,
        "electrode": electrode,
        "nominal_capacity_m3": None, "brim_capacity_m3": None, "interior": None, "closure": None,
        "frames": _rod_frames(top, width, "俯抓电极上段（竖持，工作端朝下）"),
        "outer": {"length_m": round(top, 5), "diameter_m": round(width, 5)},
        "empty_mass_kg": round(mass, 6), "mass_evidence": "computed from modelled volumes x material densities (sizes partly assumed)",
        "franka_grasp_ok": bool(width <= FRANKA_MAX_GRASP_M), "stands_upright": False,
        "stands_upright_note": "a rod: it lies in the electrochemistry drawer and hangs in a cell top / lid when in use",
        "storage_note_zh": note_store,
    }


# ================================================================================================ CHI104 glassy carbon disk
def build_chi104() -> LabwareAsset:
    # CH Instruments brochure p.41, drawing 'CHI101/102/103/104 Working Electrodes' (source chi_brochure_p41; new-208 2026-11-13: was 6.0 x 75 mm assumed)
    r_body, L_body, r_lead, L_lead, r_disk = 0.003175, 0.055, 0.0008, 0.025, 0.0015
    L = L_body + L_lead
    a = LabwareAsset("chi_chi104_gc_disk_3mm", "labware.chi_chi104_gc_disk_3mm",
                     "CH Instruments CHI104 玻碳圆盘工作电极（直径 3 mm）", "CH Instruments CHI104 3 mm diameter glassy carbon working electrode",
                     "consumables", "labware.tool.electrode", "passive",
                     sources=_src("chi_accessories", "chi_brochure_p41", "chi104_chi115_unstated_assumption", "material_densities_echem", "robot_access"),
                     description_zh="CH Instruments CHI104 玻碳圆盘工作电极：端面嵌一片直径 3 mm 的玻碳圆盘（几何面积 7.07 mm²），其余为绝缘外壳；"
                                    "用前在抛光布上用氧化铝抛光（CHI120 抛光套件）。尺寸按厂家手册第 41 页图纸：黑色 Kel-F 外壳 Ø6.35 × 55 mm，"
                                    "上端 Ø1.6 × 25 mm 黄铜引线杆，全长 80 mm。")
    body = [_cyl(r_body, L_body, 0.0)]
    pin = [_cyl(r_lead, L_lead, L_body)]
    disk = [_cyl(r_disk, 0.0004, -0.0000)]
    m_body = (_vol(body) - _vol(disk)) * PCTFE + _vol(disk) * GLASSY_CARBON
    a.add(Link("body", "电极杆", "绝缘外壳，端面为玻碳圆盘", "黑色 Kel-F（PCTFE）外壳 Ø6.35 × 55 mm（有据）+ Ø3 mm 玻碳圆盘（有据）",
               visual=[(_mesh(body), BODY_DARK), (_mesh(disk), GC_BLACK, {"name": "disk"})], collision=body,
               solid_collision=body, mass_kg=m_body, mass_evidence="assumption", mass_note_zh="建模体积 × PCTFE / 玻碳密度（密度为假设）",
               material="pctfe_glassy_carbon", geometry_evidence="documented",
               geometry_note_zh="外壳 Ø6.35 × 55 mm、圆盘直径 3 mm 有据（CHI 手册第 41 页图纸、配件页）；圆盘厚度 0.4 mm 为假设"))
    a.add(Link("pin", "黄铜引线杆", "接恒电位仪工作电极夹", "黄铜杆 Ø1.6 × 25 mm（有据）", parent="body",
               visual=[(_mesh(pin), PIN_GOLD)], collision=pin, solid_collision=pin, mass_kg=_vol(pin) * BRASS,
               mass_evidence="assumption", material="brass", geometry_evidence="documented"))
    _electrode_common(a, "working_electrode", ["working_electrode", "disk_electrode", "cell_top_port"], "CH Instruments",
                      "3 mm diameter Glassy Carbon Working Electrode", "CHI104",
                      {"role": "working", "material": "glassy_carbon", "disk_diameter_m": 2 * r_disk,
                       "area_m2": round(math.pi * r_disk ** 2, 10), "area_evidence": "documented (3 mm disk, CHI accessories page)",
                       "body_diameter_m": 2 * r_body, "body_length_m": L_body, "body_material": "PCTFE (black Kel-F)",
                       "lead_diameter_m": 2 * r_lead, "lead_length_m": L_lead, "lead_material": "brass",
                       "dimensions_evidence": "documented (CH Instruments brochure p.41 drawing)",
                       "polish": "alumina 1.0 / 0.3 / 0.05 um on polishing pads (CHI120 kit)"},
                      L, 2 * r_body, m_body + _vol(pin) * BRASS, "放电化学抽屉（echem_drawer）；用后冲洗、抛光")
    a.prop("body", "disk_diameter_m", 2 * r_disk, "m", "玻碳圆盘直径 3 mm", "documented", ["chi_accessories"])
    a.prop("body", "body_diameter_m", 2 * r_body, "m", "外壳直径 6.35 mm（手册第 41 页图纸）", "documented", ["chi_brochure_p41"])
    a.limitations_zh = ["外形尺寸按厂家图纸；圆盘厚度、材料密度（质量）为假设。", "表面状态（抛光、污染）不建模：几何面积即电化学面积。"]
    return a


# ================================================================================================ CHI115 Pt wire counter electrode
def build_chi115() -> LabwareAsset:
    # CH Instruments brochure p.41, drawing 'CHI115 Pt Wire Counter Electrode' (source chi_brochure_p41; new-208 2026-11-13: was 50 + 65 mm assumed)
    r_body, L_body, r_wire, L_wire, r_pin, L_pin = 0.003175, 0.025, 0.00025, 0.032, 0.00065, 0.008
    a = LabwareAsset("chi_chi115_pt_wire_counter", "labware.chi_chi115_pt_wire_counter",
                     "CH Instruments CHI115 铂丝对电极", "CH Instruments CHI115 platinum wire counter electrode",
                     "consumables", "labware.tool.electrode", "passive",
                     sources=_src("chi_accessories", "chi_brochure_p41", "chi104_chi115_unstated_assumption", "material_densities_echem", "robot_access"),
                     description_zh="CH Instruments CHI115 铂丝对电极：特氟龙杆下端伸出一段铂丝。尺寸按厂家手册第 41 页图纸：铂丝 Ø0.5 × 32 mm、"
                                    "特氟龙杆 Ø6.35 × 25 mm、上端插针 Ø1.3 × 8 mm，全长 65 mm；铂丝面积约 0.50 cm²，约为 CHI104 圆盘的 7 倍。")
    wire = [_cyl(r_wire, L_wire, 0.0)]
    body = [_cyl(r_body, L_body, L_wire)]
    pin = [_cyl(r_pin, L_pin, L_wire + L_body)]
    a.add(Link("body", "特氟龙杆与铂丝", "铂丝浸入溶液作对电极", "特氟龙杆 Ø6.35 × 25 mm + 铂丝 Ø0.5 × 32 mm（有据）",
               visual=[(_mesh(body), PTFE_WHITE), (_mesh(wire), PT_GREY, {"name": "wire"})], collision=body + wire,
               solid_collision=body + wire, mass_kg=_vol(body) * PTFE + _vol(wire) * PLATINUM, mass_evidence="assumption",
               mass_note_zh="特氟龙杆按实心 × 2.2 g/cm3 + 铂丝体积 × 21.45 g/cm3（密度为假设）", material="ptfe_platinum", geometry_evidence="documented"))
    a.add(Link("pin", "接线插针", "接恒电位仪对电极夹", "插针 Ø1.3 × 8 mm（有据；材料黄铜为假设）", parent="body", visual=[(_mesh(pin), PIN_GOLD)],
               collision=pin, solid_collision=pin, mass_kg=_vol(pin) * BRASS, mass_evidence="assumption", material="brass",
               geometry_evidence="documented"))
    top = L_wire + L_body + L_pin
    area = 2 * math.pi * r_wire * L_wire + math.pi * r_wire ** 2
    _electrode_common(a, "counter_electrode", ["counter_electrode", "cell_top_port"], "CH Instruments", "Platinum Wire Counter Electrode",
                      "CHI115", {"role": "counter", "material": "platinum", "wire_diameter_m": 2 * r_wire, "wire_length_m": L_wire,
                                 "area_m2": round(area, 9), "area_evidence": "documented (0.5 mm x 32 mm wire, CH Instruments brochure p.41 drawing)",
                                 "body_diameter_m": 2 * r_body, "body_length_m": L_body, "body_material": "PTFE (Teflon)",
                                 "pin_diameter_m": 2 * r_pin, "pin_length_m": L_pin,
                                 "dimensions_evidence": "documented (CH Instruments brochure p.41 drawing)"},
                      top, 2 * r_body, sum(l.mass_kg for l in a.links), "放电化学抽屉（echem_drawer）")
    a.limitations_zh = ["外形尺寸按厂家图纸；材料密度（质量）为假设；对电极只需面积足够大，世界里不计它的极化。"]
    return a


# ================================================================================================ CHI150 SCE
def build_chi150() -> LabwareAsset:
    r_low, L_low, r_up, L_up = 0.00265, 0.050, 0.0045, 0.037
    a = LabwareAsset("chi_chi150_sce", "labware.chi_chi150_sce",
                     "CH Instruments CHI150 饱和甘汞参比电极（SCE，0.241 V vs NHE）", "CH Instruments CHI150 saturated calomel electrode (SCE)",
                     "consumables", "labware.tool.electrode", "passive",
                     sources=_src("chi150_sheet", "chi_accessories", "chi_electrode_geometry_assumption", "material_densities_echem",
                                  "robot_access"),
                     description_zh="CH Instruments CHI150 饱和甘汞电极：Hg2Cl2 + 2e = 2Hg + 2Cl−，25 °C 时 0.241 V vs NHE；饱和 KCl（含 KCl 晶体），"
                                    "陶瓷液接；上部 Ø9.0 × 37 mm（汞室与加液口）、下部 Ø5.3 × 50 mm 管（CHI150 说明页）。用后浸在饱和 KCl 中保存。")
    low = [_cyl(r_low, L_low, 0.0)]
    up = [_cyl(r_up, L_up, L_low)]
    pin = [_cyl(0.001, 0.006, L_low + L_up)]
    a.add(Link("body", "电极体", "液接端浸入溶液，提供稳定参比电位", "玻璃体：下管 Ø5.3 × 50 mm、上部 Ø9.0 × 37 mm（CHI150 图）",
               visual=[(_mesh(low + up), GLASS_CLEAR)], collision=low + up, solid_collision=low + up,
               mass_kg=_vol(low + up) * 0.35 * MERCURY_CALOMEL_FILL, mass_evidence="assumption",
               mass_note_zh="建模体积 × 35 % × 2.5 g/cm3（玻璃 + 汞/甘汞 + KCl 溶液的平均，假设）", material="glass_hg_kcl",
               geometry_evidence="documented", geometry_note_zh="外形尺寸按 CHI150 说明页图示"))
    a.add(Link("pin", "接线插针", "接恒电位仪参比电极夹", "插针 Ø2 × 6 mm（假设）", parent="body", visual=[(_mesh(pin), PIN_GOLD)],
               collision=pin, solid_collision=pin, mass_kg=_vol(pin) * BRASS, mass_evidence="assumption", material="brass",
               geometry_evidence="assumption"))
    top = L_low + L_up + 0.006
    _electrode_common(a, "reference_electrode", ["reference_electrode", "cell_top_port"], "CH Instruments", "Saturated Calomel Electrode (SCE)",
                      "CHI150", {"role": "reference", "kind": "saturated calomel electrode", "reference_id": "refel_sce_sat_kcl",
                                 "potential_vs_she_v": 0.241, "potential_evidence": "documented (CHI150 sheet: 0.241 V vs NHE at 25 C)",
                                 "fill": "saturated KCl with KCl crystals", "junction": "ceramic", "tip_diameter_m": 2 * r_low},
                      top, 2 * r_up, sum(l.mass_kg for l in a.links), "放电化学抽屉（echem_drawer）；长期存放浸在饱和 KCl 中")
    a.prop("body", "potential_vs_she_v", 0.241, "V", "25 °C 电位 vs NHE", "documented", ["chi150_sheet"])
    a.prop("body", "lower_tube_diameter_m", 2 * r_low, "m", "下管直径 5.3 mm", "documented", ["chi150_sheet"])
    a.prop("body", "upper_body_diameter_m", 2 * r_up, "m", "上部直径 9.0 mm", "documented", ["chi150_sheet"])
    a.limitations_zh = ["电位取 25 °C 值；温度系数与液接电位（尤其在非水溶剂中）不建模。", "插针尺寸与质量为假设。"]
    return a


# ================================================================================================ Pine RRDE tip
def build_pine_rrde() -> LabwareAsset:
    r_sh, L, d1, d2, d3 = 0.0075, 0.030, 0.0050, 0.0065, 0.0075
    a = LabwareAsset("pine_afe6r1pt_gc_rrde", "labware.pine_afe6r1pt_gc_rrde",
                     "Pine Research AFE6R1PT ChangeDisk RRDE 电极头（铂环，配 AFE5T050GC 玻碳盘）",
                     "Pine Research ChangeDisk RRDE tip AFE6R1PT (PTFE shroud, Pt ring) with glassy-carbon disk insert AFE5T050GC",
                     "consumables", "labware.tool.electrode", "passive",
                     sources=_src("pine_rrde_e6r1", "pine_tip_length_assumption", "material_densities_echem", "robot_access"),
                     description_zh="Pine Research ChangeDisk 旋转环盘电极头 AFE6R1PT：PTFE 护套外径 15 mm，铂环（内径 6.5 mm、外径 7.5 mm），"
                                    "装 5 mm × 4 mm 玻碳盘片 AFE5T050GC（盘径 5.0 mm）；理论收集效率 25 %，最高 3000 rpm，10–30 °C（用户指南 p.53）。"
                                    "拧在 WaveVortex 10 转轴上使用；电极面在液面下 5–10 mm（p.32）。长 30 mm 为假设（指南：至少 25 mm）。")
    body = [_cyl(r_sh, L, 0.0)]
    disk = [_cyl(d1 / 2, 0.0004, 0.0)]
    a.add(Link("body", "电极头", "旋转盘电极（玻碳盘）+ 收集环（铂）", "PTFE 护套 Ø15 mm × 30 mm，端面玻碳盘 Ø5.0 mm、铂环 Ø6.5/7.5 mm",
               visual=[(_mesh(body), PTFE_WHITE), (_mesh(disk), GC_BLACK, {"name": "disk"})], collision=body, solid_collision=body,
               mass_kg=_vol(body) * PTFE, mass_evidence="assumption", mass_note_zh="建模体积 × PTFE 2.2 g/cm3（不含螺纹芯）",
               material="ptfe_glassy_carbon_platinum", geometry_evidence="documented",
               geometry_note_zh="护套外径、盘与环直径按指南 p.53；长度为假设"))
    top = L
    _electrode_common(a, "rrde_tip", ["rrde_tip", "wavevortex_shaft"], "Pine Research", "ChangeDisk RRDE tip E6R1 series, PTFE shroud, platinum ring, "
                      "with glassy carbon disk insert", "AFE6R1PT + AFE5T050GC",
                      {"role": "rrde", "material": "glassy_carbon", "ring_material": "platinum", "disk_diameter_m": d1,
                       "ring_inner_diameter_m": d2, "ring_outer_diameter_m": d3, "area_m2": round(math.pi * (d1 / 2) ** 2, 10),
                       "collection_efficiency_theoretical": 0.25, "max_rpm": 3000.0, "temperature_range_c": [10.0, 30.0],
                       "immersion_m": [0.005, 0.010], "source_id": "pine_rrde_e6r1"},
                      top, 2 * r_sh, sum(l.mass_kg for l in a.links), "放电化学抽屉（echem_drawer）；拧到 WaveVortex 10 转轴上用")
    a.prop("body", "disk_diameter_m", d1, "m", "盘径 5.0 mm", "documented", ["pine_rrde_e6r1"])
    a.prop("body", "ring_inner_diameter_m", d2, "m", "环内径 6.5 mm", "documented", ["pine_rrde_e6r1"])
    a.prop("body", "ring_outer_diameter_m", d3, "m", "环外径 7.5 mm", "documented", ["pine_rrde_e6r1"])
    a.prop("body", "max_rotation_rpm", 3000.0, "rpm", "最高转速", "documented", ["pine_rrde_e6r1"])
    a.limitations_zh = ["螺纹芯、U 形密封圈未建模；长度与质量为假设。"]
    return a


# ================================================================================================ IKA graphite electrode
def build_ika_graphite() -> LabwareAsset:
    L, w, t = 0.0525, 0.008, 0.002
    a = LabwareAsset("ika_electrasyn_electrode_graphite", "labware.ika_electrasyn_electrode_graphite",
                     "IKA ElectraSyn 2.0 石墨电极（0040002858，12 支装中的一支）", "IKA ElectraSyn 2.0 graphite electrode (0040002858, one of 12)",
                     "consumables", "labware.tool.electrode", "passive",
                     sources=_src("ika_electrasyn_accessories", "ika_geometry_assumption", "electrasyn_gap_vu", "material_densities_echem",
                                  "robot_access"),
                     description_zh="IKA ElectraSyn 2.0 石墨电极（订货号 0040002858，12 支装）：板状电极插在 ElectraSyn 瓶盖的 W / C 位置，两极相距约 3 mm；"
                                    "板尺寸 52.5 × 8.0 × 2.0 mm 为假设（厂家未公布）。阴极上电沉积的金属留在电极上，可取下称重。")
    plate = [Prim("box", [w, t, L], [0.0, 0.0, L / 2])]
    a.add(Link("body", "石墨板", "电解时作阳极或阴极", "等静压石墨板 52.5 × 8 × 2 mm（假设）", visual=[(_mesh(plate), GRAPHITE_GREY)],
               collision=plate, solid_collision=plate, mass_kg=_vol(plate) * GRAPHITE, mass_evidence="assumption",
               mass_note_zh="体积 × 石墨 1.8 g/cm3（尺寸为假设）", material="graphite", geometry_evidence="assumption"))
    _electrode_common(a, "plate_electrode", ["plate_electrode", "electrasyn_lid_position"], "IKA", "ElectraSyn 2.0 electrode graphite",
                      "0040002858 (pack of 12)",
                      {"role": "plate", "material": "graphite", "width_m": w, "thickness_m": t, "length_m": L,
                       "bottom_clearance_m": 0.005, "gap_m": 0.003, "gap_source_id": "electrasyn_gap_vu",
                       "area_note": "immersed face = width x (fill height - bottom clearance); assumption"},
                      L, w, sum(l.mass_kg for l in a.links), "放 ElectraSyn 托盘（electrasyn_tray）")
    a.labware["pack_count"] = 12
    a.limitations_zh = ["板尺寸与下端离瓶底距离为假设；石墨孔隙、溶胀不建模。"]
    return a


# ================================================================================================ IKA 10 mL vial
def build_ika_vial10() -> LabwareAsset:
    od, L, wall, bot = 0.021, 0.060, 0.0012, 0.0015
    R, Ri = od / 2, od / 2 - wall
    outer = [(0.0, 0.0), (R, 0.0), (R, L)]
    inner = [(Ri, L), (Ri, bot), (0.0, bot)]
    body_mesh = revolve(outer + inner, sections=64)
    m_body = body_mesh.volume * BORO
    a = LabwareAsset("ika_electrasyn_vial_10ml", "labware.ika_electrasyn_vial_10ml",
                     "IKA ElectraSyn 2.0 玻璃反应瓶 10 mL（0040003170，含搅拌子）", "IKA ElectraSyn 2.0 glass vial complete 10 mL (0040003170) with stir bar",
                     "containers", "labware.container.vial", "passive",
                     sources=_src("ika_electrasyn_accessories", "ika_geometry_assumption", "ika_lid_geometry_assumption", "robot_access"),
                     description_zh="IKA ElectraSyn 2.0 的 10 mL 玻璃反应瓶（成套 0040003170：瓶、盖、搅拌子；搅拌子长 10 mm）。成套的盖就是电极盖："
                                    "电极在盖离开瓶时装进盖的 W / C 位，搅拌子放进瓶，盖装到瓶上，再把瓶放到仪器上（接通）"
                                    "（操作说明 06/2018 第14页 'Prepare vial'；2026-11-03 决定）。外形 21 × 60 mm 为假设；"
                                    "电极盖的几何见 closure.lid（盖块半径 22 mm、高 32.5 mm，顶上有旋钮；全部为假设，2026-11-13 决定）："
                                    "盖在瓶上时从上方捏住旋钮取放整只瓶。")
    col = ring_boxes(R, bot, R, L, wall, 16) + [_cyl(R, bot, 0.0)]
    a.add(Link("body", "瓶身", "盛放电解液；放在 ElectraSyn 单瓶座上", "硼硅玻璃平底瓶 Ø21 × 60 mm（假设）", visual=[(body_mesh, GLASS_CLEAR)],
               collision=col, solid_collision=[_cyl(R, L, 0.0)], mass_kg=m_body, mass_evidence="assumption",
               mass_note_zh="建模玻璃体积 × 2230 kg/m3（尺寸为假设）", material="borosilicate_3_3", geometry_evidence="assumption"))
    interior = [(Ri, bot), (Ri, L)]
    brim = math.pi * Ri ** 2 * (L - bot)
    nominal = 10e-6
    z_g = L - HAND_ABOVE_TCP_M + 0.004
    fr = top_down_frames(z_g, L, od, yaw_free=True, contact_z=(z_g - FINGER_PAD_HALF_M, z_g + FINGER_PAD_HALF_M), note_zh="俯抓瓶上部")
    a.labware = {
        "type_id": a.asset_type_id, "family": "vial", "labware_class": "vial", "fits": ["vial", "electrasyn_vial_10ml"],
        "maker": "IKA", "model": "ElectraSyn 2.0 Glass vial complete 10 ml (vial, lid, magnetic bar)", "catalogue_no": "0040003170",
        "nominal_capacity_m3": nominal, "nominal_capacity_evidence": "documented (brochure p.14)", "brim_capacity_m3": round(brim, 9),
        "stir_bar": {"length_m": 0.010, "source_id": "ika_electrasyn_accessories"},
        "outer": {"diameter_m": od, "length_m": L, "source_id": "ika_geometry_assumption"},
        "interior": {"shape": "cylinder", "radius_m": round(Ri, 5), "floor_m": bot, "height_m": L,
                     "nominal_fill_height_m": round(bot + nominal / (math.pi * Ri ** 2), 5),
                     "note_zh": "圆柱内腔；液位 = 体积 / (π r²)"},
        "closure": {"type": "electrode_lid", "source_id": "ika_electrasyn_accessories",
                    "positions": {"we": {"fits": ["plate_electrode"], "about": "lid position W (working electrode; OI p.17-18)"},
                                  "ce": {"fits": ["plate_electrode"], "about": "lid position C (counter electrode; OI p.17-18)"}},
                    "order": "OI 06/2018 p.14 'Prepare vial': insert electrodes into lid, put IKAFLON (stir bar) into vial, attach lid to vial, "
                             "place vial on plate (connection)",
                    "attach_note": "how the lid holds on the vial (thread or push fit) is not published; the lid's geometry (closure.lid) is an assumption",
                    "lid": {"evidence": "assumption", "source_id": "ika_lid_geometry_assumption",
                            "block": {"radius_m": 0.022, "height_m": 0.0325, "stands_on": "vial rim", "collision_radius_m": 0.021975},
                            "knob": {"radius_m": 0.0098, "top_over_block_m": 0.0173, "neck_radius_m": 0.0075, "neck_height_m": 0.0062,
                                     "boss_radius_m": 0.0090, "boss_height_m": 0.0022},
                            "plug": {"radius_m": 0.0085, "depth_m": 0.0080},
                            "top_over_vial_base_m": round(L + 0.0325 + 0.0173, 4),
                            "mass_kg": 0.0209, "mass_evidence": "assumption: 2.5 mm polypropylene shell (905 kg/m3) + solid plug, neck and knob",
                            "handling": "lid on: the vial is picked and set down by the lid's knob from above (OI 06/2018 p.14: lid on the vial, "
                                        "vial onto the plate); lid off: by its body"},
                    "contacts_note": "two contact strips on the lid meet the instrument's head when the vial is set in the holder"},
        "closure_note": "the set's lid is the vial's own lid and holds the electrodes (world-text-3, 2026-11-03; before: an instrument cap)",
        "frames": fr, "empty_mass_kg": round(m_body, 5), "mass_evidence": "computed from the modelled glass volume (sizes assumed)",
        "franka_grasp_ok": bool(od <= FRANKA_MAX_GRASP_M), "stands_upright": True,
        "storage_note_zh": "放 ElectraSyn 托盘（electrasyn_tray）",
    }
    a.prop("body", "nominal_capacity_m3", nominal, "m3", "标称 10 mL", "documented", ["ika_electrasyn_accessories"])
    a.prop("body", "outer_diameter_m", od, "m", "外径（假设）", "assumption", ["ika_geometry_assumption"])
    a.limitations_zh = ["外形与壁厚为假设；成套的盖（电极盖）是瓶的盖：盖块 r 22 mm × 32.5 mm、旋钮、塞与质量 21 g 全部为假设（closure.lid，按本项目 ElectraSyn 2.0 "
                        "仪器资产的照片比例）；盖不是本资产的连杆（Matterix 中为瓶的盖体）。"]
    return a


def build_chi222_cell() -> LabwareAsset:
    """CH Instruments CHI222 glass cell of the CHI220 Simple Cell Stand (world-text-3, 2026-11-03: the CV cell of the Gamry golds)."""
    od, L, wall, bot = 0.025, 0.040, 0.0012, 0.0015
    R, Ri = od / 2, od / 2 - wall
    outer = [(0.0, 0.0), (R, 0.0), (R, L)]
    inner = [(Ri, L), (Ri, bot), (0.0, bot)]
    body_mesh = revolve(outer + inner, sections=64)
    m_body = body_mesh.volume * BORO
    a = LabwareAsset("chi_chi222_glass_cell", "labware.chi_chi222_glass_cell",
                     "CH Instruments CHI222 玻璃电解池（CHI220 简易电解池架配套，Ø25 × 40 mm）",
                     "CH Instruments CHI222 glass cell for the CHI220 Simple Cell Stand, 25 x 40 mm",
                     "containers", "labware.container.vial", "passive",
                     sources=_src("chi_accessories", "chi220_cell_size", "chi222_wall_assumption", "robot_access"),
                     description_zh="CH Instruments CHI220 简易电解池架的玻璃池（架子带四个，CHI 宣传册第40页；CHI222 为单独的玻璃池）。"
                                    "外形 Ø25 × 40 mm 按同型 PalmSens PS220 产品页；壁厚、底厚为假设。三根短电极（CHI104 / CHI150 / CHI115）"
                                    "从架子的 Teflon 池顶插入，池顶盖住池口。")
    col = ring_boxes(R, bot, R, L, wall, 16) + [_cyl(R, bot, 0.0)]
    a.add(Link("body", "池身", "盛放待测溶液；放在 CHI220 电解池架上", "硼硅玻璃平底池 Ø25 × 40 mm（产品页）", visual=[(body_mesh, GLASS_CLEAR)],
               collision=col, solid_collision=[_cyl(R, L, 0.0)], mass_kg=m_body, mass_evidence="assumption",
               mass_note_zh="建模玻璃体积 × 2230 kg/m3（壁厚为假设）", material="borosilicate_3_3", geometry_evidence="documented"))
    brim = math.pi * Ri ** 2 * (L - bot)
    z_g = L - HAND_ABOVE_TCP_M + 0.004
    fr = top_down_frames(z_g, L, od, yaw_free=True, contact_z=(max(z_g - FINGER_PAD_HALF_M, 0.0), z_g + FINGER_PAD_HALF_M), note_zh="俯抓池上部")
    a.labware = {
        "type_id": a.asset_type_id, "family": "electrochemical_cell", "labware_class": "cell", "fits": ["electrochemical_cell", "chi220_glass_cell"],
        "maker": "CH Instruments", "model": "CHI222 Glass Cell (CHI220 Simple Cell Stand: four glass cells included)", "catalogue_no": "CHI222",
        "brim_capacity_m3": round(brim, 9), "nominal_capacity_m3": None,
        "nominal_capacity_note": "no working volume published; the brim volume of the modelled interior",
        "outer": {"diameter_m": od, "length_m": L, "source_id": "chi220_cell_size"},
        "interior": {"shape": "cylinder", "radius_m": round(Ri, 5), "floor_m": bot, "height_m": L, "note_zh": "圆柱内腔；液位 = 体积 / (π r²)"},
        "closure": None, "closure_note": "the stand's Teflon cell top closes the cell in the stand (gamry_reference620:cell)",
        "frames": fr, "empty_mass_kg": round(m_body, 5), "mass_evidence": "computed from the modelled glass volume (wall assumed)",
        "franka_grasp_ok": bool(od <= FRANKA_MAX_GRASP_M), "stands_upright": True,
        "storage_note_zh": "放电化学抽屉（echem_drawer）",
    }
    a.prop("body", "outer_diameter_m", od, "m", "外径（产品页）", "documented", ["chi220_cell_size"])
    a.prop("body", "height_m", L, "m", "高（产品页）", "documented", ["chi220_cell_size"])
    a.limitations_zh = ["外形按同型 PalmSens PS220 产品页；壁厚、底厚为假设；CHI 未公布工作体积。"]
    return a


def build_pine_rrpg022_cell() -> LabwareAsset:
    """Pine Research RRPG022: the 150 mL RDE / RRDE cell of kit AKCELL2 (new-86, 2026-11-10, user decision D17: the cell of the WaveVortex 10 golds).

    Maker data: borosilicate, 150 mL maximum, 10 cm high, one 24/25 centre port for the rotating shaft, four 14/20 side ports.  Everything else
    (body diameters, port angle and positions, wall) is a labelled estimate from the maker's renders (source pine_rrpg022_shape_assumption)."""
    import numpy as np

    H = 0.100                                    # maker
    r_b, r_s, z_s = 0.0275, 0.0425, 0.060        # assumption (renders scaled by H)
    wall, bot, top_t = 0.002, 0.003, 0.002       # assumption
    rc_o, rc_i, rc_i_low, Lc = 0.014, 0.012, 0.01075, 0.025      # 24/25: bore 24 -> 21.5 mm over 25 mm (standard), O 28 mm (assumption)
    rs_o, rs_i, rs_i_low, Ls = 0.009, 0.00725, 0.00625, 0.020    # 14/20: bore 14.5 -> 12.5 mm over 20 mm (standard), O 18 mm (assumption)
    tilt, R_b, z_rim = math.radians(20.0), 0.028, 0.092          # assumption
    z0n = z_s + top_t
    Ln = (z_rim - z0n) / math.cos(tilt)
    rbi, rsi = r_b - wall, r_s - wall
    body_mesh = revolve([(0.0, 0.0), (r_b, 0.0), (r_s, z_s), (r_s, z0n), (rc_o, z0n), (rc_o, H), (rc_i, H), (rc_i_low, H - Lc), (rc_i_low, z_s),
                         (rsi, z_s), (rbi, bot), (0.0, bot)], sections=64)
    neck_local = revolve([(0.0, -0.004), (rs_o, -0.004), (rs_o, Ln), (rs_i, Ln), (rs_i_low, Ln - Ls), (rs_i_low, -0.0039), (0.0, -0.0039)], sections=32)
    # (the neck's visual is a tube closed by a thin disc at its foot, inside the shoulder plate; the shoulder's visual has no holes: see limitations)

    def neck_T(az):
        T = trimesh.transformations.rotation_matrix(az, [0, 0, 1]) @ trimesh.transformations.translation_matrix([R_b, 0.0, z0n]) \
            @ trimesh.transformations.rotation_matrix(tilt, [0, 1, 0])
        return T

    AZ = {"port_1": math.pi, "port_2": 0.0, "port_3": math.pi / 2, "port_4": -math.pi / 2}   # port_1 at -x, port_2 at +x, port_3 +y (back), port_4 -y (front)
    necks = []
    for az in AZ.values():
        m = neck_local.copy()
        m.apply_transform(neck_T(az))
        necks.append(m)
    vis = trimesh.util.concatenate([body_mesh] + necks)
    glass_vol = body_mesh.volume + 4 * (math.pi * (rs_o ** 2 - ((rs_i + rs_i_low) / 2) ** 2) * Ln)
    m_body = glass_vol * BORO
    a = LabwareAsset("pine_rrpg022_rde_cell", "labware.pine_rrpg022_rde_cell",
                     "Pine Research RRPG022 旋转圆盘/环盘电极电解池（150 mL，中心 24/25 口 + 四个 14/20 侧口，AKCELL2 套件的池体）",
                     "Pine Research RRPG022 RDE/RRDE cell, 150 mL (centre 24/25 port, four 14/20 side ports; the cell of kit AKCELL2)",
                     "containers", "labware.container.cell", "passive",
                     sources=_src("pine_rrpg022_cell", "pine_port_adapters", "taper_joint_sizes", "pine_rrpg022_shape_assumption", "robot_access"),
                     description_zh="Pine Research 标准容量 RDE/RRDE 电解池 RRPG022（套件 AKCELL2 的池体）：硼硅玻璃，最大 150 mL，高 10 cm；中心 24/25 磨口"
                                    "让旋转电极轴通过，四个 14/20 侧口装参比、对电极和通气附件（Pine 产品页与 DRP10070）。电极靠 Pine 的 PTFE 14/20 转接头"
                                    "夹在侧口里、可调浸入深度。池体直径、侧口角度和位置厂家未公布：按厂家产品渲染图估计（假设，已标注）。")
    col = ring_boxes(r_b, bot, r_s, z_s, wall, 20) + [_cyl(r_b, bot, 0.0)]
    col += ring_boxes(rc_o, z0n, rc_o, H, rc_o - rc_i, 12)                       # centre neck (bore 24 mm; the taper to 21.5 mm is not in the collision)
    # shoulder plate: four radial bars between the ports, a rim piece outside each port, an inner piece between each port and the centre neck
    bar_w = 2 * R_b * math.sin(math.pi / 4) - 2 * rs_o - 0.002
    for k in range(4):
        az = math.pi / 4 + k * math.pi / 2
        rm = (rc_o + r_s) / 2
        col.append(Prim("box", [r_s - rc_o, bar_w, top_t], [rm * math.cos(az), rm * math.sin(az), z_s + top_t / 2], [0.0, 0.0, az]))
    for az in AZ.values():
        ro = (R_b + rs_o + 0.0035 + r_s) / 2
        col.append(Prim("box", [r_s - (R_b + rs_o + 0.0035), 0.024, top_t], [ro * math.cos(az), ro * math.sin(az), z_s + top_t / 2], [0.0, 0.0, az]))
        ri = (rc_o + R_b - rs_o) / 2
        col.append(Prim("box", [max(R_b - rs_o - rc_o, 0.002), 0.018, top_t], [ri * math.cos(az), ri * math.sin(az), z_s + top_t / 2], [0.0, 0.0, az]))
        for p in ring_boxes(rs_o, 0.0, rs_o, Ln, rs_o - rs_i, 10):                 # side neck (bore 14.5 mm; taper not in the collision)
            col.append(transform_prim(p, neck_T(az)))
    a.add(Link("body", "池身", "盛放电解液；中心口过旋转电极轴，侧口装参比/对电极", "硼硅玻璃：倒锥台池体 + 五个磨口颈（外形为估计）",
               visual=[(vis, GLASS_CLEAR)], collision=col, solid_collision=[_cyl(r_s, H, 0.0)], mass_kg=m_body, mass_evidence="assumption",
               mass_note_zh="建模玻璃体积 × 2230 kg/m3（外形为估计）", material="borosilicate_3_3", geometry_evidence="assumption",
               geometry_note_zh="高 10 cm、口径 24/25 与 14/20 为厂家/标准数据；池体直径、侧口角度/位置、壁厚为按渲染图的估计"))
    interior = [(rbi, bot), (rsi, z_s)]
    brim = inner_volume_below(interior, z_s)
    nominal = 150e-6
    # the grip: a level hand on the top of the centre neck, its pads (21 mm high) over the side necks' rims.  Not from above over the body
    # (the shoulder, 85 mm, is wider than the hand opens); not lower on the centre neck (the side necks stand on every side of an open hand);
    # not on the body with a level hand (at the 35 mm the palm needs over the surface the frustum is 67-78 mm across under an 80 mm hand).
    z_pad0 = z_rim + 0.002
    z_g = z_pad0 + 0.0105
    fr = top_down_frames(z_g, H, 2 * rc_o, yaw_free=True, contact_z=(z_pad0, H), note_zh="平手夹中心 24/25 颈的顶端（指垫下缘高于侧颈口 2 mm，夹住颈顶约 6 mm）；肩部宽于手的开度，不能从上方夹池体")
    fr["grasp"]["holds"] = "neck"
    fr["grasp"]["level_only"] = True
    fr["grasp"]["evidence"] = "assumption (the side necks' rim height under the centre neck's top is an estimate from the maker's pictures)"
    ports = {}
    for name, az in AZ.items():
        T = neck_T(az)
        rim = (T @ np.array([0.0, 0.0, Ln, 1.0]))[:3]
        ax = (T[:3, :3] @ np.array([0.0, 0.0, 1.0]))
        ports[name] = {"joint": "14/20", "rim_centre_m": [round(float(v), 5) for v in rim], "axis_out": [round(float(v), 5) for v in ax],
                       "bore_m": [2 * rs_i, 2 * rs_i_low], "ground_length_m": Ls, "fits": ["reference_electrode", "counter_electrode"],
                       "hold": "a PTFE 14/20 adapter gripping the electrode body at an adjustable depth (source pine_port_adapters); the adapter itself is not modelled",
                       "evidence": "position and angle: assumption (pine_rrpg022_shape_assumption); joint size: maker"}
    a.labware = {
        "type_id": a.asset_type_id, "family": "electrochemical_cell", "labware_class": "cell", "fits": ["electrochemical_cell", "rde_cell", "open_vessel"],
        "maker": "Pine Research", "model": "Rotating Disk/Ring-Disk Standard Volume Cell (cell only; kit AKCELL2)", "catalogue_no": "RRPG022",
        "nominal_capacity_m3": nominal, "nominal_capacity_evidence": "documented (maker: 150 mL maximum)", "brim_capacity_m3": round(brim, 9),
        "brim_capacity_note": "the modelled interior up to the shoulder (shape assumed)",
        "outer": {"height_m": H, "base_diameter_m": 2 * r_b, "shoulder_diameter_m": 2 * r_s, "source_id": "pine_rrpg022_shape_assumption",
                  "profile_rz_m": [[r_b, 0.0], [r_s, z_s], [round(R_b + rs_o + math.sin(tilt) * Ln, 5), z0n], [round(R_b + rs_o + math.sin(tilt) * Ln, 5), H]],
                  "profile_note": "outer radius against height: the frustum, then the circle round the side necks' rims",
                  "height_source_id": "pine_rrpg022_cell"},
        "interior": {"shape": "frustum", "radius_m": round(rbi, 5), "radius_top_m": round(rsi, 5), "floor_m": bot, "height_m": z_s,
                     "neck_radius_m": rc_i, "body_top_m": z_s,
                     "profile_rz_m": [[round(r, 5), round(z, 5)] for r, z in interior],
                     "opening": {"centre_m": [0.0, 0.0, H], "radius_m": rc_i, "what": "centre 24/25 port"},
                     "note_zh": "倒锥台内腔（估计）；液位由体积按锥台积分得到"},
        "ports": {"centre": {"joint": "24/25", "rim_centre_m": [0.0, 0.0, H], "axis_out": [0.0, 0.0, 1.0], "bore_m": [2 * rc_i, 2 * rc_i_low],
                             "ground_length_m": Lc, "fits": ["rotating_electrode_shaft"], "evidence": "joint size: maker"}, **ports},
        "closure": None, "closure_note": "open ports (PTFE stoppers RRPG085K1 / RRPG085K2 of the kit are not modelled)",
        "frames": fr, "empty_mass_kg": round(m_body, 5), "mass_evidence": "computed from the modelled glass volume (shape assumed; no maker mass)",
        "franka_grasp_ok": True, "stands_upright": True,
        "storage_note_zh": "放玻璃器皿柜（glassware_cabinet）",
    }
    a.prop("body", "height_m", H, "m", "总高（厂家）", "documented", ["pine_rrpg022_cell"])
    a.prop("body", "max_volume_m3", nominal, "m3", "最大容积 150 mL（厂家）", "documented", ["pine_rrpg022_cell"])
    a.prop("body", "side_port_tilt_rad", tilt, "rad", "侧口与竖直夹角（按渲染图估计）", "assumption", ["pine_rrpg022_shape_assumption"])
    a.prop("body", "shoulder_diameter_m", 2 * r_s, "m", "肩部外径（按渲染图估计）", "assumption", ["pine_rrpg022_shape_assumption"])
    a.limitations_zh = ["厂家只公布了高度、最大容积和磨口规格；池体直径、侧口角度和位置、壁厚、质量为估计（已标注）。",
                        "肩部画成平板且外观网格未开孔（碰撞体在五个口处是开的）；磨口锥度只在外观里，碰撞体用大端口径。",
                        "PTFE 塞子、通气附件和电极转接头未建模。"]
    return a


# ================================================================================================ Pine RREF0021 Ag/AgCl reference
KCL_4M = 1180.0                     # 4 mol/L KCl in water at 25 C (about 1.18 g/cm3), the RREF0021 filling (only the mass uses it)
EPOXY = 1150.0                      # cast epoxy (typical 1.1-1.2 g/cm3), the AFCTR5 shroud (assumption)
CAP_BLACK = (0.06, 0.06, 0.07, 1.0)


def _long_rod_common(a, lying_note):
    a.labware["stands_upright_note"] = "a rod: it lies in the rotator's electrode tray and is held in a 14/20 side port of the RDE cell when in use"
    a.labware["port_mount"] = {"joint": "14/20", "held_by": "PTFE adapter of the electrode's kit (grips the body at an adjustable depth; not modelled)",
                               "source_id": "pine_port_adapters"}
    a.labware["storage_note_zh"] = lying_note


def build_pine_rref0021() -> LabwareAsset:
    """Pine Research RREF0021: the standard (9.5 mm) single-junction Ag/AgCl reference electrode of the RDE cell kits (new-120, 2026-11-11, user
    decisions D17 / D38).  Maker data: 9.5 mm body, 19 cm long, ceramic frit, 4 M KCl with AgCl, +199 mV vs NHE, 1.6 x 8.5 mm brass pin."""
    r, L, r_pin, L_pin = 0.00475, 0.190, 0.0008, 0.0085
    L_body = L - L_pin
    a = LabwareAsset("pine_rref0021_agagcl_reference", "labware.pine_rref0021_agagcl_reference",
                     "Pine Research RREF0021 银/氯化银参比电极（单液接，4 M KCl + AgCl，+0.199 V vs NHE，Ø9.5 × 190 mm）",
                     "Pine Research RREF0021 Ag/AgCl reference electrode, single junction (4 M KCl with AgCl, +0.199 V vs NHE, 9.5 mm x 190 mm)",
                     "consumables", "labware.tool.electrode", "passive",
                     sources=_src("pine_rref0021", "pine_port_adapters", "pine_long_electrode_assumption", "material_densities_echem", "robot_access"),
                     description_zh="Pine Research 标准尺寸单液接 Ag/AgCl 参比电极 RREF0021：硼硅玻璃杆 Ø9.5 mm、长 19 cm，陶瓷液接，内充 4 M KCl（含 AgCl），"
                                    "标准电位 +199 mV vs NHE（Pine 产品页）。穿过电解池的 14/20 侧口，由随附的 PTFE 转接头夹住、可调浸入深度。"
                                    "顶部黑色护帽的外径厂家未公布（外观按杆径画，已标注）。")
    body = [_cyl(r, L_body, 0.0)]
    pin = [_cyl(r_pin, L_pin, L_body)]
    frit = [_cyl(0.0015, 0.0006, 0.0)]
    cap = [_cyl(r + 0.0001, 0.045, L_body - 0.045)]
    wall = 0.001
    rho = (1.0 - ((r - wall) / r) ** 2) * BORO + ((r - wall) / r) ** 2 * KCL_4M
    m_body = _vol(body) * rho
    a.add(Link("body", "电极体", "陶瓷液接端浸入溶液，提供稳定的参比电位", "硼硅玻璃杆 Ø9.5 mm（厂家），内充 4 M KCl + AgCl；陶瓷液接在下端",
               visual=[(_mesh(body), GLASS_CLEAR), (_mesh(cap), CAP_BLACK, {"name": "top_cap"}), (_mesh(frit), PTFE_WHITE, {"name": "frit"})],
               collision=body, solid_collision=body, mass_kg=m_body, mass_evidence="assumption",
               mass_note_zh="建模体积 ×（1 mm 玻璃壁 2230 + 4 M KCl 1180 kg/m3 的体积平均，假设）", material="borosilicate_kcl",
               geometry_evidence="documented", geometry_note_zh="杆径 9.5 mm、总长 19 cm 为厂家数据；顶部护帽外径未公布"))
    a.add(Link("pin", "接线插针", "接恒电位仪参比电极夹", "黄铜插针 Ø1.6 × 8.5 mm（厂家）", parent="body", visual=[(_mesh(pin), PIN_GOLD)],
               collision=pin, solid_collision=pin, mass_kg=_vol(pin) * BRASS, mass_evidence="assumption", material="brass",
               geometry_evidence="documented"))
    _electrode_common(a, "reference_electrode", ["reference_electrode", "port_14_20"], "Pine Research",
                      "Reference Electrode, Silver/Silver Chloride, Single Junction (standard, 9.5 mm OD)", "RREF0021",
                      {"role": "reference", "kind": "silver/silver chloride electrode, single junction", "reference_id": None,
                       "reference_id_note": "no record of the Gamry reference library has this filling (4 M KCl with AgCl); the electrode's own documented "
                                            "potential is used (world/echem.electrode_reference_vs_she)",
                       "potential_vs_she_v": 0.199, "potential_evidence": "documented (Pine RREF0021 page: 'Standard potential +199 mV vs NHE')",
                       "potential_source_id": "pine_rref0021", "fill": "4 M KCl with AgCl", "junction": "ceramic", "tip_diameter_m": 2 * r},
                      L, 2 * r, sum(l.mass_kg for l in a.links), "放旋转电极附件盘（rde_tray）；长期存放时液接端浸在 4 M KCl 中")
    _long_rod_common(a, "放旋转电极附件盘（rde_tray）；长期存放时液接端浸在 4 M KCl 中")
    a.prop("body", "potential_vs_she_v", 0.199, "V", "标准电位 +199 mV vs NHE（厂家）", "documented", ["pine_rref0021"])
    a.prop("body", "body_diameter_m", 2 * r, "m", "杆径 9.5 mm（厂家）", "documented", ["pine_rref0021"])
    a.prop("body", "length_m", L, "m", "长度 19 cm（厂家）", "documented", ["pine_rref0021"])
    a.limitations_zh = ["电位取厂家标称值（典型偏差 ±3–5 mV 未建模）；温度系数与液接电位不建模。", "顶部护帽外径、玻璃壁厚、质量为假设；PTFE 转接头未建模。"]
    return a


# ================================================================================================ Pine AFCTR5 Pt coil counter electrode
def build_pine_afctr5() -> LabwareAsset:
    """Pine Research AFCTR5: the platinum coil counter electrode for a 14/20 port (new-120, 2026-11-11, user decisions D17 / D38).  Maker data:
    6.5 mm shroud, 180 mm long, 0.5 mm Pt wire with 4.7 cm2, 1.3 g of platinum, 1.5 x 7 mm gold-plated pin.  The coil's size is not published."""
    r, L, r_pin, L_pin, L_coil = 0.00325, 0.180, 0.00075, 0.007, 0.025
    r_wire, area, m_pt = 0.00025, 4.7e-4, 0.0013
    L_sh = L - L_pin - L_coil
    a = LabwareAsset("pine_afctr5_pt_coil_counter", "labware.pine_afctr5_pt_coil_counter",
                     "Pine Research AFCTR5 铂丝线圈对电极（14/20 口用，Ø6.5 × 180 mm，铂丝面积 4.7 cm²）",
                     "Pine Research AFCTR5 platinum coil counter electrode for a 14/20 port (6.5 mm x 180 mm, 4.7 cm2 of Pt wire)",
                     "consumables", "labware.tool.electrode", "passive",
                     sources=_src("pine_afctr5", "pine_port_adapters", "pine_long_electrode_assumption", "material_densities_echem", "robot_access"),
                     description_zh="Pine Research 铂对电极组件 AFCTR5：环氧护套 Ø6.5 mm、长 180 mm，下端为 Ø0.5 mm 铂丝绕成的线圈（面积约 4.7 cm²、铂 1.3 g），"
                                    "顶端 1.5 × 7 mm 镀金插针（Pine 产品页）。用 7 mm→14/20 的 PTFE 转接头装在电解池侧口，可调浸入深度。"
                                    "线圈外形厂家未公布（按 Ø6.5 × 25 mm 包络画，假设）；套件里的 12 mm 砂芯隔离管未建模。")
    coil = [_cyl(r, L_coil, 0.0)]
    shroud = [_cyl(r, L_sh, L_coil)]
    pin = [_cyl(r_pin, L_pin, L_coil + L_sh)]
    a.add(Link("body", "护套与铂线圈", "铂线圈浸入溶液作对电极", "环氧护套 Ø6.5 mm（厂家）+ 下端铂丝线圈（Ø0.5 mm 丝、4.7 cm²，厂家；包络 Ø6.5 × 25 mm 为假设）",
               visual=[(_mesh(shroud), BODY_DARK), (_mesh(coil), PT_GREY, {"name": "coil"})], collision=shroud + coil,
               solid_collision=shroud + coil, mass_kg=_vol(shroud) * EPOXY + m_pt, mass_evidence="assumption",
               mass_note_zh="护套体积 × 环氧 1150 kg/m3（假设）+ 铂 1.3 g（厂家）", material="epoxy_platinum", geometry_evidence="documented",
               geometry_note_zh="护套直径、总长为厂家数据；线圈包络为假设"))
    a.add(Link("pin", "接线插针", "接恒电位仪对电极夹", "镀金插针 Ø1.5 × 7 mm（厂家）", parent="body", visual=[(_mesh(pin), PIN_GOLD)],
               collision=pin, solid_collision=pin, mass_kg=_vol(pin) * BRASS, mass_evidence="assumption", material="brass",
               geometry_evidence="documented"))
    _electrode_common(a, "counter_electrode", ["counter_electrode", "port_14_20"], "Pine Research",
                      "Counter Electrode Assembly, Platinum (Pt), 14/20", "AFCTR5",
                      {"role": "counter", "material": "platinum", "wire_diameter_m": 2 * r_wire, "wire_length_m": round(area / (2 * math.pi * r_wire), 4),
                       "area_m2": area, "area_evidence": "documented (Pine AFCTR5 page: wire surface area 4.7 cm2)", "platinum_mass_kg": m_pt,
                       "coil_envelope_m": [2 * r, L_coil], "coil_envelope_evidence": "assumption"},
                      L, 2 * r, sum(l.mass_kg for l in a.links), "放旋转电极附件盘（rde_tray）")
    _long_rod_common(a, "放旋转电极附件盘（rde_tray）")
    a.prop("body", "wire_area_m2", area, "m2", "铂丝面积 4.7 cm²（厂家）", "documented", ["pine_afctr5"])
    a.prop("body", "body_diameter_m", 2 * r, "m", "护套直径 6.5 mm（厂家）", "documented", ["pine_afctr5"])
    a.prop("body", "length_m", L, "m", "长度 180 mm（厂家）", "documented", ["pine_afctr5"])
    a.limitations_zh = ["线圈只画包络，世界里不计对电极的极化；砂芯隔离管与 PTFE 转接头未建模。", "护套密度与质量为假设（铂质量为厂家数据）。"]
    return a


BUILDERS = {
    "chi_chi104_gc_disk_3mm": build_chi104,
    "chi_chi115_pt_wire_counter": build_chi115,
    "chi_chi150_sce": build_chi150,
    "pine_afe6r1pt_gc_rrde": build_pine_rrde,
    "ika_electrasyn_electrode_graphite": build_ika_graphite,
    "ika_electrasyn_vial_10ml": build_ika_vial10,
    "chi_chi222_glass_cell": build_chi222_cell,          # world-text-3, 2026-11-03 (CV cell of the Gamry golds)
    "pine_rrpg022_rde_cell": build_pine_rrpg022_cell,    # new-86, 2026-11-10 (user decision D17: RDE cell of the WaveVortex 10 golds)
    "pine_rref0021_agagcl_reference": build_pine_rref0021,   # new-120, 2026-11-11 (user decisions D17 / D38: the cell's own long electrodes)
    "pine_afctr5_pt_coil_counter": build_pine_afctr5,
}

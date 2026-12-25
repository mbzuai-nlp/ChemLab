"""Storage holders and the Kjeldahl weighing boat (round E2, robot storage, 2026-10-31).

Real-lab storage for labware that does not stand by itself on a flat surface or is too thin for a robot to pick flat:

* labware.velp_dk6_sample_rack_a00000395 - VELP Scientifica sample rack for the DK 6 digester, article A00000395 (positions the
  Kjeldahl test tubes; the DK 6 takes 6 test tubes of 250 mL, O 42 mm): holds labware.velp_kjeldahl_tube_42x300 upright.
* labware.velp_nfree_weighing_boat_cm0486000 - VELP nitrogen-free weighing boat 58 x 10 x 10 mm, article CM0486000 (100 pcs/box) =
  MACHEREY-NAGEL MN 808 weighing boat, REF 486000 (special nitrogen-free parchment, for Kjeldahl nitrogen determinations).
* labware.nalgene_unwire_rack_13mm_5970_0013 - Thermo Scientific Nalgene Unwire test tube rack for 13 mm tubes, 5970-0013 (72
  positions, 6 x 12, 200 x 102 x 57 mm, three tiers, polypropylene): the 10 mm NMR tubes (Wilmad 513-7PP-7).
* labware.belart_nmr_rack_5mm_f18854_0005 - SP Bel-Art NMR sample tube rack for 5 mm tubes, F18854-0005 (72 places, polypropylene,
  21 x 11 x 22 cm; holed upper deck, solid lower deck): the 4 mm EPR tubes (Wilmad 707-SQ-250M).
* labware.wheaton_slide_rack_900204 - DWK Wheaton glass slide rack 900204, the rack of the 900200 staining dish kit (20 slides of
  75 x 25 mm, standing on their long edge): the plain microscope slides (Marienfeld).
* labware.chemglass_tlc_rack_cg1185_10 - Chemglass TLC tank rack CG-1185-10 (PTFE-coated aluminium, 10 x 10 / 10 x 5 cm plates, 12 plates
  of 1.59 mm or 6 of 3.1 mm): the 10 x 10 cm HPTLC glass plates (Merck 105629) on edge.
* labware.pine_ref_storage_akrefhut2 - Pine Research reference electrode storage vessel kit AKREFHUT2 (500 mL electrolyte, four side
  ports 14/20 and a centre port 14/20 for 9.5 mm OD reference electrodes, two 24/25 ports): the saturated calomel electrode (CHI150)
  hangs with its tip in saturated KCl, as reference electrodes must be stored.

Documented (cited per type): identity, article numbers, capacities, tube / plate / electrode sizes, the overall sizes the listings
give.  Not published, therefore stated assumptions (each in the type's sources): hole / slot layouts and pitches, plate and wall
thicknesses, deck heights, masses (modelled volume x material density).  Robot use: each holder's ports say which positions the
Franka hand with the long fingers can work (``robot_use``; neighbours closer than the fingers need are left empty) - computed in the
round-E2 holder check, not a manufacturer statement.  Items that stand on edge in a holder carry their pose in the port
(``item_rot_xyzw``: the item's own frame as it stands there).

Register: "storage_holders" in build_labware.registries().
"""
from __future__ import annotations

import math

import trimesh

from labware_kit import FRANKA_MAX_GRASP_M, LabwareAsset, Link, Prim, frame, revolve, top_down_frames
from sources import SOURCES as _GLOBAL_SOURCES

ACCESS = "accessed 2026-10-31"
PP, SS304, AL, SODA, BORO, PTFE, PARCHMENT_GSM = 900.0, 7900.0, 2700.0, 2500.0, 2230.0, 2200.0, 0.080
WHITE = (0.94, 0.94, 0.92, 1.0)
STEEL = (0.74, 0.75, 0.77, 1.0)
PTFE_GREY = (0.62, 0.64, 0.66, 1.0)
GLASS = (0.86, 0.93, 0.96, 0.35)
PAPER = (0.97, 0.96, 0.92, 1.0)
ON_EDGE = [0.70710678, 0.0, 0.0, 0.70710678]
"""Item rotation for a flat item standing on its long edge: +90 deg about x (the item's +y points up, its x stays along the rack)."""

LOCAL = {
    "velp_dk6_rack": {
        "kind": "manufacturer",
        "reference": "VELP Scientifica, 'Sample rack for DK6', article A00000395, https://www.velp.com/en-us/sample-rack-for-dk6-v1.aspx; DK 6 "
                     "digester listings (VELP semi-automatic units page https://velp.com/en-ww/semi-automatic-units-1.aspx, Metrolab "
                     "https://metrolab.gr/semi-automatic-units/)",
        "locator": "A00000395: 'Sample rack designed to position Kjeldahl test tubes during the digestion process carried out with the DK 6'; "
                   "DK 6: 6 positions for 250 ml test tubes, O 42 mm (DK 6/48: 48 mm tubes, rack A00000191); " + ACCESS,
        "note": "Identity and capacity of the VELP rack for the 42 mm Kjeldahl tubes; no drawing or size is published.", "licence": "facts"},
    "velp_dk6_rack_assumption": {
        "kind": "assumption", "reference": "frame of the DK 6 sample rack (not published)",
        "locator": "2 x 3 positions at 60 mm pitch; AISI 304 sheet 1.5 mm: bottom plate the tubes stand on, upper plate at 150 mm with "
                   "O 46 mm holes, four O 8 mm corner rods; outer 200 x 140 x 151.5 mm; mass = modelled volume x 7900 kg/m3",
        "note": "assumption", "licence": "n/a"},
    "velp_cm0486000": {
        "kind": "manufacturer",
        "reference": "VELP Scientifica, 'Weighing boats 58x10x10 mm, 100 pcs/box', article CM0486000, "
                     "https://www.velp.com/en-ww/weighing-boats-58x10x10-mm-100-pcsbox.aspx; MACHEREY-NAGEL 'Weighing boats, MN 808, "
                     "Nitrogen-free', REF 486000, https://www.mn-net.com/us/Weighing-boats-MN-808-Nitrogen-free-486000",
        "locator": "VELP: lightweight, nitrogen-free containers for sample weighing, 58 x 10 x 10 mm, 100 pcs/box; MN: REF 486000, "
                   "58 x 10 x 10 mm (also 70 x 23 x 15 mm), special nitrogen-free parchment (cellulose), white, 100 pcs, well suited for "
                   "Kjeldahl nitrogen determinations; " + ACCESS,
        "note": "The N-free boat of the Kjeldahl sample preparation (VELP lists the MN 808 boat under its own code).", "licence": "facts"},
    "nfree_boat_assumption": {
        "kind": "assumption", "reference": "wall of the parchment boat (not published)",
        "locator": "parchment 0.1 mm, basis weight 80 g/m2 (mass = paper area x 0.080 kg/m2); collision walls 1 mm (a rigid stand-in of the "
                   "folded paper); square-cornered box shape", "note": "assumption", "licence": "n/a"},
    "nalgene_unwire_5970_0013": {
        "kind": "publication",
        "reference": "Thermo Scientific Nalgene Unwire test tube rack, 13 mm, white, 5970-0013: Thermo Fisher catalogue listing "
                     "https://thermofisher.com/order/catalog/product/5976-0413 (colour variants 5970-0013 / -0313 / -0413 / -0513), "
                     "Fisher Scientific 10693151, Glas Atelier Saillart listing https://shop-en.glasatelier-saillart.be/VGKL/248759763.html",
        "locator": "72 positions in a 6 x 12 array for 13 mm tubes; 7.75 x 4 x 2.25 in (200 x 102 x 57 mm); three tiers; polypropylene "
                   "(Resmer process); " + ACCESS,
        "note": "General test tube rack; 10 mm NMR tubes are kept in 13 mm racks.", "licence": "facts"},
    "unwire_assumption": {
        "kind": "assumption", "reference": "tier layout of the Unwire rack (not published)",
        "locator": "tiers 3 mm thick at z 0, 27 and 54 mm; upper two holed O 14 mm (maker: opening 13 mm nominal); bottom tier a lattice "
                   "with one O 8 mm opening centred under each position (half the pitch; the maker gives no size) in which a round tube "
                   "bottom rests on the rim (a 10 mm tube's lowest point 2.0 mm under the tier's top); hole pitch 16 mm both ways; mass = "
                   "modelled volume x 900 kg/m3", "note": "assumption", "licence": "n/a"},
    "unwire_flyer": {
        "kind": "manufacturer",
        "reference": "Thermo Scientific flyer 'Won't float, won't fade - Nalgene Unwire test tube racks' COL1345946 0221 "
                     "(https://documents.thermofisher.com/TFS-Assets/LPD/Flyers/COL1345946-LPD-LPE-Unwire-Rack-Flyer-FHR.pdf) and the "
                     "catalogue page https://www.thermofisher.com/order/catalog/product/5970-0013",
        "locator": "flyer p.1 photo: all three tiers of every rack are open lattices (no solid bottom plate); 'molded in a single piece'; "
                   "catalogue page: Shelves 3 Tiers, Diameter Opening 13 mm, Array 6 x 12; accessed 2026-11-11",
        "note": "The bottom tier's opening size is not given: see unwire_assumption.", "licence": "facts"},
    "belart_f18854_0005": {
        "kind": "publication",
        "reference": "SP Bel-Art NMR sample tube rack, 5 mm, F18854-0005 (supplier no. 188540005): Avantor / VWR 60986-335 "
                     "https://avantorsciences.com/ca/en/product/NA1045133/sp-bel-art-nmr-sample-tube-racks-bel-art-products-a-part-of-sp, "
                     "Capitol Scientific https://www.capitolscientific.com/Bel-Art-188540005-NMR-Tube-Rack-White-Polypropylene-72-Place; "
                     "DWK Kimble NMR tube rack 897080-0005 (equivalent, Wilmad 820-A) https://www.dwk.com/kimble-nmr-tube-rack",
        "locator": "72 places for 5 mm NMR tubes, white polypropylene, 21 L x 11 W x 22 H cm; Kimble equivalent: 72 x 3 or 5 mm tubes, "
                   "8-3/8 x 4-1/2 x 8-3/4 in, holed upper deck, solid lower deck; " + ACCESS,
        "note": "NMR / EPR tube rack (thin 3-5 mm tubes).", "licence": "facts"},
    "belart_rack_assumption": {
        "kind": "assumption", "reference": "deck layout of the NMR rack (not published)",
        "locator": "6 rows x 12 columns at 16 x 17.5 mm pitch, holes O 6.5 mm; solid lower deck 3 mm at z 0; holed upper deck 3 mm at "
                   "117-120 mm; end walls 3 mm; a 3 mm centre handle plate along the rack up to 220 mm (the published height); mass = "
                   "modelled volume x 900 kg/m3", "note": "assumption", "licence": "n/a"},
    "wheaton_900200": {
        "kind": "publication",
        "reference": "DWK Wheaton 900200 glass staining dish kit with glass slide rack, handle and cover (rack only 900204, dish 900201): "
                     "Capitol Scientific https://www.capitolscientific.com/Wheaton-Science-900200-20-Slide-Staining-Dish-Kit-Case-of-6; "
                     "Sigma-Aldrich staining dish listings; Thomas Scientific 'staining dishes' https://www.thomassci.com/p/staining-dishes",
        "locator": "holds 10-20 slides of 75 x 25, 75 x 38 or 75 x 51 mm; overall about 105 x 70 x 85 mm; inside bottom about "
                   "91 L x 71 W x 60 D mm; soda-lime glass; " + ACCESS,
        "note": "Slide staining rack: slides stand on edge, the usual way slides are held for handling.", "licence": "facts"},
    "wheaton_rack_assumption": {
        "kind": "assumption", "reference": "the glass slide rack 900204 (no drawing published)",
        "locator": "78 x 66 x 8 mm inside the 91 x 71 mm dish: two end combs 3 mm thick with 20 slots 1.4 mm wide at 3.0 mm pitch, "
                   "8 mm high, holding the slide ends; slides on their long edge on two 3 mm floor bars; the wire handle (removable) not "
                   "modelled; mass = modelled volume x 2500 kg/m3", "note": "assumption", "licence": "n/a"},
    "chemglass_cg1185_10": {
        "kind": "publication",
        "reference": "Chemglass TLC tank rack, PTFE-coated aluminium, CG-1185-10 (for the CG-1184-62 tank): LK Lab listing "
                     "https://lklab.com/product/product_info_print.asp?g_no=13022; Chemglass 'TLC tank racks, PTFE coated aluminum' "
                     "https://chemglass.com/tlc-tank-racks-ptfe-coated-aluminum",
        "locator": "for 10 x 10 cm or 10 x 5 cm TLC plates; capacity 6 plates of 3.1 mm or 12 plates of 1.59 mm; PTFE-coated aluminium; "
                   "used with the CG-1184-62 tank; " + ACCESS,
        "note": "Holds 10 x 10 cm plates upright (on edge).", "licence": "facts"},
    "chemglass_rack_assumption": {
        "kind": "assumption", "reference": "size of the CG-1185-10 rack (not published)",
        "locator": "12 slots 1.8 mm wide at 7.0 mm pitch in two end combs 6 mm thick and 40 mm high holding the plate ends, two 3 mm "
                   "floor bars; outer 108 x 90 x 40 mm; mass = modelled volume x 2700 kg/m3", "note": "assumption", "licence": "n/a"},
    "pine_akrefhut2": {
        "kind": "manufacturer",
        "reference": "Pine Research, Reference Electrode Storage Vessel Kit AKREFHUT2, https://pineresearch.com/products/reference-electrode-storage/; "
                     "OpenTop kit AKREFHUT1 https://pineresearch.com/?p=20372; Pine document DRP10031 (reference electrode storage)",
        "locator": "AKREFHUT2: 500 mL electrolyte, four side ports (14/20) and a centre port (14/20) for standard 9.5 mm OD reference "
                   "electrodes, two 24/25 ports for draining and refilling; AKREFHUT1: removable PTFE lid; a separate vessel per reference "
                   "electrode type; " + ACCESS,
        "note": "Reference electrodes are stored with their tip in their filling electrolyte (saturated KCl for the SCE).", "licence": "facts"},
    "pine_vessel_assumption": {
        "kind": "assumption", "reference": "size of the storage vessel (not published)",
        "locator": "borosilicate cylinder O 95 x 110 mm (inner O 89 mm: 500 mL at 80 mm), wall / floor 3 mm, PTFE lid 20 mm; 14/20 port bore "
                   "14.5 mm, side ports on a 30 mm radius; the electrode hangs on an O-ring adapter with its tip 58 mm below the lid top "
                   "(8 mm in the electrolyte), standing on a PTFE tip rest (a cross of two 8 mm bars on four legs) that stands in for the "
                   "ports' O-ring adapters; mass = modelled volume x density", "note": "assumption", "licence": "n/a"},
    "ika_graphite_12pack": {
        "kind": "manufacturer",
        "reference": "IKA ElectraSyn 2.0 brochure 202101 (Chemistry-Sim/references/manuals/ika_electrasyn2/, local copy, never published); "
                     "distributor listing 'IKA Electrode for ElectraSyn 2.0 Graphite, Pack of 12' "
                     "https://www.labfriend.co.nz/ika-electrode-for-electrasyn-20-graphite-pack-of-12",
        "locator": "brochure p.15 'ELECTRODES': 'Electrode graphite (12 pcs.)', ident 0040002858; listing: manufacturer P/N 0040002858, pack of 12, "
                   "graphite, for ElectraSyn 2.0; no box drawing or size published; " + ACCESS,
        "note": "The 12-pack the graphite plate electrodes come in; the holder follows that box.", "licence": "facts (page references)"},
    "ika_box_assumption": {
        "kind": "assumption", "reference": "insert of the 12-pack box (not published)",
        "locator": "polypropylene box 160 x 60 x 20 mm, floor 3 mm, a 17 mm insert with 12 slots 8.6 x 2.6 mm in 2 rows x 6 (24 mm pitch "
                   "along the plates' 8 mm width, 26 mm between the rows); the plates stand in the slots working end down (52.5 mm tall, "
                   "35.5 mm above the box); lid not modelled; mass = modelled volume x 900 kg/m3", "note": "assumption", "licence": "n/a"},
    "robotiq_2f140": {
        "kind": "manufacturer",
        "reference": "Robotiq 2F-85 & 2F-140 instruction manual, section 6 'Specifications' "
                     "https://assets.robotiq.com/website-assets/support_documents/document/online/2F-85_2F-140_TM_InstructionManual_HTML5_20190503.zip/"
                     "2F-85_2F-140_TM_InstructionManual_HTML5/Content/6.%20Specifications.htm; Robotiq adaptive grippers product sheet",
        "locator": "2F-140: stroke 140 mm; grip force 10-125 N; closing speed 30-250 mm/s; mass 1025 g; payload 2.5 kg (friction and form-fit "
                   "grasp); maximum height 232.8 mm; maximum width 202.1 mm; a Robotiq coupling is mandatory (bolt patterns incl. ISO 9409-1 "
                   "50-4-M6); " + ACCESS,
        "note": "The clamp's actuator: a Robotiq 2F-140 mounted fixed, fingers up.", "licence": "facts"},
    "eo_breadboard_200": {
        "kind": "publication",
        "reference": "Edmund Optics 200 mm x 200 mm breadboard (metric), https://www.edmundoptics.com/p/200mm-x-200mm-breadboard/3725/",
        "locator": "black anodized aluminium, 200 x 200 mm, 13 mm thick, 64 holes, flatness 0.18 mm / 300 mm (listing as indexed); " + ACCESS,
        "note": "The bench base plate the gripper is bolted to.", "licence": "facts"},
    "clamp_vjaw_assumption": {
        "kind": "assumption", "reference": "V-jaws, bed, coupling and housing of the bench clamp (own design; the 2F-140 housing drawn only in figures)",
        "locator": "aluminium V-jaws, 150 deg included V (flanks 15 deg off the jaw face), faces 40 mm wide x 20 mm high (low, so the Franka's "
                   "50.9 mm long-finger pads reach the cap of a 32 mm vial above them), flank plates 12 mm; "
                   "a 150 deg V centres O 6.8-133 mm objects inside the 140 mm stroke (half-opening = r / cos 15 deg: 2 mL vial 6.1 mm, "
                   "Winchester 2.5 L 68.8 mm of 70); the real 2F-140 fingers move on a linkage - here straight prismatic jaws (its "
                   "parallel-grip mode); a 150 x 80 x 10 mm bed on the housing that the objects stand on, the jaws sliding 1 mm above it; "
                   "housing a 149 x 68 x 180 mm box (to the published 232.8 mm height); coupling O 75 x 13.5 mm; masses: plate and jaws "
                   "aluminium 2700 kg/m3, gripper 1.025 kg (documented)", "note": "assumption", "licence": "n/a"},
    "clamp_low_assumption": {
        "kind": "assumption", "reference": "the low-profile mounting of the 2F-140 (own design)",
        "locator": "the gripper lies on its side on a 200 x 360 x 13 mm aluminium plate (the Edmund Optics metric breadboard range; this size "
                   "assumed), coupling on a 120 x 10 x 60 mm right-angle bracket at the back, housing 149 wide x 180 long x 68 high behind the "
                   "jaws (front face 75 mm behind the jaw centre, clear of a 133 mm bottle); our V-jaws 14 mm high on 8 mm finger arms reaching back to the fingers; a 3 mm bed "
                   "the containers stand on, its top 16 mm above the worktop", "note": "assumption", "licence": "n/a"},
    "bbraun_sterican": {
        "kind": "manufacturer",
        "reference": "B. Braun Sterican disposable needles (Faust product 6071720, https://faust.ch/en/Disposable-needles-Sterican-PP-Stainless-"
                     "steel/6071720; 0.80 x 120 mm G21 REF 4665643 in distributor listings, e.g. LabFriend / John Morris 'Sterican Needles, "
                     "0.80 x 120 mm, Green, G 21, Sterile')",
        "locator": "'Thin-walled needles, stainless chromium-nickel steel ... Transparent Luer-Lock plastic hub, Polypropylene, colour-coded "
                   "hub conforms to ISO 6009'; variant 20 G x 2 3/4 in, length 70 mm, article 4665791B; 0.80 x 120 mm G 21 = 4665643; "
                   "accessed 2026-11-01", "note": "The drawing needles of the syringe draws.", "licence": "facts"},
    "sterican_geometry_assumption": {
        "kind": "assumption", "reference": "hub and sheath of the Sterican needle (not published)",
        "locator": "Luer-Lock PP hub O 7.5 x 15 mm (it adds 8 mm below the syringe's Luer tip); cannula wall 0.1 mm; PP sheath O 5 mm, 3 mm "
                   "longer than the cannula, sitting 7 mm over the hub collar; masses = modelled volume x density (steel 7900, PP 900)",
        "note": "assumption", "licence": "n/a"},
    "bbraun_medibox_08": {
        "kind": "publication",
        "reference": "B. Braun Medibox needle and waste container 0.8 L: Faust listing https://faust.ch/en/Needles-and-waste-containers-Medibox/6314344 "
                     "(Faust cat. no. 6.314 344) and Th. Geyer / other distributor listings giving B. Braun article no. 9193424 for the same "
                     "0.8 l, 98 x 98 x 180 mm size",
        "locator": "nominal capacity 0.8 l, filling capacity 0.67 l, dimensions (W x D x H) 98 x 98 x 180 mm; accessed 2026-11-01",
        "note": "Sharps container for the used needles.", "licence": "facts"},
    "medibox_assumption": {
        "kind": "assumption", "reference": "wall, lid and opening of the Medibox (not published)",
        "locator": "PP walls 2 mm, a lid 10 mm thick with an O 30 mm drop opening centred; mass = modelled volume x 900 kg/m3", "note": "assumption",
        "licence": "n/a"},
    "nalgene_unwire_5970_0020": {
        "kind": "publication",
        "reference": "Thermo Scientific Nalgene Unwire test tube rack, 20 mm, white, 5970-0020: Sigma-Aldrich listing R6266 / Capitol Scientific "
                     "(5970-0220 yellow variant) https://www.capitolscientific.com/Nalgene-5970-0220-Unwire-Test-Tube-Rack-for-20mm-Tubes-40-Well-"
                     "Yellow-ResMer-Acetal-Plastic-T; Thermo Fisher https://thermofisher.com/order/catalog/product/5970-0020",
        "locator": "40 positions, 4 x 10 array, 20 mm tubes; 250 x 102 x 83 mm (L x W x H); ResMer polyketone; accessed 2026-11-01",
        "note": "Holds the syringe-draw sources that do not stand (15 mL tubes, quartz UV vessels).", "licence": "facts"},
    "unwire20_assumption": {
        "kind": "assumption", "reference": "tier layout of the 20 mm Unwire rack (not published)",
        "locator": "solid floor 3 mm at z 0, holed tiers 3 mm at 40 and 80 mm (holes O 21.5 mm), pitch 25 x 25 mm; mass = modelled volume x 1240 kg/m3 "
                   "(polyketone)", "note": "assumption", "licence": "n/a"},
    "ika_stand_parts": {
        "kind": "publication",
        "reference": "IKA support rod H 16 V (IKA 0001545100; Fisher 01183250), boss head clamp H 44 (IKA 0002437700), universal clamp R 350 "
                     "(IKA 0001752900): Fisher Scientific / Spectrum Chemical / DKSH listings, e.g. https://www.spectrumchemical.com/ika-174-h-44-"
                     "boss-head-clamp-321984, https://www.fishersci.ch/shop/products/universal-clamps/10768532; RCT basic package (scope of "
                     "delivery: H 16 V, R 350, 2 x H 44, H 38)",
        "locator": "H 16 V: stainless AISI 304, O 10 x 450 mm, screws into the stirrer's M 10 bushing; H 44: cast aluminium, stand O 10-11 mm, "
                   "arm O 11 mm, arm up to 200 mm, load up to 1 kg; R 350: clamps flask necks, condensers etc. up to 110 mm; accessed 2026-11-01",
        "note": "The stand clamp a lab uses to hold a vessel on an IKA hotplate.", "licence": "facts"},
    "ika_stand_assumption": {
        "kind": "assumption", "reference": "the R 350 jaws and the stand's placement on the RCT digital (own model)",
        "locator": "rod in the RCT digital's stand hole (asset port stand_hole, 0.062 / 0.118 m from the plate centre: 87.7 mm to the vessel axis); "
                   "boss 30 x 40 x 50 mm; arm O 11 mm; two padded jaws as 150 deg V pads 30 mm wide x 20 mm high, 55 mm travel each (110 mm "
                   "opening), closing across the arm; the real R 350 is tightened by a wing screw - here its jaws are driven like the bench "
                   "clamp's (the executor closes / opens them); jaw centre 50 mm above the plate", "note": "assumption", "licence": "n/a"},
    "holder_robot_check": {
        "kind": "code", "reference": "round-E2 holder check (Franka hand, long fingers 9.25 mm thick, 50.9 mm pad with the TCP at its middle, "
                                     "80 mm stroke; fingers open 3 mm wider than the item per side)",
        "locator": "robot_use of each port: the opened fingers clear the holder's parts and the items in the other robot_use ports",
        "note": "Which positions a robot uses; not a manufacturer statement.", "licence": "project"},
    "bochem_3343": {
        "kind": "manufacturer",
        "reference": "Bochem 3343 microspoon spatula, 150 mm, 18/10 stainless steel, Type 1 spoon shape (distributor part 6.076 691): LabFriend "
                     "listings https://www.labfriend.co.nz/bochem-microspoon-spatula-150mm-1810-stainless-steel-4x6mm-spoon and "
                     "https://www.labfriend.com.au/bochem-microspoon-spatula-150mm-1810-stainless-steel-4x6mm-spoon; analytics-shop BO3343 "
                     "https://www.analytics-shop.com/gb/bo3343",
        "locator": "'Manufacturer P/N 3343'; 'Overall length 150 mm'; 'Dim. spoon (WxL) 4 x 6 mm'; 'Dim. spatula (WxL) 5 x 45 mm'; "
                   "'Material: Stainless steel 1.4301' (18/10); weight not listed; accessed 2026-11-01",
        "note": "The narrow-neck micro spatula (spoon 4 mm wide).", "licence": "facts"},
    "sigma_271004": {
        "kind": "manufacturer",
        "reference": "Sigma-Aldrich 271004 Acetonitrile anhydrous, 99.8 %, packaged in Sure/Seal (product page https://www.sigmaaldrich.com/US/en/"
                     "product/sial/271004; Merck listing https://www.merckmillipore.com/PF/en/product/sial/271004); Sure/Seal technical article "
                     "https://www.sigmaaldrich.com/US/en/technical-documents/technical-article/chemistry-and-synthesis/organic-reaction-toolbox/sureseal; "
                     "anhydrous solvents brochure https://b2bqws.sigmaaldrich.com/deepweb/assets/sigmaaldrich/marketing/global/documents/899/249/"
                     "anhydrous-solvents-brochure-ms.pdf",
        "locator": "271004-100ML: 100 mL in a Sure/Seal bottle; the Sure/Seal closure: 'advanced plug-style liner with an airtight elastomer "
                   "and crimp cap design'; brochure: water < 0.001 % for 271004, three liner materials for solvent compatibility (a gray "
                   "liner for acetonitrile); accessed 2026-11-01 (listing and search-engine excerpts)",
        "note": "The anhydrous acetonitrile stock in its septum-sealed bottle (user-approved 11-01).", "licence": "facts"},
    "aldrich_al134": {
        "kind": "publication",
        "reference": "Aldrich Technical Bulletin AL-134, 'Handling Air-Sensitive Reagents' (Sigma-Aldrich, https://www.sigmaaldrich.com/deepweb/"
                     "assets/sigmaaldrich/marketing/global/documents/685/583/al_techbull_al134.pdf); Sigma-Aldrich Suba-Seal 33 septum Z558265 "
                     "'fits neck I.D. 17.5 mm, for use with Sure-Seal bottles'; PTFE-faced liner Z244473, 26 mm",
        "locator": "AL-134: reagents 'normally 800 ml in the 32-oz Sure/Seal bottle and 100 ml in the 4-oz Sure/Seal bottle'; the crown cap "
                   "with a hole over the elastomer liner, a plastic cap over the crown; septum Z558265 for a 17.5 mm neck bore; crown liner "
                   "26 mm; accessed 2026-11-01 (search-engine excerpts)",
        "note": "Bottle size and the crown / liner / neck numbers of the Sure/Seal system.", "licence": "facts"},
    "sureseal_geometry_assumption": {
        "kind": "assumption", "reference": "Sure/Seal 100 mL (4-oz) bottle body (no drawing published)",
        "locator": "a 4-oz Boston-round-type glass bottle with a 26 mm crown finish: body O 51 mm, straight to 72 mm, rounded shoulder to the "
                   "neck at 88 mm, neck O 26.5 mm (crown bead) to 104 mm, bore O 17.5 mm (the Suba-Seal 33 neck I.D.), wall 2.5 mm, floor "
                   "3 mm; crimped crown O 28 x 6 mm with a O 6 mm access hole over a 26 x 3 mm elastomer liner (PTFE-faced, gray for "
                   "acetonitrile); the phenolic screw cap over the crown not modelled; soda-lime glass 2500 kg/m3",
        "note": "assumption", "licence": "n/a"},
    "mt_ergoclip_syringe": {
        "kind": "manufacturer",
        "reference": "METTLER TOLEDO ErgoClip Syringe, material no. 30460859 (mt.com product page https://www.mt.com/gb/en/home/products/"
                     "Laboratory_Weighing_Solutions/Accessories/sample-preparation-accessories/Tare-Container-Holders/30460859-ErgoClip-"
                     "Syringe.html; Fisher Scientific 13940065 https://www.fishersci.ca/shop/products/ergoclip-syringe-holder-analytical-"
                     "balances/13940065; Scales Galore listing with product photo https://www.scalesgalore.com/product/Mettler-Toledo-30460859-"
                     "ErgoClip-syringe-holder-for-XPEXS-balances-px60848.cfm)",
        "locator": "'The ErgoClip securely holds 1 - 10 mL glass or plastic syringes in the correct position on your XPR/XSR analytical "
                   "balance'; 'Tare container holder for glass or plastic syringes from 1 - 10 ml'; shipping weight 1.00 lb; no dimensions "
                   "published; photo: stainless sheet base cage, a vertical rod with a clamp, a bracket with two arms holding the syringe; "
                   "accessed 2026-11-01, photo viewed again 2026-11-10",
        "note": "The holder for weighing a needled syringe on the XPR204E (KF back-weighing).", "licence": "facts"},
    "ergoclip_photo_reading": {
        "kind": "assumption", "reference": "ErgoClip Syringe 30460859 geometry: photo reading, maker publishes no dimensions (2026-11-10: "
                                           "re-model after the product photo)",
        "locator": "product photo 500 x 500 px (Scales Galore listing image 60848_500X500.jpg, viewed 2026-11-10; the same picture in the XPR "
                   "Essential analytical reference manual, chapter 'Accessories and consumables', p.145, where every ErgoClip of the family shows "
                   "the same cage). Scale references (assumptions): the cage's width = the SmartPan's published width 78 mm (reference manual "
                   "technical data: weighing pan 78 x 73 mm) -> 0.47 mm/px; the long rod = O 4 mm -> 0.36-0.44 mm/px. Read: sheet cage about "
                   "66 wide x 70 high mm with four hooks; a post through it; a clamp sleeve with two thumb screws, 45-50 mm to a long O 4 mm rod; "
                   "on the rod a flat bracket about 96 x 10 mm leaning about 14 deg; at right angles to the bracket a pair of thin arms at its "
                   "lower end and one thin arm with a dark tip at its upper end, about 31 mm long, 80-104 mm apart (84 mm used). Maker data "
                   "respected: syringes 1-10 mL; XPR204E pan 78 x 73 mm and weighing chamber 160 x 150/134 x 235 mm (reference manual 9.3). "
                   "Not readable: the lower pair's gap (9 mm used), the arms' position across the bracket, how the cage clips on, whether the "
                   "arms move along the bracket, material, mass",
        "note": "photo reading, maker publishes no dimensions", "licence": "n/a"},
    "mt_ergoclip_basket_small": {
        "kind": "manufacturer",
        "reference": "METTLER TOLEDO ErgoClip basket small, material no. 11106747: XPR Essential analytical balances reference manual, chapter "
                     "10.1 'Accessories and consumables', p.144 (local file references/manuals/mt_xpr204e, not distributed); METTLER TOLEDO "
                     "installation instructions 'Weighing kit' 11106707, document 11780612A (09/2014); Fisher Scientific listing 01-914-085 "
                     "https://www.fishersci.com/shop/products/mettler-toledo-ergoclips-small-basket-for-weighing/01914085; CenMed listing "
                     "https://cenmed.com/ergoclip-basket-small-xs-xp-c08-0497-919",
        "locator": "manual p.144, under 'ErgoClips compatible with SmartGrid weighing pan': 'ErgoClip, basket small 11106747 - Tare container "
                   "holder for test, centrifuges or small plastic tubes - 32 x 32 mm'; SmartGrid weighing pan 30460285, 78 x 73 mm; technical data: "
                   "usable height of draft shield 235 mm.  Installation sheet p.1: 'Before installing ErgoClips, remove the grid weighing pan from "
                   "the guides'; pictures 'Attachment for test tubes' (a test tube leaning in the basket) and 'Attachment for small plastic tubes "
                   "(side opening)'.  Fisher: length 3.2 cm, width 3.2 cm, for test tubes, centrifuge tubes or small plastic tubes.  CenMed: weight "
                   "1.00 oz.  No height, sheet thickness or drawing published; accessed 2026-11-11",
        "note": "The holder the user approved (2026-11-11) for weighing a round-bottom 10 mm tube on the XPR204E.", "licence": "facts"},
    "ergoclip_basket_reading": {
        "kind": "assumption", "reference": "ErgoClip basket small 11106747 geometry beyond the maker's 32 x 32 mm: photo reading",
        "locator": "read off the maker's two pictures (reference manual p.144; installation sheet 11780612A p.1) at the scale of the 32 mm plan "
                   "size: height 1.5-2.0 x the width (48-64 mm; 56 mm used); every wall a lattice of square openings with its top edge cut to a V "
                   "over the whole width, 6.5-8 mm deep (7.5 mm used); a test tube rests leaning, its bottom at the foot of one wall and its side in "
                   "the opposite wall's V.  Not readable: sheet thickness (0.5 mm used), the bottom (a 1 mm plate used), the clip tabs, the side "
                   "opening for small plastic tubes (not modelled), mass (reseller weight 1.00 oz used), where on the pan it is clipped",
        "note": "photo reading; maker publishes 32 x 32 mm only", "licence": "n/a"},
    "bochem_5625": {
        "kind": "manufacturer",
        "reference": "Bochem 5625 burette and thermometer clamp 'Automatic' with bosshead (Faust product 9224322, https://faust.ch/en/Burette-and-"
                     "thermometer-clamp/902; also Fisher 10729461 'Automatic burette clamp, bosshead') - the tools agent's SYRINGE_CLAMP",
        "locator": "'With bosshead 13.5 mm, Aluminium chrome-plated, self-closing. Shaft length 40 mm.' Clamping range 0 ... 25 mm; listed size "
                   "103 x 40 x 7 mm, weight 0.088 kg; accessed 2026-10-31 (tools agent)",
        "note": "The syringe clamp on the post (as on the tools agent's syringe stands).", "licence": "facts"},
    "eo_post_m6": {
        "kind": "manufacturer",
        "reference": "Edmund Optics stainless steel mounting posts, 12.7 mm (0.5 in) diameter, M6 x 1.0 both ends: 304.8 mm stock #56794 "
                     "(https://www.edmundoptics.com/p/3048mm-length-m6-and-m6-steel-post/56794/), 152.4 mm stock #56791 "
                     "(https://www.edmundoptics.com/p/1524mm-length-m6-and-m6-steel-post/56791/); family page "
                     "https://www.edmundoptics.co.uk/f/stainless-steel-optical-mounting-posts/40258/",
        "locator": "'All mounting posts are 12.7 mm (0.5\") in diameter and are offered in various lengths from 25.4 to 304.8 mm'; 'Length (mm): "
                   "304.80 +-0.1'; thread values laser-engraved on the ends (M6 x 1.0); accessed 2026-11-01 (search-engine excerpts of the listings)",
        "note": "The post of the syringe post clamp.", "licence": "facts"},
    "eo_post_holder_m6": {
        "kind": "manufacturer",
        "reference": "Edmund Optics post holders for 12.7 mm posts, M6 thread: 152.4 mm stock #90-597 (https://www.edmundoptics.com/p/1524mm-"
                     "length-m6-thread-post-holder/58061/), 101.6 mm stock #90-596",
        "locator": "152.4 mm listing: 'Length (mm): 152.00'; thumbscrew included, M6 x 1.0 set screw for mounting sold separately; the family's "
                   "lengths 25.4 - 152.4 mm; accessed 2026-11-01 (search-engine excerpts of the listings)",
        "note": "The holder screwed into the breadboard; the post slides in it and is locked by the thumbscrew.", "licence": "facts"},
    "post_clamp_assumption": {
        "kind": "assumption", "reference": "the syringe post clamp on the decap clamps' breadboards (own design, 2026-11-01)",
        "locator": "post holder body O 25.4 mm (not in the excerpts); the holder in the breadboard hole nearest the 81.5 mm the tools agent "
                   "asked for that keeps clear of the gripper housing and jaws: jaws-up 200 x 200 mm board (8 x 8 holes, 25 mm pitch) hole "
                   "(-37.5, +62.5) mm = 72.9 mm from the seat axis; low clamp's 200 x 360 mm plate (25 mm grid 12.5 mm in from its edges) hole "
                   "(-62.5, -52.5) mm = 81.6 mm, in front of the jaws (the housing is behind from +75 mm and the jaws' finger arms sweep "
                   "y +20 .. +75 mm at the plate); the Bochem 5625 jaws are 41 mm long from 51 to 92 mm off the post, so the barrel "
                   "sits at 72.9 / 81.6 mm in them; the clamp's arm points from the post over the seat (jaws opening away from the post); "
                   "post set in its holder so the jaw centre is 400 mm (analysis / prep) or 200 mm (fume hood) over the bench; Bochem "
                   "5625 parts as the tools agent's tool_specs SYRINGE_CLAMP (bosshead block 22 x 22 x 26 mm, shaft O 8 x 40 mm, jaws 41 x 4 "
                   "x 7 mm drawn spread to the 25 mm maximum); masses: post steel 7900, holder aluminium 2700 kg/m3 (hollow, 40 %), clamp "
                   "0.088 kg (listed)", "note": "assumption", "licence": "n/a"},
    "microspatula_assumption": {
        "kind": "assumption", "reference": "rod diameter, spoon depth and sheet, blade thickness of the Bochem 3343 (not published)",
        "locator": "rod O 3 mm; spoon bowl a half ellipsoid 4 x 6 mm, 1.5 mm deep, 0.5 mm sheet; blade 45 x 5 x 0.6 mm; 18/10 steel 7900 kg/m3 - "
                   "the same values as the tools agent's spec (Matterix chemlab_embodied/assets/tool_specs.py MICROSPATULA)",
        "note": "assumption", "licence": "n/a"},
}
for _k, _v in LOCAL.items():
    _GLOBAL_SOURCES.setdefault(_k, _v)


def _src(*ids) -> dict:
    return {i: (LOCAL[i] if i in LOCAL else _GLOBAL_SOURCES[i]) for i in ids}


def _box(sx, sy, sz, x, y, z) -> Prim:
    return Prim("box", [sx, sy, sz], [x, y, z])


def _mesh(prims) -> trimesh.Trimesh:
    return trimesh.util.concatenate([p.mesh() for p in prims])


def _vol(prims) -> float:
    return sum(p.mesh().volume for p in prims)


def _holed_plate(L, W, t, z_center, holes, d):
    """Visual mesh of a plate with round holes, and its collision boxes (strips between the square openings of the hole diameter)."""
    plate = trimesh.creation.box([L, W, t])
    plate.apply_translation([0.0, 0.0, z_center])
    cutters = []
    for x, y in holes:
        c = trimesh.creation.cylinder(radius=d / 2, height=t * 3, sections=32)
        c.apply_translation([x, y, z_center])
        cutters.append(c)
    vis = plate.difference(trimesh.util.concatenate(cutters))
    xs = sorted({round(x, 6) for x, _ in holes})
    ys = sorted({round(y, 6) for _, y in holes})
    ex = [-L / 2] + [x + s * d / 2 for x in xs for s in (-1, 1)] + [L / 2]
    ey = [-W / 2] + [y + s * d / 2 for y in ys for s in (-1, 1)] + [W / 2]
    col = [_box(x1 - x0, W, t, (x0 + x1) / 2, 0.0, z_center) for x0, x1 in zip(ex[0::2], ex[1::2]) if x1 - x0 > 1e-6]
    col += [_box(L, y1 - y0, t, 0.0, (y0 + y1) / 2, z_center) for y0, y1 in zip(ey[0::2], ey[1::2]) if y1 - y0 > 1e-6]
    return vis, col, float(vis.volume)


def _grid(nx, ny, px, py):
    """Position names A1.. (row letter from the front, -y, column from the left, -x) -> (x, y)."""
    out = {}
    for r in range(ny):
        for c in range(nx):
            out[f"{chr(65 + r)}{c + 1}"] = ((c - (nx - 1) / 2) * px, (r - (ny - 1) / 2) * py)
    return out


def _not_carried(L, W, H, why):
    g = top_down_frames(H / 2, H, min(L, W), yaw_free=False, contact_z=(0.0, H), note_zh="holder: not moved by the Franka (" + why + ")")
    g["grasp"]["franka_ok"] = False
    g["grasp"]["franka_blocked_reason"] = why
    return g


def _port(name, x, y, z, fits, radius, row, col, robot_use, finger_axis=(1.0, 0.0, 0.0), item_rot=None, note=""):
    p = {"name": name, "part": "body", "kind": "storage", "position_m": [round(x, 5), round(y, 5), round(z, 5)], "insert_axis": [0.0, 0.0, -1.0],
         "capture_m": 0.006, "radius_m": radius, "moves_with": "body", "headroom_m": None, "fits": list(fits), "row": row, "column": col,
         "robot_use": bool(robot_use), "finger_axis": list(finger_axis), "note_zh": note}
    if item_rot is not None:
        p["item_rot_xyzw"] = list(item_rot)
    return p


def _rack_labware(a, family, cls, fits, maker, model, cat, frames, size, mass, holds, notes):
    a.labware.update({"type_id": a.asset_type_id, "family": family, "labware_class": cls, "fits": list(fits), "maker": maker, "model": model,
                      "catalogue_no": cat, "frames": frames, "nominal_capacity_m3": None, "brim_capacity_m3": None, "interior": None,
                      "closure": None, "outer": {"size_m": [round(v, 5) for v in size]}, "size_m": [round(v, 5) for v in size],
                      "empty_mass_kg": round(mass, 6), "franka_grasp_ok": False, "stands_upright": True, "holds": holds,
                      "storage_note_zh": notes})


# ================================================================================================ VELP DK 6 sample rack
def dk6_rack() -> LabwareAsset:
    a = LabwareAsset("velp_dk6_sample_rack_a00000395", "labware.velp_dk6_sample_rack_a00000395",
                     "VELP DK 6 消化器样品架（A00000395，6 支 Ø42 mm 凯氏管）", "VELP sample rack for the DK 6 digester (A00000395), 6 Kjeldahl tubes O 42 mm",
                     "racks", "labware.rack.tube", "passive", sources=_src("velp_dk6_rack", "velp_dk6_rack_assumption", "holder_robot_check"),
                     description_zh="VELP DK 6 消化器的样品架（A00000395）：竖直放 6 支 250 mL Ø42 × 300 mm 凯氏管（DK 6 为 6 位 Ø42 mm）。"
                                    "称样后管放在架上，消化 / 蒸馏前后也放架上。厂家未公布尺寸：2 × 3 位、孔距 60 mm、不锈钢板架为假设。")
    L, W, t, zu, d, rod = 0.200, 0.140, 0.0015, 0.150, 0.046, 0.008
    pos = _grid(3, 2, 0.060, 0.060)
    bottom = _box(L, W, t, 0.0, 0.0, t / 2)
    up_v, up_c, up_vol = _holed_plate(L, W, t, zu + t / 2, list(pos.values()), d)
    rods = [Prim("cylinder", [rod / 2, zu - t], [sx * (L / 2 - 0.008), sy * (W / 2 - 0.008), t + (zu - t) / 2]) for sx in (-1, 1) for sy in (-1, 1)]
    vol = _vol([bottom] + rods) + up_vol
    a.add(Link("body", "样品架", "竖直承放 6 支凯氏管", "AISI 304 不锈钢：底板、Ø46 mm 孔上板、4 根立柱（尺寸为假设）",
               visual=[(_mesh([bottom] + rods), STEEL), (up_v, STEEL, {"name": "upper_plate"})], collision=[bottom] + rods + up_c,
               mass_kg=vol * SS304, mass_evidence="assumption", mass_note_zh="建模体积 × 7900 kg/m3", material="ss304", geometry_evidence="assumption"))
    H = zu + t
    for k, (name, (x, y)) in enumerate(pos.items()):
        a.ports.append(_port(name, x, y, t, ("kjeldahl_tube", "tube_42mm"), d / 2, name[0], int(name[1:]), True,
                             note="凯氏管底中心（管立在底板上，上板孔扶住）"))
    fr = _not_carried(L, W, H, "200 x 140 mm rack (> 74 mm grip): it stays where it stands; tubes go in and out")
    for p in a.ports:
        fr[f"slot_{p['name']}"] = frame(p["position_m"], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh=f"{p['name']} 位：管底中心")
    _rack_labware(a, "rack", "kjeldahl_tube_rack", ("tube_rack", "kjeldahl_tube_rack", "dk6_sample_rack"), "VELP Scientifica",
                  "Sample rack for DK 6 (6 Kjeldahl tubes O 42 mm)", "A00000395", fr, (L, W, H), vol * SS304,
                  ["labware.velp_kjeldahl_tube_42x300"], "称样台（bench_pad）与分析台（analysis_pad）各一架；凯氏管不单独立在台面上")
    a.limitations_zh = ["身份、件号与 6 × Ø42 mm 容量按 VELP；板厚、孔距、高度与质量为假设（厂家未公布）。"]
    return a


# ================================================================================================ N-free weighing boat
def nfree_boat() -> LabwareAsset:
    slug = "velp_nfree_weighing_boat_cm0486000"
    a = LabwareAsset(slug, f"labware.{slug}", "VELP 无氮称量舟 58×10×10 mm（CM0486000 = MN 808 REF 486000）",
                     "VELP nitrogen-free weighing boat 58 x 10 x 10 mm (CM0486000; MACHEREY-NAGEL MN 808, REF 486000)", "consumables",
                     "labware.consumable.weighing_boat", "passive", sources=_src("velp_cm0486000", "nfree_boat_assumption", "robot_access"),
                     description_zh="凯氏定氮称样用的无氮羊皮纸称量舟（VELP CM0486000，即 MN 808 REF 486000，58×10×10 mm，100 个/盒）："
                                    "在分析天平上称样，样品倒入（或连舟放入）凯氏管。")
    X, Y, H, wc = 0.058, 0.010, 0.010, 0.001
    prims = [_box(X, Y, wc, 0, 0, wc / 2), _box(wc, Y, H - wc, -(X - wc) / 2, 0, wc + (H - wc) / 2), _box(wc, Y, H - wc, (X - wc) / 2, 0, wc + (H - wc) / 2),
             _box(X - 2 * wc, wc, H - wc, 0, -(Y - wc) / 2, wc + (H - wc) / 2), _box(X - 2 * wc, wc, H - wc, 0, (Y - wc) / 2, wc + (H - wc) / 2)]
    area = X * Y + 2 * X * H + 2 * Y * H
    mass = area * PARCHMENT_GSM
    a.add(Link("body", "称量舟", "盛放称量的样品（敞口）", "无氮羊皮纸舟 58×10×10 mm（碰撞壁 1 mm 为刚性近似）", visual=[(_mesh(prims), PAPER)],
               collision=prims, mass_kg=mass, mass_evidence="assumption", mass_note_zh="纸面积 × 80 g/m2（假设）", material="parchment",
               geometry_evidence="documented"))
    z_g = 0.6 * H
    fr = top_down_frames(z_g, H, Y, yaw_free=False, contact_z=(0.0015, H), note_zh="俯抓两长边（舟宽 10 mm）")
    fr["grasp"]["franka_ok"] = Y <= FRANKA_MAX_GRASP_M
    ix, iy, ih = X - 2 * wc, Y - 2 * wc, H - wc
    a.labware.update({"type_id": a.asset_type_id, "family": "weighing_boat", "labware_class": "kjeldahl_weighing_boat",
                      "fits": ["weighing_boat", "kjeldahl_weighing_boat", "nfree_boat"], "maker": "VELP Scientifica (MACHEREY-NAGEL MN 808)",
                      "model": "Weighing boat 58 x 10 x 10 mm, nitrogen-free parchment", "catalogue_no": "CM0486000 (MN REF 486000), 100 pcs/box",
                      "pack_count": 100, "frames": fr, "nominal_capacity_m3": round(ix * iy * ih, 10),
                      "nominal_capacity_evidence": "assumption (modelled brim volume)", "brim_capacity_m3": round(ix * iy * ih, 10),
                      "interior": {"shape": "box", "size_m": [ix, iy], "radius_m": round(iy / 2, 5), "floor_m": wc, "height_m": H,
                                   "note_zh": "方形内腔（radius_m 为内切圆）"},
                      "outer": {"size_m": [X, Y, H], "source_id": "velp_cm0486000"}, "stands_upright": True,
                      "franka_grasp_ok": fr["grasp"]["franka_ok"], "material": "parchment (cellulose), nitrogen-free", "nitrogen_free": True,
                      "empty_mass_kg": round(mass, 7), "storage_note_zh": "一盒 100 个放称样台旁；当天用的放 bench_pad"})
    a.limitations_zh = ["外形 58×10×10 mm、无氮羊皮纸、100 个/盒按 VELP / MN；纸厚、克重、方角形状与质量为假设。"]
    a.prop("body", "outer_size_m", [X, Y, H], "m", "外形 58×10×10 mm", "documented", ["velp_cm0486000"])
    return a


# ================================================================================================ test tube / NMR racks
def _deck_rack(slug, name_zh, name_en, src, L, W, decks, d, nx, ny, px, py, wall_h, fits, holds, robot, maker, model, cat, notes, handle_h=None,
               floor_d=None, seat_ball_r=None):
    """floor_d: the bottom tier is a lattice with an opening of this size under each position (not a solid plate); a round tube bottom of radius
    seat_ball_r rests on the opening's rim, its lowest point t - (r - sqrt(r^2 - (floor_d / 2)^2)) over the rack's underside (the port height)."""
    a = LabwareAsset(slug, f"labware.{slug}", name_zh, name_en, "racks", "labware.rack.tube", "passive", sources=_src(*src, "holder_robot_check"),
                     description_zh=notes)
    t = 0.003
    pos = _grid(nx, ny, px, py)
    prims, vis, vol = [_box(L, W, t, 0, 0, t / 2)], [], 0.0
    seat_z, floor_vis, floor_col = t, None, None
    if floor_d:
        floor_vis, floor_col, fv = _holed_plate(L, W, t, t / 2, list(pos.values()), floor_d)
        vol += fv
        seat_z = t - (seat_ball_r - math.sqrt(seat_ball_r ** 2 - (floor_d / 2) ** 2)) if seat_ball_r else t
    for z in decks:
        v, c, pv = _holed_plate(L - 2 * t, W, t, z + t / 2, list(pos.values()), d)
        vis.append(v)
        prims_c = c
        prims += prims_c
        vol += pv
    ends = [_box(t, W, wall_h, sx * (L - t) / 2, 0, wall_h / 2) for sx in (-1, 1)]
    solid = ([] if floor_d else [prims[0]]) + ends
    if handle_h:
        solid.append(_box(L - 2 * t, t, handle_h - wall_h, 0.0, 0.0, wall_h + (handle_h - wall_h) / 2))
    H = handle_h or wall_h
    vol += _vol(solid)
    a.add(Link("body", "管架", "竖直承放试管", "聚丙烯：底层实心板、带孔层板、端板（层高与孔距为假设）",
               visual=[(_mesh(solid), WHITE)] + ([(floor_vis, WHITE, {"name": "deck_floor"})] if floor_d else [])
               + [(v, WHITE, {"name": f"deck_{k}"}) for k, v in enumerate(vis)],
               collision=[p for p in prims if p is not prims[0]] + (floor_col or []) + solid, mass_kg=vol * PP, mass_evidence="assumption",
               mass_note_zh="建模体积 × 900 kg/m3", material="pp", geometry_evidence="assumption"))
    for name, (x, y) in pos.items():
        a.ports.append(_port(name, x, y, seat_z, fits, d / 2, name[0], int(name[1:]), robot(name, x, y),
                             note="管底中心（圆底落在底层格栅的开孔里）" if floor_d else "管底中心（立在底层板上）"))
    fr = _not_carried(L, W, H, f"{L * 1e3:.0f} x {W * 1e3:.0f} mm rack (> 74 mm grip)")
    for p in a.ports:
        fr[f"slot_{p['name']}"] = frame(p["position_m"], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh=f"{p['name']} 位：管底中心")
    _rack_labware(a, "rack", "tube_rack", ("tube_rack",) + tuple(fits), maker, model, cat, fr, (L, W, H), vol * PP, holds, notes)
    return a


UNWIRE13_FLOOR_D = 0.008
"""Opening of the 13 mm Unwire rack's bottom tier under each position (assumption, see unwire_assumption): half the 16 mm pitch."""
NMR10_BOTTOM_R = 0.0049968
"""Outer radius of the Wilmad 513-7PP-7's hemispherical bottom (OD 9.9935 mm, maker)."""


def unwire_13mm() -> LabwareAsset:
    # robot positions: every other column and row (16 mm pitch < the fingers' need around a 10 mm tube; 32 mm leaves 4.5 mm per side)
    def robot(name, x, y):
        return (ord(name[0]) - 65) % 2 == 0 and int(name[1:]) % 2 == 1
    a = _deck_rack("nalgene_unwire_rack_13mm_5970_0013", "Nalgene Unwire 13 mm 试管架（5970-0013，72 位 6×12）",
                   "Thermo Scientific Nalgene Unwire test tube rack for 13 mm tubes, 72 positions 6 x 12 (5970-0013)",
                   ("nalgene_unwire_5970_0013", "unwire_flyer", "unwire_assumption"), 0.200, 0.102, (0.027, 0.054), 0.014, 12, 6, 0.016, 0.016, 0.057,
                   ("tube_13mm", "nmr_tube_10mm", "test_tube"), ["labware.wilmad_513_7pp_7_nmr_tube_10mm"], robot, "Thermo Scientific (Nalgene)",
                   "Unwire test tube rack, 13 mm, 72 positions (6 x 12), polypropylene", "5970-0013",
                   "光谱台抽屉（spec_drawer）里放 10 mm NMR 管（Wilmad 513-7PP-7，外径 10 mm）的试管架：72 位 6×12、三层、200×102×57 mm（目录）；"
                   "机器人只用隔排隔列的 18 个位（相邻管距 16 mm 时长指放不下）。底层是格栅（厂家照片），每个位下有一个开孔，圆底管落在孔里对中。",
                   floor_d=UNWIRE13_FLOOR_D, seat_ball_r=NMR10_BOTTOM_R)
    a.limitations_zh = ["位数、6×12 排列、外形与三层按 Thermo / 经销商目录；底层为格栅按厂家宣传页照片；层高、孔径、孔距与底层开孔尺寸为假设。"]
    return a


def belart_nmr_5mm() -> LabwareAsset:
    # robot positions: rows clear of the centre handle (B, C next to it are not), every other column
    def robot(name, x, y):
        return name[0] in "ABEF" and int(name[1:]) % 2 == 1
    a = _deck_rack("belart_nmr_rack_5mm_f18854_0005", "SP Bel-Art 5 mm NMR 管架（F18854-0005，72 位）",
                   "SP Bel-Art NMR sample tube rack for 5 mm tubes, 72 places (F18854-0005)", ("belart_f18854_0005", "belart_rack_assumption"),
                   0.210, 0.110, (0.117,), 0.0065, 12, 6, 0.0175, 0.016, 0.120, ("nmr_tube_5mm", "epr_tube_4mm", "thin_tube"),
                   ["labware.wilmad_707_sq_250m_epr_tube"], robot, "SP Bel-Art", "NMR sample tube rack, 5 mm, 72 places, polypropylene", "F18854-0005",
                   "光谱台抽屉里放 4 mm EPR 石英管（Wilmad 707-SQ-250M）的 NMR 管架：72 位、21×11×22 cm（目录，上层带孔、下层实心）；"
                   "中间提手两侧各一排不给机器人用。", handle_h=0.220)
    a.limitations_zh = ["位数、外形与上下层结构按 Bel-Art / Kimble 目录；层高、孔距、提手形状为假设。"]
    return a


# ================================================================================================ racks for items on edge
def _slot_rack(slug, name_zh, name_en, src, item_L, W, H_comb, n, pitch, slot_w, comb_t, item_h, item_t, fits, holds, every, maker, model, cat,
               notes, material, rho, rgba, floor_t=0.003):
    """Two combs holding the item's ends (their slots 2 mm deep over each end) with n slots across y, two floor bars across y the items'
    lower edges stand on; items stand on edge (their own +y up), thickness along y."""
    a = LabwareAsset(slug, f"labware.{slug}", name_zh, name_en, "racks", "labware.rack.slide", "passive", sources=_src(*src, "holder_robot_check"),
                     description_zh=notes)
    L = item_L - 0.004 + 2 * comb_t
    ys = [(k - (n - 1) / 2) * pitch for k in range(n)]
    prims = [_box(0.003, W, floor_t, sx * (item_L / 2 - 0.010), 0, floor_t / 2) for sx in (-1, 1)]       # floor bars across the slots
    for sx in (-1, 1):                                                                                   # combs: teeth between the slots
        xc = sx * (L - comb_t) / 2
        edges = [-W / 2] + [y + s * slot_w / 2 for y in ys for s in (-1, 1)] + [W / 2]
        for y0, y1 in zip(edges[0::2], edges[1::2]):
            if y1 - y0 > 1e-6:
                prims.append(_box(comb_t, y1 - y0, H_comb, xc, (y0 + y1) / 2, H_comb / 2))
        prims.append(_box(comb_t, W, floor_t, xc, 0, floor_t / 2))                                       # comb foot
    vol = _vol(prims)
    a.add(Link("body", "架", "竖直（立边）承放片状样品", f"{material}：两端齿梳 + 两根底杆（尺寸为假设）", visual=[(_mesh(prims), rgba)], collision=prims,
               mass_kg=vol * rho, mass_evidence="assumption", mass_note_zh=f"建模体积 × {rho:.0f} kg/m3", material=material, geometry_evidence="assumption"))
    for k, y in enumerate(ys):
        pt = _port(f"S{k + 1}", 0.0, y, floor_t, fits, slot_w / 2, "S", k + 1, k % every == 0, finger_axis=(0.0, 1.0, 0.0), item_rot=ON_EDGE,
                   note="片状样品立边放入槽中；port = 槽底中心（样品下边），item_origin_m = 样品自身坐标原点（平放时的底面中心）在架上的位置，item_rot = 它的朝向")
        pt["item_origin_m"] = [0.0, round(y + item_t / 2, 5), round(floor_t + item_h / 2, 5)]
        a.ports.append(pt)
    fr = _not_carried(L, W, H_comb, f"{L * 1e3:.0f} x {W * 1e3:.0f} mm rack (> 74 mm grip)")
    for p in a.ports:
        fr[f"slot_{p['name']}"] = frame(p["position_m"], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh=f"{p['name']} 槽：槽底中心")
    _rack_labware(a, "rack", "slide_rack", ("slide_rack",) + tuple(fits), maker, model, cat, fr, (L, W, H_comb), vol * rho, holds, notes)
    return a


def wheaton_slide_rack() -> LabwareAsset:
    a = _slot_rack("wheaton_slide_rack_900204", "DWK Wheaton 玻片架 900204（900200 染色缸套件的架，20 片）",
                   "DWK Wheaton glass slide rack 900204 (rack of the 900200 staining dish kit), 20 slides 75 x 25 mm",
                   ("wheaton_900200", "wheaton_rack_assumption"), 0.076, 0.066, 0.008, 20, 0.0030, 0.0014, 0.003, 0.026, 0.001,
                   ("microscope_slide",), ["labware.marienfeld_superior_slide_plain"], 5, "DWK Life Sciences (Wheaton)",
                   "Glass slide rack for the 900200 staining dish (20 slides)", "900204 (kit 900200)",
                   "光谱台抽屉里竖放载玻片的玻璃染色架（Wheaton 900200 套件的架 900204，20 片 75×25 mm 立长边）；机器人每 5 槽用 1 槽（片距 15 mm）。",
                   "soda_lime_glass", SODA, GLASS)
    a.limitations_zh = ["容量、玻片尺寸与套件外形按 Wheaton / 经销商目录；架的槽距、齿高与形状为假设；提手不建模。"]
    return a


def chemglass_tlc_rack() -> LabwareAsset:
    a = _slot_rack("chemglass_tlc_rack_cg1185_10", "Chemglass TLC 板架 CG-1185-10（10×10 cm 板，12 片 1.59 mm）",
                   "Chemglass TLC tank rack CG-1185-10, PTFE-coated aluminium, for 10 x 10 / 10 x 5 cm plates (12 plates of 1.59 mm)",
                   ("chemglass_cg1185_10", "chemglass_rack_assumption"), 0.100, 0.090, 0.040, 12, 0.0070, 0.0018, 0.006, 0.100, 0.0015,
                   ("tlc_plate", "hptlc_plate_10x10"), ["labware.merck_105629_hptlc_silica60_f254_10x10"], 3, "Chemglass Life Sciences",
                   "TLC tank rack, PTFE-coated aluminium, 10 x 10 cm plates", "CG-1185-10",
                   "TLC 架（tlc_shelf）上竖放 10×10 cm HPTLC 玻璃板的板架（Chemglass CG-1185-10，12 片 1.59 mm 或 6 片 3.1 mm）；机器人每 3 槽用 1 槽（板距 21 mm）。",
                   "aluminium_ptfe", AL, PTFE_GREY)
    a.limitations_zh = ["适用板尺寸与容量按 Chemglass / 经销商目录；外形、槽距与齿高为假设。"]
    return a


# ================================================================================================ reference electrode storage vessel
def pine_ref_storage() -> LabwareAsset:
    a = LabwareAsset("pine_ref_storage_akrefhut2", "labware.pine_ref_storage_akrefhut2", "Pine 参比电极储存瓶 AKREFHUT2（500 mL，4+1 个 14/20 口）",
                     "Pine Research reference electrode storage vessel kit AKREFHUT2 (500 mL, four side + one centre 14/20 port)", "racks",
                     "labware.rack.electrode", "passive", sources=_src("pine_akrefhut2", "pine_vessel_assumption", "holder_robot_check"),
                     description_zh="参比电极储存瓶（Pine AKREFHUT2）：装 500 mL 电解液（饱和 KCl），PTFE 盖上 4 个侧口与 1 个中心 14/20 口，"
                                    "各挂一支 9.5 mm 外径的参比电极，端头浸在液中；SCE（CHI150）不用时挂在这里。尺寸为假设。")
    R, Hv, w, lid = 0.0475, 0.110, 0.003, 0.020
    outer = trimesh.creation.cylinder(radius=R, height=Hv, sections=48)
    outer.apply_translation([0, 0, Hv / 2])
    inner = trimesh.creation.cylinder(radius=R - w, height=Hv, sections=48)
    inner.apply_translation([0, 0, Hv / 2 + w])
    glass = outer.difference(inner)
    ports = {"centre": (0.0, 0.0)}
    ports.update({f"side_{k + 1}": (0.030 * math.cos(math.pi / 2 * k), 0.030 * math.sin(math.pi / 2 * k)) for k in range(4)})
    bore = 0.0145
    lid_m = trimesh.creation.cylinder(radius=R, height=lid, sections=48)
    lid_m.apply_translation([0, 0, Hv + lid / 2])
    cut = []
    for x, y in ports.values():
        c = trimesh.creation.cylinder(radius=bore / 2, height=lid * 3, sections=24)
        c.apply_translation([x, y, Hv + lid / 2])
        cut.append(c)
    lid_v = lid_m.difference(trimesh.util.concatenate(cut))
    # collision: floor disc + wall ring boxes + the lid as a ring of boxes around the ports (open bores)
    col = [Prim("cylinder", [R, w], [0, 0, w / 2])]
    n = 16
    for k in range(n):
        ang = 2 * math.pi * k / n
        # (labware 11-02: inscribed - the piece's outer corners on the R circle, its outer face R cos(pi / n) in; it was R / cos(pi / n) out)
        wt_ = 2 * R * math.sin(math.pi / n)
        ro = R * math.cos(math.pi / n)
        col.append(Prim("box", [w, wt_, Hv - w], [(ro - w / 2) * math.cos(ang), (ro - w / 2) * math.sin(ang), w + (Hv - w) / 2], [0.0, 0.0, ang]))
    _, lid_c, _ = _holed_plate(2 * R * 0.70, 2 * R * 0.70, lid, Hv + lid / 2, list(ports.values()), bore)
    col += lid_c
    tip_z = Hv + lid - 0.058
    # the 14/20 O-ring adapters that hold each electrode at its depth are stood in for by a PTFE tip rest under the ports (a cross of two
    # 8 mm bars, top at the tips' height): the electrode stands on it with its tip in the electrolyte (assumption, stated)
    rest = [Prim("box", [2 * (R - w) - 0.002, 0.008, 0.003], [0, 0, tip_z - 0.0015]), Prim("box", [0.008, 2 * (R - w) - 0.002, 0.003], [0, 0, tip_z - 0.0015])]
    rest += [Prim("cylinder", [0.003, tip_z - 0.003 - w], [sx * 0.040, sy * 0.0, w + (tip_z - 0.003 - w) / 2]) for sx, sy in ((1, 0), (-1, 0))]
    rest += [Prim("cylinder", [0.003, tip_z - 0.003 - w], [0.0, sy * 0.040, w + (tip_z - 0.003 - w) / 2]) for sy in (1, -1)]
    col += rest
    mass = float(glass.volume) * BORO + float(lid_v.volume) * PTFE + sum(p_.mesh().volume for p_ in rest) * PTFE
    a.add(Link("body", "储存瓶", "盛饱和 KCl，挂放参比电极（端头浸液）", "硼硅玻璃瓶 Ø95×110 mm + PTFE 盖 20 mm（尺寸为假设）",
               visual=[(glass, GLASS), (lid_v, PTFE_GREY, {"name": "lid"}), (_mesh(rest), PTFE_GREY, {"name": "tip_rest"})], collision=col,
               mass_kg=mass, mass_evidence="assumption",
               mass_note_zh="玻璃 × 2230 + PTFE × 2200 kg/m3（不含电解液）", material="borosilicate_ptfe", geometry_evidence="assumption"))
    for name, (x, y) in ports.items():
        a.ports.append(_port(name, x, y, tip_z, ("reference_electrode", "electrode_9p5mm"), bore / 2, "P", list(ports).index(name) + 1, name != "centre",
                             note="参比电极端头（电极原点）位置：电极挂在口上，端头在盖顶下 58 mm（浸液约 8 mm）"))
    fr = _not_carried(2 * R, 2 * R, Hv + lid, "95 mm vessel (> 74 mm grip), stays on the bench")
    for p in a.ports:
        fr[f"slot_{p['name']}"] = frame(p["position_m"], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh=f"{p['name']} 口：电极端头")
    _rack_labware(a, "rack", "electrode_storage_vessel", ("electrode_storage", "reference_electrode_storage"), "Pine Research",
                  "Reference electrode storage vessel kit (500 mL)", "AKREFHUT2", fr, (2 * R, 2 * R, Hv + lid), mass, ["labware.chi_chi150_sce"],
                  "电化学抽屉旁：SCE 不用时挂在储存瓶里（饱和 KCl）")
    a.labware["electrolyte"] = {"substance": "potassium_chloride", "saturated": True, "volume_m3": 5e-4,
                                "note": "the vessel's filling (not a ledger container): the SCE's storage solution"}
    a.limitations_zh = ["容量、口数与口径（14/20）、适用电极外径按 Pine；瓶的外形、盖厚、口位与电极挂放深度为假设。"]
    return a


# ================================================================================================ IKA graphite electrode box
def ika_graphite_box() -> LabwareAsset:
    a = LabwareAsset("ika_graphite_electrode_box_0040002858", "labware.ika_graphite_electrode_box_0040002858",
                     "IKA ElectraSyn 石墨电极盒（12 片装，0040002858）", "IKA ElectraSyn 2.0 graphite electrode box, 12 pcs. (pack of 0040002858)",
                     "racks", "labware.rack.electrode", "passive", sources=_src("ika_graphite_12pack", "ika_box_assumption", "holder_robot_check"),
                     description_zh="IKA ElectraSyn 2.0 石墨板电极 12 片装（0040002858，宣传册 p.15）的盒子：12 个插槽 2 × 6，电极板（52.5 × 8 × 2 mm）"
                                    "工作端朝下竖插在槽里，上端露出盒面 35.5 mm。盒子尺寸与插槽为假设（厂家未公布）。")
    L, W, H, fl, sw, st = 0.160, 0.060, 0.020, 0.003, 0.0086, 0.0026
    pos = _grid(6, 2, 0.024, 0.026)
    prims = [_box(L, W, fl, 0, 0, fl / 2)]
    # the insert: blocks between the slots (rows along x), full height
    xs = sorted({round(x, 6) for x, _ in pos.values()})
    ys = sorted({round(y, 6) for _, y in pos.values()})
    ex = [-L / 2] + [x + s_ * sw / 2 for x in xs for s_ in (-1, 1)] + [L / 2]
    ey = [-W / 2] + [y + s_ * st / 2 for y in ys for s_ in (-1, 1)] + [W / 2]
    zc, hz = fl + (H - fl) / 2, H - fl
    prims += [_box(x1 - x0, W, hz, (x0 + x1) / 2, 0, zc) for x0, x1 in zip(ex[0::2], ex[1::2]) if x1 - x0 > 1e-6]
    prims += [_box(sw, y1 - y0, hz, x, (y0 + y1) / 2, zc) for x in xs for y0, y1 in zip(ey[0::2], ey[1::2]) if y1 - y0 > 1e-6]
    vol = _vol(prims)
    a.add(Link("body", "电极盒", "竖插存放 12 片石墨板电极", "聚丙烯盒 + 插槽（尺寸为假设）", visual=[(_mesh(prims), (0.30, 0.32, 0.36, 1.0))],
               collision=prims, mass_kg=vol * PP, mass_evidence="assumption", mass_note_zh="建模体积 × 900 kg/m3", material="pp",
               geometry_evidence="assumption"))
    for name, (x, y) in pos.items():
        a.ports.append(_port(name, x, y, fl, ("graphite_plate_electrode", "electrasyn_electrode"), sw / 2, name[0], int(name[1:]), True,
                             note="电极板下端（电极原点）：工作端朝下竖插在槽里"))
    fr = _not_carried(L, W, H, "160 x 60 mm box (> 74 mm grip), stays in the tray")
    for p in a.ports:
        fr[f"slot_{p['name']}"] = frame(p["position_m"], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh=f"{p['name']} 槽：电极下端")
    _rack_labware(a, "rack", "electrode_box", ("electrode_box", "electrode_storage"), "IKA", "Electrode graphite (12 pcs.) for ElectraSyn 2.0: box",
                  "0040002858 (packaging)", fr, (L, W, H), vol * PP, ["labware.ika_electrasyn_electrode_graphite"],
                  "ElectraSyn 托盘（electrasyn_tray）里的 12 片装电极盒")
    a.limitations_zh = ["12 片装与件号按 IKA 宣传册 p.15；盒子外形、插槽排列与质量为假设。"]
    return a


# ================================================================================================ bench clamp (Robotiq 2F-140, V-jaws)
def _vjaw(side: float, z0: float, h=0.020, half_w=0.020, t=0.012, flank_deg=15.0):
    """The two flank plates of a V-jaw on the side ``side`` (+1: the jaw at +x, the object toward -x): the V's apex (its deepest point) at
    the link origin, its faces coming toward the object as |y| grows (face x = -side |y| tan a), the material behind them."""
    a = math.radians(flank_deg)
    L = half_w / math.cos(a)
    out = []
    for sy in (-1, 1):
        cx = side * (-math.sin(a) * L / 2 + math.cos(a) * t / 2)
        cy = sy * (math.cos(a) * L / 2 + math.sin(a) * t / 2)
        yaw = side * sy * a
        out.append(Prim("box", [t, L, h], [cx, cy, z0 + h / 2], [0.0, 0.0, yaw]))
    return out


CLAMP_ACTUATION = {"joints": ["jaw_left", "jaw_right"], "open_q_m": [0.0, 0.0], "closed_q_m": [0.070, 0.070], "max_force_n_per_jaw": 125.0,
                   "q_meaning": "closing travel of each jaw: 0 = open (V apex 70 mm from the centre), 0.070 = at the centre; on an object of radius r "
                                "the jaws stop at q = 0.070 - r / cos 15 deg",
                   "note": "the executor closes both jaws to the object (targets 0.070, force-limited) and opens them (targets 0)"}


COMB_BANDS = 5
"""Interleaved (comb) jaw tips: the jaw height in 5 bands, the left jaw's teeth in bands 0 / 2 / 4, the right jaw's in 1 / 3, so the V tips
pass each other and the jaws close below O 10.4 mm (the Norell 5 mm NMR tube, O 6.8 mm) - own design (assumption)."""
COMB_BACK_X = 0.008
"""The back plate joining a jaw's teeth starts this far behind its apex: beyond the 5.4 mm the other jaw's tips reach past the centre."""


def _comb_vjaw(side, z0, h, left):
    bh = h / COMB_BANDS
    out = []
    for k in range(COMB_BANDS):
        if (k % 2 == 0) == left:
            out += _vjaw(side, z0 + k * bh, h=bh)
    out.append(Prim("box", [0.006, 0.040, h], [side * (COMB_BACK_X + 0.003), 0.0, z0 + h / 2]))
    return out


def _add_vjaws(a, z_top, jaw_h, arm=None, comb=True):
    """The two V-jaws, each on a prismatic joint whose q is its closing travel (0 = open at x = -+70 mm, 0.070 = at the centre); ``arm`` =
    (y0, y1) adds the finger arm behind the jaw that reaches back to the gripper (the low-profile variant); ``comb``: interleaved teeth."""
    for jid, side in (("jaw_left", -1.0), ("jaw_right", 1.0)):
        pr = _comb_vjaw(side, 0.001, jaw_h, side < 0) if comb else _vjaw(side, 0.001, h=jaw_h)
        if arm:
            y0, y1 = arm
            pr.append(Prim("box", [0.008, y1 - y0, jaw_h], [side * 0.022, (y0 + y1) / 2, 0.001 + jaw_h / 2]))
        a.add(Link(jid, "V 形夹爪（左）" if side < 0 else "V 形夹爪（右）", "夹住瓶身防转",
                   f"铝 V 形夹爪 150°，40 宽 × {jaw_h * 1000:.0f} 高 mm（自制，假设）", parent="body", origin_m=[side * 0.070, 0.0, z_top],
                   joint={"type": "prismatic", "axis": [-side, 0, 0], "limits": [0.0, 0.070], "evidence": "documented",
                          "source_ids": ["robotiq_2f140", "clamp_vjaw_assumption"],
                          "note_zh": "q = 合拢行程（2F-140 行程 140 mm 的一半）：0 = 张开（V 顶线距中心 70 mm），0.070 = 合到中心；夹住半径 r 的容器时 "
                                     "q = 0.070 − r/cos15°"},
                   visual=[(_mesh(pr), (0.80, 0.81, 0.83, 1.0))], collision=pr, mass_kg=_vol(pr) * AL, mass_evidence="assumption",
                   mass_note_zh="建模体积 × 2700 kg/m3", material="aluminium", geometry_evidence="assumption"))


def clamp_2f140() -> LabwareAsset:
    a = LabwareAsset("robotiq_2f140_vjaw_clamp", "labware.robotiq_2f140_vjaw_clamp", "台式夹持器（Robotiq 2F-140 指尖朝上，V 形夹爪）",
                     "Bench clamp: Robotiq 2F-140 mounted fixed, fingers up, with V-jaws (decapping fixture)", "racks", "labware.fixture.clamp", "accessory",
                     sources=_src("robotiq_2f140", "eo_breadboard_200", "clamp_vjaw_assumption", "holder_robot_check"),
                     description_zh="单臂机器人开盖 / 拧盖用的台式夹具：Robotiq 2F-140（行程 140 mm，夹持力 10-125 N）指尖朝上固定在 200 × 200 mm 铝面包板上，"
                                    "装自制 150° V 形夹爪；容器从上方放到夹爪间的台面上，夹爪合拢夹住瓶身（防转），机器人拧下 / 拧上盖，再张开取走。")
    plate_t, cpl_h, cpl_r, hb = 0.013, 0.0135, 0.0375, (0.149, 0.068, 0.180)
    z_c = plate_t + cpl_h
    z_bed = z_c + hb[2]
    bed_t = 0.010
    z_top = z_bed + bed_t
    plate = _box(0.200, 0.200, plate_t, 0, 0, plate_t / 2)
    cpl = Prim("cylinder", [cpl_r, cpl_h], [0, 0, plate_t + cpl_h / 2])
    house = _box(hb[0], hb[1], hb[2], 0, 0, z_c + hb[2] / 2)
    bed = _box(0.150, 0.080, bed_t, 0, 0, z_bed + bed_t / 2)
    # collision proxy: housing + bed as ONE 150 x 80 box from the coupling to the bed top.  A separate 10 mm slab hull (the bed alone)
    # threw every standing container in PhysX within 2-3 steps, wherever it was placed (clamp diag 1-8, round E2); one solid box and a
    # 3 mm slab both hold them.  The visual bed stays the 10 mm plate.
    house_bed = _box(0.150, 0.080, hb[2] + bed_t, 0, 0, z_c + (hb[2] + bed_t) / 2)
    m_base = (_vol([plate, bed]) * AL) + 0.150 + 1.025      # plate + bed aluminium, coupling ~0.15 kg (assumption), gripper (documented)
    a.add(Link("body", "底座与夹持器", "固定：面包板、联轴器、2F-140 机体、承台", "铝面包板 200×200×13 mm + Robotiq 联轴器 + 2F-140 机体 + 承台",
               visual=[(_mesh([plate]), (0.12, 0.12, 0.13, 1.0)), (_mesh([cpl, house]), (0.20, 0.22, 0.25, 1.0), {"name": "gripper"}),
                       (_mesh([bed]), STEEL, {"name": "bed"})],
               collision=[plate, cpl, house_bed], mass_kg=m_base, mass_evidence="documented",
               mass_note_zh="2F-140 1.025 kg（手册）+ 面包板与承台（铝，建模）+ 联轴器 0.15 kg（假设）", material="aluminium_steel",
               geometry_evidence="assumption"))
    _add_vjaws(a, z_top, 0.020)
    a.ports.append({"name": "clamp", "part": "body", "kind": "clamp", "position_m": [0.0, 0.0, round(z_top, 5)], "insert_axis": [0.0, 0.0, -1.0],
                    "capture_m": 0.010, "radius_m": 0.0665, "moves_with": "body", "headroom_m": None, "robot_use": True,
                    "fits": ["vial", "tube", "bottle", "jar", "headspace_vial_20ml", "reagent_bottle"], "finger_axis": [0.0, 1.0, 0.0],
                    "access_joints": ["jaw_left", "jaw_right"],
                    "note_zh": "承台面上的夹爪中心：容器底中心放在这里；夹爪沿 x 合拢，机器人手指沿 y 夹盖（与夹爪错开 90°）"})
    fr = _not_carried(0.200, 0.200, z_top + 0.021, "the clamp is bolted to the bench")
    fr["slot_clamp"] = frame([0.0, 0.0, z_top], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="夹爪中心（容器底中心）")
    _rack_labware(a, "clamp", "decapping_clamp", ("decapping_clamp", "clamp", "fixture"), "Robotiq (2F-140) + own V-jaws", "2F-140 adaptive gripper "
                  "mounted fixed, fingers up, 150 deg V-jaws, on a 200 x 200 mm breadboard", "2F-140 (gripper); breadboard Edmund Optics 200 x 200 mm",
                  fr, (0.200, 0.200, z_top + 0.021), sum(l.mass_kg for l in a.links), [],
                  "每个工位一个：开盖 / 拧盖时容器放进夹具")
    a.labware.update({"stroke_m": 0.140, "grip_force_n": [10.0, 125.0], "closing_speed_m_s": [0.030, 0.250], "payload_kg": 2.5,
                      "jaw": {"included_angle_deg": 150.0, "face_width_m": 0.040, "face_height_m": 0.020, "half_opening_rule": "r / cos(15 deg)",
                              "holds_diameter_m": [0.0068, 0.133], "centring_note": "a 150 deg V centres weakly; a 120 deg V would centre better "
                              "but holds only <= 121 mm (no Winchester 2.5 L)"},
                      "actuation": CLAMP_ACTUATION})
    a.limitations_zh = ["行程、夹持力、速度、质量与最大尺寸按 Robotiq 手册；面包板按 Edmund Optics 目录；V 形夹爪、承台、机体外形与联轴器为自制 / 假设。",
                        "真机手指走连杆（平行夹持模式指尖有竖向分量）：这里简化为直线滑动夹爪。"]
    return a


def clamp_2f140_low() -> LabwareAsset:
    """Low-profile variant for the fume hood (container base <= 0.03 m up): the 2F-140 lies on its side behind the jaws, fingers forward,
    closing horizontally just above a thin bed; 14 mm high V-jaws grip a 2 mL vial below 15 mm."""
    a = LabwareAsset("robotiq_2f140_vjaw_clamp_low", "labware.robotiq_2f140_vjaw_clamp_low", "低位台式夹持器（Robotiq 2F-140 卧装，V 形夹爪，通风橱用）",
                     "Low-profile bench clamp for the fume hood: Robotiq 2F-140 lying on its side, fingers forward, V-jaws just above the worktop",
                     "racks", "labware.fixture.clamp", "accessory", sources=_src("robotiq_2f140", "eo_breadboard_200", "clamp_vjaw_assumption",
                                                                                 "clamp_low_assumption", "holder_robot_check"),
                     description_zh="通风橱内开盖 / 拧盖用的低位夹具：Robotiq 2F-140 侧卧在铝板上、手指朝前，自制 150° V 形夹爪（14 mm 高）"
                                    "贴着 3 mm 承台水平合拢；容器底在台面上 16 mm（≤ 30 mm），457 mm 拉门下也能从上方够到瓶盖。")
    plate_t, bed_t = 0.013, 0.003
    z_top = plate_t + bed_t
    plate = _box(0.200, 0.360, plate_t, 0, 0.090, plate_t / 2)
    hb = (0.149, 0.180, 0.068)                                     # the housing lying: 149 wide, 180 long (back, +y), 68 high
    y_h0 = 0.075                                                  # behind a 133 mm Winchester standing in the jaws
    house = _box(hb[0], hb[1], hb[2], 0, y_h0 + hb[1] / 2, plate_t + hb[2] / 2)
    bracket = _box(0.120, 0.010, 0.060, 0, y_h0 + hb[1] + 0.005, plate_t + 0.030)
    bed = _box(0.150, 0.080, bed_t, 0, 0, plate_t + bed_t / 2)
    m_base = _vol([plate, bed, bracket]) * AL + 0.150 + 1.025
    a.add(Link("body", "底座与夹持器", "固定：铝板、支架、卧装 2F-140、承台", "铝板 200×360×13 mm + 支架 + Robotiq 联轴器 + 卧装 2F-140 + 3 mm 承台",
               visual=[(_mesh([plate]), (0.12, 0.12, 0.13, 1.0)), (_mesh([house, bracket]), (0.20, 0.22, 0.25, 1.0), {"name": "gripper"}),
                       (_mesh([bed]), STEEL, {"name": "bed"})],
               collision=[plate, house, bracket, bed], mass_kg=m_base, mass_evidence="documented",
               mass_note_zh="2F-140 1.025 kg（手册）+ 铝板、支架、承台（铝，建模）+ 联轴器 0.15 kg（假设）", material="aluminium_steel",
               geometry_evidence="assumption"))
    _add_vjaws(a, z_top, 0.014, arm=(0.020, y_h0))
    a.ports.append({"name": "clamp", "part": "body", "kind": "clamp", "position_m": [0.0, 0.0, round(z_top, 5)], "insert_axis": [0.0, 0.0, -1.0],
                    "capture_m": 0.010, "radius_m": 0.0665, "moves_with": "body", "headroom_m": None, "robot_use": True,
                    "fits": ["vial", "tube", "bottle", "jar", "headspace_vial_20ml", "reagent_bottle"], "finger_axis": [0.0, 1.0, 0.0],
                    "access_joints": ["jaw_left", "jaw_right"],
                    "note_zh": "承台面上的夹爪中心（台面上 16 mm）：容器底中心放在这里；夹爪沿 x 合拢，机器人手指沿 y 夹盖；机体在后方（+y）"})
    fr = _not_carried(0.200, 0.360, plate_t + hb[2], "the clamp is bolted to the worktop")
    fr["slot_clamp"] = frame([0.0, 0.0, z_top], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="夹爪中心（容器底中心）")
    _rack_labware(a, "clamp", "decapping_clamp_low", ("decapping_clamp", "clamp", "fixture", "hood_clamp"), "Robotiq (2F-140) + own V-jaws",
                  "2F-140 adaptive gripper lying on its side, fingers forward, 150 deg V-jaws 14 mm high, on a 200 x 360 mm plate",
                  "2F-140 (gripper)", fr, (0.200, 0.360, plate_t + hb[2]), sum(l.mass_kg for l in a.links), [], "通风橱内一个：容器底低于 30 mm")
    a.labware.update({"stroke_m": 0.140, "grip_force_n": [10.0, 125.0], "closing_speed_m_s": [0.030, 0.250], "payload_kg": 2.5,
                      "jaw": {"included_angle_deg": 150.0, "face_width_m": 0.040, "face_height_m": 0.014, "half_opening_rule": "r / cos(15 deg)",
                              "holds_diameter_m": [0.0068, 0.133], "grip_zone_above_base_m": [0.001, 0.015]},
                      "actuation": CLAMP_ACTUATION, "container_base_height_m": round(z_top, 4)})
    a.limitations_zh = ["行程、夹持力与质量按 Robotiq 手册；卧装方式、支架、200×360 mm 铝板、夹爪臂、14 mm 高 V 形夹爪与承台为自制 / 假设。"]
    return a


# ================================================================================================ syringe items: needles, sharps container, rack
PP_RHO, STEEL_RHO, PK_RHO = 900.0, 7900.0, 1240.0


def _sterican(slug, gauge_d, length, ref, colour, name):
    a = LabwareAsset(slug, f"labware.{slug}", f"B. Braun Sterican 注射针 {name}（REF {ref}，带针帽）", f"B. Braun Sterican needle {name}, Luer-Lock (REF {ref}), with sheath",
                     "consumables", "labware.consumable.needle", "passive", sources=_src("bbraun_sterican", "sterican_geometry_assumption", "robot_access"),
                     description_zh=f"一次性不锈钢注射针 {name}（{gauge_d * 1000:.2f} × {length * 1000:.0f} mm），Luer-Lock 聚丙烯针座（ISO 6009 色标），带 PP 针帽；"
                                    "装到注射器 Luer 头上抽液，用后丢进利器盒。")
    hub_r, hub_h, sh_r, extra = 0.00375, 0.015, 0.0025, 0.003
    z_hub = extra + length
    cannula = Prim("cylinder", [gauge_d / 2, length], [0, 0, extra + length / 2])
    hub = Prim("cylinder", [hub_r, hub_h], [0, 0, z_hub + hub_h / 2])
    shell = math.pi * ((gauge_d / 2) ** 2 - (gauge_d / 2 - 0.0001) ** 2) * length
    a.add(Link("body", "针座与针管", "Luer-Lock 针座接注射器；针管吸液", f"PP 针座 Ø7.5 × 15 mm + 不锈钢针管 {gauge_d * 1000:.2f} × {length * 1000:.0f} mm",
               visual=[(_mesh([hub]), colour), (_mesh([cannula]), STEEL, {"name": "cannula"})], collision=[hub, cannula],
               mass_kg=_vol([hub]) * PP_RHO * 0.5 + shell * STEEL_RHO, mass_evidence="assumption", mass_note_zh="针座体积 × PP × 50 %（中空）+ 针管壁 × 钢",
               material="pp_steel", geometry_evidence="assumption"))
    sh_len = length + extra + 0.007
    sheath = Prim("cylinder", [sh_r, sh_len], [0, 0, sh_len / 2])
    # collision: a hollow sleeve (4 wall strips round the cannula, an end cap) ending below the hub, so sheath and needle do not overlap
    wl, wt = length + extra - 0.001, 0.0008
    # (labware 11-02: the square sleeve inscribed in the O 5 mm sheath - its corners on the circle; it was 1 mm outside)
    a_ = sh_r / math.sqrt(2.0) - 0.0001
    sh_col = [Prim("box", [wt, 2 * a_, wl], [sx * (a_ - wt / 2), 0, wl / 2]) for sx in (-1, 1)] + \
             [Prim("box", [2 * a_ - 2 * wt, wt, wl], [0, sy * (a_ - wt / 2), wl / 2]) for sy in (-1, 1)] + [Prim("box", [2 * a_, 2 * a_, extra - 0.0005], [0, 0, (extra - 0.0005) / 2])]
    a.add(Link("sheath", "针帽", "保护针尖（沿针轴向下拔下后抽液）", "PP 针帽 Ø5 mm", parent="body", origin_m=[0.0, 0.0, 0.0],
               visual=[(_mesh([sheath]), (0.95, 0.95, 0.95, 0.6))], collision=sh_col, mass_kg=_vol([sheath]) * PP_RHO * 0.4,
               mass_evidence="assumption", mass_note_zh="体积 × PP × 40 %（中空）", material="pp", geometry_evidence="assumption", detachable=True))
    top = z_hub + hub_h
    fr = top_down_frames(top - 0.006, top, 2 * hub_r, yaw_free=True, contact_z=(top - 0.012, top), note_zh="俯抓针座（针尖朝下）")
    a.labware.update({"type_id": a.asset_type_id, "family": "needle", "labware_class": "luer_lock_needle", "fits": ["needle", "luer_lock_needle"],
                      "maker": "B. Braun", "model": f"Sterican {name}", "catalogue_no": f"REF {ref}", "frames": fr, "nominal_capacity_m3": None,
                      "brim_capacity_m3": None, "interior": None, "outer": {"size_m": [2 * hub_r, 2 * hub_r, round(top, 5)]},
                      "size_m": [2 * hub_r, 2 * hub_r, round(top, 5)], "needle": {"od_m": gauge_d, "length_m": length, "hub": "Luer-Lock, PP (ISO 6009)"},
                      "closure": {"type": "pull_off", "link": "sheath", "axis": [0, 0, -1], "clear_lift_m": 0.010,
                                  "rule_zh": "针帽沿针轴拔下 / 套回"},
                      "empty_mass_kg": round(sum(l.mass_kg for l in a.links), 7), "franka_grasp_ok": True, "stands_upright": False,
                      "stands_upright_note": "a needle does not stand: it lies in its box, or stands sheath-down in the bench clamp while a syringe is "
                                             "twisted on", "storage_note_zh": "一盒放在注射器支架旁"})
    a.limitations_zh = ["规格、REF 与材料按 B. Braun / 经销商；针座与针帽尺寸、质量为假设。"]
    return a


def sterican_070() -> LabwareAsset:
    return _sterican("bbraun_sterican_0p90x70_4665791b", 0.0009, 0.070, "4665791B", (0.98, 0.85, 0.20, 0.85), "0.90 × 70 mm G 20")


def sterican_120() -> LabwareAsset:
    return _sterican("bbraun_sterican_0p80x120_4665643", 0.0008, 0.120, "4665643", (0.25, 0.65, 0.30, 0.85), "0.80 × 120 mm G 21")


def medibox_08() -> LabwareAsset:
    a = LabwareAsset("bbraun_medibox_0p8l_6314344", "labware.bbraun_medibox_0p8l_6314344", "B. Braun Medibox 利器盒 0.8 L（B. Braun 9193424）",
                     "B. Braun Medibox needle and waste container 0.8 L (B. Braun article 9193424; Faust cat. no. 6.314 344)", "containers", "labware.container.sharps", "passive",
                     sources=_src("bbraun_medibox_08", "medibox_assumption", "robot_access"),
                     description_zh="用过的注射针从上方投入的利器盒：98 × 98 × 180 mm，标称 0.8 L、装填 0.67 L（目录）；盖上 Ø30 mm 投放口为假设。")
    W, H, w, lid, hole = 0.098, 0.180, 0.002, 0.010, 0.030
    walls = [_box(W, W, w, 0, 0, w / 2), _box(w, W, H - w - lid, -(W - w) / 2, 0, w + (H - w - lid) / 2), _box(w, W, H - w - lid, (W - w) / 2, 0, w + (H - w - lid) / 2),
             _box(W - 2 * w, w, H - w - lid, 0, -(W - w) / 2, w + (H - w - lid) / 2), _box(W - 2 * w, w, H - w - lid, 0, (W - w) / 2, w + (H - w - lid) / 2)]
    zl = H - lid / 2
    lidp = [_box((W - hole) / 2, W, lid, sx * (hole / 2 + (W - hole) / 4), 0, zl) for sx in (-1, 1)] + \
           [_box(hole, (W - hole) / 2, lid, 0, sy * (hole / 2 + (W - hole) / 4), zl) for sy in (-1, 1)]
    a.add(Link("body", "利器盒", "收集用过的针（只进不出）", "PP 盒 98×98×180 mm，盖上 Ø30 mm 投放口", visual=[(_mesh(walls + lidp), (0.95, 0.80, 0.10, 1.0))],
               collision=walls + lidp, mass_kg=_vol(walls + lidp) * PP_RHO, mass_evidence="assumption", mass_note_zh="建模体积 × 900 kg/m3",
               material="pp", geometry_evidence="documented"))
    a.ports.append({"name": "drop", "part": "body", "kind": "dispense", "position_m": [0.0, 0.0, H], "insert_axis": [0.0, 0.0, -1.0], "capture_m": 0.015,
                    "radius_m": hole / 2, "moves_with": "body", "headroom_m": None, "robot_use": True, "fits": ["needle"],
                    "note_zh": "投放口：针尖朝下从上方放入后松开"})
    fr = _not_carried(W, W, H, "98 mm box (> 74 mm grip), stays on the bench")
    fr["slot_drop"] = frame([0.0, 0.0, H], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="投放口中心")
    _rack_labware(a, "sharps_container", "sharps_container", ("sharps_container",), "B. Braun", "Medibox needle and waste container 0.8 L",
                  "9193424 (B. Braun article no.; Faust cat. no. 6.314 344)", fr, (W, W, H), _vol(walls + lidp) * PP_RHO, [], "注射器支架旁的台面上")
    a.labware.update({"nominal_capacity_m3": 8e-4, "nominal_capacity_evidence": "documented (0.8 l)", "brim_capacity_m3": 8e-4,
                      "brim_capacity_evidence": "documented nominal 0.8 l", "fill_capacity_m3": 6.7e-4,
                      "fill_capacity_evidence": "documented filling capacity 0.67 l (the fill line)", "interior": {"shape": "box", "size_m": [W - 2 * w, W - 2 * w],
                      "radius_m": round(W / 2 - w, 5), "floor_m": w, "height_m": H - lid}, "closure": None})
    a.limitations_zh = ["容量与外形按目录；壁厚、盖与投放口为假设。"]
    return a


def unwire_20mm() -> LabwareAsset:
    def robot(name, x, y):
        return (ord(name[0]) - 65) % 2 == 0 and int(name[1:]) % 2 == 1
    a = _deck_rack("nalgene_unwire_rack_20mm_5970_0020", "Nalgene Unwire 20 mm 试管架（5970-0020，40 位 4×10）",
                   "Thermo Scientific Nalgene Unwire test tube rack for 20 mm tubes, 40 positions 4 x 10 (5970-0020)",
                   ("nalgene_unwire_5970_0020", "unwire20_assumption"), 0.250, 0.102, (0.040, 0.080), 0.0215, 10, 4, 0.025, 0.025, 0.083,
                   ("tube_20mm", "falcon_15ml", "quartz_uv_vessel", "test_tube"), ["labware.falcon_tube_15ml", "labware.metrohm_quartz_vessel_12ml"],
                   robot, "Thermo Scientific (Nalgene)", "Unwire test tube rack, 20 mm, 40 positions (4 x 10), polyketone", "5970-0020",
                   "注射器抽液时把不能自立的源容器（15 mL 离心管、石英 UV 消解管）放在注射器支架底座上的试管架里（目录：40 位 4×10，250×102×83 mm）；"
                   "机器人用隔排隔列的 10 个位。")
    a.limitations_zh = ["位数、4×10 排列与外形按 Thermo / 经销商目录；层高、孔径与孔距为假设。"]
    return a


def ika_stand_clamp() -> LabwareAsset:
    a = LabwareAsset("ika_stand_clamp_h16v_r350", "labware.ika_stand_clamp_h16v_r350", "IKA 支架夹（H 16 V 支杆 + H 44 双顶丝 + R 350 万能夹）",
                     "IKA stand clamp on the hotplate: support rod H 16 V + boss head H 44 + universal clamp R 350", "racks", "labware.fixture.clamp",
                     "accessory", sources=_src("ika_stand_parts", "ika_stand_assumption", "holder_robot_check"),
                     description_zh="IKA 磁力加热搅拌器上的支架夹：H 16 V 支杆（Ø10 × 450 mm）拧进 RCT digital 的支杆孔，H 44 双顶丝夹装 R 350 万能夹"
                                    "（夹持 ≤ 110 mm）；在加热板上原位开盖 / 取样时夹住反应瓶防转。")
    rod_r, rod_l = 0.005, 0.450
    reach, z_plate, z_j = 0.0877, 0.038, 0.088
    rod = Prim("cylinder", [rod_r, rod_l], [0, 0, rod_l / 2])
    boss = _box(0.030, 0.040, 0.050, 0.010, 0, z_j)
    arm = Prim("cylinder", [0.0055, reach - 0.055], [0.025 + (reach - 0.055) / 2, 0, z_j], [0.0, math.pi / 2, 0.0])
    a.add(Link("body", "支杆、双顶丝与夹臂", "固定在加热器上", "不锈钢支杆 Ø10 × 450 mm + 铸铝双顶丝 + 夹臂 Ø11 mm",
               visual=[(_mesh([rod]), STEEL), (_mesh([boss, arm]), (0.55, 0.57, 0.60, 1.0), {"name": "boss_arm"})], collision=[rod, boss, arm],
               mass_kg=_vol([rod]) * STEEL_RHO + _vol([boss, arm]) * AL, mass_evidence="assumption", mass_note_zh="支杆 × 钢 + 双顶丝与臂 × 铝",
               material="steel_aluminium", geometry_evidence="assumption"))
    for jid, side in (("jaw_left", -1.0), ("jaw_right", 1.0)):        # jaws close along the asset's y (across the arm)
        pr = []
        for q in _vjaw(side, z_j - 0.010 - 0.001, h=0.020, half_w=0.015, t=0.008):
            ox, oy, oz = q.origin_m
            pr.append(Prim("box", [q.size_m[1], q.size_m[0], q.size_m[2]], [oy, ox, oz], [0.0, 0.0, -q.rpy_rad[2]]))
        a.add(Link(jid, "夹爪（左）" if side < 0 else "夹爪（右）", "夹住瓶身防转", "R 350 夹爪（衬垫 V 形 150°，30 宽 × 20 高 mm，假设）", parent="body",
                   origin_m=[reach, side * 0.055, 0.0],
                   joint={"type": "prismatic", "axis": [0, -side, 0], "limits": [0.0, 0.055], "evidence": "documented",
                          "source_ids": ["ika_stand_parts", "ika_stand_assumption"],
                          "note_zh": "q = 合拢行程：0 = 张开（开口 110 mm，R 350 上限），0.055 = 合到中心；夹住半径 r 时 q = 0.055 − r/cos15°"},
                   visual=[(_mesh(pr), (0.85, 0.40, 0.20, 1.0))], collision=pr, mass_kg=_vol(pr) * AL, mass_evidence="assumption",
                   mass_note_zh="体积 × 铝", material="aluminium_cork", geometry_evidence="assumption"))
    a.ports.append({"name": "clamp", "part": "body", "kind": "clamp", "position_m": [reach, 0.0, z_plate], "insert_axis": [0.0, 0.0, -1.0], "capture_m": 0.010,
                    "radius_m": 0.055, "moves_with": "body", "headroom_m": None, "robot_use": True, "fits": ["bottle", "flask", "vial", "reagent_bottle"],
                    "finger_axis": [1.0, 0.0, 0.0], "access_joints": ["jaw_left", "jaw_right"],
                    "note_zh": "加热板面上的瓶底中心（支杆孔到板中心 87.7 mm）；夹爪沿 y 合拢，机器人手指沿 x 夹盖"})
    fr = _not_carried(0.120, 0.120, rod_l, "fixed in the hotplate's stand hole")
    fr["slot_clamp"] = frame([reach, 0.0, z_plate], "base_link", rot=[0.0, 0.0, 0.0, 1.0], note_zh="瓶底中心（加热板面）")
    _rack_labware(a, "clamp", "stand_clamp", ("stand_clamp", "clamp", "fixture"), "IKA", "H 16 V support rod + H 44 boss head + R 350 universal clamp",
                  "H 16 V (0001545100) + H 44 (0002437700) + R 350 (0001752900)", fr, (0.150, 0.130, rod_l), sum(l.mass_kg for l in a.links), [],
                  "装在 IKA RCT digital 的支杆孔上（asset port stand_hole），夹臂指向板中心")
    a.labware.update({"grip_force_n": [10.0, 60.0], "grip_force_note": "assumption: a hand-tightened R 350 wing screw",
                      "jaw": {"included_angle_deg": 150.0, "face_width_m": 0.030, "face_height_m": 0.020, "half_opening_rule": "r / cos(15 deg)",
                              "holds_diameter_m": [0.010, 0.110]},
                      "actuation": {"joints": ["jaw_left", "jaw_right"], "open_q_m": [0.0, 0.0], "closed_q_m": [0.055, 0.055], "max_force_n_per_jaw": 60.0,
                                    "q_meaning": "closing travel: 0 = open (110 mm), 0.055 = at the centre",
                                    "note": "stands in for tightening the R 350 wing screw: the executor closes / opens the jaws"},
                      "mount": {"instrument": "instrument.ika_plate_rctdigital", "port": "stand_hole", "yaw_rule": "+x of this asset toward the plate centre"}})
    a.limitations_zh = ["支杆 / 双顶丝 / 万能夹的身份、尺寸与容量按 IKA / 经销商；夹爪形状、行程驱动与夹持力为假设（实物用翼形螺丝手动夹紧）。"]
    return a


# ================================================================================================ the micro spatula (narrow necks)
STAINLESS_C = (0.78, 0.79, 0.81, 1.0)


def microspatula_3343() -> LabwareAsset:
    """Bochem 3343 microspoon spatula: the narrow-neck partner of the 9 mm Bochem 3340 (11-01).  Same frame as the 3340's: x along
    the rod toward the blade, lying flat on z = 0; spoon 4 x 6 mm (W x L) at x -0.075 .. -0.069, rod O 3 mm -0.069 .. +0.030, blade
    45 x 5 mm +0.030 .. +0.075 (150 mm overall) - the tools agent's MICROSPATULA spec."""
    a = LabwareAsset("bochem_microspatula_3343", "labware.bochem_microspatula_3343", "Bochem 3343 微量药匙（150 mm，18/10 不锈钢，4×6 mm 小匙 + 5×45 mm 平铲）",
                     "Bochem 3343 microspoon spatula, 150 mm, 18/10 stainless steel (spoon 4 x 6 mm, spatula 5 x 45 mm)", "tools",
                     "labware.tool.spatula", "tool", sources=_src("bochem_3343", "microspatula_assumption", "robot_access"),
                     description_zh="双头微量药匙 Bochem 3343：总长 150 mm、4×6 mm 小匙（Type 1 匙形）、5×45 mm 平铲；用于窄口容器（顶空瓶、2 mL 瓶）；"
                                    "平放在台面上（沿 X 轴）。宽口容器用 Bochem 3340（Ø9 mm 匙头）。")
    r_rod, x0, x1 = 0.0015, -0.069, 0.030
    rod = Prim("cylinder", [r_rod, x1 - x0], [(x0 + x1) / 2, 0, r_rod], [0, math.pi / 2, 0])
    blade = Prim("box", [0.045, 0.005, 0.0006], [0.0525, 0, 0.0003])
    sw, sl, sd, sheet = 0.004, 0.006, 0.0015, 0.0005
    xs = -0.072
    prof = [(0.0, 0.0)] + [(0.5 * sw * math.sin(t), sd * (1 - math.cos(t))) for t in [0.15 + k * (math.pi / 2 - 0.15) / 7 for k in range(8)]] + [(0.0, sd)]
    bowl = revolve(prof, sections=24)                       # half ellipsoid, flat side up: 4 mm across, stretched to 6 mm along x
    bowl.apply_scale([sl / sw, 1.0, 1.0])
    bowl.apply_translation([xs, 0, 0])
    vis = trimesh.util.concatenate([rod.mesh(), blade.mesh(), bowl])
    spoon_col = Prim("box", [sl, sw, sd], [xs, 0, sd / 2])
    col = [rod, blade, spoon_col]
    bowl_vol = (2.0 / 3.0) * math.pi * (sw / 2) * (sl / 2) * sd                       # level capacity of the bowl
    shell = math.pi * (sw / 2) * (sl / 2) * 1.6 * sheet       # bowl sheet: its surface (~1.6 x the 4 x 6 mm ellipse) x 0.5 mm
    vol = rod.mesh().volume + blade.mesh().volume + shell
    m = vol * SS304
    a.add(Link("body", "药匙", "取粉末/固体（小匙，过窄口）或刮平（平铲）", "18/10 不锈钢（1.4301）", visual=[(vis, STAINLESS_C)], collision=col,
               mass_kg=m, mass_evidence="assumption", mass_note_zh="钢件体积 × 7900 kg/m3（杆 Ø3 mm、平铲 0.6 mm、匙 0.5 mm 薄片：假设）",
               material="stainless_18_10", geometry_evidence="documented", geometry_note_zh="总长 150、小匙 4×6、平铲 5×45 mm 按经销商目录；杆径与厚度为假设"))
    fr = top_down_frames(r_rod, 2 * r_rod, 2 * r_rod, yaw_free=False, xy=(-0.0195, 0.0), contact_z=(0.0, 2 * r_rod),
                         note_zh="俯抓杆中部（Ø3 mm），手指沿 Y 合拢；平放时 TCP 贴近台面")
    fr["spoon"] = frame([xs, 0, sd], "base_link", rot=[0, 0, 0, 1], note_zh="小匙中心（取粉点）")
    fr["blade_tip"] = frame([0.075, 0, 0.0003], "base_link", rot=[0, 0, 0, 1], note_zh="平铲端")
    a.labware = {"type_id": a.asset_type_id, "family": "spatula", "labware_class": "spatula", "fits": ["spatula", "tool_holder"],
                 "maker": "Bochem", "model": "Microspoon spatula, 150 mm, 18/10 stainless steel, Type 1 spoon shape (spoon 4 x 6 mm, spatula 5 x 45 mm)",
                 "catalogue_no": "3343 (distributor part 6.076 691)",
                 "spoon_capacity_level_m3": round(bowl_vol, 11), "spoon_capacity_heaped_m3": round(bowl_vol * 1.6, 11),
                 "spoon_width_m": sw, "spoon_length_m": sl,
                 "frames": fr, "empty_mass_kg": round(m, 5), "franka_grasp_ok": True, "stands_upright": False,
                 "powder_note_zh": "一匙平/堆取量 ≈ spoon_capacity × 粉末堆密度（堆取 = 1.6 × 平取，同 3340）；转移量由宿主账本记录（powder handling）"}
    a.prop("body", "length_m", 0.150, "m", "总长", "documented", ["bochem_3343"])
    a.prop("body", "spoon_size_m", [sw, sl], "m", "小匙宽 × 长", "documented", ["bochem_3343"])
    a.prop("body", "spatula_size_m", [0.005, 0.045], "m", "平铲宽 × 长", "documented", ["bochem_3343"])
    a.prop("body", "rod_diameter_m", 2 * r_rod, "m", "杆径", "assumption", ["microspatula_assumption"])
    a.limitations_zh = ["总长、小匙与平铲尺寸、材质按经销商目录；杆径、匙深、厚度与质量为假设。", "取粉量按匙头容积 × 堆密度由宿主计算，不模拟颗粒。"]
    return a


# ================================================================================================ syringe post clamp on the decap clamps
BOCHEM_5625 = {"boss": (0.022, 0.022, 0.026), "shaft_l": 0.040, "shaft_d": 0.008, "jaw_l": 0.041, "jaw_t": 0.004, "jaw_h": 0.007,
               "range": 0.025, "mass": 0.088}


def _syringe_post_clamp(slug, low: bool) -> LabwareAsset:
    """A Bochem 5625 'Automatic' burette clamp on an Edmund Optics 12.7 mm post in a post holder, screwed into the decap clamp's
    breadboard: it holds a syringe barrel over the container in the decap clamp's seat (the needle down into it).  Same frame as the
    decap clamp it goes on (the seat axis at x = y = 0, the board's underside at z = 0): spawned with that clamp's pose."""
    name = "低位开盖夹具（通风橱）" if low else "台式开盖夹具"
    a = LabwareAsset(slug, f"labware.{slug}", f"注射器立杆夹（{name}用：Edmund 12.7 mm 立杆 + 杆座 + Bochem 5625 自动滴定管夹）",
                     f"Syringe post clamp for the {'low-profile (fume hood)' if low else 'jaws-up bench'} decap clamp: Bochem 5625 burette "
                     "clamp on an Edmund Optics 12.7 mm post and post holder", "racks", "labware.fixture.syringe_post_clamp", "passive",
                     sources=_src("bochem_5625", "eo_post_m6", "eo_post_holder_m6", "post_clamp_assumption", "robot_access"),
                     description_zh="立杆拧在开盖夹具的 M6 面包板上，Bochem 5625 自动夹（0-25 mm）夹住注射器针筒，针头向下伸进夹在开盖夹具里的容器；"
                                    "针筒从夹爪开口侧推入 / 拉出。")
    plate_t = 0.013
    if low:
        hx, hy, holder_l, post_l, zj = -0.0625, -0.0525, 0.1016, 0.1524, 0.200   # front corner: clear of the jaws' finger arms (+y)
    else:
        hx, hy, holder_l, post_l, zj = -0.0375, 0.0625, 0.1524, 0.3048, 0.400
    C = BOCHEM_5625
    r_h, r_p = 0.0127, 0.00635
    z_post0 = zj + C["boss"][2] / 2 + 0.006 - post_l                 # post top 6 mm over the bosshead
    holder = Prim("cylinder", [r_h, holder_l], [hx, hy, plate_t + holder_l / 2])
    post = Prim("cylinder", [r_p, post_l], [hx, hy, z_post0 + post_l / 2])
    reach = math.hypot(hx, hy)
    yaw = math.atan2(-hy, -hx)                                      # the arm: from the post toward the seat axis
    ux, uy = math.cos(yaw), math.sin(yaw)
    boss = Prim("box", list(C["boss"]), [hx, hy, zj], [0.0, 0.0, yaw])
    s0 = C["boss"][0] / 2
    shaft_c = s0 + C["shaft_l"] / 2
    shaft = Prim("box", [C["shaft_l"], C["shaft_d"], C["shaft_d"]], [hx + ux * shaft_c, hy + uy * shaft_c, zj], [0.0, 0.0, yaw])
    jc = s0 + C["shaft_l"] + C["jaw_l"] / 2
    half = C["range"] / 2 + C["jaw_t"] / 2
    jaws = [Prim("box", [C["jaw_l"], C["jaw_t"], C["jaw_h"]], [hx + ux * jc - uy * sgn * half, hy + uy * jc + ux * sgn * half, zj], [0.0, 0.0, yaw])
            for sgn in (-1.0, 1.0)]
    clamp_p = [boss, shaft] + jaws
    m_post = math.pi * r_p ** 2 * post_l * 7900.0
    m_holder = math.pi * r_h ** 2 * holder_l * AL * 0.4
    a.add(Link("body", "立杆夹", "夹住注射器针筒（针头朝下进入开盖夹具里的容器）",
               "Edmund 12.7 mm 不锈钢立杆 + M6 杆座 + Bochem 5625 自动滴定管夹（镀铬铝）",
               visual=[(_mesh([holder]), (0.12, 0.12, 0.13, 1.0), {"name": "holder"}), (_mesh([post]), (0.78, 0.79, 0.81, 1.0), {"name": "post"}),
                       (_mesh(clamp_p), (0.80, 0.81, 0.83, 1.0), {"name": "bochem_5625"})],
               collision=[holder, post] + clamp_p, mass_kg=m_post + m_holder + C["mass"], mass_evidence="assumption",
               mass_note_zh="立杆钢 7900、杆座铝 2700 kg/m3（空心 40 %）按体积；夹子 0.088 kg（目录）", material="steel_aluminium",
               geometry_evidence="assumption"))
    seat_z = zj
    a.ports.append({"name": "syringe", "part": "body", "kind": "syringe_clamp", "position_m": [0.0, 0.0, round(seat_z, 5)],
                    "insert_axis": [round(-ux, 5), round(-uy, 5), 0.0], "capture_m": 0.010, "radius_m": C["range"] / 2, "moves_with": "body",
                    "headroom_m": None, "robot_use": True, "fits": ["syringe"],
                    "note": f"the barrel axis vertical over the decap seat, jaw centre {zj * 1000:.0f} mm over the bench; the barrel enters / leaves "
                            f"along insert_axis from the jaws' open end; jaws 0-25 mm (Bochem 5625); the post {reach * 1000:.1f} mm from the seat axis"})
    top = z_post0 + post_l
    a.labware = {"type_id": a.asset_type_id, "family": "syringe_post_clamp", "labware_class": "syringe_post_clamp", "fits": ["breadboard_m6"],
                 "maker": "Bochem (clamp) / Edmund Optics (post, post holder)",
                 "model": f"Bochem 5625 'Automatic' burette clamp on a 12.7 mm x {post_l * 1000:.1f} mm M6 post in a {holder_l * 1000:.1f} mm M6 post holder",
                 "catalogue_no": f"Bochem 5625; Edmund #{'56791' if low else '56794'} post, #{'90-596' if low else '90-597'} post holder",
                 "mounts_on": "labware.robotiq_2f140_vjaw_clamp_low" if low else "labware.robotiq_2f140_vjaw_clamp",
                 "mount": {"breadboard_hole_m": [hx, hy], "thread": "M6", "board_top_z_m": plate_t, "post_bottom_z_m": round(z_post0, 5),
                           "post_top_z_m": round(top, 5), "post_in_holder_m": round(plate_t + holder_l - z_post0, 5),
                           "jaw_centre_z_m": zj, "post_to_seat_m": round(reach, 5), "arm_yaw_deg": round(math.degrees(yaw), 2)},
                 "frames": {"syringe_seat": frame([0.0, 0.0, seat_z], "base_link", rot=[0, 0, 0, 1],
                                                  note_zh="针筒轴线（竖直）穿过开盖夹具座位中心；夹爪中心高度")},
                 "empty_mass_kg": round(m_post + m_holder + C["mass"], 5), "franka_grasp_ok": False, "stands_upright": True,
                 "size_m": None, "outer": {"size_m": [0.2, 0.2, round(top, 4)]}, "interior": None,
                 "nominal_capacity_m3": None, "brim_capacity_m3": None,
                 "storage_note_zh": "固定在开盖夹具面包板上，不搬动"}
    a.limitations_zh = ["立杆、杆座长度与螺纹、Bochem 5625 的量程与质量按目录；杆座外径、夹子各部分尺寸与安装孔位为假设。",
                        "夹爪画成张开到 25 mm；自锁夹持（弹簧摩擦）在场景中由停靠（dock）代替。"]
    return a


def syringe_post_clamp() -> LabwareAsset:
    return _syringe_post_clamp("syringe_post_clamp_2f140", low=False)


def syringe_post_clamp_low() -> LabwareAsset:
    return _syringe_post_clamp("syringe_post_clamp_2f140_low", low=True)


# ================================================================================================ Sure/Seal 100 mL (septum stock)
def sureseal_100ml() -> LabwareAsset:
    """Sigma-Aldrich 271004-100ML anhydrous acetonitrile in its 100 mL (4-oz) Sure/Seal bottle: a crimped crown with an elastomer liner -
    a needle goes through the closed cap, the cap does not come off by hand (world closure keys ``septum`` and ``crimped``)."""
    from labware_kit import fill_height, inner_volume_below, profile_volume, revolve, ring_boxes
    a = LabwareAsset("sigmaaldrich_sureseal_100ml_271004", "labware.sigmaaldrich_sureseal_100ml_271004",
                     "Sigma-Aldrich Sure/Seal 100 mL 瓶（271004 无水乙腈，皇冠压盖 + 弹性体衬垫隔垫）",
                     "Sigma-Aldrich Sure/Seal 100 mL bottle (271004-100ML anhydrous acetonitrile): crimped crown cap over an elastomer liner",
                     "containers", "labware.container.bottle", "passive", sources=_src("sigma_271004", "aldrich_al134", "sureseal_geometry_assumption", "robot_access"),
                     description_zh="Sigma-Aldrich 无水溶剂的 Sure/Seal 包装：100 mL（4 oz）玻璃瓶，皇冠盖压封在弹性体衬垫上（盖中心有孔），针头穿过衬垫取液，"
                                    "盖不能用手拧下；外面的酚醛螺旋盖不建模。瓶身几何为假设（厂家不公布图纸）。")
    R, wall, floor = 0.0255, 0.0025, 0.003
    z_body, z_neck, z_top, r_neck, r_bore = 0.072, 0.088, 0.104, 0.01325, 0.00875
    outer = [(0.0, 0.0), (R - 0.004, 0.0), (R, 0.004), (R, z_body), (R - 0.004, z_body + 0.008), (r_neck + 0.004, z_neck - 0.002),
             (r_neck, z_neck), (r_neck, z_top), (0.0, z_top)]
    inner = [(0.0, floor), (R - wall - 0.003, floor), (R - wall, floor + 0.003), (R - wall, z_body), (R - wall - 0.004, z_body + 0.0075),
             (r_bore + 0.003, z_neck - 0.003), (r_bore, z_neck), (r_bore, z_top)]
    shell = revolve(outer, sections=48)
    vol_glass = profile_volume(outer) - profile_volume(inner + [(0.0, z_top)])
    m_body = vol_glass * SODA
    col = [Prim("cylinder", [R - 0.002, floor], [0, 0, floor / 2])]
    pts = [(R, 0.004), (R, z_body), (R - 0.004, z_body + 0.008), (r_neck + 0.004, z_neck - 0.002), (r_neck, z_neck), (r_neck, z_top)]
    for (r0, z0), (r1, z1) in zip(pts[:-1], pts[1:]):
        col += ring_boxes(r0, z0, r1, z1, max(wall, 0.0025), 16 if r0 > 0.02 else 12)
    a.add(Link("body", "瓶身", "装无水溶剂；针头经盖上隔垫取液", "钠钙玻璃 4 oz 瓶（假设）", visual=[(shell, (0.75, 0.85, 0.85, 0.35))],
               collision=col, mass_kg=m_body, mass_evidence="assumption", mass_note_zh="建模玻璃体积 × 2500 kg/m3",
               material="soda_lime_glass", geometry_evidence="assumption"))
    r_cr, h_cr = 0.014, 0.006
    crown = Prim("cylinder", [r_cr, h_cr], [0, 0, h_cr / 2])
    m_crown = math.pi * r_cr ** 2 * h_cr * 0.35 * 7850.0 * 0.25 + math.pi * 0.013 ** 2 * 0.003 * 1200.0
    a.add(Link("crown", "皇冠压盖与衬垫", "压封瓶口；衬垫为针头可穿刺的隔垫", "镀锡钢皇冠盖（中心孔 Ø6 mm）+ 26×3 mm 弹性体衬垫（PTFE 面）",
               parent="body", origin_m=[0.0, 0.0, z_top], visual=[(crown.mesh(), (0.55, 0.55, 0.58, 1.0))], collision=[crown], mass_kg=m_crown,
               mass_evidence="assumption", mass_note_zh="皇冠盖钢片 + 衬垫（估计）", material="steel_elastomer", geometry_evidence="assumption"))
    top = z_top + h_cr
    brim = inner_volume_below(inner, z_top)
    nominal = 1.0e-4
    z_g = top - 0.037 + 0.004            # the palm (37 mm over the TCP) clears the crown; the long fingers' pads close on the body top
    fr = top_down_frames(z_g, top, 2 * R, yaw_free=True, contact_z=(z_g - 0.02545, z_body),
                         note_zh="俯抓瓶身上部（Ø51 mm）：手掌高于盖顶；长指指垫下段夹在瓶身直段上（约 20 mm）")
    fr["septum"] = frame([0.0, 0.0, top], "base_link", rot=[0, 0, 0, 1], note_zh="隔垫中心（皇冠盖中心孔）：针头从此竖直刺入")
    a.labware = {"type_id": a.asset_type_id, "family": "reagent_bottle", "labware_class": "bottle", "fits": ["bottle", "sureseal_bottle"],
                 "maker": "Sigma-Aldrich (Merck)", "model": "Sure/Seal bottle 100 mL (4 oz), crimped crown cap with elastomer liner; 271004-100ML acetonitrile anhydrous 99.8 %",
                 "catalogue_no": "271004-100ML", "nominal_capacity_m3": nominal, "brim_capacity_m3": round(brim, 9),
                 "nominal_capacity_evidence": "documented (100 mL fill, AL-134: 100 ml in the 4-oz Sure/Seal bottle)",
                 "outer": {"diameter_m": 2 * R, "height_body_m": z_top, "height_with_cap_m": top, "source_id": "sureseal_geometry_assumption"},
                 "interior": {"shape": "revolved", "radius_m": R - wall, "floor_m": floor, "height_m": z_top, "body_top_m": z_body,
                              "neck_radius_m": r_bore, "nominal_fill_height_m": round(fill_height(inner, nominal), 5),
                              "volume_table_m_ml": [[round(h, 5), round(inner_volume_below(inner, h) * 1e6, 3)] for h in [floor + k * (z_top - floor) / 20 for k in range(21)]],
                              "profile_rz_m": [[round(r, 5), round(z, 5)] for r, z in inner]},
                 "closure": {"type": "crimp", "crimped": True, "link": "crown", "cap_seat_z_m": z_top,
                             "septum": {"kind": "plug-style elastomer liner under a crimped crown (Sure/Seal)", "diameter_m": 0.026, "thickness_m": 0.003,
                                        "material": "elastomer, PTFE-faced (gray liner for acetonitrile)", "access_hole_d_m": 0.006,
                                        "source_ids": ["sigma_271004", "aldrich_al134", "sureseal_geometry_assumption"]},
                             "outer_cap": "phenolic screw cap over the crown (not modelled)",
                             "rule_zh": "皇冠盖压封，不能用手打开；装针头的注射器经隔垫取液 / 注入（盖保持在瓶上）"},
                 "frames": fr, "empty_mass_kg": round(m_body + m_crown, 5), "mass_body_kg": round(m_body, 5), "mass_cap_kg": round(m_crown, 5),
                 "mass_evidence": "computed from modelled volume x density (geometry assumed)", "stands_upright": True,
                 "franka_grasp_ok": bool(2 * R <= FRANKA_MAX_GRASP_M), "storage_note_zh": "易燃无水溶剂：放溶剂柜；取液后盖保持在瓶上"}
    a.limitations_zh = ["产品、包装形式（4 oz / 100 mL Sure/Seal，皇冠压盖 + 弹性体衬垫）与颈内径 17.5 mm、衬垫 26 mm 有出处；瓶身外形、高度、壁厚与质量为假设。",
                        "外层酚醛螺旋盖未建模；衬垫穿刺后的自封性不模拟（世界只记 septum = 可穿刺）。"]
    return a


# ================================================================================================ ErgoClip Syringe (XPR pan), re-modelled after the product photo (new-56, 2026-11-10)
def _ergoclip_v2_geom() -> dict:
    """The photo reading as numbers (m, rad).  Frame: origin = the pan centre on the pan's top, z up, -y toward the balance's front.
    Every value here is a PHOTO READING (the maker publishes no dimensions) except where a comment says 'maker'."""
    th = math.radians(14.0)          # bracket's lean from the vertical (photo: about 14 deg); set by the thumb screws
    L = 0.031                        # arm (pin) length (photo, 73 px, foreshortened)
    S = 0.084                        # lower arm pair -> upper arm, along the bracket (photo 222 px = 80-104 mm at 0.36-0.47 mm/px)
    xs, ysh, zsh = 0.020, -0.012, 0.096   # the 2 mL syringe's barrel lower end (its centre) at rest
    r_b, gap, rod_half, cap = 0.00525, 0.009, 0.00375, 0.0015   # Anton Paar 2 mL: barrel O 10.5, plunger rod 7.5 mm square (catalog); fork gap; tip cap radius
    p = (math.cos(th), math.sin(th))        # (y, z): along the arms, away from the bracket
    zs = (-math.sin(th), math.cos(th))      # (y, z): up along the bracket
    chord = math.sqrt(r_b ** 2 - (gap / 2) ** 2)

    def solve(sK):
        # rest lean phi for a shoulder contact at sK along the lower arms; the plunger rod's back face on the upper arm's capped tip
        best = None
        for i in range(0, 1200):
            ph = math.radians(i * 0.01)
            a, b = (-math.sin(ph), math.cos(ph)), (math.cos(ph), math.sin(ph))
            K = (ysh + chord * b[0], zsh + chord * b[1])
            B = (K[0] - 0.001 * zs[0] - sK * p[0], K[1] - 0.001 * zs[1] - sK * p[1])
            U = (B[0] + S * zs[0] + (L + cap) * p[0], B[1] + S * zs[1] + (L + cap) * p[1])   # the cap's far face
            h = (U[1] - zsh + rod_half * b[1]) / a[1]                                    # height along the axis where the rod's back face is at U's z
            yface = ysh + h * a[0] - rod_half * b[0]
            err = yface - U[0]
            if best is None or abs(err) < abs(best[0]):
                best = (err, ph, B, h)
        return best

    sK = 0.0255
    err, ph, B, h = solve(sK)
    return {"th": th, "L": L, "S": S, "xs": xs, "ysh": ysh, "zsh": zsh, "gap": gap, "p": p, "zs": zs, "B": B, "phi": ph, "h_contact": h, "sK": sK, "err": err}


def ergoclip_syringe() -> LabwareAsset:
    """METTLER TOLEDO ErgoClip Syringe 30460859, re-modelled after the product photo (2026-11-10): a sheet cage clipped on
    the pan, a post, a clamp sleeve with two thumb screws, a long rod, and on it a long flat bracket leaning ~14 deg with two thin arm
    sets at right angles to it: a pair at its lower end and one arm with a capped tip at its upper end.  Reading of how it holds: the
    syringe stands tip (needle) down with its barrel's lower end on the lower pair (tip / hub between them) and leans toward the bracket
    until its plunger rod rests on the upper arm's tip.  Frame: origin = the pan centre on the pan, z up, -y toward the balance's front."""
    G = _ergoclip_v2_geom()
    th, L, S, xs = G["th"], G["L"], G["S"], G["xs"]
    p, zs, B = G["p"], G["zs"], G["B"]
    a = LabwareAsset("mt_ergoclip_syringe_30460859", "labware.mt_ergoclip_syringe_30460859",
                     "METTLER TOLEDO ErgoClip 注射器夹（30460859，XPR/XSR 分析天平秤盘上放 1–10 mL 注射器；按产品照片重建）",
                     "METTLER TOLEDO ErgoClip Syringe 30460859 (holds 1-10 mL syringes on an XPR/XSR analytical balance pan; re-modelled after the product photo)",
                     "racks", "labware.holder.balance_syringe", "passive",
                     sources=_src("mt_ergoclip_syringe", "ergoclip_photo_reading", "robot_access"),
                     description_zh="夹在 XPR204E 秤盘上的注射器夹（按产品照片重建，厂家不公布尺寸）：薄板卡笼、立柱、带两个滚花螺钉的横夹套、长杆，"
                                    "杆上是一条后仰约 14° 的长扁支架，支架下端一对细臂、上端一根带帽细臂。注射器针头朝下，针筒下端坐在下面一对细臂上，"
                                    "向支架方向微倾（约 4.5°），活塞杆靠在上臂的帽头上。全部尺寸为照片读数。")

    def yz(pt, s_z=0.0, s_p=0.0):
        return (pt[0] + s_z * zs[0] + s_p * p[0], pt[1] + s_z * zs[1] + s_p * p[1])

    def tb(sx, sy, sz, x, c):   # a box in the bracket's tilted frame (local y = along the arms, local z = up the bracket)
        return Prim("box", [sx, sy, sz], [x, c[0], c[1]], [th, 0.0, 0.0])

    T = yz(B, S)
    ext = 0.006
    strip = tb(0.010, 0.001, S + 2 * ext, xs, yz(B, S / 2, -0.0005))
    fork = [tb(0.002, L, 0.002, xs + sx * (G["gap"] / 2 + 0.001), yz(B, 0.0, L / 2)) for sx in (-1, 1)]
    upper = tb(0.002, L, 0.002, xs, yz(T, 0.0, L / 2))
    capb = tb(0.003, 0.003, 0.003, xs, yz(T, 0.0, L))
    s_tab = 0.030
    Pt = yz(B, s_tab, -0.001)
    y_r = Pt[0] - 0.003
    rod_top = Pt[1] + 0.003
    rod = Prim("cylinder", [0.002, rod_top - 0.012], [xs, y_r, (rod_top + 0.012) / 2])
    tab = _box(0.006, 0.004, 0.004, xs, Pt[0] - 0.002, Pt[1])
    cw, cd, ch, t = 0.066, 0.030, 0.070, 0.001
    cage = [_box(cw, t, ch, 0.0, cd - t / 2, ch / 2)] + [_box(t, cd, ch, sx * (cw / 2 - t / 2), cd / 2, ch / 2) for sx in (-1, 1)] + \
           [_box(cw, 0.012, t, 0.0, cd - 0.006, t / 2)] + \
           [_box(t, 0.006, 0.018, sx * (cw / 2 - t / 2), yy, ch + 0.009) for sx in (-1, 1) for yy in (0.004, cd - 0.004)]
    post = [Prim("cylinder", [0.0025, 0.078], [0.0, 0.0, 0.039]), Prim("cylinder", [0.004, 0.003], [0.0, 0.0, 0.0795])]
    Rl = math.hypot(xs, y_r)
    psi = math.atan2(y_r, xs)
    dx, dy = xs / Rl, y_r / Rl
    s0, s1, zc = -0.005, Rl + 0.008, 0.040
    sleeve = [Prim("box", [s1 - s0, 0.008, 0.008], [dx * (s0 + s1) / 2, dy * (s0 + s1) / 2, zc], [0.0, 0.0, psi])] + \
             [Prim("box", [0.009, 0.003, 0.009], [dx * s, dy * s, zc + 0.0085], [0.0, 0.0, psi]) for s in (0.012, Rl - 0.012)]
    parts = cage + post + sleeve + [rod, tab, strip] + fork + [upper, capb]
    m = _vol(parts) * SS304
    a.add(Link("body", "ErgoClip 注射器夹", "在秤盘上托住注射器（针头朝下，微倾靠在上臂）", "不锈钢薄板、杆与细臂（照片读数）",
               visual=[(_mesh(cage), (0.80, 0.81, 0.83, 1.0), {"name": "cage"}), (_mesh(post + sleeve + [rod, tab]), (0.74, 0.75, 0.77, 1.0), {"name": "clamp"}),
                       (_mesh([strip] + fork + [upper]), (0.78, 0.79, 0.81, 1.0), {"name": "bracket"}), (_mesh([capb]), (0.12, 0.12, 0.12, 1.0), {"name": "tip_cap"})],
               collision=parts, mass_kg=m, mass_evidence="assumption",
               mass_note_zh="不锈钢 7900 kg/m3 × 建模体积（厂家不公布质量；经销商只给运输重量 1 lb）",
               material="stainless", geometry_evidence="assumption",
               geometry_note_zh="照片读数（厂家不公布尺寸）：比例基准见 sources.ergoclip_photo_reading；支架高度与倾角按金标 2 mL 注射器设定"))
    ph = G["phi"]
    seat = [xs, round(G["ysh"] + 0.010 * math.sin(ph), 5), round(G["zsh"] - 0.010 * math.cos(ph), 5)]
    fork_top = round(G["zsh"] + 0.003, 4)
    a.ports.append({"name": "syringe", "part": "body", "kind": "balance_holder", "position_m": seat, "insert_axis": [0.0, 0.0, -1.0],
                    "capture_m": 0.004, "radius_m": G["gap"] / 2, "moves_with": "body", "headroom_m": None, "robot_use": True, "fits": ["syringe"],
                    "note": "the syringe's origin (its tip end) at rest for the Anton Paar 2 mL syringe: tip down, the barrel's lower end (O 10.5 mm, 10 mm "
                            "over its origin) on the lower arm pair, leaning "
                            f"{math.degrees(ph):.1f} deg toward the bracket (-y) with its plunger rod on the upper arm's capped tip "
                            f"{(G['h_contact'] + 0.010) * 1000:.0f} mm over its origin; it goes in / out straight down / up from above (the XPR's top door), "
                            "held by the barrel just under its flange; the arms lie between the two fingers (pinch along x)"})
    a.labware = {"type_id": a.asset_type_id, "family": "balance_holder", "labware_class": "ergoclip_syringe", "fits": ["balance_pan"],
                 "holds": ["labware.antonpaar_syringe_2ml_luer_51974"],
                 "maker": "METTLER TOLEDO", "model": "ErgoClip Syringe (XPR/XSR analytical balances, 1-10 mL syringes)", "catalogue_no": "30460859",
                 "dimension_evidence": "photo reading, maker publishes no dimensions",
                 "photo_reading": {
                     "label": "photo reading, maker publishes no dimensions",
                     "scale_reference": "two references, both assumptions: (a) the cage's width = the SmartPan's published width 78 mm (XPR Essential "
                                        "reference manual, technical data: weighing pan 78 x 73 mm) -> 0.47 mm/px; (b) the long rod = O 4 mm -> 0.36-0.44 "
                                        "mm/px; lengths below are inside the 0.36-0.47 mm/px band",
                     "photo": "product photo, 500 x 500 px (Scales Galore listing 60848_500X500.jpg; the same picture in the XPR Essential reference manual p.145)",
                     "read_px": {"cage_width": 167, "cage_height": 155, "bracket_length": 227, "arm_spacing": 222, "arm_length": 73, "bracket_width": 25,
                                 "post_to_rod": 97, "rod_diameter": 10, "bracket_lean_deg": 14},
                     "model_m": {"cage_width": cw, "cage_depth": cd, "cage_height": ch, "bracket_length": round(S + 2 * ext, 4), "arm_spacing": S, "arm_length": L,
                                 "bracket_width": 0.010, "post_to_rod": round(Rl, 4), "rod_diameter": 0.004, "bracket_lean_rad": round(th, 4), "fork_gap": G["gap"]},
                     "set_for_task": "the bracket's height on the rod, its lean and the clamp's direction (all thumb-screw settings in the photo) are set for "
                                     "the Anton Paar 2 mL syringe with a 70 mm needle: barrel lower end 96 mm over the pan, needle point 10 mm over the pan",
                     "not_readable": "the gap of the lower arm pair (set to 9 mm: a Luer tip or a O 7.5 mm needle hub passes, the O 10.5 mm barrel end rests), "
                                     "the arms' position across the bracket (all on its centre line here), how the cage clips on the pan (hooks drawn, not "
                                     "functional), the cage's depth and windows, whether the arms can be moved along the bracket, material and mass"},
                 "lower_arms_z_m": round(G["zsh"], 4), "upper_arm_tip_z_m": round(yz(T, 0.0, L)[1], 4), "fork_gap_m": G["gap"], "rest_lean_deg": round(math.degrees(ph), 2),
                 "frames": {"cradle_top": frame([xs, G["ysh"], G["zsh"]], "base_link", rot=[0, 0, 0, 1], note_zh="下臂对上表面：针筒下端落在此处，针头朝下"),
                            "syringe_seat": frame(seat, "base_link", rot=[0, 0, 0, 1],
                                                  note_zh="Anton Paar 2 mL 注射器原点（针头端）静置时的位置（针筒下端在其上 10 mm，落在下臂对上；向支架倾约 4.5°）")},
                 "empty_mass_kg": round(m, 5), "franka_grasp_ok": False, "stands_upright": True,
                 "outer": {"size_m": [0.066, 0.086, round(yz(T, ext)[1], 4)]}, "interior": None, "nominal_capacity_m3": None, "brim_capacity_m3": None,
                 "storage_note_zh": "夹在 XPR204E 秤盘上（防风罩内），随天平一起去皮"}
    a.limitations_zh = ["只有料号、用途（1–10 mL 注射器、XPR/XSR 分析天平）有厂家出处；全部几何为产品照片读数（厂家不公布尺寸），质量为按建模体积的假设。",
                        "支架高度、倾角与夹套方向按金标 2 mL 注射器（带 70 mm 针头）设定；其他规格注射器需另行设定，未建。",
                        "注射器靠重力斜靠在上臂帽头上（约 4.5°），无锁紧；卡笼的挂钩只画出，不起作用（场景中夹子固定在秤盘上）。"]
    return a


# ================================================================================================ ErgoClip basket small (XPR pan; new-100, 2026-11-11, 11-11)
def _ergoclip_basket_geom() -> dict:
    """METTLER TOLEDO ErgoClip basket small 11106747 as numbers (m, rad).  Frame: origin = the pan centre on the pan's top, z up,
    -y toward the balance's front.  Maker data: plan size 32 x 32 mm.  Everything else is a PHOTO READING (labelled in the catalog entry)."""
    W = 0.032            # maker: 32 x 32 mm (XPR reference manual p.144; Fisher listing 'length / width 3.2 cm'), taken as the outer plan size
    t = 0.0005           # sheet thickness (not published; reading)
    H = 0.056            # height to the corner tips: photo reading 1.5-2.0 x the width (48-64 mm), middle used
    dv = 0.0075          # depth of the V cut in each wall's top edge (reading 6.5-8 mm), over the wall's whole width
    zf = 0.001           # top of the basket's bottom (drawn as a 1 mm plate)
    xb, yb = -0.015, 0.0  # the basket's centre on the pan (where it is clipped on along the pan: a setting; the pan is 78 mm wide)
    r, Lt = 0.0049968, 0.178   # Wilmad 513-7PP-7 (catalog): O 9.9936 x 178 mm, round bottom
    b = W / 2 - t        # inner half width
    # rest pose of the tube: its round bottom on the basket's bottom against the -x wall, its side in the V cut of the +x wall's top edge
    # (+x = the side of the pan the robot stands on: the tube's mouth is then the nearer end - a pipette held over it is within the arm's
    # reach, n100_p4 - and the basket stands 15 mm to the far side so that the leaning tube's top stays inside the chamber)
    C0 = (xb - b + r, yb, zf + r)                       # centre of the bottom's sphere
    E0 = (xb + b, yb, H - dv)                           # the V's vertex on the +x wall's inner face
    ne = math.hypot(b, dv)
    e = (0.0, b / ne, dv / ne)                          # along one flank of the V

    def gap(th):
        a = (math.sin(th), 0.0, math.cos(th))
        c = (a[1] * e[2] - a[2] * e[1], a[2] * e[0] - a[0] * e[2], a[0] * e[1] - a[1] * e[0])
        d = [E0[i] - C0[i] for i in range(3)]
        return abs(sum(d[i] * c[i] for i in range(3))) / math.sqrt(sum(x * x for x in c)) - r

    lo, hi = 0.0, math.radians(60.0)                    # gap(lo) > 0 (upright: clear of the far wall), gap(hi) < 0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if gap(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    th = 0.5 * (lo + hi)
    a = (math.sin(th), 0.0, math.cos(th))
    O = tuple(C0[i] - r * a[i] for i in range(3))       # the tube's origin (its bottom's lowest point when upright) at rest
    top = tuple(O[i] + Lt * a[i] for i in range(3))
    return {"W": W, "t": t, "H": H, "dv": dv, "zf": zf, "xb": xb, "yb": yb, "b": b, "r": r, "Lt": Lt, "lean": th, "origin": O, "top": top,
            "axis": a}


def ergoclip_basket_small() -> LabwareAsset:
    """METTLER TOLEDO ErgoClip basket small 11106747: a square sheet-metal lattice basket clipped on the balance's grid pan; a test tube
    stands in it leaning - bottom at the foot of one wall, side in the V cut of the opposite wall's top edge (the maker's installation
    sheet shows a test tube resting this way).  Maker: 32 x 32 mm; the rest is a labelled photo reading."""
    G = _ergoclip_basket_geom()
    W, t, H, dv, zf, xb, yb, b = G["W"], G["t"], G["H"], G["dv"], G["zf"], G["xb"], G["yb"], G["b"]
    a = LabwareAsset("mt_ergoclip_basket_small_11106747", "labware.mt_ergoclip_basket_small_11106747",
                     "METTLER TOLEDO ErgoClip 小网篮（11106747，32 × 32 mm，分析天平秤盘上放试管 / 离心管 / 小塑料管）",
                     "METTLER TOLEDO ErgoClip basket small 11106747 (32 x 32 mm; tare container holder for test, centrifuge or small plastic tubes on an analytical balance pan)",
                     "racks", "labware.holder.balance_tube", "passive",
                     sources=_src("mt_ergoclip_basket_small", "ergoclip_basket_reading", "robot_access"),
                     description_zh="夹在分析天平格栅秤盘上的方形薄板网篮（厂家：32 × 32 mm；其余尺寸为照片读数）。试管斜靠在篮里："
                                    "管底抵在一侧篮壁脚下，管身靠在对面篮壁上沿的 V 形缺口里（厂家安装说明书的照片即如此）。")
    tc = 0.002          # collision walls: the sheet's inner face kept, thickened outward (a 0.5 mm plate does not stop a falling tube in the simulation)
    al = math.atan2(dv, b)
    Ls = math.hypot(b, dv)
    hb = 0.004
    col = [_box(W + 2 * (tc - t), W + 2 * (tc - t), zf, xb, yb, zf / 2)]
    vis_w, vis_f = [], [_box(W, W, zf, xb, yb, zf / 2)]
    for sx in (-1, 1):   # the two walls across x, the two across y: body up to the V's vertex, two flanks up to the corner tips
        col.append(_box(tc, W + 2 * (tc - t), H - dv, xb + sx * (b + tc / 2), yb, (H - dv) / 2))
        col.append(_box(W + 2 * (tc - t), tc, H - dv, xb, yb + sx * (b + tc / 2), (H - dv) / 2))
        for sy in (-1, 1):
            # flank: its top face runs from the vertex (0, H - dv) to the corner tip (sy * b, H) in the wall's plane
            cy, cz = sy * (b / 2 + hb / 2 * math.sin(al)), H - dv / 2 - hb / 2 * math.cos(al)
            col.append(Prim("box", [tc, Ls, hb], [xb + sx * (b + tc / 2), yb + cy, cz], [sy * al, 0.0, 0.0]))
            col.append(Prim("box", [Ls, tc, hb], [xb + cy, yb + sx * (b + tc / 2), cz], [0.0, -sy * al, 0.0]))
            vis_w.append(Prim("box", [t, Ls, 0.0012], [xb + sx * (b + t / 2), yb + sy * b / 2 + 0.0006 * math.sin(al) * sy, H - dv / 2 - 0.0006 * math.cos(al)], [sy * al, 0.0, 0.0]))
            vis_w.append(Prim("box", [Ls, t, 0.0012], [xb + sy * b / 2 + 0.0006 * math.sin(al) * sy, yb + sx * (b + t / 2), H - dv / 2 - 0.0006 * math.cos(al)], [0.0, -sy * al, 0.0]))
        # the lattice (visual only): 5 uprights and 8 rails per wall
        for k in range(5):
            u = (k - 2) * (W - 0.0012) / 4
            hu = H - dv + dv * abs(u) / (W / 2)
            vis_w.append(_box(t, 0.0012, hu, xb + sx * (b + t / 2), yb + u, hu / 2))
            vis_w.append(_box(0.0012, t, hu, xb + u, yb + sx * (b + t / 2), hu / 2))
        for k in range(8):
            z = 0.0006 + k * (H - dv - 0.0012) / 7
            vis_w.append(_box(t, W, 0.0012, xb + sx * (b + t / 2), yb, z))
            vis_w.append(_box(W, t, 0.0012, xb, yb + sx * (b + t / 2), z))
    m = 0.02835         # 1.00 oz: a reseller's listing weight (CenMed); the maker publishes no mass
    a.add(Link("body", "ErgoClip 小网篮", "在秤盘上托住斜靠的试管", "不锈钢薄板网格（照片读数）",
               visual=[(_mesh(vis_w), (0.80, 0.81, 0.83, 1.0), {"name": "lattice"}), (_mesh(vis_f), (0.78, 0.79, 0.81, 1.0), {"name": "bottom"})],
               collision=col, mass_kg=m, mass_evidence="assumption",
               mass_note_zh="经销商页面重量 1.00 oz（CenMed，可能含包装）；厂家不公布质量",
               material="stainless", geometry_evidence="assumption",
               geometry_note_zh="厂家：32 × 32 mm；高度、V 形缺口、板厚为照片读数（见 sources.ergoclip_basket_reading）；网孔只画在外观上，碰撞体为实心薄壁（内表面不变、向外加厚到 2 mm）"))
    th = G["lean"]
    O = [round(c, 5) for c in G["origin"]]
    q = [0.0, round(math.sin(th / 2), 6), 0.0, round(math.cos(th / 2), 6)]   # about +y: the tube's top toward +x
    a.ports.append({"name": "tube", "part": "body", "kind": "balance_holder", "position_m": O, "insert_axis": [0.0, 0.0, -1.0],
                    "capture_m": 0.004, "radius_m": b, "moves_with": "body", "headroom_m": None, "robot_use": True, "fits": ["nmr_tube_10mm"],
                    "item_rot_xyzw": q,
                    "note": "the Wilmad 513-7PP-7 tube (O 9.99 x 178 mm, round bottom) at rest: its bottom on the basket's bottom against the -x wall, "
                            f"its side in the V cut of the +x wall's top edge, leaning {math.degrees(th):.1f} deg toward +x (by geometry); its top is then "
                            f"{G['top'][2] * 1000:.0f} mm over the pan, {(G['top'][0]) * 1000:+.0f} mm from the pan centre; it goes in / out from above "
                            "(the XPR's top door)"})
    a.labware = {"type_id": a.asset_type_id, "family": "balance_holder", "labware_class": "ergoclip_basket", "fits": ["balance_pan"],
                 "holds": ["labware.wilmad_513_7pp_7_nmr_tube_10mm"],
                 "maker": "METTLER TOLEDO", "model": "ErgoClip basket small (tare container holder for test, centrifuge or small plastic tubes; 32 x 32 mm)",
                 "catalogue_no": "11106747",
                 "requires": "SmartGrid (grid) weighing pan 30460285, 78 x 73 mm (the reference manual lists this ErgoClip under 'ErgoClips compatible with "
                             "SmartGrid weighing pan'; the installation sheet clips it between the grid pan's bars).  The scene's XPR204E carries its "
                             "standard SmartPan: the clip tabs are not modelled, the basket is fixed on the pan",
                 "dimension_evidence": "maker: 32 x 32 mm; all other dimensions photo readings (labelled assumptions)",
                 "photo_reading": {
                     "label": "maker gives 32 x 32 mm only; the rest is read off two maker pictures",
                     "pictures": "(1) XPR Essential analytical reference manual, 10.1 'Accessories and consumables', p.144 (local file, not distributed); "
                                 "(2) METTLER TOLEDO installation instructions 'Weighing kit' 11106707, document 11780612A (09/2014), p.1: 'Attachment for "
                                 "test tubes' (a test tube leaning in the basket on the grid pan) and 'Attachment for small plastic tubes (side opening)'",
                     "scale_reference": "the basket's plan size 32 x 32 mm (maker), taken as the outer size",
                     "read": {"height_over_width": "1.5-2.0 (48-64 mm)", "v_cut_depth_mm": "6.5-8", "walls": "sheet lattice of square openings, each wall's "
                              "top edge cut to a V over its whole width (tips at the corners)", "tube_in_picture": "leans, bottom at one wall's foot, side in "
                              "the opposite wall's V"},
                     "model_m": {"plan": W, "height": H, "v_cut_depth": dv, "sheet": t, "bottom_plate": zf, "centre_on_pan_x": xb},
                     "not_readable": "sheet thickness (0.5 mm used), whether the bottom is closed (a 1 mm plate here), the clip tabs' shape, the side "
                                     "opening at the foot of one wall for small plastic tubes (drawn closed), material, mass, where along the grid the "
                                     "basket is clipped (15 mm from the pan centre toward -x here: the leaning tube's top then stays inside the 160 mm chamber)"},
                 "rest_lean_deg": round(math.degrees(th), 2), "rest_lean_toward": [1.0, 0.0],
                 "rest_top_m": [round(c, 5) for c in G["top"]],
                 "frames": {"basket_bottom": frame([xb, yb, zf], "base_link", rot=[0, 0, 0, 1], note_zh="网篮底面中心"),
                            "tube_seat": frame(O, "base_link", rot=q,
                                               note_zh=f"Wilmad 10 mm 核磁管静置时的原点（管底）与姿态：向 +x 斜靠 {math.degrees(th):.1f}°（几何计算）")},
                 "empty_mass_kg": m, "franka_grasp_ok": False, "stands_upright": True,
                 "outer": {"size_m": [W, W, H]}, "interior": None, "nominal_capacity_m3": None, "brim_capacity_m3": None,
                 "storage_note_zh": "夹在 XPR204E 秤盘上（防风罩内），随天平一起去皮"}
    a.limitations_zh = ["厂家只给出料号、用途与 32 × 32 mm；高度、V 形缺口、板厚、质量均为照片读数或经销商数据（已标注）。",
                        "厂家手册把该 ErgoClip 列在“适配 SmartGrid 格栅秤盘”下；场景中的 XPR204E 用标准 SmartPan，卡爪未建模，网篮固定在秤盘上。",
                        "一侧篮壁脚下供小塑料管用的侧开口未建（画成封闭）；网孔只在外观上，碰撞体为实心薄壁。",
                        "静置姿态按 Wilmad 513-7PP-7（O 9.99 × 178 mm）计算；其他管径 / 管长的倾角不同，未列。"]
    return a


BUILDERS = {
    "sigmaaldrich_sureseal_100ml_271004": sureseal_100ml,
    "mt_ergoclip_syringe_30460859": ergoclip_syringe,
    "mt_ergoclip_basket_small_11106747": ergoclip_basket_small,
    "syringe_post_clamp_2f140": syringe_post_clamp,
    "syringe_post_clamp_2f140_low": syringe_post_clamp_low,
    "bochem_microspatula_3343": microspatula_3343,
    "bbraun_sterican_0p90x70_4665791b": sterican_070,
    "bbraun_sterican_0p80x120_4665643": sterican_120,
    "bbraun_medibox_0p8l_6314344": medibox_08,
    "nalgene_unwire_rack_20mm_5970_0020": unwire_20mm,
    "ika_stand_clamp_h16v_r350": ika_stand_clamp,
    "robotiq_2f140_vjaw_clamp_low": clamp_2f140_low,
    "robotiq_2f140_vjaw_clamp": clamp_2f140,
    "ika_graphite_electrode_box_0040002858": ika_graphite_box,
    "velp_dk6_sample_rack_a00000395": dk6_rack,
    "velp_nfree_weighing_boat_cm0486000": nfree_boat,
    "nalgene_unwire_rack_13mm_5970_0013": unwire_13mm,
    "belart_nmr_rack_5mm_f18854_0005": belart_nmr_5mm,
    "wheaton_slide_rack_900204": wheaton_slide_rack,
    "chemglass_tlc_rack_cg1185_10": chemglass_tlc_rack,
    "pine_ref_storage_akrefhut2": pine_ref_storage,
}

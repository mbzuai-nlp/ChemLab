"""Sources for the labware and storage-furniture assets (assets/labware/).

Every entry: kind (contract source kind), reference (URL / document), locator (page, table row, catalogue number), note
(which values were taken), licence.  Vendor pages behind bot protection (dwk.com, sigmaaldrich, fishersci, analytics-shop ...)
returned HTTP 403 to direct download on 2026-10-22; for those the values were read from the vendor / distributor listing as
indexed by a web search on that date, and the note says so.  Dimensions are facts; no manual or catalogue text is copied.
"""

ACCESS = "accessed 2026-10-22"

SOURCES = {
    # ---------------------------------------------------------------- bottles, jars, vials, tubes
    "duran_gl45_clear": {
        "kind": "manufacturer",
        "reference": "DWK Life Sciences, DURAN Original GL 45 laboratory bottle, clear (e.g. https://www.dwk.com/na/duran-original-gl-45-laboratory-bottle-clear-with-screw-cap-and-pouring-ring-pp-blue-1000-ml-218015455); dimension table also listed by Parkes Scientific (https://parkesscientific.com/p/duran-21801-original-laboratory-bottles-with-high-temperature-closures-red)",
        "locator": "cat. 21801 24 5x (100 mL), 21801 36 5x (250 mL), 21801 44 5x (500 mL), 21801 54 5x (1000 mL), with screw cap + pouring ring PP blue; table columns capacity / thread / OD / height",
        "note": "OD x height with cap and pouring ring: 100 mL 56 x 105 mm, 250 mL 70 x 143 mm, 500 mL 86 x 181 mm, 1000 mL 101 x 230 mm; the bottle-only versions are 5 mm lower (100/138/176/225 mm). Read from the vendor/distributor tables via web search, " + ACCESS + " (dwk.com 403 to direct download).",
        "licence": "facts (catalogue dimensions)"},
    "duran_gl45_amber": {
        "kind": "manufacturer",
        "reference": "DWK Life Sciences, DURAN GL 45 laboratory bottle, amber (e.g. Sigma-Aldrich DWK218062405, https://www.sigmaaldrich.com/US/en/product/sigma/dwk218062405)",
        "locator": "cat. 21806 xx (amber series, same capacities as 21801)",
        "note": "Amber series uses the same bottle geometry as the clear Original series (same capacity / thread / OD / height columns); colour from the amber glass. " + ACCESS + ".",
        "licence": "facts"},
    "gl45_thread": {
        "kind": "publication",
        "reference": "DIN 168-1 (knuckle threads for glass containers); GL 45 values as quoted from 'Guide to World Screw Threads' in https://www.practicalmachinist.com/forum/threads/gl-45-threads.264357/",
        "locator": "GL 45: neck major diameter 45.00 mm, pitch 4 mm, thread depth 1.36 mm",
        "note": "DIN 168-1 is paywalled; the secondary quotation is used for the neck major diameter (45 mm) and pitch (4 mm). " + ACCESS + ".",
        "licence": "facts"},
    "duran_gl45_cap": {
        "kind": "manufacturer",
        "reference": "DWK DURAN screw cap PP blue GL 45 (type K, DWK 293032803), distributor listing https://www.labfriend.com.au/dwk-duran-screw-caps-pp-blue-gl45-k",
        "locator": "dimensions (O x H) 58 x 27 mm",
        "note": "Blue PP GL 45 screw cap: 58 mm outside diameter, 27 mm high. " + ACCESS + ".",
        "licence": "facts"},
    "duran_gl45_open_top_cap": {
        "kind": "manufacturer",
        "reference": "DWK Life Sciences, DURAN GL 45 Open Topped Screw Cap, with central aperture, PBT, red, art. no. 292271007 (29 227 10 07) "
                     "(https://www.dwk.com/duran-gl-45-open-topped-screw-cap-with-central-aperture-pbt-red-292271007; distributor listing "
                     "https://www.analytics-shop.com/gb/du292271007 'Screw cap, DIN-thread GL 45 red, centric bore dia. 34 mm')",
        "locator": "GL 45 thread; diameter 54 mm, height 28 mm, bore (aperture) 34 mm; glass-fibre-reinforced PBT, red; 'open topped cap with "
                   "central aperture suitable for use with bromobutyl stoppers, silicone piercing septa or glassware connections'",
        "note": "Read from the search-engine excerpts of the maker's page and the distributor listing, accessed 2026-11-20 (new-502 a1).",
        "licence": "facts (catalogue dimensions)"},
    "duran_gl45_septum": {
        "kind": "manufacturer",
        "reference": "DWK Life Sciences, DURAN PTFE-coated GL 45 silicone septum seal for piercing (platinum-cured VMQ), art. no. 292483005 "
                     "(distributor listings https://www.fishersci.com/shop/products/duran-ptfe-coated-silicone-septum-seal-platinum-cured-"
                     "silicone-septum-piercing-use-open-topped-screw-cap/09841312, https://www.msesupplies.com/en-gb/products/duran-ptfe-coated-"
                     "silicone-septum-seal-platinum-cured-silicone-gl-45, https://analytics-shop.com/gb/du292483005)",
        "locator": "table row '292483005 | GL 45 | 43 | 3': diameter 43 mm, thickness 3 mm; -50 ... +180 C; 'a liquid tight seal is provided when "
                   "used in combination with the red PBT GL 45 open topped screw cap'; 'soft silicone rubber for easy needle penetration and "
                   "resealability'; the silicone is faced with PTFE against chemical attack",
        "note": "Read from the search-engine excerpts of the distributor listings, accessed 2026-11-20 (new-502 a1).",
        "licence": "facts (catalogue dimensions)"},
    "gl45_septum_cap_assumption": {
        "kind": "assumption",
        "reference": "how the open-topped cap sits on the 100 mL bottle with the septum under it (no drawing published)",
        "locator": "the septum (3 mm) lies on the bottle's lip (100 mm) under the cap's top flange (3 mm, as the blue cap's top is modelled): cap "
                   "top 106 mm over the base, cap skirt from 78 mm (28 mm high); the 34 mm aperture is closed by the septum; PBT GF30 density "
                   "1520 kg/m3 (typical data-sheet value) for the cap's mass",
        "note": "Only the capped height (106 mm instead of 105 mm), the cap's mass and the height at which a needle meets the septum depend on it.",
        "licence": "n/a"},
    "iso3585": {
        "kind": "publication",
        "reference": "ISO 3585:1998 Borosilicate glass 3.3 - Properties (DURAN is borosilicate glass 3.3)",
        "locator": "Table 1: density 2.23 g/cm3",
        "note": "Density of borosilicate glass 3.3 = 2230 kg/m3, used to compute empty glass masses from the modelled wall volume.",
        "licence": "facts"},
    "winchester_25l": {
        "kind": "manufacturer",
        "reference": "Philip Harris / Findel 'Winchester Bottle - Amber Glass - 2.5L', product FE00001092 (https://www.philipharris.co.uk/product/fe00001092)",
        "locator": "product dimensions: 297 mm height x 132.9 mm width",
        "note": "2.5 L amber glass Winchester solvent bottle; listing gives height 297 mm and width (= body diameter) 132.9 mm; narrow screw mouth with black plastic lined cap. " + ACCESS + ".",
        "licence": "facts"},
    "nalgene_wm_250": {
        "kind": "manufacturer",
        "reference": "Thermo Scientific Nalgene wide-mouth HDPE packaging bottle 250 mL, cat. 312189-0008 (listing https://www.calpaclab.com/nalgene-312189-0008-8-ounce-250ml-wide-mouth-hdpe-bottles-nalgene/ng-312189-0008)",
        "locator": "OD 61 mm, height 131 mm, neck ID 33 mm, closure 43-415",
        "note": "Wide-mouth HDPE bottle with PP screw closure used as a powder jar. " + ACCESS + ".",
        "licence": "facts"},
    "nalgene_wm_1000": {
        "kind": "manufacturer",
        "reference": "Thermo Scientific Nalgene wide-mouth HDPE packaging bottle 1000 mL, cat. 312189-0032 (https://www.thermofisher.com/order/catalog/product/312189-0032)",
        "locator": "diameter 91 mm, height 199 mm, closure 63 mm",
        "note": "Wide-mouth HDPE 1 L bottle with 63 mm PP closure used as a large powder jar. " + ACCESS + ".",
        "licence": "facts"},
    "nalgene_nm_500": {
        "kind": "manufacturer",
        "reference": "Thermo Scientific Nalgene narrow-mouth HDPE lab quality bottle with closure 500 mL, cat. 2002-0016 (https://www.thermofisher.com/order/catalog/product/2002-0016)",
        "locator": "diameter 73 mm, height 170 mm, inner neck 21 mm, 28 mm closure (PP)",
        "note": "Narrow-mouth HDPE reagent bottle. " + ACCESS + ".",
        "licence": "facts"},
    "nalgene_nm_1000": {
        "kind": "manufacturer",
        "reference": "Thermo Scientific Nalgene narrow-mouth natural HDPE packaging bottle with closure 1000 mL, cat. 312089-0032 (https://www.thermofisher.com/order/catalog/product/mx/en/312089-0032)",
        "locator": "diameter 92 mm, height 217 mm, inner neck 27 mm, 38-430 closure",
        "note": "Narrow-mouth HDPE 1 L reagent bottle. " + ACCESS + ".",
        "licence": "facts"},
    "nalgene_wm_500": {
        "kind": "manufacturer",
        "reference": "Thermo Scientific Nalgene wide-mouth HDPE packaging bottle 500 mL, cat. 312189-0016 (https://www.thermofisher.com/order/catalog/product/312189-0016); economy version 2189-0016",
        "locator": "diameter 73 mm, height 168 mm, inner neck 44 mm, 53-415 closure",
        "note": "Wide-mouth HDPE jar for ~500 g of a solid reagent. " + ACCESS + ".",
        "licence": "facts"},
    "rama_10l_cylinder": {
        "kind": "manufacturer",
        "reference": "PWENT / Rama Cylinders steel gas cylinder 10 L, 200 bar, ISO 9809-1 (https://pwent.eu/en/product_tag/10-liter/)",
        "locator": "10 L / 200 bar / 140 mm diameter / 850 mm length / 14.9 kg",
        "note": "Small lab gas cylinder. " + ACCESS + ".",
        "licence": "facts"},
    "agilent_5182_0715": {
        "kind": "manufacturer",
        "reference": "Agilent 5182-0715 screw top vial, 2 mL, clear (https://www.agilent.com/store/en/Prod-5182-0715/5182-0715)",
        "locator": "vial size 12 x 32 mm, 12 mm cap (9 mm thread)",
        "note": "Standard 2 mL autosampler screw vial. " + ACCESS + ".",
        "licence": "facts"},
    "agilent_5188_2753": {
        "kind": "manufacturer",
        "reference": "Agilent 5188-2753 headspace vial, screw top, 20 mL (https://www.agilent.com/store/es_ES/Prod-5188-2753/5188-2753); also Crawford Scientific listing",
        "locator": "vial size 22.75 x 75 mm, 18 mm screw cap, round bottom",
        "note": "20 mL screw-top headspace vial (fits the HS 8697 headspace sampler). " + ACCESS + ".",
        "licence": "facts"},
    "falcon_352096": {
        "kind": "manufacturer",
        "reference": "Corning Falcon 352096 15 mL PP conical centrifuge tube (Corning page for the racked version 352097: https://ecatalog.corning.com/life-sciences/b2b/SE/en/p/352097)",
        "locator": "approx. 17 mm O.D. x 120 mm length",
        "note": "15 mL conical tube with PE flat-top screw cap. " + ACCESS + ".",
        "licence": "facts"},
    "falcon_352070": {
        "kind": "manufacturer",
        "reference": "Corning Falcon 352070 50 mL PP conical centrifuge tube (listing https://www.capitolscientific.com/Falcon-a-Corning-Brand-352070-Falcon-a-Corning-Brand-352070-High-Clarity-50mL-Polypropylene-Co)",
        "locator": "approx. 30 mm O.D. x 115 mm length",
        "note": "50 mL conical tube with screw cap. " + ACCESS + ".",
        "licence": "facts"},
    "eppendorf_safelock_15": {
        "kind": "manufacturer",
        "reference": "Eppendorf Tubes Snap Cap - Technical Data Sheet (document 0012 595 671-00/2026-03), https://www.eppendorf.com/product-media/doc/en/17238493/Consumables_Technical-data_Eppendorf-Tubes-snap-caps.pdf",
        "locator": "p. 6 'Safe-Lock Tubes 1.5 mL' drawing: length 38.9 mm (37.8 inner), OD 10.8 mm (top 20 mm), cone OD 10.7 -> tip, rim 2 mm, lid span 37.2 mm, closed approx. 41 mm high / 20 mm wide, lid opens to 90 deg (approx. 59 mm high)",
        "note": "Safe-Lock 1.5 mL tube (cat. 0030120086, PP); values read from the data-sheet drawing.",
        "licence": "facts (drawing dimensions only; no figure copied)"},
    "pp_hdpe_density": {
        "kind": "assumption",
        "reference": "typical resin densities: PP 900 kg/m3, HDPE 950 kg/m3, PS 1050 kg/m3, PE 950 kg/m3",
        "locator": "engineering value",
        "note": "Used only to compute the mass of plastic parts from their modelled volume; the grade-to-grade spread is about +/-2 %.",
        "licence": "n/a"},
    "wall_assumption": {
        "kind": "assumption",
        "reference": "wall and bottom thicknesses of containers / caps",
        "locator": "engineering value",
        "note": "Manufacturers do not publish wall thicknesses; glass bottles 2.5 mm wall / 4 mm bottom, plastic tubes 0.8-1.0 mm, caps 2-3 mm, chosen from typical pressed-glass and moulded-PP practice. They set the empty mass and the interior volume (the computed brim volume is checked against the nominal capacity).",
        "licence": "n/a"},
    "neck_profile_estimate": {
        "kind": "photo",
        "reference": "product photographs of the same catalogue items (vendor pages)",
        "locator": "shoulder / neck / collar proportions",
        "note": "Shoulder height, collar and thread-zone heights are estimated from product photos and scaled to the documented OD / height; the documented values (OD, height, thread) are kept exactly.",
        "licence": "n/a"},
    "closure_turns": {
        "kind": "assumption",
        "reference": "screw-cap release angle",
        "locator": "engineering value",
        "note": "Turns until a screw cap is free: GL 45 1.25 turns (pitch 4 mm, ~5 mm engagement), SPI 400-type finishes 1 turn, 415-type 2 turns, vial and tube caps 1-1.5 turns. No manufacturer publishes these; the detach rule only needs a threshold.",
        "licence": "n/a"},
    # ---------------------------------------------------------------- SBS / Opentrons
    "ansi_slas_1_2004": {
        "kind": "publication",
        "reference": "ANSI/SLAS 1-2004 Microplates - Footprint Dimensions (and ANSI/SLAS 4-2004 Well Positions)",
        "locator": "outside footprint 127.76 x 85.48 mm; well A1 at 14.38 / 11.24 mm, 9 mm pitch",
        "note": "Microplate footprint used for the plates, tip racks, reservoir and the plate carrier pocket.",
        "licence": "facts"},
    "ot_corning_96_flat": {
        "kind": "code",
        "reference": "Opentrons labware definition corning_96_wellplate_360ul_flat v1 (shared-data/labware/definitions/2/corning_96_wellplate_360ul_flat/1.json, Apache-2.0); local copy references/labware/opentrons/",
        "locator": "dimensions 127.76 x 85.47 x 14.22 mm; wells circular d 6.86 mm, depth 10.67 mm, bottom z 3.55 mm, 360 uL; A1 x 14.38 y 74.24; brandId Corning 3650/3590/...",
        "note": "Corning 96-well flat-bottom plate (e.g. Corning 3590), as used by the default Flex deck in chemlab.",
        "licence": "Apache-2.0 (Opentrons)"},
    "ot_nest_96_deep": {
        "kind": "code",
        "reference": "Opentrons labware definition nest_96_wellplate_2ml_deep v1 (Apache-2.0); local copy references/labware/opentrons/",
        "locator": "127.6 x 85.3 x 41 mm; square wells 8.2 x 8.2 mm, depth 38 mm, bottom z 3 mm, 2000 uL; NEST 503001/503501",
        "note": "NEST 96 deep-well plate 2 mL.",
        "licence": "Apache-2.0 (Opentrons)"},
    "ot_flex_tiprack_50": {
        "kind": "code",
        "reference": "Opentrons labware definition opentrons_flex_96_tiprack_50ul v1 (Apache-2.0); local copy references/labware/opentrons/",
        "locator": "127.75 x 85.75 x 99 mm; tip length 57.9 mm, overlap 10.5 mm; wells d 5.58 mm from z 1.5 mm; gripHeightFromLabwareBottom 23.9 mm, gripForce 16 N",
        "note": "Opentrons Flex 96 tip rack 50 uL (tips included).",
        "licence": "Apache-2.0 (Opentrons)"},
    "ot_flex_tiprack_200": {
        "kind": "code",
        "reference": "Opentrons labware definition opentrons_flex_96_tiprack_200ul v1 (Apache-2.0); local copy references/labware/opentrons/",
        "locator": "127.75 x 85.75 x 99 mm; tip length 58.35 mm; wells d 5.59 mm; grip height 23.9 mm",
        "note": "Opentrons Flex 96 tip rack 200 uL (tips included).",
        "licence": "Apache-2.0 (Opentrons)"},
    "ot_flex_tiprack_1000": {
        "kind": "code",
        "reference": "Opentrons labware definition opentrons_flex_96_tiprack_1000ul v1 (Apache-2.0); local copy references/labware/opentrons/",
        "locator": "127.75 x 85.75 x 99 mm; tip length 95.6 mm; wells d 5.47 mm; grip height 23.9 mm",
        "note": "Opentrons Flex 96 tip rack 1000 uL (tips included).",
        "licence": "Apache-2.0 (Opentrons)"},
    "ot_nest_12_reservoir": {
        "kind": "code",
        "reference": "Opentrons labware definition nest_12_reservoir_15ml v1 (Apache-2.0); local copy references/labware/opentrons/",
        "locator": "127.76 x 85.48 x 31.4 mm; 12 troughs 8.2 x 71.2 mm, depth 26.85 mm, bottom z 4.55 mm, 15 mL; NEST 360102",
        "note": "NEST 12-well reservoir 15 mL, as used by the default Flex deck in chemlab.",
        "licence": "Apache-2.0 (Opentrons)"},
    "thermo_75006449": {
        "kind": "manufacturer",
        "reference": "Thermo Scientific microtitre (microplate) carrier 75006449 with metal handle (listing https://www.djblabcare.co.uk/djb/product/203/Accessories-75006449-Microtitre_carrier_for_4_microtitre_plates)",
        "locator": "carrier for microplates with a carrying handle (centrifuge accessory)",
        "note": "Closest real product found to a handled SBS carrier; no catalogue carrier with a robot handle <= 74 mm was found, so the plate carrier is a design on the ANSI/SLAS footprint (see limitations).",
        "licence": "facts"},
    "plate_ps_mass": {
        "kind": "assumption",
        "reference": "mass of SBS polystyrene / polypropylene labware",
        "locator": "engineering value",
        "note": "Empty masses of plates, tip racks and the reservoir are computed from the modelled solid volume x resin density; no vendor publishes them.",
        "licence": "n/a"},
    # ---------------------------------------------------------------- tools
    "globe_3620": {
        "kind": "manufacturer",
        "reference": "Globe Scientific 3620 antistatic square polystyrene weighing dish (listing https://www.calpaclab.com/weighing-boat-plastic-square-antistatic-41x41x8mm-polystyrene-white-20ml/gsci-3620); same size as Heathrow HS1421A / Sigma Z708542",
        "locator": "41 x 41 x 8 mm, 20 mL, PS, antistatic",
        "note": "Small square weighing boat. " + ACCESS + ".",
        "licence": "facts"},
    "bochem_3340": {
        "kind": "manufacturer",
        "reference": "Bochem 3340 micro spoon spatula, 18/10 stainless steel, 150 mm (Fisher UK listing https://fishersci.co.uk/shop/products/18-10-stainless-steel-micro-spoon-spatulas-6/p-8000566)",
        "locator": "length 150 mm, spoon 9 mm, blade 40 mm (blade width 5 mm)",
        "note": "Double-ended micro spoon spatula for powders. " + ACCESS + ".",
        "licence": "facts"},
    # ---------------------------------------------------------------- gas
    "rama_50l_cylinder": {
        "kind": "manufacturer",
        "reference": "PWENT / Rama Cylinders steel seamless gas cylinder 50 L, 200 bar, ISO 9809-1 (https://pwent.eu/en/products/products/gas-cylinder-products-high-pressure-low-pressure/steel-50-liter-gas-cylinder-seaproof-200-bar-european-producer/); cross-check Unique Group 50 L 229 x 1460 mm",
        "locator": "50 L / 200 bar working pressure / 229 mm diameter / 1500 mm length / 54 kg",
        "note": "Typical European 50 L industrial / lab gas cylinder; the listing does not say whether 54 kg is tare - used as the empty mass. " + ACCESS + ".",
        "licence": "facts"},
    "linde_c200_2": {
        "kind": "manufacturer",
        "reference": "Linde REDLINE C 200/2 two-stage cylinder pressure regulator, data sheet (https://static.prd.echannel.linde.com/wcsstore/DK_REN_Industrial_Gas_Store/pdf/Linde%20REN%20data%20sheet%20REDLINE%20C%20200-2%20v1_tcm575-547262.pdf)",
        "locator": "p.1 article table (e.g. Art. 4461 chrome-plated brass 1-10 bar); p.3 technical data (max primary 230 bar, DIN 477 inlet, 6 mm compression outlet, weight 3.33 kg max.); p.4 drawing approx. 178 x 150 mm",
        "note": "Regulator mounted on the 50 L cylinder.",
        "licence": "facts"},
    # ---------------------------------------------------------------- furniture
    "asecos_q90_195_120": {
        "kind": "manufacturer",
        "reference": "asecos safety storage cabinet Q-CLASSIC-90, model Q90.195.120, product data sheet ID 34192-041 (https://asecos-configurator.com/EN/DE/asecos/download/DAT_EXT_34192041-product-data-sheet_IN.pdf); 3-shelf version listed by LabFriend (https://www.labfriend.com.my/asecos-q-classic-90-safety-storage-cabinet-1200x615x1955mm-3-shelves)",
        "locator": "data sheet p.1: external 1193 x 615 x 1953 mm, internal 1050 x 522 x 1647 mm, 460 kg, 2 wing doors, opening angle 89.5 deg, depth with open doors 1165 mm, interior grid 32 mm, transport base 90 mm, RAL 7016 body / RAL 7035 doors; p.2 drawing (door leaves); listing: 3 height-adjustable shelves (75 kg each) + bottom collecting sump",
        "note": "EN 14470-1 type 90 cabinet for flammable liquids.",
        "licence": "facts"},
    "asecos_sl_196_120": {
        "kind": "manufacturer",
        "reference": "asecos cabinet for acids and alkalis SL-CLASSIC, model SL.196.120.MV, product data sheet ID 30606-005 (https://www.asecos-configurator.com/EN/IT/download/DAT_EXT_30606005-product-data-sheet_IN.pdf); pull-out trays per Fisher Scientific listing 15231035",
        "locator": "p.1: external 1197 x 603 x 1965 mm, internal (per compartment) 485 x 570 x 1869 mm, 215 kg, 2 doors, depth with open doors 1153 mm, two hermetically separated compartments (acids / bases), laboratory white",
        "note": "Non-flammable acids and bases in separate compartments.",
        "licence": "facts"},
    "asecos_cs_195_105": {
        "kind": "manufacturer",
        "reference": "asecos chemical cabinet CS-CLASSIC, model CS.195.105 (Fisher Scientific listing 15995516, https://www.fishersci.pt/shop/products/cabinet-chemicals-cs-classic-right-hinged-14/15995516; dicsa listing CS.195.105)",
        "locator": "external 1055 x 520 x 1950 mm; internal width 996 mm, internal height 1835 mm; lockable; for non-flammable chemicals and toxic substances",
        "note": "Used for the ventilated, lockable toxics cabinet (variant of the corrosive cabinet family). Internal depth not listed: assumed 470 mm (external 520 minus walls). " + ACCESS + ".",
        "licence": "facts"},
    "liebherr_lkv3910": {
        "kind": "manufacturer",
        "reference": "Liebherr laboratory refrigerator LKv 3910 MediLine (Reagecon listing https://www.reagecon.com/zh-cn/liebherr-laboratory-refrigerator-lkv-3910-3-16-c-9698683; Remma https://remma.fr/en/model/laboratory-refrigerator-mediline-lkv-3910)",
        "locator": "external 597 x 615 x 1840 mm, internal 440 x 435 x 1635 mm, 360 L gross, +3...+16 C, 5 height-adjustable shelves (45 kg each), spark-free interior",
        "note": "Lab refrigerator for the 2-8 C store. " + ACCESS + ".",
        "licence": "facts"},
    "duran_desiccator_250": {
        "kind": "manufacturer",
        "reference": "DWK DURAN desiccator with knobbed lid, DN 250, cat. 247816604 = bottom 247706605 + lid 244106608 (https://www.dwk.com/duran-desiccator-with-knobbed-lid; faust.ch article 247816604); porcelain plate DN 250 DU297256609",
        "locator": "DN 250: flange inner 274 mm, flange outer 320 +/- 2 mm, height (complete) 357 mm; knob lid height 122 mm",
        "note": "Glass desiccator for hygroscopic solids and check standards. Plate diameter not listed: 235 mm assumed (fits the DN 250 bottom). " + ACCESS + ".",
        "licence": "facts"},
    "denios_wh230_s2": {
        "kind": "manufacturer",
        "reference": "DENIOS gas cylinder wall bracket in steel, model WH 230-S2, item 115878W (https://denios.co.uk/steel-gas-cylinder-mounting-support-model-wh-230-s2-2-cylinders-115878/Gas Cylinder Handling)",
        "locator": "for 2 cylinders max. O 230 mm, external 560 x 175 x 60 mm, 3 kg, galvanised, securing chain",
        "note": "Four brackets side by side hold the 8 cylinder positions of the default lab. " + ACCESS + ".",
        "licence": "facts"},
    "trippnt_step_shelf": {
        "kind": "manufacturer",
        "reference": "TrippNT bottomless PVC step shelf 24 in, Weber Scientific TNT24W10-8 (https://weberscientific.com/step-shelves-workstation), Avantor 11376-388 / supplier no. 50123 (https://avantorsciences.com/ca/en/product/10053831/step-shelf-pvc-trippnt)",
        "locator": "24 in (610 mm) wide, 10 in (254 mm) high, 9 in (229 mm) deep; 1 in (25 mm) safety lip; chemically resistant PVC; for reagent bottles",
        "note": "Closest real bench step shelf. Our asset adds a matching low front tray so both tiers belong to one asset (the product is a single bottomless step standing on the bench); see limitations. " + ACCESS + ".",
        "licence": "facts"},
    "asecos_g90_205_140": {
        "kind": "manufacturer",
        "reference": "asecos gas cylinder cabinet G-ULTIMATE-90, model G90.205.140 (ID 30641-001-30642), listings Fisher Scientific 15185564 (https://fishersci.dk/shop/products/g-ultimate-90-gas-cylinders-storage-cabinet/15185564) and LabFriend (https://www.labfriend.com.my/asecos-gas-cylinder-cabinet-g-ultimate-90-wd)",
        "locator": "external 1398 x 615 x 2050 mm, internal 1245 x 400 x 1858 mm, 4 x 50 L or 8 x 10 L cylinders, 707.5 kg (another listing 690 kg), EN 14470-2 type G90, two wing doors",
        "note": "Ventilated fire-resistant cabinet for flammable gas cylinders. " + ACCESS + ".",
        "licence": "facts"},
    "liebherr_lguex1500": {
        "kind": "manufacturer",
        "reference": "Liebherr MediLine LGUex 1500 laboratory freezer (listings https://ssllc.com/product/Liebherr-mediline-A135965, https://sydneycommercialkitchens.com.au/catering-equipment/freezers-medical/Liebherr)",
        "locator": "external 600 x 615 x 820 mm, 129 L, 3 drawers + basket, down to -26 C, explosion-protected interior",
        "note": "Under-bench lab freezer for the -20 C store. " + ACCESS + ".",
        "licence": "facts"},
    "metro_super_erecta": {
        "kind": "manufacturer",
        "reference": "Metro Super Erecta chrome wire shelving: shelf 1848NC (48 x 18 in) and posts 74P (74 in); listing https://www.katom.com/index.php/001-1848NC.html",
        "locator": "shelf 48 in L x 18 in W (1219 x 457 mm), post 74 in (1880 mm), 4-shelf unit",
        "note": "Open room reagent rack (out of the fixed arm's reach). " + ACCESS + ".",
        "licence": "facts"},
    "inventory_places": {
        "kind": "code",
        "reference": "Chemistry-Sim chemlab/chemlab/inventory.py PLACES (the default-lab inventory, 2026-10-22)",
        "locator": "place ids and position names (S<shelf>-<nn>, T<tier>-<nn>, P1-<nn>, C<n>)",
        "note": "Slot counts and position names follow the default-lab inventory's storage-place list.",
        "licence": "project"},
    # ---------------------------------------------------------------- Syrris Asia bottles (world-text-3, 2026-11-03: FLLEX feeds in the labelled input bottles)
    "syrris_input_store_manual": {
        "kind": "manufacturer",
        "reference": "Syrris, Asia Pressurized Input Store manual v1.2 (Chemistry-Sim/references/manuals/syrris_asiadiscovery/operating_manual__asia_pressurized_input_store_manual_v1p2.pdf, local copy)",
        "locator": "PDF p.8: 'holds up to 4 x 250ml reagent bottles (included)'; 'The bottles provided are plastic coated and are fitted with septum caps'; p.9-10: regular bottle cap = septum + one threaded fluidic fitting (multiport cap: four); p.10: 'Bottles capacity 4 x 250ml'; p.5: 'Only use bottles supplied with module. These have been pressure tested and coated.'; p.12 (4.2.1): unscrew the cap, pour in, screw the cap on, connect the fluidic line to the cap; p.15: 'Bottle Set for Pressurisation Module, 250ml (4 Input and 2 Output)' 2110717, 100 ml set 2110704",
        "note": "Identity of the Syrris bottles (250 mL, plastic-coated glass, septum cap with the line fitting) and the bottle set with its two output bottles; no bottle drawing or mass is published.",
        "licence": "facts"},
    "syrris_fllex_manual": {
        "kind": "manufacturer",
        "reference": "Syrris, Asia FLLEX manual v1.3 (Chemistry-Sim/references/manuals/syrris_asiafllex/operating_manual__asia_fllex_manual_v1p3.pdf, local copy)",
        "locator": "PDF p.5 (Safety): 'Only use the labelled input bottles supplied with the system. These have been pressure tested and coated.'; p.9 and p.19 (5.1.3): the outputs go to a Product Collector or a product collection / waste collection system; p.16 steps 6a / 7a: each BPR output to the output of the flow system or to waste",
        "note": "Why the FLLEX feeds are Syrris bottles and the outlets drain into open collection vessels.",
        "licence": "facts"},
    "syrris_bottle_geometry_assumption": {
        "kind": "assumption",
        "reference": "Syrris publishes no drawing of the 250 mL input bottle; the manual photographs show a GL 45 laboratory bottle with a plastic coat and a septum cap",
        "locator": "geometry and glass mass of the DURAN GL 45 250 mL bottle (70 x 143 mm with cap); the coat and the septum / fitting of the cap are not modelled",
        "note": "Sizes, grasp frames, interior and empty mass reuse the DURAN GL 45 250 mL asset numbers.",
        "licence": "n/a"},
    "robot_access": {
        "kind": "code",
        "reference": "robot-access constraints of the Franka arm set-up for the storage tasks, 2026-10-22",
        "locator": "Franka gripper <= 80 mm open (grasp zones <= 74 mm), hand collision 37 mm above TCP, top-down access, bench-shelf pitch >= 11 cm and >= 25 cm free above bottle tops",
        "note": "Used to place grasp frames and the bench-shelf slot layout.",
        "licence": "project"},
    # ---------------------------------------------------------------- glassware round 2 (2026-10-26): synthesis / work-up labware
    # Vendor pages behind bot protection (sigmaaldrich, fishersci, carlroth, vwr) did not download on 2026-10-26; values marked
    # "search-indexed" were read from the listing text a web search returned that day.  Downloaded vendor PDFs stay on this machine.
    "radleys_c6plus_glassware": {
        "kind": "manufacturer",
        "reference": "Radleys, Carousel 6 Plus glassware and accessories (https://www.radleys.com/range/carousel-6-plus-glassware-and-accessories/)",
        "locator": "section 'Standard Flasks' (B24/29 Rodaviss joint for the detachable reflux tube; 5-250 mL) and range table: RR99070 50ml Reaction Flask, RR99054 100ml Reaction Flask (pack 6); RR99082 PTFE/silicone septa 29 mm for B24/29; RR99918 B24/29 reflux tube",
        "note": "Identity and joint of the Mya 4-compatible Carousel 6 Plus round-bottom flasks; Radleys publishes no flask dimensions. Accessed 2026-10-26.",
        "licence": "facts"},
    "radleys_c6plus_brochure": {
        "kind": "manufacturer",
        "reference": "Radleys Carousel 6 Plus brochure (2015 edition, distributor copy https://labplan.ie/content/uploads/2019/11/Carousel-6-Plus.pdf)",
        "locator": "p.6 'Round Bottom Reaction Flasks': standard flasks have a B24/29 Rodaviss joint; the 5 ml and 10 ml flasks a B14/23 joint; borosilicate glass",
        "note": "Joint size of the 50 / 100 mL standard flasks. Accessed 2026-10-26.",
        "licence": "facts"},
    "mya4_manual_rbf": {
        "kind": "manufacturer",
        "reference": "Radleys Mya 4 Reaction Station Instructions, October 2023 Issue 16 (local copy references/manuals/radleys_mya4/operating_manual__mya4_instructions_issue16.pdf, never published)",
        "locator": "p.56 'Inserts for round bottom flasks': RR40436 (50 ml) / RR40438 (100 ml), RBF inserts only for the Mya 4-compatible Carousel 6 Plus RBFs (p.55 notes); p.59 Rodaviss joint interchangeable with standard 1:10 tapered joints; p.166 compatibility guide: 50 ml Reaction flask RR99070 -> insert RR40436, stirring bar RR98091 16.5 mm; 100 ml Reaction flask RR99054 -> RR40438, bar RR99064 25 mm",
        "note": "Which flasks the Mya 4 takes (page references only).",
        "licence": "facts (page references)"},
    "buchi_multivapor_guide": {
        "kind": "manufacturer",
        "reference": "BUCHI Multivapor Adapter Guide (technical data sheet, 2024; distributor copy https://everlab.com.br/wp-content/uploads/2024/05/Technical-Data-Sheet-Multivapor-Adapter-Guide.pdf)",
        "locator": "p.7 P-6 adapters: 'RDT: Set of 6 round bottom flasks (50 x 110 mm, 50 mL / 30 mL)' order no. RR99070; 'cylindrical reaction flasks (60 x 110 mm, 170 mL / 100 mL)' RR99052",
        "note": "Only published outer size of the Radleys 50 mL Carousel flask: bulb O.D. 50 mm, overall height 110 mm; working volume 30 mL. Accessed 2026-10-26.",
        "licence": "facts"},
    "radleys_cooled_c6_brochure": {
        "kind": "manufacturer",
        "reference": "Radleys Cooled Carousel 6 brochure RR99500 (distributor copy https://wie-tec.de/mediafiles/Sonstiges/Labortechnik/Radleys%20Discovery%20Technologies/CooledCarousel6-RR99500%20Brosch%C3%BCre.pdf)",
        "locator": "p.1 specification: working volumes 100 ml flask 60 ml, 170 ml flask 100 ml, 250 ml flask 150 ml; p.3: RR99054 100ml round bottomed reaction flask",
        "note": "Working volume of the 100 mL flask. Accessed 2026-10-26.",
        "licence": "facts"},
    "duran_rbf_iso1773": {
        "kind": "manufacturer",
        "reference": "DWK DURAN round bottom flask, narrow neck, beaded rim, DIN ISO 1773 (https://www.dwk.com/duran-round-bottom-flask-narrow-neck-with-beaded-rim; distributor tables faust.ch 693, LabFriend)",
        "locator": "cat. 21 721 24 02: 100 mL, O.D. 64 mm, neck 26 mm, height 110 mm; cat. 21 721 17 06: 50 mL, O.D. 51 mm, height 95 mm (search-indexed 2026-10-26)",
        "note": "ISO 1773 bulb size of a 100 mL round-bottom flask; used for the 100 mL Radleys flask because Radleys publishes no size (the documented 50 mL Radleys bulb, 50 mm, is within 1 mm of the ISO 51 mm).",
        "licence": "facts"},
    "iso383_joint": {
        "kind": "publication",
        "reference": "ISO 383:1976 Laboratory glassware - Interchangeable conical ground joints (DIN 12242)",
        "locator": "size 24/29: diameter at the large end 24.0 mm, ground length 29 mm, taper 1:10 (small end 21.1 mm)",
        "note": "Bore of the B24/29 (NS 24/29) socket at the flask mouth.",
        "licence": "facts"},
    "rbf_assumption": {
        "kind": "assumption",
        "reference": "Radleys Carousel flask neck and wall (not published)",
        "locator": "engineering value / product photo (radleys.com range page, Mya 4 manual p.166 thumbnails)",
        "note": "Bulb wall 1.5 mm (50 mL) / 1.6 mm (100 mL); neck O.D. 29 mm over its whole length (= the 29 mm septum Radleys sells for the B24/29 neck, RR99082); socket bore 24.0 -> 21.1 mm over the top 29 mm (ISO 383), neck tube bore 21 mm below; no bead, Rodaviss thread not modelled. 100 mL overall height 110 mm assumed equal to the two documented Carousel flasks (50 mL and 170 mL, both 110 mm high). Mass = modelled glass volume x 2230 kg/m3.",
        "licence": "n/a"},
    "witeg_9302001": {
        "kind": "manufacturer",
        "reference": "witeg Labortechnik, cork laboratory rings, order no. 9 302 001 (https://www.witeg.de/en/cork-laboratory-rings-top-d.-80-mm/9-302-001)",
        "locator": "'Cork laboratory rings, top d. 80 mm, bottom d. 30 mm, for flask round bottom 50 - 250 ml'; sibling 9 302 002: top 110, bottom 60, height 30 mm",
        "note": "Real cork ring for 50-250 mL round-bottom flasks: outer 80 mm, bore 30 mm (witeg's top/bottom = outer/inner, cf. 9 302 002 = Carl Roth H112.1 110/60/30). Accessed 2026-10-26.",
        "licence": "facts"},
    "cork_ring_80_height": {
        "kind": "manufacturer",
        "reference": "Usbeck Laborgeraete cork ring 80 mm (Fisher Scientific UK 10085471, https://www.fishersci.co.uk/shop/products/cork-ring-1/10085471); Sigma-Aldrich Z512370 cork flask support ring I.D. x O.D. 30 mm x 80 mm; Carl Roth ROTILABO H112.1 / H113.1 (agglomerated cork, height 30 mm)",
        "locator": "80 mm O.D. x 30 mm I.D. x 30 mm height (Fisher UK listing, search-indexed 2026-10-26); Carl Roth: material agglomerated cork, all ring sizes 30 mm high",
        "note": "Height of the same 80 / 30 mm ring (witeg does not list it) and the material.",
        "licence": "facts"},
    "cork_assumption": {
        "kind": "assumption",
        "reference": "cork ring bore shape and density",
        "locator": "engineering value",
        "note": "Straight 30 mm bore with square edges (no bevel published); a round-bottom flask rests on the top edge of the bore. Agglomerated cork 250 kg/m3 for the mass.",
        "licence": "n/a"},
    "haldenwanger_catalogue_2014": {
        "kind": "manufacturer",
        "reference": "Haldenwanger Laborporzellan / Laboratory porcelain catalogue 2014 (distributor copy https://www.labworld.at/wp-content/uploads/2014/10/Haldenwanger-Laborporzellan-2014.pdf)",
        "locator": "p.11 'Trichter/Funnels 127 C nach Dr. Buechner', size 1, DIN 12905: nominal 55 mm, height 129 mm, tube length 53 mm, capacity approx. 75 ml, tube down O 16.5 mm, tube top O 19 mm (the filter-disc column prints 50 mm: misprint, see scharlab_127c1); p.4 laboratory porcelain DIN EN 60672-3 type C 110, bulk density 2.4 g/cm3",
        "note": "Maker's dimension table of the 55 mm Buechner funnel.",
        "licence": "facts"},
    "scharlab_127c1": {
        "kind": "manufacturer",
        "reference": "Scharlab, porcelain Buechner funnel HALDENWANGER 011-127C/1 (https://www.scharlab.com/in/en/consumables/filtration/porcelain_buchner_funnels_893/011-127C/1); LabFriend listing 127 C/1 = cat. 9.252 055 (https://www.labfriend.com.sg/haldenwanger-buchner-funnel-porcelain-55mm)",
        "locator": "filter diameter 55 mm, plate diameter 59 mm, capacity 75 ml, DIN 12905; LabFriend: manufacturer P/N 127 C/1, part number 9.252 055",
        "note": "Plate diameter and catalogue number (Carl Roth 1581.1 also lists plate 59 mm, height 110 mm, tube length 50 mm: the maker's 129 / 53 mm are kept). Accessed 2026-10-26.",
        "licence": "facts"},
    "coorstek_60240_plate": {
        "kind": "manufacturer",
        "reference": "Sigma-Aldrich Z247316, Coors Buchner funnel for 55 mm paper (CoorsTek 60240) (https://www.sigmaaldrich.com/US/en/product/aldrich/z247316)",
        "locator": "plate diam. 56 mm, perforated area 42 mm (search-indexed 2026-10-26)",
        "note": "Ratio perforated area / plate (0.75) of a comparable 55 mm porcelain funnel; Haldenwanger does not publish the perforated area.",
        "licence": "facts"},
    "buchner_assumption": {
        "kind": "assumption",
        "reference": "Haldenwanger 127 C/1 body details not published",
        "locator": "engineering value / product photo",
        "note": "Cup O.D. 68 mm (porcelain wall 4.5 mm around the 59 mm plate); plate 5 mm thick with its top 27.5 mm below the rim (75 mL above the plate); underside cone from the 19 mm tube top to the cup between z 53 and 80 mm; tube bore 10 mm; perforated area O 44 mm (0.75 x plate, CoorsTek ratio) with 1.5 mm holes; mass = modelled volume x 2400 kg/m3.",
        "licence": "n/a"},
    "duran_filter_flask_250": {
        "kind": "manufacturer",
        "reference": "DWK DURAN filtering flask with glass hose connection, Erlenmeyer shape, DIN 12476 / ISO 6556, cat. 21 201 36 02 (variant tables https://faust.ch/en/DURAN-Filtering-Flask-with-Glass-Hose-Connection/9051205, https://labmallx.com/shop/duran-filtering-flask-with-glass-hose-connection-erlenmeyer-shape/; Parkes Scientific 21201 table)",
        "locator": "250 ml: O 85 mm, neck O 34 mm, height 155 mm; glass hose connection d 11 mm (side arm for 11 mm bore tubing)",
        "note": "Heavy-wall 250 mL suction flask. Accessed 2026-10-26.",
        "licence": "facts"},
    "guko_dn_2010041": {
        "kind": "manufacturer",
        "reference": "Deutsch & Neumann rubber spacer (GuKo), natural rubber, grey, article 2010041 (Faust product 9052427, https://faustlabscience.de/en/Rubber-Spacers-GuKo-natural-rubber/9052427)",
        "locator": "bottom O 27.5 mm, top O 41 mm, height 27 mm, thickness 4.0 mm, natural rubber 40 Shore A; series 2010011-2010081 (bottom O 12 ... 66 mm)",
        "note": "Conical filter adapter that seals the 127 C/1 funnel in the 34 mm neck of the 250 mL flask. Size 4 chosen: its 27.5 mm foot enters the ~29 mm neck bore and its 19.5 mm bore passes the 16.5-19 mm funnel tube; size 5 (33 mm foot) is wider than the bore, size 3 (15 mm bore) is narrower than the tube. Accessed 2026-10-26.",
        "licence": "facts"},
    "filter_flask_assumption": {
        "kind": "assumption",
        "reference": "filter flask wall, profile and side arm placement (not published)",
        "locator": "engineering value / product photo",
        "note": "Heavy wall 2.5 mm (neck bore 29 mm in the 34 mm neck), base 3.5 mm; Erlenmeyer cone from the 85 mm base to the neck at 118 mm, rim bead O 36 mm; glass olive O 11 mm, 28 mm long, axis 20 mm below the rim on +X; GuKo seated where its cone meets the 29 mm bore (3 mm below the rim); natural rubber 1100 kg/m3.",
        "licence": "n/a"},
    "whatman_grade1_tds": {
        "kind": "manufacturer",
        "reference": "Cytiva Whatman Grade 1 qualitative filter paper technical data sheet (distributor copy, Dutscher part 1001085: https://pdf.dutscher.com/doc/1001085/1001085_FTDDen.pdf)",
        "locator": "nominal basis weight 87 g/m2; nominal thickness 180 um; typical particle retention in liquid 11 um; nominal air flow 13 s/100 ml/in2; typical water flow 57 ml/min; ash 0.06 %; cellulose; sales unit 100",
        "note": "Grade 1 properties (the same for every circle size). Accessed 2026-10-26.",
        "licence": "facts"},
    "whatman_1001055": {
        "kind": "manufacturer",
        "reference": "Cytiva Whatman 1001-055 Grade 1 circles, 55 mm (Sigma-Aldrich WHA1001055; Capitol Scientific 1001-055 listing https://www.capitolscientific.com/Whatman-1001-055-Grade-1-Qualitative-Filter-Paper-Diameter-5-5cm-Pore-Size-11m-Pack-of-100); Fisher Scientific 09-805B (Grade 1 circles incl. 55 mm)",
        "locator": "diameter 5.5 cm, 11 um, pack of 100; Fisher: filtration speed ASTM 40 s, Herzberg 150 s (search-indexed 2026-10-26)",
        "note": "Catalogue number, circle size, pack count and Herzberg flow.",
        "licence": "facts"},
    "azenta_trucool_4l": {
        "kind": "manufacturer",
        "reference": "Azenta Life Sciences TruCool ice pan without lid, rectangle 4 l, BCS-113 (green) / BCS-113B (blue) (https://www.azenta.com/products/trucool-ice-pan-without-lid-rectangle-4l)",
        "locator": "Specifications: outer dimensions (L x W x H) 31.1 x 22.2 x 11.4 cm, inner dimensions 22.2 x 12.7 x 10.2 cm, volume 4 liters; EVA foam; -196 C (LN2) to +93 C",
        "note": "Only rectangular lab ice pan found with published inner dimensions (Corning 432104 'Ice Pan, rectangular, midi, 4 L', EVA, has the same 31.1 x 22.2 x 11.4 cm outer size). Accessed 2026-10-26.",
        "licence": "facts"},
    "evazote_ev50_k": {
        "kind": "manufacturer",
        "reference": "Zotefoams Evazote EV50 (closed-cell crosslinked EVA foam, 50 kg/m3) technical data sheet, distributor copy https://www.foamparts.com/wp-content/uploads/2018/10/ev50.pdf",
        "locator": "thermal conductivity approx. 0.0404 W/(m K); density 50 kg/m3 (search-indexed 2026-10-26; the current Zotefoams PIS A037 2026 lists density 50 kg/m3 but no conductivity)",
        "note": "Conductivity of a closed-cell EVA foam of the class the ice pan is moulded from (Azenta does not publish the pan's foam grade).",
        "licence": "facts"},
    "ice_pan_assumption": {
        "kind": "assumption",
        "reference": "ice pan cavity shape, foam density and vessel positions",
        "locator": "engineering value",
        "note": "Cavity modelled as a straight-walled box of the documented inner size (2.88 L; the 4 L label is kept separately); walls 44.5 / 47.5 mm and floor 12 mm follow from outer minus inner size; foam 50 kg/m3 (EV50 class) for the mass; stand positions laid out on the 222 x 127 mm floor.",
        "licence": "n/a"},
    "duran_watch_glass": {
        "kind": "manufacturer",
        "reference": "DWK DURAN watch glass dish, fused rim, DIN 12341 (size table https://labmallx.com/shop/duran-watch-glass-dish-fused-rim/; Dutscher 080490 https://www.dutscher.com/article/080490?language=en; Sigma-Aldrich Z231592)",
        "locator": "cat. 21 321 34 04: d = 60 mm (series 40, 50, 60, 80, 100, 125, 150, 200, 250 mm); Dutscher: DIN 12341, fused edge, sales unit 10, gross weight 0.14 kg, gross 65 x 65 x 35 mm",
        "note": "60 mm is the largest DURAN watch glass <= 74 mm (the next size is 80 mm). Accessed 2026-10-26.",
        "licence": "facts"},
    "din12341_curvature": {
        "kind": "manufacturer",
        "reference": "laborshop24, watch glass dish 'nach DIN 12341' size table (https://www.laborshop24.de/de/Quarzglas-Uhrschale--Rand-verschmolzen--nach-DIN-12341.html)",
        "locator": "radius of curvature 58 mm for 40-60 mm diameters (65 mm for 70, 74 mm for 80 mm); wall approx. 1-1.5 mm (40-60 mm)",
        "note": "DIN 12341 geometry used for the DURAN 60 mm dish: sagitta = 58 - sqrt(58^2 - 30^2) = 8.36 mm.",
        "licence": "facts"},
    "watch_glass_assumption": {
        "kind": "assumption",
        "reference": "watch glass wall thickness",
        "locator": "engineering value",
        "note": "Wall 1.25 mm (middle of the DIN 12341 table's 1-1.5 mm); mass = modelled glass volume x 2230 kg/m3 (about 7.7 g, below the 14 g per piece implied by Dutscher's 0.14 kg gross per 10 incl. packaging).",
        "licence": "n/a"},
}


def pick(*ids: str) -> dict:
    return {i: SOURCES[i] for i in ids}

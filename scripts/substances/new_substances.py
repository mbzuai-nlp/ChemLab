"""Substances the default-lab inventory needs that were not in substances.json (chemlab default-lab inventory,
2026-10-22).  Pure substances get PubChem-sourced molar mass / formula / density / phase (fetched by fetch_pubchem_safety.py --new
into references/substance_safety_raw/<id>/); mixtures (latex, bead standards, ladders, buffer concentrates) have no molar mass and
are marked kind = "mixture" with their composition from the product description.
"""

NEW_PURE = {
    # id: (CAS, name_zh, phase at 20-25 C, fid_visible, note)
    "argon": ("7440-37-1", "氩气", "gas", False, "carrier / purge gas (cylinder)"),
    "helium": ("7440-59-7", "氦气", "gas", False, "GC carrier gas (cylinder)"),
    "silicon": ("7440-21-3", "硅", "solid", False, "XRD line-position standard (NIST SRM 640-series powder)"),
    "aluminium_oxide": ("1344-28-1", "氧化铝（刚玉）", "solid", False, "XRD intensity standard (NIST SRM 676-series corundum)"),
    "indium": ("7440-74-6", "铟", "solid", False, "DSC temperature / enthalpy calibration metal"),
    "potassium_hydrogen_phthalate": ("877-24-7", "邻苯二甲酸氢钾", "solid", False, "primary acidimetric standard; pH 4.01 buffer"),
    "sodium_dihydrogen_phosphate": ("7558-80-7", "磷酸二氢钠", "solid", False, "phosphate buffer component (pH 7.00 buffers)"),
    # 2026-10-23: the pH 6.86 primary standard of DIN 19266 / NIST is KH2PO4 0.025 mol/kg + Na2HPO4 0.025 mol/kg
    "potassium_dihydrogen_phosphate": ("7778-77-0", "磷酸二氢钾", "solid", False,
                                       "pH 6.86 phosphate standard buffer component (DIN 19266 / NIST: 0.025 mol/kg with Na2HPO4)"),
    "disodium_hydrogen_phosphate": ("7558-79-4", "磷酸氢二钠", "solid", False,
                                    "pH 6.86 phosphate standard buffer component (DIN 19266 / NIST: 0.025 mol/kg with KH2PO4)"),
    "sodium_tetraborate_decahydrate": ("1303-96-4", "十水合四硼酸钠（硼砂）", "solid", False, "pH 9.18 buffer"),
    "lithium_chloride": ("7447-41-8", "氯化锂", "solid", False, "water-activity standard salt (saturated LiCl, aw 0.113)"),
    "formazin": ("9004-77-7", "福尔马肼（浊度标准聚合物）", "aqueous", False, "turbidity primary standard (4000 NTU suspension)"),
    "sulfanilic_acid": ("121-57-3", "对氨基苯磺酸", "solid", False, "nitrite (Griess) reagent component"),
    "ferrocene": ("102-54-5", "二茂铁", "solid", True, "electrochemistry internal reference (Fc+/Fc)"),
    # 2026-10-23 (inventory consistency: ids the default-lab inventory used from the spectral compound table, so
    # that substances.json stays the single vocabulary)
    "acetonitrile": ("75-05-8", "乙腈", "liquid", True, "HPLC mobile-phase solvent (stock bottle)"),
    "benzene": ("71-43-2", "苯", "liquid", True, "component of an instrument's default check sample"),
    "caffeine": ("58-08-2", "咖啡因", "solid", True, "HPLC check standard (100 mg/L in water)"),
    "decane": ("124-18-5", "正癸烷", "liquid", True, "GC n-alkane check mix component"),
    "hexane": ("110-54-3", "正己烷", "liquid", True, "solvent (stock bottle, GC dilutions)"),
    "oxalic_acid": ("144-62-7", "草酸", "solid", False, "silicate-channel reagent of the segmented-flow analyser"),
    "propan_2_ol": ("67-63-0", "异丙醇", "liquid", True, "solvent (stock bottle, cleaning)"),
    "tetrahydrofuran": ("109-99-9", "四氢呋喃", "liquid", True, "solvent of the solvent purification system"),
    # 2026-10-23: the C8-C20 n-alkanes of the GC retention-index standard (Supelco 04070, ~40 mg/L each in hexane);
    # ids as in the crosswalk / spectral library (IUPAC names; C20 = icosane, also called eicosane); phase at 20-25 C from the
    # melting points (C17 22 C, C18 28 C, C19 32 C, C20 37 C)
    "octane": ("111-65-9", "正辛烷", "liquid", True, "n-alkane retention-index standard component (C8)"),
    "nonane": ("111-84-2", "正壬烷", "liquid", True, "n-alkane retention-index standard component (C9)"),
    "undecane": ("1120-21-4", "正十一烷", "liquid", True, "n-alkane retention-index standard component (C11)"),
    "dodecane": ("112-40-3", "正十二烷", "liquid", True, "n-alkane retention-index standard component (C12)"),
    "tridecane": ("629-50-5", "正十三烷", "liquid", True, "n-alkane retention-index standard component (C13)"),
    "tetradecane": ("629-59-4", "正十四烷", "liquid", True, "n-alkane retention-index standard component (C14)"),
    "pentadecane": ("629-62-9", "正十五烷", "liquid", True, "n-alkane retention-index standard component (C15)"),
    "hexadecane": ("544-76-3", "正十六烷", "liquid", True, "n-alkane retention-index standard component (C16)"),
    "heptadecane": ("629-78-7", "正十七烷", "liquid", True, "n-alkane retention-index standard component (C17; mp about 22 C)"),
    "octadecane": ("593-45-3", "正十八烷", "solid", True, "n-alkane retention-index standard component (C18)"),
    "nonadecane": ("629-92-5", "正十九烷", "solid", True, "n-alkane retention-index standard component (C19)"),
    "icosane": ("112-95-8", "正二十烷", "solid", True, "n-alkane retention-index standard component (C20, eicosane)"),
    # 2026-10-26: substances of the new L5 syntheses
    "iodobenzene": ("591-50-4", "碘苯", "liquid", True, "aryl halide of the Suzuki coupling (the more reactive alternative to bromobenzene)"),
    "phenylpropyl_acetate": ("122-72-5", "乙酸3-苯丙酯", "liquid", True,
                             "acetylation product of 3-phenyl-1-propanol (H-Cube hydrogenation product, second step)"),
    # 2026-10-27 (material world: by-product of the singlet-oxygen route alpha-terpinene -> ascaridole
    "p_cymene": ("99-87-6", "对伞花烃", "liquid", True,
                 "by-product of the alpha-terpinene photo-oxygenation (ascaridole 91 %, p-cymene the rest; Chem. Rev. 2022, 122, 2752)"),
    # 2026-10-27 (material world: product of the alkaline hydrolysis of methyl benzoate in a basic wash
    "sodium_benzoate": ("532-32-1", "苯甲酸钠", "solid", False,
                        "saponification product of methyl benzoate in a basic (NaOH / carbonate) wash (world_template_patches.json)"),
    # 2026-10-28 : reference substances of the molecular-spectroscopy bridges (world/bridges_spectroscopy.py)
    "quinine_sulfate_dihydrate": ("6119-70-6", "二水合硫酸奎宁", "solid", False,
                                  "fluorescence quantum-yield / calibration standard (NIST SRM 936a material); 2 quinine per formula unit"),
    "camphorsulfonic_acid_1s": ("3144-16-9", "(1S)-(+)-10-樟脑磺酸", "solid", False,
                                "CD scale standard (as its ammonium salt: J-1500 hardware manual 4.3); dextrorotatory enantiomer"),
    "camphorsulfonic_acid_1r": ("35963-20-3", "(1R)-(-)-10-樟脑磺酸", "solid", False,
                                "mirror-image enantiomer of the CD scale standard (CD of opposite sign)"),
    "paracetamol": ("103-90-2", "对乙酰氨基酚（扑热息痛）", "solid", False, "pharmaceutical solid, Raman reference (RRUFF D120007)"),
    "tempo": ("2564-83-2", "TEMPO（2,2,6,6-四甲基哌啶氧自由基）", "solid", False, "stable nitroxide radical: EPR spin-count standard"),
    "anthracene": ("120-12-7", "蒽", "solid", False, "fluorescence lifetime standard (Boens et al. 2007, Table 1)"),
    "diphenylanthracene": ("1499-10-1", "9,10-二苯基蒽", "solid", False, "fluorescence lifetime / quantum-yield standard (Boens et al. 2007)"),
    "diphenyloxazole": ("92-71-7", "2,5-二苯基噁唑（PPO）", "solid", False, "scintillator, fluorescence lifetime standard (Boens et al. 2007)"),
    "popop": ("1806-34-4", "1,4-双(5-苯基-2-噁唑基)苯（POPOP）", "solid", False, "scintillator, fluorescence lifetime standard (Boens et al. 2007)"),
    "p_terphenyl": ("92-94-4", "对三联苯", "solid", False, "scintillator, fluorescence lifetime standard (Boens et al. 2007)"),
    "gadolinium_chloride_hexahydrate": ("13450-84-5", "六水合氯化钆", "solid", False,
                                        "paramagnetic relaxation agent (relaxometry: GdCl3 r1/r2 at 20 MHz)"),
    "camphorquinone_1s": ("2767-84-2", "(1S)-(+)-樟脑醌", "solid", False, "CPL reference emitter (JASCO's reference molecule; Nat. Commun. 2023, 14, 1065)"),
    "camphorquinone_1r": ("10334-26-6", "(1R)-(-)-樟脑醌", "solid", False, "mirror-image CPL reference emitter"),
    "alpha_pinene_r": ("7785-70-8", "(1R)-(+)-alpha-蒎烯", "liquid", True, "chiral terpene, VCD reference (FVS-6000 library)"),
    "alpha_pinene_s": ("7785-26-4", "(1S)-(-)-alpha-蒎烯", "liquid", True, "mirror-image enantiomer of the VCD reference"),
    # 2026-10-28 : the dissolved palladium of an acid digest (world/digestion.py); filed "aqueous" (they
    # arise only in acid solution: Pd(NO3)2 in nitric acid, H2PdCl4 = PdCl2 in hydrochloric acid), so the ledger keeps them dissolved
    "palladium_ii_nitrate": ("10102-05-3", "硝酸钯（溶液中）", "aqueous", False,
                             "dissolved Pd of a nitric acid digest: 3 Pd + 8 HNO3 -> 3 Pd(NO3)2 + 2 NO + 4 H2O (world/digestion.py)"),
    "tetrachloropalladic_acid": ("16970-55-1", "氯钯酸（四氯合钯酸，溶液中）", "aqueous", False,
                                 "dissolved Pd of an HNO3 + HCl digest: 3 Pd + 12 HCl + 2 HNO3 -> 3 H2PdCl4 + 2 NO + 4 H2O (world/digestion.py)"),
    # 2026-10-28: fusion fluxes of the LeNeo fusion bead maker (world/bridges_powder.py)
    "lithium_tetraborate": ("12007-60-2", "四硼酸锂（熔剂）", "solid", False,
                            "fusion flux for XRF glass beads (Li2B4O7; Malvern Panalytical / Claisse fusion, world/bridges_powder.py)"),
    "lithium_metaborate": ("13453-69-5", "偏硼酸锂（熔剂）", "solid", False,
                           "fusion flux for XRF beads / ICP solutions (LiBO2; mixed with Li2B4O7 for acidic samples)"),
    # 2026-10-28 : mercury standards / samples of the direct Hg analyzer and the ICP (world/bridges_quant.py),
    # filed "aqueous" (Hg(II) in nitric acid: NIST SRM 3133 / 1641f are acidified Hg solutions); the AOX / TOX calibration substance
    "mercury_ii_nitrate": ("10045-94-0", "硝酸汞（溶液中）", "aqueous", False,
                           "dissolved Hg(II) of mercury standards in nitric acid (NIST SRM 3133, 1641f) and of spiked water samples"),
    "chlorophenol_4": ("106-48-9", "4-氯苯酚", "solid", True,
                       "AOX / TOX calibration substance (DIN EN ISO 9562 standard solution of 4-chlorophenol; Jena multi X)"),
}

# why a substance was added (default: the default-lab inventory of 2026-10-22)
ADDED_FOR = {
    "iodobenzene": "L5 syntheses (2026-10-26)",
    "phenylpropyl_acetate": "L5 syntheses (2026-10-26)",
    "p_cymene": "physics round (2026-10-27): photo-oxygenation selectivity",
    "sodium_benzoate": "kinetics (2026-10-27): ester saponification in basic washes",
    # material world (2026-10-28)
    "quinine_sulfate_dihydrate": "molecular spectroscopy bridges (2026-10-28)",
    "camphorsulfonic_acid_1s": "molecular spectroscopy bridges (2026-10-28)",
    "camphorsulfonic_acid_1r": "molecular spectroscopy bridges (2026-10-28)",
    "paracetamol": "molecular spectroscopy bridges (2026-10-28)",
    "tempo": "molecular spectroscopy bridges (2026-10-28)",
    "anthracene": "molecular spectroscopy bridges (2026-10-28)",
    "diphenylanthracene": "molecular spectroscopy bridges (2026-10-28)",
    "diphenyloxazole": "molecular spectroscopy bridges (2026-10-28)",
    "popop": "molecular spectroscopy bridges (2026-10-28)",
    "p_terphenyl": "molecular spectroscopy bridges (2026-10-28)",
    "gadolinium_chloride_hexahydrate": "molecular spectroscopy bridges (2026-10-28)",
    "camphorquinone_1s": "molecular spectroscopy bridges (2026-10-28)",
    "camphorquinone_1r": "molecular spectroscopy bridges (2026-10-28)",
    "alpha_pinene_r": "molecular spectroscopy bridges (2026-10-28)",
    "alpha_pinene_s": "molecular spectroscopy bridges (2026-10-28)",
    # material world
    "palladium_ii_nitrate": "digestion bridges (2026-10-28)",
    "tetrachloropalladic_acid": "digestion bridges (2026-10-28)",
    # round 5
    "lithium_tetraborate": "solid sample preparation: fusion beads (2026-10-28)",
    "lithium_metaborate": "solid sample preparation: fusion beads (2026-10-28)",
    # material world
    "mercury_ii_nitrate": "elemental analyzers: Hg standards and samples (2026-10-28)",
    "chlorophenol_4": "elemental analyzers: AOX / TOX calibration (2026-10-28)",
}

# material world, 2026-10-27): salts the table filed as "aqueous" (solute mass, volume from the water) although the lab
# stocks them as solids - the world ledger then counted solid NaCl / Na2SO4 / NaOAc / KI / NaOH pellets / AgNO3 as liquid.  They
# become phase "solid" with the solid's density (each from PubChem, the depositor and its own reference named); a solution of them
# in an inventory record stays dissolved (world ledger info['dissolved']).  Applied by apply_storage_hazard.py (PHASE_FIX); only
# these ids, only from "aqueous".
def _pc(cid, record, ref, text, original):
    return {"database": "PubChem", "cid": cid, "url": "https://pubchem.ncbi.nlm.nih.gov/compound/%d" % cid, "heading": "Density",
            "depositor": "Hazardous Substances Data Bank (HSDB)" if "HSDB" in record else record, "record_name": record.replace(" (HSDB)", ""),
            "reference_number": ref, "accessed": "2026-10-27", "text": text, "original": original}


PHASE_FIX = {
    "sodium_chloride": ("solid", 2170.0, _pc(5234, "SODIUM CHLORIDE (HSDB)", 64, "2.17 at 25 °C/4 °C",
                                             "Haynes, W.M. (ed.) CRC Handbook of Chemistry and Physics, 94th ed., 2013-2014, p. 4-89")),
    "sodium_sulfate": ("solid", 2671.0, _pc(24436, "Sodium sulfate (HSDB)", 53, "2.671",
                                            "Larranaga, M.D. et al. Hawley's Condensed Chemical Dictionary, 16th ed., 2016, p. 1254")),
    "sodium_acetate": ("solid", 1528.0, _pc(517045, "SODIUM ACETATE (HSDB)", 34, "1.528 g/ml",
                                            "Lide, D.R. (ed.) CRC Handbook of Chemistry and Physics, 73rd ed., 1992-1993, p. 4-96")),
    "potassium_iodide": ("solid", 3120.0, _pc(4875, "POTASSIUM IODIDE (HSDB)", 39, "3.12 g/cu cm",
                                              "Lide, D.R. CRC Handbook of Chemistry and Physics, 86th ed., 2005-2006, p. 4-80")),
    "sodium_hydroxide": ("solid", 2130.0, _pc(14798, "SODIUM HYDROXIDE (HSDB)", 51, "2.13 g/cu cm 25 °C", "as cited by HSDB")),
    "silver_nitrate": ("solid", 4350.0, _pc(24470, "ILO-WHO International Chemical Safety Cards (ICSCs)", 36, "Density (at 20 °C): 4.35 g/ml",
                                            "ICSC SILVER NITRATE; DOE PAC (reference #49) 4.35 @25 °C agrees; HSDB (reference #35) prints 5.35 "
                                            "(conflict, not used)")),
}

# density_kg_m3 for substances whose table value is null (filled only while it is null; never overrides a value).
# JECFA gives a specific-gravity range for flavouring agents; the midpoint is used (water density ~1 g/mL, so specific gravity
# x 1000 = kg/m3 within about 0.3 %).
DENSITY_FILL = {
    "alpha_terpinene": (835.5, {"database": "PubChem", "cid": 7462, "url": "https://pubchem.ncbi.nlm.nih.gov/compound/7462",
                                "heading": "Density", "depositor": "Joint FAO/WHO Expert Committee on Food Additives (JECFA)",
                                "record_name": "p-Mentha-1,3-diene", "reference_number": 42, "accessed": "2026-10-26",
                                "text": "0.833-0.838", "note": "midpoint of the JECFA specific-gravity range x 1000"}),
    "phenylpropyl_acetate": (1015.5, {"database": "PubChem", "cid": 31226, "url": "https://pubchem.ncbi.nlm.nih.gov/compound/31226",
                                      "heading": "Density", "depositor": "Joint FAO/WHO Expert Committee on Food Additives (JECFA)",
                                      "record_name": "Benzenepropanol acetate", "reference_number": 31, "accessed": "2026-10-26",
                                      "text": "1.011-1.020", "note": "midpoint of the JECFA specific-gravity range x 1000"}),
    # material world (2026-10-28): the enantiomers of alpha-pinene (VCD references); one JECFA record (CID 82227) for the
    # (1R)-(+) form, the (1S)-(-) form has no density record in PubChem: enantiomers have the same density (mirror images; scalar
    # properties identical), so its value is the (1R) record's
    "alpha_pinene_r": (857.5, {"database": "PubChem", "cid": 82227, "url": "https://pubchem.ncbi.nlm.nih.gov/compound/82227",
                               "heading": "Density", "depositor": "Joint FAO/WHO Expert Committee on Food Additives (JECFA)",
                               "record_name": "alpha-Pinene, (+)-", "reference_number": 31, "accessed": "2026-10-28",
                               "text": "0.855-0.860", "note": "midpoint of the JECFA specific-gravity range x 1000"}),
    "alpha_pinene_s": (857.5, {"database": "PubChem", "cid": 82227, "url": "https://pubchem.ncbi.nlm.nih.gov/compound/82227",
                               "heading": "Density", "depositor": "Joint FAO/WHO Expert Committee on Food Additives (JECFA)",
                               "record_name": "alpha-Pinene, (+)- (the mirror-image enantiomer)", "reference_number": 31,
                               "accessed": "2026-10-28", "text": "0.855-0.860",
                               "note": "value of the (1R)-(+) enantiomer: enantiomers have identical densities; midpoint x 1000"}),
    # material world (2026-10-28): no PubChem density record for Li2B4O7 (CID 9815330); the solid's density from the
    # Wikipedia "Lithium borate" article (infobox: 2.4 g/cm3; also WebQC 2.4 g/cm3 at 20 C)
    "lithium_tetraborate": (2400.0, {"database": "Wikipedia", "url": "https://en.wikipedia.org/wiki/Lithium_borate", "heading": "Density",
                                     "depositor": "Wikipedia (infobox)", "record_name": "Lithium borate (lithium tetraborate)",
                                     "accessed": "2026-10-28", "text": "2.4 g/cm3", "note": "solid; x 1000"}),
}

NEW_MIXTURES = {
    # 2026-10-27: the filter aid of a Pd-removal filtration (chemlab world: particles.FILTER_AIDS)
    "celite_545": {"name_zh": "Celite 545 硅藻土助滤剂（助熔煅烧）", "formula": "SiO2 (flux-calcined diatomaceous earth)", "phase": "solid",
                   "composition": "flux-calcined diatomaceous earth (amorphous silica with Al2O3, Fe2O3, alkali oxides; crystalline silica "
                                  "(cristobalite, quartz) below 1 % per the supplier SDS)",
                   "density_kg_m3": 2360.0, "cas": "68855-54-9",
                   "source": "Thermo Scientific Chemicals (Acros) Celite 545, cat. 34967 (500 g: 349675000), certificate of analysis lot "
                             "A0469075 (pH 9.3 in 10 % slurry, wet density 437 g/L, permeability 4.1 Darcy, 28.7 % retained on 150 mesh; "
                             "https://assets.fishersci.com/api/ecertificate/9bf78a24-216e-46a4-b2d4-a4b329433eaa); true density 2.36 g/cm3 "
                             "(20 C): Merck Celite 545 1.02693 catalogue page (https://www.merckmillipore.com/product/mm/102693, search-indexed "
                             "2026-10-27)",
                   "added_for": "Pd-removal filtration (2026-10-27)",
                   "ghs": {"hazard_codes": [], "basis": "no_data", "supplier_codes": ["H319", "H335", "H373"], "supplier_signal_word": "Warning",
                           "supplier_source": {"database": "Fisher Scientific", "url": "https://www.fishersci.com/shop/products/celite-545-thermo-scientific/AC349675000",
                                               "record_name": "Celite 545, Thermo Scientific Chemicals, AC349675000", "accessed": "2026-10-27 (search-indexed)"},
                           "note": "mixture / product (not in PubChem, no harmonised entry): the supplier states causes serious eye irritation, "
                                   "may cause respiratory irritation, may cause damage to organs through prolonged or repeated exposure "
                                   "(inhaled dust) - supplier_codes; other suppliers of flux-calcined diatomite classify H372 / H350 for their "
                                   "crystalline-silica content"},
                   "note": "filter aid: a pad on a Büchner paper holds back fine solids (palladium black) by depth filtration"},
    "polystyrene_latex": {"name_zh": "聚苯乙烯乳胶标准粒子悬液", "formula": "(C8H8)n dispersion in water", "phase": "aqueous",
                          "composition": "monodisperse polystyrene spheres (e.g. 100 nm, 1 % w/v) in water with surfactant",
                          "density_kg_m3": 1050.0, "note": "particle-size check standard (DLS / laser diffraction); polymer density 1050 kg/m3 (polystyrene)"},
    "calibration_beads_fluorescent": {"name_zh": "荧光校准微球（流式细胞仪）", "formula": "polystyrene microspheres with dyes, aqueous", "phase": "aqueous",
                                      "composition": "CS&T-type fluorescent polystyrene beads in buffer with azide",
                                      "density_kg_m3": 1050.0, "note": "cytometer set-up standard; supplied cold (2-8 C)"},
    "protein_ladder_prestained": {"name_zh": "预染蛋白分子量标准", "formula": "protein mixture in loading buffer", "phase": "aqueous",
                                  "composition": "recombinant prestained proteins 10-250 kDa in Tris / glycerol loading buffer",
                                  "density_kg_m3": 1100.0, "note": "SDS-PAGE marker; supplied frozen (-20 C)"},
    "hbs_ep_plus_10x": {"name_zh": "HBS-EP+ 缓冲液（10×）", "formula": "HEPES / NaCl / EDTA / polysorbate 20 in water", "phase": "aqueous",
                        "composition": "0.1 M HEPES, 1.5 M NaCl, 30 mM EDTA, 0.5 % v/v surfactant P20, pH 7.4 (10x concentrate)",
                        "density_kg_m3": 1060.0, "note": "SPR running buffer concentrate (Biacore); store 2-8 C"},
}

# ---------------------------------------------------------------- material world (2026-10-28): polymer grades of the material world
# (chemlab/world/polymer.py keeps their distributions and models).  Polymers are not PubChem compounds: entered as kind "mixture"
# (a grade is a mixture of chain lengths) with molar_mass_kg_mol = the number-average chain molar mass Mn (colligative properties,
# Raoult mole fractions of a solution), except polyethylene (repeat unit, like the table's polystyrene / pmma / pvc: pyrolysis only).
# density_kg_m3 null like the table's polymers (a dissolved polymer does not enter the liquid volume), except the PBT pellets.
# "storage": (class, flags, temperature, why) - read by apply_storage_hazard.py (MIXTURE_STORAGE has no entry for them).
A3POLY = "polymer world (2026-10-28)"
NEW_POLYMERS = {
    "ps_std_pl2012_5001": {"name_zh": "聚苯乙烯窄分布GPC标准品 PL2012-5001（Mp 2000 g/mol）", "formula": "(C8H8)n", "phase": "solid", "composition": "polystyrene, narrow molar-mass distribution: nominal Mp 2 kg/mol, Mw/Mn 1.05 (Mn 1.952, Mw 2.049 kg/mol under the log-normal model)", "density_kg_m3": None, "molar_mass_kg_mol": 1.9518, "source": "Agilent GPC/SEC standards guide 5990-7996E, printed page 9 (individual molecular weights), nominal Mp and Mw/Mn; transcribed in assets/expansion_batch04/t3_analytical/agilent_1290infinity/sec_library.json (printed page 9, individual molecular weights table, part PL2012-5001)", "added_for": A3POLY, "note": "GPC/SEC calibration standard (Agilent 1290 Infinity II GPC/SEC, THF); molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "9003-53-6"},
    "ps_std_pl2012_9001": {"name_zh": "聚苯乙烯窄分布GPC标准品 PL2012-9001（Mp 10000 g/mol）", "formula": "(C8H8)n", "phase": "solid", "composition": "polystyrene, narrow molar-mass distribution: nominal Mp 10 kg/mol, Mw/Mn 1.02 (Mn 9.901, Mw 10.1 kg/mol under the log-normal model)", "density_kg_m3": None, "molar_mass_kg_mol": 9.901475, "source": "Agilent GPC/SEC standards guide 5990-7996E, printed page 9 (individual molecular weights), nominal Mp and Mw/Mn; transcribed in assets/expansion_batch04/t3_analytical/agilent_1290infinity/sec_library.json (printed page 9, individual molecular weights table, part PL2012-9001)", "added_for": A3POLY, "note": "GPC/SEC calibration standard (Agilent 1290 Infinity II GPC/SEC, THF); molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "9003-53-6"},
    "ps_std_pl2013_1001": {"name_zh": "聚苯乙烯窄分布GPC标准品 PL2013-1001（Mp 20000 g/mol）", "formula": "(C8H8)n", "phase": "solid", "composition": "polystyrene, narrow molar-mass distribution: nominal Mp 20 kg/mol, Mw/Mn 1.02 (Mn 19.8, Mw 20.2 kg/mol under the log-normal model)", "density_kg_m3": None, "molar_mass_kg_mol": 19.802951, "source": "Agilent GPC/SEC standards guide 5990-7996E, printed page 9 (individual molecular weights), nominal Mp and Mw/Mn; transcribed in assets/expansion_batch04/t3_analytical/agilent_1290infinity/sec_library.json (printed page 9, individual molecular weights table, part PL2013-1001)", "added_for": A3POLY, "note": "GPC/SEC calibration standard (Agilent 1290 Infinity II GPC/SEC, THF); molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "9003-53-6"},
    "ps_std_pl2013_2001": {"name_zh": "聚苯乙烯窄分布GPC标准品 PL2013-2001（Mp 30000 g/mol）", "formula": "(C8H8)n", "phase": "solid", "composition": "polystyrene, narrow molar-mass distribution: nominal Mp 30 kg/mol, Mw/Mn 1.02 (Mn 29.7, Mw 30.3 kg/mol under the log-normal model)", "density_kg_m3": None, "molar_mass_kg_mol": 29.704426, "source": "Agilent GPC/SEC standards guide 5990-7996E, printed page 9 (individual molecular weights), nominal Mp and Mw/Mn; transcribed in assets/expansion_batch04/t3_analytical/agilent_1290infinity/sec_library.json (printed page 9, individual molecular weights table, part PL2013-2001)", "added_for": A3POLY, "note": "GPC/SEC calibration standard (Agilent 1290 Infinity II GPC/SEC, THF); molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "9003-53-6"},
    "ps_std_pl2013_5001": {"name_zh": "聚苯乙烯窄分布GPC标准品 PL2013-5001（Mp 100000 g/mol）", "formula": "(C8H8)n", "phase": "solid", "composition": "polystyrene, narrow molar-mass distribution: nominal Mp 100 kg/mol, Mw/Mn 1.02 (Mn 99.01, Mw 101 kg/mol under the log-normal model)", "density_kg_m3": None, "molar_mass_kg_mol": 99.014754, "source": "Agilent GPC/SEC standards guide 5990-7996E, printed page 9 (individual molecular weights), nominal Mp and Mw/Mn; transcribed in assets/expansion_batch04/t3_analytical/agilent_1290infinity/sec_library.json (printed page 9, individual molecular weights table, part PL2013-5001)", "added_for": A3POLY, "note": "GPC/SEC calibration standard (Agilent 1290 Infinity II GPC/SEC, THF); molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "9003-53-6"},
    "ps_std_pl2013_8001": {"name_zh": "聚苯乙烯窄分布GPC标准品 PL2013-8001（Mp 300000 g/mol）", "formula": "(C8H8)n", "phase": "solid", "composition": "polystyrene, narrow molar-mass distribution: nominal Mp 300 kg/mol, Mw/Mn 1.03 (Mn 295.6, Mw 304.5 kg/mol under the log-normal model)", "density_kg_m3": None, "molar_mass_kg_mol": 295.598783, "source": "Agilent GPC/SEC standards guide 5990-7996E, printed page 9 (individual molecular weights), nominal Mp and Mw/Mn; transcribed in assets/expansion_batch04/t3_analytical/agilent_1290infinity/sec_library.json (printed page 9, individual molecular weights table, part PL2013-8001)", "added_for": A3POLY, "note": "GPC/SEC calibration standard (Agilent 1290 Infinity II GPC/SEC, THF); molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "9003-53-6"},
    "ps_std_pl2014_1001": {"name_zh": "聚苯乙烯窄分布GPC标准品 PL2014-1001（Mp 1000000 g/mol）", "formula": "(C8H8)n", "phase": "solid", "composition": "polystyrene, narrow molar-mass distribution: nominal Mp 1000 kg/mol, Mw/Mn 1.05 (Mn 975.9, Mw 1025 kg/mol under the log-normal model)", "density_kg_m3": None, "molar_mass_kg_mol": 975.900073, "source": "Agilent GPC/SEC standards guide 5990-7996E, printed page 9 (individual molecular weights), nominal Mp and Mw/Mn; transcribed in assets/expansion_batch04/t3_analytical/agilent_1290infinity/sec_library.json (printed page 9, individual molecular weights table, part PL2014-1001)", "added_for": A3POLY, "note": "GPC/SEC calibration standard (Agilent 1290 Infinity II GPC/SEC, THF); molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "9003-53-6"},
    "ps_std_pl2014_3001": {"name_zh": "聚苯乙烯窄分布GPC标准品 PL2014-3001（Mp 2000000 g/mol）", "formula": "(C8H8)n", "phase": "solid", "composition": "polystyrene, narrow molar-mass distribution: nominal Mp 2000 kg/mol, Mw/Mn 1.04 (Mn 1961, Mw 2040 kg/mol under the log-normal model)", "density_kg_m3": None, "molar_mass_kg_mol": 1961.161351, "source": "Agilent GPC/SEC standards guide 5990-7996E, printed page 9 (individual molecular weights), nominal Mp and Mw/Mn; transcribed in assets/expansion_batch04/t3_analytical/agilent_1290infinity/sec_library.json (printed page 9, individual molecular weights table, part PL2014-3001)", "added_for": A3POLY, "note": "GPC/SEC calibration standard (Agilent 1290 Infinity II GPC/SEC, THF); molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "9003-53-6"},
    "ps_std_pl2014_7001": {"name_zh": "聚苯乙烯窄分布GPC标准品 PL2014-7001（Mp 7000000 g/mol）", "formula": "(C8H8)n", "phase": "solid", "composition": "polystyrene, narrow molar-mass distribution: nominal Mp 7000 kg/mol, Mw/Mn 1.04 (Mn 6864, Mw 7139 kg/mol under the log-normal model)", "density_kg_m3": None, "molar_mass_kg_mol": 6864.06473, "source": "Agilent GPC/SEC standards guide 5990-7996E, printed page 9 (individual molecular weights), nominal Mp and Mw/Mn; transcribed in assets/expansion_batch04/t3_analytical/agilent_1290infinity/sec_library.json (printed page 9, individual molecular weights table, part PL2014-7001)", "added_for": A3POLY, "note": "GPC/SEC calibration standard (Agilent 1290 Infinity II GPC/SEC, THF); molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "9003-53-6"},
    "peo_std_pl2083_5001": {"name_zh": "聚环氧乙烷窄分布标准品 PL2083-5001（Mp 100000 g/mol）", "formula": "HO(C2H4O)nH", "phase": "solid", "composition": "poly(ethylene oxide), narrow molar-mass distribution: nominal Mp 100 kg/mol, Mw/Mn 1.06 (Mn 97.13, Mw 103 kg/mol under the log-normal model)", "density_kg_m3": None, "molar_mass_kg_mol": 97.128586, "source": "Agilent GPC/SEC standards guide 5990-7996E (printed page 14, individual molecular weights table, part PL2083-5001); transcribed in assets/expansion_batch04/t3_analytical/agilent_1290infinity/sec_library.json", "added_for": A3POLY, "note": "aqueous GPC / AF4 size standard (Eclipse AF4 channel-thickness calibration); molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "25322-68-3"},
    "ps_broad_gpc": {"name_zh": "宽分布聚苯乙烯（GPC参比样，Mw 274 kg/mol）", "formula": "(C8H8)n", "phase": "solid", "composition": "polystyrene, broad distribution: Mn 96,000, Mw 274,000, Mp 227,000 g/mol, PD 2.85", "density_kg_m3": None, "molar_mass_kg_mol": 96.0, "source": "Agilent InfinityLab GPC/SEC portfolio brochure 5994-6072JAJP (https://www.chem-agilent.com/pdf/brochure-gpc-sec-portfolio-5994-6072ja-jp-agilent.pdf), printed page 8: polystyrene on the 1290 Infinity II GPC/SEC, micro RID: Mp 227,000, Mn 96,000, Mw 274,000, PD 2.85 (data of The Dow Chemical Company)", "added_for": A3POLY, "note": "broad polystyrene for GPC Mn / Mw / dispersity; molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "9003-53-6"},
    "peg_3350": {"name_zh": "聚乙二醇 3350（PEG 3350）", "formula": "HO(C2H4O)nH", "phase": "solid", "composition": "polyethylene glycol, nominal number-average molar mass 3350 g/mol (dispersity 1.1 assumed in chemlab/world/polymer.py)", "density_kg_m3": None, "molar_mass_kg_mol": 3.35, "source": "Dow CARBOWAX SENTRY Polyethylene Glycol 3350 (grade number = nominal average molecular weight; water solubility 67 wt% at 20 C in the Dow typical properties)", "added_for": A3POLY, "note": "water-soluble polymer for ultrafiltration / AF4 tasks; molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "25322-68-3"},
    "peg_8000": {"name_zh": "聚乙二醇 8000（PEG 8000）", "formula": "HO(C2H4O)nH", "phase": "solid", "composition": "polyethylene glycol, nominal number-average molar mass 8000 g/mol (dispersity 1.1 assumed in chemlab/world/polymer.py)", "density_kg_m3": None, "molar_mass_kg_mol": 8.0, "source": "Dow CARBOWAX SENTRY Polyethylene Glycol 8000 (grade number = nominal average molecular weight; water solubility 63 wt% at 20 C in the Dow typical properties)", "added_for": A3POLY, "note": "water-soluble polymer for ultrafiltration / AF4 tasks; molar_mass_kg_mol = Mn", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "25322-68-3"},
    "pbt_ultradur_b2500": {"name_zh": "BASF Ultradur B2500 聚对苯二甲酸丁二醇酯粒料", "formula": "(C12H12O4)n", "phase": "solid", "composition": "poly(butylene terephthalate) pellets, unfilled; MVR 250 C / 2.16 kg 45 cm3/10 min, density 1300 kg/m3, DSC melting 223 C", "density_kg_m3": 1300.0, "molar_mass_kg_mol": 0.220224, "source": "BASF Ultradur Product Range, PME/EP 2504 BE, August 2025, pp. 7-8 (MVR 250 C / 2.16 kg, density, DSC melting point); transcribed in assets/expansion_batch04/t1_thermal/zwick_mflow/melt_flow_library.json (grade B2500, page 7)", "added_for": A3POLY, "note": "melt-flow (ISO 1133) test material; molar_mass_kg_mol = the repeat unit C12H12O4 (no chain molar mass published)", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "24968-12-5"},
    "pbt_ultradur_b4520": {"name_zh": "BASF Ultradur B4520 聚对苯二甲酸丁二醇酯粒料", "formula": "(C12H12O4)n", "phase": "solid", "composition": "poly(butylene terephthalate) pellets, unfilled; MVR 250 C / 2.16 kg 21 cm3/10 min, density 1300 kg/m3, DSC melting 223 C", "density_kg_m3": 1300.0, "molar_mass_kg_mol": 0.220224, "source": "BASF Ultradur Product Range, PME/EP 2504 BE, August 2025, pp. 7-8 (MVR 250 C / 2.16 kg, density, DSC melting point); transcribed in assets/expansion_batch04/t1_thermal/zwick_mflow/melt_flow_library.json (grade B4520, page 7)", "added_for": A3POLY, "note": "melt-flow (ISO 1133) test material; molar_mass_kg_mol = the repeat unit C12H12O4 (no chain molar mass published)", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "24968-12-5"},
    "pbt_ultradur_b6550": {"name_zh": "BASF Ultradur B6550 聚对苯二甲酸丁二醇酯粒料", "formula": "(C12H12O4)n", "phase": "solid", "composition": "poly(butylene terephthalate) pellets, unfilled; MVR 250 C / 2.16 kg 9.5 cm3/10 min, density 1300 kg/m3, DSC melting 223 C", "density_kg_m3": 1300.0, "molar_mass_kg_mol": 0.220224, "source": "BASF Ultradur Product Range, PME/EP 2504 BE, August 2025, pp. 7-8 (MVR 250 C / 2.16 kg, density, DSC melting point); transcribed in assets/expansion_batch04/t1_thermal/zwick_mflow/melt_flow_library.json (grade B6550, page 8)", "added_for": A3POLY, "note": "melt-flow (ISO 1133) test material; molar_mass_kg_mol = the repeat unit C12H12O4 (no chain molar mass published)", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "24968-12-5"},
    "polyethylene": {"name_zh": "聚乙烯（按重复单元 C2H4 计）", "formula": "(C2H4)n", "phase": "solid", "composition": "polyethylene (repeat unit; chain length and branching not counted)", "density_kg_m3": None, "molar_mass_kg_mol": 0.028054, "source": "CAS 9002-88-4; PubChem has no compound record for the polymer; molar mass of one repeat unit C2H4 from IUPAC standard atomic weights", "added_for": A3POLY, "note": "pyrolysis-GC test material (Frontier EGA/PY-3030D); molar_mass_kg_mol = repeat unit", "storage": ("general", [], None, "polymer kept closed at room temperature (no storage-relevant hazard classification: not a PubChem compound, no harmonised entry)"), "cas": "9002-88-4"},
}
NEW_MIXTURES.update(NEW_POLYMERS)


# ---------------------------------------------------------------- material world (2026-10-28): particle and fibre making (spray dryer, fluid
# bed, encapsulator, NanoAssemblr, extruder, electrospinning; chemlab/world/bridges_form.py).  Pure solids from PubChem (fetch --new); polymers
# as kind "mixture" like the other grades, with molar_mass_kg_mol = the structural (repeat) unit, as the table's pmma / polystyrene (the
# alginates: JECFA's theoretical structural unit, so the gelling exchange Na-alginate + 1/2 CaCl2 -> Ca-alginate + NaCl balances).
A3FORM = "particle and fibre making (2026-10-28)"
NEW_PURE.update({
    "mannitol": ("69-65-8", "D-甘露醇", "solid", False, "spray-drying feed solute (BUCHI S-300 library d_mannitol) and fluid-bed core powder (Mini-Glatt)"),
    "calcium_chloride": ("10043-52-4", "氯化钙（无水）", "solid", False, "gelling bath of calcium-alginate beads (BUCHI B-390 manual p.39: 100 mM CaCl2)"),
})
ADDED_FOR.update({"mannitol": A3FORM, "calcium_chloride": A3FORM})
_A3F_COLD20 = ("cold", [], [-20, -20], "Sigma-Aldrich P2191 / P1941 product pages: storage temp. -20 C")
_A3F_GEN = ("general", [], None, "polymer powder kept closed at room temperature (not a PubChem compound, no harmonised hazard entry)")
_PLGA_SRC = ("Roces, Christensen, Perrie, Drug Deliv. Transl. Res. 10 (2020) 582-593 (doi:10.1007/s13346-019-00699-y, CC BY), section 2.1: "
             "PLGA 85:15 (Mw 50,000-75,000), 75:25 (Mw 66,000-107,000) and 50:50 (Mw 30,000-60,000), Sigma-Aldrich")
NEW_FORM = {
    "plga_50_50": {"name_zh": "聚(D,L-丙交酯-乙交酯) 50:50（PLGA，Mw 30-60 kDa，按平均重复单元计）", "formula": "(C3H4O2)0.5(C2H2O2)0.5 n",
                   "phase": "solid", "composition": "poly(D,L-lactide-co-glycolide), lactide:glycolide 50:50 (mol), Mw 30,000-60,000, ester terminated (Sigma-Aldrich P2191)",
                   "density_kg_m3": 1340.0, "molar_mass_kg_mol": 0.06505,
                   "source": _PLGA_SRC + "; Sigma-Aldrich P2191 product page (lactide:glycolide 50:50, mol wt 30,000-60,000; storage -20 C); density 1.34 g/cm3: "
                             "Polysciences poly(D,L-lactide-co-glycolide) 50:50 product page (https://polysciences.com/products/poly-d-l-lactide-co-glycolide-50-50-iv-0-6-dl-g, search-indexed 2026-10-28)",
                   "added_for": A3FORM, "note": "nanoprecipitation polymer of the NanoAssemblr Ignite bridge (acetonitrile -> water); molar_mass_kg_mol = mean repeat unit "
                                                 "0.5 x 72.063 (C3H4O2) + 0.5 x 58.036 (C2H2O2) g/mol", "storage": _A3F_COLD20, "cas": "26780-50-7"},
    "plga_75_25": {"name_zh": "聚(D,L-丙交酯-乙交酯) 75:25（PLGA，Mw 66-107 kDa，按平均重复单元计）", "formula": "(C3H4O2)0.75(C2H2O2)0.25 n",
                   "phase": "solid", "composition": "poly(D,L-lactide-co-glycolide), lactide:glycolide 75:25 (mol), Mw 66,000-107,000, ester terminated (Sigma-Aldrich P1941, Lactel B6007-1)",
                   "density_kg_m3": 1340.0, "molar_mass_kg_mol": 0.068556,
                   "source": _PLGA_SRC + "; Sigma-Aldrich P1941 product page (75:25, mol wt 66,000-107,000, pellets, storage -20 C)",
                   "added_for": A3FORM, "note": "nanoprecipitation polymer (NanoAssemblr bridge); density: no grade-specific value found, the 50:50 value "
                                                 "(1.34 g/cm3) taken (assumption: PDLLA 1.25, PGA 1.5 g/cm3 - within 5 %); molar_mass = mean repeat unit "
                                                 "0.75 x 72.063 + 0.25 x 58.036 g/mol", "storage": _A3F_COLD20, "cas": "26780-50-7"},
    "plga_85_15": {"name_zh": "聚(D,L-丙交酯-乙交酯) 85:15（PLGA，Mw 50-75 kDa，按平均重复单元计）", "formula": "(C3H4O2)0.85(C2H2O2)0.15 n",
                   "phase": "solid", "composition": "poly(D,L-lactide-co-glycolide), lactide:glycolide 85:15 (mol), Mw 50,000-75,000, ester terminated (Sigma-Aldrich 430471, Lactel B6006-1)",
                   "density_kg_m3": 1340.0, "molar_mass_kg_mol": 0.069959,
                   "source": _PLGA_SRC + "; Sigma-Aldrich 430471 product page (85:15, Mw 50,000-75,000, inherent viscosity 0.55-0.75 dL/g, storage 2-8 C)",
                   "added_for": A3FORM, "note": "nanoprecipitation polymer (NanoAssemblr bridge); density: the 50:50 value taken (assumption, as plga_75_25); "
                                                 "molar_mass = mean repeat unit 0.85 x 72.063 + 0.15 x 58.036 g/mol",
                   "storage": ("cold", [], [2, 8], "Sigma-Aldrich 430471 product page: storage temp. 2-8 C"), "cas": "26780-50-7"},
    "sodium_alginate": {"name_zh": "海藻酸钠（按理论结构单元 C6H7NaO6 计）", "formula": "(C6H7NaO6)n", "phase": "solid",
                        "composition": "sodium salt of alginic acid (low-viscosity grade for the BUCHI Encapsulator, manual p.38)",
                        "density_kg_m3": None, "molar_mass_kg_mol": 0.19811,
                        "source": "FAO JECFA specification Sodium alginate (INS 401), prepared at the 49th JECFA (1997), Compendium of Food Additive Specifications "
                                  "(https://www.fao.org/4/w6355e/w6355e07.htm): structural unit 198.11 (theoretical), 222 (actual average); macromolecule 10,000-600,000",
                        "added_for": A3FORM, "note": "bead-forming polymer of the encapsulator bridge (1.5 % solution, B-390 manual p.38-39); molar_mass_kg_mol = "
                                                      "JECFA theoretical structural unit", "storage": _A3F_GEN, "cas": "9005-38-3"},
    "calcium_alginate": {"name_zh": "海藻酸钙凝胶（按理论结构单元 Ca1/2·C6H7O6 计）", "formula": "(C6H7Ca0.5O6)n", "phase": "solid",
                         "composition": "calcium salt of alginic acid: the gel of Ca-alginate beads (exchange of Na+ for Ca2+ in a CaCl2 bath)",
                         "density_kg_m3": None, "molar_mass_kg_mol": 0.19516,
                         "source": "FAO JECFA specification Calcium alginate (INS 404), prepared at the 49th JECFA (1997) (https://www.fao.org/4/w6355e/w6355e04.htm "
                                   "and Monograph 1 Additive-071): structural unit 195.16 (theoretical), 219 (actual average)",
                         "added_for": A3FORM, "note": "gel of the encapsulator's beads (bridges_form: Na-alginate + 1/2 CaCl2 -> Ca-alginate + NaCl); insoluble in water",
                         "storage": _A3F_GEN, "cas": "9005-35-0"},
    "copovidone": {"name_zh": "共聚维酮（Kollidon VA 64，VP:VA 6:4，按平均重复单元计）", "formula": "(C6H9NO)x(C4H6O2)y", "phase": "solid",
                   "composition": "vinylpyrrolidone-vinyl acetate copolymer 6:4 (by mass), MW 45,000-70,000 (BASF Kollidon VA 64)",
                   "density_kg_m3": 1191.0, "molar_mass_kg_mol": 0.09956,
                   "source": "Process 11 extrusion library record kollidon_va64 (assets/reactions/thermo_process11_extrusion_library): Gupta, Meena, Parikh, Serajuddin, "
                             "J. Excipients Food Chem. 5 (2014) 32 (Tg 105 C, TGA degradation 270 C); density 1191 kg/m3: Bochmann et al., Pharmaceutics 10 (2018) 132, "
                             "Table 2 (COP, helium pycnometry; CC BY)",
                   "added_for": A3FORM, "note": "hot-melt extrusion carrier (Thermo Process 11 bridge); molar_mass_kg_mol = mean repeat unit of VP (111.14) and VA "
                                                 "(86.09 g/mol) at 6:4 by mass (mole fraction VP 0.5375)", "storage": _A3F_GEN, "cas": "25086-89-9"},
    "povidone_k90": {"name_zh": "聚维酮 K90（PVP，平均分子量约 360000，按重复单元 C6H9NO 计）", "formula": "(C6H9NO)n", "phase": "solid",
                     "composition": "poly(vinylpyrrolidone), average mol wt 360,000 (K90 grade)",
                     "density_kg_m3": None, "molar_mass_kg_mol": 0.11114,
                     "source": "Linari fibre library (assets/reactions/linari_rtadvanced_fiber_library; Mahdian et al. 2025, doi 10.48726/vv924-p9b06, CC BY): PVP 360 kDa "
                               "in ethanol rows 1581, 1616-1648 (J. Mater. Sci. doi 10.1007/s10853-008-3010-6; AAPS PharmSciTech doi 10.1208/s12249-014-0209-5); "
                               "repeat unit C6H9NO (IUPAC atomic weights)",
                     "added_for": A3FORM, "note": "electrospinning polymer (PVP in ethanol; Linari RT Advanced bridge); molar_mass_kg_mol = repeat unit",
                     "storage": _A3F_GEN, "cas": "9003-39-8"},
}
NEW_MIXTURES.update(NEW_FORM)


# ---------------------------------------------------------------- material world (2026-10-28): flavour analyte of the chromatography bridges
# (vanilla extract assay on the Agilent 1260 Infinity III SFC; vanillin is in the SFC retention library and the shared spectral library)
NEW_PURE.update({
    "vanillin": ("121-33-5", "香兰素（4-羟基-3-甲氧基苯甲醛）", "solid", True,
                 "flavour analyte / reference substance (vanilla extract assay by SFC and HPLC; world/bridges_chromatography.py)"),
})
ADDED_FOR.update({"vanillin": "chromatography bridges (2026-10-28)"})

# material world (2026-10-28, second batch): the carrier powders of the Mini-Glatt granulation calibration (Glatt library records
# core_mg_mcc_vivapur102 / core_mg_lactose_yeast_carrier, Pharmaceutics 15 (2023) 884, Table 2)
NEW_PURE.update({
    "lactose_monohydrate": ("64044-51-5", "α-乳糖一水合物", "solid", False, "fluid-bed granulation carrier (Mini-Glatt) and spray-drying excipient"),
})
ADDED_FOR.update({"lactose_monohydrate": A3FORM})
NEW_MIXTURES.update({
    "microcrystalline_cellulose": {"name_zh": "微晶纤维素（Vivapur 102 类，按葡萄糖酐单元 C6H10O5 计）", "formula": "(C6H10O5)n", "phase": "solid",
                                   "composition": "microcrystalline cellulose, pharmaceutical grade (Vivapur 102 type, x50,3 109 um)",
                                   "density_kg_m3": 1567.5, "molar_mass_kg_mol": 0.16214,
                                   "source": "Glatt library record core_mg_mcc_vivapur102 (assets/reactions/glatt_miniglatt_granulation_library): Pharmaceutics 15 (2023) 884 "
                                             "(doi:10.3390/pharmaceutics15030884, CC BY), Table 2 row MCC: true density 1.5675 g/cm3, x50,3 109 um; anhydroglucose unit "
                                             "C6H10O5 (IUPAC atomic weights)",
                                   "added_for": A3FORM, "note": "fluid-bed granulation carrier (Mini-Glatt bridge); insoluble in water; molar_mass_kg_mol = anhydroglucose unit",
                                   "storage": _A3F_GEN, "cas": "9004-34-6"},
})
DENSITY_FILL["lactose_monohydrate"] = (1536.6, {"database": "literature", "url": "https://doi.org/10.3390/pharmaceutics15030884",
    "heading": "true density", "depositor": "Pharmaceutics 15 (2023) 884, Table 2 (CC BY)", "record_name": "lactose carrier (LAC), true density",
    "reference_number": None, "accessed": "2026-10-28", "text": "1.5366 g/cm3",
    "note": "PubChem has no density record for CID 104938; the measured true density of the lactose carrier of the Mini-Glatt study (Glatt library "
            "record core_mg_lactose_yeast_carrier) -"})


# ---------------------------------------------------------------- material world (2026-10-28): the oil of the TD-NMR fat/water bridge
# (bruker_minispecmq20: oil and water told apart by their T2; relaxation data in assets/reactions/spectral_library/td_nmr_relaxation.json)
NEW_MIXTURES.update({
    "olive_oil": {"name_zh": "特级初榨橄榄油", "formula": "C57H104O6 (triolein, model of the triacylglycerol mixture)", "phase": "liquid",
                  "composition": "extra virgin olive oil: triacylglycerols, fatty acids C18:1 (oleic) 55.0-83.0 %, C18:2 3.5-21.0 %, C16:0 7.5-20.0 % "
                                 "(Codex CXS 33-1981 rev. 2015, fatty acid composition table p. 3); free acidity at most 0.8 g / 100 g as oleic acid",
                  "density_kg_m3": 911.4, "molar_mass_kg_mol": 0.88543, "cas": "8001-25-0",
                  "source": "Codex Alimentarius CXS 33-1981 (Standard for olive oils and olive pomace oils, rev. 2015), Appendix: relative density "
                            "(20 C / water at 20 C) 0.910-0.916 -> 0.913 x 998.2 kg/m3 = 911.4 kg/m3 "
                            "(https://www.fao.org/input/download/standards/88/CXS_033e_2015.pdf); molar mass of triolein C57H104O6 (PubChem CID 5497163) "
                            "as the model of the triacylglycerols (HSDB TRIOLEIN: 'Insoluble in water', density 0.915 at 15 C)",
                  "added_for": "molecular spectroscopy bridges (2026-10-28): TD-NMR fat/water on the minispec mq20",
                  "note": "edible oil; the fat of the TD-NMR fat/water determination (minispec mq20: T1 110.7 ms, T2 96.3 ms at 25 C, Okay 2023); "
                          "insoluble in water (HSDB, triolein)",
                  "boiling_point_note": "triacylglycerols have no normal boiling point: they are not volatile and decompose on strong heating "
                                        "(no evaporation in the world)",
                  "viscosity_note": "not set (no PubChem record for the mixture); about 60 mPa s at 25 C for olive oil is quoted in Okay, Food Anal. "
                                    "Methods 2023 (doi:10.1007/s12161-023-02520-6) from the literature - not used by the world",
                  "storage": ("general", [], None, "edible oil kept closed at room temperature away from light (assumption: no storage-relevant "
                                                   "hazard classification; not a PubChem compound)")},
})

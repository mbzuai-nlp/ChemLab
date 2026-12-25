"""Elements of the material world: formula -> element amounts, dissolved ionic forms, average and exact
masses, natural isotopic abundances.  A shared helper for the elemental and quantitative analyzers (ICP-OES/MS, AAS, XRF, TOC,
AOX, O/N/H, Hg, nutrients, Orbitrap, IRMS) and the digestion model (world/digestion.py).  Interface: round5/api/elements.md.

Data (every value cited):
* ATOMIC_WEIGHT - standard atomic weights, CIAAW 2021: T. Prohaska et al., "Standard atomic weights of the elements 2021 (IUPAC
  Technical Report)", Pure Appl. Chem. 94 (2022) 573-600, abridged values to five significant figures (Table 2 there; also
  ciaaw.org/atomic-weights.htm); for the elements with an interval (H, Li, B, C, N, O, Mg, Si, S, Cl, Ar, Br, Tl, Pb) the abridged
  conventional value is used.  These are what a molar mass (g/mol) of a formula is made of.
* ISOTOPES - per element (Z, ((A, relative atomic mass in u, representative isotopic abundance as an amount fraction), ...)).  Masses
  from the Atomic Mass Evaluation (AME2020: M. Wang et al., Chin. Phys. C 45 (2021) 030003) and the IUPAC representative isotopic
  compositions (J. Meija et al., "Isotopic compositions of the elements 2013 (IUPAC Technical Report)", Pure Appl. Chem. 88 (2016)
  293-306; CIAAW, ciaaw.org/isotopic-abundances.htm), both as tabulated by NIST Standard Reference Database 144 (J. S. Coursey et
  al., "Atomic Weights and Isotopic Compositions with Relative Atomic Masses", nist.gov/pml/atomic-weights-and-isotopic-
  compositions-relative-atomic-masses); transcribed here from the molmass 2026.1.8 package data (C. Gohlke, BSD-3), which carries
  that NIST table.  Elements without a natural isotopic composition (Tc, Pm, Po, At, Rn, Fr, Ra, Ac) are left out.  The
  representative composition is what the world's matter has: the world carries no isotope variation (isotope-ratio deltas:
  world/bridges_quant.py, isoprime precisION).
* ELECTRON_MASS_U - CODATA 2018 (E. Tiesinga et al., Rev. Mod. Phys. 93 (2021) 025010): 5.48579909065e-4 u.

Formula -> composition (``parse_formula``, ``composition``): the substance's ``formula`` in assets/reactions/substances.json is
read as written (condensed structural formulas like CH3COOC2H5, parentheses and brackets with multipliers, hydrates with a middle
dot, a state suffix (g)/(aq), stereo prefixes (E)-/(Z)-, bond signs = and #, ionic charges and spaces, a polymer repeat unit
"(C5H8O2)n" = one repeat unit, which is what the table's molar mass of a bulk polymer is; a polymer whose table molar mass is a chain's
(a GPC standard's Mn) gets M / M(repeat unit) repeat units per formula unit, end groups neglected).  A formula that is a description (a
dispersion, a protein ladder, a buffer) has no composition (None; ``unassigned`` lists them).  Celite 545 is taken as SiO2, its
table formula (the minor oxides of the real diatomite are not modelled, stated).  ``check_table`` compares every formula's molar
mass with the table's (tests_world/test_bridge_quant.py).

Element amounts of matter (``element_kg``, ``container_elements``): mass fraction of an element in a substance = n_el Ar(el) /
M(formula); a parcel's element mass is the sum over its substances, so element masses add up to the substance mass (mass is
conserved).  ``part`` picks the matter: 'all' (the ledger), 'condensed', 'liquid' (the liquid phase with what is dissolved in it,
ledger.Container.phases), 'dissolved' (the solutes of the liquid phase: everything in it that is not itself a liquid solvent),
'solid' (undissolved solid), 'gas'.

Dissolved ionic forms (``ions``, ``dissolved_species``): in an aqueous liquid (water more than half of the liquid, the ledger's own
rule) strong electrolytes are fully dissociated (dilute-solution textbook convention; activity, ion pairing and complexation are
not modelled, stated): the table ION_FORMS, else an automatic split of a metal (or ammonium) salt of a common anion (``auto_ions``:
the anion list ANIONS, the cation charge from the charge balance, accepted when it is one of the metal's common oxidation states
COMMON_CHARGES).  Weak acids and bases (WEAK) are split by their pKa (supplement material_properties.json, the same values the
world's partition uses) at a pH the caller gives (e.g. bridges_fllex.aqueous_pH); without a pH they are reported undissociated.  In a
mainly organic liquid nothing is dissociated.  Hydrate water joins the solvent.  Ion names are '<formula>^<charge>': 'Na^+',
'Cu^2+', 'SO4^2-', 'NO3^-', 'NH4^+', 'H2PO4^-'; ``ion_charge`` and ``ion_composition`` read them back.

Exact masses (``monoisotopic_mass``, ``ion_mz``, ``isotope_pattern``): the monoisotopic mass uses the most abundant isotope of each
element; an ion's m/z = (M + added - removed - z m_e) / |z|; the isotope pattern is the exact convolution of the element
distributions, merging peaks closer than ``merge_u`` and pruning below ``min_abundance`` (the pruned remainder is reported).
"""
import math
import re
from functools import lru_cache

ELECTRON_MASS_U = 5.48579909065e-4      # CODATA 2018 (module doc)
AVOGADRO = 6.02214076e23                # SI 2019 exact

# ---------------------------------------------------------------- CIAAW 2021 standard atomic weights, abridged (module doc)
ATOMIC_WEIGHT = {
    'H': 1.0080, 'He': 4.0026, 'Li': 6.94, 'Be': 9.0122, 'B': 10.81, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'F': 18.998,
    'Ne': 20.180, 'Na': 22.990, 'Mg': 24.305, 'Al': 26.982, 'Si': 28.085, 'P': 30.974, 'S': 32.06, 'Cl': 35.45, 'Ar': 39.95,
    'K': 39.098, 'Ca': 40.078, 'Sc': 44.956, 'Ti': 47.867, 'V': 50.942, 'Cr': 51.996, 'Mn': 54.938, 'Fe': 55.845, 'Co': 58.933,
    'Ni': 58.693, 'Cu': 63.546, 'Zn': 65.38, 'Ga': 69.723, 'Ge': 72.630, 'As': 74.922, 'Se': 78.971, 'Br': 79.904,
    'Kr': 83.798, 'Rb': 85.468, 'Sr': 87.62, 'Y': 88.906, 'Zr': 91.222, 'Nb': 92.906, 'Mo': 95.95, 'Ru': 101.07, 'Rh': 102.91,
    'Pd': 106.42, 'Ag': 107.87, 'Cd': 112.41, 'In': 114.82, 'Sn': 118.71, 'Sb': 121.76, 'Te': 127.60, 'I': 126.90,
    'Xe': 131.29, 'Cs': 132.91, 'Ba': 137.33, 'La': 138.91, 'Ce': 140.12, 'Pr': 140.91, 'Nd': 144.24, 'Sm': 150.36,
    'Eu': 151.96, 'Gd': 157.25, 'Tb': 158.93, 'Dy': 162.50, 'Ho': 164.93, 'Er': 167.26, 'Tm': 168.93, 'Yb': 173.05,
    'Lu': 174.97, 'Hf': 178.49, 'Ta': 180.95, 'W': 183.84, 'Re': 186.21, 'Os': 190.23, 'Ir': 192.22, 'Pt': 195.08,
    'Au': 196.97, 'Hg': 200.59, 'Tl': 204.38, 'Pb': 207.2, 'Bi': 208.98, 'Th': 232.04, 'Pa': 231.04, 'U': 238.03,
}

# ---------------------------------------------------------------- isotopes: (Z, ((A, mass_u, abundance), ...)) (module doc)
ISOTOPES = {
    'H': (1, ((1, 1.00782503223, 0.999885), (2, 2.01410177812, 0.000115))),
    'He': (2, ((3, 3.0160293201, 1.34e-06), (4, 4.00260325413, 0.99999866))),
    'Li': (3, ((6, 6.0151228874, 0.0759), (7, 7.0160034366, 0.9241))),
    'Be': (4, ((9, 9.012183065, 1.0),)),
    'B': (5, ((10, 10.01293695, 0.199), (11, 11.00930536, 0.801))),
    'C': (6, ((12, 12.0, 0.9893), (13, 13.00335483507, 0.0107))),
    'N': (7, ((14, 14.00307400443, 0.99636), (15, 15.00010889888, 0.00364))),
    'O': (8, ((16, 15.99491461957, 0.99757), (17, 16.9991317565, 0.00038), (18, 17.99915961286, 0.00205))),
    'F': (9, ((19, 18.99840316273, 1.0),)),
    'Ne': (10, ((20, 19.9924401762, 0.9048), (21, 20.993846685, 0.0027), (22, 21.991385114, 0.0925))),
    'Na': (11, ((23, 22.989769282, 1.0),)),
    'Mg': (12, ((24, 23.985041697, 0.7899), (25, 24.985836976, 0.1), (26, 25.982592968, 0.1101))),
    'Al': (13, ((27, 26.98153853, 1.0),)),
    'Si': (14, ((28, 27.97692653465, 0.92223), (29, 28.9764946649, 0.04685), (30, 29.973770136, 0.03092))),
    'P': (15, ((31, 30.97376199842, 1.0),)),
    'S': (16, ((32, 31.9720711744, 0.9499), (33, 32.9714589098, 0.0075), (34, 33.967867004, 0.0425), (36, 35.96708071, 0.0001))),
    'Cl': (17, ((35, 34.968852682, 0.7576), (37, 36.965902602, 0.2424))),
    'Ar': (18, ((36, 35.967545105, 0.003336), (38, 37.96273211, 0.000629), (40, 39.9623831237, 0.996035))),
    'K': (19, ((39, 38.9637064864, 0.932581), (40, 39.963998166, 0.000117), (41, 40.9618252579, 0.067302))),
    'Ca': (20, ((40, 39.962590863, 0.96941), (42, 41.95861783, 0.00647), (43, 42.95876644, 0.00135), (44, 43.95548156, 0.02086), (46, 45.953689, 4e-05), (48, 47.95252276, 0.00187))),
    'Sc': (21, ((45, 44.95590828, 1.0),)),
    'Ti': (22, ((46, 45.95262772, 0.0825), (47, 46.95175879, 0.0744), (48, 47.94794198, 0.7372), (49, 48.94786568, 0.0541), (50, 49.94478689, 0.0518))),
    'V': (23, ((50, 49.94715601, 0.0025), (51, 50.94395704, 0.9975))),
    'Cr': (24, ((50, 49.94604183, 0.04345), (52, 51.94050623, 0.83789), (53, 52.94064815, 0.09501), (54, 53.93887916, 0.02365))),
    'Mn': (25, ((55, 54.93804391, 1.0),)),
    'Fe': (26, ((54, 53.93960899, 0.05845), (56, 55.93493633, 0.91754), (57, 56.93539284, 0.02119), (58, 57.93327443, 0.00282))),
    'Co': (27, ((59, 58.93319429, 1.0),)),
    'Ni': (28, ((58, 57.93534241, 0.68077), (60, 59.93078588, 0.26223), (61, 60.93105557, 0.011399), (62, 61.92834537, 0.036346), (64, 63.92796682, 0.009255))),
    'Cu': (29, ((63, 62.92959772, 0.6915), (65, 64.9277897, 0.3085))),
    'Zn': (30, ((64, 63.92914201, 0.4917), (66, 65.92603381, 0.2773), (67, 66.92712775, 0.0404), (68, 67.92484455, 0.1845), (70, 69.9253192, 0.0061))),
    'Ga': (31, ((69, 68.9255735, 0.60108), (71, 70.92470258, 0.39892))),
    'Ge': (32, ((70, 69.92424875, 0.2057), (72, 71.922075826, 0.2745), (73, 72.923458956, 0.0775), (74, 73.921177761, 0.365), (76, 75.921402726, 0.0773))),
    'As': (33, ((75, 74.92159457, 1.0),)),
    'Se': (34, ((74, 73.922475934, 0.0089), (76, 75.919213704, 0.0937), (77, 76.919914154, 0.0763), (78, 77.91730928, 0.2377), (80, 79.9165218, 0.4961), (82, 81.9166995, 0.0873))),
    'Br': (35, ((79, 78.9183376, 0.5069), (81, 80.9162897, 0.4931))),
    'Kr': (36, ((78, 77.92036494, 0.00355), (80, 79.91637808, 0.02286), (82, 81.91348273, 0.11593), (83, 82.91412716, 0.115), (84, 83.9114977282, 0.56987), (86, 85.9106106269, 0.17279))),
    'Rb': (37, ((85, 84.9117897379, 0.7217), (87, 86.909180531, 0.2783))),
    'Sr': (38, ((84, 83.9134191, 0.0056), (86, 85.9092606, 0.0986), (87, 86.9088775, 0.07), (88, 87.9056125, 0.8258))),
    'Y': (39, ((89, 88.9058403, 1.0),)),
    'Zr': (40, ((90, 89.9046977, 0.5145), (91, 90.9056396, 0.1122), (92, 91.9050347, 0.1715), (94, 93.9063108, 0.1738), (96, 95.9082714, 0.028))),
    'Nb': (41, ((93, 92.906373, 1.0),)),
    'Mo': (42, ((92, 91.90680796, 0.1453), (94, 93.9050849, 0.0915), (95, 94.90583877, 0.1584), (96, 95.90467612, 0.1667), (97, 96.90601812, 0.096), (98, 97.90540482, 0.2439), (100, 99.9074718, 0.0982))),
    'Ru': (44, ((96, 95.90759025, 0.0554), (98, 97.9052868, 0.0187), (99, 98.9059341, 0.1276), (100, 99.9042143, 0.126), (101, 100.9055769, 0.1706), (102, 101.9043441, 0.3155), (104, 103.9054275, 0.1862))),
    'Rh': (45, ((103, 102.905498, 1.0),)),
    'Pd': (46, ((102, 101.9056022, 0.0102), (104, 103.9040305, 0.1114), (105, 104.9050796, 0.2233), (106, 105.9034804, 0.2733), (108, 107.9038916, 0.2646), (110, 109.9051722, 0.1172))),
    'Ag': (47, ((107, 106.9050916, 0.51839), (109, 108.9047553, 0.48161))),
    'Cd': (48, ((106, 105.9064599, 0.0125), (108, 107.9041834, 0.0089), (110, 109.90300661, 0.1249), (111, 110.90418287, 0.128), (112, 111.90276287, 0.2413), (113, 112.90440813, 0.1222), (114, 113.90336509, 0.2873), (116, 115.90476315, 0.0749))),
    'In': (49, ((113, 112.90406184, 0.0429), (115, 114.903878776, 0.9571))),
    'Sn': (50, ((112, 111.90482387, 0.0097), (114, 113.9027827, 0.0066), (115, 114.903344699, 0.0034), (116, 115.9017428, 0.1454), (117, 116.90295398, 0.0768), (118, 117.90160657, 0.2422), (119, 118.90331117, 0.0859), (120, 119.90220163, 0.3258), (122, 121.9034438, 0.0463), (124, 123.9052766, 0.0579))),
    'Sb': (51, ((121, 120.903812, 0.5721), (123, 122.9042132, 0.4279))),
    'Te': (52, ((120, 119.9040593, 0.0009), (122, 121.9030435, 0.0255), (123, 122.9042698, 0.0089), (124, 123.9028171, 0.0474), (125, 124.9044299, 0.0707), (126, 125.9033109, 0.1884), (128, 127.90446128, 0.3174), (130, 129.906222748, 0.3408))),
    'I': (53, ((127, 126.9044719, 1.0),)),
    'Xe': (54, ((124, 123.905892, 0.000952), (126, 125.9042983, 0.00089), (128, 127.903531, 0.019102), (129, 128.9047808611, 0.264006), (130, 129.903509349, 0.04071), (131, 130.90508406, 0.212324), (132, 131.9041550856, 0.269086), (134, 133.90539466, 0.104357), (136, 135.907214484, 0.088573))),
    'Cs': (55, ((133, 132.905451961, 1.0),)),
    'Ba': (56, ((130, 129.9063207, 0.00106), (132, 131.9050611, 0.00101), (134, 133.90450818, 0.02417), (135, 134.90568838, 0.06592), (136, 135.90457573, 0.07854), (137, 136.90582714, 0.11232), (138, 137.905247, 0.71698))),
    'La': (57, ((138, 137.9071149, 0.0008881), (139, 138.9063563, 0.9991119))),
    'Ce': (58, ((136, 135.90712921, 0.00185), (138, 137.905991, 0.00251), (140, 139.9054431, 0.8845), (142, 141.9092504, 0.11114))),
    'Pr': (59, ((141, 140.9076576, 1.0),)),
    'Nd': (60, ((142, 141.907729, 0.27152), (143, 142.90982, 0.12174), (144, 143.910093, 0.23798), (145, 144.9125793, 0.08293), (146, 145.9131226, 0.17189), (148, 147.9168993, 0.05756), (150, 149.9209022, 0.05638))),
    'Sm': (62, ((144, 143.9120065, 0.0307), (147, 146.9149044, 0.1499), (148, 147.9148292, 0.1124), (149, 148.9171921, 0.1382), (150, 149.9172829, 0.0738), (152, 151.9197397, 0.2675), (154, 153.9222169, 0.2275))),
    'Eu': (63, ((151, 150.9198578, 0.4781), (153, 152.921238, 0.5219))),
    'Gd': (64, ((152, 151.9197995, 0.002), (154, 153.9208741, 0.0218), (155, 154.9226305, 0.148), (156, 155.9221312, 0.2047), (157, 156.9239686, 0.1565), (158, 157.9241123, 0.2484), (160, 159.9270624, 0.2186))),
    'Tb': (65, ((159, 158.9253547, 1.0),)),
    'Dy': (66, ((156, 155.9242847, 0.00056), (158, 157.9244159, 0.00095), (160, 159.9252046, 0.02329), (161, 160.9269405, 0.18889), (162, 161.9268056, 0.25475), (163, 162.9287383, 0.24896), (164, 163.9291819, 0.2826))),
    'Ho': (67, ((165, 164.9303288, 1.0),)),
    'Er': (68, ((162, 161.9287884, 0.00139), (164, 163.9292088, 0.01601), (166, 165.9302995, 0.33503), (167, 166.9320546, 0.22869), (168, 167.9323767, 0.26978), (170, 169.9354702, 0.1491))),
    'Tm': (69, ((169, 168.9342179, 1.0),)),
    'Yb': (70, ((168, 167.9338896, 0.00123), (170, 169.9347664, 0.02982), (171, 170.9363302, 0.1409), (172, 171.9363859, 0.2168), (173, 172.9382151, 0.16103), (174, 173.9388664, 0.32026), (176, 175.9425764, 0.12996))),
    'Lu': (71, ((175, 174.9407752, 0.97401), (176, 175.9426897, 0.02599))),
    'Hf': (72, ((174, 173.9400461, 0.0016), (176, 175.9414076, 0.0526), (177, 176.9432277, 0.186), (178, 177.9437058, 0.2728), (179, 178.9458232, 0.1362), (180, 179.946557, 0.3508))),
    'Ta': (73, ((180, 179.9474648, 0.0001201), (181, 180.9479958, 0.9998799))),
    'W': (74, ((180, 179.9467108, 0.0012), (182, 181.94820394, 0.265), (183, 182.95022275, 0.1431), (184, 183.95093092, 0.3064), (186, 185.9543628, 0.2843))),
    'Re': (75, ((185, 184.9529545, 0.374), (187, 186.9557501, 0.626))),
    'Os': (76, ((184, 183.9524885, 0.0002), (186, 185.953835, 0.0159), (187, 186.9557474, 0.0196), (188, 187.9558352, 0.1324), (189, 188.9581442, 0.1615), (190, 189.9584437, 0.2626), (192, 191.961477, 0.4078))),
    'Ir': (77, ((191, 190.9605893, 0.373), (193, 192.9629216, 0.627))),
    'Pt': (78, ((190, 189.9599297, 0.00012), (192, 191.9610387, 0.00782), (194, 193.9626809, 0.3286), (195, 194.9647917, 0.3378), (196, 195.96495209, 0.2521), (198, 197.9678949, 0.07356))),
    'Au': (79, ((197, 196.96656879, 1.0),)),
    'Hg': (80, ((196, 195.9658326, 0.0015), (198, 197.9667686, 0.0997), (199, 198.96828064, 0.1687), (200, 199.96832659, 0.231), (201, 200.97030284, 0.1318), (202, 201.9706434, 0.2986), (204, 203.97349398, 0.0687))),
    'Tl': (81, ((203, 202.9723446, 0.2952), (205, 204.9744278, 0.7048))),
    'Pb': (82, ((204, 203.973044, 0.014), (206, 205.9744657, 0.241), (207, 206.9758973, 0.221), (208, 207.9766525, 0.524))),
    'Bi': (83, ((209, 208.9803991, 1.0),)),
    'Th': (90, ((232, 232.0380558, 1.0),)),
    'Pa': (91, ((231, 231.0358842, 1.0),)),
    'U': (92, ((234, 234.0409523, 5.4e-05), (235, 235.0439301, 0.007204), (238, 238.0507884, 0.992742))),
}

NO_NATURAL_COMPOSITION = ('Tc', 'Pm', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac')   # left out of ISOTOPES (module doc)

NOBLE_GASES = frozenset(('He', 'Ne', 'Ar', 'Kr', 'Xe'))
HALOGENS = frozenset(('F', 'Cl', 'Br', 'I'))
NONMETALS = frozenset(('H', 'C', 'N', 'O', 'P', 'S', 'Se'))
METALLOIDS = frozenset(('B', 'Si', 'Ge', 'As', 'Sb', 'Te'))   # the six elements commonly so called (IUPAC Red Book does not define
                                                            # the class; this is the usual textbook list, stated)


class FormulaError(ValueError):
    pass


def element_class(el):
    """'noble_gas' | 'halogen' | 'nonmetal' | 'metalloid' | 'metal' (the usual textbook classes; METALLOIDS note)."""
    if el not in ATOMIC_WEIGHT:
        raise KeyError('unknown element %r' % el)
    if el in NOBLE_GASES:
        return 'noble_gas'
    if el in HALOGENS:
        return 'halogen'
    if el in NONMETALS:
        return 'nonmetal'
    if el in METALLOIDS:
        return 'metalloid'
    return 'metal'


def is_metal(el):
    return element_class(el) == 'metal'


def atomic_weight(el):
    """Standard atomic weight (g/mol), CIAAW 2021 abridged."""
    try:
        return ATOMIC_WEIGHT[el]
    except KeyError:
        raise KeyError('unknown element %r' % el) from None


def isotopes(el):
    """[(mass number A, mass in u, representative abundance)] in order of A; [] for an element without a natural composition."""
    rec = ISOTOPES.get(el)
    return list(rec[1]) if rec else []


def atomic_number(el):
    rec = ISOTOPES.get(el)
    if rec:
        return rec[0]
    raise KeyError('no isotope record for %r' % el)


@lru_cache(maxsize=None)
def most_abundant_isotope(el):
    """(A, mass_u, abundance) of the most abundant isotope."""
    iso = isotopes(el)
    if not iso:
        raise KeyError('%s has no natural isotopic composition' % el)
    return max(iso, key=lambda t: t[2])


def isotope_abundance(el, A):
    for a, _, x in isotopes(el):
        if a == A:
            return x
    return 0.0


def isotope_mass(el, A):
    for a, m, _ in isotopes(el):
        if a == A:
            return m
    raise KeyError('%s-%d is not a natural isotope in the table' % (el, A))


def isotope_ratio(el, A_num, A_den):
    """Amount ratio n(A_num)/n(A_den) of the representative composition (e.g. ('C', 13, 12) = 0.0108157)."""
    den = isotope_abundance(el, A_den)
    if den <= 0:
        raise KeyError('%s-%d is not a natural isotope in the table' % (el, A_den))
    return isotope_abundance(el, A_num) / den


# ---------------------------------------------------------------- formula parsing (module doc)
_PREFIX_RE = re.compile(r'^\((?:E|Z|R|S|cis|trans)\)-')
_STATE_RE = re.compile(r'\((?:g|l|s|aq)\)$')
_HYDRATE_SPLIT_RE = re.compile(r'[·•⋅*]|(?<=[A-Za-z\)\]])\.(?=[0-9]*\.?[0-9]*[A-Z(])')
_DROP_RE = re.compile(r'[\s=#≡−–+\-]')   # spaces, bond signs (= # ≡), charge signs (+ - − –)
_TOKEN_RE = re.compile(r'([A-Z][a-z]?)|(\d+(?:\.\d+)?)|([\(\[\{])|([\)\]\}])')


def _merge(into, comp, k=1.0):
    for el, n in comp.items():
        into[el] = into.get(el, 0) + n * k
    return into


def _clean(comp):
    out = {}
    for el, n in comp.items():
        if abs(n) < 1e-12:
            continue
        out[el] = int(round(n)) if abs(n - round(n)) < 1e-9 else n
    return out


def _parse_simple(text):
    """One part (no hydrate dot): element symbols, counts, nested groups with multipliers."""
    stack = [{}]
    pos = 0
    last = None          # what a following count multiplies: ('el', symbol) | ('grp', comp)
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise FormulaError('cannot read %r at %r' % (text, text[pos:]))
        sym, num, opn, cls = m.groups()
        pos = m.end()
        if sym:
            if sym not in ATOMIC_WEIGHT:
                raise FormulaError('%r in %r is not an element symbol' % (sym, text))
            stack[-1][sym] = stack[-1].get(sym, 0) + 1
            last = ('el', sym)
        elif num:
            k = float(num)
            if last is None:
                raise FormulaError('a count without an element in %r' % text)
            if last[0] == 'el':
                stack[-1][last[1]] += k - 1
            else:
                _merge(stack[-1], last[1], k - 1)
            last = None
        elif opn:
            stack.append({})
            last = None
        else:
            if len(stack) == 1:
                raise FormulaError('unbalanced brackets in %r' % text)
            grp = stack.pop()
            _merge(stack[-1], grp)
            last = ('grp', grp)
    if len(stack) != 1:
        raise FormulaError('unbalanced brackets in %r' % text)
    return stack[0]


def _normalise(text):
    t = (text or '').strip()
    t = _PREFIX_RE.sub('', t)
    t = _STATE_RE.sub('', t)
    if re.search(r'\)n$', t):                 # polymer repeat unit: "(C5H8O2)n" = one repeat unit
        t = t[:-1]
    return t


def parse_parts(text):
    """[(coefficient, {element: count})] of the parts of a formula separated by a hydrate dot (the first part has coefficient 1)."""
    t = _normalise(text)
    if not t:
        raise FormulaError('empty formula')
    out = []
    for i, part in enumerate(_HYDRATE_SPLIT_RE.split(t)):
        part = _DROP_RE.sub('', part)
        if not part:
            continue
        k = 1.0
        m = re.match(r'^(\d+(?:\.\d+)?)(?=[A-Z(\[])', part)
        if m and i > 0:
            k = float(m.group(1))
            part = part[m.end():]
        out.append((k, _parse_simple(part)))
    if not out:
        raise FormulaError('no formula in %r' % text)
    return out


def parse_formula(text):
    """{element: count} of a formula as written (module doc).  Raises FormulaError when it is not a formula."""
    comp = {}
    for k, c in parse_parts(text):
        _merge(comp, c, k)
    return _clean(comp)


def formula_string(comp):
    """Hill-order formula of a composition (C, H first, then alphabetical; alphabetical when there is no C)."""
    comp = _comp(comp)
    keys = sorted(comp)
    if 'C' in comp:
        keys = ['C'] + (['H'] if 'H' in comp else []) + [k for k in keys if k not in ('C', 'H')]

    def n(k):
        v = comp[k]
        return '' if v == 1 else ('%d' % v if float(v).is_integer() else '%g' % v)
    return ''.join(k + n(k) for k in keys)


# ---------------------------------------------------------------- substances -> composition
# Substances whose table formula is a description: composition by a stated reading, else None (module doc).
OVERRIDES = {
    'celite_545': ('SiO2', 'table formula "SiO2 (flux-calcined diatomaceous earth)"; minor oxides of the real diatomite not '
                           'modelled (stated)'),
}
_REGISTERED = {}        # sid -> {'composition': {el: n}, 'ions': ({ion: n}, water) | None, 'source': str}


def register(sid, composition=None, ions=None, water=0, source=''):
    """Composition (formula string or {el: n}) and/or dissolved ionic forms ({ion: n} per formula unit, plus ``water`` molecules of
    hydrate water) for a substance whose table formula cannot be read or whose ions the tables do not know (e.g. a digestion
    product added by another agent).  Call at the end of a module (it changes only this module's tables); ``source`` names the
    citation.  Composition and ions are checked against each other (element balance and zero net charge)."""
    rec = dict(_REGISTERED.get(sid) or {})
    if composition is not None:
        rec['composition'] = _comp(composition)
    if ions is not None:
        rec['ions'] = (dict(ions), water)
    rec['source'] = source or rec.get('source', '')
    old = _REGISTERED.get(sid)
    _REGISTERED[sid] = rec
    _clear_caches()
    problem = _ion_balance_problem(sid, *rec['ions']) if rec.get('ions') is not None else ''
    if problem:                                     # refused: the tables stay as they were
        if old is None:
            _REGISTERED.pop(sid, None)
        else:
            _REGISTERED[sid] = old
        _clear_caches()
        raise FormulaError('register(%s): %s' % (sid, problem))
    return rec


def _clear_caches():
    composition_of.cache_clear()
    _fractions.cache_clear()
    _ions_cached.cache_clear()


def _table():
    from . import substances as S
    return S.table()


@lru_cache(maxsize=None)
def composition_of(sid):
    """{element: count} per formula unit of substance ``sid`` (substances.json formula, OVERRIDES, ``register``), or None when the
    formula is a description.  Cached; do not modify the returned dict."""
    reg = _REGISTERED.get(sid)
    if reg and reg.get('composition'):
        return reg['composition']
    if sid in OVERRIDES:
        return parse_formula(OVERRIDES[sid][0])
    rec = _table().get(sid)
    if rec is None:
        raise KeyError('substance %r is not in substances.json' % sid)
    f = rec.get('formula')
    if not f:
        return None
    mm = rec.get('molar_mass_kg_mol')
    f = f.strip()
    if re.search(r'\s+n$', f):                            # "(C3H4O2)0.5(C2H2O2)0.5 n": a copolymer repeat unit
        f = '(%s)n' % re.sub(r'\s+n$', '', f)
    inner = re.fullmatch(r'([^()]*)\(([^()]+)\)n([^()]*)', f)
    if inner and inner.group(1) + inner.group(3) and mm:  # "HO(C2H4O)nH" (PEG): end groups + n repeat units from the table's M
        try:
            ends, unit = parse_formula(inner.group(1) + inner.group(3)), parse_formula(inner.group(2))
        except FormulaError:
            return None
        k = (1000.0 * float(mm) - molar_mass_g_mol(ends)) / molar_mass_g_mol(unit)
        return _clean(_merge(dict(ends), unit, k)) if k > 0 else None
    try:
        comp = parse_formula(f)
    except FormulaError:
        return None
    if re.search(r'\)n\s*$', f.strip()) and mm:              # a polymer whose table molar mass is the chain's (a GPC standard's
        k = 1000.0 * float(mm) / molar_mass_g_mol(comp)      # Mn): repeat units per chain, end groups neglected (stated)
        if k > 1.5:
            comp = _clean({el: n * k for el, n in comp.items()})
    return comp


def composition(sid):
    """A copy of composition_of(sid) (None when unknown)."""
    c = composition_of(sid)
    return dict(c) if c is not None else None


def unassigned():
    """{sid: formula text} of the table's substances without a composition."""
    return {sid: rec.get('formula') for sid, rec in _table().items() if composition_of(sid) is None}


def _comp(x):
    if isinstance(x, dict):
        return _clean(x)
    if isinstance(x, str):
        return parse_formula(x)
    raise TypeError('composition must be a dict or a formula string, not %r' % (x,))


def molar_mass_g_mol(comp):
    """Molar mass (g/mol) of a composition (dict or formula string) from CIAAW 2021 standard atomic weights."""
    return sum(n * atomic_weight(el) for el, n in _comp(comp).items())


@lru_cache(maxsize=None)
def _fractions(sid):
    c = composition_of(sid)
    if not c:
        return None
    M = sum(n * atomic_weight(el) for el, n in c.items())
    return {el: n * atomic_weight(el) / M for el, n in c.items()}


def mass_fractions(sid):
    """{element: mass fraction} of substance ``sid`` (sums to 1), or None when its composition is unknown."""
    f = _fractions(sid)
    return dict(f) if f else None


def check_table(tol=0.003):
    """[(sid, formula, table g/mol, formula g/mol)] where the formula's molar mass differs from the table's by more than ``tol``
    (relative); substances without a table molar mass or composition are skipped (``unassigned``)."""
    bad = []
    for sid, rec in _table().items():
        c = composition_of(sid)
        mm = rec.get('molar_mass_kg_mol')
        if not c or not mm:
            continue
        m = molar_mass_g_mol(c)
        if abs(m / (1000.0 * mm) - 1.0) > tol:
            bad.append((sid, rec.get('formula'), 1000.0 * mm, m))
    return bad


# ---------------------------------------------------------------- matter -> element amounts
def element_kg(parcel):
    """{element: kg} in a parcel {sid: kg}.  Substances without a composition are skipped (see ``unassigned_kg``)."""
    out = {}
    for sid, kg in parcel.items():
        f = _fractions(sid)
        if not f or kg <= 0:
            continue
        for el, w in f.items():
            out[el] = out.get(el, 0.0) + kg * w
    return out


def element_mol(parcel):
    """{element: mol} in a parcel {sid: kg}."""
    return {el: kg * 1000.0 / atomic_weight(el) for el, kg in element_kg(parcel).items()}


def unassigned_kg(parcel):
    """{sid: kg} of a parcel's substances without a composition."""
    return {sid: kg for sid, kg in parcel.items() if kg > 0 and not _fractions(sid)}


def is_solvent(sid, T_K):
    """A liquid-phase species that is itself a liquid (table phase 'liquid' and filed 'liquid' at T) - not a solute."""
    from . import substances as S
    return _table()[sid].get('phase') == 'liquid' and S.ledger_phase(sid, T_K) == 'liquid'


def solvents(liquid, T_K):
    """The solvent species of a liquid phase {sid: kg}: water alone when the liquid is aqueous (``is_aqueous``: methanol or acetic
    acid in water are solutes), else every species that is itself a liquid (``is_solvent``)."""
    if is_aqueous(liquid):
        return {'water'}
    return {sid for sid in liquid if is_solvent(sid, T_K)}


def parts(c):
    """{'all', 'condensed', 'liquid', 'dissolved', 'solid', 'gas'} -> {sid: kg} of container ``c`` (module doc)."""
    liquid, solid, gas = c.phases()
    solv = solvents(liquid, c.temperature_K)
    dissolved = {sid: kg for sid, kg in liquid.items() if sid not in solv}
    condensed = dict(liquid)
    for sid, kg in solid.items():
        condensed[sid] = condensed.get(sid, 0.0) + kg
    return {'all': dict(c.masses), 'condensed': condensed, 'liquid': liquid, 'dissolved': dissolved, 'solid': solid, 'gas': gas}


def container_elements(c, part='all', unit='kg'):
    """{element: amount} in ``part`` of container ``c`` ('all' | 'condensed' | 'liquid' | 'dissolved' | 'solid' | 'gas');
    unit 'kg' | 'g' | 'mol'."""
    parcel = parts(c)[part] if part != 'all' else dict(c.masses)
    kg = element_kg(parcel)
    if unit == 'kg':
        return kg
    if unit == 'g':
        return {el: v * 1e3 for el, v in kg.items()}
    if unit == 'mol':
        return {el: v * 1000.0 / atomic_weight(el) for el, v in kg.items()}
    raise ValueError('unit must be kg, g or mol')


def liquid_concentrations(c, unit='mg/L'):
    """{element: concentration} of everything in the liquid phase of ``c`` (dissolved and solvent alike): 'mg/L' or 'ug/L' per
    litre of liquid phase (ledger.Container.liquid_volume_phase_m3), 'mg/kg' per kg of liquid phase; {} without liquid."""
    liquid, _, _ = c.phases()
    els = element_kg(liquid)
    if unit in ('mg/L', 'ug/L'):
        v_l = c.liquid_volume_phase_m3() * 1e3
        if v_l <= 0:
            return {}
        k = 1e6 if unit == 'mg/L' else 1e9
        return {el: kg * k / v_l for el, kg in els.items()}
    if unit == 'mg/kg':
        tot = sum(liquid.values())
        if tot <= 0:
            return {}
        return {el: kg * 1e6 / tot for el, kg in els.items()}
    raise ValueError('unit must be mg/L, ug/L or mg/kg')


# ---------------------------------------------------------------- dissolved ionic forms (module doc)
_ION_RE = re.compile(r'^(.+)\^(\d*)([+-])$')


def ion_charge(ion):
    m = _ION_RE.match(ion)
    if not m:
        raise FormulaError('ion %r is not "<formula>^<charge>"' % ion)
    return (int(m.group(2)) if m.group(2) else 1) * (1 if m.group(3) == '+' else -1)


def ion_composition(ion):
    m = _ION_RE.match(ion)
    if not m:
        raise FormulaError('ion %r is not "<formula>^<charge>"' % ion)
    return parse_formula(m.group(1))


def ion_name(formula, charge):
    z = abs(int(charge))
    return '%s^%s%s' % (formula, '' if z == 1 else z, '+' if charge > 0 else '-')


# Strong electrolytes of substances.json: {sid: ({ion: n per formula unit}, hydrate water per formula unit)}.  Full dissociation in
# dilute water (module doc); sulfuric acid's second step (pKa2 = 1.99, CRC Handbook of Chemistry and Physics, "Dissociation constants
# of inorganic acids and bases") is taken as complete, as in dilute digests; the dyes and onium salts are 1:1 (or 2:1) salts of an
# organic ion.
ION_FORMS = {
    'hydrochloric_acid': ({'H^+': 1, 'Cl^-': 1}, 0),
    'nitric_acid': ({'H^+': 1, 'NO3^-': 1}, 0),
    'sulfuric_acid': ({'H^+': 2, 'SO4^2-': 1}, 0),
    'hydriodic_acid': ({'H^+': 1, 'I^-': 1}, 0),
    'methyl_hydrogen_sulfate': ({'H^+': 1, 'CH3OSO3^-': 1}, 0),
    'sodium_hydroxide': ({'Na^+': 1, 'OH^-': 1}, 0),
    'potassium_hydroxide': ({'K^+': 1, 'OH^-': 1}, 0),
    'sodium_hypochlorite': ({'Na^+': 1, 'ClO^-': 1}, 0),
    'potassium_thiocyanate': ({'K^+': 1, 'SCN^-': 1}, 0),
    'potassium_iodate': ({'K^+': 1, 'IO3^-': 1}, 0),
    'potassium_triiodide': ({'K^+': 1, 'I3^-': 1}, 0),
    'potassium_chlorate': ({'K^+': 1, 'ClO3^-': 1}, 0),
    'sodium_bicarbonate': ({'Na^+': 1, 'HCO3^-': 1}, 0),
    'potassium_bicarbonate': ({'K^+': 1, 'HCO3^-': 1}, 0),
    'sodium_acetate': ({'Na^+': 1, 'CH3COO^-': 1}, 0),
    'sodium_benzoate': ({'Na^+': 1, 'C6H5COO^-': 1}, 0),
    'potassium_hydrogen_phthalate': ({'K^+': 1, 'HC8H4O4^-': 1}, 0),
    'sodium_dihydrogen_phosphate': ({'Na^+': 1, 'H2PO4^-': 1}, 0),
    'potassium_dihydrogen_phosphate': ({'K^+': 1, 'H2PO4^-': 1}, 0),
    'disodium_hydrogen_phosphate': ({'Na^+': 2, 'HPO4^2-': 1}, 0),
    'sodium_tetraborate_decahydrate': ({'Na^+': 2, 'B4O5(OH)4^2-': 1}, 8),   # Na2[B4O5(OH)4].8H2O (borax)
    'potassium_oxalate': ({'K^+': 2, 'C2O4^2-': 1}, 0),
    'potassium_ferrioxalate': ({'K^+': 3, 'Fe(C2O4)3^3-': 1}, 0),
    'sodium_nitroprusside': ({'Na^+': 2, 'Fe(CN)5NO^2-': 1}, 0),
    'iron_thiocyanate_complex': ({'FeSCN^2+': 1, 'NO3^-': 2}, 0),
    'ammonium_chloride': ({'NH4^+': 1, 'Cl^-': 1}, 0),
    'tetraethylammonium_iodide': ({'C8H20N^+': 1, 'I^-': 1}, 0),
    'tetraethylammonium_tetrafluoroborate': ({'C8H20N^+': 1, 'BF4^-': 1}, 0),
    'crystal_violet': ({'C25H30N3^+': 1, 'Cl^-': 1}, 0),
    'methylene_blue': ({'C16H18N3S^+': 1, 'Cl^-': 1}, 0),
    'rose_bengal': ({'Na^+': 2, 'C20H2Cl4I4O5^2-': 1}, 0),       # disodium salt, CAS 632-69-9 (substances.json 2026-11-24; was K2)
    'dmt_cation_dichloroacetate': ({'C21H19O2^+': 1, 'Cl2CHCOO^-': 1}, 0),
    'ytterbium_triflate': ({'Yb^3+': 1, 'CF3SO3^-': 3}, 0),
    'basic_copper_carbonate': ({'Cu^2+': 2, 'OH^-': 2, 'CO3^2-': 1}, 0),
    'tetrachloropalladic_acid': ({'H^+': 2, 'PdCl4^2-': 1}, 0),     # H2PdCl4: PdCl4^2- in HCl (stated, no speciation)
}

# Common anions for the automatic split of a metal or ammonium salt (``auto_ions``): (ion name, composition, charge).
ANIONS = (
    ('NO3^-', {'N': 1, 'O': 3}, -1), ('NO2^-', {'N': 1, 'O': 2}, -1), ('SO4^2-', {'S': 1, 'O': 4}, -2),
    ('HSO4^-', {'H': 1, 'S': 1, 'O': 4}, -1), ('PO4^3-', {'P': 1, 'O': 4}, -3), ('HPO4^2-', {'H': 1, 'P': 1, 'O': 4}, -2),
    ('H2PO4^-', {'H': 2, 'P': 1, 'O': 4}, -1), ('CO3^2-', {'C': 1, 'O': 3}, -2), ('HCO3^-', {'H': 1, 'C': 1, 'O': 3}, -1),
    ('CH3COO^-', {'C': 2, 'H': 3, 'O': 2}, -1), ('C2O4^2-', {'C': 2, 'O': 4}, -2), ('ClO4^-', {'Cl': 1, 'O': 4}, -1),
    ('ClO3^-', {'Cl': 1, 'O': 3}, -1), ('IO3^-', {'I': 1, 'O': 3}, -1), ('SCN^-', {'S': 1, 'C': 1, 'N': 1}, -1),
    ('CN^-', {'C': 1, 'N': 1}, -1), ('BF4^-', {'B': 1, 'F': 4}, -1), ('OH^-', {'O': 1, 'H': 1}, -1),
    ('F^-', {'F': 1}, -1), ('Cl^-', {'Cl': 1}, -1), ('Br^-', {'Br': 1}, -1), ('I^-', {'I': 1}, -1),
)
# Common oxidation states of metal cations in water (the usual textbook states; for the automatic split only).
COMMON_CHARGES = {
    'Li': (1,), 'Na': (1,), 'K': (1,), 'Rb': (1,), 'Cs': (1,), 'Ag': (1,), 'Tl': (1, 3), 'Be': (2,), 'Mg': (2,), 'Ca': (2,),
    'Sr': (2,), 'Ba': (2,), 'Mn': (2,), 'Fe': (2, 3), 'Co': (2,), 'Ni': (2,), 'Cu': (2, 1), 'Zn': (2,), 'Cd': (2,), 'Hg': (2,),
    'Pb': (2,), 'Sn': (2, 4), 'Pd': (2,), 'Pt': (2, 4), 'Al': (3,), 'Ga': (3,), 'In': (3,), 'Sc': (3,), 'Y': (3,),
    'La': (3,), 'Ce': (3,), 'Cr': (3,), 'Bi': (3,), 'Au': (3,), 'Rh': (3,), 'Ru': (3,), 'Ir': (3,), 'Yb': (3,), 'Gd': (3,),
    'Nd': (3,), 'Eu': (3,), 'Sm': (3,), 'Ti': (4,), 'Zr': (4,), 'V': (3,), 'Mo': (6,), 'Sb': (3,),
}

# Weak acids (conjugate base) and weak bases (conjugate acid) split by pKa at a given pH (module doc).
WEAK = {
    'acetic_acid': ('acid', 'CH3COO^-'),
    'benzoic_acid': ('acid', 'C6H5COO^-'),
    'salicylic_acid': ('acid', 'HOC6H4COO^-'),
    'oxalic_acid': ('acid', 'HC2O4^-'),
    'dichloroacetic_acid': ('acid', 'Cl2CHCOO^-'),
    'formic_acid': ('acid', 'HCOO^-'),
    'ammonia': ('base', 'NH4^+'),
    'triethylamine': ('base', 'C6H16N^+'),
    'benzylamine': ('base', 'C7H10N^+'),
    'aniline': ('base', 'C6H8N^+'),
    'piperidine': ('base', 'C5H12N^+'),
    'imidazole': ('base', 'C3H5N2^+'),
}


def _split_anhydrous(sid):
    """(anhydrous composition, hydrate water count) of a substance's table formula."""
    reg = _REGISTERED.get(sid)
    f = OVERRIDES[sid][0] if sid in OVERRIDES else (_table().get(sid) or {}).get('formula')
    if not f:
        return (reg or {}).get('composition'), 0
    try:
        ps = parse_parts(f)
    except FormulaError:
        return (reg or {}).get('composition'), 0
    main = dict(ps[0][1])
    water = 0.0
    for k, c in ps[1:]:
        if _clean(c) == {'H': 2, 'O': 1}:
            water += k
        else:
            _merge(main, c, k)
    return _clean(main), water


def auto_ions(comp):
    """{ion: n} of a simple salt (one metal, or ammonium, with one common anion) by charge balance, or None.  ``comp`` is
    anhydrous."""
    comp = _comp(comp)
    for name, a, z in ANIONS:
        for nh4 in range(0, int(comp.get('N', 0)) + 1):
            rest = dict(comp)
            if nh4:
                rest['N'] = rest.get('N', 0) - nh4
                rest['H'] = rest.get('H', 0) - 4 * nh4
                if rest['H'] < -1e-9:
                    break
            rest = _clean(rest)
            if any(el not in rest for el in a):
                continue
            first = next(iter(a))
            k = rest[first] / a[first]
            if k <= 0 or abs(k - round(k)) > 1e-9:
                continue
            k = int(round(k))
            for el, n in a.items():
                rest[el] = rest.get(el, 0) - k * n
            if any(v < -1e-9 for v in rest.values()):
                continue
            rest = _clean(rest)
            neg = -z * k
            if nh4:
                if not rest and nh4 == neg:
                    return {'NH4^+': nh4, name: k}
                continue
            if len(rest) != 1:
                continue
            (metal, m), = rest.items()
            if metal not in COMMON_CHARGES or m <= 0 or abs(m - round(m)) > 1e-9:
                continue
            q = neg / m
            if abs(q - round(q)) > 1e-9 or int(round(q)) not in COMMON_CHARGES[metal]:
                continue
            return {ion_name(metal, int(round(q))): int(round(m)), name: k}
    return None


def _ion_balance_problem(sid, ion_map, water):
    """'' when the ions (+ hydrate water) carry the substance's elements and no net charge, else what is wrong."""
    q = sum(n * ion_charge(i) for i, n in ion_map.items())
    if abs(q) > 1e-9:
        return 'net charge %+g' % q
    c = composition_of(sid)
    if not c:
        return ''
    got = {}
    for i, n in ion_map.items():
        _merge(got, ion_composition(i), n)
    _merge(got, {'H': 2, 'O': 1}, water)
    if _clean(got) != _clean(c):
        return 'ions %s carry %s, the formula has %s' % (ion_map, _clean(got), _clean(c))
    return ''


@lru_cache(maxsize=None)
def _ions_cached(sid):
    reg = _REGISTERED.get(sid)
    if reg and reg.get('ions') is not None:
        return reg['ions']
    if sid in ION_FORMS:
        return ION_FORMS[sid]
    if sid in WEAK:
        return None
    main, water = _split_anhydrous(sid)
    if not main or len(main) < 2:
        return None
    if not any(el in COMMON_CHARGES for el in main) and 'N' not in main:
        return None
    ions = auto_ions(main)
    if ions is None:
        return None
    return (ions, water)


def ions(sid):
    """({ion: n per formula unit}, hydrate water per formula unit) of a strong electrolyte dissolved in water, or None (a
    molecular solute or a weak acid/base - see ``WEAK`` - or unknown).  Module doc for the rules."""
    r = _ions_cached(sid)
    return (dict(r[0]), r[1]) if r else None


def weak_split(sid, pH):
    """(conjugate ion, ionized fraction) of a weak acid/base at ``pH`` from its supplement pKa (pKaH for a base), or None."""
    from . import substances as S
    rec = WEAK.get(sid)
    if not rec or pH is None:
        return None
    kind, pk = S.acid_base(sid)
    if pk is None:
        return None
    if rec[0] == 'acid':
        f = 1.0 / (1.0 + 10.0 ** (pk - pH))
    else:
        f = 1.0 / (1.0 + 10.0 ** (pH - pk))
    return rec[1], f


def is_aqueous(liquid):
    """The ledger's rule: water is more than half of the liquid phase's mass."""
    tot = sum(liquid.values())
    return tot > 0 and liquid.get('water', 0.0) > 0.5 * tot


def dissolved_species(c, pH=None):
    """What the liquid phase of container ``c`` holds, as a chemist writes a solution (module doc):
    {'aqueous': bool, 'ions': {ion: mol}, 'molecular': {sid: mol}, 'solvent_kg': {sid: kg} (hydrate water added to water),
     'unassigned_kg': {sid: kg}}.  Solvents: ``solvents``.  In a mainly organic liquid every solute is molecular."""
    liquid, _, _ = c.phases()
    T = c.temperature_K
    aq = is_aqueous(liquid)
    out = {'aqueous': aq, 'ions': {}, 'molecular': {}, 'solvent_kg': {}, 'unassigned_kg': {}}
    from . import substances as S
    solv = solvents(liquid, T)
    for sid, kg in liquid.items():
        if kg <= 0:
            continue
        if sid in solv:
            out['solvent_kg'][sid] = out['solvent_kg'].get(sid, 0.0) + kg
            continue
        try:
            mm = S.molar_mass(sid)
        except (KeyError, TypeError, ValueError):
            mm = None
        if not mm:
            out['unassigned_kg'][sid] = kg
            continue
        n = kg / mm
        r = _ions_cached(sid) if aq else None
        if r:
            for ion, k in r[0].items():
                out['ions'][ion] = out['ions'].get(ion, 0.0) + n * k
            if r[1]:
                out['solvent_kg']['water'] = out['solvent_kg'].get('water', 0.0) + n * r[1] * 0.018015
            continue
        w = weak_split(sid, pH) if aq else None
        if w and w[1] > 0:
            out['ions'][w[0]] = out['ions'].get(w[0], 0.0) + n * w[1]
            if w[1] < 1:
                out['molecular'][sid] = out['molecular'].get(sid, 0.0) + n * (1 - w[1])
            continue
        out['molecular'][sid] = out['molecular'].get(sid, 0.0) + n
    return out


# ---------------------------------------------------------------- exact masses and isotope patterns (module doc)
def monoisotopic_mass(comp):
    """Monoisotopic mass (u) of a neutral composition (dict or formula string): most abundant isotope of each element."""
    return sum(n * most_abundant_isotope(el)[1] for el, n in _comp(comp).items())


def average_mass(comp):
    """Average mass (u = g/mol) from CIAAW 2021 standard atomic weights (same as molar_mass_g_mol)."""
    return molar_mass_g_mol(comp)


def ion_mz(comp, charge=1, add=None, remove=None):
    """m/z of an ion made from neutral ``comp`` by adding the atoms ``add`` and removing ``remove`` (dict or formula) with net
    charge ``charge`` (electrons: -charge): e.g. [M+H]+ = ion_mz(M, 1, add='H'); [M-H]- = ion_mz(M, -1, remove='H');
    [M+Na]+ = ion_mz(M, 1, add='Na'); M+. = ion_mz(M, 1)."""
    if not charge:
        raise ValueError('an ion needs a charge')
    m = monoisotopic_mass(comp)
    if add:
        m += monoisotopic_mass(add)
    if remove:
        m -= monoisotopic_mass(remove)
    return (m - charge * ELECTRON_MASS_U) / abs(charge)


def _merge_peaks(peaks, merge_u, min_abundance):
    peaks = sorted(peaks)
    out = []
    for m, p in peaks:
        if out and m - out[-1][0] <= merge_u:
            M, P = out[-1]
            out[-1] = ((M * P + m * p) / (P + p), P + p)
        else:
            out.append((m, p))
    return [(m, p) for m, p in out if p >= min_abundance]


def _convolve(a, b, merge_u, min_abundance):
    return _merge_peaks([(ma + mb, pa * pb) for ma, pa in a for mb, pb in b if pa * pb >= min_abundance * 1e-3],
                        merge_u, min_abundance)


def isotope_pattern(comp, merge_u=1e-4, min_abundance=1e-6):
    """[(mass_u, abundance)] of a neutral composition, abundances as amount fractions of all molecules (they sum to 1 minus what
    was pruned below ``min_abundance``); peaks closer than ``merge_u`` merged at their weighted mean mass.  An ion: shift the masses
    by the adduct and electron as in ion_mz and divide by |z|."""
    comp = _comp(comp)
    dist = [(0.0, 1.0)]
    for el, n in sorted(comp.items()):
        if abs(n - round(n)) > 1e-9:
            raise ValueError('isotope pattern needs whole atom counts (%s %g)' % (el, n))
        base = [(m, x) for _, m, x in isotopes(el) if x > 0]
        if not base:
            raise KeyError('%s has no natural isotopic composition' % el)
        k = int(round(n))
        acc = [(0.0, 1.0)]
        sq = base
        while k:                                            # exponentiation by squaring of the element's distribution
            if k & 1:
                acc = _convolve(acc, sq, merge_u, min_abundance)
            k >>= 1
            if k:
                sq = _convolve(sq, sq, merge_u, min_abundance)
        dist = _convolve(dist, acc, merge_u, min_abundance)
    return dist

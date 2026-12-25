"""python scripts/substances/build_world_template_patches.py assets/reactions/world_template_patches.json

Write assets/reactions/world_template_patches.json (physics): the world-side, cited layer over the shared
reaction_templates.json (which Matterix reads and which stays unchanged).  Evidence from round4/data/template_patches.json (agent
chemdata) and the physics round."""
import json
import sys

OUT = sys.argv[1]
VOGEL = 'Vogel, A. I. A Text-Book of Practical Organic Chemistry, 3rd ed., Longman, 1956'
VOGEL_URL = 'Internet Archive scan of the 3rd edition'
MEMBRANES = ('Experimental and Modeling Study of a Semi-Continuous Slurry Reactor-Pervaporator System for Isoamyl Acetate Production, '
             'Membranes 2026, 16, 25 (PMC12844313, doi:10.3390/membranes16010025)')
OMEGA = ('Thermodynamic and Kinetic Study on the Catalysis of Isoamyl Acetate by a Cation-Exchange Resin in an Intensified Fixed-Bed '
         'Reactor, ACS Omega 2020, 5, 25935 (PMC7558022, doi:10.1021/acsomega.0c03116)')
K4_CLASS = ('the shared template\'s max_conversion 0.667 is the equimolar conversion of K = 4 ((2/3)^2 / (1/3)^2); K = 4 is the textbook '
            'equilibrium constant of acid + primary alcohol esterifications (ethanol + acetic acid, Berthelot and Pean de Saint-Gilles, '
            'Ann. Chim. Phys. 1862, as quoted by physical-chemistry textbooks) - kept as K so the conversion follows the charge')


def ev(item, value, unit, source, url, locator, evidence, note=None):
    d = {'item': item, 'value': value, 'unit': unit, 'source': source, 'url': url, 'locator': locator, 'evidence': evidence}
    if note:
        d['note'] = note
    return d


ESTER_EQ_NOTE = ('kinetics.py (world): rate.equilibrium_constant K replaces max_conversion: K = x_ester x_water / (x_acid x_alcohol) '
                 '(mole fractions; activity coefficients not modelled), the extent relaxes towards the equilibrium extent of the '
                 'current composition with the template\'s first-order time constant; a mixture beyond K runs back (hydrolysis) '
                 'while the catalyst and the temperature window allow it')
patches = {
    'fischer_esterification_isoamyl_acetate': {
        'set': {'rate.max_conversion': None, 'rate.equilibrium_constant': 5.0, 'rate.equilibrium_T_ref_K': 348.15,
                'rate.equilibrium_dH_J_mol': -6690.0},
        'evidence': [
            ev('equilibrium constant', 5.0, 'activity-based K (NRTL), 343-353 K', MEMBRANES, 'https://doi.org/10.3390/membranes16010025',
               'Section 3.2 Kinetic Model, text after Eq. (2): "the equilibrium constant (Keq) value is 5.0 (consistent with previously '
               'reported equilibrium conversions for isoamyl acetate synthesis at 70-80 C [29, 30])"', 'documented',
               'used as the mole-fraction K at T_ref 348.15 K (middle of 343-353 K). CONFLICT: ACS Omega 2020 Table 1 K_e 27.4-37.5 '
               '(303-343 K, UNIFAC, ion-exchange resin that sorbs water; K_x 21-28) - not averaged; 5.0 agrees with the Vogel isolated '
               'yields below'),
            ev('reaction enthalpy (van \'t Hoff slope of K)', -6690.0, 'J/mol', OMEGA, 'https://doi.org/10.1021/acsomega.0c03116',
               'Table 2 "Thermodynamic Results of Esterification between HAc and IAA": dH0 -6.69 kJ/mol', 'documented',
               'K(393 K) / K(343 K) = 0.77'),
            ev('isolated yields (lower bounds of the equilibrium conversion)', {'n_butyl_acetate_2to1': 0.69, 'n_amyl_acetate_4.4to1': 0.796},
               'fraction of the alcohol', VOGEL + ', III,95 p. 382-383', VOGEL_URL, 'pp. 382-383', 'derived',
               'need K >= 1.17 (2:1) and >= 0.86 (4.4:1); K 5 gives 0.90 at the L5 gold charge 2.53:1 (max_conversion gave 0.667 at any charge)')],
        'matterix': 'adopt: add rate.equilibrium_constant (+ T_ref, dH) to ReactionKinetics level 2 and drop max_conversion'},
    'fischer_esterification_methyl_benzoate': {
        'set': {'rate.max_conversion': None, 'rate.equilibrium_constant': 4.0, 'conditions.temperature_K': [323.15, 423.15]},
        'evidence': [
            ev('equilibrium constant', 4.0, 'mole-fraction K', 'assumption', None, None, 'assumption',
               'no measured K for benzoic acid + methanol found (Europe PMC, web; Chapman et al. J. Chem. Soc. B 1968 157 abstract '
               'only); ' + K4_CLASS + '. Vogel IV,176 needs only K >= 1.27'),
            ev('reflux preparation', 0.927, 'fraction isolated', VOGEL + ', IV,176 METHYL BENZOATE, p. 781', VOGEL_URL,
               'p. 781: 30 g benzoic acid, 80 g methanol, 5 g H2SO4, boil 4 h, "The yield is 31 g."', 'derived',
               '10.2:1 methanol: K 4 gives 0.974 at equilibrium'),
            ev('sealed-vessel microwave temperature', 413.15, 'K (140 degC), batch, >95 % yield', 'Pharmaceuticals 2025, 18, 1692 '
               '(PMC12655639), citing Tajti, A. et al. J. Flow Chem. 2018, 8, 11-19 (original not opened)', 'https://doi.org/10.3390/ph18111692',
               'Section 2.5: "benzoic acid esterification under microwave irradiation was optimized at 140 C in batch mode, achieving '
               '>95% yield"', 'documented', 'window top 423.15 K = the documented 413 K + 10 K (assumption); was 353.15 K (unsourced)')],
        'matterix': 'adopt: equilibrium_constant as above; widen the window to 423.15 K'},
    'fischer_esterification_ethyl_acetate': {
        'set': {'rate.max_conversion': None, 'rate.equilibrium_constant': 4.0},
        'evidence': [ev('equilibrium constant', 4.0, 'mole-fraction K', 'Berthelot, M.; Pean de Saint-Gilles, L. Ann. Chim. Phys. 1862, 65, '
                        '385 (as quoted by textbooks; original not opened)', None, 'equimolar ethanol + acetic acid stop at 2/3 conversion',
                        'derived', K4_CLASS)],
        'matterix': 'adopt with the other esterifications'},
    'fischer_esterification_butyl_acetate': {
        'set': {'rate.max_conversion': None, 'rate.equilibrium_constant': 4.0},
        'evidence': [ev('equilibrium constant', 4.0, 'mole-fraction K', 'assumption', None, None, 'assumption',
                        K4_CLASS + '; Vogel III,95 n-butyl acetate 69 % isolated at 2:1 needs K >= 1.17')],
        'matterix': 'adopt with the other esterifications'},
    'fischer_esterification_methyl_salicylate': {
        'set': {'rate.max_conversion': None, 'rate.equilibrium_constant': 4.0},
        'evidence': [ev('equilibrium constant', 4.0, 'mole-fraction K', 'assumption', None, None, 'assumption', K4_CLASS)],
        'matterix': 'adopt with the other esterifications'},
    'aspirin_synthesis_acetylation': {
        'set': {'conditions.temperature_K': [303.15, 363.15], 'rate.time_constant_s': 150.0, 'rate.reference_temperature_K': 308.15},
        'evidence': [
            ev('H2SO4-catalysed acetylation at 35 C, in-situ ATR-FTIR', 308.15, 'K', 'Chen, H.; Yang, H. "Online ATR-FT-IR for Real-Time '
               'Monitoring of the Aspirin Esterification Process in an Acid-Mediated Reaction", Spectroscopy 37(8), 1 August 2022',
               'https://www.spectroscopyonline.com/view/online-atr-ft-ir-for-real-time-monitoring-of-the-aspirin-esterification-process-in-an-acid-mediated-reaction',
               'Experimental: "The reaction was carried out at 35 C"; 10 mL acetic anhydride, 4 g salicylic acid, five drops H2SO4; Results: '
               '"the reaction finishes within 12 min"', 'derived',
               'reading "finishes" as >= 99 % in 12 min: tau(35 C) <= ln(100)^-1 x 720 s = 156 s; 150 s used; window from 303.15 K '
               '(the documented 35 C run lies inside; was 323.15 K)'),
            ev('Vogel aspirin, 50-60 C about 15 min, essentially complete', 0.997, 'isolated fraction', VOGEL + ', IX,1 ACETYLSALICYLIC ACID, '
               'p. 996', VOGEL_URL, 'p. 996: "Warm on a water bath to about 50-60, stirring ..., for about 15 minutes." "The yield is 13 g."',
               'derived', 'k(55 C) >= 6.45e-3 1/s; with q10 2 (kept, assumption) the patch gives k(55 C) = 0.027 1/s; the shared '
               'template gave 4.2e-4 1/s (11 % in 15 min)')],
        'matterix': 'adopt'},
    'aniline_acetylation_acetanilide': {
        'set': {'conditions.temperature_K': [273.15, 423.15]},
        'evidence': [ev('reflux preparation', None, None, VOGEL + ', IV,45 ACETANILIDE, Method 2, p. 577', VOGEL_URL,
                        'p. 577: aniline + acetic anhydride + glacial acetic acid + zinc dust, "Boil the mixture gently for 30 minutes"',
                        'documented', 'the charge boils at ~406 K (world bubble point), above the old window top 393.15 K, so the world '
                        'stopped the reaction at reflux; 423.15 K: above that bubble point and the Ac2O normal bp 412.65 K (assumption anchored '
                        'on documented boiling points)')],
        'matterix': 'adopt'},
    'alpha_terpinene_photooxygenation_rose_bengal_550nm': {
        'set': {'reactants': {'alpha_terpinene': 1, 'oxygen': 0.955}, 'products': {'ascaridole': 0.91, 'p_cymene': 0.09, 'water': 0.09},
                'rate.quantum_yield_species': 'alpha_terpinene'},
        'evidence': [ev('ascaridole selectivity with rose bengal', {'vortex reactor, 0.1 M in ethanol': 0.91, 'RB on polystyrene, 10 h': 0.94},
                        'yield of ascaridole', 'Buglioni, L.; Raymenants, F.; Slattery, A.; Zondag, S. D. A.; Noel, T. Chem. Rev. 2022, 122, '
                        '2752-2906 (PMC8796205, doi:10.1021/acs.chemrev.1c00332)', 'https://doi.org/10.1021/acs.chemrev.1c00332',
                        'review text: "... 91% yield of ascaridole"; "... maintained a yield of 94% for the continuous 10 h run"; Scheme 9 '
                        '"Photooxidation of alpha-Terpinene to Ascaridole (A) and the Common Byproduct p-Cymene (B)"', 'documented',
                        'selectivity 0.91 (lower end of the good-mixing runs); the rest to p-cymene + water (C10H16 + 1/2 O2 -> C10H14 + H2O); '
                        'mass balance 166.79 = 166.79 g per mol of terpinene; the quantum yield (Phi_Delta) now counts terpinene consumed '
                        '(complete trapping, as before), so ascaridole = 0.91 Phi_Delta per absorbed photon')],
        'matterix': 'adopt after p_cymene is in Matterix\'s substance table (it is in substances.json from 2026-10-27)'},
    'alpha_terpinene_photooxygenation_methylene_blue_650nm': {
        'set': {'reactants': {'alpha_terpinene': 1, 'oxygen': 0.955}, 'products': {'ascaridole': 0.91, 'p_cymene': 0.09, 'water': 0.09},
                'rate.quantum_yield_species': 'alpha_terpinene'},
        'evidence': [ev('ascaridole selectivity', 0.91, 'yield of ascaridole', 'Buglioni et al. Chem. Rev. 2022, 122, 2752 (as for the rose '
                        'bengal template)', 'https://doi.org/10.1021/acs.chemrev.1c00332', 'as above', 'documented',
                        'the selectivity is a property of the singlet-oxygen + terpinene step, the same for either sensitizer (assumption)')],
        'matterix': 'adopt with the rose bengal template'},
}
adds = {
    'suzuki_coupling_biphenyl_iodobenzene': {
        'like': 'suzuki_coupling_biphenyl',
        'set': {'name_zh': '铃木偶联：碘苯 + 苯硼酸 -> 联苯', 'equation': 'C6H5I + C6H5B(OH)2 + K2CO3 + H2O -> C6H5C6H5 + KI + KHCO3 + B(OH)3',
                'reactants': {'iodobenzene': 1, 'phenylboronic_acid': 1, 'potassium_carbonate': 1, 'water': 1},
                'products': {'biphenyl': 1, 'potassium_iodide': 1, 'potassium_bicarbonate': 1, 'boric_acid': 1}},
        'evidence': [ev('isolated yields at 120 C, 10 min', {'bromobenzene': 0.85, 'iodobenzene': 0.87, 'chlorobenzene': 0.18},
                        'isolated fraction of the aryl halide', 'Liew, K. H. et al. QuadraPure-Supported Palladium Nanocatalysts for '
                        'Microwave-Promoted Suzuki Cross-Coupling Reaction under Aerobic Condition. Sci. World J. 2014, 796196 (PMC4098893)',
                        'https://doi.org/10.1155/2014/796196', 'Table 1, entries 1 / 7 / 9 (120 C, 10 min, K2CO3, water)', 'documented',
                        'iodobenzene 87 % vs bromobenzene 85 % under identical conditions: no rate difference resolvable, so the rate and '
                        'conditions of suzuki_coupling_biphenyl are kept (assumption); mass balance 482.16 / 482.16 g/mol')],
        'matterix': 'adopt as a new template'},
}
# ==================================================================================== kinetics (2026-10-27
# Alkaline hydrolysis (saponification) of the esters the L5 tasks make or wash, by NaOH, Na2CO3 or NaHCO3: rate law 'alkaline_hydrolysis'
# in chemlab/world/kinetics.py (k [OH-] C_ester,aq V_aq in the aqueous phase; OH- from the charge balance).  The shared template
# saponification_ethyl_acetate_naoh gets the cited k and Ea and the law; the other ester x base pairs are added.
MABEY = ('Mabey, W.; Mill, T. Critical Review of Hydrolysis of Organic Compounds in Water Under Environmental Conditions. J. Phys. '
         'Chem. Ref. Data 7, 383-415 (1978), doi:10.1063/1.555572')
MABEY_URL = 'https://srd.nist.gov/jpcrdreprint/1.555572.pdf'
TSUJIKAWA = ('Tsujikawa, H.; Inoue, H. The Reaction Rate of the Alkaline Hydrolysis of Ethyl Acetate. Bull. Chem. Soc. Jpn. 39, '
             '1837-1842 (1966), doi:10.1246/bcsj.39.1837')
CRAWFORD = ('Penn State ME 433 Appendix A.9 "Henry\'s law constant and diffusion coefficients of contaminants in air and water for '
            'T = 0 to 25 oC (abstracted from Crawford, 1976 ...)"')
R_GAS = 8.314462618
T25 = 298.15
SUBST = json.load(open(__import__('pathlib').Path(OUT).resolve().parent / 'substances.json', encoding='utf-8'))['substances']


def _mv(sid):                       # molar volume at 25 C (m3/mol) from the shared table's molar mass and density
    return SUBST[sid]['molar_mass_kg_mol'] / SUBST[sid]['density_kg_m3']


D_ETOAC = 1.00e-9                   # m2/s, ethyl acetate in water (Crawford 1976 via the Penn State table)


def _d_aq(sid):
    """Hayduk-Laudie D ~ V^-0.589 scaled from ethyl acetate's tabulated D (25 C molar volume instead of the LeBas volume)."""
    return round(D_ETOAC * (_mv('ethyl_acetate') / _mv(sid)) ** 0.589, 13)


D_EV = ev('aqueous diffusion coefficient of the ester (interface-limited rate of an unstirred two-phase wash only)', None, 'm2/s',
          CRAWFORD + '; scaling: Hayduk, W.; Laudie, H. AIChE J. 20, 611 (1974), D_w = 13.26e-5 / (eta^1.14 V_B^0.589) cm2/s, as quoted '
          'by US EPA On-line Tools for Site Assessment, "Estimated Diffusion Coefficients" (Tucker and Nelken, Handbook of Chemical '
          'Property Estimation Methods, ch. 17)', 'https://www.me.psu.edu/cimbala/me433/Links/Appendix_09.pdf',
          'Appendix A.9 row "ethyl acetate": water diffusion coefficient 1.00 (10^-9 m2/s); EPA page '
          'https://www3.epa.gov/ceampubl/learn2model/part-two/onsite/estdiffusion-ext.html (Hayduk and Laudie equation)', 'derived',
          'ethyl acetate 1.00e-9 m2/s tabulated; the other esters scaled by (V_EtOAc / V_ester)^0.589 with the 25 C molar volumes '
          '(M / rho of substances.json) in place of LeBas volumes (assumption: the ratio, not the absolute volume, is used)')
ESTERS = {
    'ethyl_acetate': {
        'zh': '乙酸乙酯', 'alcohol': 'ethanol', 'salt': 'sodium_acetate', 'acid_zh': '乙酸钠', 'alc_zh': '乙醇',
        'eq': 'CH3COOC2H5', 'k25': 0.1120, 'Ea': 11.56 * 4184.0,
        'evidence': [
            ev('second-order rate constant k_OH at 25 C and activation energy', {'k_25C_L_mol_s': 0.1120, 'Ea_kcal_mol': 11.56},
               'L mol-1 s-1; kcal mol-1', TSUJIKAWA, 'https://doi.org/10.1246/bcsj.39.1837',
               'abstract (Crossref record): "The initial rate constant at 25 C was measured as 0.1120 l./mol./sec. and the activation '
               'energy was 11.56 kcal./mol."', 'documented', 'Ea = 11.56 x 4184 = 48367 J/mol'),
            ev('k_B of ethyl acetate in water, 298 K (corroboration)', [0.1077, 0.111], 'M-1 s-1', MABEY, MABEY_URL,
               'Table 4.8 (p. 396), row R1 = Me, R2 = Et: kB 0.1077 (ref. 7, Skrabal and Rueckert 1928) and 0.111 (ref. 12, Meyers, '
               'Collett and Lazzell 1952)', 'documented')]},
    'butyl_acetate': {
        'zh': '乙酸正丁酯', 'alcohol': 'butan_1_ol', 'salt': 'sodium_acetate', 'acid_zh': '乙酸钠', 'alc_zh': '正丁醇',
        'eq': 'CH3COO(CH2)3CH3', 'k25': 0.065, 'Ea': 44400.0 + R_GAS * T25,
        'evidence': [
            ev('k_B of n-butyl acetate in water, 298 K, and its activation enthalpy', {'kB': 0.065, 'dH_act_kJ_mol': 44.4,
                                                                                   'dS_act_J_K_mol': -115.9},
               'M-1 s-1; kJ/mol; J/(K mol)', MABEY + ' (original: DePuy, C. H.; Mahoney, L. R. J. Am. Chem. Soc. 86, 2653 (1964))',
               MABEY_URL, 'Table 4.8 (p. 396), row R1 = Me, R2 = Bu: kB 0.0705 (ref. 10) and 0.065 +- 0.001, dH 44.4, dS -115.9 '
               '(ref. 8)', 'documented', 'k 0.065 (the measurement with activation parameters); Ea = dH + RT = 44.4 + 2.48 = 46.88 '
               'kJ/mol (transition-state relation for a reaction in solution)')]},
    'isoamyl_acetate': {
        'zh': '乙酸异戊酯', 'alcohol': 'isoamyl_alcohol', 'salt': 'sodium_acetate', 'acid_zh': '乙酸钠', 'alc_zh': '异戊醇',
        'eq': 'CH3COOCH2CH2CH(CH3)2', 'k25': 0.065, 'Ea': 44400.0 + R_GAS * T25,
        'evidence': [
            ev('k_B of isoamyl (3-methylbutyl) acetate', 0.065, 'M-1 s-1', 'assumption (analogue: n-butyl acetate, ' + MABEY + ')',
               MABEY_URL, 'Table 4.8 (p. 396): R2 = n-Pr 0.0655 / 0.0970, n-Bu 0.0705 / 0.065, i-Pr 0.0262, t-Bu 0.00150', 'assumption',
               'no measured k_OH of isoamyl acetate found (Mabey and Mill tables, web search 2026-10-27); n-butyl acetate is the '
               'nearest measured primary-alkyl acetate: steric retardation comes from branching at the alpha/beta carbon of the '
               'alcohol (i-Pr, t-Bu above), isoamyl branches at the gamma carbon, so its k and Ea are taken as n-butyl acetate\'s')]},
    'methyl_benzoate': {
        'zh': '苯甲酸甲酯', 'alcohol': 'methanol', 'salt': 'sodium_benzoate', 'acid_zh': '苯甲酸钠', 'alc_zh': '甲醇',
        'eq': 'C6H5COOCH3', 'k25': 0.030 * 9.01 / 2.87, 'Ea': 59300.0,
        'evidence': [
            ev('k_B of methyl benzoate in water, 298 K', round(0.030 * 9.01 / 2.87, 4), 'M-1 s-1', MABEY + ' (originals: Bender, M. L. '
               'J. Am. Chem. Soc. 73, 1626 (1951); Tommila, E.; Hinshelwood, C. N. J. Chem. Soc. 1938, 1801)', MABEY_URL,
               'Table 4.9 (p. 399): R1 = C6H5, R2 = Et, 10^3 kB = 30 in water at 298.3 K (ref. 3); in 56 w% acetone R2 = Me 10^3 kB 9.01, '
               'E 59.3 kJ/mol, log A 8.38 and R2 = Et 2.87, E 60.9 (ref. 5)', 'derived',
               'no measurement of methyl benzoate in water alone (Mabey and Mill: "Little work has been carried out in water as the sole '
               'solvent for aromatic ester hydrolyses"); k = k(ethyl benzoate, water) x [k(methyl) / k(ethyl)] of the same pair in 56 w% '
               'acetone = 0.030 x 3.14 = 0.094 M-1 s-1 (the acetate alkoxy ratio in water, methyl/ethyl ~1.7 from Table 4.8, would give '
               '0.050: the uncertainty is about a factor 2); Ea 59.3 kJ/mol of the 56 w% acetone run (assumption: no water value)')]},
}
BASE_FORMS = {      # base: (extra reactants, extra products, equation tail, zh)
    'sodium_hydroxide': ({}, {}, '%s + NaOH -> %s + %s', '氢氧化钠'),
    'sodium_carbonate': ({'water': 1}, {'sodium_bicarbonate': 1}, '%s + Na2CO3 + H2O -> %s + %s + NaHCO3', '碳酸钠'),
    'sodium_bicarbonate': ({}, {'carbon_dioxide': 1}, '%s + NaHCO3 -> %s + %s + CO2', '碳酸氢钠'),
}
BASE_EV = ev('which base is consumed and the product set', None, None, 'stoichiometry (atom balance) and proton balance', None,
             'kinetics.py BASE_RANK', 'derived',
             'the hydroxide that attacks the ester is replaced by the strongest base present: NaOH; else CO3-- + H2O -> HCO3- + OH- '
             '(the template consumes Na2CO3 + H2O, makes NaHCO3); else HCO3- (makes CO2, which leaves an open vessel)')
LAW_NOTE = ('world-side law (kinetics.py alkaline_hydrolysis): rate = k(T) [OH-] C_ester,aq V_aq; [OH-] from the liquid\'s charge '
            'balance (bridges_fllex.aqueous_pH), C_ester,aq = the dissolved ester or x_ester C_sat (Raoult analogue) when an organic '
            'phase stands; unstirred two-phase liquids limited by the interface (Danckwerts flux C sqrt(D k1))')
HYD_SOURCES = [{'item': 'k, Ea, D, stoichiometry', 'evidence': 'documented',
                'reference': 'assets/reactions/world_template_patches.json (world-side patch layer, kinetics): evidence of this '
                             'template; ' + LAW_NOTE}]


def hyd_rate(ester, base):
    e = ESTERS[ester]
    k = e['k25'] * 1e-3                                       # m3 mol-1 s-1
    return {'level': 3, 'order': 2, 'law': 'alkaline_hydrolysis', 'ester': ester, 'base': base, 'salt': e['salt'],
            'k_ref_m3_mol_s': round(k, 9), 'reference_temperature_K': T25, 'Ea_J_mol': round(e['Ea'], 1),
            'A': float('%.6g' % (k * __import__('math').exp(e['Ea'] / (R_GAS * T25)))), 'd_aq_m2_s': _d_aq(ester),
            'max_conversion': None}


def hyd_set(ester, base):
    e = ESTERS[ester]
    xr, xp, eqf, bzh = BASE_FORMS[base]
    react = dict({ester: 1, base: 1}, **xr)
    prod = dict({e['salt']: 1, e['alcohol']: 1}, **xp)
    return {'name_zh': '皂化：%s + %s → %s + %s' % (e['zh'], bzh, e['acid_zh'], e['alc_zh']),
            'equation': eqf % (e['eq'], SUBST[e['salt']]['formula'], SUBST[e['alcohol']]['formula']),
            'reactants': react, 'products': prod, 'rate': hyd_rate(ester, base),
            'conditions': {'temperature_K': [273.15, 373.15], 'requires_stirring': False, 'catalyst': None, 'phase': 'aqueous'},
            'enthalpy_J_per_mol': None, 'sources': HYD_SOURCES,
            'typical_instrument_asset_type_ids': ['instrument.syrris_asiafllex', 'instrument.ika_plate_rctdigital']}


HYD_WINDOW_EV = ev('temperature window', [273.15, 373.15], 'K', 'assumption', None, None, 'assumption',
                   'liquid water at 1 atm; the Arrhenius form extrapolates the cited 25 C k with the cited Ea (washes run at 0-40 C); '
                   'the shared template\'s 283-333 K window was unsourced')
patches['saponification_ethyl_acetate_naoh'] = {
    'set': {'rate': hyd_rate('ethyl_acetate', 'sodium_hydroxide'), 'conditions.temperature_K': [273.15, 373.15],
            'conditions.requires_stirring': False, 'sources': HYD_SOURCES},
    'evidence': ESTERS['ethyl_acetate']['evidence'] + [D_EV, HYD_WINDOW_EV, BASE_EV],
    'matterix': ('adopt k and Ea (A = %.4g m3 mol-1 s-1, Ea %.0f J/mol for its level-3 order-2 law; the shared A 17100 / Ea 47000 '
                 'came from an unsourced textbook value); the aqueous-phase law (OH- from the charge balance, the ester\'s aqueous '
                 'concentration) is world-side' % (hyd_rate('ethyl_acetate', 'sodium_hydroxide')['A'],
                                                   ESTERS['ethyl_acetate']['Ea']))}
for _ester in ESTERS:
    for _base in BASE_FORMS:
        _rid = 'saponification_%s_%s' % (_ester, {'sodium_hydroxide': 'naoh', 'sodium_carbonate': 'na2co3',
                                                   'sodium_bicarbonate': 'nahco3'}[_base])
        if _rid == 'saponification_ethyl_acetate_naoh':
            continue
        adds[_rid] = {'like': 'saponification_ethyl_acetate_naoh', 'set': hyd_set(_ester, _base),
                      'evidence': ESTERS[_ester]['evidence'] + [D_EV, HYD_WINDOW_EV, BASE_EV],
                      'matterix': 'world-only (needs the aqueous-phase law%s)' % (' and sodium_benzoate in its substance table'
                                                                                  if _ester == 'methyl_benzoate' else '')}

doc = {'_meta': {
    'what': 'World-side patch layer over assets/reactions/reaction_templates.json (shared; Matterix reads it, so it is not edited). '
            'chemlab/world/substances.templates() applies "patches" (dotted keys: "rate.x", "conditions.x" or a top-level key, value '
            'replaced; null removes nothing, it sets null) and "add" (a new template: a copy of "like" with "set" applied).  '
            'shared_templates() returns the file unpatched.',
    'round': 'physics round, 2026-10-27; evidence collected in data/template_patches.json)',
    'new_rate_fields': {'equilibrium_constant': 'K of a reversible reaction (mole fractions, products over reactants); replaces '
                                                'max_conversion (world kinetics.py: relaxation towards the equilibrium extent)',
                        'equilibrium_T_ref_K': 'temperature of K', 'equilibrium_dH_J_mol': "reaction enthalpy for K(T) by van 't Hoff",
                        'law': "'alkaline_hydrolysis' (kinetics): world kinetics.py runs the template with its aqueous-phase "
                               'law (k [OH-] C_ester,aq V_aq) instead of the generic level-3 order-2 one',
                        'ester / base / salt': 'the ester hydrolysed, the base consumed (the strongest present runs), the carboxylate made',
                        'k_ref_m3_mol_s, reference_temperature_K': 'the cited second-order k at 25 C (A and Ea_J_mol give the same k)',
                        'd_aq_m2_s': 'aqueous diffusion coefficient of the ester (unstirred two-phase interface limit)'},
    'round_kinetics': 'kinetics, 2026-10-27: saponification_* (ester x NaOH / Na2CO3 / NaHCO3), the cited '
                      'k and Ea of saponification_ethyl_acetate_naoh',
    'matterix': 'each entry says what Matterix ReactionKinetics should adopt (decision)',
    'not_done': {'suzuki catalyst amount term': 'no rate law in the Pd amount is cited (Liew 2014 gives one loading, 5 vs 10 mol % '
                                               'internally inconsistent); the gate stays (any Pd > 0); the old-catalyst variant keeps its '
                                               'scope override',
                 'saponification by potassium bases (KOH, K2CO3, KHCO3)': 'no templates: no potassium carboxylates in substances.json '
                                                                       '(the L5 washes use sodium salts); a potassium base is not '
                                                                       'consumed by an ester (kinetics)',
                 'aspirin / methyl salicylate saponification': 'not added (no basic wash of them in the tasks; phenol / '
                                                               'carboxylic acid groups would need their own charge balance)',
                 'neutralization in the ledger': 'acids and bases are not booked as salts (no acetic or sulfuric acid + '
                                                 'carbonate templates): the hydrolysis law sees them through the charge balance, '
                                                 'the acid-catalysed Fischer back reaction stays gated on sulfuric acid even '
                                                 'after a bicarbonate wash'}},
    'patches': patches, 'add': adds}
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(doc, f, ensure_ascii=False, indent=1)
    f.write('\n')
print('wrote', OUT, len(patches), 'patches', len(adds), 'additions')

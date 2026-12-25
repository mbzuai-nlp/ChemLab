"""Build assets/reactions/material_properties.json from the sources opened on 2026-10-26 (round 3: vapour-pressure reference points
at room temperature for methyl salicylate and nitrobenzene, the ICSC 15 degC point of aspirin's water solubility).

    python scripts/substances/build_material_properties.py assets/reactions/material_properties.json

Every number is typed in from the source named next to it (no network access at build time).
"""
import json
import os
import sys

OUT = sys.argv[1]
ACCESSED = '2026-10-26'


def sig(x, n=4):
    return float('%.*g' % (n, x))


def C2K(c):
    return round(c + 273.15, 2)


def pub(cid):
    return 'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/%d/JSON?heading=Experimental+Properties' % cid


def nist(cas):
    return 'https://webbook.nist.gov/cgi/cbook.cgi?ID=C%s&Mask=4&Units=SI' % cas


SEIDELL = ('Seidell, A. Solubilities of Inorganic and Organic Compounds, 2nd ed., D. Van Nostrand Co., New York, 1919 '
           '(Internet Archive scan 2ndsolubilitieso00seiduoft)')
IUPAC_PKA = ('IUPAC Digitized pKa Dataset v2.4 (iupac_high-confidence_v2_4.csv, digitised from Perrin 1965/1972 and '
             'Serjeant & Dempsey 1979 IUPAC compilations; same dataset PubChem lists as "IUPAC Digitized pKa Dataset")')
IUPAC_PKA_URL = 'https://raw.githubusercontent.com/IUPAC/Dissociation-Constants/main/iupac_high-confidence_v2_4.csv'
PHREEQC = 'USGS PHREEQC 3 thermodynamic database phreeqc.dat (SOLUTION_SPECIES block)'
PHREEQC_URL = 'https://raw.githubusercontent.com/usgs-coupled/phreeqc3/master/database/phreeqc.dat'
HANSCH = 'Hansch, C., Leo, A., Hoekman, D. Exploring QSAR - Hydrophobic, Electronic, and Steric Constants. ACS, Washington DC, 1995'


def v(value, unit, source, url, locator, evidence, note=None, **extra):
    d = {'value': value, 'unit': unit, 'source': source, 'url': url, 'locator': locator.replace(' degC', ' °C'), 'evidence': evidence}
    if note:
        d['note'] = note
    d.update(extra)
    return d


# ---------------------------------------------------------------- helpers per field
def mp_pub(cid, name, celsius, depositor_ref, original, extra_note=None):
    note = 'converted: %s degC + 273.15' % celsius
    if extra_note:
        note += '; ' + extra_note
    return v(C2K(celsius), 'K', 'PubChem CID %d, Experimental Properties > Melting Point, %s record "%s"; original: %s'
             % (cid, depositor_ref[0], name, original), pub(cid),
             'Melting Point, %s (reference #%d): "%s °C"' % (depositor_ref[0], depositor_ref[1], celsius), 'derived', note)


def bp_pub(cid, name, celsius, depositor_ref, original, extra_note=None):
    note = 'converted: %s degC + 273.15' % celsius
    if extra_note:
        note += '; ' + extra_note
    return v(C2K(celsius), 'K', 'PubChem CID %d, Experimental Properties > Boiling Point, %s record "%s"; original: %s'
             % (cid, depositor_ref[0], name, original), pub(cid),
             'Boiling Point, %s (reference #%d): "%s °C"' % (depositor_ref[0], depositor_ref[1], celsius), 'derived', note)


def dh_majer(cas, name, kj, T):
    return v(round(kj * 1000), 'J/mol', 'NIST Chemistry WebBook (SRD 69), %s, Phase change data, Enthalpy of vaporization table; '
             'original: Majer, V.; Svoboda, V. Enthalpies of Vaporization of Organic Compounds: A Critical Review and Data '
             'Compilation, Blackwell, Oxford, 1985' % name, nist(cas),
             'Enthalpy of vaporization table, row "%s | %s | N/A | Majer and Svoboda, 1985" (value at the normal boiling point)'
             % (kj, T), 'derived', 'kJ/mol x 1000', T_K=T)


def dh_nist(cas, name, kj, T, method, ref, comment, why, kj_str=None):
    """T is the temperature string exactly as NIST prints it (e.g. '304.')."""
    return v(round(kj * 1000), 'J/mol', 'NIST Chemistry WebBook (SRD 69), %s, Phase change data, Enthalpy of vaporization table; '
             'original: %s' % (name, ref), nist(cas),
             'Enthalpy of vaporization table, row "%s | %s | %s | %s | %s"' % (kj_str or kj, T, method, ref, comment), 'derived',
             'kJ/mol x 1000; ' + why, T_K=float(T))


def ws_mgL(cid, name, mg_per_L, T_C, dep_ref, original, quote):
    s = mg_per_L / 1e6
    return v([[C2K(T_C), sig(s)]], 'kg solute / kg water',
             'PubChem CID %d, Experimental Properties > Solubility, %s record "%s"; original: %s' % (cid, dep_ref[0], name, original),
             pub(cid), 'Solubility, %s (reference #%d): "%s"' % (dep_ref[0], dep_ref[1], quote), 'derived',
             'mg per L of water -> kg per kg water with water density 1 kg/L: %g mg/L / 1e6 = %g; T %s degC + 273.15'
             % (mg_per_L, s, T_C))


def miscible(cid, name, dep_ref, original, quote):
    return v(None, 'kg solute / kg water',
             'PubChem CID %d, Experimental Properties > Solubility, %s record "%s"; original: %s' % (cid, dep_ref[0], name, original),
             pub(cid), 'Solubility, %s (reference #%d): "%s"' % (dep_ref[0], dep_ref[1], quote), 'documented',
             'miscible with water in all proportions: no saturation limit, so value is null (substances.water_solubility '
             'returns None)', miscible=True)


def logp_hansch(cid, name, val, page, dep=('Hazardous Substances Data Bank (HSDB)', None), quote=None):
    return v(val, 'log10 Kow', 'PubChem CID %d, Experimental Properties > LogP, %s record "%s"; original: %s, p. %s'
             % (cid, dep[0], name, HANSCH, page), pub(cid),
             'LogP, %s (reference #%d): "%s"' % (dep[0], dep[1], quote or ('log Kow = %s' % val)), 'documented',
             'experimental octanol-water value (Hansch/Leo compilation)')


S = {}
MISSING = {}

# ================================================================ solvents and liquids
S['water'] = {
    'melting_point_K': mp_pub(962, 'Water', 0, ('Hazardous Substances Data Bank (HSDB)', 95),
                              "O'Neil, M.J. (ed.). The Merck Index, 15th ed., Royal Society of Chemistry, 2013, p. 1868"),
    'dhvap_J_mol': v(40650, 'J/mol',
                     'NIST Chemistry WebBook, Thermophysical Properties of Fluid Systems (water, IAPWS-95 formulation), '
                     'saturation properties table', 'https://webbook.nist.gov/cgi/fluid.cgi?Action=Data&Wide=on&ID=C7732185&Type=SatT'
                     '&Digits=6&TLow=373.12&THigh=373.13&TInc=0.002&RefState=DEF&TUnit=K&PUnit=MPa&DUnit=mol%2Fl&HUnit=kJ%2Fmol'
                     '&WUnit=m%2Fs&VisUnit=uPa*s&STUnit=N%2Fm',
                     'saturation rows T = 364.607 K: H_l 6.90295, H_v 47.9548 kJ/mol; T = 375.681 K: H_l 7.74384, H_v 48.2727 kJ/mol',
                     'derived', 'dHvap = H_v - H_l = 41.0519 and 40.5289 kJ/mol at the two rows, linearly interpolated to the '
                     'normal boiling point 373.124 K -> 40.650 kJ/mol; cross-check: PubChem HSDB (Merck Index 2013 p. 1868) '
                     '"9.717 kcal/mole" = 40.66 kJ/mol', T_K=373.12),
    'notes': ['logP not given: water is never partitioned by logP (unitops.partition keeps it in the aqueous phase).'],
}

S['acetic_acid'] = {
    'melting_point_K': mp_pub(176, 'ACETIC ACID', 16.635, ('Hazardous Substances Data Bank (HSDB)', 71),
                              'Wagner FS; Acetic Acid. Kirk-Othmer Encyclopedia of Chemical Technology, Wiley, online 2014'),
    'dhvap_J_mol': dh_nist('64197', 'Acetic acid', 41.6, '304.', 'A', 'Stephenson and Malanowski, 1987',
                           'Based on data from 289. to 392. K. See also Dykyj, 1970', 'vapour-pressure (Clausius-Clapeyron) '
                           'enthalpy fitted over 289-392 K, i.e. from room temperature up to the normal boiling point. Chosen on '
                           'purpose instead of the calorimetric value at the boiling point (23.7 kJ/mol at 391.1 K, Majer and '
                           'Svoboda 1985, same NIST table), which is low because acetic acid vapour is largely dimerised; with '
                           '23.7 kJ/mol the Clausius-Clapeyron vapour pressure at 25 degC would be about 10 kPa instead of the '
                           'real about 2 kPa, with 41.6 kJ/mol it is 1.9 kPa'),
    'water_solubility_kg_per_kg': miscible(176, 'ACETIC ACID', ('Hazardous Substances Data Bank (HSDB)', 71),
                                           'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 94th ed., 2013-2014, p. 3-4',
                                           'Miscible with water'),
    'logP': logp_hansch(176, 'ACETIC ACID', -0.17, 4, ('Hazardous Substances Data Bank (HSDB)', 71)),
    'acid_base': v('acid', '', 'PubChem CID 176, Experimental Properties > Dissociation Constants, HSDB record "ACETIC ACID"',
                   pub(176), 'Dissociation Constants, HSDB (reference #71): "pKa = 4.76 at 25 degC"', 'documented'),
    'pKa': v(4.76, 'pKa (25 degC)', 'PubChem CID 176, Experimental Properties > Dissociation Constants, HSDB record "ACETIC ACID"; '
             'original: Serjeant, E.P., Dempsey, B. Ionisation Constants of Organic Acids in Aqueous Solution, IUPAC Chemical '
             'Data Series No. 23, Pergamon, 1979, p. 989', pub(176),
             'Dissociation Constants, HSDB (reference #71): "pKa = 4.76 at 25 degC"', 'documented'),
}

S['isoamyl_alcohol'] = {
    'melting_point_K': mp_pub(31260, 'ISOAMYL ALCOHOL', -117.2, ('Hazardous Substances Data Bank (HSDB)', 34),
                              'Budavari, S. (ed.). The Merck Index, 11th ed., Merck & Co., 1989, p. 818'),
    'dhvap_J_mol': dh_majer('123513', '1-Butanol, 3-methyl-', 44.07, 404.2),
    'water_solubility_kg_per_kg': ws_mgL(31260, 'ISOAMYL ALCOHOL', 2.67e4, 25, ('Hazardous Substances Data Bank (HSDB)', 34),
                                         'Riddick, J.A., Bunger, W.B., Sakano, T.K. Techniques of Chemistry 4th ed., Vol. II, '
                                         'Organic Solvents, Wiley, 1985, p. 212', 'Water solubility = 2.67X10+4 mg/l @ 25 degC'),
    'logP': logp_hansch(31260, 'ISOAMYL ALCOHOL', 1.16, 15, ('Hazardous Substances Data Bank (HSDB)', 34), 'log Kow= 1.16'),
}

S['isoamyl_acetate'] = {
    'melting_point_K': mp_pub(31276, 'ISOAMYL ACETATE', -78.5, ('Hazardous Substances Data Bank (HSDB)', 30),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 3-330'),
    'dhvap_J_mol': dh_nist('123922', '1-Butanol, 3-methyl-, acetate', 44.3, '323.', 'A', 'Stephenson and Malanowski, 1987',
                           'Based on data from 308. to 424. K.', 'no value at the normal boiling point is listed (NIST or '
                           'PubChem); this vapour-pressure enthalpy is fitted over 308-424 K, a range that contains the boiling '
                           'point (415 K)'),
    'water_solubility_kg_per_kg': ws_mgL(31276, 'ISOAMYL ACETATE', 2000, 25, ('Hazardous Substances Data Bank (HSDB)', 30),
                                         'Yalkowsky, S.H., He, Y., Jain, P. Handbook of Aqueous Solubility Data, 2nd ed., CRC '
                                         'Press, 2010, p. 429', 'In water, 2000 mg/L at 25 degC'),
    'logP': v(2.55, 'log10 Kow', 'PubChem CID 31276, Experimental Properties > LogP, SangsterLogP record "Acetic acid, '
              '3-methylbutyl ester"; original: Park, Y.; Park, S. (2000). Determination and prediction of octanol/water partition '
              'coefficients and air-water partition coefficients for environmental toxic chemicals, 11(7), 773-779', pub(31276),
              'LogP, SangsterLogP (reference #80): "2.55"', 'documented',
              'measured value from the Sangster LOGKOW databank of experimental logP. Not used: HSDB 2.25 (cited to the '
              'Daylight ClogP web service, possibly a calculated value) and ICSC 2.13 (no reference given)'),
}

S['ethyl_acetate'] = {
    'melting_point_K': mp_pub(8857, 'ETHYL ACETATE', -83.8, ('Hazardous Substances Data Bank (HSDB)', 44),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 94th ed., 2013-2014, p. 3-250'),
    'dhvap_J_mol': dh_majer('141786', 'Ethyl Acetate', 31.94, 350.3),
    'water_solubility_kg_per_kg': ws_mgL(8857, 'ETHYL ACETATE', 8.0e4, 25, ('Hazardous Substances Data Bank (HSDB)', 44),
                                         'Banerjee S; Environ Sci Technol 18: 587-91 (1984)', 'In water, 8.0X10+4 mg/L at 25 degC'),
    'logP': logp_hansch(8857, 'ETHYL ACETATE', 0.73, 9, ('Hazardous Substances Data Bank (HSDB)', 44)),
}

S['ethanol'] = {
    'melting_point_K': mp_pub(702, 'Ethanol', -114.14, ('Hazardous Substances Data Bank (HSDB)', 83),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 3-246'),
    'dhvap_J_mol': dh_majer('64175', 'Ethanol', 38.56, 351.5),
    'water_solubility_kg_per_kg': miscible(702, 'Ethanol', ('Hazardous Substances Data Bank (HSDB)', 83),
                                           'Riddick, J.A., Bunger, W.B., Sakano, T.K. Techniques of Chemistry 4th ed., Vol. II, '
                                           'Organic Solvents, Wiley, 1985, p. 192', 'In water, miscible /1X10+6 mg/L/ at 25 degC'),
    'logP': logp_hansch(702, 'Ethanol', -0.31, 5, ('Hazardous Substances Data Bank (HSDB)', 83)),
}

S['methanol'] = {
    'melting_point_K': mp_pub(887, 'Methanol', -97.8, ('Hazardous Substances Data Bank (HSDB)', 64),
                              "O'Neil, M.J. (ed.). The Merck Index, 15th ed., Royal Society of Chemistry, 2013, p. 1106"),
    'dhvap_J_mol': dh_majer('67561', 'Methyl Alcohol', 35.21, 337.7),
    'water_solubility_kg_per_kg': miscible(887, 'Methanol', ('Hazardous Substances Data Bank (HSDB)', 64),
                                           'Riddick, J.A., Bunger, W.B., Sakano, T.K. Techniques of Chemistry 4th ed., Vol. II, '
                                           'Organic Solvents, Wiley, 1985, p. 190', 'Miscible with water at 25 degC'),
    'logP': logp_hansch(887, 'Methanol', -0.77, 3, ('Hazardous Substances Data Bank (HSDB)', 64)),
}

S['acetone'] = {
    'melting_point_K': mp_pub(180, 'ACETONE', -94.9, ('Hazardous Substances Data Bank (HSDB)', 95),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 3-4'),
    'dhvap_J_mol': dh_majer('67641', 'Acetone', 29.1, 329.3),
    'water_solubility_kg_per_kg': miscible(180, 'ACETONE', ('Hazardous Substances Data Bank (HSDB)', 95),
                                           "O'Neil, M.J. (ed.). The Merck Index, 15th ed., Royal Society of Chemistry, 2013, p. 13",
                                           'Miscible with water'),
    'logP': logp_hansch(180, 'ACETONE', -0.24, 6, ('Hazardous Substances Data Bank (HSDB)', 95)),
}

S['hexane'] = {
    'melting_point_K': mp_pub(8058, 'N-HEXANE', -95.35, ('Hazardous Substances Data Bank (HSDB)', 52),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 91st ed., 2010-2011, p. 3-282'),
    'dhvap_J_mol': dh_majer('110543', 'n-Hexane', 28.85, 341.9),
    'water_solubility_kg_per_kg': ws_mgL(8058, 'N-HEXANE', 9.5, 25, ('Hazardous Substances Data Bank (HSDB)', 52),
                                         'McAuliffe C; J Phys Chem 70: 1267-75 (1966)', 'In water, 9.5 mg/L at 25 degC'),
    'logP': logp_hansch(8058, 'N-HEXANE', 3.90, 24, ('Hazardous Substances Data Bank (HSDB)', 52), 'log Kow = 3.90'),
}

S['toluene'] = {
    'melting_point_K': mp_pub(1140, 'TOLUENE', -94.9, ('Hazardous Substances Data Bank (HSDB)', 70),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 3-514'),
    'dhvap_J_mol': dh_majer('108883', 'Toluene', 33.18, 383.8),
    'water_solubility_kg_per_kg': ws_mgL(1140, 'TOLUENE', 526, 25, ('Hazardous Substances Data Bank (HSDB)', 70),
                                         'Sanemasa I et al; Bull Chem Soc Japan 55: 1054-62 (1982)', 'In water, 526 mg/L at 25 degC'),
    'logP': logp_hansch(1140, 'TOLUENE', 2.73, 31, ('Hazardous Substances Data Bank (HSDB)', 70)),
}

S['sulfuric_acid'] = {
    'melting_point_K': mp_pub(1118, 'Sulfuric acid', 10.31, ('Hazardous Substances Data Bank (HSDB)', 55),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 4-92'),
    'water_solubility_kg_per_kg': miscible(1118, 'Sulfuric acid', ('Hazardous Substances Data Bank (HSDB)', 55),
                                           "O'Neil, M.J. (ed.). The Merck Index, 15th ed., Royal Society of Chemistry, 2013, p. 1659",
                                           'Miscible with water and alcohol with the generation of much heat and with contraction in volume.'),
    'acid_base': v('acid', '', 'PubChem CID 1118, Experimental Properties > Dissociation Constants, HSDB record "Sulfuric acid"',
                   pub(1118), 'Dissociation Constants, HSDB (reference #55): "pKa = 1.92 at 25 degC" (second step, HSO4-)',
                   'documented', 'strong diprotic acid; no pKa1 is given (see notes), so substances.acid_base returns pKa None'),
    'pKa2': v(1.92, 'pKa (25 degC), second dissociation HSO4- = H+ + SO4-2', 'PubChem CID 1118, Experimental Properties > '
              'Dissociation Constants, HSDB record "Sulfuric acid"; original: OECD SIDS Initial Assessment Report for 11th SIAM '
              '(Jan 2001), Sulfuric Acid (7664-93-9)', pub(1118), 'Dissociation Constants, HSDB (reference #55): "pKa = 1.92 at 25 degC"',
              'documented', 'NOT read by substances.py (it reads only "pKa"). Cross-check: USGS phreeqc.dat "SO4-2 + H+ = HSO4-  '
              '-log_k 1.988"'),
    'notes': ['pKa (first dissociation) not set: no measured value was found in an opened source; experimental first '
              'dissociation constants of strong acids are ill-defined (reported only as "< 0" or as theoretical estimates).',
              'dhvap_J_mol not set: the only value found (PubChem HSDB "56 kJ/mole", Environment Canada 1984) has no temperature, '
              'and the 610 K normal boiling point in substances.json is a decomposition/azeotrope point (Merck: "Decomposes at '
              '340 degC into sulfur trioxide and water").'],
}

# ================================================================ inorganic solids / solutes
S['sodium_bicarbonate'] = {
    'water_solubility_kg_per_kg': v([[C2K(t), sig(g / 100.0)] for t, g in
                                     [(0, 6.9), (10, 8.2), (20, 9.6), (30, 11.1), (40, 12.7), (50, 14.5), (60, 16.5), (80, 19.7), (100, 23.6)]],
                                    'kg solute / kg water',
                                    'PubChem CID 516892, Experimental Properties > Solubility, HSDB record "Sodium bicarbonate"; '
                                    "original: Thieme C; Sodium Carbonates. Ullmann's Encyclopedia of Industrial Chemistry, 7th "
                                    'ed., Wiley, online 15 Jun 2000', pub(516892),
                                    'Solubility, HSDB (reference #44): "Solubility in water = 6.9, 8.2, 9.6, 11.1, 12.7, 14.5, '
                                    '16.5, 19.7, and 23.6 g/100g H2O at 0, 10, 20, 30, 40, 50, 60, 80, and 100 degC, respectively"',
                                    'derived', 'g per 100 g water / 100 = kg per kg water; degC + 273.15. Cross-check: CRC 95th '
                                    'p. 4-90 (same HSDB record) "10.3 g/100 g water at 25 degC" (table interpolates 0.104)'),
    'acid_base': v('base', '', PHREEQC, PHREEQC_URL,
                   'reactions "CO3-2 + H+ = HCO3-  log_k 10.329" and "CO3-2 + 2 H+ = CO2 + H2O  -log_k 16.681"', 'derived',
                   'bicarbonate is amphoteric; in an extraction wash it acts as the base HCO3- + H+ = CO2(aq) + H2O. The '
                   'acid side (HCO3- = CO3-2 + H+, pKa 10.33) is not represented by this single field'),
    'pKa': v(6.352, 'pKaH (25 degC) of the conjugate acid CO2(aq)/H2CO3*', PHREEQC, PHREEQC_URL,
             'SOLUTION_SPECIES: "CO3-2 + H+ = HCO3-  log_k 10.329"; "CO3-2 + 2 H+ = CO2 + H2O  -log_k 16.681"', 'derived',
             'base: value is pKaH = pKa1 of carbonic acid = 16.681 - 10.329 = 6.352 (difference of the two log_k at 25 degC)'),
    'notes': ['melting_point_K not set: NaHCO3 has no melting point; it decomposes (PubChem HSDB, CRC 95th p. 4-90: '
              '"Approximately 50 degC", decomposition). Leaving it unset keeps the ledger from melting it.'],
}

S['sodium_sulfate'] = {
    'melting_point_K': mp_pub(24436, 'Sodium sulfate', 884, ('Hazardous Substances Data Bank (HSDB)', 53),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 4-91',
                              'anhydrous Na2SO4; substances.json files this id as "aqueous" so ledger_phase ignores it'),
    'water_solubility_kg_per_kg': v([[298.15, 0.281]], 'kg solute / kg water',
                                    'PubChem CID 24436, Experimental Properties > Solubility, HSDB record "Sodium sulfate"; '
                                    'original: Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 4-91',
                                    pub(24436), 'Solubility, HSDB (reference #53): "In water, 28.1 g/100 g water at 25 degC"',
                                    'derived', 'g per 100 g water / 100; anhydrous-salt basis (below 32.4 degC the solid in '
                                    'equilibrium is the decahydrate; hydrate water uptake as a drying agent is not modelled here)'),
}

S['sodium_chloride'] = {
    'melting_point_K': mp_pub(5234, 'SODIUM CHLORIDE', 800.7, ('Hazardous Substances Data Bank (HSDB)', 64),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 94th ed., 2013-2014, p. 4-89',
                              'substances.json files this id as "aqueous" so ledger_phase ignores it'),
    'water_solubility_kg_per_kg': v([[298.15, 0.360]], 'kg solute / kg water',
                                    'PubChem CID 5234, Experimental Properties > Solubility, HSDB record "SODIUM CHLORIDE"; '
                                    'original: Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 94th ed., 2013-2014, p. 4-89',
                                    pub(5234), 'Solubility, HSDB (reference #64): "36.0 g/100 g of water at 25 degC"', 'derived',
                                    'g per 100 g water / 100'),
    'notes': ['boiling_point_K not set on purpose although sourced (PubChem HSDB, CRC 94th p. 4-89: "1465 degC"): its vapour '
              'pressure is nil at lab temperatures, and any boiling point makes world._lively step every open container '
              'holding the salt.'],
}

S['sodium_hydroxide'] = {
    'melting_point_K': mp_pub(14798, 'SODIUM HYDROXIDE', 323, ('Hazardous Substances Data Bank (HSDB)', 51),
                              'Haynes, W.M. (ed.) CRC Handbook of Chemistry and Physics, 91st ed., 2010-2011, p. 4-90',
                              'substances.json files this id as "aqueous" so ledger_phase ignores it'),
    'water_solubility_kg_per_kg': v([[293.15, 1.09]], 'kg solute / kg water',
                                    'PubChem CID 14798, Experimental Properties > Solubility, ILO-WHO International Chemical '
                                    'Safety Card ICSC 0360 "SODIUM HYDROXIDE"', pub(14798),
                                    'Solubility, ICSCs (reference #53): "Solubility in water, g/100ml at 20 degC: 109 (very good)"',
                                    'derived', 'g per 100 mL water / 100 with water density 1 kg/L. Cross-check: HSDB (Merck '
                                    'Index 2006 p. 1485) "1 g dissolves in 0.9 mL water" = 1.11 kg/kg'),
    'notes': ['boiling_point_K / dhvap_J_mol not set on purpose although sourced (PubChem HSDB, CRC 91st: "1388 degC", '
              '"175 kJ/mol at 1388 degC"): nil vapour pressure at lab temperatures, and any boiling point makes world._lively '
              'step every open container holding NaOH.'],
}

S['hydrochloric_acid'] = {
    'water_solubility_kg_per_kg': v([[C2K(t), sig(g / 100.0)] for t, g in [(0, 82.3), (30, 67.3), (40, 63.3), (50, 59.6), (60, 56.1)]],
                                    'kg solute / kg water',
                                    'PubChem CID 313, Experimental Properties > Solubility, HSDB record "HYDROGEN CHLORIDE"; '
                                    "original: O'Neil, M.J. (ed.). The Merck Index, 15th ed., Royal Society of Chemistry, 2013, p. 888",
                                    pub(313), 'Solubility, HSDB (reference #62): "Solubility in water, 82.3 g/100 g water at 0 '
                                    'degC; 67.3 g/100 g water at 30 degC; 63.3 g/100 g water at 40 degC; 59.6 g/100 g water at 50 '
                                    'degC; 56.1 g/100 g water at 60 degC"', 'derived',
                                    'g per 100 g water / 100; this is the solubility of HCl gas at about 1 atm (the limit of '
                                    'concentrated hydrochloric acid), not of a solid. The ledger only applies water solubility to '
                                    'solids, and this id is filed "aqueous", so it is informational'),
    'notes': ['boiling_point_K and melting_point_K deliberately NOT set: the id is dissolved HCl (substances.json phase '
              '"aqueous", "按溶质质量计"). Pure HCl boils at -85.05 degC (PubChem HSDB, Merck 2013 p. 888); a boiling point '
              'below 273.15 K would make substances.ledger_phase file it as a permanent gas and vent all HCl from an open '
              'beaker of hydrochloric acid.',
              'pKa not set: strong acid, no measured aqueous pKa in an opened source.'],
}

S['potassium_carbonate'] = {
    'melting_point_K': mp_pub(11430, 'POTASSIUM CARBONATE', 899, ('Hazardous Substances Data Bank (HSDB)', 30),
                              'Haynes, W.M. (ed.) CRC Handbook of Chemistry and Physics, 91st ed., 2010-2011, p. 4-82',
                              'ICSC gives 891 degC'),
    'water_solubility_kg_per_kg': v([[C2K(t), sig(g / 100.0)] for t, g in [(0, 105.5), (10, 108.0), (20, 110.5), (30, 113.7), (100, 155.7)]],
                                    'kg solute / kg water',
                                    'PubChem CID 11430, Experimental Properties > Solubility, HSDB record "POTASSIUM CARBONATE"; '
                                    "original: Schultz H et al; Potassium Compounds. Ullmann's Encyclopedia of Industrial "
                                    'Chemistry, 7th ed., Wiley, online 15 Jun 2000', pub(11430),
                                    'Solubility, HSDB (reference #30): "Solubility in water (g K2CO3/100 g H2O): 105.5 at 0 degC; '
                                    '108.0 at 10 degC; 110.5 at 20 degC; 113.7 at 30 degC; 155.7 at 100 degC"', 'derived',
                                    'g per 100 g water / 100; degC + 273.15. Cross-check: CRC 91st p. 4-82 (same record) "111 g/100 '
                                    'g water at 25 degC"'),
    'acid_base': v('base', '', PHREEQC, PHREEQC_URL, 'SOLUTION_SPECIES: "CO3-2 + H+ = HCO3-  log_k 10.329"', 'documented',
                   'carbonate base; not requested in the task but analogous to sodium_bicarbonate'),
    'pKa': v(10.329, 'pKaH (25 degC) of the conjugate acid HCO3-', PHREEQC, PHREEQC_URL,
             'SOLUTION_SPECIES: "CO3-2 + H+ = HCO3-  log_k 10.329"', 'documented',
             'base: value is pKaH = pKa2 of carbonic acid (log_k of the protonation of CO3-2)'),
}

# ================================================================ organics of the experiments
S['salicylic_acid'] = {
    'melting_point_K': mp_pub(338, 'SALICYLIC ACID', 159, ('Hazardous Substances Data Bank (HSDB)', 62),
                              "O'Neil, M.J. (ed.). The Merck Index, 14th ed., Merck & Co., 2006, p. 1438"),
    'water_solubility_kg_per_kg': v(
        [[C2K(t), sig(g / (1000.0 - g))] for t, g in
         [(0, 1.24), (5, 1.29), (10, 1.35), (15, 1.84), (20, 2.0), (25, 2.48), (30, 2.98), (35, 3.51), (40, 4.16), (45, 4.89),
          (50, 6.38), (55, 7.44), (60, 9.0), (65, 10.94), (70, 13.70), (75, 17.55), (80, 22.08), (85, 27.92), (90, 37.35),
          (95, 50.48), (100, 75.07)]],
        'kg solute / kg water', SEIDELL + ', p. 588, SALICYLIC ACID, table "Solubility of Salicylic Acid in Water (Savorro, '
        '1914.)"; original: Savorro (1914), as compiled by Seidell',
        'https://archive.org/download/2ndsolubilitieso00seiduoft/page/n615.jpg',
        'p. 588 (scan leaf 616), second table on the page: "Gms. C6H4.OH.COOH per 1000 Gms. Sat. Sol." at 0-100 degC in 5 degC '
        'steps (all 21 points used)', 'derived',
        'g per 1000 g saturated solution g -> kg per kg water = g / (1000 - g); degC + 273.15. Page image read directly '
        '(OCR text at https://archive.org/download/2ndsolubilitieso00seiduoft/2ndsolubilitieso00seiduoft_djvu.txt is garbled '
        'for this table). Cross-checks: PubChem HSDB (Yalkowsky AQUASOL 1992) "2,240 mg/L at 25 degC" (= 0.00224, table '
        '0.00249); Shalmashi & Eliassi, J. Chem. Eng. Data 2008, 53, 199 (NIST ThermoML https://trc.nist.gov/ThermoML/'
        '10.1021/je7004962.json) mass fraction 0.0022 at 298 K and 0.0171 at 348 K (table 0.00249 and 0.0179). Above about '
        '90 degC excess salicylic acid melts under water (two liquid layers, Seidell p. 589)'),
    'logP': logp_hansch(338, 'SALICYLIC ACID', 2.26, 29, ('Hazardous Substances Data Bank (HSDB)', 62)),
    'acid_base': v('acid', '', 'PubChem CID 338, Experimental Properties > Dissociation Constants, HSDB record "SALICYLIC ACID"',
                   pub(338), 'Dissociation Constants, HSDB (reference #62): "pKa1 = 2.98 at 20 degC (carboxylic acid); pKa2 = '
                   '13.6 (phenol)"', 'documented'),
    'pKa': v(2.98, 'pKa1 (20 degC), carboxylic acid', 'PubChem CID 338, Experimental Properties > Dissociation Constants, HSDB '
             'record "SALICYLIC ACID"; original: Lide, D.R. CRC Handbook of Chemistry and Physics, 86th ed., 2005-2006, p. 8-47',
             pub(338), 'Dissociation Constants, HSDB (reference #62): "pKa1 = 2.98 at 20 degC (carboxylic acid); pKa2 = 13.6 (phenol)"',
             'documented', 'measured at 20 degC; IUPAC Digitized pKa Dataset row serjeant3397 gives 2.97 at 25 degC ("Reliable")'),
    'notes': ['boiling_point_K / dhvap_J_mol not set: no normal boiling point exists in the opened sources (HSDB/Merck: "211 '
              'degC at 20 torr"; ICSC: "256 degC (sublimes)").'],
}

S['acetic_anhydride'] = {
    'melting_point_K': mp_pub(7918, 'Acetic anhydride', -73.4, ('Hazardous Substances Data Bank (HSDB)', 36),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 3-4'),
    'dhvap_J_mol': v(38200, 'J/mol', 'PubChem CID 7918, Experimental Properties > Heat of Vaporization, HSDB record "Acetic '
                     'anhydride"; original: Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 6-132',
                     pub(7918), 'Heat of Vaporization, HSDB (reference #36): "38.2 kJ/mol at 139.5 degC"', 'derived',
                     'kJ/mol x 1000; T 139.5 degC + 273.15 (the normal boiling point)', T_K=412.65),
    'water_solubility_kg_per_kg': ws_mgL(7918, 'Acetic anhydride', 1.2e5, 20, ('Hazardous Substances Data Bank (HSDB)', 36),
                                         'Yalkowsky, S.H., He, Y., Jain, P. Handbook of Aqueous Solubility Data, 2nd ed., CRC '
                                         'Press, 2010, p. 96', 'In water, 120 g/L at 20 degC'),
    'notes': ['acetic anhydride hydrolyses in water to acetic acid (HSDB/Merck: "Slowly soluble in water, forming acetic '
              'acid"); the solubility is the physical limit only.',
              'logP not set: PubChem lists only -0.48 (HMDB, from The Good Scents Company) and -0.27 (ICSC, marked '
              '"calculated"); no experimental value.'],
}

S['aspirin'] = {
    'melting_point_K': mp_pub(2244, 'ACETYLSALICYLIC ACID', 135, ('Hazardous Substances Data Bank (HSDB)', 69),
                              "O'Neil, M.J. (ed.). The Merck Index, 14th ed., Merck & Co., 2006, p. 140",
                              'Merck: "135 degC (rapid heating)"; aspirin decomposes near its melting point'),
    'water_solubility_kg_per_kg': v([[288.15, 0.0025], [298.15, sig(1 / 300.0)], [310.15, sig(1 / 100.0)]], 'kg solute / kg water',
                                    'PubChem CID 2244, Experimental Properties > Solubility, HSDB record "ACETYLSALICYLIC ACID"; '
                                    "original: O'Neil, M.J. (ed.). The Merck Index, 14th ed., Merck & Co., 2006, p. 140; the 15 degC "
                                    'point: same PubChem record, ILO-WHO International Chemical Safety Card "ACETYLSALICYLIC ACID"', pub(2244),
                                    'Solubility, HSDB (reference #69): "1 g sol in: 300 mL water at 25 degC, 100 mL water at 37 degC, '
                                    '5 mL alcohol, ..."; ICSC: "0.25 g/100 ml at 15 degC"', 'derived',
                                    '1 g per V mL water -> 1/V kg per kg with water density 1 kg/L: 1/300 = 0.00333 at 298.15 K, '
                                    '1/100 = 0.0100 at 310.15 K; ICSC 0.25 g per 100 mL water -> 0.0025 at 288.15 K (round 3: the '
                                    'cold point an ice-bath crystallization needs; water_solubility clamps below 288 K and above 310 K). '
                                    'Aspirin hydrolyses in hot water. Cross-check: HSDB (Yalkowsky AQUASOL 1992) "4,600 mg/L at 25 degC"'),
    'logP': logp_hansch(2244, 'ACETYLSALICYLIC ACID', 1.19, 54, ('Hazardous Substances Data Bank (HSDB)', 69)),
    'acid_base': v('acid', '', 'PubChem CID 2244, Experimental Properties > Dissociation Constants, HSDB record "ACETYLSALICYLIC ACID"',
                   pub(2244), 'Dissociation Constants, HSDB (reference #69): "pKa = 3.49 at 25 degC"', 'documented'),
    'pKa': v(3.49, 'pKa (25 degC)', 'PubChem CID 2244, Experimental Properties > Dissociation Constants, HSDB record '
             '"ACETYLSALICYLIC ACID"; original: O\'Neil, M.J. (ed.). The Merck Index, 14th ed., Merck & Co., 2006, p. 140',
             pub(2244), 'Dissociation Constants, HSDB (reference #69): "pKa = 3.49 at 25 degC"', 'documented'),
    'notes': ['boiling_point_K / dhvap_J_mol not set: aspirin decomposes at about 140 degC (HSDB/NIOSH "284 degF '
              '(decomposes)"; ICSC "Decomposition 140 degC").'],
}

S['aniline'] = {
    'melting_point_K': mp_pub(6115, 'Aniline', -6.0, ('Hazardous Substances Data Bank (HSDB)', 101),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 3-28'),
    'dhvap_J_mol': dh_majer('62533', 'Aniline', 42.44, 457.2),
    'water_solubility_kg_per_kg': ws_mgL(6115, 'Aniline', 36000, 25, ('Hazardous Substances Data Bank (HSDB)', 101),
                                         'Yalkowsky, S.H., He, Y., Jain, P. Handbook of Aqueous Solubility Data, 2nd ed., CRC '
                                         'Press, 2010, p. 259', 'In water, 36,000 mg/L at 25 degC'),
    'logP': logp_hansch(6115, 'Aniline', 0.90, 28, ('Hazardous Substances Data Bank (HSDB)', 101), 'log Kow = 0.90'),
    'acid_base': v('base', '', IUPAC_PKA, IUPAC_PKA_URL, 'row unique_ID perrin387, SMILES Nc1ccccc1, pka_type pKaH1', 'documented'),
    'pKa': v(4.596, 'pKaH (25 degC) of the anilinium ion C6H5NH3+', IUPAC_PKA, IUPAC_PKA_URL,
             'row unique_ID perrin387, SMILES Nc1ccccc1, pka_type pKaH1, pka_value 4.596, T 25, method E3dg, assessment '
             'Reliable, ref P11, remarks "(c) C=0.004 to 0.6, I=0.002 to 0.3, extrapolation to C=0, I=0"', 'documented',
             'base: value is pKaH of the conjugate acid. Cross-checks: PubChem DrugBank "4.6 (at 25 degC; aniline conjugate '
             'acid)" (Perrin 1972); HSDB/Merck "pKb: 9.30" (14 - 9.30 = 4.70)'),
}

S['nitrobenzene'] = {
    'melting_point_K': mp_pub(7416, 'NITROBENZENE', 5.7, ('Hazardous Substances Data Bank (HSDB)', 36),
                              'Lide, D.R. CRC Handbook of Chemistry and Physics, 88th ed., 2007-2008, p. 3-388'),
    'dhvap_J_mol': dh_nist('98953', 'Benzene, nitro-', 48.5, '422.', 'N/A', 'Oliver and Grisard, 1952',
                           'Based on data from 407. to 483. K. See also Boublik, Fried, et al., 1984', 'no value at the normal '
                           'boiling point (484 K) is listed; this vapour-pressure enthalpy is fitted over 407-483 K, the range '
                           'ending at the boiling point'),
    'water_solubility_kg_per_kg': ws_mgL(7416, 'NITROBENZENE', 2090, 25, ('Hazardous Substances Data Bank (HSDB)', 36),
                                         'Banerjee S et al; Environ Sci Technol 14: 1227-9 (1980)', 'In water, 2.09X10+3 mg/L at 25 degC'),
    'logP': logp_hansch(7416, 'NITROBENZENE', 1.85, 18, ('Hazardous Substances Data Bank (HSDB)', 36)),
    'vapor_pressure_ref': v([293.15, 20.0], 'Pa', 'PubChem CID 7416, Vapor Pressure, ILO-WHO International Chemical Safety Card '
                            '"NITROBENZENE"', 'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/7416/JSON?heading=Vapor+Pressure',
                            'Vapor Pressure, ICSCs (reference #46): "Vapor pressure, Pa at 20 degC: 20"', 'documented',
                            'the NIST Antoine range starts at 407 K, and extrapolating it down gave 38 Pa at 20 degC; '
                            'NIOSH/OSHA "0.3 mmHg at 77 degF" (40 Pa at 25 degC) agrees within the rounding of 0.3 mmHg'),
}

S['acetanilide'] = {
    'melting_point_K': mp_pub(904, 'ACETANILIDE', 114.3, ('Hazardous Substances Data Bank (HSDB)', 46),
                              'Lide, D.R. (ed.). CRC Handbook of Chemistry and Physics, 76th ed., 1995-1996, p. 3-5'),
    'boiling_point_K': bp_pub(904, 'ACETANILIDE', 304, ('Hazardous Substances Data Bank (HSDB)', 46),
                              'Lide, D.R. (ed.). CRC Handbook of Chemistry and Physics, 76th ed., 1995-1996, p. 3-5',
                              'fills a gap (substances.json has no boiling point); HSDB text "304 degC @ 760 MM HG"; NIST '
                              'WebBook lists 577.2 K (Weast and Grasselli 1989)'),
    'dhvap_J_mol': dh_nist('103844', 'Acetamide, N-phenyl-', 64.8, '488.', 'A', 'Stephenson and Malanowski, 1987',
                           'Based on data from 473. to 577. K.', 'vapour-pressure enthalpy of the liquid fitted over 473-577 K, '
                           'the range ending at the normal boiling point'),
    'water_solubility_kg_per_kg': v(
        [[289.15, sig(0.47 / 99.53)], [298.15, sig(0.54 / 99.46)], [303.15, sig(0.69 / 99.31)], [373.15, sig(1 / 20.0)]],
        'kg solute / kg water',
        SEIDELL + ', p. 3, ACETANILIDE, table "Solubility in Several Solvents" (water rows: Greenish and Smith 1903; Holleman '
        'and Antush 1894; Seidell 1907) for 16-30 degC; PubChem CID 904 HSDB record "ACETANILIDE" (Budavari, S. (ed.). The '
        'Merck Index, 12th ed., 1996, p. 10) for boiling water',
        'https://archive.org/download/2ndsolubilitieso00seiduoft/page/n30.jpg',
        'Seidell p. 3 (scan leaf 31): "Water 16 ... 0.47 (Greenish and Smith, 1903.)", "25 0.997 0.54 (Holleman and Antush, '
        '1894.)", "30 1.000 0.69 (Seidell, 1907.)" in g per 100 g saturated solution; HSDB (reference #46): "1 G SOL IN 185 ML '
        'WATER, ... 20 ML BOILING WATER"', 'derived',
        'Seidell g per 100 g saturated solution g -> g / (100 - g) kg per kg water; Merck "1 g in 20 mL boiling water" -> '
        '1/20 = 0.050 kg per kg with water density 1 kg/L, placed at 373.15 K (boiling water at 1 atm). Two sources: the '
        'boiling-water point is the only hot-water value found. Cross-checks: Merck "1 g in 185 mL water" = 0.0054 (matches '
        'Seidell 25 degC); HSDB (Yalkowsky AQUASOL 1992) "6.93X10+3 mg/l at 25 degC" = 0.0069. Above about 83 degC acetanilide '
        'oils out (melts under water)',
        point_sources=[
            {'T_K': 289.15, 'source': SEIDELL + ' p. 3 (Greenish and Smith, 1903)', 'url': 'https://archive.org/download/2ndsolubilitieso00seiduoft/page/n30.jpg'},
            {'T_K': 298.15, 'source': SEIDELL + ' p. 3 (Holleman and Antush, 1894)', 'url': 'https://archive.org/download/2ndsolubilitieso00seiduoft/page/n30.jpg'},
            {'T_K': 303.15, 'source': SEIDELL + ' p. 3 (Seidell, 1907)', 'url': 'https://archive.org/download/2ndsolubilitieso00seiduoft/page/n30.jpg'},
            {'T_K': 373.15, 'source': 'PubChem CID 904 HSDB, Merck Index 12th ed. 1996 p. 10 ("20 ML BOILING WATER")', 'url': pub(904)},
        ]),
    'logP': logp_hansch(904, 'ACETANILIDE', 1.16, 42, ('Hazardous Substances Data Bank (HSDB)', 46), 'Log Kow= 1.16'),
}

S['benzoic_acid'] = {
    'melting_point_K': mp_pub(243, 'BENZOIC ACID', 122.35, ('Hazardous Substances Data Bank (HSDB)', 76),
                              'Haynes, W.M. (ed.) CRC Handbook of Chemistry and Physics, 91st ed., 2010-2011, p. 3-38'),
    'boiling_point_K': bp_pub(243, 'BENZOIC ACID', 249.2, ('Hazardous Substances Data Bank (HSDB)', 76),
                              'Haynes, W.M. (ed.) CRC Handbook of Chemistry and Physics, 91st ed., 2010-2011, p. 3-38',
                              'fills a gap (substances.json has no boiling point); HSDB text "249.2 degC at 760 mm Hg"'),
    'dhvap_J_mol': dh_nist('65850', 'Benzoic acid', 66.3, '420.', 'A', 'Stephenson and Malanowski, 1987', 'Based on data from 405. to 523. K.',
                           'vapour-pressure enthalpy of the liquid fitted over 405-523 K, the range ending at the normal '
                           'boiling point (522 K); no calorimetric value at the boiling point is listed'),
    'water_solubility_kg_per_kg': v(
        [[C2K(t), sig(g / 100.0)] for t, g in
         [(0, 0.170), (10, 0.210), (20, 0.290), (25, 0.345), (30, 0.410), (40, 0.555), (50, 0.775), (60, 1.155), (80, 2.715), (100, 5.875)]],
        'kg solute / kg water', SEIDELL + ', p. 133, BENZOIC ACID, table "Solubility in Water" (Bourgoin - Ann. chim. phys. '
        '[5] 15, 171, 1878)', 'https://archive.org/download/2ndsolubilitieso00seiduoft/page/n160.jpg',
        'p. 133 (scan leaf 161), first table: "Grams C6H5COOH per 100 Gms. Water" column at 0, 10, 20, 25, 30, 40, 50, 60, 80, '
        '100 degC', 'derived',
        'g per 100 g water / 100 = kg per kg water; degC + 273.15. Page image read directly. Cross-checks: PubChem HSDB '
        '(Yalkowsky 2010 p. 368) "3.5X10+3 mg/L at 25 degC" (table 0.00345); Apelblat, Manzurola, Balal, J. Chem. Thermodyn. '
        '2006, 38, 565 (NIST ThermoML https://trc.nist.gov/ThermoML/10.1016/j.jct.2005.07.007.json) molality 0.0976 mol/kg at '
        '333.15 K = 0.0119 kg/kg (table 0.01155 at 333.15 K). Above 89.7 degC excess benzoic acid forms a second liquid layer '
        '(HSDB/Merck 2013 p. 192)'),
    'logP': logp_hansch(243, 'BENZOIC ACID', 1.87, 29, ('Hazardous Substances Data Bank (HSDB)', 76)),
    'acid_base': v('acid', '', 'PubChem CID 243, Experimental Properties > Dissociation Constants, HSDB record "BENZOIC ACID"',
                   pub(243), 'Dissociation Constants, HSDB (reference #76): "pKa = 4.204 at 25 degC"', 'documented'),
    'pKa': v(4.204, 'pKa (25 degC)', 'PubChem CID 243, Experimental Properties > Dissociation Constants, HSDB record "BENZOIC '
             'ACID"; original: Haynes, W.M. (ed.) CRC Handbook of Chemistry and Physics, 91st ed., 2010-2011, p. 8-47', pub(243),
             'Dissociation Constants, HSDB (reference #76): "pKa = 4.204 at 25 degC"', 'documented'),
}

S['methyl_benzoate'] = {
    'melting_point_K': mp_pub(7150, 'METHYL BENZOATE', -12.35, ('Hazardous Substances Data Bank (HSDB)', 37),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 3-360'),
    'dhvap_J_mol': dh_nist('93583', 'Benzoic acid, methyl ester', 43.0, '480.', 'EB', 'Steele, Chirico, et al., 2002',
                           'Based on data from 358. to 517. K.', 'ebulliometric value at the tabulated temperature nearest '
                           'the normal boiling point (472 K)', kj_str='43.0 ± 0.4'),
    'water_solubility_kg_per_kg': ws_mgL(7150, 'METHYL BENZOATE', 2038, 25, ('Hazardous Substances Data Bank (HSDB)', 37),
                                         'Yalkowsky, S.H., He, Y., Jain, P. Handbook of Aqueous Solubility Data, 2nd ed., CRC '
                                         'Press, 2010, p. 479', 'In water, 2.038X10+3 mg/L at 25 deg'),
    'logP': logp_hansch(7150, 'METHYL BENZOATE', 2.12, 41, ('Hazardous Substances Data Bank (HSDB)', 37)),
}

S['biphenyl'] = {
    'melting_point_K': mp_pub(7095, 'BIPHENYL', 69, ('Hazardous Substances Data Bank (HSDB)', 51),
                              'Lide, DR (ed.). CRC Handbook of Chemistry and Physics, 81st ed., 2000, p. 3-84'),
    'boiling_point_K': bp_pub(7095, 'BIPHENYL', 256.1, ('Hazardous Substances Data Bank (HSDB)', 51),
                              'Lide, DR (ed.). CRC Handbook of Chemistry and Physics, 81st ed., 2000, p. 3-84',
                              'fills a gap (substances.json has no boiling point); NIST WebBook average 527 +/- 2 K'),
    'dhvap_J_mol': dh_nist('92524', 'Biphenyl', 50.4, '500.', 'EB', 'Chirico, Knipmeyer, et al., 1989, 2', 'Based on data from 350. to 578. K.',
                           'ebulliometric value at the tabulated temperature nearest the normal boiling point (529 K)'),
    'water_solubility_kg_per_kg': ws_mgL(7095, 'BIPHENYL', 7.48, 25, ('Hazardous Substances Data Bank (HSDB)', 51),
                                         'Yalkowsky, S.H., He, Y. Handbook of Aqueous Solubility Data, CRC Press, 2003, p. 584',
                                         'In water, 7.48 mg/L at 25 degC'),
    'logP': logp_hansch(7095, 'BIPHENYL', 4.01, 97, ('Hazardous Substances Data Bank (HSDB)', 51)),
}

S['phenylboronic_acid'] = {
    'water_solubility_kg_per_kg': v([[293.15, 0.0186], [323.15, 0.0575]], 'kg solute / kg water',
                                    'Leszczynski, P.; Sporzynski, A. Solubility of phenylboronic compounds in water. '
                                    'Mediterranean Journal of Chemistry 2017, 6(5), 200-207, doi:10.13171/mjc65/01711030630-sporzynski',
                                    'https://medjchem.com/index.php/medjchem/article/download/632/607',
                                    'Table 1 "Solubility in water in g/100 g H2O for selected temperatures, calculated from the '
                                    'curves in Figure 10": compound 1 (phenylboronic acid) 1.86 at 20.0 degC, 5.75 at 50.0 degC', 'derived',
                                    'g per 100 g water / 100; degC + 273.15. Values are read by the authors from their fitted '
                                    'solubility curves (methods A-C). Abstract: "ca. 2 g/100 cm3 H2O at 20 degC"'),
    'acid_base': v('acid', '', IUPAC_PKA, IUPAC_PKA_URL, 'row unique_ID serjeant3119, SMILES OB(O)c1ccccc1, pka_type pKa1', 'documented',
                   'Lewis acid: ionises by taking up OH- to the boronate PhB(OH)3-'),
    'pKa': v(8.83, 'pKa (25 degC)', IUPAC_PKA, IUPAC_PKA_URL,
             'row unique_ID serjeant3119, SMILES OB(O)c1ccccc1, pka_type pKa1, pka_value 8.83, T 25, method E3bg, assessment '
             'Approximate, ref B143', 'documented', 'same row set: 8.835 at 25.5 degC (ref E6)'),
    'notes': ['melting_point_K not set: no melting point in PubChem Experimental Properties or the NIST WebBook (no record '
              'for CAS 98-80-6); phenylboronic acid dehydrates to triphenylboroxine on heating (Leszczynski & Sporzynski 2017, '
              'Eq. 1), so literature melting points are ill-defined.',
              'boiling_point_K not set: the only PubChem value (Haz-Map "219 degC @760 mm Hg", no original reference) is not '
              'credible for a compound that dehydrates.',
              'logP not set: no experimental octanol-water value found in the opened sources.'],
}

S['bromobenzene'] = {
    'melting_point_K': mp_pub(7961, 'BROMOBENZENE', -30.6, ('Hazardous Substances Data Bank (HSDB)', 46),
                              'Budavari, S. (ed.). The Merck Index, 11th ed., Merck & Co., 1989, p. 213'),
    'dhvap_J_mol': dh_nist('108861', 'Benzene, bromo-', 42.3, '348.', 'A', 'Stephenson and Malanowski, 1987',
                           'Based on data from 333. to 463. K. See also Dykyj, 1972', 'no value at the normal boiling point '
                           '(429 K) is listed; this vapour-pressure enthalpy is fitted over 333-463 K, a range containing it'),
    'water_solubility_kg_per_kg': ws_mgL(7961, 'BROMOBENZENE', 410, 25, ('Hazardous Substances Data Bank (HSDB)', 46),
                                         'Yalkowsky SH, Dannenfelser RM; AQUASOL Database of Aqueous Solubility, Version 5, Univ. '
                                         'Arizona, 1992', 'Solubility in water = 410 mg/l @ 25 degC'),
    'logP': logp_hansch(7961, 'BROMOBENZENE', 2.99, 17, ('Hazardous Substances Data Bank (HSDB)', 46)),
}

S['alpha_terpinene'] = {
    'logP': v(4.25, 'log10 Kow', 'PubChem CID 7462, Experimental Properties > LogP, SangsterLogP record "1,3-Cyclohexadiene, '
              '1-methyl-4-(1-methylethyl)-"; original: Griffin S, Wyllie SG, Markham J. Determination of octanol-water partition '
              'coefficient for terpenoids using reversed-phase high-performance liquid chromatography. J Chromatogr A. 1999, '
              '864(2), 221-228, doi:10.1016/s0021-9673(99)01009-2', pub(7462), 'LogP, SangsterLogP (reference #74): "4.25"', 'documented',
              'measured by RP-HPLC (indirect experimental method)'),
    'notes': ['melting_point_K not set: PubChem gives only "< 25 degC" (HMDB); no value in the NIST WebBook.',
              'dhvap_J_mol not set: no enthalpy of vaporization in PubChem or the NIST WebBook (substances.py falls back to '
              "Trouton's rule).",
              'water_solubility_kg_per_kg not set: no experimental value in PubChem.'],
}

S['ascaridole'] = {
    'melting_point_K': v(276.4, 'K', 'NIST Chemistry WebBook (SRD 69), Ascaridole (CAS 512-85-6), Phase change data; original: '
                         'Buckingham, J.; Donaghy, S.M. Dictionary of Organic Compounds, 5th ed., Chapman and Hall, 1982',
                         nist('512856'), 'Phase change data, row "T_fus | 276.4 | K | N/A | Buckingham and Donaghy, 1982"',
                         'documented', 'PubChem HMDB gives the same 3.3 degC'),
    'notes': ['boiling_point_K / dhvap_J_mol not set: only a reduced-pressure boiling point exists ("112.00 to 115.00 degC @ '
              '20.00 mm Hg", PubChem HMDB from The Good Scents Company); ascaridole is a peroxide that decomposes violently '
              'on strong heating.',
              'water_solubility_kg_per_kg and logP not set: no experimental values in PubChem or NIST.'],
}

S['rose_bengal'] = {
    'notes': ['No melting point: PubChem DrugBank "Decomposes" (MSDS). No experimental water solubility, logP or pKa in '
              'PubChem (CID 25473) or the NIST WebBook; nothing was set.'],
}

S['butyl_acetate'] = {
    'melting_point_K': mp_pub(31272, 'n-Butyl acetate', -77, ('Hazardous Substances Data Bank (HSDB)', 34),
                              'Haynes, W.M. (ed.). CRC Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 3-80'),
    'dhvap_J_mol': dh_majer('123864', 'Acetic acid, butyl ester', 36.28, 399.2),
    'water_solubility_kg_per_kg': ws_mgL(31272, 'n-Butyl acetate', 8330, 25, ('Hazardous Substances Data Bank (HSDB)', 34),
                                         'Yalkowsky, S.H., He, Y., Jain, P. Handbook of Aqueous Solubility Data, 2nd ed., CRC '
                                         'Press, 2010, p. 304', 'In water, 8.33X10+3 mg/L at 25 degC'),
    'logP': logp_hansch(31272, 'n-Butyl acetate', 1.78, 26, ('Hazardous Substances Data Bank (HSDB)', 34)),
}

S['methyl_salicylate'] = {
    'melting_point_K': mp_pub(4133, 'METHYL SALICYLATE', -8.6, ('Hazardous Substances Data Bank (HSDB)', 50),
                              'Budavari, S. (ed.). The Merck Index, 11th ed., Merck & Co., 1989, p. 961'),
    'boiling_point_K': v(496.1, 'K', 'NIST Chemistry WebBook (SRD 69), Methyl salicylate (CAS 119-36-8), Phase change data; '
                         'original: Lecat, 1947 (TRC-evaluated)', nist('119368'),
                         'Phase change data, row "T_boil | 496.1 | K | N/A | Lecat, 1947 | Uncertainty assigned by TRC = 0.5 K; TRC"',
                         'documented',
                         'OVERRIDES substances.json (493.15 K): the table value is the lower end of the Merck range "220-224 '
                         'degC" (PubChem HSDB); a single measured value with a TRC uncertainty is better. Other NIST rows: '
                         '495.2 K (Aldrich 1990), 496.5 K (Weast and Grasselli 1989), 495.5 K (Lecat 1926), 495.35 K (Perkin '
                         '1896); ICSC 223 degC',
                         overrides_substances_json={'table_value': 493.15, 'reason': 'single measured value with stated '
                                                    'uncertainty instead of the low end of a 220-224 degC range'}),
    'dhvap_J_mol': v(46673, 'J/mol', 'PubChem CID 4133, Experimental Properties > Heat of Vaporization, HSDB record "METHYL '
                     'SALICYLATE"; original: Riddick, J.A., Bunger, W.B., Sakano, T.K. Techniques of Chemistry 4th ed., Vol. II, '
                     'Organic Solvents, Wiley, 1985, p. 715', pub(4133),
                     'Heat of Vaporization, HSDB (reference #50): "11.155 kcal/mol @ the boiling point"', 'derived',
                     '11.155 kcal/mol x 4.184 = 46.673 kJ/mol; T_K is the normal boiling point used in this file (Riddick\'s '
                     'own boiling point is not quoted in the PubChem excerpt)', T_K=496.1),
    'water_solubility_kg_per_kg': v([[303.15, 0.00074]], 'kg solute / kg water',
                                    'PubChem CID 4133, Experimental Properties > Solubility, ILO-WHO International Chemical '
                                    'Safety Card ICSC 1505 "METHYL SALICYLATE"', pub(4133),
                                    'Solubility, ICSCs (reference #66): "Solubility in water, g/l at 30 degC: 0.74 (very slightly soluble)"',
                                    'derived', 'g per L water / 1000 with water density 1 kg/L; agrees with HMDB "0.7 mg/mL at '
                                    '30 degC". CONFLICT in the same PubChem record: HSDB quotes Riddick 1985 p. 715 as "Sol in '
                                    'water: 0.74%w @ 30 degC" (= 0.0075 kg/kg, ten times higher); the ICSC/HMDB value was used'),
    'logP': v(2.55, 'log10 Kow', 'PubChem CID 4133, Experimental Properties > LogP, HSDB record "METHYL SALICYLATE"; original: '
              'Hansch, C. and A. Leo. The Log P Database. Claremont, CA: Pomona College, 1987', pub(4133),
              'LogP, HSDB (reference #50): "Log Kow = 2.55"', 'documented',
              'same value in ICSC and HMDB; SangsterLogP lists 2.08 (Korenman & Danilov 1990), not used'),
    'vapor_pressure_ref': v([298.15, sig(0.0343 * 133.322)], 'Pa', 'PubChem CID 4133, Vapor Pressure, HSDB record "METHYL SALICYLATE"; '
                            'original: Daubert, T.E., R.P. Danner. Physical and Thermodynamic Properties of Pure Chemicals Data '
                            'Compilation. Taylor and Francis, 1989',
                            'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/4133/JSON?heading=Vapor+Pressure',
                            'Vapor Pressure, HSDB (reference #50): "Vapor pressure = 0.0343 mm Hg @ 25 degC"', 'derived',
                            '0.0343 mmHg x 133.322 Pa/mmHg; the NIST Antoine range starts at 352 K and extrapolating it '
                            'down gave 15 Pa at 25 degC. Same value in the DOE PAC database; ICSC "13 Pa at 20 degC" is higher'),
}

S['cyclohexane'] = {
    'melting_point_K': mp_pub(8078, 'CYCLOHEXANE', 6.47, ('Hazardous Substances Data Bank (HSDB)', 47),
                              "O'Neil, M.J. (ed.). The Merck Index, 15th ed., Royal Society of Chemistry, 2013, p. 485"),
    'dhvap_J_mol': dh_majer('110827', 'Cyclohexane', 29.97, 353.9),
    'water_solubility_kg_per_kg': ws_mgL(8078, 'CYCLOHEXANE', 55, 25, ('Hazardous Substances Data Bank (HSDB)', 47),
                                         'Yalkowsky, S.H., He, Y., Jain, P. Handbook of Aqueous Solubility Data, 2nd ed., CRC '
                                         'Press, 2010, p. 291', 'In water, 55 mg/L at 25 degC'),
    'logP': logp_hansch(8078, 'CYCLOHEXANE', 3.44, 23, ('Hazardous Substances Data Bank (HSDB)', 47)),
}

# ================================================================ material world (2026-10-26): additions only
# for the new syntheses (Suzuki work-up salts, iodobenzene, H-Cube cinnamyl alcohol -> 3-phenylpropanol, 3-phenylpropyl acetate).
# Nothing below changes a value set above or in substances.json; every entry is a new substance or a new field.
# Seidell 1919 page images: https://archive.org/download/2ndsolubilitieso00seiduoft/page/n<page + 27>.jpg (read directly).
def seidell_page(p):
    return 'https://archive.org/download/2ndsolubilitieso00seiduoft/page/n%d.jpg' % (p + 27)


def per_solution(rows):
    """[(degC, g per 100 g saturated solution)] -> [[T_K, kg per kg water]] with w / (100 - w)."""
    return [[C2K(t), sig(w / (100.0 - w))] for t, w in rows]


def per_water(rows):
    """[(degC, g per 100 g water)] -> [[T_K, kg per kg water]]."""
    return [[C2K(t), sig(g / 100.0)] for t, g in rows]


S['potassium_bromide'] = {
    'melting_point_K': mp_pub(253877, 'Potassium bromide', 730, ('Hazardous Substances Data Bank (HSDB)', 28),
                              "O'Neil, M.J. (ed.). The Merck Index, 15th ed., Royal Society of Chemistry, 2013, p. 1418",
                              'DOE PAC database gives 734 degC'),
    'water_solubility_kg_per_kg': v(
        per_water([(0, 53.5), (10, 59.5), (20, 65.2), (25, 67.7), (30, 70.6), (40, 75.5), (50, 80.2), (60, 85.5), (70, 90.0),
                   (80, 95.0), (90, 99.2), (100, 104.0)]), 'kg solute / kg water',
        SEIDELL + ', p. 504, POTASSIUM BROMIDE KBr, table "Solubility in Water" (average curve from Meusser 1905, Etard 1884/1894, '
        'de Coppet 1883, Tilden and Shenstone 1884)', seidell_page(504),
        'p. 504 (scan leaf 531), first table, column "Grams KBr per 100 Grams Water" at 0, 10, 20, 25, 30, 40, 50, 60, 70, 80, 90, '
        '100 degC', 'derived',
        'g per 100 g water / 100; degC + 273.15. Page image read directly. Cross-checks: PubChem CID 253877 HSDB (CRC 99th p. 4-46) '
        '"67.8 g/100 g at 25 degC" (table 0.677); HSDB (Merck 2013 p. 1418) "1 g dissolves in 1.5 mL water, 1 mL boiling water" '
        '(0.67 and 1.0 kg/kg)'),
    'notes': ['boiling_point_K not set: nil vapour pressure at lab temperatures (as for sodium_chloride).',
              'acid_base not set: neutral salt of a strong acid and a strong base.'],
}

S['boric_acid'] = {
    'melting_point_K': mp_pub(7628, 'BORIC ACID', 170.9, ('Hazardous Substances Data Bank (HSDB)', 57),
                              'Haynes, W.M. (ed.) CRC Handbook of Chemistry and Physics, 91st ed., 2010-2011, p. 4-53',
                              'boric acid loses water on heating (metaboric acid); the CRC melting point is used as printed'),
    'water_solubility_kg_per_kg': v(
        per_solution([(0, 2.52), (10, 3.49), (20, 4.72), (30, 6.23), (40, 8.08), (50, 10.27), (60, 12.97), (70, 15.75), (80, 19.10),
                      (90, 23.27), (100, 27.53)]), 'kg solute / kg water',
        'PubChem CID 7628, Experimental Properties > Solubility, HSDB record "BORIC ACID"; original: Schubert D; Kirk-Othmer '
        'Encyclopedia of Chemical Technology, Boron Oxides, Boric Acid, and Borates, online 15 April 2011', pub(7628),
        'Solubility, HSDB (reference #57): "Water solubility: 2.52% at 0 degC; 3.49% at 10 degC; 4.72% at 20 degC; 6.23% at 30 '
        'degC; 8.08% at 40 degC; 10.27% at 50 degC; 12.97% at 60 degC; 15.75% at 70 degC; 19.10% at 80 degC; 23.27% at 90 degC; '
        '27.53% at 100 degC"', 'derived',
        'the "%" is mass per cent of the saturated solution: Seidell 1919 p. 153 (Nasini and Ageno 1909, "Gms. H3BO3 per 100 Gms. '
        'Sat. Sol.": 2.59 at 0, 3.45 at 10, 4.8 at 20, 6.30 at 30, 10.35 at 50, 28.7 at 100 degC) agrees on that basis; '
        'w / (100 - w) kg per kg water; degC + 273.15. Cross-checks: Seidell p. 153 (Bogdan 1902-03) 5.75 g per 100 g water at '
        '25 degC (table 0.0577); HSDB (Shiu 1990) 5.0X10+4 mg/L at 25 degC; ICSC 1 "5.6 g/100 mL at 20 degC" is 13 % above the table'),
    'acid_base': v('acid', '', 'PubChem CID 7628, Experimental Properties > Dissociation Constants, HSDB record "BORIC ACID"',
                   pub(7628), 'Dissociation Constants, HSDB (reference #57): "Ka = 5.80X10-10 at 25 degC (pKa = 9.24)"', 'documented',
                   'Lewis acid: B(OH)3 + H2O = B(OH)4- + H+'),
    'pKa': v(9.24, 'pKa (25 degC)', 'PubChem CID 7628, Experimental Properties > Dissociation Constants, HSDB record "BORIC ACID"; '
             'original: Schubert D; Kirk-Othmer Encyclopedia of Chemical Technology, Boron Oxides, Boric Acid, and Borates, 2011',
             pub(7628), 'Dissociation Constants, HSDB (reference #57): "Ka = 5.80X10-10 at 25 degC (pKa = 9.24)"', 'documented'),
}

S['potassium_bicarbonate'] = {
    'water_solubility_kg_per_kg': v(
        per_solution([(0, 18.3), (10, 21.7), (20, 24.9), (30, 28.1), (40, 31.2), (60, 37.5)]), 'kg solute / kg water',
        SEIDELL + ', p. 508, POTASSIUM BICARBONATE KHCO3, "Solubility in H2O" (Dibbets, 1874)', seidell_page(508),
        'p. 508 (scan leaf 535), "Gms. KHCO3 per 100 Gms. Sat. Sol." 18.3, 21.7, 24.9, 28.1, 31.2, 37.5 at 0, 10, 20, 30, 40, 60 degC',
        'derived',
        'w / (100 - w) kg per kg water; degC + 273.15. Page image read directly. CONFLICTS on the same page (single '
        'determinations): Engel 1888 18.7 g per 100 g sat. sol. at 0 degC (0.230 kg/kg vs 0.224), Greenish and Smith 1901 23.7 '
        'at 15 degC (0.311 vs about 0.304 interpolated), de Forcrand 1909 26.3 at 20 degC (0.357 vs 0.332); the one series '
        'covering 0-60 degC was used. No measured value above 60 degC: the table clamps there (hot KHCO3 solutions lose CO2 '
        'towards K2CO3, not modelled). PubChem has no numeric water solubility for CID 516893'),
    'acid_base': v('base', '', PHREEQC, PHREEQC_URL,
                   'reactions "CO3-2 + H+ = HCO3-  log_k 10.329" and "CO3-2 + 2 H+ = CO2 + H2O  -log_k 16.681"', 'derived',
                   'as sodium_bicarbonate: in a wash HCO3- acts as the base HCO3- + H+ = CO2(aq) + H2O'),
    'pKa': v(6.352, 'pKaH (25 degC) of the conjugate acid CO2(aq)/H2CO3*', PHREEQC, PHREEQC_URL,
             'SOLUTION_SPECIES: "CO3-2 + H+ = HCO3-  log_k 10.329"; "CO3-2 + 2 H+ = CO2 + H2O  -log_k 16.681"', 'derived',
             'base: value is pKaH = pKa1 of carbonic acid = 16.681 - 10.329 = 6.352 (same as sodium_bicarbonate)'),
    'notes': ['melting_point_K not set: KHCO3 decomposes before melting (PubChem CID 516893, DrugBank MSDS "Decomposes before '
              'melting").'],
}

S['iodobenzene'] = {
    'melting_point_K': mp_pub(11575, 'Iodobenzene', -31.3, ('Hazardous Substances Data Bank (HSDB)', 39),
                              'Lide, D.R. CRC Handbook of Chemistry and Physics, 88th ed., 2007-2008, p. 3-304',
                              'NIST WebBook T_fus 241.8-242.15 K (TRC)'),
    'dhvap_J_mol': dh_nist('591504', 'Benzene, iodo-', 41.1, '477.', 'A', 'Stephenson and Malanowski, 1987',
                           'Based on data from 462. to 679. K.', 'vapour-pressure enthalpy at the tabulated temperature nearest '
                           'the normal boiling point (461.4 K); no calorimetric value at the boiling point is listed'),
    'water_solubility_kg_per_kg': ws_mgL(11575, 'Iodobenzene', 340, 30, ('Hazardous Substances Data Bank (HSDB)', 39),
                                         'Chiou CT et al; Environ Sci Technol 11: 475-8 (1977)', 'In water, 340 mg/L at 30 degC'),
    'logP': logp_hansch(11575, 'Iodobenzene', 3.25, 18, ('Hazardous Substances Data Bank (HSDB)', 39)),
    'notes': ['vapour pressure: the NIST Antoine set (Young 1889, 302.4-461.4 K) extrapolated to 25 degC gives 146 Pa; HSDB '
              '(Daubert and Danner 1989) "1.06 mm Hg at 25 degC (extrapolated)" = 141 Pa, so no vapor_pressure_ref is needed.'],
}

S['cinnamyl_alcohol'] = {
    'melting_point_K': mp_pub(5315892, '3-PHENYL-2-PROPEN-1-OL', 33, ('Hazardous Substances Data Bank (HSDB)', 42),
                              'The Merck Index, 9th ed., Merck & Co., Rahway NJ, 1976, p. 298',
                              'fills a gap (substances.json has no melting point); NIST WebBook T_fus 308 K (Chickos 1991), '
                              '307.85 K (Serpinskii 1958)'),
    'boiling_point_K': bp_pub(5315892, '3-PHENYL-2-PROPEN-1-OL', 250.0, ('Hazardous Substances Data Bank (HSDB)', 42),
                              'The Merck Index, 9th ed., Merck & Co., Rahway NJ, 1976, p. 298',
                              'fills a gap (substances.json has no boiling point); HSDB text "250.0 degC @ 760 MM HG"; NIST WebBook '
                              '523.2 K (Aldrich 1990), 530.65 K (Perkin 1896); JECFA 258 degC'),
    'dhvap_J_mol': dh_nist('104541', '2-Propen-1-ol, 3-phenyl-', 56.2, '388.', 'A', 'Stephenson and Malanowski, 1987',
                           'Based on data from 373. to 523. K.', 'vapour-pressure enthalpy fitted over 373-523 K, the range ending at '
                           'the normal boiling point; no value at the boiling point is listed'),
    'logP': v(1.95, 'log10 Kow', 'PubChem CID 5315892, Experimental Properties > LogP, SangsterLogP record "2-Propen-1-ol, 3-phenyl-"; '
              'original: Hansch, C. & Leo, A. (1987). Log P database. Pomona College Medicinal Chemistry Project', pub(5315892),
              'LogP, SangsterLogP (reference #95): "1.95"', 'documented',
              'experimental (Hansch/Leo). HMDB lists 1.700 (The Good Scents Company), not used'),
    'notes': ['water_solubility_kg_per_kg not set: PubChem gives only words (Merck 1976 "sol in water"; JECFA "insoluble to '
              'slightly soluble in water").'],
}

S['phenylpropanol'] = {
    'dhvap_J_mol': dh_nist('122974', '3-Phenylpropanol', 62.6, '362.', 'N/A', 'Stull, 1947', 'Based on data from 347. to 508. K.',
                           'enthalpy of the vapour-pressure curve fitted over 347-508 K (the range of the Antoine set below); the '
                           'other row, 62.8 kJ/mol at 299 K (Stephenson and Malanowski, 284-328 K), agrees'),
    'water_solubility_kg_per_kg': ws_mgL(31234, '3-Phenylpropanol', 5680, 25, ('Hazardous Substances Data Bank (HSDB)', 41),
                                         'Valvani SC et al; J Pharm Sci 70: 502-7 (1981)', 'In water, 5,680 mg/L at 25 degC'),
    'logP': logp_hansch(31234, '3-Phenylpropanol', 1.88, 61, ('Hazardous Substances Data Bank (HSDB)', 41)),
    'notes': ['vapour pressure: the NIST Antoine set (Stull 1947, 347.8-508 K) extrapolated to 25 degC gives 3.5 Pa against '
              'HSDB 3.12 Pa ("0.0234 mm Hg at 25 degC (extrapolated from higher temperatures)", Chao 1983); before this addition '
              'the world used Trouton from the boiling point (about 47 Pa).',
              'boiling point: substances.json 514.15 K (CRC 95th, 241 degC); the Antoine set reaches 1 bar at 508 K (Stull) - '
              'NIST lists 508.2 K (Weast and Grasselli 1989) and 515.15 K (Norris and Ashdown 1925); the table value is kept.',
              'melting_point_K not set: only "<-18 degC" (CRC 95th via HSDB).'],
}

S['phenylpropyl_acetate'] = {
    'dhvap_J_mol': dh_nist('122725', '3-Phenyl-1-propanol, acetate', 56.8, '402.', 'N/A', 'Cihova, Vojtko, et al., 1986',
                           'Based on data from 392. to 516. K.', 'vapour-pressure enthalpy fitted over 392-516 K, a range ending at '
                           'about the normal boiling point; no Antoine set or calorimetric value is listed'),
    'notes': ['new substance (PubChem CID 31226). Boiling point in substances.json from the PubChem pipeline (JECFA '
              '"244-245 degC"); NIST WebBook has 500 K (Rajyam and Murty 1974, TRC uncertainty 4 K) - conflict of about 17 K, '
              'the PubChem value kept as the pipeline chose it.',
              'water_solubility / logP / melting point not set: no experimental values in PubChem (JECFA: "insoluble in water").'],
}

# NIST WebBook Antoine sets for the new liquids (merged into NIST_ANTOINE below, same row format)
NIST_ANTOINE_R4_CHEMDATA = {
    'iodobenzene': {'cas': '591504', 'name': 'Benzene, iodo-', 'rows': [
        ['302.4 to 461.4', '4.3712', '1803.466', '-47.933', 'Young, 1889', "Coefficents calculated by NIST from author's data.",
         'Young, S., On the Vapour-Pressures and Specific Volumes of Similar Compounds of Elements in Relation to the Position of '
         'those Elements in the Periodic Table, J. Chem. Soc., 1889, 55, 486-521, https://doi.org/10.1039/ct8895500486 .']]},
    'cinnamyl_alcohol': {'cas': '104541', 'name': '2-Propen-1-ol, 3-phenyl-', 'rows': [
        ['345.8 to 523.', '5.02211', '2440.762', '-36.713', 'Stull, 1947', "Coefficents calculated by NIST from author's data.",
         'Stull, Daniel R., Vapor Pressure of Pure Substances. Organic and Inorganic Compounds, Ind. Eng. Chem., 1947, 39, 4, '
         '517-540, https://doi.org/10.1021/ie50448a022 .']]},
    'phenylpropanol': {'cas': '122974', 'name': '3-Phenylpropanol', 'rows': [
        ['347.8 to 508.', '5.48578', '2554.317', '-42.29', 'Stull, 1947', "Coefficents calculated by NIST from author's data.",
         'Stull, Daniel R., Vapor Pressure of Pure Substances. Organic and Inorganic Compounds, Ind. Eng. Chem., 1947, 39, 4, '
         '517-540, https://doi.org/10.1021/ie50448a022 .']]},
}

# ---------------------------------------------------------------- material world: measured room-temperature vapour pressures (HSDB)
# for liquids the world otherwise extrapolates from the boiling point with Trouton's rule (fidelity_world/vapour.py: up to 2500x
# high, e.g. an open bottle of 96 % sulfuric acid "evaporated" acid).  substances.vapor_pressure joins this point to the
# normal boiling point (ln p linear in 1/T) when no Antoine set exists.
def vp_hsdb(cid, record, mmhg, T_C, ref, quote, note=None):
    pa = sig(mmhg * 133.322)
    n = '%s mmHg x 133.322 Pa/mmHg = %s Pa; material world (fidelity_world review)' % (mmhg, pa) + ('; ' + note if note else '')
    return v([C2K(T_C), pa], 'Pa', 'PubChem CID %d, Experimental Properties > Vapor Pressure, HSDB record "%s"' % (cid, record),
             'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/%d/JSON?heading=Vapor+Pressure' % cid,
             'Vapor Pressure, HSDB (reference #%d): "%s"' % (ref, quote), 'derived', n)


VP_REF_R4 = {
    'isoamyl_alcohol': vp_hsdb(31260, 'ISOAMYL ALCOHOL', 2.37, 25, 34, '2.37 mm Hg @ 25 degC'),
    'sulfuric_acid': vp_hsdb(1118, 'Sulfuric acid', 5.93e-5, 25, 55, '5.93X10-5 mm Hg at 25 degC /from experimentally-derived coefficients/',
                             'pure H2SO4; the 96 % reagent also carries water, which the ledger holds as its own species'),
    'glycerol': vp_hsdb(753, 'GLYCERIN', 1.68e-4, 25, 69, '1.68X10-4 mm Hg at 25 degC'),
    'hydrogen_peroxide': vp_hsdb(784, 'Hydrogen peroxide', 1.97, 25, 72, '1.97 mm Hg at 25 degC'),
    'dichloroacetic_acid': vp_hsdb(6597, 'Dichloroacetic acid', 0.179, 25, 41, '0.179 mm Hg at 25 degC (extrapolated)'),
    'benzylamine': vp_hsdb(7504, 'Benzylamine', 0.662, 25, 63, '0.662 mm Hg at 25 degC'),
    'cumene_hydroperoxide': vp_hsdb(6629, 'Cumene hydroperoxide', 3.27e-3, 25, 29, '3.27X10-3 mm Hg at 25 degC'),
    'phenylpropanol': vp_hsdb(31234, '3-Phenylpropanol', 0.0234, 25, 41, '0.0234 mm Hg at 25 degC (extrapolated from higher temperatures)'),
    'teos': vp_hsdb(6517, 'Ethyl silicate', 1.88, 25, 23, '1.88 mm Hg at 25 degC'),
    'dic': vp_hsdb(12734, '1,3-Diisopropylcarbodiimide', 5.1, 25, 19, '5.1 mm Hg at 25 degC'),
}
PHYSICS_R4 = os.environ.get('CHEMLAB_PHYSICS_R4', '1') == '1'   # the physics data (live since the physics round, 2026-10-27;
                                                               # CHEMLAB_PHYSICS_R4=0 rebuilds the round-3 file)
if PHYSICS_R4:
    for _sid, _val in VP_REF_R4.items():
        S.setdefault(_sid, {})['vapor_pressure_ref'] = _val

# material world: aspirin water solubility from a temperature series measured in one study (Nokhodchi et al. 2021) instead of the Merck
# "1 g in 300 mL / 100 mL" points, which disagree with every measured value at 37 degC (fidelity_world/solubility.py)
ASPIRIN_SOLUBILITY_R4 = v(
    [[288.15, 0.0025], [298.15, 0.00443], [310.15, 0.00555]], 'kg solute / kg water',
    'Nokhodchi, A. et al., AAPS PharmSciTech 22, 2021, doi:10.1208/s12249-021-02192-7, Table IV (aqueous solubility of aspirin '
    'at 25 and 37 degC); the 15 degC point: PubChem CID 2244, ILO-WHO International Chemical Safety Card "ACETYLSALICYLIC ACID"',
    'https://doi.org/10.1208/s12249-021-02192-7', 'Table IV: 0.0246 mol/L at 25 degC, 0.0308 mol/L at 37 degC; ICSC "0.25 g/100 ml '
    'at 15 degC"', 'derived',
    'mol/L x 180.16 g/mol = g per L of solution, taken as per kg water (dilute, water density 1 kg/L): 0.00443 and 0.00555 kg/kg; '
    'cross-check: HSDB (Yalkowsky AQUASOL 1992) "4,600 mg/L at 25 degC" = 0.0046 (agrees); the Merck values used before (0.00333 '
    'at 25, 0.0100 at 37 degC) were replaced in the latest revision')
if PHYSICS_R4:
    S['aspirin']['water_solubility_kg_per_kg'] = ASPIRIN_SOLUBILITY_R4


# ================================================================ material world, 2026-10-27): the physics round
# Data the world models switched on in the physics round read.  Sources opened on 2026-10-27 (PubChem PUG-View JSON, NIST WebBook
# phase-change pages, NIST TRC ThermoML JSON archive) or by us from Seidell 1919 page images (material world data/
# cited_values.json 'physics_round', values re-checked against the same locators).  Changes to values set above are marked
# REPLACES with the old value.
THERMOML_URL = 'https://trc.nist.gov/ThermoML/%s.json'
NORDSTROM = ('Nordstrom, F. L.; Rasmuson, A. C. Solubility and Melting Properties of Salicylic Acid. J. Chem. Eng. Data 2006, 51, '
             '1668-1671 (doi:10.1021/je060134d), data as archived in the NIST TRC ThermoML archive')
SHALMASHI = ('Shalmashi, A.; Eliassi, A. Solubility of Salicylic Acid in Water, Ethanol, Carbon Tetrachloride, Ethyl Acetate, and Xylene. '
             'J. Chem. Eng. Data 2008, 53, 199-200 (doi:10.1021/je7004962), data as archived in the NIST TRC ThermoML archive')
THATI = ('Thati, J.; Nordstrom, F. L.; Rasmuson, A. C. Solubility of Benzoic Acid in Pure Solvents and Binary Mixtures. J. Chem. Eng. '
         'Data 2010, 55, 5124-5127 (doi:10.1021/je100675r), data as archived in the NIST TRC ThermoML archive')
M_SA = 138.121                                     # salicylic acid g/mol (substances.json molar mass)
M_SOLV = {'methanol': 32.042, 'acetonitrile': 41.053, 'acetic_acid': 60.052, 'acetone': 58.080, 'ethyl_acetate': 88.106}


def x_to_kgkg(x, m_solute, m_solvent):
    return sig(x * m_solute / ((1.0 - x) * m_solvent))


_TK_NORD = [283.1, 288.15, 293.15, 298.15, 303.15, 308.15, 313.15, 318.15, 323.15]
_NORD_X = {   # mole fraction of salicylic acid in the saturated solution (ThermoML je060134d, "Mole fraction", gravimetric)
    'methanol': [0.09935, 0.10781, 0.11772, 0.12802, 0.13937, 0.15053, 0.16359, 0.17681, 0.19168],
    'acetonitrile': [0.01917, 0.02229, 0.02549, 0.02944, 0.03443, 0.03896, 0.0453, 0.05242, 0.05937],
    'acetic_acid': [0.03777, 0.04293, 0.04838, 0.05493, 0.06254, 0.07111, 0.08054, 0.09182, 0.10424],
    'acetone': [0.14625, 0.15685, 0.16804, 0.17924, 0.19185, 0.20238, 0.21504, 0.22801, 0.24128],
    'ethyl_acetate': [0.10908, 0.11647, 0.12514, 0.13571, 0.14517, 0.15656, 0.16752, 0.17988, 0.19215],
}
_TK_SHAL = [298.0, 303.0, 308.0, 313.0, 318.0, 323.0, 328.0, 333.0, 338.0, 343.0, 348.0]
_SHAL_W = {   # mass fraction of salicylic acid in the saturated solution (ThermoML je7004962, "Mass fraction", gravimetric)
    'ethanol': [0.32538, 0.35696, 0.38513, 0.40553, 0.4274, 0.4489, 0.47786, 0.49958, 0.52519, 0.5434, 0.56977],
    'ethyl_acetate': [0.20076, 0.21788, 0.23582, 0.25246, 0.26924, 0.28596, 0.30102, 0.31802, 0.33476, 0.35151, 0.36921],
}
_sa_org = {}
for _solv, _xs in _NORD_X.items():
    _pts = [[T, x_to_kgkg(x, M_SA, M_SOLV[_solv])] for T, x in zip(_TK_NORD, _xs)]
    _note = 'mole fraction x -> x M_SA / ((1 - x) M_solvent) kg per kg solvent (M_SA 138.121, M_solvent %g g/mol)' % M_SOLV[_solv]
    if _solv == 'ethyl_acetate':      # Shalmashi 2008 continues the curve above 323 K (both studies agree within 2 % at 298-323 K)
        _pts += [[T, sig(w / (1.0 - w))] for T, w in zip(_TK_SHAL, _SHAL_W['ethyl_acetate']) if T > 324.0]
        _note += ('; above 323.15 K the points of Shalmashi & Eliassi 2008 (mass fraction w -> w / (1 - w)), which agree with '
                  'Nordstrom within 2 %% where both measured (298 K: 0.251 vs 0.246 kg/kg)')
    _sa_org[_solv] = v(_pts, 'kg solute / kg solvent', NORDSTROM + (' + ' + SHALMASHI if _solv == 'ethyl_acetate' else ''),
                       THERMOML_URL % '10.1021/je060134d',
                       'ThermoML data set "%s + 2-hydroxybenzoic acid", property "Mole fraction" (of 2-hydroxybenzoic acid), '
                       '283.1-323.15 K' % _solv.replace('_', ' '), 'derived', _note)
_sa_org['ethanol'] = v([[T, sig(w / (1.0 - w))] for T, w in zip(_TK_SHAL, _SHAL_W['ethanol'])], 'kg solute / kg solvent', SHALMASHI,
                       THERMOML_URL % '10.1021/je7004962', 'ThermoML data set "ethanol + 2-hydroxybenzoic acid", property "Mass '
                       'fraction" (of 2-hydroxybenzoic acid), 298-348 K', 'derived', 'mass fraction w -> w / (1 - w) kg per kg solvent')
S['salicylic_acid']['organic_solubility_kg_per_kg'] = {
    'value': {k: x['value'] for k, x in _sa_org.items()}, 'unit': 'kg solute / kg solvent, per solvent id: [[T_K, s], ...]',
    'per_solvent': _sa_org,
    'note': 'world ledger (physics): the dissolved amount of salicylic acid in a mainly organic liquid is the sum over its '
            'solvents of m_solvent x s(T); solvents without a cited value count with the assumed 0.2 kg/kg'}

S['benzoic_acid']['organic_solubility_kg_per_kg'] = {
    'value': {'ethanol': [[278.15, 0.3885], [283.15, 0.4298], [293.15, 0.5273], [303.15, 0.6461], [313.15, 0.8091], [323.15, 1.012]],
              'toluene': [[278.15, 0.0482], [283.15, 0.0592], [293.15, 0.0877], [303.15, 0.1308], [313.15, 0.1942], [323.15, 0.2868]],
              'heptane': [[278.15, 0.006], [283.15, 0.0077], [293.15, 0.0123], [303.15, 0.0185], [313.15, 0.0278], [323.15, 0.0413]],
              'cyclohexane': [[283.15, 0.0081], [293.15, 0.0134], [303.15, 0.0223], [313.15, 0.0374], [323.15, 0.0596]]},
    'unit': 'kg solute / kg solvent, per solvent id: [[T_K, s], ...]', 'source': THATI, 'url': THERMOML_URL % '10.1021/je100675r',
    'locator': 'ThermoML data sets "ethanol / toluene / heptane / cyclohexane + benzoic acid", property "Mass ratio of solute to '
               'solvent", 278.15-323.15 K (trichloromethane and pentane sets not used: no such ids in substances.json)',
    'evidence': 'documented', 'note': 'used exactly as archived (already kg solute per kg solvent)'}

S['biphenyl']['organic_solubility_kg_per_kg'] = {
    'value': {'methanol': [[292.65, 0.0657]], 'ethanol': [[292.65, 0.0998]]},
    'unit': 'kg solute / kg solvent (absolute alcohol), per solvent id', 'source': SEIDELL + ', p. 282, DIPHENYL C6H5.C6H5 (de Bruyn, 1892)',
    'url': seidell_page(282), 'locator': 'p. 282 (scan leaf 309): "100 grams absolute methyl alcohol dissolve 6.57 grams at 19.5 deg. '
                                          '100 grams abs. ethyl alcohol dissolve 9.98 grams at 19.5 deg."',
    'evidence': 'derived', 'note': 'g per 100 g solvent / 100; 19.5 degC + 273.15. One point per '
                                   'solvent: substances.organic_solubility extends it with the ideal-solution slope -dHfus/R (dhfus_J_mol)'}
S['biphenyl']['dhfus_J_mol'] = v(18576.0, 'J/mol', 'NIST Chemistry WebBook (SRD 69), Biphenyl (CAS 92-52-4), Phase change data; original: '
                                 'Chirico, R.D.; Knipmeyer, S.E.; Nguyen, A.; Steele, W.V. J. Chem. Thermodyn. 1989, 21, 1307-1331',
                                 nist('92524'), 'Phase change data > Enthalpy of fusion, row "18.5760 | 342.098 | N/A | Chirico, Knipmeyer, '
                                 'et al., 1989, 2 | DH"', 'derived', 'kJ x 1000; at the triple point 342.098 K', T_K=342.098)
S['biphenyl']['sublimation_pressure_ref'] = v(
    [298.15, sig(8.93e-3 * 133.322)], 'Pa', 'PubChem CID 7095, Experimental Properties > Vapor Pressure, HSDB record "BIPHENYL"',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/7095/JSON?heading=Vapor+Pressure',
    'Vapor Pressure, HSDB (reference #51): "8.93X10-3 mm Hg at 25 degC"', 'derived',
    'mmHg x 133.322 = 1.191 Pa over the solid (25 degC < mp 69 degC); ICSC (reference #63) "Vapor pressure, Pa at 25 degC: 1.19" agrees; '
    'cross-check: with dhsub_J_mol it gives 81 Pa at 69 degC vs DOE PAC (reference #114) "0.75 mm Hg @69 degC" = 100 Pa')
S['biphenyl']['dhsub_J_mol'] = v(81520.0, 'J/mol', 'NIST Chemistry WebBook (SRD 69), Biphenyl (CAS 92-52-4), Phase change data; original: '
                                 'Chirico, R.D. et al. J. Chem. Thermodyn. 1989, 21, 1307-1331', nist('92524'),
                                 'Phase change data > Enthalpy of sublimation, row "81.520 | 298.15 | N/A | Chirico, Knipmeyer, et al., '
                                 '1989, 2 | DH"', 'derived', 'kJ x 1000 (NIST average of 10 values: 82 +- 3 kJ/mol)', T_K=298.15)

# acetic acid between ester and water: measured distribution ratios (dilute end), mass-fraction ratio w_acid(ester) / w_acid(water)
INCE = ('Ince, E.; Kirbaslar, S. I. Liquid-liquid equilibria of the water-acetic acid-butyl acetate system. Braz. J. Chem. Eng. 2002, '
        '19(2), 243-254, doi:10.1590/S0104-66322002000200004 (SciELO, open access)')
S['acetic_acid']['distribution_ratio_w'] = {
    'value': {'butyl_acetate': 0.541, 'ethyl_acetate': 1.912, 'isoamyl_acetate': 0.4732},
    'unit': 'w_acid(organic) / w_acid(water) at the dilute end, per organic solvent id',
    'per_solvent': {
        'butyl_acetate': v(0.541, 'w/w ratio', INCE, 'https://doi.org/10.1590/S0104-66322002000200004',
                           'Table 1 "Distribution ratios (D2) ... at 298.15 K", row "Water + Acetic Acid + Butyl Acetate | 0.541 | 17.89 | '
                           'This study."', 'documented', 'Table 4 tie lines give 0.53-0.82 from 10 to 40 % acid in water (298.15 K)'),
        'ethyl_acetate': v(1.912, 'w/w ratio', INCE + ', compiling Colombo, A. et al., J. Chem. Eng. Data 1999, 44, 35 (original not opened)',
                           'https://doi.org/10.1590/S0104-66322002000200004',
                           'Table 1, row "Water + Acetic Acid + Ethyl Acetate | 1.912 | 3.021 | Colombo et al., 1999"', 'documented',
                           'LOW CONFIDENCE: Manteghian & Shahbazi 2015 print 1.07-1.18 for concentrated tie lines; a '
                           'compiled dilute-end value only'),
        'isoamyl_acetate': v(0.4732, 'w/w ratio', 'Wang, Y.; Cheng, J. et al., Liquid-Liquid Equilibria for the Acetic Acid + Water + Amyl '
                             'Acetate and Acetic Acid + Water + 2-Methyl Ethyl Acetate Ternary Systems, J. Chem. Eng. Data 2007 (doi:10.1021/'
                             'je700181d), n-pentyl acetate data set as archived in the NIST TRC ThermoML archive', THERMOML_URL % '10.1021/je700181d',
                             'ThermoML data set "acetic acid + pentyl ethanoate + water", 304.15 K, first (most dilute) tie line: water-rich '
                             'x(water, acid) 0.9821, 0.0167; ester-rich 0.1207, 0.0475', 'derived',
                             'PROXY: n-pentyl acetate (an isomer of isoamyl acetate, C7H14O2) for the isoamyl acetate phase of the L5 '
                             'Fischer work-up (no isoamyl acetate data found); D_w from the mole fractions (cited_values.json)')},
    'note': 'world unitops.partition (physics): used for the neutral acid when the organic phase\'s main solvent is listed; '
            'octanol-water logP otherwise'}

# salts filed as solids in substances.json from material world (physics): water-solubility series instead of single points
S['sodium_chloride']['water_solubility_kg_per_kg'] = v(
    per_water([(0, 35.7), (10, 35.8), (20, 36.0), (25, 36.12), (30, 36.3), (40, 36.6), (50, 37.0), (60, 37.3), (70, 37.8), (80, 38.4),
               (90, 39.0), (100, 39.8)]), 'kg solute / kg water',
    SEIDELL + ', p. 640, SODIUM CHLORIDE NaCl, "Solubility in Water" (Mulder; de Coppet 1883; Andrae 1884; Raupenstrauch 1885; '
    'Berkeley 1904)', seidell_page(640), 'p. 640 (scan leaf 667), first column "Gms. NaCl per 100 Gms. H2O" (Mulder / de Coppet '
    'values) at 0-100 degC', 'derived',
    'g per 100 g water / 100. REPLACES [[298.15, 0.360]] (CRC 94th via HSDB, 36.0 g/100 g at '
    '25 degC), which this series meets at 25 degC (36.12)')
S['sodium_sulfate']['water_solubility_kg_per_kg'] = v(
    per_water([(0, 5.0), (10, 9.0), (20, 19.4), (25, 28.0), (30, 40.8), (32.75, 50.65), (40, 48.8), (50, 46.7), (60, 45.3), (80, 43.7),
               (100, 42.5)]), 'kg anhydrous Na2SO4 / kg water',
    SEIDELL + ', p. 667, SODIUM SULFATE Na2SO4, "Solubility in Water" (Mulder; Loewel 1851; Tilden and Shenstone 1883; Etard 1894; '
    'Funk 1900; Berkeley 1904)', seidell_page(667), 'p. 667 (scan leaf 694), column "Gms. Na2SO4 per 100 Gms. Water"; stable solid '
    'Na2SO4.10H2O up to 32.75 degC, Na2SO4 above', 'derived',
    'g per 100 g water / 100, anhydrous basis; non-monotonic (maximum at the decahydrate transition). '
    'REPLACES [[298.15, 0.281]] (CRC 95th via HSDB, 28.1 g/100 g at 25 degC; Seidell 28.0)')
S['sodium_acetate'] = dict(S.get('sodium_acetate') or {}, water_solubility_kg_per_kg=v(
    per_water([(0, 36.3), (10, 40.8), (20, 46.5), (30, 54.5), (40, 65.5), (50, 83.0), (58, 138.0), (60, 139.5), (70, 146.0), (80, 153.0),
               (90, 161.0), (100, 170.0)]), 'kg anhydrous CH3COONa / kg water',
    SEIDELL + ', p. 626, SODIUM ACETATE CH3COONa.3H2O, "Solubility in Water" (Green, 1908)', seidell_page(626),
    'p. 626 (scan leaf 653), "Gms. CH3COONa per 100 Gms. H2O": solid phase CH3COONa.3H2O 0-58 degC, CH3COONa above', 'derived',
    'g per 100 g water / 100. CONFLICT: HSDB (CRC 73rd p. 4-96) "119 g/100 mL at 0 degC" is the metastable '
    'anhydrous salt (Seidell: "0 | 119 | CH3COONa (unstable)"); ICSC "46.5 g/100 mL at 20 degC" matches this trihydrate curve'))
S['potassium_iodide'] = dict(S.get('potassium_iodide') or {}, water_solubility_kg_per_kg=v(
    per_water([(0, 127.5), (10, 136.0), (20, 144.0), (25, 148.0), (30, 152.0), (40, 160.0), (50, 168.0), (60, 176.0), (70, 184.0),
               (80, 192.0), (90, 200.0), (100, 208.0)]), 'kg solute / kg water',
    SEIDELL + ', p. 537, POTASSIUM IODIDE KI, "Solubility in Water" (Mulder; de Coppet 1883; Etard 1894; Meusser 1905)',
    seidell_page(537), 'p. 537 (scan leaf 564), column "Gms. KI per 100 Gms. Water"', 'derived',
    'g per 100 g water / 100. Cross-checks: HSDB (CRC 86th p. 4-80) "148 g/100 g water at 25 degC"; Merck '
    '"1 g in 0.7 mL water, 0.5 mL boiling water" (1.43 / 2.0)'),
    melting_point_K=mp_pub(4875, 'POTASSIUM IODIDE', 681, ('Hazardous Substances Data Bank (HSDB)', 39),
                           'Lide, D.R. CRC Handbook of Chemistry and Physics, 86th ed., 2005-2006, p. 4-80'))
S['sodium_hydroxide']['water_solubility_kg_per_kg'] = v(
    [[293.15, 1.09], [373.15, sig(1.0 / 0.3)]], 'kg solute / kg water',
    'PubChem CID 14798, Experimental Properties > Solubility: ILO-WHO ICSC 0360 "SODIUM HYDROXIDE" (20 degC) and HSDB record '
    '"SODIUM HYDROXIDE" (boiling water; original: O\'Neil, M.J. (ed.), The Merck Index, 14th ed., 2006, p. 1485)', pub(14798),
    'Solubility, ICSCs (reference #53): "Solubility in water, g/100ml at 20 degC: 109"; HSDB (reference #51): "1 g dissolves in '
    '0.9 mL water, 0.3 mL boiling water"', 'derived',
    'g per 100 mL / 100 and 1 g per 0.3 mL boiling water (100 degC) = 3.33 kg/kg, water density 1 kg/L. REPLACES [[293.15, 1.09]] '
    '(adds the boiling-water point)')
S['silver_nitrate'] = dict(S.get('silver_nitrate') or {}, water_solubility_kg_per_kg=v(
    [[273.15, 1.22], [463.15, 9.52]], 'kg solute / kg water', 'PubChem CID 24470, Experimental Properties > Solubility, HSDB record '
    '"SILVER NITRATE"', 'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/24470/JSON?heading=Solubility',
    'Solubility, HSDB (reference #35): "122 G SOL IN 100 CC WATER @ 0 degC"; "952 G SOL IN 100 CC WATER @ 190 degC"', 'derived',
    'g per 100 cc water / 100 with water density 1 kg/L; the same record also gives "245 g/100 g of water" (no temperature; '
    'interpolation gives 1.86 kg/kg at 25 degC)'))
S['sodium_carbonate'] = dict(S.get('sodium_carbonate') or {}, water_solubility_kg_per_kg=v(
    per_solution([(0, 6.0), (10, 8.5), (20, 17.0), (30, 28.0)]), 'kg solute / kg water',
    'PubChem CID 10340, Experimental Properties > Solubility, HSDB record "Sodium carbonate" (original: Kirk-Othmer Encyclopedia of '
    'Chemical Technology, as cited by HSDB)', 'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/10340/JSON?heading=Solubility',
    'Solubility, HSDB (reference #39): "Solubility in water at 0, 10, 20 and 30 degC is 6, 8.5, 17 and 28 wt %, respectively."',
    'derived', 'wt % of the solution w -> w / (100 - w). CONFLICT: the same record "In water, 30.7 g/100 g water at 25 degC" (CRC '
               '95th p. 4-89) vs 0.284 interpolated here; the series is kept for its temperature dependence. '
               'Clamped above 30 degC (the real curve peaks near 35 degC, decahydrate -> monohydrate)'))
S['ammonia'] = dict(S.get('ammonia') or {}, acid_base=v('base', '', 'PubChem CID 222, Dissociation Constants, HSDB record "Ammonia"',
                                                        'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/222/JSON?heading=Dissociation+Constants',
                                                        'Dissociation Constants, HSDB (reference #65): "Aqueous ammonia: ... pKb 4.751, Kb '
                                                        '1.774X10-5 at 25 degC"', 'documented'),
                    pKa=v(9.249, 'pKaH (25 degC) of NH4+', 'PubChem CID 222, Dissociation Constants, HSDB record "Ammonia"',
                          'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/222/JSON?heading=Dissociation+Constants',
                          'Dissociation Constants, HSDB (reference #65): "pKb 4.751, Kb 1.774X10-5 at 25 degC"', 'derived',
                          'pKaH = 14.000 - pKb (pKw 14.00 at 25 degC)'))

# p-cymene (photo-oxygenation by-product, new in substances.json this round)
S['p_cymene'] = {
    'boiling_point_K': v(450.0, 'K', 'NIST Chemistry WebBook (SRD 69), p-Cymene (CAS 99-87-6), Phase change data', nist('99876'),
                         'Phase change data, row "Tboil | 450. +- 1. | K | AVG | N/A | Average of 50 out of 52 values"', 'documented'),
    'melting_point_K': v(204.0, 'K', 'NIST Chemistry WebBook (SRD 69), p-Cymene (CAS 99-87-6), Phase change data', nist('99876'),
                         'Phase change data, row "Tfus | 204. +- 3. | K | AVG | N/A | Average of 12 values"', 'documented'),
    'dhvap_J_mol': v(44000.0, 'J/mol', 'NIST Chemistry WebBook (SRD 69), p-Cymene (CAS 99-87-6), Phase change data; original: Stephenson, '
                     'R.M.; Malanowski, S. Handbook of the Thermodynamics of Organic Compounds, 1987', nist('99876'),
                     'Enthalpy of vaporization, row "44.0 | 395. | A | Stephenson and Malanowski, 1987 | Based on data from 380. to 452. K"',
                     'derived', 'kJ x 1000; at 395 K, the value nearest the boiling point', T_K=395.0),
    'vapor_pressure_ref': vp_hsdb(7463, 'P-CYMENE', 1.50, 25, 34, '1.50 mm Hg at 25 degC',
                                  'ICSC (reference #45) "Vapor pressure, Pa at 20 degC: 200"'),
    'logP': v(4.10, 'log10 Kow', 'PubChem CID 7463, Experimental Properties > LogP, HSDB record "P-CYMENE"',
              'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/7463/JSON?heading=LogP', 'LogP, HSDB (reference #34): '
              '"log Kow = 4.10"', 'documented', 'Sangster (reference #89): 4.14'),
    'water_solubility_kg_per_kg': v([[298.15, 2.34e-5]], 'kg solute / kg water', 'PubChem CID 7463, Experimental Properties > Solubility, '
                                    'HSDB record "P-CYMENE"', 'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/7463/JSON?heading=Solubility',
                                    'Solubility, HSDB (reference #34): "In water, 23.4 mg/L at 25 degC"', 'derived', 'mg/L x 1e-6, water 1 kg/L'),
}
NIST_ANTOINE_R4_PHYSICS = {'p_cymene': {'cas': '99876', 'name': 'p-Cymene', 'rows': [
    ['380.19 to 451.57', '4.16214', '1599.29', '-65.491', 'McDonald, Shrader, et al., 1959', "Coefficents calculated by NIST from author's data.",
     'McDonald, R.A.; Shrader, S.A.; Stull, D.R., Vapor Pressures and Freezing Points of 30 Organics, J. Chem. Eng. Data, 1959, 4, 4, '
     '311-313, https://doi.org/10.1021/je60004a009 .']]}}
for _sid in ('sodium_chloride', 'sodium_sulfate', 'sodium_acetate', 'potassium_iodide', 'sodium_hydroxide', 'silver_nitrate'):
    S[_sid].setdefault('notes', []).append('material world (physics): filed as a solid in substances.json (phase "solid" with the solid '
                                           'density) - it dissolves by this water-solubility table in the world ledger')


NIST_ANTOINE = {'water': {'cas': '7732185',
           'name': 'Water',
           'rows': [['379. to 573.',
                     '3.55959',
                     '643.748',
                     '-198.043',
                     'Liu and Lindsay, 1970',
                     "Coefficents calculated by NIST from author's data.",
                     'Liu, C.-T. ; Lindsay, W.T., Jr. , Vapor Pressure of D_2O from 106 to 300 ºC , J. Chem. Eng. Data , 1970, 15, 4, 510-513, https://doi.org/10.1021/je60047a015 .'],
                    ['273. to 303.',
                     '5.40221',
                     '1838.675',
                     '-31.737',
                     'Bridgeman and Aldrich, 1964',
                     "Coefficents calculated by NIST from author's data.",
                     'Bridgeman, O.C. ; Aldrich, E.W. , Vapor Pressure Tables for Water , J. Heat Transfer , 1964, 86, 2, 279-286, https://doi.org/10.1115/1.3687121 .'],
                    ['304. to 333.',
                     '5.20389',
                     '1733.926',
                     '-39.485',
                     'Bridgeman and Aldrich, 1964',
                     "Coefficents calculated by NIST from author's data.",
                     'Bridgeman, O.C. ; Aldrich, E.W. , Vapor Pressure Tables for Water , J. Heat Transfer , 1964, 86, 2, 279-286, https://doi.org/10.1115/1.3687121 .'],
                    ['334. to 363.',
                     '5.0768',
                     '1659.793',
                     '-45.854',
                     'Bridgeman and Aldrich, 1964',
                     "Coefficents calculated by NIST from author's data.",
                     'Bridgeman, O.C. ; Aldrich, E.W. , Vapor Pressure Tables for Water , J. Heat Transfer , 1964, 86, 2, 279-286, https://doi.org/10.1115/1.3687121 .'],
                    ['344. to 373.',
                     '5.08354',
                     '1663.125',
                     '-45.622',
                     'Bridgeman and Aldrich, 1964',
                     "Coefficents calculated by NIST from author's data.",
                     'Bridgeman, O.C. ; Aldrich, E.W. , Vapor Pressure Tables for Water , J. Heat Transfer , 1964, 86, 2, 279-286, https://doi.org/10.1115/1.3687121 .'],
                    ['293. to 343.',
                     '6.20963',
                     '2354.731',
                     '7.559',
                     'Gubkov, Fermor, et al., 1964',
                     "Coefficents calculated by NIST from author's data.",
                     'Gubkov, A.N. ; Fermor, N.A. ; Smirnov, N.I. , Vapor Pressure of Mono-Poly Systems , Zh. Prikl. Khim. (Leningrad) , 1964, 37, 2204-2210.'],
                    ['255.9 to 373.',
                     '4.6543',
                     '1435.264',
                     '-64.848',
                     'Stull, 1947',
                     "Coefficents calculated by NIST from author's data.",
                     'Stull, Daniel R. , Vapor Pressure of Pure Substances. Organic and Inorganic Compounds , Ind. Eng. Chem. , 1947, 39, 4, 517-540, https://doi.org/10.1021/ie50448a022 .  Notes Go '
                     'To: Top , Phase change data , References Symbols used in this document: P_c Critical pressure P_triple Triple point pressure T_boil Boiling point T_c Critical temperature ρ_c '
                     'Critical density Data fro']]},
 'acetic_acid': {'cas': '64197',
                 'name': 'Acetic acid',
                 'rows': [['290.26 to 391.01',
                           '4.68206',
                           '1642.54',
                           '-39.764',
                           'McDonald, Shrader, et al., 1959',
                           '',
                           'McDonald, R.A. ; Shrader, S.A. ; Stull, D.R. , Vapor Pressures and Freezing Points of Thirty Pure Organic Compounds. , J. Chem. Eng. Data , 1959, 4, 4, 311-313, '
                           'https://doi.org/10.1021/je60004a009 .']]},
 'isoamyl_acetate': {'cas': '123922',
                     'name': '1-Butanol, 3-methyl-, acetate',
                     'rows': [['313.8 to 367.7',
                               '5.08047',
                               '1932.043',
                               '-28.698',
                               'Usanovich and Dembitskii, 1959',
                               "Coefficents calculated by NIST from author's data.",
                               'Usanovich, M. ; Dembitskii, A. , Vapor Pressure of Systems of Tin Chloride with Ethers , Zh. Obshch. Khim. , 1959, 29, 1771-1781.  Notes Go To: Top , Phase change '
                               'data , References Symbols used in this document: P_c Critical pressure T_boil Boiling point T_c Critical temperature Δ_vapH Enthalpy of vaporization Δ_vapH° Enthalpy '
                               'of vaporization at standard']]},
 'ethyl_acetate': {'cas': '141786',
                   'name': 'Ethyl Acetate',
                   'rows': [['288.73 to 348.98',
                             '4.22809',
                             '1245.702',
                             '-55.189',
                             'Polák and Mertl, 1965',
                             "Coefficents calculated by NIST from author's data.",
                             'Polák, J. ; Mertl, I. , Saturated vapour pressure of methyl acetate, ethyl acetate, n-propyl acetate, methyl propionate, and ethyl propionate , Collect. Czech. Chem. '
                             'Commun. , 1965, 30, 10, 3526-3528, https://doi.org/10.1135/cccc19653526 .']]},
 'ethanol': {'cas': '64175',
             'name': 'Ethanol',
             'rows': [['364.8 to 513.91',
                       '4.92531',
                       '1432.526',
                       '-61.819',
                       'Ambrose, Sprake, et al., 1975',
                       "Coefficents calculated by NIST from author's data.",
                       'Ambrose, D. ; Sprake, C.H.S. ; Townsend, R. , Thermodynamic Properties of Organic Oxygen Compounds. XXXVII. Vapour Pressures of Methanol, Ethanol, Pentan-1-ol, and Octan-1-ol '
                       'from the Normal Boiling Temperature to the Critical Temperature , J. Chem. Thermodyn. , 1975, 7, 2, 185-190, https://doi.org/10.1016/0021-9614(75)90267-0 .'],
                      ['292.77 to 366.63',
                       '5.24677',
                       '1598.673',
                       '-46.424',
                       'Ambrose and Sprake, 1970',
                       "Coefficents calculated by NIST from author's data.",
                       'Ambrose, D. ; Sprake, C.H.S. , Thermodynamic properties of organic oxygen compounds XXV. Vapour pressures and normal boiling temperatures of aliphatic alcohols , The Journal '
                       'of Chemical Thermodynamics , 1970, 2, 5, 631-645, https://doi.org/10.1016/0021-9614(70)90038-8 .'],
                      ['273. to 351.70',
                       '5.37229',
                       '1670.409',
                       '-40.191',
                       'Kretschmer and Wiebe, 1949',
                       "Coefficents calculated by NIST from author's data.",
                       'Kretschmer, Carl B. ; Wiebe, Richard. , Liquid-Vapor Equilibrium of Ethanol--Toluene Solutions , J. Am. Chem. Soc. , 1949, 71, 5, 1793-1797, '
                       'https://doi.org/10.1021/ja01173a076 .']]},
 'methanol': {'cas': '67561',
              'name': 'Methyl Alcohol',
              'rows': [['353.5 to 512.63',
                        '5.15853',
                        '1569.613',
                        '-34.846',
                        'Ambrose, Sprake, et al., 1975',
                        "Coefficents calculated by NIST from author's data.",
                        'Ambrose, D. ; Sprake, C.H.S. ; Townsend, R. , Thermodynamic Properties of Organic Oxygen Compounds. XXXVII. Vapour Pressures of Methanol, Ethanol, Pentan-1-ol, and '
                        'Octan-1-ol from the Normal Boiling Temperature to the Critical Temperature , J. Chem. Thermodyn. , 1975, 7, 2, 185-190, https://doi.org/10.1016/0021-9614(75)90267-0 .'],
                       ['288.1 to 356.83',
                        '5.20409',
                        '1581.341',
                        '-33.50',
                        'Ambrose and Sprake, 1970',
                        "Coefficents calculated by NIST from author's data.",
                        'Ambrose, D. ; Sprake, C.H.S. , Thermodynamic properties of organic oxygen compounds XXV. Vapour pressures and normal boiling temperatures of aliphatic alcohols , The Journal '
                        'of Chemical Thermodynamics , 1970, 2, 5, 631-645, https://doi.org/10.1016/0021-9614(70)90038-8 .'],
                       ['353. to 483.',
                        '5.31301',
                        '1676.569',
                        '-21.728',
                        'Hirata and Suda, 1967',
                        "Coefficents calculated by NIST from author's data.",
                        'Hirata, M. ; Suda, S. , Vapor Pressure on Methanol in High Pressure Regions , Kagaku Kogaku , 1967, 31, 4, 339-342, https://doi.org/10.1252/kakoronbunshu1953.31.339 .']]},
 'acetone': {'cas': '67641',
             'name': 'Acetone',
             'rows': [['259.16 to 507.60',
                       '4.42448',
                       '1312.253',
                       '-32.445',
                       'Ambrose, Sprake, et al., 1974',
                       "Coefficents calculated by NIST from author's data.",
                       'Ambrose, D. ; Sprake, C.H.S. ; Townsend, R. , Thermodynamic properties of organic oxygen compounds XXXIII. The vapour pressure of acetone , The Journal of Chemical '
                       'Thermodynamics , 1974, 6, 7, 693-700, https://doi.org/10.1016/0021-9614(74)90119-0 .']]},
 'hexane': {'cas': '110543',
            'name': 'n-Hexane',
            'rows': [['177.70 to 264.93',
                      '3.45604',
                      '1044.038',
                      '-53.893',
                      'Carruth and Kobayashi, 1973',
                      "Coefficents calculated by NIST from author's data.",
                      'Carruth, Grant F. ; Kobayashi, Riki , Vapor pressure of normal paraffins ethane through n-decane from their triple points to about 10 mm mercury , J. Chem. Eng. Data , 1973, '
                      '18, 2, 115-126, https://doi.org/10.1021/je60057a009 .'],
                     ['286.18 to 342.69',
                      '4.00266',
                      '1171.53',
                      '-48.784',
                      'Williamham, Taylor, et al., 1945',
                      '',
                      'Williamham, C.B. ; Taylor, W.J. ; Pignocco, J.M. ; Rossini, F.D. , Vapor Pressures and Boiling Points of Some Paraffin, Alkylcyclopentane, Alkylcyclohexane, and Alkylbenzene '
                      'Hydrocarbons , J. Res. Natl. Bur. Stand. (U.S.) , 1945, 35, 3, 219-244, https://doi.org/10.6028/jres.035.009 .']]},
 'toluene': {'cas': '108883',
             'name': 'Toluene',
             'rows': [['273.13 to 297.89',
                       '4.23679',
                       '1426.448',
                       '-45.957',
                       'Besley and Bottomley, 1974',
                       "Coefficents calculated by NIST from author's data.",
                       'Besley, L.M. ; Bottomley, G.A. , Vapour Pressure of Toluene from 273.15 to 298.15 K , J. Chem. Thermodyn. , 1974, 6, 6, 577-580, https://doi.org/10.1016/0021-9614(74)90045-7 '
                       '.'],
                      ['303. to 343.',
                       '4.08245',
                       '1346.382',
                       '-53.508',
                       'Gaw and Swinton, 1968, 2',
                       "Coefficents calculated by NIST from author's data.",
                       'Gaw, W.J. ; Swinton, F.L. , Thermodynamic Properties of Binary Systems Containing Hexafluorobenzene. Part 3. Excess Gibbs Free Energy of the System Hexafluorobenzene + '
                       'Cyclohexane , Trans. Faraday Soc. , 1968, 64, 637-647, https://doi.org/10.1039/tf9686400637 .'],
                      ['420.00 to 580.00',
                       '4.54436',
                       '1738.123',
                       '0.394',
                       'Ambrose, Broderick, et al., 1967',
                       "Coefficents calculated by NIST from author's data.",
                       'Ambrose, D. ; Broderick, B.E. ; Townsend, R. , The Vapour Pressures Above the Normal Boiling Point and the Critical Pressures of Some Aromatic Hydrocarbons , J. Chem. Soc. A: '
                       ', 1967, 633-641, https://doi.org/10.1039/j19670000633 .'],
                      ['308.52 to 384.66',
                       '4.07827',
                       '1343.943',
                       '-53.773',
                       'Williamham, Taylor, et al., 1945',
                       '',
                       'Williamham, C.B. ; Taylor, W.J. ; Pignocco, J.M. ; Rossini, F.D. , Vapor Pressures and Boiling Points of Some Paraffin, Alkylcyclopentane, Alkylcyclohexane, and Alkylbenzene '
                       'Hydrocarbons , J. Res. Natl. Bur. Stand. (U.S.) , 1945, 35, 3, 219-244, https://doi.org/10.6028/jres.035.009 .'],
                      ['273. to 323.',
                       '4.14157',
                       '1377.578',
                       '-50.507',
                       'Pitzer and Scott, 1943',
                       "Coefficents calculated by NIST from author's data.",
                       'Pitzer, K.S. ; Scott, D.W. , The thermodynamics and molecular structure of benzene and its methyl derivatives , J. Am. Chem. Soc. , 1943, 65, 803-829.']]},
 'aniline': {'cas': '62533',
             'name': 'Aniline',
             'rows': [['304. to 457.',
                       '4.34541',
                       '1661.858',
                       '-74.048',
                       'Hatton, Hildenbrand, et al., 1962, 2',
                       "Coefficents calculated by NIST from author's data.",
                       'Hatton, W.E. ; Hildenbrand, D.L. ; Sinke, G.C. ; Stull, D.R. , Chemical thermodynamic properties of aniline , J. Chem. Eng. Data , 1962, 7, 229-231.']]},
 'nitrobenzene': {'cas': '98953',
                  'name': 'Benzene, nitro-',
                  'rows': [['407.3 to 483.78',
                            '4.21553',
                            '1727.592',
                            '-73.438',
                            'Brown, 1952',
                            "Coefficents calculated by NIST from author's data.",
                            'Brown, I. , Liquid-Vapour Equilibria. III. The Systems Benzene-n-Heptane, n-Hexane-Chlorobenzene, and cycloHexane-Nitrobenzene , Aust. J. Sci. Res. Ser. A: , 1952, 5, '
                            '530-540.']]},
 'methyl_benzoate': {'cas': '93583',
                     'name': 'Benzoic acid, methyl ester',
                     'rows': [['384.03 to 472.3',
                               '1.95374',
                               '474.908',
                               '-232.81',
                               'Dreisbach and Shrader, 1949',
                               "Coefficents calculated by NIST from author's data.",
                               'Dreisbach, R.R. ; Shrader, S.A. , Vapor Pressure--Temperature Data on Some Organic Compounds , Ind. Eng. Chem. , 1949, 41, 12, 2879-2880, '
                               'https://doi.org/10.1021/ie50480a054 .']]},
 'bromobenzene': {'cas': '108861',
                  'name': 'Benzene, bromo-',
                  'rows': [['329.22 to 427.39',
                            '4.07202',
                            '1495.044',
                            '-61.508',
                            'Dreyer, Martin, et al., 1955',
                            "Coefficents calculated by NIST from author's data.",
                            'Dreyer, R. ; Martin, W. ; von Weber, U. , Die S?ttigungsdampfdrucke von Benzol, Toluol, ?thylbenzol, Styrol, Cumol und Brombenzol zwischen 10 und 760 Torr , J. Prakt. '
                            'Chem. , 1955, 1, 5-6, 324-328, https://doi.org/10.1002/prac.19550010508 .']]},
 'methyl_salicylate': {'cas': '119368',
                       'name': 'Methyl salicylate',
                       'rows': [['352. to 493.7',
                                 '4.02455',
                                 '1585.874',
                                 '-99.173',
                                 'Matthews, Sumner, et al., 1950',
                                 "Coefficents calculated by NIST from author's data.",
                                 'Matthews, J.B. ; Sumner, J.F. ; Moelwyn-Hughes, E.A. , The Vapour Pressures of Certain Liquids , Trans. Faraday Soc. , 1950, 46, 797-803, '
                                 'https://doi.org/10.1039/tf9504600797 .  Notes Go To: Top , Phase change data , References Symbols used in this document: T_boil Boiling point T_c Critical '
                                 'temperature Δ_vapH Enthalpy of vaporization Data from NIST Stand']]},
 'butyl_acetate': {'cas': '123864',
                   'name': 'Acetic acid, butyl ester',
                   'rows': [['332.89 to 399.24',
                             '4.26803',
                             '1440.231',
                             '-61.362',
                             'Kliment, Fried, et al., 1964',
                             "Coefficents calculated by NIST from author's data.",
                             'Kliment, V. ; Fried, V. ; Pick, J. , Gleichgewicht flüssigkeit-dampf XXXIII. Systeme butylacetat-phenol und wasser-phenol , Collect. Czech. Chem. Commun. , 1964, 29, 9, '
                             '2008-2015, https://doi.org/10.1135/cccc19642008 .']]},
 'cyclohexane': {'cas': '110827',
                 'name': 'Cyclohexane',
                 'rows': [['323. to 523.',
                           '4.13983',
                           '1316.554',
                           '-35.581',
                           'Kerns, Anthony, et al., 1974',
                           "Coefficents calculated by NIST from author's data.",
                           'Kerns, W.J. ; Anthony, R.G. ; Eubank, P.T. , Volumetric Properties of Cyclohexane Vapor , AIChE Symp. Ser. , 1974, 70, 140, 14-21.'],
                          ['303. to 343.',
                           '3.9920',
                           '1216.93',
                           '-48.621',
                           'Gaw and Swinton, 1968, 2',
                           "Coefficents calculated by NIST from author's data.",
                           'Gaw, W.J. ; Swinton, F.L. , Thermodynamic Properties of Binary Systems Containing Hexafluorobenzene. Part 3. Excess Gibbs Free Energy of the System Hexafluorobenzene + '
                           'Cyclohexane , Trans. Faraday Soc. , 1968, 64, 637-647, https://doi.org/10.1039/tf9686400637 .'],
                          ['315.70 to 353.90',
                           '3.17125',
                           '780.637',
                           '-107.29',
                           'Marinichev and Susarev, 1965, 2',
                           "Coefficents calculated by NIST from author's data.",
                           'Marinichev, A.N. ; Susarev, M.P. , Study of a Liquid-Vapor Equilibrium in the Systems of Acetone/Methanol and Acetone/Cyclohexane at Temperatures 35, 45, 55 ºC and '
                           'Pressure 760 Torr , Zh. Prikl. Khim. (Moscow) , 1965, 38, 378-383.'],
                          ['293.06 to 354.73',
                           '3.96988',
                           '1203.526',
                           '-50.287',
                           'Williamham, Taylor, et al., 1945',
                           '',
                           'Williamham, C.B. ; Taylor, W.J. ; Pignocco, J.M. ; Rossini, F.D. , Vapor Pressures and Boiling Points of Some Paraffin, Alkylcyclopentane, Alkylcyclohexane, and '
                           'Alkylbenzene Hydrocarbons , J. Res. Natl. Bur. Stand. (U.S.) , 1945, 35, 3, 219-244, https://doi.org/10.6028/jres.035.009 .']]},
 'acetic_anhydride': {'cas': '108247',
                      'name': 'Acetic anhydride',
                      'rows': [['335.99 to 412.57',
                                '4.24655',
                                '1427.77',
                                '-75.113',
                                'McDonald, Shrader, et al., 1959',
                                '',
                                'McDonald, R.A. ; Shrader, S.A. ; Stull, D.R. , Vapor Pressures and Freezing Points of Thirty Pure Organic Compounds. , J. Chem. Eng. Data , 1959, 4, 4, 311-313, '
                                'https://doi.org/10.1021/je60004a009 .  Notes Go To: Top , Phase change data , References Symbols used in this document: P_c Critical pressure T_boil Boiling point '
                                'T_c Critical temperature T_fus F']]},
 'acetanilide': {'cas': '103844',
                 'name': 'Acetamide, N-phenyl-',
                 'rows': [['387. to 576.9',
                           '5.37284',
                           '2920.325',
                           '-32.916',
                           'Stull, 1947',
                           "Coefficents calculated by NIST from author's data.",
                           'Stull, Daniel R. , Vapor Pressure of Pure Substances. Organic and Inorganic Compounds , Ind. Eng. Chem. , 1947, 39, 4, 517-540, https://doi.org/10.1021/ie50448a022 .']]},
 'benzoic_acid': {'cas': '65850',
                  'name': 'Benzoic acid',
                  'rows': [['369. to 522.4',
                            '4.47834',
                            '1771.357',
                            '-127.484',
                            'Stull, 1947',
                            "Coefficents calculated by NIST from author's data.",
                            'Stull, Daniel R. , Vapor Pressure of Pure Substances. Organic and Inorganic Compounds , Ind. Eng. Chem. , 1947, 39, 4, 517-540, https://doi.org/10.1021/ie50448a022 .']]},
 'biphenyl': {'cas': '92524',
              'name': 'Biphenyl',
              'rows': [['342.3 to 544.3',
                        '4.35685',
                        '1987.623',
                        '-71.556',
                        'Cunningham, 1930, 2',
                        "Coefficents calculated by NIST from author's data.",
                        'Cunningham, G.B. , Diphenyl (C_6H_5-C_6H_5). May Solve Reheating Problem , Power , 1930, 72, 374-377.']]},
 'salicylic_acid': {'cas': '69727',
                    'name': 'Salicylic acid',
                    'rows': [['386.8 to 529.',
                              '3.57377',
                              '1126.012',
                              '-212.625',
                              'Stull, 1947',
                              "Coefficents calculated by NIST from author's data.",
                              'Stull, Daniel R. , Vapor Pressure of Pure Substances. Organic and Inorganic Compounds , Ind. Eng. Chem. , 1947, 39, 4, 517-540, https://doi.org/10.1021/ie50448a022 '
                              '.']]}}

NIST_ANTOINE.update(NIST_ANTOINE_R4_CHEMDATA)      # material world (chemdata): new liquids only; no existing set replaced
NIST_ANTOINE.update(NIST_ANTOINE_R4_PHYSICS)       # material world (physics): p-cymene
ANTOINE_UNIT = 'log10(P/bar) = A - B/(T + C), T in K'
ANTOINE_EXCLUDE = {
    ('water', 'Liu and Lindsay, 1970'): 'row "379. to 573. | 3.55959 | 643.748 | -198.043 | Liu and Lindsay, 1970" left out: the '
                                        'cited paper is "Vapor Pressure of D_2O from 106 to 300 ºC" (heavy water, not H2O)',
}
ANTOINE_NOTES = {
    'benzoic_acid': 'the range starts at 369 K, below the melting point (395.5 K); NIST does not mark which of Stull\'s points '
                    'are over the solid. P = 0.98 bar at the normal boiling point 522.35 K',
    'salicylic_acid': 'the range starts at 386.8 K, below the melting point (432.15 K); NIST does not mark which of Stull\'s '
                      'points are over the solid. No normal boiling point is set in this file (ICSC: sublimes at 256 degC); '
                      'the fit reaches 1 bar near 527 K',
    'acetanilide': 'range starts at the melting point (387.45 K): liquid',
    'biphenyl': 'range starts at the melting point (342.15 K): liquid. P = 1.03 bar at the normal boiling point 529.25 K',
    'methyl_benzoate': 'unusual-looking coefficients (A = 1.95374, C = -232.81) as printed by NIST; they give 0.93 bar at the '
                       'normal boiling point 472.15 K',
    'nitrobenzene': 'range ends at 483.78 K, just below the normal boiling point 483.95 K',
    'aniline': 'range ends at 457 K, just below the normal boiling point 457.25 K',
}


def antoine_entry(sid, rec):
    keep, dropped = [], []
    for row in rec['rows']:
        why = ANTOINE_EXCLUDE.get((sid, row[4]))
        (dropped if why else keep).append(why or row)
    vals, srcs = [], []
    for T, A, B, C, ref, comment, cit in keep:
        lo, hi = [float(x) for x in T.split(' to ')]
        vals.append({'A': float(A), 'B': float(B), 'C': float(C), 'T_min_K': lo, 'T_max_K': hi})
        srcs.append({'T_range': T + ' K', 'reference': ref, 'citation': cit, 'nist_comment': comment})
    cites = []
    for x in srcs:
        if x['citation'] not in cites:
            cites.append(x['citation'])
    locator = ('Phase change data > Antoine Equation Parameters ("log10(P) = A - (B / (T + C)); P = vapor pressure (bar); '
               'T = temperature (K)"), row(s): ' + '; '.join('"%s | %s | %s | %s | %s"' % tuple(r[:5]) for r in keep))
    note = 'coefficients and temperature limits used exactly as printed (the "lo to hi" range is split into T_min_K/T_max_K)'
    if len(vals) > 1:
        note += ('; several ranges: list order = NIST table order, ranges may overlap (the overlapping fits agree within '
                 'about 1 % at the overlap midpoints); per-range reference and NIST comment in range_sources')
    if sid in ANTOINE_NOTES:
        note += '; ' + ANTOINE_NOTES[sid]
    for why in dropped:
        note += '; ' + why
    return v(vals[0] if len(vals) == 1 else vals, ANTOINE_UNIT,
             'NIST Chemistry WebBook (SRD 69), %s (CAS %s), Phase change data, Antoine Equation Parameters; original(s): %s'
             % (rec['name'], rec['cas'], ' | '.join(cites)), nist(rec['cas']), locator, 'documented', note,
             range_sources=srcs)


for _sid, _rec in NIST_ANTOINE.items():
    S[_sid]['antoine'] = antoine_entry(_sid, _rec)

# 2026-10-26: substances.json has acetonitrile boiling_point_K 293.15 (wrong); NIST average 354.8 +- 0.4 K
S['acetonitrile'] = {'boiling_point_K': v(354.8, 'K', 'NIST Chemistry WebBook (SRD 69), Acetonitrile (CAS 75-05-8), Phase change data',
                                          'https://webbook.nist.gov/cgi/cbook.cgi?ID=C75058&Mask=4', 'Phase change data, row "T_boil | 354.8 +- 0.4 | K | AVG | N/A | Average of 46 out of 51 values"',
                                          'documented', note='OVERRIDES substances.json (293.15 K, an error: that is room temperature); NIST average of 46 of 51 values',
                                          overrides_substances_json={'table_value': 293.15, 'reason': 'the table value is room temperature, not the boiling point'}),
                     # material world: water-miscible solvents take water up from humid air (world/atmosphere.py: logP <= 0.5)
                     'logP': logp_hansch(6342, 'ACETONITRILE', -0.34, 4, ('Hazardous Substances Data Bank (HSDB)', 45))}
S['tetrahydrofuran'] = {'logP': logp_hansch(8028, 'Tetrahydrofuran', 0.46, 9, ('Hazardous Substances Data Bank (HSDB)', 54)),
                        'notes': ['material world (2026-10-28): only logP (world/atmosphere.py, water uptake of water-miscible solvents).']}

MISSING = {
    'water': [],
    'isoamyl_alcohol': ['antoine'],
    'sulfuric_acid': ['pKa', 'dhvap_J_mol', 'antoine'],
    'sodium_bicarbonate': ['melting_point_K'],
    'hydrochloric_acid': ['melting_point_K', 'boiling_point_K', 'pKa'],
    'salicylic_acid': ['boiling_point_K', 'dhvap_J_mol'],
    'acetic_anhydride': ['logP'],
    'aspirin': ['boiling_point_K', 'dhvap_J_mol'],
    'phenylboronic_acid': ['melting_point_K', 'boiling_point_K', 'dhvap_J_mol', 'logP'],
    'alpha_terpinene': ['melting_point_K', 'dhvap_J_mol', 'water_solubility_kg_per_kg', 'antoine'],
    'ascaridole': ['boiling_point_K', 'dhvap_J_mol', 'water_solubility_kg_per_kg', 'logP', 'antoine'],
    'rose_bengal': ['melting_point_K', 'water_solubility_kg_per_kg', 'logP'],
}
MISSING.update({   # material world (chemdata): fields searched for the new entries and not found in the opened sources
    'potassium_bicarbonate': ['melting_point_K'],
    'cinnamyl_alcohol': ['water_solubility_kg_per_kg'],
    'phenylpropanol': ['melting_point_K'],
    'phenylpropyl_acetate': ['melting_point_K', 'water_solubility_kg_per_kg', 'logP', 'antoine'],
})
MISSING = {k: v_ for k, v_ in MISSING.items() if v_}

# ---------------------------------------------------------------- material world (2026-10-27): liquid-sample analysis
# sucrose dissolves in the ledger (polarimetry / density of sugar solutions, labtasks l4_liquid sucrose_assay)
S.setdefault('sucrose', {})['water_solubility_kg_per_kg'] = v(
    [[298.15, 2.0]], 'kg solute / kg water',
    'PubChem CID 5988, Experimental Properties > Solubility, ILO-WHO International Chemical Safety Cards (ICSC) record "SUCROSE"',
    pub(5988), 'Solubility, ICSC (reference #77): "Solubility in water, g/100ml at 25 degC: 200"', 'derived',
    'g per 100 mL of water -> kg per kg water with the water density taken as 1 kg/L: 200 / 100 = 2.0; agrees with HSDB (reference #55, '
    'Yalkowsky & Dannenfelser, AQUASOL 1992) "water solubility = 2.12X10+6 mg/l @ 25 degC" (2.1 kg/L of solution) and the Merck Index '
    '"1 g dissolves in 0.5 ml water" (HSDB #55)')

# ---------------------------------------------------------------- material world, 2026-10-27): sodium benzoate dissolves
# in the water (saponification of methyl benzoate; two-phase extractions)
S.setdefault('sodium_benzoate', {})['water_solubility_kg_per_kg'] = v(
    [[293.15, 0.63], [373.15, 0.714]], 'kg solute / kg water',
    'PubChem CID 517055, Experimental Properties > Solubility: ILO-WHO International Chemical Safety Cards (ICSC) record "SODIUM '
    'BENZOATE" (20 degC) and the HSDB record citing the Merck Index (boiling water)', pub(517055),
    'Solubility, ICSC (reference #38): "Solubility in water, g/100ml at 20 degC: 63"; HSDB (reference #36, O\'Neil, The Merck Index): '
    '"1 g dissolves in 1.8 mL water, 1.4 mL boiling water, about 75 mL alcohol" (Merck Index p. 1594)', 'derived',
    'g per 100 mL of water -> kg per kg water with the water density taken as 1 kg/L: 63 / 100 = 0.63 at 293.15 K; 1 g in 1.4 mL boiling '
    'water -> 1 / 1.4 = 0.714 at 373.15 K')

# ---------------------------------------------------------------- material world (2026-10-28): caffeine dissolves in water (HPLC / SFC
# assay standards made up from the reference substance)
S.setdefault('caffeine', {})['water_solubility_kg_per_kg'] = v(
    [[298.15, 0.0216], [353.15, 0.182], [373.15, 0.667]], 'kg solute / kg water',
    'PubChem CID 2519, Experimental Properties > Solubility: Hazardous Substances Data Bank (HSDB) record "CAFFEINE" citing Yalkowsky, He & '
    'Jain, Handbook of Aqueous Solubility Data 2nd ed. (CRC 2010) p.506 (25 degC) and the Merck Index 15th ed. (2013) p.289 (80 degC, boiling)',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/2519/JSON?heading=Solubility',
    'Solubility, HSDB (reference #66): "In water, 2.16X10+4 mg/L at 25 degC" (Yalkowsky); "1 gm dissolves in 46 mL water, 5.5 mL water at '
    '80 degC, 1.5 mL boiling water" (Merck Index); ICSC (reference #86) "Solubility in water, g/100ml: 2.17" agrees', 'derived',
    'mg/L of solution taken as per kg of water (water density 1 kg/L; 2.16e4 mg/L -> 0.0216 kg/kg) at 298.15 K; 1 g in 5.5 mL water at '
    '80 degC -> 1 / 5.5 = 0.182 at 353.15 K; 1 g in 1.5 mL boiling water -> 0.667 at 373.15 K')

# ---------------------------------------------------------------- material world, 2026-10-28): anhydrous copper(II) sulfate dissolves
# in water (copper plating / electrogravimetry / RDE baths, world/bridges_echem.py)
S.setdefault('copper_sulfate', {})['water_solubility_kg_per_kg'] = v(
    [[293.15, 0.203]], 'kg solute / kg water',
    'PubChem CID 24462, Experimental Properties > Solubility: ILO-WHO International Chemical Safety Cards (ICSC) record "COPPER SULFATE '
    '(anhydrous)"', 'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/24462/JSON?heading=Solubility',
    'Solubility, ICSC (reference #41): "Solubility in water, g/l at 20 degC: 203 (freely soluble)"', 'derived',
    'g per L of water -> kg per kg water with the water density taken as 1 kg/L: 203 / 1000 = 0.203 at 293.15 K (single point: the HSDB '
    'values on the same page, "243 g/l @ 0 degC" and "75.4 g/100 cc water @ 100 degC", do not say whether they are on the anhydrous or the '
    'pentahydrate basis, so they are not used)')

# ---------------------------------------------------------------- material world (2026-10-28): molecular-spectroscopy references
# quinine sulfate dihydrate dissolves in the ledger (fluorescence standards made up from the solid: world/bridges_spectroscopy.py)
S.setdefault('quinine_sulfate_dihydrate', {})['water_solubility_kg_per_kg'] = v(
    [[293.15, sig(1.0 / 810.0)]], 'kg solute / kg water',
    'Thermo Scientific Chemicals (Acros Organics) quinine sulfate dihydrate 99 %, catalogue AC163710100, product data (CAS 6119-70-6, FW '
    '782.96) citing The Merck Index 15th ed., entry 8177', 'https://www.govsci.com/product-detail/Fisher--Scientific/AC163710100/EA/',
    'Solubility Information: "Solubility in water: 1g/810mL (20 degC). Other solubilities: 1g/120mL alcohol, slightly soluble in chloroform and '
    'ether"; Merck Index Reference "15, 8177"', 'derived',
    'g per mL of water -> kg per kg water with the water density taken as 1 kg/L: 1 / 810 = 0.001235 at 293.15 K; the salt is more '
    'soluble in dilute acid (the ledger has no acid effect on solubility: the value is the lower one, for neutral water)')
# (1S)- and (1R)-10-camphorsulfonic acid: a LOWER BOUND only (no cited saturation value found): the supplier specifies the optical rotation of
# a 2 g/100 mL aqueous solution, so at least 0.02 kg/kg dissolves; enantiomers have identical solubility in an achiral solvent
for _sid in ('camphorsulfonic_acid_1s', 'camphorsulfonic_acid_1r'):
    S.setdefault(_sid, {})['water_solubility_kg_per_kg'] = v(
        [[293.15, 0.02]], 'kg solute / kg water',
        'Thermo Scientific Chemicals (1S)-(+)-camphor-10-sulfonic acid 98+ %, catalogue A16179 (CAS 3144-16-9), specification',
        'https://www.thermofisher.com/order/catalog/product/A16179.22',
        'Optical rotation: "+21 (c=2 in water)" - a 2 g/100 mL aqueous solution is the specification condition', 'derived',
        'LOWER BOUND: 2 g per 100 mL of water -> 0.02 kg/kg (water 1 kg/L); the true solubility is higher (no cited value found); '
        'the (1R)-(-) enantiomer takes the same value (enantiomers: identical solubility in water)')

# ---------------------------------------------------------------- material world (2026-10-28): PEG grades dissolve in water (ultrafiltration /
# AF4 feeds made up from the solid; chemlab/world/polymer.py).  Dow typical properties of CARBOWAX SENTRY PEG 3350 USP / PEG 8000 NF as listed
# by the distributor (search-indexed product pages; the Dow selection guide itself was not reachable): "Solubility in Water (at 20 degC)"
for _sid, _wt, _url in (('peg_3350', 67.0, 'https://www.tilleydistributionproducts.com/products/carbowax-sentry-peg-dow-lqoe3mgi'),
                        ('peg_8000', 63.0, 'https://www.tilleydistributionproducts.com/products/carbowax-sentry-peg-dow-tupdy6y3')):
    S.setdefault(_sid, {})['water_solubility_kg_per_kg'] = v(
        [[293.15, sig(_wt / (100.0 - _wt))]], 'kg solute / kg water',
        'Dow CARBOWAX SENTRY Polyethylene Glycol %s, typical properties (distributor listing of the Dow data sheet)' % _sid.split('_')[1], _url,
        'Typical properties: "Solubility in Water (at 20 degC) %g wt. %%"' % _wt, 'derived',
        'wt %% of the saturated solution -> kg PEG per kg water: %g / (100 - %g)' % (_wt, _wt))

# ---------------------------------------------------------------- material world (2026-10-28): solutes of the property meters dissolve in
# water (osmolality / water activity / pycnometry samples made up from the solids: world/bridges_props.py, labtasks/l4_props.py)
S.setdefault('potassium_chloride', {})['water_solubility_kg_per_kg'] = v(
    [[298.15, 0.355], [373.15, 0.556]], 'kg solute / kg water',
    'PubChem CID 4873, Experimental Properties > Solubility: Hazardous Substances Data Bank (HSDB) record "POTASSIUM CHLORIDE"',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/4873/JSON?heading=Solubility',
    'Solubility, HSDB (reference #50): "In water, 35.5 g/100 g water at 25 degC"; "1 g dissolves in 2.8 mL water, 1.8 mL boiling water"', 'derived',
    'g per 100 g water -> kg per kg water: 35.5 / 100 = 0.355 at 298.15 K; 1 g in 1.8 mL boiling water (water density taken as 1 kg/L) -> '
    '1 / 1.8 = 0.556 at 373.15 K')
S.setdefault('glucose', {})['water_solubility_kg_per_kg'] = v(
    [[293.15, 0.479], [303.15, 0.546]], 'kg solute / kg water',
    'PubChem CID 5793, Experimental Properties > Solubility: Hazardous Substances Data Bank (HSDB) record "D-GLUCOSE"',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/5793/JSON?heading=Solubility',
    'Solubility, HSDB (reference #64): "In water, 5.46X10+5 mg/L at 30 degC, 4.79X10+5 mg/L at 20 degC"; "Very soluble in water"', 'derived',
    'mg/L taken as per kg of water (water density 1 kg/L): 4.79e5 mg/L -> 0.479 at 293.15 K, 5.46e5 mg/L -> 0.546 at 303.15 K (a lower '
    'bound: other handbooks give about 0.9 kg/kg at 25 degC; the property-meter samples stay far below either)')
S.setdefault('glycine', {})['water_solubility_kg_per_kg'] = v(
    [[298.15, 0.250], [323.15, 0.391], [348.15, 0.544], [373.15, 0.672]], 'kg solute / kg water',
    'PubChem CID 750, Experimental Properties > Solubility: Hazardous Substances Data Bank (HSDB) record "GLYCINE"',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/750/JSON?heading=Solubility',
    'Solubility, HSDB (reference #62): "Solubility in 100 ml water @ 25 degC: 25.0 g; @ 50 degC: 39.1 g; @ 75 degC: 54.4 g; @ 100 degC: 67.2 g"; '
    '"water solubility = 2.49X10+5 mg/l @ 25 degC" agrees', 'derived',
    'g per 100 mL of water -> kg per kg water with the water density taken as 1 kg/L')
S.setdefault('potassium_hydrogen_phthalate', {})['water_solubility_kg_per_kg'] = v(
    [[293.15, 0.080]], 'kg solute / kg water',
    'Merck Millipore product 104874 "Potassium hydrogen phthalate" (product data, as cited in the Wikipedia infobox, archived 2014-08-21); '
    'Fisher Scientific MSDS "Potassium Hydrogen Phthalate" (section 9) gives the same value; PubChem CID 23676735 lists no solubility',
    'https://en.wikipedia.org/wiki/Potassium_hydrogen_phthalate',
    'Solubility in water "80 g/L (20 degC)" (Merck 104874); Fisher MSDS "Solubility in water: 80 g/L @ 20 degC"', 'derived',
    'g per L of water -> kg per kg water with the water density taken as 1 kg/L: 0.080 at 293.15 K, single point (the KHP primary standard '
    'dissolves for acid-base titrations)')
# ammonium chloride is 'aqueous' in substances.json (a reaction template uses it as an aqueous species; shared with Matterix): the
# world layer files the dry salt as the solid it is and lets the ledger dissolve it (decision R3, 2026-10-28)
S.setdefault('ammonium_chloride', {})['phase'] = v(
    'solid', None,
    'PubChem CID 25517, Experimental Properties > Physical Description / Solubility: Hazardous Substances Data Bank (HSDB) record "AMMONIUM CHLORIDE"',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/25517/JSON?heading=Solubility',
    'HSDB: "Strongly endothermic; sublimes without melting; somewhat hygroscopic; tendency to cake" (a white crystalline salt at room temperature)',
    'documented', 'world-side phase of the pure salt (substances.json keeps aqueous for the reaction template);')
S.setdefault('ammonium_chloride', {})['density_kg_m3'] = v(
    1519.0, 'kg/m3',
    'PubChem CID 25517, Experimental Properties > Density: HSDB record "AMMONIUM CHLORIDE"',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/25517/JSON?heading=Density',
    'HSDB: "1.519 g/cu cm" (other entries 1.53 at 25 degC)', 'documented', 'crystal density of the solid salt')
S.setdefault('ammonium_chloride', {})['water_solubility_kg_per_kg'] = v(
    [[298.15, 0.395]], 'kg solute / kg water',
    'PubChem CID 25517, Experimental Properties > Solubility: HSDB record "AMMONIUM CHLORIDE"',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/25517/JSON?heading=Solubility',
    'HSDB: "In water, 39.5 g/100 g water at 25 degC"; "28.3% (wt/wt) in water at 25 degC" agrees (0.283 / 0.717 = 0.395)', 'derived',
    'g per 100 g water -> kg per kg water: 0.395 at 298.15 K, single point')
S.setdefault('urea', {})['water_solubility_kg_per_kg'] = v(
    [[298.15, 0.545]], 'kg solute / kg water',
    'PubChem CID 1176, Experimental Properties > Solubility: Hazardous Substances Data Bank (HSDB) record "UREA"',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/1176/JSON?heading=Solubility',
    'Solubility, HSDB (reference #85): "In water, 5.45X10+5 mg/l @ 25 degC"; DrugBank (reference #51) 545000 mg/L at 25 degC agrees', 'derived',
    'mg/L taken as per kg of water (water density 1 kg/L): 0.545 at 298.15 K, single point')


# ---------------------------------------------------------------- material world (2026-10-28): solutes of the particle / fibre making bridges
# (spray-dryer feed, encapsulator alginate and gelling bath; world/bridges_form.py) dissolve in water
S.setdefault('mannitol', {})['water_solubility_kg_per_kg'] = v(
    [[298.15, 0.216]], 'kg solute / kg water',
    'PubChem CID 6251, Experimental Properties > Solubility: Hazardous Substances Data Bank (HSDB) record "MANNITOL"',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/6251/JSON?heading=Solubility',
    'Solubility, HSDB: "In water, 2.16X10+5 mg/l @ 25 degC"; "1 g in about 5.5 ml water; more sol in hot water"', 'derived',
    'mg/L taken as per kg of water (water density 1 kg/L): 0.216 at 298.15 K, single point')
S.setdefault('calcium_chloride', {})['water_solubility_kg_per_kg'] = v(
    [[293.15, 0.745], [298.15, 0.813]], 'kg solute / kg water',
    'PubChem CID 5284359, Experimental Properties > Solubility: HSDB record "CALCIUM CHLORIDE" and ILO-WHO ICSC',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/5284359/JSON?heading=Solubility',
    'Solubility, HSDB: "81.3 g/100 g water at 25 degC"; ICSC: "Solubility in water, g/100ml at 20 degC: 74.5 (good)"', 'derived',
    'g per 100 g water -> kg/kg (25 degC); g per 100 mL with the water density taken as 1 kg/L (20 degC)')
S.setdefault('sodium_alginate', {})['water_solubility_kg_per_kg'] = v(
    [[298.15, 0.0256]], 'kg solute / kg water',
    'BUCHI Encapsulator B-390 operation manual, version E (references/manuals/buchi_encapsulatorb, not included), Table 6-2 p.38',
    None,
    'Table 6-2 "Recommended alginate concentration (based on dry weight) for different nozzle diameters": working range up to 2.5 % (300 to 500 um nozzles)',
    'derived',
    'LOWER BOUND: alginate solutions of 2.5 % w/w are worked with -> 0.025 / 0.975 = 0.0256 kg per kg water; sodium alginate dissolves (JECFA: '
    '"dissolves slowly in water, forming a viscous solution") but no saturation value was found - the viscosity, not a solubility, limits real '
    'solutions')


# ---------------------------------------------------------------- material world (2026-10-28): vanillin water solubility (vanilla extract)
S.setdefault('vanillin', {})['water_solubility_kg_per_kg'] = v(
    [[298.15, 0.01102]], 'kg solute / kg water',
    'PubChem CID 1183, Experimental Properties > Solubility: Hazardous Substances Data Bank (HSDB) record "VANILLIN" citing Yalkowsky, He & Jain, '
    'Handbook of Aqueous Solubility Data 2nd ed. (CRC 2010) p.480', 'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/1183/JSON?heading=Solubility',
    'Solubility, HSDB (reference #52): "In water, 1.102X10+4 mg/L at 25 degC"; ICSC (reference #68) "Solubility in water, g/100ml at 25 degC: 1.0" '
    'agrees', 'derived', 'mg/L of solution taken as per kg of water (water density 1 kg/L): 1.102e4 mg/L -> 0.01102 kg/kg')
S.setdefault('lactose_monohydrate', {})['water_solubility_kg_per_kg'] = v(
    [[293.15, 0.195]], 'kg solute / kg water',
    'PubChem CID 84571 (alpha-D-lactose), Experimental Properties > Solubility: Human Metabolome Database (HMDB0000186) record "Alpha-Lactose"',
    'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/84571/JSON?heading=Solubility',
    'Solubility, HMDB (reference #25): "195 mg/mL at 20 degC"', 'derived',
    'mg/mL taken as per kg of water (water density 1 kg/L): 0.195 at 293.15 K, single point; the alpha-lactose value is used for the '
    'monohydrate')


# ---------------------------------------------------------------- material world (2026-10-28): world-side data gaps the bridge
# bridges met.  substances.json (shared with Matterix) is NOT touched: a phase or density here is a
# world-side override (substances.props / density / ledger_phase read this file first) and carries overrides_substances_json.
DATAR5 = ''
HSDB_ = 'Hazardous Substances Data Bank (HSDB)'

# sulfanilamide: substances.json files it 'aqueous' (the solute convention of its reaction templates); the pure substance is a crystalline
# solid that dissolves to 7.5 g/L at 25 degC - as 'aqueous' a sulfanilamide powder counted as a liquid (spatula refused it: b2digest R2)
S.setdefault('sulfanilamide', {})['phase'] = v(
    'solid', None, 'PubChem CID 5333, Experimental Properties > Color/Form and Melting Point: HSDB record "SULFANILAMIDE"', pub(5333),
    'Color/Form, HSDB (reference #38): "CRYSTALS" (Merck Index 1989 p. 1409), "LEAFLETS FROM AQ ALCOHOL" (CRC 60th p. C-176); Melting Point '
    '(reference #38): "165.5 °C"', 'documented',
    'world-side phase of the pure substance: a sulfanilamide powder is a solid that dissolves in water up to its solubility (below); '
    'substances.json keeps "aqueous" for its reaction templates (shared with Matterix); ' + DATAR5,
    overrides_substances_json={'phase': 'aqueous'})
S['sulfanilamide']['melting_point_K'] = mp_pub(5333, 'SULFANILAMIDE', 165.5, (HSDB_, 38),
                                              'Lide, D.R. (ed.). CRC Handbook of Chemistry and Physics, 75th ed., 1994-1995, p. 3-61',
                                              'DrugBank (PhysProp), HMDB and the DOE PAC database give 165.5 °C too; ' + DATAR5)
S['sulfanilamide']['water_solubility_kg_per_kg'] = v(
    [[298.15, 0.0075], [373.15, 0.477]], 'kg solute / kg water',
    'PubChem CID 5333, Experimental Properties > Solubility: HSDB record "SULFANILAMIDE"; original: Budavari, S. (ed.). The Merck Index, '
    '11th ed., Merck and Co., Rahway NJ, 1989, p. 1409', pub(5333),
    'Solubility, HSDB (reference #38): "IN WATER: 7.5 G/L AT 25 °C & 477 G/L AT 100 °C"', 'derived',
    'g per L of water -> kg per kg water with the water density taken as 1 kg/L: 0.0075 at 298.15 K, 0.477 at 373.15 K. Cross-checks: HSDB '
    '(Yalkowsky & Dannenfelser, AQUASOL 1992) "Water solubility = 8.36X10+3 mg/l at 25 °C"; DrugBank 7500 mg/L at 25 °C; ' + DATAR5)
S['sulfanilamide']['logP'] = logp_hansch(5333, 'SULFANILAMIDE', -0.62, 22, (HSDB_, 38))
S['sulfanilamide']['notes'] = [
    'material world: world-side phase solid + melting point, water solubility (25 / 100 degC) and logP.',
    'density_kg_m3 not set: the only value found (HSDB / CRC 75th p. 3-61, "1.08 @ 25 °C") is unusually low for a crystalline sulfonamide and was '
    'not confirmed by a crystallographic density; the ledger keeps its 1000 kg/m3 volume default for it and the Ultrapyc bridge refuses a solid '
    'without a density.']

# nitric_acid / hydrochloric_acid: dissolved acids (substances.json phase 'aqueous', density null: "volume from the solvent water").  The world
# ledger adds volumes (V = sum m_i / rho_i, density null -> 1000 kg/m3), so the 65 % HNO3 and 37 % HCl stock bottles came out 39 % / 18 % too
# large (b2digest R3).  The value here is the APPARENT density of the dissolved acid that reproduces the cited solution density at the stock
# concentration with water at 998 kg/m3 (substances.json) - not the pure-acid density.
ISO2990 = ('ISO 2990:1974 Nitric acid for industrial use - Evaluation of the nitric acid concentration by measurement of density, Table '
           '"Correspondence between density and concentration of aqueous solutions of nitric acid" (density at 20 degC; the standard says '
           'its intermediate values were interpolated from the International Critical Tables, 1st ed., vol. 3, p. 58)')
ISO2990_URL = 'https://cdn.standards.iteh.ai/samples/8040/7a2447cd1a4143748f4794873845c95c/ISO-2990-1974.pdf'
S.setdefault('nitric_acid', {})['density_kg_m3'] = v(
    1766.0, 'kg/m3 (apparent density of HNO3 dissolved in water: ideal volume additivity with water at 998 kg/m3)', ISO2990, ISO2990_URL,
    'Table rows "1,390 g/ml | 64,70 % (m/m)" and "1,395 | 65,80": 65.0 % HNO3 -> 1.39136 g/mL at 20 degC (linear interpolation)', 'derived',
    '0.65 / (1/1.39136 - 0.35/0.998) = 1.766 g/mL: with it the ledger gives the 65 % stock (default-lab hno3_65_1l) its real density. One '
    'constant over the ISO table: solution density -0.2 % at 1-2 %, -1.1 % at 10 %, -2.0 % at 20 %, -3.1 % at 39-41 % (worst), -1.1 % at '
    '60.65 %, +0.9 % at 68 %; before (density null -> 1000 kg/m3) the ledger was 0.7-29 % low (65 %: 0.999 instead of 1.391 g/mL). '
    'Cross-checks: HSDB (Merck Index 2006 p. 1138) "constant boiling acid at 68% nitric acid, bp: 120.5 °C, density 1.41 at 20 °C/4 °C" '
    '(the model gives 1.417); the pure acid is 1.5129 g/cu cm at 20 degC (HSDB, CRC 88th p. 4-78) - a single species density cannot '
    'follow the apparent molar volume of HNO3 from 2.25 g/mL (dilute) to 1.51 (pure); ' + DATAR5,
    overrides_substances_json={'density_kg_m3': None, 'why': 'substances.json gives dissolved acids no density (volume from the water); '
                                                              'the world ledger counts the acid volume'})
S['nitric_acid']['notes'] = [
    'material world: density_kg_m3 = apparent density at the 65 % stock.',
    'boiling_point_K NOT set on purpose although sourced (HSDB, CRC 88th p. 4-78: "83 °C", pure HNO3): the world evaporates a liquid mixture '
    'by Raoult\'s law (unitops, no activity model for HNO3-water), which would boil HNO3 out of dilute acid before the water. Real nitric '
    'acid-water mixtures deviate strongly from Raoult: at 20 degC p(HNO3) is 0.0 mbar up to 40 %, 0.3 mbar at 50 %, 1.2 at 60 %, 3.9 at 70 % '
    'and 60 mbar for the pure acid (Thiemann, Scheibler, Wiegand, Nitric Acid, Nitrous Acid, and Nitrogen Oxides, Ullmann\'s Encyclopedia '
    '2005, doi:10.1002/14356007.a17_293, table of HNO3/H2O mixtures at 20 degC as reproduced in de.wikipedia "Salpetersaeure"), while '
    'Raoult with the 64 mbar pure-acid vapour pressure (ICSC 6.4 kPa at 20 degC) gives about 19 mbar at 60 % (x = 0.30); the mixture has a '
    'maximum-boiling azeotrope at 68 % / 120.5 degC (HSDB, Merck 2006 p. 1138).  Acid loss from a hot open vessel needs that activity '
    '(a core change, see dataR5 REQUESTS); until then the world keeps HNO3 non-volatile, as before.']
HCL_TABLE = ('Wikipedia "Hydrochloric acid", section Physical properties: table of aqueous HCl at 20 degC and 1 atm (the article cites the '
             'CRC Handbook of Chemistry and Physics, 81st ed., 2000, and Perry\'s Chemical Engineers\' Handbook, 6th ed., 1984, for it)')
S['hydrochloric_acid']['density_kg_m3'] = v(
    1734.0, 'kg/m3 (apparent density of HCl dissolved in water: ideal volume additivity with water at 998 kg/m3)', HCL_TABLE,
    'https://en.wikipedia.org/w/index.php?title=Hydrochloric_acid&action=raw',
    'Physical properties table, column Density kg/L: "36% ... 1.179", "38% ... 1.189" (also 10 % 1.048, 20 % 1.098, 30 % 1.149, 32 % 1.159, '
    '34 % 1.169)', 'derived',
    '37 % -> 1.184 g/mL (linear between 36 and 38 %; the default-lab stock hcl_37_1l states 1.184 g/mL at 20 degC); 0.37 / (1/1.184 - '
    '0.63/0.998) = 1.734 g/mL. One constant over the table: solution density -0.55 % at 10 %, -0.68 % at 20 % (worst), -0.47 % at 30 %, '
    'within 0.1 % at 36-38 %; before (density null -> 1000 kg/m3) the ledger was 4.8-16 % low. Cross-check: HSDB (Merck Index 2013 p. 888) '
    '"density (15 °C/4 °C): 1.05 (10.17% w/w solution); ... 1.15 (29.57%); 1.20 (39.11%)" (apparent 1.75 g/mL at 39 %); ' + DATAR5,
    overrides_substances_json={'density_kg_m3': None, 'why': 'substances.json gives dissolved acids no density (volume from the water); '
                                                              'the world ledger counts the acid volume'})
S['hydrochloric_acid'].setdefault('notes', []).append(
    'material world: density_kg_m3 = apparent density of dissolved HCl at the 37 % stock; the boiling '
    'point stays unset (see above).')

# fructose: no water solubility in the world, so a fructose powder never dissolved (b2digest R5)
CRESTANI = ('Crestani, C. E.; Bernardo, A.; Costa, C. B. B.; Giulietti, M. Fructose Solubility in Mixed (Ethanol + Water) Solvent: Experimental '
            'Data and Comparison among Different Thermodynamic Models. J. Chem. Eng. Data 2013, 58, 3039-3045, doi:10.1021/je400471m')
S.setdefault('fructose', {})['water_solubility_kg_per_kg'] = v(
    [[_T, sig(_w / (1.0 - _w))] for _T, _w in ((298.15, 0.799), (303.15, 0.816), (313.15, 0.842), (323.15, 0.866), (333.15, 0.896))],
    'kg solute / kg water', CRESTANI + ', data as archived in the NIST TRC ThermoML archive', THERMOML_URL % '10.1021/je400471m',
    'ThermoML data set 3, property "Mass fraction" of D-fructose in the saturated liquid, rows with solvent (ethanol) mass fraction 0: '
    '298.15 K 0.799, 303.15 K 0.816, 313.15 K 0.842, 323.15 K 0.866, 333.15 K 0.896', 'derived',
    'mass fraction w of the saturated solution -> kg per kg water: w / (1 - w); clamped below 298.15 K (no lower point in the study); ' + DATAR5)

# glycerol: no logP, so kinetics / unitops.partition counted it an organic-phase species (b2digest R5)
S.setdefault('glycerol', {})['logP'] = logp_hansch(753, 'GLYCERIN', -1.76, 7, (HSDB_, 69))

# paracetamol: no water solubility, so it stayed undissolved in water
SHAKEEL = ('Shakeel, F.; Alanazi, F. K.; Alsarra, I. A.; Haq, N. Solubilization Behavior of Paracetamol in Transcutol + Water Mixtures at '
           '(298.15 to 333.15) K. J. Chem. Eng. Data 2013, 58, 3551-3556, doi:10.1021/je4008525')
_X_PARA = ((298.15, 0.0016), (303.15, 0.0019), (308.15, 0.0023), (313.15, 0.0027), (318.15, 0.0033), (323.15, 0.0040), (328.15, 0.0047),
           (333.15, 0.0055))
S.setdefault('paracetamol', {})['water_solubility_kg_per_kg'] = v(
    [[_T, sig(_x / (1.0 - _x) * 151.16 / 18.015)] for _T, _x in _X_PARA], 'kg solute / kg water',
    SHAKEEL + ', data as archived in the NIST TRC ThermoML archive', THERMOML_URL % '10.1021/je4008525',
    'ThermoML data set 1, property "Mole fraction" of paracetamol in the saturated liquid, rows with Transcutol mass fraction 0 (pure water): '
    + ', '.join('%.2f K %.4f' % (_T, _x) for _T, _x in _X_PARA), 'derived',
    'mole fraction x -> kg per kg water: x / (1 - x) x 151.16 / 18.015 (molar masses of substances.json). Cross-checks at 25 degC: HSDB '
    '(Yalkowsky, He & Jain, Handbook of Aqueous Solubility Data 2nd ed. 2010 p. 492) "In water, 14,000 mg/L at 25 °C" = 0.014 (this study '
    '0.0134); ICSC "Solubility in water, g/100ml at 20 °C: 1.4"; clamped above 333.15 K; ' + DATAR5)

# phosphate buffer salts: no water solubility, so a solid KH2PO4 / Na2HPO4 / NaH2PO4 never dissolved and solutes carried to a new container
# came back as undissolved solid (the fix keeps made-up solutions dissolved, these are for the solids)
S.setdefault('potassium_dihydrogen_phosphate', {})['water_solubility_kg_per_kg'] = v(
    [[298.15, 0.25]], 'kg solute / kg water',
    'PubChem CID 516951, Experimental Properties > Solubility: HSDB record "MONOPOTASSIUM DIHYDROGEN PHOSPHATE"; original: Lide, D.R. CRC '
    'Handbook of Chemistry and Physics, 86th ed., 2005-2006, p. 4-79', pub(516951),
    'Solubility, HSDB (reference #46): "Solubility: 25 g/100 cc water at 25 °C. Slightly soluble in ethanol"', 'derived',
    'g per 100 mL of water -> kg per kg water with the water density taken as 1 kg/L: 0.25 at 298.15 K, single point. Cross-checks: HSDB (Merck '
    'Index 2006 p. 1319) "Soluble in about 4.5 parts water" (0.22); ICSC "Solubility in water, g/100ml: 22"; Ullmann (via HSDB) "18 g/100g '
    'water" (no temperature); ' + DATAR5)
S.setdefault('disodium_hydrogen_phosphate', {})['water_solubility_kg_per_kg'] = v(
    [[293.15, 0.077], [298.15, 0.118]], 'kg solute / kg water',
    'PubChem CID 24203, Experimental Properties > Solubility: ILO-WHO ICSC "DISODIUM HYDROGEN PHOSPHATE" (20 degC) and HSDB record "DISODIUM '
    'HYDROGEN PHOSPHATE" (original: Lide, D.R. CRC Handbook of Chemistry and Physics, 88th ed., 2007-2008, p. 4-90; 25 degC)', pub(24203),
    'Solubility, ICSC (reference #43): "Solubility in water, g/100ml at 20 °C: 7.7"; HSDB (reference #41): "11.8 g/100 g water at 25 °C"',
    'derived',
    'g per 100 mL (water 1 kg/L) or per 100 g water -> kg per kg water: 0.077 at 293.15 K, 0.118 at 298.15 K (the steep rise is that of the '
    'hydrate-saturated solution; HSDB / Merck: "much more soluble in hot water"); clamped above 298.15 K, an underestimate for hot water; ' + DATAR5)
S.setdefault('sodium_dihydrogen_phosphate', {})['water_solubility_kg_per_kg'] = v(
    [[298.15, 0.949]], 'kg solute / kg water',
    'PubChem CID 23672064, Experimental Properties > Solubility: HSDB record "SODIUM DIHYDROGEN PHOSPHATE"; original: Haynes, W.M. (ed.). CRC '
    'Handbook of Chemistry and Physics, 95th ed., 2014-2015, p. 4-89', pub(23672064),
    'Solubility, HSDB (reference #38): "White, hygroscopic crystals. Decomp at 100 °C. Solubility: 94.9 g/100 g water at 25 °C. Insoluble in '
    'ethanol. /Sodium dihydrogen phosphate monohydrate/"', 'derived',
    'g per 100 g water / 100 = 0.949 at 298.15 K, single point; the CRC row is the monohydrate - taken on the anhydrous basis (assumption: '
    'the CRC inorganic table states solubilities as the anhydrous substance); the same HSDB record quotes an SDS "In water, 85 g/100 mL" for '
    'the anhydrous salt (no temperature); ' + DATAR5)

MISSING.update({   # material world: fields looked for and not set (reasons in the notes)
    'sulfanilamide': ['density_kg_m3'],
    'nitric_acid': ['boiling_point_K'],
    # found but deliberately unset: NIST WebBook Tfus 338.9 K (beta form, Charbonnet & Singleton 1947; TRC 339.4 K), Merck Index "mp 66
    # deg ... Insol in water" (drugfuture.com/chemdata/tripalmitin.html).  Molten at the HydrolEx boil, the fat would be reacted by the
    # shared template tripalmitin_acid_hydrolysis (kinetics reacts the liquid part) and counted water-miscible by lle (no logP / solubility):
    # l4_hydrolysis_fat 1.0 -> 0.85 in-process (glycerol left in the dried tube).  Needs a decision on that template + lle first (dataR5 R2).
    'tripalmitin': ['melting_point_K'],
})


doc = {
    'schema_version': '1.0.0',
    'description_zh': '物料层单元操作用的物性补充表，每个值带来源：熔点、沸点（仅补缺或注明覆盖）、汽化焓、水中溶解度（随温度）、'
                      '辛醇-水 logP、酸碱性与 pKa；供 chemlab/world/substances.py 读取（蒸发、萃取分配、溶解、熔化）。',
    'conventions': {
        'reader': 'chemlab/chemlab/world/substances.py reads only substances.<id>.<field>.value (a bare number, list or '
                  'string also works); every other key in a value object (unit, source, url, locator, evidence, note, T_K, '
                  'miscible, point_sources, overrides_substances_json, range_sources) is provenance for people.',
        'units': {
            'melting_point_K': 'K, normal melting point (1 atm)',
            'boiling_point_K': 'K, normal boiling point (101.325 kPa)',
            'dhvap_J_mol': 'J/mol, enthalpy of vaporization at T_K (the normal boiling point where a value there was found, '
                           'otherwise the stated temperature; see note)',
            'water_solubility_kg_per_kg': 'list of [T_K, kg solute per kg water]; substances.water_solubility interpolates '
                                          'ln s linearly in 1/T (van \'t Hoff form) between points and clamps at the ends. '
                                          '{"miscible": true, "value": null} = no limit',
            'logP': 'log10 of the octanol/water partition coefficient of the neutral species, experimental',
            'acid_base': '"acid" or "base"',
            'pKa': 'aqueous, about 25 degC unless the unit says otherwise; for acid_base "base" the value is pKaH of the '
                   'conjugate acid (named in the unit)',
            'pKa2': 'informational second dissociation constant, not read by substances.py',
            'organic_solubility_kg_per_kg': '{solvent id: [[T_K, kg solute per kg solvent], ...]} of an organic solid; '
                                            'substances.organic_solubility interpolates ln s in 1/T between points (one point: the '
                                            'ideal-solution slope -dhfus_J_mol/R when known), clamps at the ends (physics)',
            'dhfus_J_mol': 'J/mol, enthalpy of fusion (at T_K)',
            'sublimation_pressure_ref': '[T_K, Pa]: measured vapour pressure over the solid; with dhsub_J_mol (J/mol) the world '
                                        'sublimes the solid from open containers (unitops.sublimation_pressure)',
            'distribution_ratio_w': '{organic solvent id: w_solute(organic) / w_solute(water)}, measured at the dilute end; '
                                    'unitops.partition uses it before the octanol-water logP (physics)',
            'vapor_pressure_ref': '[T_K, Pa]: a measured vapour pressure below the Antoine range; substances.vapor_pressure '
                                  'interpolates ln p linearly in 1/T between it and the nearest Antoine range edge (and extends '
                                  'that line below T_K)',
            'antoine': 'vapour pressure from NIST WebBook Antoine parameters: log10(P/bar) = A - B/(T + C), T in K; value is '
                       '{A, B, C, T_min_K, T_max_K}, or a list of such objects (NIST table order) when NIST gives several '
                       'temperature ranges; range_sources[i] gives the reference of value[i]. Valid only inside its range',
        },
        'override_rule': 'substances.py takes boiling_point_K from this file before substances.json. A boiling_point_K here '
                         'either fills a gap (substances.json has no boiling point for that id: benzoic_acid, acetanilide, '
                         'biphenyl) or carries "overrides_substances_json" with the table '
                         'value and the reason (methyl_salicylate only). No value overrides substances.json silently. The '
                         'other fields do not exist in substances.json.',
        'evidence': '"documented" = the number is used exactly as printed in the cited source; "derived" = converted or '
                    'computed by us (unit conversion, degC -> K, interpolation, difference of constants), with the method in '
                    '"note".',
        'conversions': 'degC + 273.15 = K; kJ x 1000 = J; kcal x 4.184 = kJ; mg/L, g/L and g/100 mL of water treated as per '
                       'kg of water with the water density taken as 1 kg/L (stated per value); g per 100 g water / 100; g per '
                       '100 g (or 1000 g) saturated solution w -> w / (100 - w) (or w / (1000 - w)) kg per kg water.',
        'sources_preferred': 'melting/boiling points, single-point solubilities and pKa: PubChem PUG-View Experimental '
                             'Properties (mostly the HSDB records citing the CRC Handbook, Merck Index, Yalkowsky Handbook of '
                             'Aqueous Solubility Data); logP: Hansch, Leo & Hoekman 1995 via HSDB; dHvap: NIST Chemistry WebBook '
                             '(Majer & Svoboda 1985 values at the boiling point where listed); antoine: NIST WebBook Antoine '
                             'Equation Parameters; temperature-dependent solubility '
                             'of the recrystallisation solids: Seidell 1919 compilation (page images read) plus the cited papers.',
        'not_set_on_purpose': 'hydrochloric_acid has no boiling or melting point here: the id is dissolved HCl and a 188 K '
                              'boiling point would make ledger_phase vent it as a gas. sodium_chloride and sodium_hydroxide have '
                              'no boiling point although one is sourced: nil vapour pressure in the lab, and a boiling point '
                              'would make world._lively step open containers of the salt (see their notes). antoine is not '
                              'given for hydrochloric_acid although NIST lists one (Stull 1947, 122.3-309.4 K: pure liquid HCl, '
                              'about 46 bar at 298 K, wrong for the dissolved-HCl id), nor for sodium_chloride (860-1738 K) and '
                              'sodium_sulfate (1073-1223 K), whose NIST ranges are molten-salt temperatures far outside the lab.',
        'accessed': ACCESSED,
        'additions_round4_physics': 'physics round (2026-10-27): CHEMLAB_PHYSICS_R4 on by default (VP_REF_R4 HSDB room-'
                                    'temperature vapour pressures, aspirin water solubility Nokhodchi 2021); organic-solvent solubility '
                                    'tables (salicylic acid: Nordstrom 2006 / Shalmashi 2008; benzoic acid: Thati 2010; biphenyl: Seidell '
                                    '1919 + dHfus NIST); biphenyl sublimation (HSDB + NIST dHsub); acetic acid distribution ratios (Ince '
                                    '2002, Wang 2007); salt water-solubility series (Seidell: NaCl, Na2SO4, NaOAc, KI; NaOH, AgNO3, Na2CO3 '
                                    'from HSDB); ammonia pKaH; new p_cymene. REPLACED: water_solubility of sodium_chloride, sodium_sulfate, '
                                    'sodium_hydroxide (single points -> series, each note says so).',
        'additions_round5_b2react': 'material world (2026-10-28): logP of acetonitrile (-0.34) and tetrahydrofuran (0.46), Hansch, Leo & Hoekman 1995 via HSDB (PubChem CID 6342 ref 45, CID 8028 ref 54).',
        'additions_round5_t1spec': 'material world (2026-10-28): water_solubility_kg_per_kg of quinine_sulfate_dihydrate (Merck Index 15, 8177 via Thermo Scientific AC163710100: 1 g/810 mL at 20 degC) and of camphorsulfonic_acid_1s / _1r (lower bound 0.02 kg/kg from the supplier specification c = 2 in water).',
        'additions_round4_twophase': 'material world (2026-10-27: sodium_benzoate water_solubility_kg_per_kg (ICSC 63 g/100 mL at 20 degC; Merck Index 1 g in 1.4 mL boiling water).',
        'additions_round5_echem': 'material world (2026-10-28: copper_sulfate water_solubility_kg_per_kg (ICSC 203 g/L at 20 degC, anhydrous).',
        'additions_round5_t1chrom': 'material world (2026-10-28): caffeine water_solubility_kg_per_kg (HSDB/Yalkowsky 25 degC, Merck Index 80 degC and boiling water); vanillin water_solubility_kg_per_kg (HSDB/Yalkowsky 25 degC).',
        'additions_round5_a3form': 'material world (2026-10-28): water_solubility_kg_per_kg of lactose_monohydrate (HMDB via PubChem CID 84571, 195 mg/mL at 20 degC), mannitol (HSDB 2.16e5 mg/L at 25 degC), calcium_chloride (HSDB 81.3 g/100 g water at 25 degC, ICSC 74.5 g/100 mL at 20 degC) and sodium_alginate (lower bound 0.0256 kg/kg from the B-390 manual Table 6-2 working range).',
        'additions_round5_a3poly': 'material world (2026-10-28): peg_3350 / peg_8000 water_solubility_kg_per_kg (Dow CARBOWAX SENTRY typical properties, 20 degC).',
        'additions_round5_t1prop': 'material world (2026-10-28): water_solubility_kg_per_kg of potassium_chloride (HSDB 35.5 g/100 g at 25 degC), glucose (HSDB 4.79e5 / 5.46e5 mg/L at 20 / 30 degC), glycine (HSDB 25.0-67.2 g/100 mL, 25-100 degC) urea (HSDB 5.45e5 mg/L at 25 degC) and potassium_hydrogen_phthalate (Merck 104874 / Fisher MSDS 80 g/L at 20 degC); ammonium_chloride world-side phase solid, density 1519 kg/m3 and water_solubility 0.395 kg/kg at 25 degC (HSDB via PubChem CID 25517; decision R3).',
        'additions_round5_dataR5': 'material world (2026-10-28): sulfanilamide world-side phase solid (substances.json keeps aqueous), melting point (CRC 75th via HSDB), water solubility at 25 / 100 degC (Merck Index 1989 via HSDB) and logP (Hansch 1995); nitric_acid and hydrochloric_acid world-side APPARENT densities of the dissolved acid at the 65 % / 37 % stocks (ISO 2990:1974 table; CRC/Perry table via Wikipedia), nitric_acid boiling point deliberately unset (Raoult would boil HNO3 out of dilute acid); tripalmitin melting point found (NIST 338.9 K) but deliberately unset (molten fat would trigger the tripalmitin_acid_hydrolysis template and count as water-miscible in lle; see missing); water_solubility_kg_per_kg of fructose (Crestani 2013, ThermoML), paracetamol (Shakeel 2013, ThermoML; HSDB cross-check), potassium_dihydrogen_phosphate (CRC 86th via HSDB), disodium_hydrogen_phosphate (ICSC 20 degC, CRC 88th 25 degC), sodium_dihydrogen_phosphate (CRC 95th via HSDB); glycerol logP (Hansch 1995).',
        'additions_round4_wbA': 'material world (2026-10-27): sucrose water_solubility_kg_per_kg (ICSC 200 g/100 mL at 25 degC).',
        'additions_round4_chemdata': 'material world (2026-10-26): new entries potassium_bromide, boric_acid, potassium_bicarbonate, '
                                     'iodobenzene, cinnamyl_alcohol, phenylpropanol, phenylpropyl_acetate (only new fields); '
                                     'cinnamyl_alcohol boiling_point_K fills a gap (substances.json has none); Antoine sets for '
                                     'iodobenzene, cinnamyl_alcohol, phenylpropanol.',
    },
    'substances': S,
    'missing': MISSING,
}

with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(doc, f, ensure_ascii=False, indent=2)
    f.write('\n')
print('wrote', OUT, len(S), 'substances')

"""Polymers in the material world: which ledger species are polymer grades, their molar-mass
distributions, sizes in solution, how a membrane sieves them, how they flow as a melt and what they give on pyrolysis.

The ledger keeps one species per documented grade (substances.json, kind "mixture" with the number-average chain molar mass as
molar_mass_kg_mol, added through scripts/substances/new_substances.py).  A container's polymer of one family is the mass-weighted sum
of its grades; nothing here edits the ledger.

Molar-mass distribution
* Every grade carries Mn and Mw (kg/mol).  An instrument that needs a distribution shape gets the log-normal mass distribution in
  ln M the Agilent 1290 GPC runtime uses for its library standards (asset_runtime/agilent_1290infinity.py, mechanism
  size_exclusion: mu = ln Mp, sigma^2 = ln D): Mp = sqrt(Mn Mw), D = Mw / Mn, so that the instrument returns Mn and Mw exactly.
  (A real broad polymer is skewed: the Agilent brochure's broad polystyrene has Mp 227 kg/mol, while sqrt(Mn Mw) = 162 kg/mol;
  the moments are kept, the published Mp is recorded with the grade.)
* A blend of grades of one family: Mn = sum w / sum (w / Mn_i), Mw = sum w Mw_i / sum w (definitions of the averages).

Grades (``GRADES``), each with its source:
* polystyrene narrow standards (Agilent PL2012/2013/2014 series): nominal Mp and Mw/Mn of the Agilent GPC/SEC standards guide
  5990-7996E printed page 9, as transcribed in the 1290 runtime's own library (assets/expansion_batch04/t3_analytical/
  agilent_1290infinity/sec_library.json, record = Agilent part number); Mn = Mp / sqrt(D), Mw = Mp sqrt(D) under the model above;
* broad polystyrene ``ps_broad_gpc``: the polystyrene of the Agilent InfinityLab GPC/SEC portfolio brochure 5994-6072JAJP, printed
  page 8 (1290 Infinity II GPC/SEC, micro RID, data of The Dow Chemical Company): Mp 227,000, Mn 96,000, Mw 274,000, PD 2.85;
* PEG grades (Dow CARBOWAX SENTRY PEG 3350 / 8000): nominal number-average molar mass 3350 / 8000 g/mol (the grade number; USP
  polyethylene glycol is named by its average molecular weight); dispersity D_PEG = 1.1 is an ASSUMPTION (the supplier listing
  gives a range of the average, not a distribution);
* PBT grades (BASF Ultradur B2500, B4520, B6550): only their melt flow is used - melt volume rate MVR 250 C / 2.16 kg 45 / 21 /
  9.5 cm3/10 min, density 1300 kg/m3, DSC melting 223 C (BASF Ultradur Product Range, PME/EP 2504 BE, August 2025, pages 7-8, as
  transcribed in the Mflow runtime's library assets/expansion_batch04/t1_thermal/zwick_mflow/melt_flow_library.json);
* polystyrene / pmma / pvc (shared table, repeat unit) and polyethylene (new, repeat unit) for pyrolysis only.

Size in solution
* Mark-Houwink in THF at 30 C (Hoeger group, University of Bonn, practical "Gel permeation chromatography (GPC)" 2017, page 1):
  PS K = 0.01363 mL/g, a = 0.714; PMMA K = 0.01298 mL/g, a = 0.688; hydrodynamic radius of the equivalent sphere from the
  Einstein relation R_h = (3 [eta] M / (10 pi N_A))^(1/3) (the same handout, task 3: "spherical model for dissolved polymer
  molecules").
* PEO / PEG in water: R_h(M) and [eta](M) are power laws fitted (least squares in log-log, derived) to the 15 PEO rows of
  Armstrong et al., Biophys. J. 87 (2004) 4259, Table 1 (M, [eta] in PBS at 25 C, R_h), as transcribed in the Eclipse AF4 runtime's
  library (assets/reactions/wyatt_eclipseaf4_fractionation_library/templates.json, ids peo_*).
* Globular proteins (for a membrane's nominal cut-off): Stokes radius R_s(M) fitted the same way to the eight gel-filtration
  standards of Erickson, Biol. Proced. Online 11 (2009) 32, Table 5 (ribonuclease A ... thyroglobulin; the AF4 library rows).

Membrane sieving (Vivaflow 200 tangential-flow ultrafiltration)
* The Vivaflow runtime sieves a solute by its molar mass against the cassette's nominal MWCO (Sm = 1 / (1 + 9 (M / MWCO)^n),
  90 % retention at the cut-off - the runtime's own engineering curve).  A cut-off is rated with globular proteins (the Vivaflow
  manual SLU6097 performance tables use lysozyme, BSA and IgG).  A linear chain is passed to the runtime with its
  globular-protein-equivalent molar mass: the M at which a globular protein has the chain's hydrodynamic radius (ASSUMPTION: a chain
  is sieved like a hard sphere of its hydrodynamic radius - the comparison the Eclipse AF4 runtime makes for its membrane; flexible
  chains are known to pass somewhat more easily than spheres of the same radius, which this neglects).  Its osmotic molar mass
  stays its Mn.

Melt flow (ZwickRoell Mflow, ISO 1133)
* A grade with a documented MVR is passed to the Mflow runtime as that record (its own reference_id); a blend of grades of one
  family: zero-shear viscosity eta_0 ~ Mw^3.4 for entangled linear melts and Mw of a blend = sum w Mw_i give eta_blend^(1/3.4) =
  sum w_i eta_i^(1/3.4), and the flow rate at fixed load ~ 1 / eta, so MVR_blend = (sum w_i MVR_i^(-1/3.4))^(-3.4) (ASSUMPTION: the
  3.4 law for every grade, Newtonian scaling of the die flow; the Mflow runtime then applies its own load/temperature transfer).

Pyrolysis (Frontier EGA/PY-3030D, flash / single shot)
* ``PYROLYSIS``: per polymer the products as mass fractions of the polymer, the residue (char) fraction and first-order
  Arrhenius kinetics, each with its source; the product ids are the pyrolyzer runtime's NIST pyrolyzate ids where the NIST
  library lists the polymer (PS, PE), else world substance ids registered with the runtime by the host (PMMA).  ``GC_IDS`` maps
  each product to the world / GC spectral-library id (None: no GC fingerprint - the product gives no peak).
"""
import json
import math
from functools import lru_cache

from . import substances as S

N_A = 6.02214076e23
D_PEG = 1.1                     # ASSUMPTION (see the module doc)


def _root():
    from ..hosts import CHEMSIM_ROOT
    return CHEMSIM_ROOT


GPC_LIBRARY_REL = 'assets/expansion_batch04/t3_analytical/agilent_1290infinity/sec_library.json'
AF4_LIBRARY_REL = 'assets/reactions/wyatt_eclipseaf4_fractionation_library/templates.json'
MFLOW_LIBRARY_REL = 'assets/expansion_batch04/t1_thermal/zwick_mflow/melt_flow_library.json'
PYRO_LIBRARY_REL = 'assets/expansion_batch03/t3_analytical/frontier_egapy/pyrolyzate_library.json'

SRC_AGILENT_STD = ('Agilent GPC/SEC standards guide 5990-7996E, printed page 9 (individual molecular weights), nominal Mp and Mw/Mn; '
                   'transcribed in ' + GPC_LIBRARY_REL)
SRC_AGILENT_BROAD = ('Agilent InfinityLab GPC/SEC portfolio brochure 5994-6072JAJP (https://www.chem-agilent.com/pdf/'
                     'brochure-gpc-sec-portfolio-5994-6072ja-jp-agilent.pdf), printed page 8: polystyrene on the 1290 Infinity II '
                     'GPC/SEC, micro RID: Mp 227,000, Mn 96,000, Mw 274,000, PD 2.85 (data of The Dow Chemical Company)')
SRC_PEG = ('Dow CARBOWAX SENTRY polyethylene glycol %s (grade number = nominal average molecular weight, g/mol); dispersity %.2f is an '
           'assumption (no distribution given)')
SRC_BASF = ('BASF Ultradur Product Range, PME/EP 2504 BE, August 2025, pp. 7-8 (MVR 250 C / 2.16 kg, density, DSC melting point); '
            'transcribed in ' + MFLOW_LIBRARY_REL)
SRC_BONN_MH = ('Hoeger group, University of Bonn, practical "Gel permeation chromatography (GPC)" (2017), page 1: Mark-Houwink parameters '
               'in THF at 30 C, PS K = 0.01363 mL/g, a = 0.714; PMMA K = 0.01298 mL/g, a = 0.688 (https://www.chemie.uni-bonn.de/'
               'hoeger/de/lehre-hoeger/gel-permeation-chromatography-gpc-2017.pdf)')

# ---------------------------------------------------------------------------------------------------------------- grades
PS_STANDARDS = ['pl2012_5001', 'pl2012_9001', 'pl2013_1001', 'pl2013_2001', 'pl2013_5001', 'pl2013_8001', 'pl2014_1001',
                'pl2014_3001', 'pl2014_7001']


@lru_cache(maxsize=1)
def _gpc_library():
    return json.loads((_root() / GPC_LIBRARY_REL).read_text(encoding='utf-8'))['records']


@lru_cache(maxsize=1)
def _af4_library():
    return {r['substance_id']: r for r in json.loads((_root() / AF4_LIBRARY_REL).read_text(encoding='utf-8'))['templates']}


@lru_cache(maxsize=1)
def _mflow_library():
    return {r['id']: r for r in json.loads((_root() / MFLOW_LIBRARY_REL).read_text(encoding='utf-8'))['templates']}


@lru_cache(maxsize=1)
def _pyro_library():
    return json.loads((_root() / PYRO_LIBRARY_REL).read_text(encoding='utf-8'))


def _std_grade(rec):
    r = _gpc_library()[rec]
    mp, d = float(r['mp_kg_mol']), float(r['dispersity'])
    return {'family': 'ps', 'kind': 'standard', 'part': r['material_id'], 'gpc_record': rec, 'mp': mp, 'mn': mp / math.sqrt(d),
            'mw': mp * math.sqrt(d), 'name': 'Agilent polystyrene standard %s (Mp %d g/mol)' % (r['material_id'], round(mp * 1000)),
            'source': SRC_AGILENT_STD + ' (%s)' % r['source']['locator']}


@lru_cache(maxsize=1)
def grades():
    """{substance id: grade record}: family, Mn, Mw (kg/mol, None where not used), name, source."""
    g = {}
    for rec in PS_STANDARDS:
        g['ps_std_' + rec] = _std_grade(rec)
    # Agilent PEO standard PL2083-5001 (nominal Mp 100,000, Mw/Mn 1.06; 5990-7996E p.14 via the 1290 library): the lab's AF4 size
    # standard - the AF4 runtime's library record peo_100k (Armstrong et al. 2004 Table 1: a PEO of M 100 kg/mol, R_h 11.95 nm) is used
    # for it (ASSUMPTION: a nominal 100 kg/mol PEO has the hydrodynamic radius of that fraction)
    r = _gpc_library()['pl2083_5001']
    mp, d = float(r['mp_kg_mol']), float(r['dispersity'])
    g['peo_std_pl2083_5001'] = {'family': 'peg_peo', 'kind': 'standard', 'part': r['material_id'], 'gpc_record': 'pl2083_5001', 'mp': mp,
                                'mn': mp / math.sqrt(d), 'mw': mp * math.sqrt(d), 'af4_record': 'peo_100k',
                                'name': 'Agilent PEO standard %s (Mp %d g/mol)' % (r['material_id'], round(mp * 1000)),
                                'source': 'Agilent GPC/SEC standards guide 5990-7996E (%s); transcribed in %s' % (r['source']['locator'], GPC_LIBRARY_REL)}
    g['ps_broad_gpc'] = {'family': 'ps', 'kind': 'broad', 'mn': 96.0, 'mw': 274.0, 'mp_published': 227.0,
                         'name': 'broad polystyrene (GPC reference sample, Mw 274 kg/mol)', 'source': SRC_AGILENT_BROAD}
    for sid, mn in (('peg_3350', 3.35), ('peg_8000', 8.0)):
        g[sid] = {'family': 'peg_peo', 'kind': 'commercial', 'mn': mn, 'mw': mn * D_PEG,
                  'name': 'polyethylene glycol %d' % round(mn * 1000), 'source': SRC_PEG % (sid.split('_')[1], D_PEG)}
    for sid, ref in (('pbt_ultradur_b2500', 'basf_ultradur_b2500'), ('pbt_ultradur_b4520', 'basf_ultradur_b4520'),
                     ('pbt_ultradur_b6550', 'basf_ultradur_b6550')):
        r = _mflow_library()[ref]
        mvr = next(m for m in r['measurements'] if m.get('mvr_m3_s'))
        g[sid] = {'family': 'pbt', 'kind': 'commercial', 'mn': None, 'mw': None, 'mflow_reference': ref,
                  'mvr_m3_s': float(mvr['mvr_m3_s']), 'mvr_T_K': float(mvr['reference_temperature_K']), 'mvr_load_kg': float(mvr['reference_load_kg']),
                  'density_kg_m3': float(r['solid_density_kg_m3']), 'melting_K': float(r['dsc_melting_temperature_K']),
                  'name': 'BASF Ultradur %s (PBT)' % r['grade'], 'source': SRC_BASF + ' (grade %s, page %s)' % (r['grade'], mvr['source']['page'])}
    for sid, fam in (('polystyrene', 'ps'), ('pmma', 'pmma'), ('pvc', 'pvc'), ('polyethylene', 'pe')):
        g[sid] = {'family': fam, 'kind': 'repeat_unit', 'mn': None, 'mw': None, 'name': sid, 'source': 'shared substance table (repeat unit)'}
    return g


def is_polymer(sid):
    return sid in grades()


def grade(sid):
    return grades().get(sid)


def family(sid):
    g = grades().get(sid)
    return g['family'] if g else None


def lognormal(mn, mw):
    """(Mp, D) of the log-normal mass distribution in ln M with these moments (the GPC runtime's model)."""
    return math.sqrt(mn * mw), mw / mn


def blend(masses):
    """{family: {'kg', 'mn', 'mw', 'grades': {sid: kg}}} of the polymer grades in a {sid: kg} map (grades without Mn/Mw count in kg
    only)."""
    out = {}
    for sid, kg in masses.items():
        g = grades().get(sid)
        if g is None or kg <= 0:
            continue
        f = out.setdefault(g['family'], {'kg': 0.0, 'grades': {}, '_n': 0.0, '_w': 0.0, '_kgm': 0.0})
        f['kg'] += kg
        f['grades'][sid] = f['grades'].get(sid, 0.0) + kg
        if g.get('mn') and g.get('mw'):
            f['_kgm'] += kg
            f['_n'] += kg / g['mn']
            f['_w'] += kg * g['mw']
    for f in out.values():
        f['mn'] = f['_kgm'] / f['_n'] if f['_n'] > 0 else None
        f['mw'] = f['_w'] / f['_kgm'] if f['_kgm'] > 0 else None
        for k in ('_n', '_w', '_kgm'):
            del f[k]
    return out


# ---------------------------------------------------------------------------------------------------------------- size in solution
MARK_HOUWINK_THF = {'ps': (0.01363e-3, 0.714), 'pmma': (0.01298e-3, 0.688)}     # K in m3/kg with M in g/mol (mL/g x 1e-3); SRC_BONN_MH


def intrinsic_viscosity_thf(fam, m_kg_mol):
    """[eta] in m3/kg of a PS / PMMA chain of molar mass M in THF at 30 C (Mark-Houwink, SRC_BONN_MH)."""
    K, a = MARK_HOUWINK_THF[fam]
    return K * (m_kg_mol * 1000.0) ** a


def einstein_rh(eta_m3_kg, m_kg_mol):
    """Hydrodynamic radius (m) of the equivalent sphere: R_h = (3 [eta] M / (10 pi N_A))^(1/3)."""
    return (3.0 * eta_m3_kg * m_kg_mol / (10.0 * math.pi * N_A)) ** (1.0 / 3.0)


def _fit(points):
    """(prefactor, exponent) of y = p x^e, least squares in log-log."""
    xs = [math.log(x) for x, _ in points]
    ys = [math.log(y) for _, y in points]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    e = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return math.exp(my - e * mx), e


ERICKSON_IDS = ('ribonuclease_a', 'chymotrypsinogen_a', 'ovalbumin', 'bovine_serum_albumin', 'aldolase', 'catalase', 'apoferritin',
                'thyroglobulin')


@lru_cache(maxsize=1)
def peo_rh_fit():
    """R_h (m) = p M^e, M in kg/mol: fit to the PEO rows of Armstrong et al. 2004 Table 1 (AF4 library ids peo_*)."""
    pts = [(r['values']['molar_mass_kg_mol'], r['values']['hydrodynamic_radius_m']) for k, r in _af4_library().items() if k.startswith('peo_')]
    return _fit(pts)


@lru_cache(maxsize=1)
def globular_rs_fit():
    """Stokes radius (m) = p M^e of globular proteins (Erickson 2009 Table 5 rows of the AF4 library), M in kg/mol."""
    lib = _af4_library()
    return _fit([(lib[k]['values']['molar_mass_kg_mol'], lib[k]['values']['hydrodynamic_radius_m']) for k in ERICKSON_IDS])


def rh(sid, m_kg_mol=None, solvent='water'):
    """Hydrodynamic radius (m) of a chain of grade sid (molar mass m, default its Mw) in its usual solvent."""
    g = grades()[sid]
    m = m_kg_mol or g.get('mw')
    if m is None:
        return None
    if g['family'] == 'peg_peo':
        p, e = peo_rh_fit()
        return p * m ** e
    if g['family'] in MARK_HOUWINK_THF:
        return einstein_rh(intrinsic_viscosity_thf(g['family'], m), m)
    return None


def globular_equivalent_mass(radius_m):
    """kg/mol of the globular protein with this Stokes radius (inverse of globular_rs_fit)."""
    p, e = globular_rs_fit()
    return (radius_m / p) ** (1.0 / e)


def sieving_mass(sid):
    """The molar mass (kg/mol) a UF membrane rated with globular proteins 'sees' for grade sid (module doc, ASSUMPTION)."""
    r = rh(sid)
    return globular_equivalent_mass(r) if r else None


# ---------------------------------------------------------------------------------------------------------------- melt flow
MVR_EXPONENT = 3.4              # eta_0 ~ Mw^3.4 (module doc, ASSUMPTION for blends)


def melt_mvr(masses):
    """(MVR m3/s at the reference condition, reference T K, reference load kg, {grade: weight}) of the melt-flow grades in a {sid: kg}
    map; None without one.  Several grades: the blend rule of the module doc (they must share the reference condition)."""
    gs = {sid: kg for sid, kg in masses.items() if (grades().get(sid) or {}).get('mvr_m3_s') and kg > 0}
    if not gs:
        return None
    tot = sum(gs.values())
    refs = {(grades()[s]['mvr_T_K'], grades()[s]['mvr_load_kg']) for s in gs}
    if len(refs) != 1:
        return None
    T, load = refs.pop()
    inv = sum(kg / tot * grades()[s]['mvr_m3_s'] ** (-1.0 / MVR_EXPONENT) for s, kg in gs.items())
    return inv ** (-MVR_EXPONENT), T, load, {s: kg / tot for s, kg in gs.items()}


# ---------------------------------------------------------------------------------------------------------------- pyrolysis
R_GAS = 8.314462618
SRC_MADORSKY = ('Madorsky, McIntyre, O\'Mara, Straus, J. Res. NBS 66A (1962) 307-311 (PMC5312812): "an activation energy of 55 '
                'kcal/mole"; volatiles "consist of about 40 percent monomers, 20 percent dimer, 20 percent trimer" (as cited in '
                'reaction_templates.json polystyrene_depolymerisation_styrene)')
SRC_CHEN_XU = ('Chen & Xu, Waste Manag. 113 (2020) 51-61 (PMID 32505975), abstract: Ea "235.95-248.61 kJ/mol"; "The MMA and CO2 '
               'yield were in the range of 87.98-93.54%" (as cited in reaction_templates.json pmma_depolymerisation_mma)')
SRC_PE_EA = ('Al-Yaari & Dubdub, Polymers 12 (2020) 1813 (PMC7466036), introduction: HDPE pyrolysis "activation energy values within '
             'the range of 238-247 kJ/mol" (Aboulkas et al.)')


def _a_for(ea, T_ref, tau_s=60.0):
    """Pre-exponential factor (1/s) for an e-folding time tau at T_ref (the convention of reaction_templates.json, ASSUMPTION)."""
    return math.exp(ea / (R_GAS * T_ref)) / tau_s


@lru_cache(maxsize=1)
def pyrolysis_table():
    """{substance id: {'polymer_id', 'host_registered', 'channels': [{channel_id, a_s_inv, ea_j_mol, char_fraction,
    products: [{substance_id, mass_fraction}]}], 'source'}} for the polymers the pyrolyzer bridge can load."""
    lib = _pyro_library()
    pe = list(lib['polymers']['PE'])
    out = {
        'polystyrene': {'polymer_id': 'PS', 'host_registered': False,
                        'channels': [{'channel_id': 'PS', 'a_s_inv': 1.19728e16, 'ea_j_mol': 230120.0, 'char_fraction': 0.20,
                                      'products': [{'substance_id': 'nist_pps_73', 'mass_fraction': 0.40},
                                                   {'substance_id': 'nist_pps_72', 'mass_fraction': 0.20},
                                                   {'substance_id': 'nist_pps_71', 'mass_fraction': 0.20}]}],
                        'source': SRC_MADORSKY + '; A from an e-folding time of 1 min at 400 C (reaction_templates.json, assumption); '
                                  'the 20 % Madorsky does not name (higher oligomers) is booked as cup residue (assumption)'},
        'pmma': {'polymer_id': 'PMMA', 'host_registered': True,
                 'channels': [{'channel_id': 'PMMA', 'a_s_inv': 1.05139e17, 'ea_j_mol': 242280.0, 'char_fraction': 0.092,
                               'products': [{'substance_id': 'methyl_methacrylate', 'mass_fraction': 0.908}]}],
                 'source': SRC_CHEN_XU + '; MMA = the midpoint 90.8 % of the MMA + CO2 range (CO2 not separated), the rest booked as '
                           'cup residue; A as in reaction_templates.json pmma_depolymerisation_mma (assumption)'},
        'polyethylene': {'polymer_id': 'PE', 'host_registered': False,
                         'channels': [{'channel_id': 'PE', 'a_s_inv': _a_for(242500.0, 723.15), 'ea_j_mol': 242500.0, 'char_fraction': 0.0,
                                       'products': [{'substance_id': x, 'mass_fraction': 1.0 / len(pe)} for x in pe]}],
                         'source': SRC_PE_EA + ' (midpoint 242.5 kJ/mol); products: the %d PE pyrolyzates of the NIST Polymer Pyrolysis '
                                   'Search library (alkane / 1-alkene / alpha,omega-diene series) with EQUAL mass shares (assumption: EI '
                                   'intensities are not yields, no yield data for the PY-3030D); A from an e-folding time of 1 min at '
                                   '450 C (assumption)' % len(pe)},
    }
    return out


# NIST pyrolyzate id -> world / GC spectral-library id (by name and formula; None: no fingerprint in the GC library = no FID peak)
_GC_BY_NAME = {'Styrene': 'styrene', 'Toluene': 'toluene', 'Benzene': 'benzene', 'Naphthalene': 'naphthalene', 'Phenol': 'phenol',
               'Benzoic acid': 'benzoic_acid', 'Heptane': 'heptane', 'Octane': 'octane', 'Nonane': 'nonane', 'Decane': 'decane',
               'Undecane': 'undecane', 'Dodecane': 'dodecane', 'Tridecane': 'tridecane', 'Tetradecane': 'tetradecane',
               'Pentadecane': 'pentadecane', 'Hexadecane': 'hexadecane', 'Heptadecane': 'heptadecane', 'Octadecane': 'octadecane',
               'Nonadecane': 'nonadecane', 'Eicosane': 'icosane'}


def gc_id(product_id):
    """The world / GC spectral-library id of a pyrolysis product (NIST pyrolyzate ids by name; world ids as they are), or None."""
    if not product_id.startswith('nist_pps_'):
        return product_id if S.known(product_id) else None
    rec = _pyro_library()['substances'].get(product_id) or {}
    sid = _GC_BY_NAME.get(rec.get('name'))
    return sid if sid and S.known(sid) else None


def pyrolysis_products(sid, kg):
    """{world id: kg} a complete pyrolysis of kg of polymer sid releases (products without a world id left out), and the residue kg."""
    p = pyrolysis_table().get(sid)
    if p is None:
        return {}, kg
    out, char = {}, 0.0
    for ch in p['channels']:
        char += kg * ch['char_fraction']
        for x in ch['products']:
            w = gc_id(x['substance_id'])
            if w:
                out[w] = out.get(w, 0.0) + kg * x['mass_fraction']
    return out, char

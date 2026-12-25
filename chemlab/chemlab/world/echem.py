"""Electrochemistry of the material world: what the electrochemical bridges (world/bridges_echem.py) need to
know about a cell - the solution in a container from the ledger, the electrodes standing in it, and the numbers the instrument
runtimes take (concentrations, conductivity, uncompensated resistance, couples, electrode areas).

The runtimes keep their own electrochemical models (Gamry Reference 620: reversible planar-diffusion CV / waveform current; Pine
WaveVortex 10: Levich mass transport at the rotating disk; CHI 440C: Sauerbrey + quasi-static Butler-Volmer plating; CHI 920D: SECM
feedback; IKA ElectraSyn 2.0: two-electrode circuit).  This module only turns what is really in a container into their inputs; the
Faraday chemistry of an electrolysis is the world's kinetics level 5 (kinetics.py, reaction_templates.json level-5 templates).

Data (every number cited; assumptions stated):

* ions in water: diffusion coefficients at infinite dilution, 298.15 K, from the USGS PHREEQC database as the Pine / CHI 920D runtimes
  read them (assets/expansion_batch04/t4_measure/pine_wavevortex10/diffusion_library.json: phreeqc.dat -dw values, e.g. Cu+2 7.33e-10,
  K+ 1.96e-9, Cl- 2.033e-9, SO4-2 1.07e-9, H+ 9.31e-9 m2/s); Ag+ 1.648e-9 m2/s from the CRC Handbook of Chemistry and Physics,
  'Ionic Conductivity and Diffusion at Infinite Dilution' (Ag+ lambda 61.9 S cm2/mol, D 1.648e-9 m2/s; not in phreeqc.dat).
* conductivity of an aqueous solution: kappa = sum_i z_i^2 F^2 D_i c_i / (R T) (Nernst-Einstein; Kohlrausch's independent migration
  of ions at infinite dilution).  Assumption: no concentration correction (activity, relaxation, ion pairing), so kappa is too high
  by roughly 10-30 % at 0.1 mol/L - the ohmic drop computed from it is a lower bound.  Salts dissociate fully, sulfuric acid to
  H+ + HSO4- (second dissociation, pKa ~2, neglected: stated).
* conductivity in acetonitrile: tetraethylammonium tetrafluoroborate Lambda0 = 197.0 S cm2/mol at 25 C (Kalugin, Lukinova,
  Novikov, V. N. Karazin Kharkiv Natl. Univ. Bull. Chem. Ser. 33 (2019) 23-36, doi 10.26565/2220-637X-2019-33-02, Table 2,
  option II); the same infinite-dilution assumption (their association constant log KA = 1.15 is not applied).
* a solvent without dissolved ions: 5.5e-6 S/m, the conductivity of ASTM D1193 type I water (18 MOhm cm, 0.056 uS/cm); used for
  every pure solvent (assumption: purified organic solvents conduct no better than ultrapure water).
* uncompensated resistance of a disk working electrode: R_u = 1 / (4 kappa r) (J. Newman, 'Resistance for Flow of Current to a Disk',
  J. Electrochem. Soc. 113 (1966) 501-502: the primary resistance between a disk and a distant counter electrode).  For other
  geometries (ElectraSyn parallel plates) R = gap / (kappa A).
* double-layer capacitance: 0.2 F/m2 (20 uF/cm2), assumption inside the 10-40 uF/cm2 range of solid electrodes (A. J. Bard, L. R.
  Faulkner, Electrochemical Methods, 2nd ed., Wiley 2001, sec. 1.2).
* couples the world can put into the Gamry runtime (gamry_ref620_redox_library):
  - ferrocene / ferrocenium in acetonitrile, record redox_fcp_to_fc_acetonitrile (E1/2 0.40 V vs aqueous SCE, Connelly & Geiger,
    Chem. Rev. 96 (1996) 877, as the library cites it); D(Fc) = 2.30e-9 m2/s at 298 K in MeCN / 0.1 M Bu4NClO4 (Rogers, Silvester,
    Poole, Aldous, Hardacre, Compton, J. Phys. Chem. C 112 (2008) 2729; used so in Barnes et al., arXiv:1305.4773 sec. 4.2); D(Fc+)
    taken equal (Wang, Rogers, Compton, J. Electroanal. Chem. 648 (2010) 15: the Fc / Fc+ diffusion-coefficient ratio is very close
    to 1).  The runtime uses nonaqueous E1/2 records only against the SCE they were reported on.
* electrodeposition couples (rotating disk, EQCM, electrolysis): Cu2+/Cu E0 0.337 V, Ag+/Ag E0 0.7996 V, O2/H2O 1.229 V vs SHE
  (gamry_ref620_redox_library records redox_cup2_to_cu_s, redox_agp_to_ag_s, redox_o2_g_to_h2o).
* kinematic viscosity of a dilute aqueous solution: that of water, eta 0.8949 mPa s / rho 998 kg/m3 (substances.json water, HSDB /
  The Water Encyclopedia, 25 C) = 0.897e-6 m2/s (assumption: the dilute salts change it by a few %).

The world never tells the agent these numbers; the bridges pass them to the runtimes as the trusted host and record them in their
notes for the evaluator.
"""
import json
import math
from functools import lru_cache

from . import substances as S
from ..hosts import CHEMSIM_ROOT

F_C_MOL = 96485.33212
R_J_MOL_K = 8.314462618
T_REF_K = 298.15

PINE_LIBRARY = CHEMSIM_ROOT / 'assets' / 'expansion_batch04' / 't4_measure' / 'pine_wavevortex10' / 'diffusion_library.json'
GAMRY_LIBRARY = CHEMSIM_ROOT / 'assets' / 'reactions' / 'gamry_ref620_redox_library' / 'templates.json'

WATER_FLOOR_S_M = 5.5e-6           # ASTM D1193 type I water, 18 MOhm cm (module doc)
DOUBLE_LAYER_F_M2 = 0.2            # 20 uF/cm2 (module doc, assumption)
AG_PLUS_D_M2_S = 1.648e-9          # CRC Handbook, ionic conductivity and diffusion at infinite dilution (module doc)
WATER_NU_M2_S = 0.8949e-3 / 998.0  # kinematic viscosity of water, 25 C (module doc)
ET4NBF4_MECN_LAMBDA0 = 197.0e-4    # S m2/mol, Kalugin 2019 Table 2, 25 C (module doc)

# world substance -> [(ion id, ions per formula unit)]: full dissociation in water (sulfuric acid to H+ + HSO4-, module doc)
SALT_IONS = {
    'copper_sulfate': [('cu_2_cation2', 1), ('so4_2_anion2', 1)],
    'copper_nitrate': [('cu_2_cation2', 1), ('no3_anion1', 2)],
    'sodium_sulfate': [('na_cation1', 2), ('so4_2_anion2', 1)],
    'sulfuric_acid': [('h_cation1', 1), ('hso4_anion1', 1)],
    'nitric_acid': [('h_cation1', 1), ('no3_anion1', 1)],
    'hydrochloric_acid': [('h_cation1', 1), ('cl_anion1', 1)],
    'silver_nitrate': [('ag_cation1', 1), ('no3_anion1', 1)],
    'potassium_chloride': [('k_cation1', 1), ('cl_anion1', 1)],
    'sodium_chloride': [('na_cation1', 1), ('cl_anion1', 1)],
    'potassium_nitrate': [('k_cation1', 1), ('no3_anion1', 1)],
    'lithium_chloride': [('li_cation1', 1), ('cl_anion1', 1)],
    'sodium_hydroxide': [('na_cation1', 1), ('oh_anion1', 1)],
    'potassium_hydroxide': [('k_cation1', 1), ('oh_anion1', 1)],
}
# salts with a cited molar conductivity in an organic solvent: {salt: {solvent: Lambda0 S m2/mol}}
ORGANIC_SALTS = {'tetraethylammonium_tetrafluoroborate': {'acetonitrile': ET4NBF4_MECN_LAMBDA0}}

# electroactive metal ions the deposition models take: ion id -> (metal substance, n, gamry library record of M^n+/M)
METAL_IONS = {'cu_2_cation2': ('copper', 2, 'redox_cup2_to_cu_s'), 'ag_cation1': ('silver', 1, 'redox_agp_to_ag_s')}
O2_H2O_RECORD = 'redox_o2_g_to_h2o'

# soluble redox couples for the Gamry template cell: world id -> data (module doc)
COUPLES = {
    'ferrocene_acetonitrile': {
        'reduced': 'ferrocene', 'oxidized': None, 'solvent': 'acetonitrile', 'record': 'redox_fcp_to_fc_acetonitrile', 'n': 1,
        'D_red_m2_s': 2.30e-9, 'D_ox_m2_s': 2.30e-9, 'reference_required': 'refel_sce_sat_kcl',
        'source': 'D(Fc) 2.30e-9 m2/s, MeCN, 298 K: Rogers et al., J. Phys. Chem. C 112 (2008) 2729 (as used in arXiv:1305.4773 sec. 4.2); '
                  'D(Fc+) = D(Fc): Wang, Rogers, Compton, J. Electroanal. Chem. 648 (2010) 15 (ratio ~1); E1/2 from the Gamry library '
                  'record (Connelly & Geiger 1996, vs SCE)'},
}


@lru_cache(maxsize=1)
def ion_library():
    """{ion id: {'z', 'D_m2_s', 'source'}}: the USGS PHREEQC diffusion library of the Pine / CHI 920D runtimes, plus Ag+ (CRC)."""
    doc = json.loads(PINE_LIBRARY.read_text(encoding='utf-8'))['substances']
    out = {sid: {'z': int(r['charge']), 'D_m2_s': float(r['diffusion_m2_s']),
                 'source': 'USGS phreeqc.dat line %s (Pine diffusion_library.json)' % ((r.get('source') or {}).get('line'))}
           for sid, r in doc.items()}
    out['ag_cation1'] = {'z': 1, 'D_m2_s': AG_PLUS_D_M2_S, 'source': 'CRC Handbook, ionic conductivity and diffusion at infinite dilution'}
    return out


@lru_cache(maxsize=1)
def gamry_records():
    doc = json.loads(GAMRY_LIBRARY.read_text(encoding='utf-8'))
    return {r['substance_id']: r for r in doc['templates']}


def e0_vs_she(record_id):
    """Standard potential (V vs SHE) of a Gamry-library couple record."""
    r = gamry_records()[record_id]
    return float(r['e_standard_v'])


def reference_vs_she(reference_id):
    if reference_id in (None, 'she', 'refel_she'):
        return 0.0
    return float(gamry_records()[reference_id]['potential_vs_she_v'])


def electrode_reference_vs_she(world, c):
    # V vs SHE of the reference electrode c = the documented potential of that product in its
    # catalog entry (CHI150 sheet: 0.241 V; Pine RREF0021 page: +0.199 V, 4 M KCl with AgCl), else the Gamry library record it names.
    d = electrode_data(world, c)
    if d.get('potential_vs_she_v') is not None:
        return float(d['potential_vs_she_v'])
    return reference_vs_she(d.get('reference_id'))


# ==================================================================================================== the solution
def liquid_of(c):
    return c.phases()[0]


def liquid_volume_m3(liquid):
    return sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())


def main_solvent(liquid):
    """The liquid species with the largest mass among those that are liquids at room temperature (None for an empty liquid).  Species
    the shared table files 'aqueous' (dissolved acids, salts, dyes) are solutes, never the solvent: since
    nitric / hydrochloric acid carry a world-side apparent density, a > 50 % HNO3 liquid would otherwise name nitric_acid."""
    solv = {sid: m for sid, m in liquid.items() if S.ledger_phase(sid, T_REF_K) == 'liquid' and S.density(sid)
            and (S.table().get(sid) or {}).get('phase') != 'aqueous'}
    return max(solv, key=solv.get) if solv else None


def ions(liquid, vol_m3):
    """{ion id: mol/m3} of the dissolved salts of an aqueous liquid (SALT_IONS)."""
    out = {}
    if vol_m3 <= 0:
        return out
    for sid, kg in liquid.items():
        for ion, nu in SALT_IONS.get(sid, ()):
            out[ion] = out.get(ion, 0.0) + nu * kg / S.molar_mass(sid) / vol_m3
    return out


def conductivity(liquid, T_K=T_REF_K):
    """(kappa S/m, {part: S/m}) of a liquid {sid: kg}: aqueous ions by Nernst-Einstein, organic salts by their cited Lambda0, at least
    the pure-solvent floor (module doc)."""
    vol = liquid_volume_m3(liquid)
    if vol <= 0:
        return 0.0, {}
    solvent = main_solvent(liquid)
    parts = {}
    if solvent == 'water':
        lib = ion_library()
        for ion, c in ions(liquid, vol).items():
            d = lib.get(ion)
            if d:
                parts[ion] = d['z'] ** 2 * F_C_MOL ** 2 * d['D_m2_s'] * c / (R_J_MOL_K * T_REF_K)
    for salt, by_solvent in ORGANIC_SALTS.items():
        lam = by_solvent.get(solvent)
        if lam and liquid.get(salt, 0.0) > 0:
            parts[salt] = lam * liquid[salt] / S.molar_mass(salt) / vol
    kappa = sum(parts.values())
    return max(kappa, WATER_FLOOR_S_M), parts


def supporting_electrolyte(liquid):
    """mol/m3 of inert supporting electrolyte (salts other than the electroactive ones) in the liquid."""
    vol = liquid_volume_m3(liquid)
    if vol <= 0:
        return 0.0
    out = 0.0
    for sid, kg in liquid.items():
        if sid in SALT_IONS and not any(ion in METAL_IONS for ion, _ in SALT_IONS[sid]):
            out += kg / S.molar_mass(sid) / vol
        elif sid in ORGANIC_SALTS:
            out += kg / S.molar_mass(sid) / vol
    return out


def disk_resistance(kappa, radius_m):
    """R_u = 1 / (4 kappa r) (Newman 1966, module doc)."""
    return 1.0 / (4.0 * max(kappa, 1e-30) * radius_m)


def couples_in(liquid):
    """[(couple id, data, c_red mol/m3, c_ox mol/m3)] of the soluble couples present in the liquid (largest first)."""
    vol = liquid_volume_m3(liquid)
    solvent = main_solvent(liquid)
    out = []
    if vol <= 0:
        return out
    for cid, d in COUPLES.items():
        if d['solvent'] != solvent:
            continue
        c_red = liquid.get(d['reduced'], 0.0) / S.molar_mass(d['reduced']) / vol if d['reduced'] else 0.0
        c_ox = liquid.get(d['oxidized'], 0.0) / S.molar_mass(d['oxidized']) / vol if d['oxidized'] else 0.0
        if c_red > 0 or c_ox > 0:
            out.append((cid, d, c_red, c_ox))
    out.sort(key=lambda x: -(x[2] + x[3]))
    return out


def metal_ions_in(liquid):
    """{ion id: mol/m3} of the depositable metal ions (METAL_IONS) in an aqueous liquid."""
    vol = liquid_volume_m3(liquid)
    if vol <= 0 or main_solvent(liquid) != 'water':
        return {}
    return {ion: c for ion, c in ions(liquid, vol).items() if ion in METAL_IONS and c > 0}


def metal_salt_of(liquid, ion):
    """The ledger substance that carries metal ion ``ion`` in the liquid (largest), or None."""
    cands = [(sid, kg) for sid, kg in liquid.items() if any(i == ion for i, _ in SALT_IONS.get(sid, ()))]
    return max(cands, key=lambda x: x[1])[0] if cands else None


# ==================================================================================================== electrodes (catalog data)
def electrode_data(world, c):
    """The catalog 'electrode' entry of a container of family 'electrode' ({} for anything else)."""
    if c is None or c.family != 'electrode':
        return {}
    return dict((world.catalog().get(c.type_id) or {}).get('electrode') or {})


def describe_electrode(world, c):
    d = electrode_data(world, c)
    t = world.catalog().get(c.type_id) or {}
    return '%s (%s %s)' % (c.id, t.get('maker') or '', t.get('catalogue_no') or t.get('name_en') or c.type_id)


# ==================================================================================================== cell geometry
def fill_height_m(c):
    """Liquid height in a container with a cylindrical interior estimate (catalog 'interior': radius_m, floor_m)."""
    inner = c.info.get('interior') or {}
    r = inner.get('radius_m')
    vol = c.liquid_volume_phase_m3()
    if not r or vol <= 0:
        return 0.0
    r1, hh = inner.get('radius_top_m'), inner.get('height_m')
    if inner.get('shape') == 'frustum' and r1 and hh:       # the Pine RDE cell widens upward: V(h) of a cone frustum, solved for h
        k = (r1 - r) / (hh - (inner.get('floor_m') or 0.0))
        if abs(k) > 1e-9:
            return ((r ** 3 + 3.0 * k * vol / math.pi) ** (1.0 / 3.0) - r) / k
    return vol / (math.pi * r * r)


def kinematic_viscosity(liquid):
    """m2/s: water's for an aqueous liquid (module doc); None for other solvents (no cited value)."""
    return WATER_NU_M2_S if main_solvent(liquid) == 'water' else None

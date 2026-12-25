"""Sample digestion in the material world: wet oxidation of organic matter by nitric acid,
release and dissolution of metal fines, UV/H2O2 mineralisation of dissolved organics.  Used by world/bridges_digest.py (Anton Paar
Multiwave 7101, SCP DigiPREP MS, Metrohm 909 UV Digester); the instruments' runtimes own the temperatures, programmes and lamp,
this module owns what happens to the matter in a vessel.  Pure functions on a ledger.Container plus a small per-vessel record in
``c.info['digest']`` (evaluator: ``record(c)``).

1. Oxidation of organic matter by HNO3 (``acid_step``).
   What breaks down when (Gonzalez, Souza, Oliveira, Forato, Nóbrega and Nogueira, 'Microwave-assisted digestion procedures for
   biological samples with diluted nitric acid: identification of reaction products', Talanta 79 (2009) 396-401, p.396, citing
   ref. 2 there: 'when concentrated nitric acid is employed carbohydrates matrices are rapidly decomposed at 140 C, while protein
   molecules are decomposed at 150 C, and lipid molecules require approximately 160 C'): an organic species (``matrix_class``:
   'carbohydrate' = only C, H, O with H/O = 2 +- 0.2 and O/C >= 0.8; 'protein' = organic N (amines, amides, amino acids); 'lipid'
   = everything else - hydrocarbons, aromatics, fats, esters, acids; the aromatics are put with the lipids as the most resistant
   class, assumption) is destroyed above its class onset ONSET_K, first order with DESTROY_TAU_S (assumption: 'rapidly
   decomposed'; no time constant is given), as long as the vessel's liquid holds at least MIN_HNO3_MOL_L of HNO3 (the most dilute
   acid of the cited data, 0.7 mol/L, Garitta 2021; below it nothing is modelled).
   Residual carbon: a nitric acid digest keeps part of the carbon as nitro-aromatic and carboxylic acids (Gonzalez 2009 p.397:
   'Benzoic, oxalic, picric, terephthalic acids and m- and p-nitrobenzoic acids were the products identified after decomposition'
   (Mörner); nitrobenzoic acid isomers in their own digests).  The world keeps that carbon as benzoic acid (RESIDUE; stated
   simplification: one documented residue species stands for the mixture, so the digest carries the residual carbon - what a TOC
   or the C emission line sees - and its acid, but not the nitro groups).  The residual carbon fraction at temperature T,
   RCC_inf(class, T), is log-linear in T through cited points (``RCC_POINTS``) and constant below the first one: carbohydrate 7 %
   at <= 200 C, 1 % at 240 C (rice flour); protein 22 % at <= 200 C, 9 % at 240 C (bovine liver) - both Garitta, Fialho, de
   Oliveira, Maria, Pirola, Ferreira and Nóbrega, J. Braz. Chem. Soc. 32 (2021) (4), DOI 10.21577/0103-5053.20200222, Table 6,
   single reaction chamber (the pressurised-cavity design of the Multiwave 7101's PDC), 0.5 g sample, 8 mL 3.0 mol/L HNO3 + 2 mL
   H2O2 30 %, 200 C programme (Table 2) and 240 C programme (Table 3); Gonzalez 2009 Fig. 1 agrees at 160-170 C with 14 mol/L
   HNO3 (bovine muscle 21 %, 23 % for SRM 8414 p.398); lipid 46 % at <= 200 C (Gonzalez 2009 Fig. 1: bovine viscera, 64 % ether
   extract, 14 mol/L, 160-170 C), 19 % at 240 C (assumption: the same fall as the protein class between 200 and 240 C); beyond
   240 C the last slope continues (protein 4.7 % at 270 C, 2.4 % at 300 C; consistent with 'Sample digestion with nitric acid
   between 220 and 250 C ... leads to residual carbon contents in the low percentage range', H. Matusiewicz, Wet digestion methods,
   Comprehensive Analytical Chemistry 41 (2003) ch. 13).  When a parent is destroyed at T, RCC_inf(T) of its carbon goes to the
   residue, the rest to CO2; when the vessel is later hotter, the residue above the new RCC_inf (sum over the destroyed carbon of
   each class) is oxidised with RESIDUE_TAU_S (assumption), so the residual carbon follows the hottest part of the programme.
   No concentration dependence above 0.7 mol/L (Gonzalez 2009: 2, 7 and 14 mol/L gave similar RCC for protein samples, p.398).
   Stoichiometry: the organic part goes to CO2, H2O, NO (organic N), H2SO4 (S), HCl (Cl) and the residue.  The electrons it gives
   up follow from the oxidation states of the products alone (those of a neutral molecule sum to zero): e = 4c + h - 2o + 2n + 6s
   - x per mole (30 for the residue benzoic acid).  The oxidants take them in this order: H2O2 (2 e-), O2 (4 e-: the O2 that H2O2
   decomposition left in a closed vessel re-oxidises NO to HNO3, so it acts as the terminal oxidant - Castro et al., Talanta 78
   (2009) 1378, PMID 19362204: 'the formation of NO and its conversion to NO2 by O2 exerts a major effect in the oxidation of organic
   matter'; Gonzalez 2009 p.396-397 the same NO / O2 cycle), then HNO3 (3 e-, HNO3 -> NO, the product of the world's HNO3 templates).
   Water closes the hydrogen balance; every step is checked for element balance (``_balanced``).  When the oxidants run out the
   destruction stops (too little acid for the sample = an incomplete digestion).
   Not covered (stated in the record): organics with elements other than C, H, N, O, S, Cl (no product species in the table: P, Br,
   I, F, metals, Si), and species a world kinetics template already takes with nitric acid (glucose, copper, iron, calcium
   carbonate, magnesium oxide ...: kinetics.py runs them in the same vessel; counting them twice would be wrong).
   The gases (CO2, NO, O2) stay in the closed vessel until it is opened (the world's capped-container rule; in the PDC they share the
   cavity, whose pressure the Multiwave runtime does not model either).

2. Metal fines (``metal_step``).  A metal black in the vessel (palladium: the Pd fines of a Suzuki product, world/particles.py)
   is held in the organic matter it came with (the particles.py host rule: fines stay in the organic product) and becomes
   accessible to the acid as that host matter is destroyed: accessible share = 1 - (parent organic carbon left) / (parent organic
   carbon when the digestion started) - the residue acids of section 1 are dissolved and hold nothing - and the whole of it when
   the vessel held no organic matter (assumption, reason: an ICP-MS method transfer found Pd spike recoveries of about 40-50 %
   after an HCl/HNO3 microwave digestion of a complex solid matrix, 'primarily due to incomplete sample digestion', 98-100 % once
   the digestion was complete - A. Izmer, 'Resolving poor recovery and memory effects in trace metal analysis by ICP-MS: a case
   study', Spectroscopy Online, 19 Aug 2026).  Accessible palladium dissolves in hot oxidising acid (palladium is the platinum
   metal nitric acid dissolves; commercial Pd ICP standards are Pd in 5-10 % HNO3, Agilent 5190-8426 certificate of analysis)
   with a first-order time constant PD_TAU_S at T >= PD_MIN_K (assumption: a sub-micron black of 1-5 m2/g dissolves within
   minutes in hot acid; no measured rate was found): 3 Pd + 8 HNO3 -> 3 Pd(NO3)2 + 2 NO + 4 H2O, or with chloride present (at
   least 4 HCl per Pd) 3 Pd + 12 HCl + 2 HNO3 -> 3 H2PdCl4 + 2 NO + 4 H2O (the aqua-regia route).  Metals with a world kinetics
   template (Cu, Fe, Zn) are left to kinetics.py.

2b. Acid dissolution of insoluble solids (``solid_acid_step``): the world's shared templates that take one solid with acid alone
   (copper, iron, calcium carbonate, magnesium oxide + HNO3; zinc + HCl; their rates are the shared library's) run in kinetics.py on
   the dissolved part of a solid reactant only (the round-2 rule for organic solids), which leaves an insoluble mineral or metal
   untouched; in a digestion vessel the same template, with its own rate law, window and catalyst, runs on the undissolved solid
   (first order in it, limited by the acid) - a dissolution at the solid's surface.

3. UV/H2O2 mineralisation (``uv_step``, Metrohm 909).  The 909 runtime integrates each tube's hydroxyl-radical exposure D_i =
   integral [OH] dt (its host [OH] and site weights; runtime truth.oh_exposure_mol_s_m3); a dissolved organic species reacts with
   1 - exp(-k_OH dD), k_OH from the runtime's own NIST library (assets/reactions/metrohm_909uv_digestion_library: Farhataziz and
   Ross, NSRDS-NBS 59 (1977) rate constants, SI units), else K_OH_DEFAULT (assumption, the median of that library, stated in the
   record).  What reacts is taken to mineralise completely (CO2, H2O, HNO3 for organic N, H2SO4, HCl: assumption - the
   intermediates' slower oxidation is not modelled) with H2O2 then O2 as the oxidant (909 manual p.10: hydroxyl radicals from the
   added H2O2; 'Depending on the sample matrix, it may be necessary to add more H2O2 during digestion' p.10 / 'top off' p.28): the
   mineralisation stops when the vessel's H2O2 and O2 are used up.  When a step's demand exceeds what is left, every organic gets
   the same share of its demand (the OH attack is already proportional to k_OH c); the matrix's scavenging of OH (a lower
   exposure in a sugar-rich sample) is not modelled - only its use of the oxidant.
"""
import math

from . import elements as E
from . import substances as S

R = S.R_J_MOL_K
RESIDUE = 'benzoic_acid'              # the residual-carbon species (section 1)
ONSET_K = {'carbohydrate': 413.15, 'protein': 423.15, 'lipid': 433.15}       # Gonzalez 2009 p.396 (140 / 150 / 160 C)
RCC_POINTS = {   # (T_K, residual carbon fraction): log-linear in T, constant below the first point, last slope beyond the last
    'carbohydrate': ((473.15, 0.07), (513.15, 0.01)),      # Garitta 2021 Table 6, rice flour, SRC, 3.0 M HNO3 + H2O2
    'protein': ((473.15, 0.22), (513.15, 0.09)),           # Garitta 2021 Table 6, bovine liver (Gonzalez 2009: muscle 21-23 %)
    'lipid': ((473.15, 0.46), (513.15, 0.46 * 0.09 / 0.22)),   # Gonzalez 2009 Fig. 1 viscera 46 %; 240 C: protein ratio (assumption)
}
DESTROY_TAU_S = 60.0       # assumption: 'rapidly decomposed' above the class onset (Gonzalez 2009 p.396)
RESIDUE_TAU_S = 120.0      # assumption: the residue above the plateau of a hotter step oxidises within minutes
MIN_HNO3_MOL_L = 0.7       # the most dilute acid of the cited data (Garitta 2021 Table 6)
DIGESTIBLE = {'C', 'H', 'N', 'O', 'S', 'Cl'}
PD_TAU_S = 120.0           # assumption (module doc 2)
PD_MIN_K = 353.15          # assumption: hot acid (80 C)
PD_MIN_HNO3_MOL_L = 1.6    # assumption: oxidising acid (Pd(NO3)2 solutions are kept in >= 10 % HNO3, about 1.6 mol/L)
K_OH_DEFAULT = 3.25e6      # m3/(mol s): median of the 909 library's 50 NSRDS 59 rate constants (assumption for species it lacks)
METAL_PRODUCTS = {'palladium': {'nitrate': 'palladium_ii_nitrate', 'chloro': 'tetrachloropalladic_acid'}}
OXIDANT_E = {'hydrogen_peroxide': 2.0, 'oxygen': 4.0, 'nitric_acid': 3.0}


# ======================================================================== composition helpers
def comp(sid):
    try:
        return E.composition_of(sid)
    except Exception:                                                      # noqa: BLE001 - unreadable formula: not digested
        return None


def _carbonate(sid):
    return sid == 'carbon_dioxide' or 'CO3' in ((S.table().get(sid) or {}).get('formula') or '')


def organic_like(sid):
    """Organic (C and H in the formula) whatever else it holds: host matter for metal fines."""
    cp = comp(sid)
    return bool(cp) and cp.get('C', 0) > 0 and cp.get('H', 0) > 0 and not _carbonate(sid)


def is_organic_matter(sid):
    """Organic matter this model can destroy: C and H, nothing but C, H, N, O, S, Cl."""
    return organic_like(sid) and set(comp(sid)) <= DIGESTIBLE


def matrix_class(sid):
    cp = comp(sid) or {}
    c, h, o = cp.get('C', 0), cp.get('H', 0), cp.get('O', 0)
    if set(cp) <= {'C', 'H', 'O'} and c > 0 and o > 0 and o / c >= 0.8 and abs(h / o - 2.0) <= 0.2:
        return 'carbohydrate'
    if cp.get('N', 0) > 0:
        return 'protein'
    return 'lipid'


def rcc_inf(cls, T_K):
    """Residual carbon fraction of class ``cls`` digested at T (module doc 1)."""
    (t0, r0), (t1, r1) = RCC_POINTS[cls]
    if T_K <= t0:
        return r0
    slope = (math.log(r1) - math.log(r0)) / (t1 - t0)
    return math.exp(math.log(r0) + slope * (T_K - t0))


def electrons(cp, n_product='NO'):
    """Electrons one mole gives up when oxidised to CO2, H2O, H2SO4, HCl and NO (n_product 'NO') or HNO3 ('HNO3')."""
    n_ox = {'NO': 2, 'HNO3': 5}[n_product]
    return 4 * cp.get('C', 0) + cp.get('H', 0) - 2 * cp.get('O', 0) + n_ox * cp.get('N', 0) + 6 * cp.get('S', 0) - cp.get('Cl', 0)


def covered_by_template(sid, partner='nitric_acid'):
    """True when a world solution template takes sid together with ``partner`` (kinetics.py runs it)."""
    for t in S.templates().values():
        r = t.get('reactants') or {}
        if sid in r and partner in r and (t.get('conditions') or {}).get('phase') in ('liquid', 'aqueous'):
            return True
    return False


def _mol(c, sid):
    return c.mass(sid) / S.molar_mass(sid) if c.mass(sid) > 0 else 0.0


def hno3_molarity(c):
    """mol HNO3 per litre of the vessel's liquid phase (ledger volume)."""
    v = c.liquid_volume_phase_m3()
    return _mol(c, 'nitric_acid') / (v * 1e3) if v > 0 else 0.0


def _balanced(reactants, products, tol=1e-9):
    """Element balance of one reaction step ({sid: mol} each side)."""
    tot = {}
    for side, sign in ((reactants, 1.0), (products, -1.0)):
        for sid, n in side.items():
            for el, k in (comp(sid) or {}).items():
                tot[el] = tot.get(el, 0.0) + sign * k * n
    scale = max(1e-30, max(abs(n) for n in list(reactants.values()) + list(products.values())))
    return all(abs(v) <= tol * scale * 10 for v in tot.values()), tot


def _apply(c, reactants, products):
    for sid, n in reactants.items():
        if n > 0:
            c.add(sid, -min(c.mass(sid), n * S.molar_mass(sid)))
    for sid, n in products.items():
        if n > 0:
            c.add(sid, n * S.molar_mass(sid))


def _react(c, sid, dn, residue_frac=0.0, n_product='NO', oxidants=('hydrogen_peroxide', 'oxygen', 'nitric_acid')):
    """Destroy dn mol of organic sid: residue_frac of its carbon to RESIDUE, the rest oxidised (module doc 1 / 3).  The vessel's
    oxidants supply the electrons in order; less than dn goes when they run out.  Returns (mol destroyed, reactants, products)."""
    cp = comp(sid)
    rc = comp(RESIDUE)
    if dn <= 0 or not cp:
        return 0.0, {}, {}
    C = cp.get('C', 0)
    r_per = residue_frac * C / rc['C'] if residue_frac > 0 else 0.0      # mol residue per mol parent
    e_per = electrons(cp, n_product) - r_per * electrons(rc, 'NO')
    if e_per < 0:                                                          # the parent is more oxidised than CO2 + residue: no residue
        r_per, e_per = 0.0, electrons(cp, n_product)
    avail = {o: _mol(c, o) for o in oxidants}
    supply = sum(avail[o] * OXIDANT_E[o] for o in oxidants)
    if e_per > 0:
        dn = min(dn, supply / e_per * (1 - 1e-12))
    dn = min(dn, _mol(c, sid))
    if dn <= 1e-30:
        return 0.0, {}, {}
    need = e_per * dn
    use = {}
    for o in oxidants:
        x = min(avail[o], max(0.0, need) / OXIDANT_E[o])
        use[o] = x
        need -= x * OXIDANT_E[o]
    S_, Cl, N, H = cp.get('S', 0) * dn, cp.get('Cl', 0) * dn, cp.get('N', 0) * dn, cp.get('H', 0) * dn
    r = r_per * dn
    a = use.get('nitric_acid', 0.0)                    # HNO3 reduced to NO
    reac = {sid: dn}
    reac.update({o: x for o, x in use.items() if x > 0})
    prod = {'carbon_dioxide': C * dn - rc['C'] * r}
    if r > 0:
        prod[RESIDUE] = r
    if n_product == 'NO':
        prod['nitric_oxide'] = N + a
    else:                                              # UV path: organic N to nitrate; no HNO3 reduced (not an oxidant there)
        if N > 0:
            prod['nitric_acid'] = N
        if a > 0:
            prod['nitric_oxide'] = a
    if S_:
        prod['sulfuric_acid'] = S_
    if Cl:
        prod['hydrochloric_acid'] = Cl
    h_in = H + a + 2 * use.get('hydrogen_peroxide', 0.0)
    h_out = rc['H'] * r + 2 * S_ + Cl + prod.get('nitric_acid', 0.0)
    w = (h_in - h_out) / 2.0
    if w >= 0:
        prod['water'] = w
    else:
        if _mol(c, 'water') < -w:
            return 0.0, {}, {}
        reac['water'] = -w
    prod = {k: v for k, v in prod.items() if v > 0}
    ok, tot = _balanced(reac, prod)
    if not ok:
        raise AssertionError('unbalanced digestion step for %s: %s' % (sid, tot))
    _apply(c, reac, prod)
    return dn, reac, prod


# ======================================================================== the per-vessel record (evaluator)
def record(c):
    d = c.info.setdefault('digest', {})
    for k, v in (('destroyed_mol', {}), ('destroyed_C_mol', {}), ('residue_oxidised_mol', 0.0), ('dissolved_mol', {}),
                 ('not_modelled', []), ('oxidant_exhausted', False), ('T_max_K', None)):
        d.setdefault(k, v if not isinstance(v, (dict, list)) else type(v)())
    return d


def parent_carbon_mol(c):
    """Carbon (mol) of the organic matter in c that is not the residue species."""
    return sum(_mol(c, sid) * comp(sid).get('C', 0) for sid in c.masses if sid != RESIDUE and organic_like(sid))


def organic_carbon_mol(c):
    return sum(_mol(c, sid) * comp(sid).get('C', 0) for sid in c.masses if organic_like(sid))


def start(c, how):
    """Book the start of a digestion of vessel c (first call only): the parent organic carbon and metals then (host rule)."""
    d = record(c)
    if 'C0_mol' not in d:
        d['C0_mol'] = parent_carbon_mol(c)
        d['TOC0_mol'] = organic_carbon_mol(c)
        d['metals0_mol'] = {m: _mol(c, m) for m in METAL_PRODUCTS if c.mass(m) > 0}
        d['started_by'] = how
    return d


def residual_carbon_fraction(c):
    """Organic carbon left / organic carbon at the start (residue included): the digest's RCC."""
    d = record(c)
    c0 = d.get('TOC0_mol') or 0.0
    return organic_carbon_mol(c) / c0 if c0 > 0 else 0.0


# ======================================================================== 1. nitric acid
def acid_step(c, dt, T_K):
    """One clock step of a hot acid digestion in vessel c at temperature T (K).  Returns {sid: mol destroyed}."""
    d = start(c, 'acid')
    out = {}
    if dt <= 0:
        return out
    d['T_max_K'] = T_K if d['T_max_K'] is None else max(d['T_max_K'], T_K)
    if c.mass('nitric_acid') <= 0 or hno3_molarity(c) < MIN_HNO3_MOL_L:
        if T_K >= min(ONSET_K.values()) and any(organic_like(sid) and sid != RESIDUE for sid in c.masses):
            d['oxidant_exhausted'] = True                   # hot, organic matter left, the acid used up or too dilute
        return out
    for sid in sorted(c.masses):
        if sid == RESIDUE or not organic_like(sid) or c.mass(sid) <= 0:
            continue
        if not is_organic_matter(sid) or covered_by_template(sid):
            if sid not in d['not_modelled']:
                d['not_modelled'].append(sid)
            continue
        cls = matrix_class(sid)
        if T_K < ONSET_K[cls]:
            continue
        dn = _mol(c, sid) * -math.expm1(-dt / DESTROY_TAU_S)
        done, _, _ = _react(c, sid, dn, residue_frac=rcc_inf(cls, T_K))
        if done > 0:
            out[sid] = done
            d['destroyed_mol'][sid] = d['destroyed_mol'].get(sid, 0.0) + done
            d['destroyed_C_mol'][cls] = d['destroyed_C_mol'].get(cls, 0.0) + done * comp(sid)['C']
        if dn > 0 and done < dn * (1 - 1e-9):
            d['oxidant_exhausted'] = True
    # the residue above the plateau of this temperature oxidises (module doc 1)
    target = sum(Cd * rcc_inf(cls, T_K) for cls, Cd in d['destroyed_C_mol'].items()) / comp(RESIDUE)['C']
    excess = _mol(c, RESIDUE) - target
    if excess > 1e-15:
        dn = excess * -math.expm1(-dt / RESIDUE_TAU_S)
        done, _, _ = _react(c, RESIDUE, dn, residue_frac=0.0)
        if done > 0:
            out[RESIDUE] = done
            d['residue_oxidised_mol'] += done
        if dn > 0 and done < dn * (1 - 1e-9):
            d['oxidant_exhausted'] = True
    return out


# ======================================================================== 2. metal fines
def accessible_share(c):
    d = record(c)
    c0 = d.get('C0_mol') or 0.0
    if c0 <= 0:
        return 1.0
    return max(0.0, min(1.0, 1.0 - parent_carbon_mol(c) / c0))


def metal_step(c, dt, T_K):
    """Dissolve the accessible part of the vessel's metal fines (module doc 2).  Returns {metal: mol dissolved}."""
    d = start(c, 'acid')
    out = {}
    if dt <= 0 or T_K < PD_MIN_K:
        return out
    acc = accessible_share(c)
    for metal, forms in METAL_PRODUCTS.items():
        n_now = _mol(c, metal)
        if n_now <= 0:
            continue
        n0 = (d.get('metals0_mol') or {}).get(metal, n_now)
        free = max(0.0, n_now - n0 * (1.0 - acc))          # the rest is still held in undestroyed organic matter
        if free <= 0:
            continue
        hno3, hcl = _mol(c, 'nitric_acid'), _mol(c, 'hydrochloric_acid')
        chloro = hcl >= 4.0 * n_now and hno3 > 0 and S.known(forms['chloro'])
        if not chloro and (hno3_molarity(c) < PD_MIN_HNO3_MOL_L or not S.known(forms['nitrate'])):
            continue
        dn = free * -math.expm1(-dt / PD_TAU_S)
        if chloro:
            dn = min(dn, hcl / 4.0, hno3 * 1.5)
            reac = {metal: dn, 'hydrochloric_acid': 4.0 * dn, 'nitric_acid': 2.0 / 3.0 * dn}
            prod = {forms['chloro']: dn, 'nitric_oxide': 2.0 / 3.0 * dn, 'water': 4.0 / 3.0 * dn}
        else:
            dn = min(dn, hno3 * 3.0 / 8.0)
            reac = {metal: dn, 'nitric_acid': 8.0 / 3.0 * dn}
            prod = {forms['nitrate']: dn, 'nitric_oxide': 2.0 / 3.0 * dn, 'water': 4.0 / 3.0 * dn}
        if dn <= 0:
            continue
        ok, tot = _balanced(reac, prod)
        if not ok:
            raise AssertionError('unbalanced metal dissolution %s %s' % (metal, tot))
        _apply(c, reac, prod)
        out[metal] = dn
        d['dissolved_mol'][metal] = d['dissolved_mol'].get(metal, 0.0) + dn
    return out


# ======================================================================== 2b. acid dissolution of insoluble solids (world templates)
ACIDS = ('nitric_acid', 'hydrochloric_acid', 'sulfuric_acid')
_SOLID_ACID = None


def solid_acid_templates():
    """World solution templates that dissolve one solid species in acid alone (reactants: that solid + acids [+ water]): the
    shared library's copper / iron / calcium carbonate / magnesium oxide / zinc ... + acid templates."""
    global _SOLID_ACID
    if _SOLID_ACID is None:
        out = []
        for t in S.templates().values():
            if (t.get('conditions') or {}).get('phase') not in ('liquid', 'aqueous'):
                continue
            r = t.get('reactants') or {}
            acids = [sid for sid in r if sid in ACIDS]
            others = [sid for sid in r if sid not in ACIDS and sid != 'water']
            lvl = int((t.get('rate') or {}).get('level', 0))
            if acids and len(others) == 1 and S.known(others[0]) and S.table()[others[0]].get('phase') == 'solid' and lvl in (2, 3) \
                    and not (t.get('rate') or {}).get('equilibrium_constant'):
                out.append((others[0], t))
        _SOLID_ACID = out
    return _SOLID_ACID


def _template_k(t, T_K):
    rate = t['rate']
    if int(rate['level']) == 2:
        return (1.0 / float(rate['time_constant_s'])) * float(rate.get('q10', 1.0)) ** ((T_K - float(rate['reference_temperature_K'])) / 10.0)
    if int(rate.get('order', 1)) != 1:
        return 0.0
    return float(rate['A']) * math.exp(-float(rate['Ea_J_mol']) / (R * T_K))


def solid_acid_step(c, dt, T_K):
    """Acid dissolution of the vessel's UNDISSOLVED insoluble solids by the world's own templates (module doc 2b): kinetics.py
    lets a solid reactant take part with its dissolved amount only (ledger.Container.phases), which leaves an insoluble mineral or
    metal untouched in acid; dissolving it is a reaction at its surface, so the digestion vessels run the template's own rate
    law (its level-2 time constant and q10, or level-3 A and Ea; window, catalyst as kinetics.py checks them) on the undissolved
    solid, first order in it, limited by the acid.  Returns {reaction_id: mol}."""
    d = record(c)
    out = {}
    if dt <= 0:
        return out
    _, solid, _ = c.phases()
    for sid, t in solid_acid_templates():
        n_s = solid.get(sid, 0.0) / S.molar_mass(sid)
        if n_s <= 0:
            continue
        cond = t.get('conditions') or {}
        lo, hi = (cond.get('temperature_K') or [0.0, 1e9])
        if not lo <= T_K <= hi:
            continue
        cat = cond.get('catalyst')
        if cat and c.mass(cat) <= 0:
            continue
        r = t['reactants']
        xi = n_s / float(r[sid]) * -math.expm1(-_template_k(t, T_K) * dt)
        for a, nu in r.items():
            if a != sid:
                xi = min(xi, _mol(c, a) / float(nu))
        if xi <= 0:
            continue
        _apply(c, {k: float(v) * xi for k, v in r.items()}, {k: float(v) * xi for k, v in t['products'].items()})
        out[t['reaction_id']] = xi
        d.setdefault('acid_dissolution_mol', {})[t['reaction_id']] = d.get('acid_dissolution_mol', {}).get(t['reaction_id'], 0.0) + xi
    return out


# ======================================================================== 3. UV / H2O2
_K_OH = None


def k_oh(sid):
    """(k_OH m3/(mol s), source) for a dissolved organic species: the 909 runtime library (NSRDS 59), else the stated default."""
    global _K_OH
    if _K_OH is None:
        import json
        p = S.REACTIONS_DIR / 'metrohm_909uv_digestion_library' / 'templates.json'
        try:
            _K_OH = {t['substance_id']: float(t['value']) for t in json.loads(p.read_text(encoding='utf-8'))['templates']}
        except (OSError, ValueError, KeyError):
            _K_OH = {}
    if sid in _K_OH:
        return _K_OH[sid], 'metrohm_909uv_digestion_library (NSRDS 59)'
    return K_OH_DEFAULT, 'assumption: library median'


def uv_step(c, exposure_mol_s_m3):
    """Mineralise the vessel's dissolved organics for an OH exposure increment (mol s/m3).  Returns {sid: mol mineralised}."""
    d = start(c, 'uv')
    out = {}
    if exposure_mol_s_m3 <= 0:
        return out
    liquid, _, _ = c.phases()
    want = []
    for sid in sorted(liquid):
        if sid == 'water' or not organic_like(sid):
            continue
        if not is_organic_matter(sid):
            if sid not in d['not_modelled']:
                d['not_modelled'].append(sid)
            continue
        k, src = k_oh(sid)
        n = liquid[sid] / S.molar_mass(sid)
        want.append((sid, n * -math.expm1(-k * exposure_mol_s_m3), max(0.0, electrons(comp(sid), 'HNO3')), src))
    # the organics compete for the oxidant: when the step's demand exceeds the H2O2 + O2 left, each gets the same share of its
    # demand (OH attacks every solute in proportion to k_OH c - already in dn), not the first in some order
    demand = sum(dn * e for _, dn, e, _ in want)
    supply = sum(_mol(c, o) * OXIDANT_E[o] for o in ('hydrogen_peroxide', 'oxygen'))
    share = min(1.0, supply / demand) if demand > 0 else 1.0
    for sid, dn, _, src in want:
        done, _, _ = _react(c, sid, dn * share, residue_frac=0.0, n_product='HNO3', oxidants=('hydrogen_peroxide', 'oxygen'))
        if done > 0:
            out[sid] = done
            d['destroyed_mol'][sid] = d['destroyed_mol'].get(sid, 0.0) + done
            d.setdefault('k_oh_source', {})[sid] = src
        if dn > 0 and done < dn * (1 - 1e-9):
            d['oxidant_exhausted'] = True
    return out


# ======================================================================== programmes (tests, the record)
def programme(steps, T0=298.15, dt=1.0):
    """[(T_C, ramp_s, hold_s), ...] -> temperatures (K) every dt (linear ramps from the previous step)."""
    out, T = [], T0
    for tc, ramp, hold in steps:
        Tt = tc + 273.15
        n = int(ramp / dt)
        out += [T + (Tt - T) * (i + 0.5) / n for i in range(n)]
        out += [Tt] * int(hold / dt)
        T = Tt
    return out

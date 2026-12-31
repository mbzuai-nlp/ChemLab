"""Substance properties for the material world: the shared table plus the properties the unit operations need.

* assets/reactions/substances.json (shared, 305 substances): molar mass, density, phase at 25 degC, boiling point (65 of them),
  GC fingerprint (``gc_7890b_fid`` carries the enthalpy of transfer to the stationary phase, about -dHvap);
* assets/reactions/material_properties.json (this layer's supplement, every value with its source): normal melting and boiling
  points, enthalpy of vaporization, water solubility against temperature, octanol-water logP, pKa.

Derived quantities use textbook relations, each named where it is used: Antoine (NIST parameters, inside their ranges), else
Clausius-Clapeyron, for the vapour pressure and the boiling point under vacuum, Trouton's rule (dHvap ~ 88 J/(mol K) x Tb) only when no enthalpy is known.  Nothing here edits the
shared tables.
"""
import json
import math
from functools import lru_cache

from .. import additions
from ..hosts import CHEMSIM_ROOT

R_J_MOL_K = 8.314462618
P_ATM_PA = 101325.0
TROUTON_J_MOL_K = 88.0
REACTIONS_DIR = CHEMSIM_ROOT / 'assets' / 'reactions'
SUBSTANCES_PATH = REACTIONS_DIR / 'substances.json'
SUPPLEMENT_PATH = REACTIONS_DIR / 'material_properties.json'
TEMPLATES_PATH = REACTIONS_DIR / 'reaction_templates.json'
WORLD_PATCHES_PATH = REACTIONS_DIR / 'world_template_patches.json'


@lru_cache(maxsize=1)
def table():
    return additions.merged(json.loads(SUBSTANCES_PATH.read_text(encoding='utf-8'))['substances'], 'substances', 'substance')


@lru_cache(maxsize=1)
def supplement():
    if not SUPPLEMENT_PATH.exists():
        return {}
    return additions.merged(json.loads(SUPPLEMENT_PATH.read_text(encoding='utf-8')).get('substances') or {}, 'properties', 'properties of')


@lru_cache(maxsize=1)
def shared_templates():
    """{reaction_id: template} of the shared reaction library as Matterix reads it (each template gets its ``reaction_id``)."""
    d = json.loads(TEMPLATES_PATH.read_text(encoding='utf-8'))['reactions']
    return {rid: dict(t, reaction_id=rid) for rid, t in d.items()}


def _apply(t, sets):
    import copy
    t = copy.deepcopy(t)
    for key, val in sets.items():
        head, _, tail = key.partition('.')
        if tail:
            t.setdefault(head, {})[tail] = copy.deepcopy(val)
        else:
            t[head] = copy.deepcopy(val)
    return t


@lru_cache(maxsize=1)
def templates():
    """{reaction_id: template} the world's kinetics uses: the shared library with the world-side, cited patch layer
    (assets/reactions/world_template_patches.json physics: equilibrium constants instead of max_conversion, corrected
    temperature windows and rates, selectivities, new templates) applied on top; the shared file stays as Matterix reads it."""
    out = dict(shared_templates())
    if WORLD_PATCHES_PATH.exists():
        doc = json.loads(WORLD_PATCHES_PATH.read_text(encoding='utf-8'))
        for rid, p in (doc.get('patches') or {}).items():
            if rid in out:
                out[rid] = dict(_apply(out[rid], p.get('set') or {}), reaction_id=rid, world_patched=True)
        for rid, a in (doc.get('add') or {}).items():
            base = out.get(a.get('like')) or {}
            out[rid] = dict(_apply(base, a.get('set') or {}), reaction_id=rid, world_patched=True)
    # per-group patch files world_template_patches_<group>.json, same format, applied
    # in name order after the main patch file
    for extra in sorted(WORLD_PATCHES_PATH.parent.glob('world_template_patches_*.json')):
        doc = json.loads(extra.read_text(encoding='utf-8'))
        for rid, p in (doc.get('patches') or {}).items():
            if rid in out:
                out[rid] = dict(_apply(out[rid], p.get('set') or {}), reaction_id=rid, world_patched=True)
        for rid, a in (doc.get('add') or {}).items():
            base = out.get(a.get('like')) or {}
            out[rid] = dict(_apply(base, a.get('set') or {}), reaction_id=rid, world_patched=True)
    return additions.merged(out, 'reactions', 'reaction', lambda rid, t: dict(t, reaction_id=rid))


def known(sid):
    return sid in table()


def _value(rec, key):
    """A supplement field is either a bare value or {"value": v, "source": ...}."""
    v = rec.get(key)
    return v.get('value') if isinstance(v, dict) else v


@lru_cache(maxsize=None)
def props(sid):
    """The merged record of one substance: the shared table's fields, then the supplement's values (bare, sources dropped).
    Cached (the tables do not change while a lab runs): callers must not modify the returned dict."""
    if sid not in table():
        raise KeyError('substance %r is not in substances.json' % sid)
    out = dict(table()[sid])
    for k in (supplement().get(sid) or {}):
        out[k] = _value(supplement()[sid], k)
    return out


# dispersions and macromolecular mixtures in the table have no molar mass (latex
# standards, formazin, protein ladders, buffer concentrates, Celite).  Convention: 1000 kg/mol - a particle or macromolecule has no
# measurable mole-fraction effect (Raoult lowering, evaporation, partition); before this they crashed every open container.
MACRO_MOLAR_MASS_KG_MOL = 1000.0


@lru_cache(maxsize=None)
def molar_mass(sid):
    v = table()[sid].get('molar_mass_kg_mol')
    return MACRO_MOLAR_MASS_KG_MOL if v in (None, '') else float(v)


@lru_cache(maxsize=None)
def density(sid):
    rho = props(sid).get('density_kg_m3')          # t1prop R5): the world-side supplement wins (props merges it)
    return float(rho) if rho else None


@lru_cache(maxsize=None)
def boiling_point(sid):
    """Normal boiling point (K) or None: supplement first, then the shared table."""
    p = props(sid)
    v = p.get('boiling_point_K')
    return float(v) if isinstance(v, (int, float)) else None


@lru_cache(maxsize=None)
def melting_point(sid):
    v = props(sid).get('melting_point_K')
    return float(v) if isinstance(v, (int, float)) else None


@lru_cache(maxsize=None)
@lru_cache(maxsize=1)
def _gc_library_dhvap():
    """{substance id: NIST enthalpy of vaporization (J/mol)} from the shared spectral library (gc_retention.json)."""
    p = CHEMSIM_ROOT / 'assets' / 'reactions' / 'spectral_library' / 'gc_retention.json'
    try:
        comp = json.loads(p.read_text(encoding='utf-8')).get('compounds') or {}
    except (OSError, ValueError):
        return {}
    return {k: float(v['delta_vap_H_J_mol']) for k, v in comp.items()
            if isinstance(v, dict) and isinstance(v.get('delta_vap_H_J_mol'), (int, float)) and v['delta_vap_H_J_mol'] > 0}


@lru_cache(maxsize=None)
def dhvap(sid):
    """Enthalpy of vaporization (J/mol): the supplement's value (near the boiling point); else the NIST value the spectral
    library carries (delta_vap_H_J_mol, mostly at 373 K); else Trouton's rule from the boiling point; None when nothing is known.
    Not the GC fingerprint's enthalpy: since the 10-26 library correction that is a sorption enthalpy (alkane-series rule)."""
    p = props(sid)
    v = p.get('dhvap_J_mol')
    if isinstance(v, (int, float)) and v > 0:
        return float(v)
    v = _gc_library_dhvap().get(sid)
    if v:
        return v
    tb = boiling_point(sid)
    return TROUTON_J_MOL_K * tb if tb else None


@lru_cache(maxsize=None)
def antoine_sets(sid):
    """The supplement's Antoine parameter sets (NIST WebBook form: log10(p/bar) = A - B/(T + C), T in K), each with its
    validity range; [] when none."""
    v = props(sid).get('antoine')
    sets = v if isinstance(v, list) else [v] if isinstance(v, dict) else []
    return tuple(x for x in sets if isinstance(x, dict) and all(isinstance(x.get(k), (int, float)) for k in ('A', 'B', 'C', 'T_min_K', 'T_max_K')))


def _antoine_for_T(sid, T_K):
    for x in antoine_sets(sid):
        if x['T_min_K'] <= T_K <= x['T_max_K']:
            return x
    return None


def _antoine_p(a, T_K):
    return 1e5 * 10 ** (a['A'] - a['B'] / (T_K + a['C']))


def vapor_pressure(sid, T_K):
    """Vapour pressure (Pa): Antoine (NIST parameters) inside a parameter set's temperature range; outside every range,
    Clausius-Clapeyron from the nearest range edge with the enthalpy the Antoine fit implies there
    (dHvap = R T^2 ln10 B / (T + C)^2), which extrapolates far better than the boiling-point anchor; with no Antoine set,
    Clausius-Clapeyron from the normal boiling point, p = p_atm exp(-dHvap/R (1/T - 1/Tb)).  Below the Antoine range, a measured
    room-temperature point (``vapor_pressure_ref``) takes over: ln p linear in 1/T between it and the range edge.  None when
    unknown."""
    a = _antoine_for_T(sid, T_K)
    if a is not None:
        return _antoine_p(a, T_K)
    sets = antoine_sets(sid)
    if sets:
        edge, a = min(((min(max(T_K, x['T_min_K']), x['T_max_K']), x) for x in sets), key=lambda ex: abs(ex[0] - T_K))
        ref = vapor_pressure_ref(sid)
        if ref is not None and T_K < edge and ref[0] < edge:        # a measured point below the range: ln p linear in 1/T
            pe = _antoine_p(a, edge)
            slope = (math.log(ref[1]) - math.log(pe)) / (1.0 / ref[0] - 1.0 / edge)
            return pe * math.exp(slope * (1.0 / T_K - 1.0 / edge))
        h = R_J_MOL_K * edge * edge * math.log(10.0) * a['B'] / (edge + a['C']) ** 2
        return _antoine_p(a, edge) * math.exp(-h / R_J_MOL_K * (1.0 / T_K - 1.0 / edge))
    tb = boiling_point(sid)
    ref = vapor_pressure_ref(sid)
    if tb and ref is not None and ref[0] < tb:                    # two measured points: ln p linear in 1/T through both
        slope = (math.log(ref[1]) - math.log(P_ATM_PA)) / (1.0 / ref[0] - 1.0 / tb)
        return P_ATM_PA * math.exp(slope * (1.0 / T_K - 1.0 / tb))
    h = dhvap(sid)
    if not tb or not h:
        return None
    return P_ATM_PA * math.exp(-h / R_J_MOL_K * (1.0 / T_K - 1.0 / tb))


@lru_cache(maxsize=None)
def vapor_pressure_ref(sid):
    """(T_K, Pa) of the supplement's measured room-temperature vapour pressure, or None."""
    v = props(sid).get('vapor_pressure_ref')
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v) and v[1] > 0:
        return float(v[0]), float(v[1])
    return None


def boiling_point_at(sid, P_Pa):
    """Boiling point (K) at pressure P: the temperature where vapor_pressure(sid, T) = P (bisection on ln p, 50-1500 K), so it
    agrees with vapor_pressure everywhere - inside the Antoine ranges, beyond them (the edge-enthalpy extrapolation), below them
    (the measured room-temperature point) and with no Antoine set (two-point or boiling-point Clausius-Clapeyron).  None when
    the vapour pressure is unknown or P lies outside what 50-1500 K gives (it used to invert Antoine inside the range
    and fall back to the boiling-point Clausius-Clapeyron outside it, disagreeing with vapor_pressure by up to 7 K, fidelity_world
    item 9)."""
    if P_Pa <= 0 or vapor_pressure(sid, 300.0) is None:
        return None
    lo, hi = 50.0, 1500.0
    lp = math.log(P_Pa)
    try:
        if math.log(vapor_pressure(sid, lo)) > lp or math.log(vapor_pressure(sid, hi)) < lp:
            return None
    except (ValueError, OverflowError):
        return None
    for _ in range(60):                       # 1450 K / 2^60: exact to float precision
        mid = 0.5 * (lo + hi)
        if math.log(max(vapor_pressure(sid, mid), 1e-300)) < lp:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def phase_at(sid, T_K):
    """'solid' | 'liquid' | 'gas' at temperature T (1 atm): from the melting and boiling points where known, else the table's
    phase at 25 degC ('aqueous' and other labels count as liquid)."""
    tm, tb = melting_point(sid), boiling_point(sid)
    base = table()[sid].get('phase')
    if base == 'gas' and tb is None:
        return 'gas'
    if tb is not None and T_K >= tb:
        return 'gas'
    if tm is not None:
        return 'solid' if T_K < tm else 'liquid'
    if base == 'solid':
        return 'solid'
    if tb is not None or base in ('liquid', 'aqueous', 'solution'):
        return 'liquid'
    return base or 'liquid'


PERMANENT_GAS_BELOW_K = 273.15


def ledger_phase(sid, T_K):
    """The phase a container's ledger files a substance under: 'gas' only for gases (table phase gas, or a normal boiling point
    below 0 degC), which leave an open container at once; a volatile liquid stays 'liquid' even above its boiling point - it
    leaves by evaporation, at a rate (world.unitops), as a liquid in a mixture does; a solid is 'liquid' at or above its
    melting point when that is known."""
    base = props(sid).get('phase')                  # t1prop R5): supplement first (e.g. NH4Cl filed solid)
    tb = boiling_point(sid)
    if base == 'gas' or (tb is not None and tb < PERMANENT_GAS_BELOW_K):
        return 'gas'
    if base == 'solid':
        tm = melting_point(sid)
        return 'liquid' if (tm is not None and T_K >= tm) else 'solid'
    return 'liquid'


def water_solubility(sid, T_K):
    """Solubility in water (kg solute per kg water) at T from the supplement's table: ln s linear in 1/T between points (the
    van 't Hoff form of an ideal solubility curve, which a straight line between two far-apart points overestimates in the
    middle), clamped at the table's ends; None when no table is known."""
    tab = props(sid).get('water_solubility_kg_per_kg')
    if not isinstance(tab, list) or not tab:
        return None
    pts = sorted((float(t), float(s)) for t, s in tab)
    if T_K <= pts[0][0]:
        return pts[0][1]
    for (t0, s0), (t1, s1) in zip(pts, pts[1:]):
        if T_K <= t1:
            if s0 <= 0 or s1 <= 0:
                return s0 + (s1 - s0) * (T_K - t0) / (t1 - t0)
            f = (1.0 / T_K - 1.0 / t0) / (1.0 / t1 - 1.0 / t0)
            return math.exp(math.log(s0) + f * (math.log(s1) - math.log(s0)))
    return pts[-1][1]


@lru_cache(maxsize=None)
def _organic_points(sid, solvent):
    tab = props(sid).get('organic_solubility_kg_per_kg')
    pts = tab.get(solvent) if isinstance(tab, dict) else None
    if isinstance(pts, dict):
        pts = pts.get('value')
    if not isinstance(pts, list) or not pts:
        return None
    return tuple(sorted((float(t), float(v)) for t, v in pts))


@lru_cache(maxsize=None)
def has_organic_solubility(sid):
    tab = props(sid).get('organic_solubility_kg_per_kg')
    return isinstance(tab, dict) and bool(tab)


def organic_solubility(sid, solvent, T_K):
    """Solubility (kg solute per kg solvent) of solid ``sid`` in the organic liquid ``solvent`` at T from the supplement's
    ``organic_solubility_kg_per_kg`` {solvent: [[T_K, s], ...]}: two or more points - ln s linear in 1/T between them (as
    water_solubility), clamped at the ends; one point - extended with the ideal-solution slope d ln s / d(1/T) = -dHfus/R
    (Schroeder-van Laar; the solute's ``dhfus_J_mol``) when its enthalpy of fusion is known, else that point at every T.  None
    when no value for this pair is cited."""
    pts = _organic_points(sid, solvent)
    if not pts:
        return None
    if len(pts) == 1:
        t0, s0 = pts[0]
        h = props(sid).get('dhfus_J_mol')
        if isinstance(h, (int, float)) and h > 0 and s0 > 0:
            return s0 * math.exp(-float(h) / R_J_MOL_K * (1.0 / T_K - 1.0 / t0))
        return s0
    if T_K <= pts[0][0]:
        return pts[0][1]
    for (t0, s0), (t1, s1) in zip(pts, pts[1:]):
        if T_K <= t1:
            if s0 <= 0 or s1 <= 0:
                return s0 + (s1 - s0) * (T_K - t0) / (t1 - t0)
            f = (1.0 / T_K - 1.0 / t0) / (1.0 / t1 - 1.0 / t0)
            return math.exp(math.log(s0) + f * (math.log(s1) - math.log(s0)))
    return pts[-1][1]


@lru_cache(maxsize=None)
def logp(sid):
    v = props(sid).get('logP')
    return float(v) if isinstance(v, (int, float)) else None


@lru_cache(maxsize=None)
def acid_base(sid):
    """('acid' | 'base' | None, pKa or pKaH) from the supplement."""
    p = props(sid)
    kind = p.get('acid_base')
    pk = p.get('pKa')
    return (kind if kind in ('acid', 'base') else None), (float(pk) if isinstance(pk, (int, float)) else None)


def is_water(sid):
    return sid == 'water'


# ---------------------------------------------------------------- freezing (used by unitops.freeze_thaw when the
# world's freezing switch is on)
WATER_DHFUS_J_MOL = 6010.0     # enthalpy of fusion of ice at 273.15 K, 6.01 kJ/mol (NIST Chemistry WebBook, Water, phase-change data;
                               # the same value as workup.LATENT_FUSION_J_KG = 333.6 kJ/kg the ice bath melts with)
WALDEN_DSFUS_J_MOL_K = 56.5    # Walden's rule: entropy of fusion of small rigid organic molecules ~ 56.5 J/(mol K) (13.5 cal/(mol K);
                               # P. Walden, Z. Elektrochem. 14, 713 (1908); Yalkowsky & Banerjee, Aqueous Solubility (1992) ch. 4) - a
                               # stated estimate for a liquid whose enthalpy of fusion is not cited (no liquid in the supplement has one)


@lru_cache(maxsize=None)
def freezing_point(sid):
    """Normal freezing point (K) of a substance that is a liquid at room temperature (shared table phase 'liquid') with a cited melting
    point (supplement ``melting_point_K``), else None (it never freezes in the world: no cited value)."""
    if table()[sid].get('phase') != 'liquid':
        return None
    return melting_point(sid)


@lru_cache(maxsize=None)
def dhfus(sid):
    """Enthalpy of fusion (J/mol) for the freezing model: water NIST (WATER_DHFUS_J_MOL); a cited supplement ``dhfus_J_mol``; else
    Walden's rule x the melting point (stated estimate); None without a melting point."""
    if is_water(sid):
        return WATER_DHFUS_J_MOL
    v = props(sid).get('dhfus_J_mol')
    if isinstance(v, (int, float)) and v > 0:
        return float(v)
    tm = melting_point(sid)
    return WALDEN_DSFUS_J_MOL_K * tm if tm else None


def ice_vapor_pressure(T_K):
    """Vapour pressure (Pa) of hexagonal ice, Murphy & Koop (2005), Q. J. R. Meteorol. Soc. 131, 1539, Eq. 7 (T > 110 K):
    ln p = 9.550426 - 5723.265/T + 3.53068 ln T - 0.00728332 T (the Lyovapor runtime's template module uses the same equation)."""
    T = max(float(T_K), 110.0)
    return math.exp(9.550426 - 5723.265 / T + 3.53068 * math.log(T) - 0.00728332 * T)


def ice_dhsub(T_K):
    """Enthalpy of sublimation of ice (J/mol), Murphy & Koop (2005) Eq. 5: 46782.5 + 35.8925 T - 0.07414 T^2 + 541.5 exp(-(T/123.75)^2)
    (51.06 kJ/mol at 273 K)."""
    T = float(T_K)
    return 46782.5 + 35.8925 * T - 0.07414 * T * T + 541.5 * math.exp(-(T / 123.75) ** 2)


FORMULATION_LIBRARY_PATH = REACTIONS_DIR / 'buchi_lyovapor_l250_formulation_library' / 'templates.json'


@lru_cache(maxsize=1)
def _formulation_records():
    try:
        return json.loads(FORMULATION_LIBRARY_PATH.read_text(encoding='utf-8')).get('templates') or []
    except (OSError, ValueError):
        return []


@lru_cache(maxsize=None)
def freeze_critical(sid):
    """(critical temperature K, basis 'tc' | 'tg_prime' | 'te') of a world substance in a frozen aqueous product, from the Lyovapor
    formulation library (assets/reactions/buchi_lyovapor_l250_formulation_library: measured literature Tg', Tc, Te with sources; the
    record whose shared id is this substance); (None, None) when it has none."""
    for rec in _formulation_records():
        if (rec.get('shared_ids') or {}).get('substances') == sid and isinstance(rec.get('critical_temperature_k'), (int, float)):
            return float(rec['critical_temperature_k']), rec.get('critical_basis')
    return None, None


def eutectic_temperature(sid):
    """Eutectic temperature (K) of a solute that crystallizes from a freezing aqueous solution (formulation library basis 'te', e.g.
    glycine 269.65 K, sodium chloride 252.0 K), else None (amorphous solutes such as sucrose stay in the freeze concentrate)."""
    t, basis = freeze_critical(sid)
    return t if basis == 'te' else None

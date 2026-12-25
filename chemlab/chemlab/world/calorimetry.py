"""Reaction heat in the material world: the models the calorimetry bridges (world/bridges_heat.py) and the
calorimetry tasks (labtasks/l4_heat.py) share.

``kinetics.py`` books the heat of the world's reactions (``VesselKinetics.heat_J``) but does not feed it into the temperature: the
instrument under the vessel owns the temperature.  In the four calorimeters the instrument does: the bridges hand the runtimes the
world's truth (what is in the vessel, its reactions, their enthalpies and rates) and the runtime's thermal model makes the reading.

* enthalpy of reaction: the world template's ``enthalpy_J_per_mol`` (assets/reactions/reaction_templates.json: dH_r = sum nu dfH
  from NIST Chemistry WebBook standard enthalpies of formation, cited in each template's sources), J per mol of extent, negative =
  exothermic;
* heat release rate of a slow process (``heat_release_w``): q = sum_r (-dH_r) r_r(T) over the world templates whose reactants are
  present, with the rate laws of kinetics.py (level 2: n_lim / tau q10^((T - T_ref)/10); level 3 order 1: A exp(-Ea/RT) n_lim;
  level 3 order 2: k c1 c2 V over the liquid volume) - the isothermal microcalorimeter's signal;
* heat capacities: liquid Cp at 298.15 K from the RC1mx reaction-mass library (assets/expansion_batch04/t1_thermal/mt_rc1mxhfcal/
  reaction_mass_library.json: NIST WebBook condensed-phase Cp, Mask=2, one cited entry or the median per substance), else the
  world's work-up values (workup._cp: water NIST, other liquids and solids stated assumptions);
* adiabatic quantities: dT_ad = Q / C, the thermal inertia phi = 1 + m_v c_v / (m_s c_s) (NETZSCH MMC 274 Nexus brochure p.6:
  'Phi = 1 + m_v c_p,v / (m_s c_p,s)'), MTSR = T_p + X_acc dT_ad and the time to maximum rate under adiabatic conditions
  TMR_ad = c_p R T^2 / (q' E_a) = R T^2 / (E_a dT/dt) (zero-order approximation: Townsend & Tou, Thermochim. Acta 37 (1980) 1-30;
  the MTSR and TMR_ad definitions as in Stoessel, Thermal Safety of Chemical Processes, Wiley-VCH 2008);
* the accumulation of a first-order semi-batch reaction dosed at a constant rate over t_d (the partner in excess, isothermal):
  X_acc(t_d) = (1 - exp(-k t_d)) / (k t_d) of the total dose unreacted at the end of the dosing, where it is largest - derived
  here from dn/dt = F - k n, n(0) = 0, F = n_dose / t_d (no further source);
* priors the runtimes take from their trusted host, here from the world: the ARC's heat of decomposition (J/kg) and gas yield
  (mol gaseous product per mol), the RC1's host-supplied Arrhenius kinetics (``rc1_kinetics``), the stopped-flow's
  pseudo-first-order rate constant k' = k2(T) [B] (``pseudo_first_order_k``).

Every number is the template's or cited here; the module holds no state.
"""
import json
import math
from functools import lru_cache

from . import substances as S

R_J_MOL_K = 8.314462618
T_REF_K = 298.15
RC1_LIBRARY = S.CHEMSIM_ROOT / 'assets/expansion_batch04/t1_thermal/mt_rc1mxhfcal/reaction_mass_library.json'


# ======================================================================== heat capacities
@lru_cache(maxsize=1)
def _rc1_cp():
    """{sid: (cp J/(kg K), source text)} of the RC1mx reaction-mass library (NIST liquid Cp near 298.15 K)."""
    out = {}
    try:
        doc = json.loads(RC1_LIBRARY.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return out
    for s in doc.get('substances') or []:
        cp = (s.get('cp_liquid') or {})
        v = cp.get('value_J_kg_K')
        if v:
            src = (cp.get('source') or {}).get('url') or 'NIST WebBook'
            out[s['id']] = (float(v), 'NIST WebBook liquid Cp %.1f J/(mol K) at %.2f K (%s; %s)' % (
                float(cp.get('value_J_mol_K') or 0.0), float(cp.get('temperature_K') or 298.15), cp.get('rule', ''), src))
    return out


def cp_liquid(sid):
    """(specific heat capacity J/(kg K), source) of substance sid as it is in a reaction mass near room temperature."""
    hit = _rc1_cp().get(sid)
    if hit is not None:
        return hit
    from . import workup as WU
    return WU._cp(sid, S.ledger_phase(sid, T_REF_K)), 'world/workup._cp (water NIST; other liquids / solids: stated assumptions)'


def heat_capacity_j_k(masses):
    """sum m_i cp_i (J/K) of {sid: kg}."""
    return sum(m * cp_liquid(sid)[0] for sid, m in masses.items() if m > 0)


def mixture_cp(masses):
    """Mass-weighted specific heat (J/(kg K)) of {sid: kg}; None for nothing."""
    tot = sum(m for m in masses.values() if m > 0)
    return heat_capacity_j_k(masses) / tot if tot > 0 else None


# ======================================================================== enthalpies and rates of the world templates
def template_enthalpy(t):
    """dH_r (J per mol of extent; negative = exothermic) of world template t, or None when the template has none."""
    v = t.get('enthalpy_J_per_mol')
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def rate_constant(t, T):
    """The template's rate constant at T: level 2 1/tau q10^((T - T_ref)/10) (1/s); level 3 A exp(-Ea/RT) (1/s for order 1,
    m3/(mol s) for order 2).  None for the driven levels (light, current)."""
    r = t['rate']
    level = int(r['level'])
    if level == 2:
        return (1.0 / float(r['time_constant_s'])) * float(r.get('q10', 1.0)) ** ((T - float(r['reference_temperature_K'])) / 10.0)
    if level == 3:
        return float(r['A']) * math.exp(-float(r['Ea_J_mol']) / (R_J_MOL_K * T))
    return None


def liquid_volume_m3(masses):
    v = 0.0
    for sid, m in masses.items():
        rho = S.density(sid)
        if rho and S.table()[sid].get('phase') != 'gas':
            v += m / rho
    return v


def reaction_rate_mol_s(t, masses, T, volume_m3=None):
    """Extent rate (mol/s) of world template t in {sid: kg} at T with the rate law of kinetics.py (level 2 and 3; 0 when a
    reactant or the catalyst is missing or T is outside the template's window)."""
    c = t['conditions']
    lo, hi = c.get('temperature_K', [0.0, float('inf')])
    if not (float(lo) <= T <= float(hi)):
        return 0.0
    if c.get('catalyst') and masses.get(c['catalyst'], 0.0) <= 0:
        return 0.0
    n = {sid: masses.get(sid, 0.0) / S.molar_mass(sid) for sid in t['reactants']}
    if any(v <= 0 for v in n.values()):
        return 0.0
    k = rate_constant(t, T)
    if k is None:
        return 0.0
    n_lim = min(n[sid] / float(nu) for sid, nu in t['reactants'].items())
    r = t['rate']
    if int(r['level']) == 2 or int(r.get('order', 1)) == 1:
        return k * n_lim
    V = volume_m3 if volume_m3 is not None else liquid_volume_m3(masses)
    if V <= 0:
        return 0.0
    sids = list(t['reactants'])
    c1 = n[sids[0]] / V
    c2 = n[sids[1]] / V if len(sids) > 1 else c1
    return k * c1 * c2 * V


def heat_release_w(masses, T, templates=None):
    """(q W, {reaction id: extent rate mol/s}) of the solution-phase world templates (or ``templates``) in {sid: kg} at T:
    q = sum (-dH_r) r - the heat flow an isothermal calorimeter sees from a slow process (positive = exothermic)."""
    if templates is None:
        from .kinetics import solution_templates
        templates = solution_templates()
    q, rates = 0.0, {}
    V = liquid_volume_m3(masses)
    for t in templates:
        if not all(masses.get(sid, 0.0) > 0 for sid in t['reactants']):
            continue
        dH = template_enthalpy(t)
        r = reaction_rate_mol_s(t, masses, T, V)
        if r > 0:
            rates[t['reaction_id']] = r
            if dH is not None:
                q += -dH * r
    return q, rates


def gas_mol_per_mol(t, T=T_REF_K):
    """Moles of products that are gases at T per mol of extent (the ARC runtime's gas yield prior)."""
    return sum(float(nu) for sid, nu in t['products'].items() if S.ledger_phase(sid, T) == 'gas')


# ======================================================================== adiabatic quantities
def adiabatic_rise_k(q_j, c_j_k):
    return q_j / c_j_k if c_j_k > 0 else None


def phi_factor(m_s, cp_s, m_v, cp_v):
    """Thermal inertia phi = 1 + m_v cp_v / (m_s cp_s) (NETZSCH MMC 274 Nexus brochure p.6)."""
    return 1.0 + (m_v * cp_v) / (m_s * cp_s)


def mtsr_k(T_process_k, x_acc, dT_ad_k):
    """Maximum temperature of the synthesis reaction (Stoessel 2008): T_p + X_acc dT_ad."""
    return T_process_k + x_acc * dT_ad_k


def tmr_ad_s(T_k, dTdt_k_s, Ea_j_mol):
    """Time to maximum rate under adiabatic conditions for a zero-order approximation (Townsend & Tou 1980):
    R T^2 / (Ea dT/dt)."""
    if dTdt_k_s <= 0 or Ea_j_mol <= 0:
        return None
    return R_J_MOL_K * T_k ** 2 / (Ea_j_mol * dTdt_k_s)


def first_order_accumulation(k_s, t_dose_s):
    """Unreacted fraction of the whole dose at the end of a constant-rate feed over t_dose_s for a first-order (excess partner)
    isothermal semi-batch reaction: (1 - exp(-k t_d)) / (k t_d) (module doc)."""
    z = k_s * t_dose_s
    if z <= 1e-12:
        return 1.0
    return -math.expm1(-z) / z


# ======================================================================== priors for the runtimes, from the world's truth
def rc1_kinetics(t, rc1_reaction):
    """The RC1mx runtime's reaction.configure item for world template t on the runtime library reaction ``rc1_reaction``
    ({'reactants': {...}}): rate = 10^log10_a exp(-Ea/RT) V prod c_i^order_i (c in mol/m3), the same law as kinetics.py level 3
    (order 1: k n_lim, i.e. order 1 in the limiting reactant and 0 in the partner; order 2: k c1 c2 V).  None when the template is
    not an Arrhenius (level 3) law."""
    r = t['rate']
    if int(r['level']) != 3:
        return None
    reac = list(rc1_reaction['reactants'])
    if int(r.get('order', 1)) == 1:
        lim = list(t['reactants'])[0]
        orders = [{'substance_id': s, 'order': 1.0 if s == lim else 0.0} for s in reac]
    else:
        first = list(t['reactants'])[:2]
        orders = [{'substance_id': s, 'order': 1.0 if s in first else 0.0} for s in reac]
    return {'reaction_id': None, 'log10_a': math.log10(float(r['A'])), 'activation_energy_j_mol': float(r['Ea_J_mol']),
            'orders': orders}


def pseudo_first_order_k(t, T, c_excess_mol_m3):
    """k' = k2(T) [B] (1/s) of a second-order world template with partner B in large excess (stopped-flow)."""
    k2 = rate_constant(t, T)
    return None if k2 is None else k2 * c_excess_mol_m3

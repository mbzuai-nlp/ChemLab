"""Two liquid phases in one container: liquid-liquid equilibrium, settling, the
acid/base rules an extraction needs.  Staged behind a world switch (``TWO_PHASE``, env CHEMLAB_TWO_PHASE=1, or the world spec
``two_phase``; default OFF): with it off the ledger keeps one homogeneous liquid as before.

The ledger stays the truth (mass per substance); the two phases are derived from it at the container's temperature:

* which species make an organic phase (``formers``): organic species that are liquids at T (substances.ledger_phase) and are not
  water-miscible.  Water-miscible (stated rule): water, inorganic species and alkali-metal salts (ledger.is_ionic), organics with
  octanol-water logP <= 0 (methanol, ethanol, acetone, acetic acid - the kinetics module's rule) and organics with neither a logP
  nor a water solubility (no evidence for a second phase: none is made up) unless they are pure hydrocarbons (C and H only:
  alkanes such as the GC standard n-dodecane, benzene - immiscible).
* is there a second phase (``two_phase``): from the cited mutual solubilities where the world has them -
  - the water dissolves the formers by the Raoult analogue for the solubility of a component of an organic mixture (C_i,aq =
    x_i S_i, S_i = its water solubility, material_properties; the kinetics module's citation: MIT OCW 1.34 lecture 5, Cline et
    al. 1991): an organic phase forms when sum_i m_i / (S_i W) > 1 (a former with logP > 0 and no cited S_i: insoluble);
  - the organic phase dissolves water up to WATER_IN_SOLVENT (cited per solvent; others 0, assumption: < 0.1 wt % for
    hydrocarbons, not cited): a little water in much ethyl acetate stays one phase;
  - co-solvent rule (assumption, no ternary data in the world): when the water-miscible organics (logP <= 0) outweigh the water
    the liquid is taken as one phase (water / ethanol / ethyl acetate and similar ternaries are homogeneous at the co-solvent-rich
    end).
* equilibrium split (``split``): the formers' aqueous share by the same Raoult analogue (x_i taken as the formers' overall mole
  fractions, the organic phase being mostly them), the water's organic share by WATER_IN_SOLVENT, every other species (dissolved
  solids, co-solvents, salts) by unitops.partition at the aqueous phase's charge-balance pH (bridges_fllex.aqueous_pH: the acids
  and bases of both phases count, as in the FLLEX contactor) - measured distribution ratios first, else logP x the neutral
  fraction; the ionized form stays in the water.  Partition equilibrium is taken as instant once the phases touch (stated
  simplification: real unshaken layers equilibrate over hours to days by diffusion; the world asks for mixing only to disperse
  them, see below).
* which phase is on top: the less dense (phase density = mass / sum of the species' volumes, as the ledger computes volumes).
* mixing and settling (``state``): stirring, a swirl / shake (robot swirl), or a pour into the container (robot MIX_AFTER_ADDING_S)
  disperses the phases ('dispersed': a transfer takes both phases in proportion, look shows one cloudy liquid); after the mixing
  ends the drops rise or sink and the layers come back after the settling time, Stokes rise of a drop of DROP_D_M through the
  liquid height (v = d^2 g |drho| / (18 mu), mu of water MU_WATER_PA_S) - 'settling' until then (still taken as dispersed), then
  'settled': a pour from the top takes the upper phase first, a pipette takes the layer its tip is in (default the upper),
  a separatory funnel drains the lower phase through its stopcock (robot drain).
* acids in a basic water (``extra_dissolution``): a carboxylic acid (substances.acid_base 'acid', pKa below H2CO3's 6.35)
  dissolves in the water as its salt as far as the water's base equivalents go (NaOH/KOH 1, Na2CO3/K2CO3 2, NaHCO3/KHCO3 1 per
  formula unit; strong acids (HCl, HNO3 1, H2SO4 2) and the other dissolved acids of pKa < 6.35 take theirs first), on top of
  its own water solubility; acidifying takes the base away again and the acid comes out (precipitates).  The ledger keeps the
  formal components (the acid, the base): no salt is booked, as in the FLLEX bridge.  Undissolved solids of the two-phase liquid
  dissolve in both phases (water: the water-solubility table x the aqueous water; organic: ledger.organic_capacity over the
  formers, else the shared assumed limit).
* carbon dioxide (``degas_co2``): an acid that meets a (bi)carbonate makes H2CO3* (closed-system speciation at the
  charge-balance pH, CRC carbonic acid pKa 6.35 / 10.33 as bridges_fllex); what exceeds its solubility under 1 atm of CO2
  (Henry constant 3.3e-4 mol/(m3 Pa), Sander, Atmos. Chem. Phys. 15, 4399 (2015) - the FLLEX module's constant) leaves the
  liquid as gas: booked as MHCO3 -> MOH + CO2 (M2CO3 + H2O -> 2 MOH + CO2 when no bicarbonate is left), which is the same
  formal-component bookkeeping (Na+ with the acid's anion == the acid + NaOH).  The gas leaves an open container at once
  (Container.vent); a stoppered one keeps it: the overpressure of a stoppered separatory funnel is the CO2 in its headspace plus,
  once shaken, the vapour pressure of its volatile liquid (Raoult) - ``overpressure_pa`` - vent it (robot vent) after every
  shake (Nichols, Organic Chemistry Lab Techniques, LibreTexts 4.6 'Step-by-Step Procedures For Extractions', single
  extraction steps 8-9: "Pressure may build up inside the separatory funnel when solutions are mixed", "periodically stopping
  to vent the system"; "With highly volatile solvents (like diethyl ether), a definite 'swoosh' can be heard upon venting").
"""
import math
import os
import re

from . import substances as S

SWITCH_ENV = 'CHEMLAB_TWO_PHASE'
TWO_PHASE = os.environ.get(SWITCH_ENV, '1') == '1'     # CHEMLAB_TWO_PHASE=0 turns it off

# water dissolved by the organic phase, kg water per kg solvent (cited; other solvents: 0, assumption)
WATER_IN_SOLVENT = {
    'ethyl_acetate': 0.033 / 0.967,   # 3.3 wt % water in ethyl acetate at 20 degC: Tilley Distribution, Ethyl Acetate 99 % product
                                      # data, "Solubility Water in (at 20 degC): 3.3 wt %" (tilleydistributionproducts.com, accessed
                                      # 2026-10-27); Aglayne TDS gives 3.4 %. Converted: 0.033 / (1 - 0.033) kg per kg solvent
}
CO2_SAT_MOL_L = 3.3e-4 * S.P_ATM_PA / 1000.0   # CO2 solubility under 1 atm CO2: Henry 3.3e-4 mol/(m3 Pa) (Sander 2015) -> 0.0334 mol/L
H2CO3_PKA = (6.35, 10.33)       # CRC Handbook (as bridges_fllex.H2CO3_PKA)
CARBONATES = {'sodium_bicarbonate': ('sodium_hydroxide', 1), 'potassium_bicarbonate': ('potassium_hydroxide', 1),
              'sodium_carbonate': ('sodium_hydroxide', 2), 'potassium_carbonate': ('potassium_hydroxide', 2)}
BASE_EQ = {'sodium_hydroxide': 1, 'potassium_hydroxide': 1, 'sodium_carbonate': 2, 'potassium_carbonate': 2,
           'sodium_bicarbonate': 1, 'potassium_bicarbonate': 1}
STRONG_ACID_EQ = {'hydrochloric_acid': 1, 'nitric_acid': 1, 'sulfuric_acid': 2}
SALT_PKA_MAX = 6.35             # a carboxylic acid this much stronger than H2CO3 takes a bicarbonate's base equivalent fully (stated)
DROP_D_M = 3.0e-4               # assumption: drop diameter of a hand-shaken dispersion that sets the settling time, chosen so that
                                # ethyl acetate / water in a 250 mL funnel (6 cm of liquid) settles in ~13 s - Nichols 4.6 step 10:
                                # "The interface between the layers should settle rather quickly, often within 10 seconds or so"
MU_WATER_PA_S = 1.0e-3          # viscosity of water at 20 degC, 1.002 mPa s (CRC Handbook, "Viscosity of water")
MIN_PHASE_KG = 1e-6             # numerical: a second phase smaller than 1 mg / 1 uL is not made (the dust a drain leaves)
MIN_PHASE_M3 = 1e-9
LAYER_EYE_SHARE = 0.02          # layer volumes by eye to the nearest 2 % of the nominal capacity (a few mL in a 250 mL funnel; assumption)
SETTLE_MIN_S = 10.0             # never faster than the cited "within 10 seconds or so"
SETTLE_MAX_S = 3600.0           # numerical guard (nearly equal densities)
G = 9.80665
R = S.R_J_MOL_K


def enabled(c):
    v = getattr(c, 'two_phase', None)
    return TWO_PHASE if v is None else bool(v)


def _is_organic(sid):
    """Organic and not an alkali-metal salt (ledger.is_organic and not ledger.is_ionic): what can sit in an organic phase."""
    from .ledger import is_ionic, is_organic
    return is_organic(sid) and not is_ionic(sid)


# Organics miscible with water in all proportions although their logP is above 0 (the logP rule below would split
# them).  tetrahydrofuran: "Miscible with water" (PubChem CID 8028, HSDB Solubility; logP 0.46 added to material_properties in
# made a wet THF lot two-phase and the KF syringe drew dry THF).
MISCIBLE_ALL_PROPORTIONS = frozenset({'tetrahydrofuran'})
# Organics documented as insoluble in water that the rules below would call miscible (no logP, no solubility, not C/H only).
# olive_oil (t1spec; model compound triolein): "Insoluble in water" (HSDB, PubChem CID 5497163).
IMMISCIBLE_DOCUMENTED = frozenset({'olive_oil'})


def water_miscible(sid):
    if sid == 'water' or not _is_organic(sid):
        return True
    if sid in MISCIBLE_ALL_PROPORTIONS:
        return True
    if sid in IMMISCIBLE_DOCUMENTED:
        return False
    if (S.table().get(sid) or {}).get('phase') == 'aqueous':   # an aqueous dispersion / solution species (latex
        return True                                            # standard, formazin, beads, buffer concentrate) is water-borne
    lp = S.logp(sid)
    if lp is not None:
        return lp <= 0.0
    if S.water_solubility(sid, 298.15) is not None:
        return False
    # no logP and no water solubility: a pure hydrocarbon (C and H only: alkanes, benzene, styrene ...) is immiscible (their water
    # solubilities are below ~2 g/L, benzene the highest; stated rule), anything else counts as miscible (no evidence for a phase)
    els = set(re.findall(r'[A-Z][a-z]?', (S.table().get(sid) or {}).get('formula') or ''))
    return els != {'C', 'H'}


def formers(liquid, T):
    """{sid: kg} of the organic liquids that can make a second phase (module doc)."""
    return {sid: kg for sid, kg in liquid.items() if kg > 0 and sid != 'water' and S.ledger_phase(sid, T) == 'liquid'
            and not water_miscible(sid)}


def two_phase(liquid, T):
    """Does the liquid {sid: kg} split into an organic and an aqueous phase (module doc)."""
    W = liquid.get('water', 0.0)
    if W <= 0:
        return False
    f = formers(liquid, T)
    if not f:
        return False
    cos = sum(kg for sid, kg in liquid.items() if sid != 'water' and kg > 0 and _is_organic(sid) and water_miscible(sid)
              and S.ledger_phase(sid, T) == 'liquid')
    if cos > W:
        return False
    load = 0.0
    for sid, kg in f.items():
        s = S.water_solubility(sid, T)
        if not s:
            return sum(kg * WATER_IN_SOLVENT.get(x, 0.0) for x, kg in f.items()) < W - MIN_PHASE_KG
        load += kg / (s * W)
    if load <= 1.0 + 1e-6:
        return False
    return sum(kg * WATER_IN_SOLVENT.get(sid, 0.0) for sid, kg in f.items()) < W - MIN_PHASE_KG


def _volume(pool):
    return sum(m / (S.density(s) or 1000.0) for s, m in pool.items())


def split(liquid, T):
    """Equilibrium split of a two-phase liquid {sid: kg}: {'org', 'aq' {sid: kg}, 'pH', 'V_org', 'V_aq', 'rho_org', 'rho_aq',
    'upper' 'org'|'aq'}; None when the liquid is one phase."""
    if not two_phase(liquid, T):
        return None
    from .bridges_fllex import aqueous_pH
    from .unitops import partition
    W = liquid['water']
    f = formers(liquid, T)
    n = {sid: kg / S.molar_mass(sid) for sid, kg in f.items()}
    ntot = sum(n.values())
    w_org = min(W, sum(kg * WATER_IN_SOLVENT.get(sid, 0.0) for sid, kg in f.items()))
    form_aq = {}
    for _ in range(3):                                    # the water left in the aqueous phase and the formers' share: fixed point
        w_aq = W - w_org
        form_aq = {}
        for sid, kg in f.items():
            s = S.water_solubility(sid, T)
            if s:
                form_aq[sid] = min(kg, n[sid] / ntot * s * w_aq)
        w_org = min(W, sum((kg - form_aq.get(sid, 0.0)) * WATER_IN_SOLVENT.get(sid, 0.0) for sid, kg in f.items()))
    org0 = {sid: kg - form_aq.get(sid, 0.0) for sid, kg in f.items()}
    aq0 = {sid: kg for sid, kg in liquid.items() if sid not in f}
    for sid, kg in form_aq.items():
        aq0[sid] = aq0.get(sid, 0.0) + kg
    v_aq = sum(m / (S.density(s) or 1000.0) for s, m in aq0.items() if s == 'water' or not _is_organic(s))
    pH = aqueous_pH((liquid,), v_aq if v_aq > 0 else _volume(aq0))
    org, aq = partition(org0, aq0, pH)
    for sid, kg in f.items():                             # the formers with a cited water solubility: the Raoult analogue
        if sid in form_aq:
            org[sid] = kg - form_aq[sid]
            aq[sid] = form_aq[sid]
            if org[sid] <= 0:
                org.pop(sid)
            if aq[sid] <= 0:
                aq.pop(sid)
    if w_org > 0:
        org['water'] = w_org
        aq['water'] = W - w_org
    V_org, V_aq = _volume(org), _volume(aq)
    if V_org < MIN_PHASE_M3 or V_aq < MIN_PHASE_M3:
        return None
    rho_org, rho_aq = sum(org.values()) / V_org, sum(aq.values()) / V_aq
    return {'org': org, 'aq': aq, 'pH': pH, 'V_org': V_org, 'V_aq': V_aq, 'rho_org': rho_org, 'rho_aq': rho_aq,
            'upper': 'org' if rho_org < rho_aq else 'aq'}


def layers(c):
    """The container's two phases {'upper', 'lower' {sid: kg}, 'upper_is' 'organic'|'aqueous', 'V_upper', 'V_lower', 'pH',
    'split'} or None (switch off, one phase).  Cached on the ledger state."""
    if not enabled(c):
        return None
    key = (tuple(sorted(c.masses.items())), round(c.temperature_K, 6), tuple(sorted(c.info.get('dissolved') or ())))
    cache = getattr(c, '_lle_cache', None)
    if cache is not None and cache[0] == key:
        return cache[1]
    liquid, _, _ = c.phases()
    sp = split(liquid, c.temperature_K) if liquid.get('water', 0.0) > 0 else None
    out = None
    if sp is not None:
        up, lo = ('org', 'aq') if sp['upper'] == 'org' else ('aq', 'org')
        out = {'upper': sp[up], 'lower': sp[lo], 'upper_is': 'organic' if up == 'org' else 'aqueous',
               'V_upper': sp['V_' + up], 'V_lower': sp['V_' + lo], 'pH': sp['pH'], 'split': sp}
    c._lle_cache = (key, out)
    return out


def settle_time_s(c, lay=None):
    """Seconds the dispersed phases of c need to settle (module doc)."""
    lay = lay or layers(c)
    if lay is None:
        return 0.0
    sp = lay['split']
    drho = abs(sp['rho_aq'] - sp['rho_org'])
    v = DROP_D_M ** 2 * G * max(drho, 1.0) / (18.0 * MU_WATER_PA_S)
    from .unitops import headspace_geometry
    try:
        zs, _, _ = headspace_geometry(c)
        h = max(zs - float((c.info.get('interior') or {}).get('floor_m') or 0.0), 0.005)
    except Exception:                                                       # noqa: BLE001 - a part without an interior
        h = 0.05
    return min(SETTLE_MAX_S, max(SETTLE_MIN_S, h / v))


def state(c, now=None):
    """'single' (one phase or switch off) | 'dispersed' | 'settling' | 'settled'."""
    lay = layers(c)
    if lay is None:
        return 'single'
    if now is None:
        clock = getattr(c, 'clock', None)
        now = clock() if clock else None
    if now is None:
        return 'settled'
    mu = c.info.get('mixed_until', -1.0)
    if (c.stirred and c.location.get('instrument')) or now < mu:
        return 'dispersed'
    if now < mu + settle_time_s(c, lay):
        return 'settling'
    return 'settled'


def take_layer(c, volume_m3, first):
    """Take up to volume_m3 of liquid from c, the ``first`` layer ('upper' | 'lower') first, then the other one; liquid held by
    a settled solid stays (ledger.CAKE_POROSITY, counted in the lower layer).  Returns {sid: kg} taken (every species of a layer in
    proportion)."""
    from .ledger import CAKE_POROSITY
    lay = layers(c)
    if lay is None:
        return c.take_liquid(volume_m3)
    _, solid, _ = c.phases()
    held = CAKE_POROSITY * sum(m / (S.density(s) or 1000.0) for s, m in solid.items())
    order = ('upper', 'lower') if first == 'upper' else ('lower', 'upper')
    vols = {'upper': lay['V_upper'], 'lower': max(0.0, lay['V_lower'] - held)}
    out = {}
    left = max(0.0, volume_m3)
    for k in order:
        if left <= 0:
            break
        v = vols[k]
        if v <= 0:
            continue
        f = min(left, v) / (lay['V_upper'] if k == 'upper' else lay['V_lower'])
        for sid, kg in lay[k].items():
            out[sid] = out.get(sid, 0.0) + kg * f
        left -= min(left, v)
    for sid in list(out):
        kg = min(out[sid], c.masses.get(sid, 0.0))
        if kg > 0:
            c.add(sid, -kg)
            out[sid] = kg
        else:
            del out[sid]
    return out


def by_eye(c, now=None):
    """What a person sees of a two-phase liquid (None when there is one phase): two layers and which is on top, volumes to the
    nearest 5 % of the nominal capacity (as ledger.by_eye) - never the composition."""
    lay = layers(c)
    if lay is None:
        return None
    st = state(c, now)
    step = max(1e-6, LAYER_EYE_SHARE * (c.capacity_m3 or 1e-4))

    def ml(v):
        r = round(v / step) * step
        return ('~%g mL' % round(r * 1e6, 1)) if r > 0 else 'a little'
    if st in ('dispersed', 'settling'):
        return 'cloudy liquid %s (two liquids mixed%s)' % (ml(lay['V_upper'] + lay['V_lower']),
                                                         ', separating' if st == 'settling' else '')
    return 'two liquid layers: upper %s, lower %s (sharp interface)' % (ml(lay['V_upper']), ml(lay['V_lower']))


# ------------------------------------------------------------------ acids in basic water, undissolved solids in two phases
def _base_left(liquid, skip=()):
    """mol of base equivalents of the liquid not taken by its strong acids and dissolved acids of pKa < SALT_PKA_MAX (those in
    ``skip`` - the undissolved acids being placed - not counted: their dissolved neutral part takes no base)."""
    eq = 0.0
    for sid, k in BASE_EQ.items():
        eq += k * liquid.get(sid, 0.0) / S.molar_mass(sid) if liquid.get(sid, 0.0) > 0 else 0.0
    if eq <= 0:
        return 0.0
    for sid, k in STRONG_ACID_EQ.items():
        if liquid.get(sid, 0.0) > 0:
            eq -= k * liquid[sid] / S.molar_mass(sid)
    for sid, kg in liquid.items():
        if kg <= 0 or sid in STRONG_ACID_EQ or sid in skip:
            continue
        kind, pk = S.acid_base(sid)
        if kind == 'acid' and pk is not None and pk < SALT_PKA_MAX:
            eq -= kg / S.molar_mass(sid)
    return max(0.0, eq)


def extra_dissolution(c, liquid, solid, T):
    """What the two-phase and acid/base rules dissolve on top of ledger.Container.phases' own rules (module doc).  liquid and
    solid as phases() made them; returns the new (liquid, solid)."""
    if not solid:
        return liquid, solid
    W = liquid.get('water', 0.0)
    if W <= 0:
        return liquid, solid
    pure = {sid: kg for sid, kg in liquid.items() if S.ledger_phase(sid, T) == 'liquid'}
    tot = sum(pure.values())
    watery = tot > 0 and pure.get('water', 0.0) > 0.5 * tot
    two = two_phase(pure, T)
    diss = c.info.get('dissolved') or ()
    liquid, solid = dict(liquid), dict(solid)
    if two:
        from .ledger import ORGANIC_SOLUBILITY_KG_PER_KG, organic_capacity
        f = formers(pure, T)
        for sid in list(solid):
            if sid in diss:
                continue
            if watery:                                       # phases() used the water: the organic phase takes its share too
                if not _is_organic(sid):
                    continue
                cap = organic_capacity(sid, list(f.items()), T)
                if cap is None:
                    cap = ORGANIC_SOLUBILITY_KG_PER_KG * sum(f.values())
                have = 0.0
            else:                                            # phases() used the organic liquid: the water takes its share too
                s = S.water_solubility(sid, T)
                if not s:
                    continue
                cap, have = s * W, 0.0
            _move(liquid, solid, sid, max(0.0, cap - have))
    base = _base_left(liquid, skip=set(solid))
    acids = sorted((S.acid_base(sid)[1], sid) for sid in solid if sid not in diss and S.acid_base(sid)[0] == 'acid'
                   and S.acid_base(sid)[1] is not None and S.acid_base(sid)[1] < SALT_PKA_MAX)
    for _, sid in acids:                                     # salt formation in the water, strongest acid first
        if base <= 0:
            break
        n = min(solid[sid] / S.molar_mass(sid), base)
        base -= n
        _move(liquid, solid, sid, n * S.molar_mass(sid))
    return liquid, solid


def _move(liquid, solid, sid, kg):
    kg = min(kg, solid.get(sid, 0.0))
    if kg <= 0:
        return
    liquid[sid] = liquid.get(sid, 0.0) + kg
    if solid[sid] - kg > 1e-15:
        solid[sid] -= kg
    else:
        del solid[sid]


# ------------------------------------------------------------------ carbon dioxide from (bi)carbonates
def degas_co2(c, max_iter=8):
    """Book the CO2 an acid drives out of the container's (bi)carbonates (module doc); returns mol booked."""
    if not enabled(c):
        return 0.0
    from .bridges_fllex import aqueous_pH
    total = 0.0
    for _ in range(max_iter):
        liquid, _, _ = c.phases()
        W = liquid.get('water', 0.0)
        carb = {sid: liquid.get(sid, 0.0) for sid in CARBONATES if liquid.get(sid, 0.0) > 0}
        if W <= 0 or not carb:
            break
        v = sum(m / (S.density(s) or 1000.0) for s, m in liquid.items() if s == 'water' or not _is_organic(s))
        v_l = max(v * 1e3, 1e-9)
        pH = aqueous_pH((liquid,), v)
        h = 10 ** -pH
        k1, k2 = 10 ** -H2CO3_PKA[0], 10 ** -H2CO3_PKA[1]
        n_c = sum(kg / S.molar_mass(sid) for sid, kg in carb.items())
        co2 = n_c / v_l * h * h / (h * h + k1 * h + k1 * k2)
        excess = (co2 - CO2_SAT_MOL_L) * v_l
        if excess <= max(1e-9, 1e-4 * n_c):
            break
        step = excess * 0.7                                  # damped: the pH rises as the CO2 goes
        for sid in sorted(carb, key=lambda s: CARBONATES[s][1]):     # bicarbonates first
            if step <= 0:
                break
            hyd, k = CARBONATES[sid]
            have = c.mass(sid) / S.molar_mass(sid)
            x = min(have, step)
            if x <= 0:
                continue
            c.add(sid, -x * S.molar_mass(sid))
            c.add(hyd, k * x * S.molar_mass(hyd))
            c.add('carbon_dioxide', x * S.molar_mass('carbon_dioxide'))
            if k == 2:                                       # M2CO3 + H2O -> 2 MOH + CO2
                c.add('water', -min(c.mass('water'), x * S.molar_mass('water')))
            diss = c.info.setdefault('dissolved', set())
            if S.ledger_phase(hyd, c.temperature_K) == 'solid':
                diss.add(hyd)
            step -= x
            total += x
    return total


def overpressure_pa(c):
    """Overpressure (Pa) in the headspace of a stoppered container: its CO2 (and other gas) by the ideal-gas law, plus the vapour
    of its volatile liquid (Raoult) once shaken and not vented since (module doc)."""
    if not (c.closure and c.cap == 'on'):
        return 0.0
    liquid, _, gas = c.phases()
    head = max((c.info.get('brim_capacity_m3') or (c.capacity_m3 or 0.0) * 1.15) - c.fill_m3(), 1e-6)
    p = sum(kg / S.molar_mass(sid) for sid, kg in gas.items()) * R * c.temperature_K / head
    if c.info.get('lle_vapour') == 'shaken':
        n = {sid: kg / S.molar_mass(sid) for sid, kg in liquid.items() if kg > 0}
        tot = sum(n.values())
        lay = layers(c)
        if lay is not None:                                  # each phase holds its own vapour pressure; the organic dominates
            org = lay['split']['org']
            n = {sid: kg / S.molar_mass(sid) for sid, kg in org.items() if kg > 0}
            tot = sum(n.values())
        if tot > 0:
            p += sum(x / tot * (S.vapor_pressure(sid, c.temperature_K) or 0.0) for sid, x in n.items() if sid != 'water')
    return p

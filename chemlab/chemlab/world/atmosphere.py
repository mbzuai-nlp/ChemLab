"""The gas an open container is exposed to, and what it takes up from it.

Where a container stands decides its atmosphere (``gas_at``): the lab air, or what an instrument holds around it - the box or
the antechamber of the glovebox (world/bridges_react.GloveboxBridge), the gas in a furnace tube (CarboliteTF1Bridge).  A bridge
says so by a method ``atmosphere(c, slot)`` returning {'p_pa', 'T_K', 'y': {sid: mole fraction}}; a container in the robot's
gripper is in the atmosphere of the place it was picked from (Robot._carry_rule keeps a container picked inside the glovebox
inside).

Lab air (``lab_air``): dry air O2 0.20946, N2 0.78084, Ar 0.00934, CO2 0.0004 by volume (CRC Handbook of Chemistry and Physics,
'Mean composition of dry air'; CO2 rounded to today's ~420 ppm, NOAA Global Monitoring Laboratory annual mean), with the room's
water vapour p_w = RH x p_sat,water(T) (the world's ambient_rh, unitops.AMBIENT_RH - an assumption stated there).

Water vapour uptake (``water_uptake``), the counterpart of the world's evaporation (unitops only lets water leave a liquid; when
the gas holds more water than the liquid's surface, water goes the other way):

* who takes water up: an open container (no cap, or cap off) whose liquid holds 5 % or more of a species the world's solution
  templates hydrolyse with water alone (``water_reactive``: e.g. acetic anhydride, aspirin), or is mainly a water-miscible solvent - octanol-water
  logP <= 0.5 (assumption: covers the fully miscible lab solvents methanol -0.77, ethanol -0.31, acetonitrile -0.34, acetone
  -0.24, 1,4-dioxane -0.27, THF 0.46, DMSO -1.35, DMF -1.01, and leaves out the partly miscible ethyl acetate 0.73, which holds
  ~3 % water, and the immiscible hydrocarbons and chlorinated solvents, which hold a few hundred ppm at most - their uptake is not
  modelled, stated); and a deliquescent salt above its deliquescence humidity (DELIQUESCENCE_RH, Greenspan 1977);
* the surface's own water pressure: Raoult, p_w,s = x_w p_sat,water(T) for a liquid (ideal: at the ppm-to-percent water
  contents that matter here x_w p_sat is a few Pa against ~1000 Pa in the room, so the activity coefficient of water in the
  solvent - acetonitrile's is several at infinite dilution - changes the flux by well under 1 %); DRH x p_sat for a salt surface;
* the conductance: the same route the world's evaporation uses for vapour leaving the container (unitops: the gas film at the
  mouth k_g A, in series with diffusion through the vessel's headspace from the surface to the mouth, D from Fuller for water in
  air), with the flux J = G (p_w,gas - p_w,s) / (R T) mol/s (the Stefan bulk-flow factor is ~1 at these mole fractions);
* the water joins the liquid (the ledger's 'water'); a salt's water dissolves it (the ledger's dissolution rules).

``step(world, dt)`` applies the uptake to every open container once per lab time step (de-duplicated by the lab clock).  Today the
glovebox bridge calls it from its post_step (so it runs in labs with the glovebox); see the progress file for the world hook that
would run it in every lab.
"""
import math

from . import substances as S
from . import unitops as U

_AIR = {'nitrogen': 0.78084, 'oxygen': 0.20946, 'argon': 0.00934, 'carbon_dioxide': 0.00042}        # module doc (CRC; NOAA for CO2)
AIR_DRY_Y = {k: v / sum(_AIR.values()) for k, v in _AIR.items()}                                      # normalised to 1 (as world/gas.py)
MISCIBLE_LOGP = 0.5            # assumption (module doc): liquids with logP <= 0.5 are fully water-miscible and take water up
DELIQUESCENCE_RH = {           # saturated-salt-solution humidities at 25 C, Greenspan, J. Res. Natl. Bur. Stand. 81A, 89 (1977), Table 2
    'lithium_chloride': 0.1130, 'potassium_carbonate': 0.4316, 'sodium_chloride': 0.7529, 'potassium_chloride': 0.8434,
    'magnesium_nitrate': 0.5289, 'potassium_nitrate': 0.9358,
}
STEP_TOL_S = 1e-9


def water_psat(T_K):
    return S.vapor_pressure('water', T_K) or 0.0


def lab_air(world):
    """{'p_pa', 'T_K', 'y'} of the room air (module doc)."""
    T = world.ambient_K
    rh = getattr(world, 'ambient_rh', U.AMBIENT_RH)
    yw = rh * water_psat(T) / S.P_ATM_PA
    y = {sid: v * (1.0 - yw) for sid, v in AIR_DRY_Y.items()}
    y['water'] = yw
    return {'p_pa': S.P_ATM_PA, 'T_K': T, 'y': y, 'where': 'lab air'}


def gas_at(world, c):
    """The atmosphere container c is exposed to (module doc)."""
    loc = c.location or {}
    if loc.get('robot'):
        loc = loc.get('from') or {}
    while loc.get('on'):                                   # a funnel on a flask: the flask's place
        under = world.containers.get(loc['on'])
        loc = under.location if under is not None else {}
    b = world.bridges.get(loc.get('instrument')) if loc.get('instrument') else None
    f = getattr(b, 'atmosphere', None)
    if f is not None:
        g = f(c, loc.get('slot'))
        if g:
            return g
    return lab_air(world)


def is_open(c):
    return not (c.closure and c.cap == 'on')


_ABSORBER = {}
_WATER_REACTIVE = {}


def water_reactive():
    """Species a solution template of the world's library (shared + patch layers) hydrolyses with water as its only partner
    (e.g. acetic anhydride + water -> 2 acetic acid, Shatynski 1991 kinetics in the shared file): a liquid holding them consumes the
    water it takes up, so its surface keeps the free water's pressure.  Cached."""
    if 'v' not in _WATER_REACTIVE:
        out = set()
        from .kinetics import solution_templates
        for t in solution_templates():
            r = t.get('reactants') or {}
            if 'water' in r and len(r) == 2 and not (t.get('conditions') or {}).get('catalyst') \
                    and int((t.get('rate') or {}).get('level', 0)) not in (4, 5):        # not the light- / current-driven ones
                out |= {sid for sid in r if sid != 'water' and S.ledger_phase(sid, 298.15) == 'liquid'}   # a liquid reagent
        _WATER_REACTIVE['v'] = out
    return _WATER_REACTIVE['v']


def _absorber(sid):
    """Can this species make a surface take water up (a water-miscible liquid, water itself, a deliquescent salt, a liquid that
    hydrolyses)?  Cached."""
    v = _ABSORBER.get(sid)
    if v is None:
        lp = S.logp(sid) if S.known(sid) else None
        v = sid == 'water' or sid in DELIQUESCENCE_RH or (lp is not None and lp <= MISCIBLE_LOGP) or sid in water_reactive()
        _ABSORBER[sid] = v
    return v


def _miscible_liquid(liquid):
    """True when the liquid {sid: kg} is mainly (by mass) water-miscible solvent (module doc)."""
    tot = sum(liquid.values())
    if tot <= 0:
        return False
    good = 0.0
    for sid, kg in liquid.items():
        if sid == 'water':
            good += kg
            continue
        lp = S.logp(sid)
        if lp is not None and lp <= MISCIBLE_LOGP:
            good += kg
    return good > 0.5 * tot


def conductance_m3_s(c, p_pa, T_K):
    """m3/s of gas that carries water vapour between the room and the container's surface: the film at the mouth in series with
    the headspace column (the unitops evaporation route)."""
    k_eff = U.K_GAS_FILM_M_S * (S.P_ATM_PA / max(p_pa, 1.0)) ** U.FILM_PRESSURE_EXPONENT
    area = U.surface_area_m2(c)
    if area <= 0:
        return 0.0
    res = 0.0
    try:
        zs, top, pts = U.headspace_geometry(c)
        D = U.fuller_diffusivity('water', T_K, p_pa)
        res = sum((z1 - z0) / (D * 0.5 * (a0 + a1)) for (z0, a0), (z1, a1) in zip(pts, pts[1:]) if z1 > z0)
    except Exception:                                      # noqa: BLE001 - no interior geometry: the film alone
        res = 0.0
    return 1.0 / (1.0 / (k_eff * area) + res)


def water_uptake(c, gas, dt):
    """kg of water container c takes up from gas over dt (added to its ledger); 0 when it takes none (module doc)."""
    if dt <= 0 or not is_open(c) or not c.masses:
        return 0.0
    yw = (gas.get('y') or {}).get('water', 0.0)
    p = gas.get('p_pa', S.P_ATM_PA)
    if yw <= 0:
        return 0.0
    T = c.temperature_K
    pw_gas = yw * p
    liquid, solid, _ = c.phases()
    ps = water_psat(T)
    surface = None
    reactive = water_reactive()
    if liquid and (_miscible_liquid(liquid) or sum(kg for sid, kg in liquid.items() if sid in reactive) > 0.05 * sum(liquid.values())):
        n = {sid: kg / S.molar_mass(sid) for sid, kg in liquid.items()}
        tot = sum(n.values())
        surface = (n.get('water', 0.0) / tot) * ps if tot > 0 else 0.0
    elif not liquid and solid:
        drh = [DELIQUESCENCE_RH[sid] for sid in solid if sid in DELIQUESCENCE_RH]
        if drh:
            surface = min(drh) * ps
    if surface is None or pw_gas <= surface:
        return 0.0
    g = conductance_m3_s(c, p, T)
    mol = g * (pw_gas - surface) / (S.R_J_MOL_K * T) * dt
    kg = mol * S.molar_mass('water')
    if kg > 0:
        c.add('water', kg)
        rec = c.info.setdefault('water_from_gas_kg', {})
        rec[gas.get('where') or 'gas'] = rec.get(gas.get('where') or 'gas', 0.0) + kg
    return kg


def step(world, dt):
    """Water uptake of every open container over dt, once per lab time (several bridges may call it)."""
    now = world.backend.now()
    st = world.__dict__.setdefault('_atmosphere_step', {'t': None})
    if st['t'] is not None and abs(st['t'] - now) < STEP_TOL_S:
        return {}
    st['t'] = now
    out = {}
    for c in list(world.containers.values()):
        if not c.masses or not is_open(c) or not any(_absorber(sid) for sid in c.masses):
            continue
        kg = water_uptake(c, gas_at(world, c), dt)
        if kg > 0:
            out[c.id] = kg
    if out:
        tot = world.__dict__.setdefault('water_from_air_kg', {})
        for cid, kg in out.items():
            tot[cid] = tot.get(cid, 0.0) + kg
    return out

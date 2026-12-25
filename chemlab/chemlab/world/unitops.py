"""Unit operations on a container's ledger: evaporation (open, reflux, closed, under vacuum), cooling towards its surroundings,
and liquid-liquid partition.  Each model is a textbook relation with its parameters named; the values that are assumptions
are module constants with the reason next to them.

Evaporation (``evaporate``), per liquid species i with a known vapour pressure (substances.vapor_pressure):

* below the mixture's bubble point (sum x_i p_i* < p_env, Raoult): mass transfer from the liquid surface to the room.  Model
  'headspace' (the default since the round-4 physics round): the vapour diffuses up the vessel from the liquid surface to its
  mouth (Stefan diffusion through the vessel's own profile, D from Fuller, with the bulk-flow factor -ln(1 - y)/y), in series
  with the gas film outside the mouth (k_g A); water evaporates against the room's humidity (AMBIENT_RH); the latent heat comes
  out of the liquid (evaporative cooling).  Model 'film': the gas film at the opening alone, J_i = k_g A x_i p_i* M_i /
  (R T).  The film coefficient falls with pressure as k_g ~ p^-1/2 (FILM_PRESSURE_EXPONENT: derived below), so evaporation
  under vacuum below the bubble point is faster than at 1 atm;
* at the bubble point the liquid boils: its temperature stays at the bubble point and the heat the instrument supplies
  above it, q = UA (T_source - T_bubble), boils off q / dHvap_mix, split by the vapour composition y_i = x_i p_i* / p_env.  When
  that heat-limited rate is smaller than the surface rate at the bubble point (q -> 0: the bubble point has risen to the source
  temperature, e.g. the last solvent in a high boiler on a rotavap) the surface model takes over, so the volatile part keeps
  leaving at the mass-transfer rate instead of stopping (l5mb finding);
* a reflux condenser returns the vapour (no loss, the temperature still stops at the bubble point); a capped container loses
  nothing (an overheated closed vessel is reported as a safety event by the world, not modelled as pressure).
* solids sublime (``SUBLIMATION``): a solid with a measured sublimation pressure (supplement ``sublimation_pressure_ref`` and
  ``dhsub_J_mol``) leaves an open container by the same surface route, p_sub(T) by Clausius-Clapeyron from the measured point.

Partition (``partition``) between an organic and an aqueous liquid: a measured distribution ratio for the solute between the
organic phase's main solvent and water (supplement ``distribution_ratio_w``, mass-fraction ratio w_org / w_aq) when one is cited,
else the neutral form distributes by the octanol-water ratio K = 10^logP (a proxy for the organic solvent, stated); an acid's
ionized fraction 1/(1 + 10^(pKa - pH)) (base: 1/(1 + 10^(pH - pKaH))) stays in the water, so the distribution ratio is
D = K x (neutral fraction).  Water and inorganic species stay in the water; an organic species without logP or measured ratio
puts its neutral form in the organic phase and its ionized form in the water (the ionized form used to go organic too,
e.g. phenylboronate from a carbonate wash, l5suz).
"""
import math

from . import substances as S
from .ledger import AMBIENT_K, is_ionic, is_organic

R = S.R_J_MOL_K
K_GAS_FILM_M_S = 0.005        # gas-side mass-transfer coefficient over an open liquid in still lab air (typical 0.002-0.01 m/s)
UA_DEFAULT_W_K = 2.0          # vessel-to-heater heat transfer when the instrument gives none (a 100-250 mL flask on a plate)
COOL_TAU_S = 600.0            # e-folding time of a 100-250 mL vessel cooling in lab air (natural convection); model 'fixed'

# ---- round-4 models (switched on per lab by the world spec: evaporation_model 'headspace', cooling_model 'convective',
# ambient_rh); the defaults keep the round-3 behaviour until the physics round flips them
EVAPORATION_MODEL = 'headspace'   # 'film': k_g A x p* M/(RT) at the vessel's opening; 'headspace': the vapour also diffuses up the
                                  # vessel from the liquid surface to its mouth (Stefan diffusion, D from Fuller), in series with
                                  # the film (on since the round-4 physics round; fidelity_world: 'film' was 10-50x too fast for
                                  # flasks, tubes, bottles and vials against Stefan-tube data, Beverley et al. 1999)
COOLING_MODEL = 'convective'  # 'fixed': COOL_TAU_S; 'convective': tau = C / (H_AIR A), C and A from the contents and the vessel
                              # (on since the round-4 physics round: Conti et al. 2014 measured 49 min for 140 mL vs the fixed 600 s)
AMBIENT_RH = 0.4              # relative humidity of the room air (water evaporates against it).  Assumption: no humidity record
                              # exists for the simulated lab; 0.4 is the middle of the 30-50 % band of conditioned indoor air
                              # (heated / air-conditioned buildings hold 30-60 %; a lab without humidification sits at the lower end)
H_AIR_W_M2K = 28.0            # natural convection + radiation from a glass vessel of water to room air, measured 28 W/(m2 K)
                              # (Conti et al., The Physics Teacher 52, 109 (2014): glass jar, 140 mL water)
FULLER_AIR_VOLUME = 19.7      # diffusion volume of air (Fuller, Schettler, Giddings 1966; Poling, Prausnitz, O'Connell, The
                              # Properties of Gases and Liquids, 5th ed., Table 11-1)
FULLER_ATOM_VOLUME = {'C': 15.9, 'H': 2.31, 'O': 6.11, 'N': 4.54, 'F': 14.7, 'Cl': 21.0, 'Br': 21.9, 'I': 29.8, 'S': 22.9}
FULLER_WATER_VOLUME = 13.1    # same table (aromatic / heterocyclic ring corrections of -18.3 are not applied: D a few % low)
M_AIR = 28.96e-3
FILM_PRESSURE_EXPONENT = 0.5  # k_g ~ (p_atm / p)^0.5 under reduced pressure (derived): k_g = Sh D / L with D ~ 1/p (kinetic theory;
                              # the Fuller equation, Poling et al. eq. 11-4.4) and, for laminar natural convection, Sh ~ (Gr Sc)^1/4
                              # with Gr ~ rho^2 ~ p^2 and Sc independent of p (Incropera & DeWitt, Fundamentals of Heat and Mass
                              # Transfer, ch. 9 natural-convection correlations with the heat/mass-transfer analogy, ch. 6.7):
                              # k_g ~ p^-1 p^1/2.  Forced laminar flow (Sh ~ Re^1/2 Sc^1/3, Re ~ p) gives the same exponent.
MAX_COOL_STEP_K = 1.0         # numerical: largest evaporative cooling of one (sub-)step of the surface route
MAX_COOL_SUBSTEPS = 60
MAX_COOL_CALL_K = 5.0         # numerical guard: one take never cools by more than this (a few mg left on a dry surface has ~no C)
SUBLIMATION = True            # solids with a measured sublimation pressure sublime from open containers
FREEZING = __import__('os').environ.get('CHEMLAB_FREEZING', '1') == '1'   # CHEMLAB_FREEZING=0 turns it off: liquids freeze below their freezing point with latent heat (freeze_thaw);
                              # per lab the world spec 'freezing' overrides it.
SALT_PARTICLES = 2            # freezing-point depression: an inorganic solute (not water, no C-H) counts as 2 particles (a 1:1 salt fully
                              # dissociated, ideal; assumption: no activity coefficients), every other solute as 1
STEFAN_Y_MAX = 0.95           # cap of the surface vapour mole fraction in the bulk-flow factor (it diverges at y = 1, the bubble point)


def surface_area_m2(c):
    """Evaporating surface of a container: the neck of a bottle, else its interior radius when the catalog gives one, else a
    beaker-like vessel of its capacity (height = 1.4 x diameter, low-form beaker proportions)."""
    inner = c.info.get('interior') or {}
    r = inner.get('neck_radius_m') or inner.get('radius_m')     # a bottle breathes through its neck
    if not r:
        cap = c.capacity_m3 or 1e-4
        d = (cap / (math.pi / 4 * 1.4)) ** (1.0 / 3.0)
        r = d / 2
    return math.pi * r * r


def fuller_diffusivity(sid, T_K, p_Pa=S.P_ATM_PA):
    """Binary diffusion coefficient (m2/s) of species vapour in air, Fuller equation (Poling et al. eq. 11-4.4):
    D = 1.43e-3 T^1.75 / (P M_AB^0.5 (V_A^(1/3) + V_B^(1/3))^2) cm2/s, P in bar, M_AB = 2 / (1/M_A + 1/M_B) in g/mol."""
    import re
    if S.is_water(sid):
        va = FULLER_WATER_VOLUME
    else:
        f = (S.table().get(sid) or {}).get('formula') or ''
        va = sum(FULLER_ATOM_VOLUME.get(el, 15.9) * (int(n) if n else 1) for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f)) or 50.0
    ma = S.molar_mass(sid) * 1e3
    mab = 2.0 / (1.0 / ma + 1.0 / (M_AIR * 1e3))
    d_cm2 = 1.43e-3 * T_K ** 1.75 / ((p_Pa / 1e5) * mab ** 0.5 * (va ** (1 / 3) + FULLER_AIR_VOLUME ** (1 / 3)) ** 2)
    return d_cm2 * 1e-4


_PROFILE_PTS = {}            # id(profile list) -> (the list, its points sorted by height)


def _profile_pts(prof):
    """The interior profile's (z, r) points sorted by height, computed once per profile list (headspace_geometry asks _radius_at
    ~460 times per evaporation step of every open container; the identity check keeps a reused id from matching)."""
    hit = _PROFILE_PTS.get(id(prof))
    if hit is None or hit[0] is not prof:
        if len(_PROFILE_PTS) > 4096:
            _PROFILE_PTS.clear()
        hit = _PROFILE_PTS[id(prof)] = (prof, sorted((float(zz), float(rr)) for rr, zz in prof))
    return hit[1]


def _radius_at(inner, z):
    """Inner radius (m) of a vessel at height z from its catalog interior (profile, sphere + neck, or a plain radius)."""
    prof = inner.get('profile_rz_m')
    if prof:
        pts = _profile_pts(prof)
        if z <= pts[0][0]:
            return max(pts[0][1], 1e-4)
        for (z0, r0), (z1, r1) in zip(pts, pts[1:]):
            if z <= z1:
                return max(r0 + (r1 - r0) * (z - z0) / (z1 - z0) if z1 > z0 else r1, 1e-4)
        return inner.get('neck_radius_m') or pts[-1][1]
    if inner.get('shape') == 'sphere_neck' and inner.get('sphere_radius_m'):
        rs, zc = inner['sphere_radius_m'], inner.get('sphere_center_z_m', inner['sphere_radius_m'])
        rn = inner.get('neck_radius_m') or rs
        dz = z - zc
        r = math.sqrt(max(rs * rs - dz * dz, 0.0))
        return max(r, 1e-4) if dz < 0 else max(r, rn)                  # the bulb, then the neck above its equator
    if z > (inner.get('body_top_m') or 1e9) and inner.get('neck_radius_m'):
        return inner['neck_radius_m']
    return inner.get('radius_m') or 0.03


def headspace_geometry(c, n=60):
    """(liquid surface height, mouth height, [(z, area)] from the surface to the mouth) of open container c."""
    inner = c.info.get('interior') or {}
    floor = float(inner.get('floor_m') or 0.0)
    top = float(inner.get('height_m') or (floor + 0.1))
    v = c.fill_m3()
    z, acc = floor, 0.0
    dz = (top - floor) / 400.0
    while z < top and acc < v:
        a = math.pi * _radius_at(inner, z + dz / 2) ** 2
        acc += a * dz
        z += dz
    zs = z
    pts = [(zs + (top - zs) * k / n, math.pi * _radius_at(inner, zs + (top - zs) * k / n) ** 2) for k in range(n + 1)]
    return zs, top, pts


def liquid_moles(c):
    liquid, _, _ = c.phases()
    return {sid: m / S.molar_mass(sid) for sid, m in liquid.items()}


def bubble_point(c, p_env=S.P_ATM_PA):
    """Temperature (K) at which sum x_i p_i*(T) = p_env for the container's liquid (bisection, 200-600 K), None when no
    volatile species is present."""
    n = liquid_moles(c)
    tot = sum(n.values())
    vol = {sid: x / tot for sid, x in n.items() if tot > 0 and S.boiling_point(sid)}
    if not vol:
        return None

    def p(T):
        return sum(x * (S.vapor_pressure(sid, T) or 0.0) for sid, x in vol.items())
    lo, hi = 200.0, 600.0
    if p(hi) < p_env:
        return None
    for _ in range(36):                       # 400 K / 2^36: far below any temperature that matters
        mid = 0.5 * (lo + hi)
        if p(mid) < p_env:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sublimation_pressure(sid, T_K):
    """Sublimation pressure (Pa) of a solid from its measured point (supplement ``sublimation_pressure_ref`` [T_K, Pa]) and
    enthalpy of sublimation (``dhsub_J_mol``), Clausius-Clapeyron; None when either is missing."""
    p = S.props(sid)
    ref, h = p.get('sublimation_pressure_ref'), p.get('dhsub_J_mol')
    if not (isinstance(ref, (list, tuple)) and len(ref) == 2 and isinstance(h, (int, float)) and h > 0 and ref[1] > 0):
        return None
    return float(ref[1]) * math.exp(-float(h) / R * (1.0 / T_K - 1.0 / float(ref[0])))


def _surface_rates(c, n, tot, T, dt, *, p_env, k_g, model, rh, ambient_K, solids=None):
    """{sid: kg} that would leave container c over dt by the surface route (below the bubble point): 'film' or 'headspace'
    (module doc); ``solids`` {sid: p_sub Pa} sublime by the same route.  Nothing is taken out here."""
    k_eff = k_g * (S.P_ATM_PA / max(p_env, 1.0)) ** FILM_PRESSURE_EXPONENT
    area = surface_area_m2(c)
    geo = headspace_geometry(c) if model == 'headspace' else None
    if geo is not None:
        zs, top, pts = geo
    want = {}
    drives = []
    for sid, x in n.items():
        pv = S.vapor_pressure(sid, T)
        if not pv:
            continue
        p_far = rh * (S.vapor_pressure(sid, ambient_K) or 0.0) if (S.is_water(sid) and rh > 0) else 0.0
        drives.append((sid, (x / tot) * pv, (x / tot) * pv - p_far))
    for sid, ps in (solids or {}).items():
        drives.append((sid, ps, ps))
    for sid, p_surf, drive in drives:
        if drive <= 0:
            continue
        if geo is None:
            g = k_eff * area                                                # m3/s of gas carrying the vapour
        else:
            D = fuller_diffusivity(sid, T, p_env)
            res = sum((z1 - z0) / (D * 0.5 * (a0 + a1)) for (z0, a0), (z1, a1) in zip(pts, pts[1:]) if z1 > z0)
            y = min(STEFAN_Y_MAX, p_surf / p_env)
            stefan = -math.log(1.0 - y) / y if y > 1e-6 else 1.0             # bulk flow up the column (Stefan), log-mean factor
            g = 1.0 / (1.0 / (k_eff * area) + res / stefan)
        m = min(g * drive * S.molar_mass(sid) / (R * T) * dt, c.mass(sid))
        if m > 0:
            want[sid] = m
    return want


def _take_vapour(c, want, *, cool, ambient_K=None):
    """Take ``want`` {sid: kg} out of c as vapour; with ``cool`` the latent heat comes out of the contents."""
    lost, heat = {}, 0.0
    for sid, kg in want.items():
        got = min(kg, c.mass(sid))
        if got > 0:
            c.add(sid, -got)
            lost[sid] = got
            h = S.dhvap(sid) or 40000.0
            if S.ledger_phase(sid, c.temperature_K) == 'solid':
                h = float(S.props(sid).get('dhsub_J_mol') or h)
            heat += got / S.molar_mass(sid) * h
    if cool and heat > 0:                                                   # the latent heat comes out of the liquid
        from .workup import has_wall_node, heat_capacity, wall_heat_capacity
        C = heat_capacity(c) + (wall_heat_capacity(c) if has_wall_node(c) else 0.0)   # a thin film on a funnel draws on its wall
        if C > 1e-3:
            c.temperature_K -= min(heat / C, MAX_COOL_CALL_K)
    return lost


def evaporate(c, dt, *, source_K=None, ua_w_k=None, p_env=S.P_ATM_PA, k_g=K_GAS_FILM_M_S, model=None, rh=None, ambient_K=AMBIENT_K):
    """Evaporate from container ``c`` over dt (see module doc).  ``source_K``: temperature of what heats it (None = it sits at
    its own temperature).  Returns {sid: kg lost} (empty for a capped container or a reflux).  Round 4 (freeze): frozen water
    (c.info['frozen']) sublimes by the same surface route with the ice vapour pressure (substances.ice_vapor_pressure, Murphy &
    Koop 2005) and the enthalpy of sublimation of ice; the liquid that is left evaporates as before."""
    if c.closure and c.cap == 'on':
        return {}
    lost = sublime_frozen(c, dt, p_env=p_env, k_g=k_g, model=model, rh=rh, ambient_K=ambient_K) \
        if (c.info.get('frozen') and 'condenser' not in c.attachments) else {}
    more = _evaporate(c, dt, source_K=source_K, ua_w_k=ua_w_k, p_env=p_env, k_g=k_g, model=model, rh=rh, ambient_K=ambient_K)
    for sid, kg in more.items():
        lost[sid] = lost.get(sid, 0.0) + kg
    return lost


def sublime_frozen(c, dt, *, p_env=S.P_ATM_PA, k_g=K_GAS_FILM_M_S, model=None, rh=None, ambient_K=AMBIENT_K):
    """Frozen water of an open container sublimes: surface route with p_ice(T) (Murphy & Koop 2005 Eq. 7), heat of sublimation
    (Eq. 5) out of the contents.  Returns {sid: kg}."""
    model = model or EVAPORATION_MODEL
    frozen = c.info.get('frozen') or {}
    ice = {sid: S.ice_vapor_pressure(c.temperature_K) for sid, f in frozen.items() if S.is_water(sid) and f > 0}
    if not ice:
        return {}
    want = _surface_rates(c, {}, 1.0, c.temperature_K, dt, p_env=p_env, k_g=k_g, model=model, rh=0.0 if rh is None else rh,
                          ambient_K=ambient_K, solids=ice)
    lost, heat = {}, 0.0
    for sid, kg in want.items():
        got = min(kg, frozen.get(sid, 0.0), c.mass(sid))
        if got > 0:
            c.add(sid, -got)
            frozen[sid] -= got
            lost[sid] = got
            heat += got / S.molar_mass(sid) * S.ice_dhsub(c.temperature_K)
    for sid in [s for s, f in frozen.items() if f <= 1e-15]:
        del frozen[sid]
    if heat > 0:
        from .workup import heat_capacity
        C = heat_capacity(c)
        if C > 1e-3:
            c.temperature_K -= min(heat / C, MAX_COOL_CALL_K)
    return lost


def _evaporate(c, dt, *, source_K=None, ua_w_k=None, p_env=S.P_ATM_PA, k_g=K_GAS_FILM_M_S, model=None, rh=None, ambient_K=AMBIENT_K):
    if c.closure and c.cap == 'on':
        return {}
    model = model or EVAPORATION_MODEL
    rh = AMBIENT_RH if rh is None else rh
    n = liquid_moles(c)
    tot = sum(n.values())
    solids = {}
    if SUBLIMATION:
        _, solid, _ = c.phases()
        for sid in solid:
            ps = sublimation_pressure(sid, c.temperature_K)
            if ps:
                solids[sid] = ps
    if tot <= 0:
        if not solids or 'condenser' in c.attachments:
            return {}
        want = _surface_rates(c, {}, 1.0, c.temperature_K, dt, p_env=p_env, k_g=k_g, model=model, rh=rh, ambient_K=ambient_K,
                              solids=solids)
        return _take_vapour(c, want, cool=(model == 'headspace'))
    tb = bubble_point(c, p_env)
    T = c.temperature_K
    if tb is not None and (source_K is not None and source_K >= tb or T >= tb):
        c.temperature_K = tb
        if 'condenser' in c.attachments:
            return {}
        q = (ua_w_k or UA_DEFAULT_W_K) * max(0.0, (source_K if source_K is not None else T) - tb)
        y = {sid: x / tot * (S.vapor_pressure(sid, tb) or 0.0) / p_env for sid, x in n.items()}
        ys = sum(y.values())
        boil = {}
        if ys > 0 and q > 0:
            h_mix = sum(y[sid] / ys * (S.dhvap(sid) or 40000.0) for sid in y)     # J/mol of vapour
            mol = q * dt / h_mix
            for sid in y:
                m = min(mol * y[sid] / ys * S.molar_mass(sid), c.mass(sid))
                if m > 0:
                    boil[sid] = m
        surface = _surface_rates(c, n, tot, tb, dt, p_env=p_env, k_g=k_g, model=model, rh=rh, ambient_K=ambient_K, solids=solids)
        if sum(surface.values()) > sum(boil.values()):                       # heat no longer limits: the surface route takes over
            return _take_vapour(c, surface, cool=(model == 'headspace'))
        return _take_vapour(c, boil, cool=False)
    if 'condenser' in c.attachments:
        return {}
    want = _surface_rates(c, n, tot, T, dt, p_env=p_env, k_g=k_g, model=model, rh=rh, ambient_K=ambient_K, solids=solids)
    if model != 'headspace':
        return _take_vapour(c, want, cool=False)
    # evaporative cooling feeds back on the rate: when one step would cool the liquid by more than MAX_COOL_STEP_K, it is taken
    # in sub-steps that each recompute the rates at the cooled temperature (a volatile solvent on a watch glass settles near its
    # wet-bulb temperature instead of overshooting it in one 60 s clock step)
    from .workup import has_wall_node, heat_capacity, wall_heat_capacity
    C = heat_capacity(c) + (wall_heat_capacity(c) if has_wall_node(c) else 0.0)
    heat = sum(kg / S.molar_mass(sid) * (S.dhvap(sid) or 40000.0) for sid, kg in want.items())
    nsub = min(MAX_COOL_SUBSTEPS, int(math.ceil(heat / (C * MAX_COOL_STEP_K)))) if C > 1e-3 else 1
    if nsub <= 1:
        return _take_vapour(c, want, cool=True)
    lost = {}
    h = dt / nsub
    for _ in range(nsub):
        n = liquid_moles(c)
        tot = sum(n.values())
        if tot <= 0:
            break
        part = _surface_rates(c, n, tot, c.temperature_K, h, p_env=p_env, k_g=k_g, model=model, rh=rh, ambient_K=ambient_K,
                              solids=solids)
        for sid, kg in _take_vapour(c, part, cool=True).items():
            lost[sid] = lost.get(sid, 0.0) + kg
    return lost


def relax_temperature(c, dt, target_K=AMBIENT_K, tau_s=COOL_TAU_S):
    """Newton cooling (or warming) towards target_K with time constant tau_s."""
    c.temperature_K = target_K + (c.temperature_K - target_K) * math.exp(-dt / tau_s)


# ---------------------------------------------------------------- freezing and melting (on with FREEZING)
def freezing_solvent(c):
    """The species of c that freezes: the one with a freezing point (substances.freezing_point: a room-temperature liquid with a cited
    melting point) and the largest mass (liquid + frozen); None when there is none."""
    frozen = c.info.get('frozen') or {}
    if frozen:
        return max(frozen, key=lambda s: c.mass(s))
    cands = [(m, sid) for sid, m in c.masses.items() if S.freezing_point(sid) and S.ledger_phase(sid, c.temperature_K) == 'liquid']
    return max(cands)[1] if cands else None


def _particles(sid, kg):
    n = kg / S.molar_mass(sid)
    return n * (1 if is_organic(sid) or S.is_water(sid) or S.table()[sid].get('phase') == 'liquid' else SALT_PARTICLES)


def solution_freezing_point(c, solvent, frozen_kg):
    """Freezing point (K) of the liquid of c with ``frozen_kg`` of the solvent frozen: ideal solution (Schroeder-van Laar for the
    solvent, colligative), ln x_s = -(dHfus/R)(1/T - 1/Tm), x_s = mole fraction of the solvent among the particles of the remaining
    liquid phase (dissolved solids by the ledger's dissolution rules at the container's temperature, so a solute that exceeds its
    solubility in the shrinking liquid crystallizes out: freeze concentration ends at the eutectic the ideal curve and the cited
    solubility give, e.g. NaCl -19 C ideal vs -21.1 C measured).  -inf when no liquid solvent is left."""
    keep = c.info.get('frozen')
    c.info['frozen'] = dict(keep or {}, **{solvent: frozen_kg})
    try:
        liquid, _, _ = c.phases()
    finally:
        if keep is None:
            c.info.pop('frozen', None)
        else:
            c.info['frozen'] = keep
    ns = liquid.get(solvent, 0.0) / S.molar_mass(solvent)
    if ns <= 0:
        return -math.inf
    no = sum(_particles(sid, m) for sid, m in liquid.items() if sid != solvent)
    x = ns / (ns + no)
    tm, h = S.freezing_point(solvent), S.dhfus(solvent)
    return 1.0 / (1.0 / tm - R * math.log(x) / h)


def freeze_thaw(c):
    """Freeze or melt the solvent of container c at its present temperature with latent heat (enthalpy method): the frozen mass F
    is the one where T' = T + L (F - F0) / C equals the freezing point of the liquid left (solution_freezing_point), C = the heat
    capacity of vessel and contents (workup.heat_capacity), L = dHfus / M (water: 333.6 kJ/kg, NIST, as the ice bath).  Cooling
    below the freezing point freezes solvent and the released heat holds the temperature at the (falling) freezing point until all
    of it is frozen; warming melts it back at the same plateau.  No supercooling (assumption: nucleation at the equilibrium freezing
    point; real aqueous samples supercool a few K).  The frozen part is kept in c.info['frozen'] {sid: kg} (ledger.phases files it
    as solid).  Returns the change of the frozen mass (kg)."""
    solvent = freezing_solvent(c)
    if solvent is None:
        return 0.0
    from .workup import heat_capacity
    _eutectic(c, solvent)
    frozen = c.info.get('frozen') or {}
    F0 = min(frozen.get(solvent, 0.0), c.mass(solvent))
    M = c.mass(solvent)
    T0 = c.temperature_K
    if F0 <= 0 and T0 >= S.freezing_point(solvent):
        return 0.0                                             # warmer than the pure solvent freezes: nothing to do (fast path)
    C = heat_capacity(c)
    if C <= 1e-9 or M <= 0:
        return 0.0
    L = S.dhfus(solvent) / S.molar_mass(solvent)

    def g(F):
        top = solution_freezing_point(c, solvent, min(F, M * (1 - 1e-9)))
        return T0 + L * (F - F0) / C - top
    if g(0.0) >= 0:
        F = 0.0
    elif g(M) <= 0:
        F = M
    else:
        lo, hi = 0.0, M
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if g(mid) < 0:
                lo = mid
            else:
                hi = mid
        F = 0.5 * (lo + hi)
    c.temperature_K = T0 + L * (F - F0) / C
    if F > 1e-12:
        c.info.setdefault('frozen', {})[solvent] = F
    else:
        frozen.pop(solvent, None)
        if not frozen:
            c.info.pop('frozen', None)
            back = c.info.pop('crystallized', None)                 # all melted: the eutectic crystals dissolve again
            if back:
                c.info['dissolved'] = set(c.info.get('dissolved') or ()) | set(back)
    return F - F0


def _eutectic(c, solvent):
    """A solute made up as a solution (info['dissolved']) that forms a eutectic with water (substances.eutectic_temperature: the
    formulation library's Te, e.g. glycine 269.65 K, NaCl 252.0 K) crystallizes once the frozen product is colder than Te: it leaves the
    freeze concentrate (moved to info['crystallized'], back into solution when everything has melted).  Amorphous solutes (sucrose, Tc)
    stay dissolved in the freeze concentrate - its unfrozen water is what secondary drying removes (BUCHI Lyovapor manual p.14)."""
    if not S.is_water(solvent) or not c.info.get('dissolved') or not (c.info.get('frozen') or {}).get(solvent):
        return
    for sid in list(c.info['dissolved']):
        te = S.eutectic_temperature(sid)
        if te is not None and c.temperature_K < te:
            c.info['dissolved'] = set(c.info['dissolved']) - {sid}
            c.info.setdefault('crystallized', set()).add(sid)


def air_cooling_tau(c):
    """Time constant (s) of container c cooling in room air: C / (H_AIR A), A = the outside of a sphere holding the contents
    (at least the vessel's floor area), C = contents + glass (workup.heat_capacity); an empty vessel cools through the outside
    of its catalog bounding cylinder (empty vessels exchange heat too)."""
    from .workup import heat_capacity
    inner = c.info.get('interior') or {}
    if not c.masses and c.info.get('od_m'):
        od, hz = float(c.info['od_m']), float(c.info.get('height_m') or c.info['od_m'])
        a = math.pi * od * hz + math.pi * od * od / 2
    else:
        a = max(4.836 * max(c.fill_m3(), 1e-7) ** (2.0 / 3.0), math.pi * (inner.get('radius_m') or 0.01) ** 2)
    return max(30.0, heat_capacity(c) / (H_AIR_W_M2K * a))


def ionized_fraction(sid, pH):
    kind, pk = S.acid_base(sid)
    if kind is None or pk is None:
        return 0.0
    if kind == 'acid':
        return 1.0 / (1.0 + 10 ** (pk - pH))
    return 1.0 / (1.0 + 10 ** (pH - pk))


def distribution_ratio_w(sid, solvent):
    """Measured distribution ratio (mass-fraction ratio w_org / w_aq, neutral solute) of ``sid`` between ``solvent`` and water
    from the supplement's ``distribution_ratio_w`` {solvent id: D}; None when none is cited."""
    tab = S.props(sid).get('distribution_ratio_w')
    if isinstance(tab, dict):
        v = tab.get(solvent)
        v = v.get('value') if isinstance(v, dict) else v
        if isinstance(v, (int, float)) and v > 0:
            return float(v)
    return None


def partition(org, aq, pH):
    """Equilibrate two liquid pools {sid: kg} (organic, aqueous) with phase volumes from their densities; returns the new
    (organic, aqueous) pools.  Mass is conserved species by species."""
    def vol(pool):
        return sum(m / (S.density(s) or 1000.0) for s, m in pool.items())
    v_org, v_aq = max(vol(org), 1e-12), max(vol(aq), 1e-12)
    m_org, m_aq = max(sum(org.values()), 1e-15), max(sum(aq.values()), 1e-15)
    new_org, new_aq = {}, {}
    for sid in set(org) | set(aq):
        m = org.get(sid, 0.0) + aq.get(sid, 0.0)
        if m <= 0:
            continue
        if sid == 'water' or not is_organic(sid) or is_ionic(sid):     # salts stay in the water
            f_org = 0.0
        else:
            neutral = 1.0 - ionized_fraction(sid, pH)
            others = {k: v for k, v in org.items() if k != sid}
            solvent = max(others, key=others.get) if others else None
            dw = distribution_ratio_w(sid, solvent) if solvent else None
            lp = S.logp(sid)
            if dw is not None:
                # measured ratio of mass fractions between the solvent and water: share = D M_org / (D M_org + M_aq)
                d = dw * neutral
                f_org = d * m_org / (d * m_org + m_aq)
            elif lp is None:
                f_org = neutral                 # no data: the neutral form organic, the ionized form stays in the water
            else:
                # distribution ratio D = K x neutral fraction (the ionized form stays in the water), then the share in the organic
                d = (10 ** lp) * neutral
                f_org = d * v_org / (d * v_org + v_aq)
        if f_org > 0:
            new_org[sid] = m * f_org
        if f_org < 1:
            new_aq[sid] = m * (1 - f_org)
    return new_org, new_aq

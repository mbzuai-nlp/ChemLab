"""Work-up physics: heat capacity and hot pours, the ice bath, vacuum filtration on a Büchner funnel, and moving a solid with a
spatula.  The labware is the catalog's (assets/labware/catalog.json, families round_bottom_flask, cork_ring, buchner_funnel,
filter_flask, filter_paper, ice_bath, watch_glass); each model below is a textbook relation with its parameters named, and the
values that are assumptions say so.

Heat capacity (``heat_capacity``): sum of m cp over the contents (liquid water CP_WATER; other liquids CP_ORGANIC_LIQUID;
solids CP_SOLID) plus the vessel (CP_GLASS x its empty mass).  A pour mixes enthalpies: the receiver ends at
(C_dst T_dst + C_parcel T_src) / (C_dst + C_parcel) (``mix_temperature``).  A thick-walled vessel (``WALL_NODE_FAMILIES``: the
224 g porcelain Büchner funnel) keeps its wall as a second thermal node (``info['wall_K']``): a pour mixes with
the contents only, the contents exchange heat with the wall through H_LIQUID_WALL x the wetted area and the wall with the room
(``wall_exchange``), so a hot solution poured through a cold funnel cools over its passage time (tens of seconds) instead of at
once, and a funnel warmed beforehand (hot water poured through, or the vacuum oven) keeps it hot; empty vessels also cool or warm
(world.step).

Ice bath (``IceBath``): crushed ice and water at 0 C in an insulated pan.  A vessel standing in it exchanges heat with the slurry
through UA = U_IMMERSED x A_wet (A_wet = the surface of a sphere holding its contents); over a step the vessel relaxes exactly,
T = T_bath + (T - T_bath) exp(-UA dt / C), and the heat it gives up, plus the room's leak through the walls (foam conductivity /
wall thickness) and the open top (H_TOP), melts ice at LATENT_FUSION_J_KG.  With the ice gone the water warms.

Filtration (``filter_step``): Darcy flow through the paper and the cake, Q = dP A / (mu (R_m + alpha w)):
* R_m from the paper's Herzberg flow time (100 mL water through 10 cm2 under a 10 cm head): R_m = rho g h A t / (mu V);
* alpha from Kozeny-Carman for the cake, alpha = 180 (1 - eps) / (rho_s d^2 eps^3), with CAKE_PARTICLE_M and CAKE_POROSITY;
* dP = the liquid head plus, when the funnel sits on a suction flask on the vacuum line, p_atm - p_line;
* which undissolved solid goes through is decided by particle size (world/particles.py): crystals (one
  class, larger than every rating) stay on the paper; a palladium black is mostly finer than the paper's 11 um and runs through
  it unless a membrane laid on the paper (fit-paper --box with a membrane box: its resistance from the catalogued water flux,
  ``membrane_resistance``) or a filter-aid pad in the cake (Celite 545: resistance from its permeability, ``cake_resistance``,
  and a hold-up of its own porosity, ``hold_up_volume``; depth filtration) holds it back, and unless it is held in an organic
  solid in a mainly-water liquid; without a paper everything runs through the plate's holes with the liquid;
* once the free liquid is through, the cake is saturated (it holds eps / (1 - eps) of its solid volume); air drawn through it
  under vacuum lowers the saturation towards S_INF with a time constant DEWATER_TAU_S x (80 kPa / dP); without vacuum it stays
  wet.

Spatula (``scrape``): the undissolved solid and the liquid wetting it move from one open container to another; a share stays
behind (RECOVERY by source kind).
"""
import math

from . import particles as P
from . import substances as S

G = 9.80665
P_ATM = S.P_ATM_PA

CP_WATER = 4180.0             # J/(kg K): liquid water at 298 K, 75.3 J/(mol K) (NIST Chemistry WebBook, Water, Cp of liquid)
CP_ORGANIC_LIQUID = 2000.0    # J/(kg K): assumption, organic liquids lie at 1.7-2.5 kJ/(kg K)
CP_SOLID = 1200.0             # J/(kg K): assumption, organic crystals and salts lie at 0.8-1.5 kJ/(kg K)
CP_GLASS = 800.0              # J/(kg K): borosilicate glass 3.3 (DURAN), mean specific heat capacity c_p(20; 100 C) 0.8 J/(g K)
                              # (SCHOTT / DWK DURAN technical data); used for every vessel (plastics lie higher: an assumption)

LATENT_FUSION_J_KG = 333600.0     # enthalpy of fusion of ice at 273.15 K, 6.01 kJ/mol (NIST Chemistry WebBook, Water)
ICE_K = 273.15
U_IMMERSED_W_M2K = 100.0      # assumption: overall U across a glass wall with natural convection inside and in the ice water
                              # (film coefficients 200-1000 W/(m2 K), Incropera ch. 9; 1.5 mm glass 700 W/(m2 K))
H_TOP_W_M2K = 8.0             # assumption: open slurry surface to still room air (natural convection, 5-10 W/(m2 K))
ICE_FILL = 0.75               # the day's bath: filled to 75 % of the pan, 70 % of that crushed ice by volume (assumption)
ICE_SHARE = 0.70
ICE_DENSITY = 917.0           # kg/m3, ice at 0 C (CRC Handbook)
BATH_POSITIONS = ('A', 'B')  # only when the catalog type lists none; the catalog's positions carry fits, sizes and exclusions
BATH_MAX_VESSEL_M3 = 2.6e-4   # what stands in it without a catalog position spec: up to a 250 mL flask or beaker

CAKE_POROSITY = 0.4           # packed bed of crystals (same assumption as ledger.CAKE_POROSITY)
CAKE_PARTICLE_M = 50e-6       # assumption: recrystallized organic product, crystals of ~50 um
S_INF = 0.15                  # irreducible saturation of a dewatered cake (Wakeman and Tarleton, Solid/Liquid Separation, 0.1-0.3)
DEWATER_TAU_S = 60.0          # assumption: time constant of drawing a gram-scale cake down to S_INF at 80 kPa
HERZBERG_HEAD_M = 0.10        # Herzberg flow rate as Whatman/Cytiva state it: 100 mL water through 10 cm2 under a 10 cm head
HERZBERG_AREA_M2 = 1e-3
HERZBERG_VOLUME_M3 = 1e-4
MU_WATER = 1.0e-3             # Pa s at 20 C (CRC); liquids without a sound viscosity in the table use it

WALL_NODE_FAMILIES = ('buchner_funnel',)   # the 224 g porcelain funnel is its own thermal node (a pour no longer mixes
                                           # instantly with it; it can be pre-warmed and cools in air)
H_LIQUID_WALL_W_M2K = 300.0   # assumption: natural convection of a liquid against a wall, 50-1000 W/(m2 K) (Incropera & DeWitt,
                              # Table 1.1); the same value as the rotavap's still charge (bridges_rv10.H_STILL)
WALL_SUBSTEP_S = 5.0

RECOVERY = {'dry': (0.99, 0.004), 'wet': (0.97, 0.01), 'narrow_neck': (0.90, 0.03)}    # mean, sd of the share a spatula moves


def _cp(sid, phase):
    if phase == 'solid':
        return CP_SOLID
    return CP_WATER if S.is_water(sid) else CP_ORGANIC_LIQUID


def parcel_heat_capacity(parcel, T):
    return sum(kg * _cp(sid, S.ledger_phase(sid, T)) for sid, kg in parcel.items())


def has_wall_node(c):
    """A thick-walled vessel whose wall is its own thermal node (WALL_NODE_FAMILIES): the porcelain Büchner funnel."""
    return c.family in WALL_NODE_FAMILIES


def wall_heat_capacity(c):
    return CP_GLASS * c.empty_mass_kg


def contents_heat_capacity(c):
    return parcel_heat_capacity(c.masses, c.temperature_K)


def heat_capacity(c):
    """J/K of what c.temperature_K stands for: container and contents as one node; for a wall-node vessel (has_wall_node) its
    contents while it holds any, else its wall."""
    if has_wall_node(c):
        return contents_heat_capacity(c) if c.masses else wall_heat_capacity(c)
    return CP_GLASS * c.empty_mass_kg + contents_heat_capacity(c)


def mix_temperature(dst, parcel, T_parcel):
    """Receiver temperature after parcel (at T_parcel) is added to dst (enthalpy balance, no heat of mixing).  A wall-node
    vessel's wall does not take part (it exchanges heat with the contents over time: ``wall_exchange``)."""
    cd = contents_heat_capacity(dst) if has_wall_node(dst) else heat_capacity(dst)
    cp = parcel_heat_capacity(parcel, T_parcel)
    if cd + cp <= 0:
        return dst.temperature_K
    return (cd * dst.temperature_K + cp * T_parcel) / (cd + cp)


def _wall_areas(c):
    """(contents-wall area, wall-air area, contents-air area) of a funnel: the wetted plate plus the bowl wall up to the liquid
    level (the bowl taken as a cylinder over the plate), the outside of the catalog's bounding cylinder, the free surface."""
    a_plate = filter_area(c)
    liquid, solid, _ = c.phases()
    h = (_volume(liquid) + _volume(solid)) / max(a_plate, 1e-6)
    wet = a_plate + 2.0 * math.sqrt(math.pi * a_plate) * h
    od = float(c.info.get('od_m') or 0.068)
    hz = float(c.info.get('height_m') or od * 1.9)
    out = math.pi * od * hz + math.pi * od * od / 4
    return wet, out, a_plate


def wall_exchange(c, dt, T_air):
    """Contents (c.temperature_K) <-> wall (c.info['wall_K']) <-> room air over dt: UA_cw = H_LIQUID_WALL x wetted area,
    UA_wa = H_AIR x outside area, UA_ca = H_AIR x free surface (backward Euler in steps of at most WALL_SUBSTEP_S)."""
    from .unitops import H_AIR_W_M2K
    Cc, Cw = contents_heat_capacity(c), wall_heat_capacity(c)
    Tc, Tw = c.temperature_K, float(c.info.get('wall_K', c.temperature_K))
    if Cc <= 0 or Cw <= 0:
        return
    wet, out, top = _wall_areas(c)
    ucw, uwa, uca = H_LIQUID_WALL_W_M2K * wet, H_AIR_W_M2K * out, H_AIR_W_M2K * top
    n = max(1, int(math.ceil(dt / WALL_SUBSTEP_S)))
    h = dt / n
    for _ in range(n):
        # [Cc/h + ucw + uca, -ucw; -ucw, Cw/h + ucw + uwa] [Tc', Tw'] = [Cc/h Tc + uca Ta, Cw/h Tw + uwa Ta]
        a11, a12, a22 = Cc / h + ucw + uca, -ucw, Cw / h + ucw + uwa
        b1, b2 = Cc / h * Tc + uca * T_air, Cw / h * Tw + uwa * T_air
        det = a11 * a22 - a12 * a12
        Tc, Tw = (b1 * a22 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det
    c.temperature_K, c.info['wall_K'] = Tc, Tw


def _volume(part):
    return sum(m / (S.density(sid) or 1000.0) for sid, m in part.items())


def take_fraction(c, part, f):
    """Take share f of each species of ``part`` (a phase dict of c) out of c; returns what was taken."""
    out = {}
    for sid, kg in part.items():
        k = min(kg * f, c.masses.get(sid, 0.0))
        if k > 0:
            c.add(sid, -k)
            out[sid] = k
    return out


# ======================================================================== ice bath
class IceBath:
    """The day's ice bath: a pan of crushed ice and water at the fume hood (place ``ice_bath``; positions from its catalog type, e.g. A, B or the larger C)."""

    def __init__(self, world, place_id, type_id, type_info):
        self.world, self.id, self.type_id = world, place_id, type_id
        t = type_info or {}
        inner = t.get('interior') or {}
        self.L, self.W, self.D = (float(inner.get('length_m') or 0.30), float(inner.get('width_m') or 0.20),
                                  float(inner.get('depth_m') or 0.08))
        self.capacity_m3 = float(t.get('nominal_capacity_m3') or self.L * self.W * self.D)
        self.wall_m = float(t.get('wall_thickness_m') or 0.01)
        self.k_wall = float(t.get('insulation_conductivity_w_mk') or 0.035)
        self.name = t.get('name_en') or 'ice bath'
        specs = [p if isinstance(p, dict) else {'id': p} for p in (t.get('positions') or [])] or [{'id': p} for p in BATH_POSITIONS]
        self.position_specs = {p['id']: p for p in specs}
        self.positions = list(self.position_specs)
        fill = ICE_FILL * self.capacity_m3
        self.ice_kg = ICE_SHARE * fill * ICE_DENSITY
        self.water_kg = (1 - ICE_SHARE) * fill * 1000.0
        self.T = ICE_K
        self.melted_kg = 0.0
        self._q = 0.0                     # heat taken from vessels this step (J)

    def check_place(self, c, position):
        """Does vessel c stand at this position: the catalog's fits (type ids or families), its largest footprint, and the
        positions it shares room with (excludes) free.  Returns None or (code, message, fix)."""
        spec = self.position_specs.get(position) or {}
        fits = spec.get('fits')
        if fits and c.type_id not in fits and c.family not in fits:
            return ('DOES_NOT_FIT', '%s does not stand in the %s at position %s.' % (c.id, self.name, position),
                    'it takes: %s.' % ', '.join(sorted(set(fits))))
        dmax = spec.get('max_footprint_diameter_m')
        if dmax and (c.info.get('od_m') or 0.0) > dmax + 1e-4:
            return ('DOES_NOT_FIT', '%s (%g mm across) is too wide for position %s (%g mm).' % (c.id, c.info['od_m'] * 1e3, position, dmax * 1e3),
                    None)
        if not fits and (c.capacity_m3 or 0.0) > BATH_MAX_VESSEL_M3:
            return ('DOES_NOT_FIT', '%s is too large for the ice bath (vessels up to 250 mL).' % c.id, None)
        for other in spec.get('excludes') or ():
            occ = self.world.occupant({'place': self.id, 'position': other})
            if occ is not None:
                return ('OCCUPIED', 'position %s shares its room with %s, where %s stands.' % (position, other, occ.id),
                        'take %s out first, or use another position.' % occ.id)
        return None

    def ua_room(self):
        walls = self.L * self.W + 2 * (self.L + self.W) * self.D
        return self.k_wall / self.wall_m * walls + H_TOP_W_M2K * self.L * self.W

    def exchange(self, c, dt):
        """Vessel c stands in the bath for dt: relax it exactly towards the bath, book the heat."""
        C = heat_capacity(c)
        v = max(c.fill_m3(), 1e-7)
        ua = U_IMMERSED_W_M2K * 4.836 * v ** (2.0 / 3.0)            # sphere of volume v: A = (36 pi)^(1/3) v^(2/3)
        if C <= 0:
            return
        T1 = self.T + (c.temperature_K - self.T) * math.exp(-ua * dt / C)
        self._q += C * (c.temperature_K - T1)
        c.temperature_K = T1

    def step(self, dt):
        q = self._q + self.ua_room() * (self.world.ambient_K - self.T) * dt
        self._q = 0.0
        if self.ice_kg > 0:
            melt = q / LATENT_FUSION_J_KG
            if melt >= self.ice_kg:
                q -= self.ice_kg * LATENT_FUSION_J_KG
                self.water_kg += self.ice_kg
                self.melted_kg += self.ice_kg
                self.ice_kg = 0.0
            else:
                melt = max(melt, -self.water_kg)                        # (heat out of the bath would freeze water: not here)
                self.ice_kg -= melt
                self.water_kg += melt
                self.melted_kg += melt
                return
        if self.water_kg > 0:
            self.T += q / (self.water_kg * CP_WATER)

    def looks(self):
        if self.ice_kg <= 0:
            return 'water, no ice left'
        share = self.ice_kg / (self.ice_kg + self.water_kg)
        return 'ice and water (%s)' % ('mostly ice' if share > 0.5 else 'some ice' if share > 0.15 else 'a little ice left')

    def agent_row(self):
        return {'id': self.id, 'type': self.type_id, 'label': '%s with crushed ice and water' % self.name, 'where': self.id,
                'cap': 'none (open vessel)', 'looks': self.looks(), 'you_added': [], 'station': self.world.station_of({'place': self.id})}

    def evaluator_view(self):
        return {'id': self.id, 'ice_kg': self.ice_kg, 'water_kg': self.water_kg, 'temperature_K': self.T, 'melted_kg': self.melted_kg,
                'ua_room_w_k': self.ua_room()}


# ======================================================================== filtration
def paper_resistance(t):
    """Medium resistance (1/m) of a filter paper from its Herzberg flow time (catalog 'herzberg_flow_s')."""
    hz = float(t.get('herzberg_flow_s') or 150.0)
    return 1000.0 * G * HERZBERG_HEAD_M * HERZBERG_AREA_M2 * hz / (MU_WATER * HERZBERG_VOLUME_M3)


def membrane_resistance(t):
    """Medium resistance (1/m) of a membrane filter from its catalogued water flow: R = dP / (mu J) (Darcy), J the water flux at the
    stated pressure difference (catalog 'water_flow_ml_min_cm2', 'water_flow_dp_pa'; water at MU_WATER)."""
    j = float(t.get('water_flow_ml_min_cm2') or 20.0) * 1e-6 / 60.0 / 1e-4
    return float(t.get('water_flow_dp_pa') or 0.9e5) / (MU_WATER * j)


def cake_alpha(solid):
    """Specific cake resistance (m/kg), Kozeny-Carman with CAKE_PARTICLE_M and CAKE_POROSITY, solid density by mass."""
    m = sum(solid.values())
    rho = (m / _volume(solid)) if m > 0 else 1300.0
    e = CAKE_POROSITY
    return 180.0 * (1 - e) / (rho * CAKE_PARTICLE_M ** 2 * e ** 3)


def viscosity(liquid):
    """Mass-weighted viscosity of a liquid phase (Pa s); table values outside 0.2-100 mPa s are not trusted (MU_WATER)."""
    tot = sum(liquid.values())
    if tot <= 0:
        return MU_WATER
    mu = 0.0
    for sid, m in liquid.items():
        v = (S.table().get(sid) or {}).get('viscosity_Pa_s')
        v = float(v) if isinstance(v, (int, float)) and 2e-4 <= v <= 0.1 else MU_WATER
        mu += m / tot * v
    return mu


def filter_area(funnel):
    t = funnel.info.get('labware') or {}
    a = t.get('filter_area_m2')
    if a:
        return float(a)
    d = t.get('filter_plate_diameter_m') or 0.055
    return math.pi * d * d / 4


def hold_up_volume(solid):
    """Liquid volume a saturated cake holds: eps / (1 - eps) x the solid volume of each species (CAKE_POROSITY for crystals; a
    filter aid's own porosity from its wet density, particles.celite_bed: a Celite pad holds about 4.4 times its solid volume)."""
    v = 0.0
    for sid, kg in solid.items():
        e = P.celite_bed(sid)[1] if sid in P.FILTER_AIDS else CAKE_POROSITY
        v += e / (1 - e) * kg / (S.density(sid) or 1000.0)
    return v


def cake_resistance(solid, area):
    """alpha w (1/m) of the cake on a paper: crystals by Kozeny-Carman (cake_alpha), a filter aid from its measured permeability
    (Darcy: L / k with L = m / (wet density x area))."""
    aids = {sid: kg for sid, kg in solid.items() if sid in P.FILTER_AIDS}
    rest = {sid: kg for sid, kg in solid.items() if sid not in aids}
    r = cake_alpha(rest) * sum(rest.values()) / area if rest else 0.0
    for sid, kg in aids.items():
        _, _, rho_bed, k = P.celite_bed(sid)
        r += kg / (rho_bed * area) / k
    return r


def plate_area(funnel):
    """Cross-section a pad or cake spreads over: the bowl over the plate (catalog interior radius), else the filter area."""
    r = (funnel.info.get('interior') or {}).get('radius_m')
    return math.pi * r * r if r else filter_area(funnel)


def filter_step(world, funnel, dt):
    """Drain funnel (a buchner_funnel container) for dt: into the suction flask it sits on, else onto the bench (a spill).
    Round 4: the media are the paper and, laid on it, a membrane (resistances add); a filter aid in the cake adds
    its own resistance and hold-up; which undissolved solid goes through is particles.filtrate_classes (size classes)."""
    liquid, solid, _ = funnel.phases()
    vl, vs = _volume(liquid), _volume(solid)
    if vl <= 0:
        return
    on = funnel.location.get('on')
    flask = world.containers.get(on) if on else None
    p_line = world.line_pressure(flask) if flask is not None else P_ATM
    hold_full = hold_up_volume(solid)
    paper = funnel.info.get('paper')
    membrane = funnel.info.get('membrane') if paper else None
    S_now = funnel.info.get('cake_S', 1.0)
    free = vl - S_now * hold_full
    A = filter_area(funnel)
    dP_vac = max(0.0, P_ATM - p_line)
    if free > 1e-12:
        S_now = 1.0
        free = vl - hold_full
    if free > 1e-12:
        rho = sum(liquid.values()) / vl
        dP = rho * G * (free / A) + dP_vac
        R_m = (paper['R_m'] if paper else 0.0) + (membrane['R_m'] if membrane else 0.0)
        R_m = max(R_m, 1e7)                                             # a bare perforated plate still resists a little
        q = dP * A / (viscosity(liquid) * (R_m + (cake_resistance(solid, A) if paper else 0.0))) if dP > 0 else 0.0
        v_out = min(free, q * dt)
        f = v_out / vl
        S_after = 1.0
        reach = v_out / free                                            # the share of the suspension that met the filter
        U = q / plate_area(funnel)
        funnel.info['_U_last'] = U
    else:
        if dP_vac <= 0 or vs <= 0:
            return
        tau = DEWATER_TAU_S * (8.0e4 / dP_vac)
        S_after = S_INF + (S_now - S_INF) * math.exp(-dt / tau)
        f = (S_now - S_after) * hold_full / vl
        reach, U = 1.0, funnel.info.get('_U_last', 1e-4)
    if f <= 0:
        funnel.info['cake_S'] = S_after
        return
    parcel = take_fraction(funnel, liquid, min(1.0, f))
    classes = {}
    if paper:
        classes = P.filtrate_classes(world, funnel, reach, U, liquid, solid)
        for sid, cl in classes.items():
            parcel[sid] = parcel.get(sid, 0.0) + sum(cl.values())
    elif solid:
        P.sync(funnel, solid)
        taken = take_fraction(funnel, solid, 1.0)
        classes = P.debit(funnel, taken)
        parcel.update({k: parcel.get(k, 0.0) + v for k, v in taken.items()})
        if not funnel.info.get('_no_paper_reported'):
            funnel.info['_no_paper_reported'] = True
            world.event('quality', rule='filtered_without_paper', container=funnel.id)
    funnel.info['cake_S'] = S_after
    if flask is None:
        world.event('spill', container=funnel.id, verb='drain', reason='the funnel does not sit on a suction flask', spilled_kg=parcel)
        return
    flask.temperature_K = mix_temperature(flask, parcel, funnel.temperature_K)
    if classes:
        P.sync(flask)
    flask.put(parcel)
    P.credit(flask, classes)
    flask.info['settle_from'] = world.backend.now()                     # the filtrate stirs it as it runs in (settling clock)
    brim = flask.info.get('brim_capacity_m3') or (flask.capacity_m3 * 1.1 if flask.capacity_m3 else None)
    if brim and flask.fill_m3() > brim:
        lost = flask.take_liquid(flask.fill_m3() - brim)
        world.event('spill', container=flask.id, verb='filter', reason='the suction flask overflowed into the vacuum line',
                    spilled_kg=lost)


def scrape_recovery(world, src):
    liquid, solid, _ = src.phases()
    if src.family == 'round_bottom_flask':
        kind = 'narrow_neck'
    elif _volume(liquid) > 1e-9:
        kind = 'wet'
    else:
        kind = 'dry'
    mu, sd = RECOVERY[kind]
    return min(0.999, max(0.5, world.rng.gauss(mu, sd))), kind

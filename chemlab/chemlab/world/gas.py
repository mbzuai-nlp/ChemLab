"""Gas lines of the material world: sources, tubing, nodes, flow elements, vessels on the line, venting and
leaks.  API for other bridges: notes round5/api/gas.md (kept stable; additions only).

Model
-----
Gas lives in NODES.  A node is a set of PORTS joined together - by tubing the agent lays (``connect``), by internal joins an
owner declares (a flow-through cell, an open valve, the selected position of a stream selector) - and holds moles per species
in its volume (tubing, cells, the fixed lab lines of the cylinders, the headspace of every vessel in it), well mixed, at one
pressure (tubing resistance is neglected at laboratory flows: assumption, the pressure drop of 1 L/min of N2 through 1 m of
1.75 mm ID tubing is ~1 kPa by Hagen-Poiseuille, far below the 0.1-10 bar the lines run at).  Between nodes, ELEMENTS move gas
(mass-flow controllers, the CEM, the back-pressure controller, analyzer pumps, reactions): each registers a flow callback.
Some nodes are PINNED: a cylinder regulator or the H2 generator holds its outlet pressure and supplies what leaves; a vent, an
open tube end or an open vessel holds 1 atm and takes what is pushed in (an open end draws room air when a pump pulls on it).
A port nobody connected is an open end unless its owner says it is plugged.

Gas in a vessel is in the vessel's ledger (gas-phase species): headspace and dissolved together, the dissolved part booked in
``c.info['gas_dissolved_mol']`` and kept at Henry's-law equilibrium with the node.  Vapour of the liquid in a vessel is not a
ledger gas: the node gas above a liquid is held at saturation (Raoult over the liquid's mole fractions) and gas leaving the node
carries that vapour out of the liquid.

Data (cited) and assumptions (stated) are next to each constant below.
"""
import math

from . import substances as S
from .world import WorldError

R = S.R_J_MOL_K
P_ATM = S.P_ATM_PA

# ---------------------------------------------------------------------------------------------------------------- data
# Dry air by volume: N2 78.084 %, O2 20.946 %, Ar 0.934 % (U.S. Standard Atmosphere 1976, NOAA-S/T 76-1562, Table 3), CO2 0.042 %
# (NOAA GML global monthly mean 2024, ~420 ppm); normalised to 1.
_AIR = {'nitrogen': 0.78084, 'oxygen': 0.20946, 'argon': 0.00934, 'carbon_dioxide': 0.00042}
DRY_AIR = {k: v / sum(_AIR.values()) for k, v in _AIR.items()}

# Tubing the agent lays: 1/8 in. OD x 0.028 in. wall 316/316L SS seamless tubing (Swagelok SS-T2-S-028-20: Swagelok tubing catalog
# table, 1/8 in. x 0.028 in. wall; Fisher Scientific listing SST2S02820, read 2026-10-28); ID = OD - 2 x wall = 0.069 in. = 1.753 mm;
# 1 m per connection unless said otherwise (assumption: a bench run).
TUBE_ID_M = 0.069 * 0.0254
TUBE_AREA_M2 = math.pi / 4.0 * TUBE_ID_M ** 2
TUBE_DEFAULT_M = 1.0
# The fixed lab lines from the gas store (cylinders) and from the H2 generator to the point of use at a station: 10 m of 1/4 in. OD
# x 0.035 in. wall SS tubing (ID = OD - 2 x wall = 0.18 in. = 4.57 mm) - assumption: one run across a 10 m x 8 m lab (layout.py).
LAB_LINE_M = 10.0
LAB_LINE_ID_M = 0.18 * 0.0254
LAB_LINE_V_M3 = math.pi / 4.0 * LAB_LINE_ID_M ** 2 * LAB_LINE_M

# Cylinder regulator: Linde REDLINE C 200/2 two-stage, Art. 4461 chrome-plated brass, outlet 1-10 bar (data sheet p.1 article table),
# max primary 230 bar, flow coefficient Cv = 0.06 (p.3 technical data), 6 mm compression outlet (catalog types
# labware.gas_cylinder_*_200bar).  "Must not be used as a shut-off device" (p.3): the cylinder valve shuts off.
REG_MIN_GAUGE_PA, REG_MAX_GAUGE_PA = 1.0e5, 10.0e5
REG_CV = 0.06
# Choked flow through a valve of flow coefficient Cv (the standard gas valve-sizing form in US units, N2 = 1360, critical-flow
# factor 0.471; as used in valve makers' sizing guides):
# Q [scfh] = 0.471 x 1360 x Cv x P1 [psia] / sqrt(G T1 [R]) for P2 < P1/2; G = M / 28.96 (air); scfh at 60 F, 14.7 psia.
SCFH_MOL_S = 0.0283168 * 101560.0 / (R * 288.71) / 3600.0       # one standard cubic foot per hour in mol/s

# The fixed lab lines start full of their gas at 1 atm (assumption: kept connected and filled between uses).
PORT_V_M3 = 1.0e-7            # assumption: the internal volume of a fitting / port bore (~0.1 mL), so a plugged port is a dead end
ROBOT_CONNECT_S = 60.0        # assumption: fitting a tube between two compression fittings (two nuts, each tightened 3/4 turn past finger
                              # tight for 1/8 in. tube, 1-1/4 turns from 1/4 in. up - Swagelok tube fitting installation) takes about a minute
ROBOT_DISCONNECT_S = 30.0
ROBOT_VALVE_S = 10.0          # assumption: turning the cylinder handwheel two turns (catalog joint limit 0-4 pi rad) or the regulator knob
OVERPRESSURE_UNRATED_PA = 0.5e5   # assumption: an unrated laboratory glass vessel (screw cap, septum) is relieved/fails above ~0.5 bar g;
                                  # DWK DURAN laboratory bottles are not pressure vessels (the 'pressure plus' line is rated 1.5 bar)
HEADSPACE_MIN_FRACTION = 0.02 # assumption: a 'full' vessel still keeps ~2 % of its capacity as gas space under the cap
TAU_SPARGED_S, TAU_STIRRED_S, TAU_STILL_S = 20.0, 120.0, 1800.0
# Gas-liquid approach to Henry equilibrium, first order (assumption from kLa magnitudes: sparged / stirred lab vessels kLa ~0.01-0.1 1/s,
# a still liquid only by diffusion through its surface, hours); the timescale only matters within minutes of a pressure change.
FLAMMABLE = ('hydrogen', 'methane', 'carbon_monoxide', 'acetylene', 'ethane', 'propane', 'ethylene')
TOXIC = ('carbon_monoxide', 'nitric_oxide', 'ammonia', 'hydrogen_sulfide', 'sulfur_dioxide', 'chlorine')

HS_LIBRARY = S.REACTIONS_DIR / 'agilent_hs8697_headspace_library' / 'templates.json'

# Fittings the default lab keeps for gas work (not ledger containers: they hold no matter of their own beyond their bore).
# Tees: Swagelok SS-200-3, 316 SS union tee for 1/8 in. tube OD (Swagelok product page products.swagelok.com/en/c/tees/p/SS-200-3,
# read 2026-10-28); a free branch is closed with a Swagelok SS-200-C cap (assumption: the lab keeps its tees capped).  Bore volume:
# PORT_V_M3 per branch (assumption, ~0.1 mL).  Four tees; they go wherever the tubing goes (any station).
TEES = ('tee_1', 'tee_2', 'tee_3', 'tee_4')
# Gas washing heads: DWK DURAN GL 45 gas washing bottle head with filter disc, porosity 1 (100-160 um, ISO 4793 P160), hose olives
# 9 mm, as on DWK 257040101 'DURAN GL 45 Gas Washing Bottle, with filter disc, 500 mL' (DWK product listing, read 2026-10-28): it
# screws onto any DURAN GL 45 bottle (catalog fits 'gl45_bottle'); inlet tube to the frit at the bottom (gas_in, sparges), outlet
# from the headspace (gas_out).  Two in the fume hood.
WASH_HEAD = 'dwk_gl45_gas_washing_head'
WASH_HEADS_STOCK = {'fume_hood': 2}
H2_O2_WATCH = 0.01            # record hydrogen entering a node with >= 1 % O2 (evaluator; see _h2_into_air)
T_FILL_K = 288.15             # cylinder fills are stated at 15 C (chemlab/inventory.py _NIST_CYL: 288.15 K, 201.01 bar abs)
FIT_HEAD_S = 30.0             # assumption: unscrew / screw a GL 45 closure (as recap, layout.DURATION_S 15 s) plus seating the dip tube


# ---------------------------------------------------------------------------------------------------------------- helpers
def gas_species(sid, T_K=298.15):
    return S.known(sid) and S.ledger_phase(sid, T_K) == 'gas'


def _mol(kg, sid):
    return kg / S.molar_mass(sid)


def _add(d, sid, mol):
    if mol:
        v = d.get(sid, 0.0) + mol
        if v <= 1e-18:
            d.pop(sid, None)
        else:
            d[sid] = v


def _scale(d, f):
    return {k: v * f for k, v in d.items() if v * f > 0}


def _tot(d):
    return sum(d.values())


def _frac(d):
    t = _tot(d)
    return {k: v / t for k, v in d.items()} if t > 0 else {}


_HENRY = None


def _henry_table():
    global _HENRY
    if _HENRY is None:
        import json
        try:
            recs = json.loads(HS_LIBRARY.read_text(encoding='utf-8'))['templates']
        except Exception:                                                   # noqa: BLE001
            recs = []
        _HENRY = {r['substance_id']: r for r in recs}
    return _HENRY


def henry(sid, solvent='water', T_K=298.15):
    """(Hcp in mol m^-3 Pa^-1, source) for gas sid dissolving in the solvent at T, or (None, why).

    Water: Sander (2023) compilation v5.0.0 (Atmos. Chem. Phys. 23, 10901, doi:10.5194/acp-23-10901-2023) as stored in
    assets/reactions/agilent_hs8697_headspace_library (Hscp(T) = Hscp(298.15) exp(B (1/T - 1/298.15))).
    Hydrogen in methanol / ethanol: Hosseini et al. 2022 Eq. 12 as world/bridges_hcube.H2_X_PER_PA (mole fraction per Pa at 313 K,
    4 MPa) times the solvent's molar density."""
    if S.is_water(solvent):
        r = _henry_table().get(sid)
        if r is None:
            return None, 'no Henry constant in water for %s in the cited library' % sid
        h = float(r['henry_hscp_mol_m3_pa'])
        b = r.get('henry_temperature_coefficient_K')
        if b is not None:
            h *= math.exp(float(b) * (1.0 / T_K - 1.0 / 298.15))
        return h, 'Sander 2023 (water)'
    if sid == 'hydrogen':
        try:
            from .bridges_hcube import H2_X_PER_PA
        except Exception:                                                   # noqa: BLE001
            H2_X_PER_PA = {}
        if solvent in H2_X_PER_PA:
            return H2_X_PER_PA[solvent] * (S.density(solvent) or 800.0) / S.molar_mass(solvent), 'Hosseini 2022 (%s)' % solvent
    return None, 'no cited Henry constant for %s in %s' % (sid, solvent)


# the 80-step bisections below run for every stream() read (each gas bridge, every step); the
# answer depends only on the water partial pressure, so it is remembered per exact pw (same numbers, bounded memo).
_DEW_MEMO, _FROST_MEMO = {}, {}


def _memo(memo, pw, fn):
    v = memo.get(pw)
    if v is None:
        if len(memo) >= 8192:
            memo.clear()
        v = memo[pw] = fn(pw)
    return v


def dew_point_K(y_water, p_pa):
    """Temperature (K) at which water vapour of mole fraction y_water at total pressure p_pa saturates over liquid water
    (substances.vapor_pressure, NIST Antoine); None when dry.  Below 273.15 K this is the dew point over supercooled water."""
    pw = (y_water or 0.0) * p_pa
    if pw <= 1e-6:
        return None
    return _memo(_DEW_MEMO, pw, _dew_point_pw)


def _dew_point_pw(pw):
    lo, hi = 150.0, 500.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (S.vapor_pressure('water', mid) or 0.0) > pw:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def frost_point_K(y_water, p_pa):
    """Frost point (K) over ice (substances.ice_vapor_pressure, Murphy & Koop 2005 Eq. 7); the dew point above 273.15 K."""
    pw = (y_water or 0.0) * p_pa
    if pw <= 1e-6:
        return None
    if pw >= S.ice_vapor_pressure(273.16):
        return dew_point_K(y_water, p_pa)
    return _memo(_FROST_MEMO, pw, _frost_point_pw)


def _frost_point_pw(pw):
    lo, hi = 110.0, 273.16
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if S.ice_vapor_pressure(mid) > pw:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def humid_air(T_K, rh):
    """Room air with relative humidity rh at T: dry-air composition plus water vapour (mole fractions, 1 atm)."""
    yw = max(0.0, min(1.0, rh)) * (S.vapor_pressure('water', T_K) or 0.0) / P_ATM
    out = {k: v * (1.0 - yw) for k, v in DRY_AIR.items()}
    if yw > 0:
        out['water'] = yw
    return out


# ---------------------------------------------------------------------------------------------------------------- vessels
def _liquid_mol_fractions(c):
    liquid, _, _ = c.phases()
    mol = {sid: kg / S.molar_mass(sid) for sid, kg in liquid.items() if not gas_species(sid, c.temperature_K)}
    return _frac(mol), liquid


DILUTE_X = 0.02                   # a solute below 2 mol % in a liquid that is >= 90 mol % water counts as dilute: Henry's law (assumption)


def vapour_pressures(c):
    """{sid: Pa} of the volatile liquid species above container c's liquid; empty when dry.  Raoult (x_i p_sat,i(T)) in general; a
    dilute solute in water with a cited Henry constant (Sander 2023, henry()) by Henry's law, p_i = c_i / Hcp(T) - Raoult would put
    toluene or ethyl acetate in water hundreds of times too low (their infinite-dilution activity coefficients are large)."""
    x, liquid = _liquid_mol_fractions(c)
    out = {}
    if c.info.get('frozen'):
        return out
    aqueous = x.get('water', 0.0) >= 0.9
    v_l = liquid_volume_m3(c) if aqueous else 0.0
    for sid, xi in x.items():
        if S.boiling_point(sid) is None:
            continue
        if aqueous and sid != 'water' and xi < DILUTE_X and v_l > 0:
            h, _ = henry(sid, 'water', c.temperature_K)
            if h:
                out[sid] = (liquid[sid] / S.molar_mass(sid) / v_l) / h
                continue
        ps = S.vapor_pressure(sid, c.temperature_K)
        if ps:
            out[sid] = xi * ps
    tot = sum(out.values())
    if tot > 0.95 * P_ATM * 10:            # far above any line pressure: a boiling liquid; keep it bounded
        out = _scale(out, 0.95 * P_ATM * 10 / tot)
    return out


def liquid_volume_m3(c):
    liquid, _, _ = c.phases()
    return sum(kg / (S.density(sid) or 1000.0) for sid, kg in liquid.items() if not gas_species(sid, c.temperature_K))


def headspace_volume_m3(c):
    cap = c.capacity_m3 or 1e-5
    cond = 0.0
    liquid, solid, _ = c.phases()
    for sid, kg in list(liquid.items()) + list(solid.items()):
        if not gas_species(sid, c.temperature_K):
            cond += kg / (S.density(sid) or 1000.0)
    return max(cap - cond, HEADSPACE_MIN_FRACTION * cap)


def _ledger_gas_mol(c):
    return {sid: kg / S.molar_mass(sid) for sid, kg in c.masses.items() if gas_species(sid, c.temperature_K)}


def _dissolved(c):
    d = c.info.get('gas_dissolved_mol')
    if d is None:
        d = c.info['gas_dissolved_mol'] = {}
    led = _ledger_gas_mol(c)
    for sid in list(d):
        if led.get(sid, 0.0) <= 0:
            d.pop(sid)
        elif d[sid] > led[sid]:
            d[sid] = led[sid]
    return d


def headspace(world, c):
    """The gas above (and in) container c: {'p_pa', 'T_K', 'V_m3', 'n_mol' (headspace), 'y' (incl. vapour), 'dissolved_mol',
    'vapour_pa'}.  An open container is at 1 atm."""
    T = c.temperature_K
    V = headspace_volume_m3(c)
    led = _ledger_gas_mol(c)
    diss = dict(_dissolved(c))
    n = {sid: max(0.0, m - diss.get(sid, 0.0)) for sid, m in led.items()}
    n = {k: v for k, v in n.items() if v > 0}
    vap = vapour_pressures(c)
    closed = bool(c.closure and c.cap == 'on')
    if closed:
        p_gas = _tot(n) * R * T / V
        if not c.info.get('gas_air_added_kg') and not c.info.get('gas_adapter'):
            p_gas += P_ATM                  # the lab air closed in with the cap (not booked in the ledger until it joins a line)
        p = p_gas + sum(vap.values())
    else:
        p = P_ATM
    comp = dict(n)
    for sid, pv in vap.items():
        comp[sid] = comp.get(sid, 0.0) + pv * V / (R * T)
    return {'p_pa': p, 'T_K': T, 'V_m3': V, 'n_mol': n, 'y': _frac(comp), 'dissolved_mol': diss, 'vapour_pa': vap,
            'closed': closed}


def equilibrate(world, c, dt, tau_s=None):
    """Move gas between the headspace and the liquid of a closed container toward Henry's-law equilibrium (not for a container on
    the network: the network does it).  Returns {sid: mol dissolved (+) or released (-)}."""
    liquid_v = liquid_volume_m3(c)
    if liquid_v <= 0:
        return {}
    hs = headspace(world, c)
    tau = tau_s or (TAU_STIRRED_S if c.stirred else TAU_STILL_S)
    f = 1.0 - math.exp(-dt / tau)
    solvent = _main_solvent(c)
    diss = _dissolved(c)
    out = {}
    V, T = hs['V_m3'], hs['T_K']
    for sid in set(hs['n_mol']) | set(diss):
        h, _ = henry(sid, solvent, T)
        if h is None:
            continue
        tot = hs['n_mol'].get(sid, 0.0) + diss.get(sid, 0.0)
        # equilibrium split of tot between gas (pV/RT) and liquid (h p V_liq): p = tot / (V/RT + h V_liq)
        p_eq = tot / (V / (R * T) + h * liquid_v)
        d_eq = h * p_eq * liquid_v
        d_new = diss.get(sid, 0.0) + (d_eq - diss.get(sid, 0.0)) * f
        out[sid] = d_new - diss.get(sid, 0.0)
        diss[sid] = max(0.0, min(tot, d_new))
    return out


def _main_solvent(c):
    liquid, _, _ = c.phases()
    liq = {sid: kg for sid, kg in liquid.items() if not gas_species(sid, c.temperature_K) and S.boiling_point(sid)}
    return max(liq, key=liq.get) if liq else 'water'


# ---------------------------------------------------------------------------------------------------------------- objects
class Port:
    def __init__(self, pid, *, about, kind='port', station=None, volume_m3=0.0, container=None, dip=False, open_end=True,
                 remote=False, owner=None):
        self.id = pid
        self.owner = owner or pid.split(':', 1)[0]
        self.name = pid.split(':', 1)[1] if ':' in pid else ''
        self.about, self.kind, self.station = about, kind, station
        self.volume_m3 = float(volume_m3 or 0.0)
        self.container = container          # container id for kind 'vessel'
        self.dip = bool(dip)
        self.open_end = bool(open_end)
        self.remote = bool(remote)          # a fixed lab line: connectable from any station
        self.n = {}                         # gas in this port's own volume (mol)
        self.cond = {}                      # condensate in it (mol)
        self.T_K = None


class Connection:
    def __init__(self, cid, a, b, length_m, by, t):
        self.id, self.a, self.b, self.length_m, self.by, self.t = cid, a, b, float(length_m), by, t
        self.volume_m3 = TUBE_AREA_M2 * self.length_m
        self.n = {}
        self.cond = {}
        self.leak = 0.0                     # leak conductance mol/(s Pa) (evaluator-set fault), at the fitting on port `leak_at`
        self.leak_at = b
        self.T_K = None


class Source:
    """A pinned pressure source at one port (pressure() None = shut: the port is a dead end)."""
    max_flow_mol_s = None

    def __init__(self, pid, about):
        self.pid, self.about = pid, about
        self.supplied = {}

    def pressure(self, net):
        return None

    def composition(self, net):
        return {}

    def supply(self, net, mol):
        """Deliver mol of gas (its composition); returns {sid: mol} delivered (less when empty)."""
        y = self.composition(net)
        out = {k: v * mol for k, v in y.items()}
        for k, v in out.items():
            _add(self.supplied, k, v)
        return out


class Cylinder(Source):
    """A gas cylinder of the inventory with its two-stage regulator (Linde C 200/2, Art. 4461: 1-10 bar g)."""

    def __init__(self, rec, net):
        cid = rec['id']
        super().__init__('%s:outlet' % cid, 'outlet of the two-stage regulator of %s (Linde REDLINE C 200/2, 1-10 bar)' % cid)
        self.id = cid
        self.type = rec.get('type')
        t = str(self.type)
        cat = net.world.catalog().get(t) or net.world.catalog().get('labware.gas_' + t) or {}
        self.V = float(cat.get('water_capacity_m3') or (0.01 if '10l' in str(self.type) else 0.05))
        self.n = {}
        for it in rec.get('contents') or []:
            am = it.get('amount') or {}
            if am.get('unit') == 'mol' and S.known(it.get('substance', '')):
                _add(self.n, it['substance'], float(am['value']))
        self.n0 = dict(self.n)
        if rec.get('remaining_mol'):            # chemlab/lab_inventory.py: the fill is the record, what is left comes from its state
            self.n = {k: float(v) for k, v in rec['remaining_mol'].items() if S.known(k)}
        self.grade = '; '.join(sorted({str(it.get('grade')) for it in rec.get('contents') or [] if it.get('grade')}))
        self.label = rec.get('label') if isinstance(rec.get('label'), str) else None   # gasan A4): a task cylinder's own label wins over the gas list; L6: 'label: true' in a lab inventory is only a has-a-label flag
        self.location = dict(rec.get('location') or {})
        self.feeds = list(rec.get('connected_to') or rec.get('for') or [])
        # L6 round 'spares': what the cylinder is really piped to.  A capped spare (no connected_to, only the use it is kept `for`)
        # gives no gas until someone connects it; a live lab's lines take only these (supply_line, bridges_quant.GasFeed)
        self.connected = list(rec.get('connected_to') or [])
        self.valve_open = False
        self.set_gauge_pa = 0.0             # regulator knob backed off (unloaded): no outlet pressure
        self.kind = ('liquefied' if 'carbon_dioxide' in self.n else 'dissolved' if 'acetylene' in self.n else 'compressed')
        # compressibility at the fill: a full cylinder holds n0 at its service pressure (catalog service_pressure_pa, 200 bar gauge)
        # filled at 15 C (the inventory's fills: NIST SRD 69 densities at 288.15 K and 201.01 bar abs, chemlab/inventory.py
        # CYL_SOURCE_BY_ID); Z(n) = 1 + (Z_fill - 1) n / n0 between empty and full (second-virial form, Z - 1 proportional to the
        # density; assumption).  So a full argon, methane or nitrogen cylinder reads ~200 bar, not the ideal-gas 219 / 257 bar.
        p_fill = float(cat.get('service_pressure_pa') or 2.0e7) + P_ATM
        n0 = _tot(self.n0)
        self.z_fill = p_fill * self.V / (n0 * R * T_FILL_K) if n0 > 0 else 1.0

    def T(self, net):
        return net.world.ambient_K

    def p_pa(self, net):
        """Cylinder pressure (abs).  Compressed gas: Z(n) n R T / V with Z anchored at the fill (__init__).  A liquefied (CO2) or dissolved (acetylene) cylinder holds its
        vapour pressure until nearly empty: CO2 5.73 MPa at 293.15 K (NIST WebBook, CO2 saturation properties); acetylene in acetone
        taken as 1.5 MPa (assumption, the order of the settled pressure of a full cylinder)."""
        n = _tot(self.n)
        n0 = _tot(self.n0) or 1.0
        z = 1.0 + (self.z_fill - 1.0) * n / n0 if self.kind == 'compressed' else 1.0
        ideal = z * n * R * self.T(net) / self.V
        if self.kind == 'liquefied':
            return min(ideal, 5.73e6)
        if self.kind == 'dissolved':
            return min(ideal, 1.5e6)
        return ideal

    def pressure(self, net):
        if not self.valve_open or self.set_gauge_pa <= 0 or _tot(self.n) <= 0:
            return None
        return min(self.p_pa(net), P_ATM + self.set_gauge_pa)

    def composition(self, net):
        return _frac(self.n)

    def max_flow(self, net):
        """Choked flow through the regulator (Cv 0.06) at its outlet pressure, mol/s."""
        p1 = self.pressure(net)
        if p1 is None:
            return 0.0
        y = self.composition(net)
        M = sum(y.get(k, 0.0) * S.molar_mass(k) for k in y) or 0.028
        G = M / 0.02896
        T_R = self.T(net) * 1.8
        q_scfh = 0.471 * 1360.0 * REG_CV * (p1 / 6894.757) / math.sqrt(G * T_R)
        return q_scfh * SCFH_MOL_S

    def supply(self, net, mol):
        mol = min(mol, _tot(self.n))
        y = self.composition(net)
        out = {k: v * mol for k, v in y.items()}
        for k, v in out.items():
            _add(self.n, k, -v)
            _add(self.supplied, k, v)
        return out


class FnSource(Source):
    """A source whose pressure and composition a bridge supplies (the H2 generator)."""

    def __init__(self, pid, about, pressure_fn, composition, on_supply=None):
        super().__init__(pid, about)
        self._p, self._y, self._on = pressure_fn, dict(composition), on_supply

    def pressure(self, net):
        return self._p(net)

    def composition(self, net):
        return dict(self._y)

    def supply(self, net, mol):
        out = super().supply(net, mol)
        if self._on is not None:
            self._on(net, out)
        return out


# ---------------------------------------------------------------------------------------------------------------- the network
def network(world):
    net = getattr(world, 'gas', None)
    if net is None:
        net = GasNetwork(world)
        world.gas = net
    return net


class GasNetwork:
    def __init__(self, world):
        self.world = world
        self.ports = {}
        self.connections = {}
        self.joins = {}                     # key -> [a, b, open]
        self.sources = {}                   # pid -> Source
        self.cylinders = {}
        self.flows = {}                     # key -> callable(net, dt) -> [move]
        self.afters = {}                    # key -> callable(net, dt), end of each tick
        self.draws = {}                     # key -> dict(pid, rate, exhaust, last, total)
        self.log = []                       # (t, kind, from, to, {sid: mol}) evaluator
        self.vented = {}                    # (where, station) -> {sid: mol}
        self.leaked = {}                    # connection id -> {sid: mol}
        self.leak_rate = {}                 # connection id -> {sid: mol/s} last step (negative: drawn in below 1 atm)
        self.leaked_in = {}                 # connection id -> {sid: mol} drawn in through the leak (node below 1 atm)
        self.spray = {}                     # connection id -> {sid: y} gas around the fitting (a helium spray), else room air
        self.air_added = {}                 # {sid: mol} lab air that entered lines / vessels (open ends, vessels joining)
        self.spray_in = {}                  # {sid: mol} spray gas a leak drew in (evaluator books, test_mass_balance)
        self.condensed = {}                 # {sid: mol} total condensed in lines
        self.bubbled = {}                   # {sid: mol} vapour gas bubbling through a vessel's liquid took out of it
        self.h2_into_air = []               # [{'t', 'node', 'vessels', 'o2_max', 'h2_mol', 'p_pa'}] hydrogen into a node with >= 1 % O2
        self._flags = set()                 # (rule, where) safety events already raised
        self._nodes = None
        self._node_of = {}
        self._seq = 0
        self._last_t = None
        self._last_flow_in = {}             # node key -> {sid: mol} entering over the last step
        self._links = []                    # (vessel port, vessel node, line node, connection id, dip) equalization links
        self._sparged_now = set()
        self._last_dt = 1.0
        self._moving = False
        self._load_cylinders()
        self.add_port('hood_exhaust:in', about='fume-hood exhaust spigot (vents to the hood exhaust duct, 1 atm)', kind='vent',
                      station='fume_hood')
        for t in TEES:
            for br in ('a', 'b', 'c'):
                self.add_port('%s:%s' % (t, br), about='Swagelok SS-200-3 union tee (1/8 in.), branch %s (capped when free)' % br,
                              open_end=False, remote=True)
            self.join('%s:a' % t, '%s:b' % t, 'tee:%s:ab' % t)
            self.join('%s:a' % t, '%s:c' % t, 'tee:%s:ac' % t)
        self.heads_free = dict(WASH_HEADS_STOCK)

    # ------------------------------------------------------------------ set-up
    def _load_cylinders(self):
        try:
            from .. import inventory as INV
            inv = INV.resolve(self.world.backend.config) or {}
        except Exception:                                                   # noqa: BLE001 - a lab without an inventory
            inv = {}
        self.live = inv.get('live')         # chemlab/lab_inventory.py (opt-in L6): instrument inlets draw from the lab's supply lines
        self.lines = {}                     # (instrument id, medium) -> SupplyLine (live only; supply_line())
        self.generators = {}                # generator id -> HydrogenGenerator (live only)
        for rec in inv.get('containers') or []:
            if rec.get('storage_class') != 'compressed_gas' or 'cylinder' not in str(rec.get('type', '')):
                continue
            self.add_cylinder(rec)
        if self.live:
            self._load_drops()

    def _load_drops(self):
        """L6 round 'pou': the lab's point-of-use regulators (DropRegulator) and the first-stage panels that set its header
        cylinders (pou_regulators.json beside the lab inventory; no file: none)."""
        import json
        import re
        from pathlib import Path
        from . import layout as L
        self.drops, self.drop_alias, self.header_alias = {}, {}, {}
        p = (self.live or {}).get('inventory')
        f = Path(p).with_name('pou_regulators.json') if p else None
        try:
            d = json.loads(f.read_text(encoding='utf-8')) if f is not None and f.exists() else {}
        except Exception:                                                     # noqa: BLE001 - a broken file: no drops
            d = {}
        for cid, h in (d.get('header_regulators') or {}).items():
            c = self.cylinders.get(cid)
            if c is not None and h.get('range_bar_g'):
                c.header_reg = dict(h)
                c.reg_range = (float(h['range_bar_g'][0]) * 1e5, float(h['range_bar_g'][1]) * 1e5)
                if h.get('site'):
                    self.header_alias[h['site']] = cid
                hp = h.get('product') or {}
                if c.pid in self.ports:                       # the header's regulator is the panel's (lab 5: S 201), not a C 200/2
                    self.ports[c.pid].about = ('outlet of the supply panel %s of %s (%s %s, %g-%g bar), the %s header; its fixed lab line '
                                               'reaches every station' % (h.get('site'), cid, str(hp.get('maker') or '').replace(' (HiQ REDLINE)', ' HiQ'),
                                                                          str(hp.get('model') or h.get('slug')).split(' supply panel')[0],
                                                                          c.reg_range[0] / 1e5, c.reg_range[1] / 1e5, cid))
        for rid, r in (d.get('regulators') or {}).items():
            if r.get('capped') or not r.get('serves'):
                continue
            dr = DropRegulator(rid, r, self)
            if not dr.header:
                continue
            self.drops[rid] = dr
            for a in dr.alias:
                self.drop_alias[a] = rid
            model = dr.serves[0] if dr.serves else re.sub(r'_\d{2}$', '', dr.units[0])
            st = L.station_of_instrument(model) if model else None
            ln = (r.get('outlet_line') or {}).get('length_m')
            vol = math.pi / 4.0 * LAB_LINE_ID_M ** 2 * float(ln) if ln else PORT_V_M3
            self.add_port(dr.pid, about=dr.about, kind='source', station=st, volume_m3=vol)
            self.sources[dr.pid] = dr
            self.ports[dr.pid].n = {k: v * P_ATM * vol / (R * self.world.ambient_K) for k, v in dr.composition(self).items()}
        self._nodes = None

    def drop(self, rid):
        """The point-of-use regulator named rid (its id or its 3D regulator item), or None."""
        drops = getattr(self, 'drops', None) or {}
        return drops.get(rid) or drops.get((getattr(self, 'drop_alias', None) or {}).get(rid))

    def drop_for(self, iid, medium):
        for d in (getattr(self, 'drops', None) or {}).values():
            if iid in d.serves and d.medium == medium:
                return d
        return None

    def add_cylinder(self, rec):
        """Register one gas cylinder from an inventory-format record (id, type, contents with mol amounts, location, storage_class
        compressed_gas) - the default inventory's at creation, a task world's later (added v1.1).  Returns the Cylinder (None when it
        holds no known gas)."""
        cyl = Cylinder(rec, self)
        if not cyl.n:
            return None
        self.cylinders[cyl.id] = cyl
        self.add_port(cyl.pid, about=cyl.about + '; its fixed lab line reaches every station', kind='source', remote=True,
                      volume_m3=LAB_LINE_V_M3, station=self.world.station_of(cyl.location) if cyl.location else 'storage')
        self.sources[cyl.pid] = cyl
        p = self.ports[cyl.pid]
        p.n = {k: v * P_ATM * LAB_LINE_V_M3 / (R * self.world.ambient_K) for k, v in cyl.composition(self).items()}
        self._nodes = None
        return cyl

    def add_port(self, pid, *, about, kind='port', station=None, volume_m3=0.0, container=None, dip=False, open_end=True,
                 remote=False):
        if pid in self.ports:
            return self.ports[pid]
        p = Port(pid, about=about, kind=kind, station=station, volume_m3=volume_m3, container=container, dip=dip,
                 open_end=open_end, remote=remote)
        if kind == 'port' and p.volume_m3 <= 0:
            p.volume_m3 = PORT_V_M3
        if p.volume_m3 > 0 and kind not in ('vessel', 'source'):
            p.n = {k: v * P_ATM * p.volume_m3 / (R * self.world.ambient_K)
                   for k, v in humid_air(self.world.ambient_K, self.world.ambient_rh).items()}
            for k, v in p.n.items():
                _add(self.air_added, k, v)
        self.ports[pid] = p
        self._nodes = None
        return p

    def add_source(self, pid, *, about, pressure, composition, on_supply=None, station=None, remote=False, volume_m3=0.0):
        """A bridge's pinned source (pressure: callable(net) -> Pa abs or None when shut)."""
        self.add_port(pid, about=about, kind='source', station=station, remote=remote, volume_m3=volume_m3)
        self.sources[pid] = FnSource(pid, about, pressure, composition, on_supply)
        return self.sources[pid]

    def join(self, a, b, key, open=True):
        self.joins[key] = [a, b, bool(open)]
        self._nodes = None

    def set_join(self, key, open):
        j = self.joins.get(key)
        if j is not None and j[2] != bool(open):
            j[2] = bool(open)
            self._nodes = None

    def add_volume(self, pid, volume_m3):
        p = self.ports[pid]
        add = float(volume_m3)
        p.volume_m3 += add
        for k, v in humid_air(self.world.ambient_K, self.world.ambient_rh).items():
            m = v * P_ATM * add / (R * self.world.ambient_K)
            _add(p.n, k, m)
            _add(self.air_added, k, m)

    def add_flow(self, key, fn):
        """fn(net, dt) -> [move]; a move is {'src': pid|None, 'dst': pid|None, 'mol': total|None, 'species': {sid: mol}|None,
        'p_max': Pa|None (the destination is not filled above it), 'kind': text}.  src None = from outside (species given);
        dst None = out of the lab (vented at the src port's station)."""
        self.flows[key] = fn

    def remove_flow(self, key):
        self.flows.pop(key, None)

    def add_after(self, key, fn):
        """fn(net, dt) runs at the end of every tick, after the moves, pins, leaks and vessels (added v1.1): a bridge hands its
        runtime the line state the step ended with (e.g. the back-pressure controller's upstream pressure)."""
        self.afters[key] = fn

    def add_draw(self, pid, rate, *, exhaust=None, key=None):
        key = key or pid
        self.draws[key] = {'pid': pid, 'rate': rate, 'exhaust': exhaust, 'last': {}, 'total': {}}
        return key

    def remove_draw(self, key):
        self.draws.pop(key, None)

    def drawn(self, key):
        d = self.draws.get(key)
        return {'mol': dict(d['last']), 'total': dict(d['total'])} if d else None

    # ------------------------------------------------------------------ topology
    def _parent(self, par, x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def nodes(self):
        """{node key: {'ports': [...], 'conns': [...], 'vessels': [cid ...]}} (cached until the topology changes)."""
        if self._nodes is not None:
            return self._nodes
        par = {p: p for p in self.ports}

        def union(a, b):
            ra, rb = self._parent(par, a), self._parent(par, b)
            if ra != rb:
                par[rb] = ra
        links = []
        for c in self.connections.values():
            if c.a in par and c.b in par:
                va, vb = self.ports[c.a].kind == 'vessel', self.ports[c.b].kind == 'vessel'
                if va or vb:                         # a vessel's headspace is its own node: linked to the tube by equalization
                    links.append((c.a if va else c.b, c.b if va else c.a, c.id))
                else:
                    union(c.a, c.b)
        for a, b, op in self.joins.values():
            if op and a in par and b in par:
                union(a, b)
        groups = {}
        for p in self.ports:
            groups.setdefault(self._parent(par, p), []).append(p)
        out, node_of = {}, {}
        for _, members in groups.items():
            key = min(members)
            for m in members:
                node_of[m] = key
        for _, members in groups.items():
            key = min(members)
            vessels = sorted({self.ports[m].container for m in members if self.ports[m].kind == 'vessel' and self.ports[m].container})
            conns = []
            for c in self.connections.values():
                home = c.a if self.ports.get(c.a) is not None and self.ports[c.a].kind != 'vessel' else c.b
                if home in members:
                    conns.append(c.id)
            out[key] = {'ports': sorted(members), 'conns': sorted(conns), 'vessels': vessels}
        # equalization links: (vessel port, line port, connection id), the tube's gas on the line side
        self._links = [(vp, node_of[vp], node_of[lp], cid, self.ports[vp].dip) for vp, lp, cid in links]
        self._nodes, self._node_of = out, node_of
        return out

    def _linked_group(self, key):
        """The node keys joined to node `key` through vessel equalization links (transitively), key included."""
        self.nodes()
        out, todo = {key}, [key]
        while todo:
            k = todo.pop()
            for _, kv, kl, _, _ in self._links:
                for x, y in ((kv, kl), (kl, kv)):
                    if x == k and y not in out:
                        out.add(y)
                        todo.append(y)
        return out

    def _equalize(self, flow_in, passes=3):
        """Zero-resistance tubing between a vessel's headspace and its line: after the moves, gas goes from the higher-pressure side
        to the lower until both stand at one pressure (the source side's composition: a vessel gives its headspace gas with its
        saturated vapour, taken from its liquid).  A pinned side holds its pressure (a source refills, a vent relieves after)."""
        self.nodes()
        moved = False
        for _ in range(passes):
            for vp, kv, kl, cid, dip in self._links:
                a, b = self.state(kv), self.state(kl)
                if a['vt'] <= 0 or b['vt'] <= 0 or abs(a['p_pa'] - b['p_pa']) <= 1e-6 * max(a['p_pa'], b['p_pa']):
                    continue
                hi, lo = (a, b) if a['p_pa'] > b['p_pa'] else (b, a)
                if hi['pinned'] and lo['pinned']:
                    continue
                if lo['pinned'] == 'source':
                    continue                         # no backflow into a regulator / generator outlet: the hose stays as it is
                if lo['pinned'] == 'vent':
                    p_eq = P_ATM
                    d = (hi['p_pa'] - p_eq) * hi['vt'] / R
                elif hi['pinned'] == 'source':
                    srcpin, _ = self._pin(self.nodes()[hi['key']])
                    p_eq = srcpin[2] if srcpin else hi['p_pa']     # fill toward the source's own pressure
                    d = (p_eq - lo['p_pa']) * lo['vt'] / R
                else:
                    p_eq = (_tot(hi['comp_mol']) + _tot(lo['comp_mol'])) * R / (hi['vt'] + lo['vt'])
                    d = (hi['p_pa'] - p_eq) * hi['vt'] / R
                if d <= 1e-15:
                    continue
                if hi['pinned'] == 'source' and _tot(hi['comp_mol']) < d:
                    srcpin, _ = self._pin(self.nodes()[hi['key']])
                    self._put_into_node(hi['key'], srcpin[1].supply(self, d - _tot(hi['comp_mol']) + 1e-12), hi)
                got = self._take_from_node(hi['key'], mol=d)
                if got and not self._put_into_node(lo['key'], got):
                    self._vent(vp, got, 'equalize')
                if got:
                    moved = True
                    for k, v in got.items():
                        _add(flow_in.setdefault(lo['key'], {}), k, v)
                    if lo['key'] == kv and dip:
                        self._sparged_now.add(kv)
        return moved

    def node_of(self, pid):
        self.nodes()
        if pid not in self._node_of:
            raise WorldError('UNKNOWN_PORT', 'no gas port %r in this lab.' % pid, 'see `chemlab robot lines`.')
        return self._node_of[pid]

    def connected(self, pid):
        return any(pid in (c.a, c.b) for c in self.connections.values())

    def connection_at(self, pid):
        for c in self.connections.values():
            if pid in (c.a, c.b):
                return c
        return None

    # ------------------------------------------------------------------ node state
    def _members(self, node):
        """[(kind, obj, V_m3, T_K)] of a node (ports with volume, connections, vessels)."""
        amb = self.world.ambient_K
        out = []
        for pid in node['ports']:
            p = self.ports[pid]
            if p.kind != 'vessel' and p.volume_m3 > 0:
                out.append(('port', p, p.volume_m3, p.T_K or amb))
        for cid in node['conns']:
            c = self.connections[cid]
            out.append(('conn', c, c.volume_m3, c.T_K or amb))
        for cid in node['vessels']:
            c = self.world.containers.get(cid)
            if c is not None:
                out.append(('vessel', c, headspace_volume_m3(c), c.temperature_K))
        return out

    def _pin(self, node):
        """('source', Source, p) | ('vent', where, P_ATM) | None, and whether a vent also sits in a source node."""
        src, vent = None, None
        for pid in node['ports']:
            p = self.ports[pid]
            s = self.sources.get(pid)
            if s is not None:
                pr = s.pressure(self)
                if pr is not None and (src is None or pr > src[2]):
                    src = ('source', s, pr)
            if p.kind == 'vent':
                vent = vent or ('vent', pid, P_ATM)
            elif p.kind == 'vessel':
                c = self.world.containers.get(p.container)
                if c is not None and not (c.closure and c.cap == 'on'):
                    vent = vent or ('vent', pid, P_ATM)
            elif p.kind in ('port', 'vessel') and p.open_end and not self.connected(pid) and s is None:
                vent = vent or ('vent', pid, P_ATM)
        return src, vent

    def _gas(self, node, members=None):
        """Explicit gas moles of a node {sid: mol} (ports + connections + vessel headspaces, without vessel vapour)."""
        tot = {}
        for kind, obj, V, T in (members if members is not None else self._members(node)):
            if kind == 'vessel':
                diss = _dissolved(obj)
                for sid, m in _ledger_gas_mol(obj).items():
                    _add(tot, sid, max(0.0, m - diss.get(sid, 0.0)))
            else:
                for sid, m in obj.n.items():
                    _add(tot, sid, m)
        return tot

    def _vapour(self, node, members):
        """{sid: Pa} vapour pressure the liquid of the node's vessels imposes (the wettest vessel's, by species: the max)."""
        out = {}
        for kind, obj, V, T in members:
            if kind == 'vessel':
                for sid, pv in vapour_pressures(obj).items():
                    out[sid] = max(out.get(sid, 0.0), pv)
        return out

    def _vt(self, members):
        return sum(V / T for _, _, V, T in members if V > 0)

    def state(self, key):
        node = self.nodes()[key]
        members = self._members(node)
        vt = self._vt(members)
        gas = self._gas(node, members)
        vap = self._vapour(node, members)
        comp = dict(gas)
        # vapour held in the vessels' headspaces (implicit, from their liquid)
        for kind, obj, V, T in members:
            if kind == 'vessel':
                for sid, pv in vapour_pressures(obj).items():
                    _add(comp, sid, pv * V / (R * T))
        src, vent = self._pin(node)
        if vt > 0:
            p = _tot(comp) * R / vt
        else:
            p = None
        if src is not None and vent is not None:
            p = P_ATM                       # an open line: the regulator cannot hold its pressure against the vent
        elif src is not None:
            p = src[2] if p is None or p < src[2] else p
        elif vent is not None:
            p = P_ATM
        T = (sum(V for _, _, V, _ in members) / vt) if vt > 0 else self.world.ambient_K
        return {'key': key, 'p_pa': p if p is not None else P_ATM, 'T_K': T, 'V_m3': sum(V for _, _, V, _ in members),
                'n_mol': gas, 'comp_mol': comp, 'y': _frac(comp), 'vapour_pa': vap,
                'pinned': 'source' if src else ('vent' if vent else None), 'members': members, 'vt': vt}

    # ------------------------------------------------------------------ public reads
    def _stream_y(self, key, st):
        y = st['y']
        if not y and st['pinned'] == 'source':
            src, _ = self._pin(self.nodes()[key])
            y = src[1].composition(self)
        if not y and st['pinned'] == 'vent':
            y = humid_air(self.world.ambient_K, self.world.ambient_rh)
        return y

    def stream(self, pid):
        key = self.node_of(pid)
        st = self.state(key)
        y = self._stream_y(key, st)
        fin = self._last_flow_in.get(key) or {}
        yw = y.get('water', 0.0)
        return {'p_pa': st['p_pa'], 'T_K': st['T_K'], 'y': y, 'n_mol': st['n_mol'], 'V_m3': st['V_m3'],
                'flow_in_mol_s': _tot(fin) / self._last_dt if self._last_dt else 0.0, 'flow_in_y': _frac(fin),
                'pinned': st['pinned'], 'connected': self.connected(pid) or any(
                    a == pid or b == pid for a, b, op in self.joins.values() if op), 'node': key,
                'dew_point_K': dew_point_K(yw, st['p_pa']), 'frost_point_K': frost_point_K(yw, st['p_pa'])}

    def pressure(self, pid):                     # = stream(pid)['p_pa'] / ['y'] without the rest of the stream
        return self.state(self.node_of(pid))['p_pa']

    def composition(self, pid):
        key = self.node_of(pid)
        return self._stream_y(key, self.state(key))

    def cylinder(self, cyl_id):
        c = self.cylinders.get(cyl_id)
        if c is None:
            raise WorldError('UNKNOWN_CYLINDER', 'no gas cylinder %r in this lab.' % cyl_id,
                             'cylinders: %s' % ', '.join(sorted(self.cylinders)))
        return c

    # ------------------------------------------------------------------ moving gas now (evaluator / bridges)
    def _take_from_node(self, key, mol=None, species=None, st=None):
        """Remove gas from a node now: `mol` total in the node's composition, or `species` {sid: mol}.  Vapour beyond what the
        lines hold comes out of the vessels' liquid.  Returns {sid: mol} taken."""
        st = st or self.state(key)
        comp = st['comp_mol']
        if species is None:
            tot = _tot(comp)
            if tot <= 0 or not mol:
                return {}
            want = _scale(comp, min(1.0, mol / tot))
        else:
            want = {k: min(v, comp.get(k, 0.0)) for k, v in species.items() if v > 0}
        got = {}
        members = st['members']
        for sid, w in want.items():
            left = w
            # explicit gas first, proportional to what each member holds
            holders = []
            for kind, obj, V, T in members:
                if kind == 'vessel':
                    diss = _dissolved(obj)
                    have = max(0.0, _ledger_gas_mol(obj).get(sid, 0.0) - diss.get(sid, 0.0))
                else:
                    have = obj.n.get(sid, 0.0)
                if have > 0:
                    holders.append((kind, obj, have))
            avail = sum(h for _, _, h in holders)
            if avail > 0:
                f = min(1.0, left / avail)
                for kind, obj, have in holders:
                    m = have * f
                    if kind == 'vessel':
                        obj.add(sid, -min(m * S.molar_mass(sid), obj.mass(sid)))
                    else:
                        _add(obj.n, sid, -m)
                    left -= m
            if left > 1e-15:                # vapour: out of the wettest vessel's liquid
                for kind, obj, V, T in members:
                    if kind == 'vessel' and left > 1e-15 and obj.mass(sid) > 0 and not gas_species(sid, obj.temperature_K):
                        m = min(left, obj.mass(sid) / S.molar_mass(sid))
                        obj.add(sid, -m * S.molar_mass(sid))
                        left -= m
            if w - left > 0:
                got[sid] = w - max(0.0, left)
        return got

    def _put_into_node(self, key, parcel, st=None):
        """Add gas {sid: mol} to a node: into its members by their share of V/T (condensable species arriving in a vessel go into
        its ledger, i.e. into its liquid); a node with no volume passes it to nothing (the caller handles pins)."""
        st = st or self.state(key)
        members = st['members']
        vt = st['vt']
        if vt <= 0 or not parcel:
            return False
        if parcel.get('hydrogen', 0.0) > 0 and st['y'].get('oxygen', 0.0) >= H2_O2_WATCH:
            self._h2_into_air(key, st, parcel)
        for kind, obj, V, T in members:
            share = (V / T) / vt
            for sid, m in parcel.items():
                mm = m * share
                if mm <= 0:
                    continue
                if kind == 'vessel':
                    obj.add(sid, mm * S.molar_mass(sid))
                else:
                    _add(obj.n, sid, mm)
        return True

    def _h2_into_air(self, key, st, parcel):
        """Evaluator record (added v1.3): hydrogen entering a node whose gas holds >= 1 % oxygen (air not purged first).  Hydrogen is
        flammable in air from 4 to 75 vol % (Zabetakis, US Bureau of Mines Bulletin 627 (1965)); the oxygen limit below which no
        hydrogen mixture burns is 5 vol % O2 with nitrogen (NFPA 69, limiting oxidant concentrations) - the record keeps the O2
        fraction so a task decides; no safety event here (tasks that need purging check it)."""
        now = self.world.backend.now()
        last = self.h2_into_air[-1] if self.h2_into_air else None
        if last is not None and last['node'] == key and now - last['t'] < 60.0:
            last['h2_mol'] += parcel['hydrogen']
            last['o2_max'] = max(last['o2_max'], st['y'].get('oxygen', 0.0))
            return
        node = self.nodes().get(key) or {}
        self.h2_into_air.append({'t': now, 'node': key, 'vessels': list(node.get('vessels') or []), 'o2_max': st['y'].get('oxygen', 0.0),
                                 'h2_mol': parcel['hydrogen'], 'p_pa': st['p_pa']})

    def take(self, pid, mol):
        key = self.node_of(pid)
        out = self._take_from_node(key, mol=mol)
        self.log.append((self.world.backend.now(), 'take', pid, None, dict(out)))
        return out

    def take_species(self, pid, species):
        key = self.node_of(pid)
        out = self._take_from_node(key, species=species)
        self.log.append((self.world.backend.now(), 'take', pid, None, dict(out)))
        return out

    def put(self, pid, species, T_K=None):
        key = self.node_of(pid)
        if not self._put_into_node(key, species):
            self._vent(pid, species, 'put')
        self.log.append((self.world.backend.now(), 'put', None, pid, dict(species)))

    # ------------------------------------------------------------------ agent-side operations
    def _station_of_port(self, pid):
        p = self.ports[pid]
        if p.kind == 'vessel' and p.container in self.world.containers:
            return self.world.station_of(self.world.containers[p.container].location)
        if p.station:
            return p.station
        if p.owner in getattr(self.world.backend, 'instruments', {}):
            from . import layout as L
            return L.station_of_instrument(p.owner)
        return None

    def connect(self, a, b, *, by='agent', length_m=None):
        for x in (a, b):
            if x not in self.ports:
                raise WorldError('UNKNOWN_PORT', 'no gas port %r in this lab.' % x, 'see `chemlab robot lines`.')
        a, b = self._vent_branch(a), self._vent_branch(b)
        for x in (a, b):
            if self.connected(x):
                c = self.connection_at(x)
                raise WorldError('PORT_TAKEN', '%s already has tubing on it (to %s).' % (x, c.b if c.a == x else c.a),
                                 '`chemlab robot disconnect %s` first, or use a tee.' % x)
        if a == b:
            raise WorldError('SAME_PORT', 'a tube needs two different ports.')
        for x in (a, b):
            p = self.ports[x]
            if p.kind == 'vent' and self.ports[a if x == b else b].kind == 'vent':
                raise WorldError('VENT_TO_VENT', 'connecting two vents does nothing.')
        self._seq += 1
        cid = 'tube-%d' % self._seq
        conn = Connection(cid, a, b, length_m or TUBE_DEFAULT_M, by, self.world.backend.now())
        conn.n = {k: v * P_ATM * conn.volume_m3 / (R * self.world.ambient_K)
                  for k, v in humid_air(self.world.ambient_K, self.world.ambient_rh).items()}
        for k, v in conn.n.items():
            _add(self.air_added, k, v)
        self.connections[cid] = conn
        self._nodes = None
        self.log.append((self.world.backend.now(), 'connect', a, b, {}))
        return cid

    def _vent_branch(self, pid):
        """A vent (the hood exhaust) takes any number of tubes, each into its own branch port (pid#2, pid#3 ...), so two lines
        vented there do not become one node."""
        p = self.ports[pid]
        if p.kind != 'vent' or not self.connected(pid):
            return pid
        k = 2
        while '%s#%d' % (pid, k) in self.ports and self.connected('%s#%d' % (pid, k)):
            k += 1
        q = '%s#%d' % (pid, k)
        if q not in self.ports:
            self.add_port(q, about=p.about, kind='vent', station=p.station)
        return q

    def disconnect(self, pid):
        c = self.connection_at(pid)
        if c is None:
            raise WorldError('NOT_CONNECTED', 'nothing is connected at %s.' % pid)
        # the gas in the tube and what pushes out of the opened fittings goes into the room
        if c.n:
            self._vent(pid, dict(c.n), 'disconnect')
            c.n = {}
        del self.connections[c.id]
        self._nodes = None
        self.log.append((self.world.backend.now(), 'disconnect', c.a, c.b, {}))
        return c

    def set_valve(self, cyl_id, open_):
        cyl = self.cylinder(cyl_id)
        cyl.valve_open = bool(open_)
        self.log.append((self.world.backend.now(), 'valve', cyl_id, None, {'open': bool(open_)}))

    def set_regulator(self, cyl_id, gauge_pa):
        cyl = self.cylinder(cyl_id)
        g = float(gauge_pa)
        lo, hi = getattr(cyl, 'reg_range', None) or (REG_MIN_GAUGE_PA, REG_MAX_GAUGE_PA)
        if g != 0.0 and not (lo - 1e-6 <= g <= hi + 1e-6):
            raise WorldError('OUT_OF_RANGE', 'the regulator of %s sets %g-%g bar (gauge); %.3g bar asked.' % (cyl_id, lo / 1e5, hi / 1e5, g / 1e5),
                             'set %g-%g bar, or 0 to back the knob off (no outlet pressure).' % (lo / 1e5, hi / 1e5))
        cyl.set_gauge_pa = g
        self.log.append((self.world.backend.now(), 'regulator', cyl_id, None, {'gauge_pa': g}))

    def set_leak(self, where, conductance_mol_s_pa):
        """Evaluator fault: a leaking fitting (connection id, or the port it sits on)."""
        c = self.connections.get(where) or self.connection_at(where)
        if c is None:
            raise ValueError('no connection at %r' % where)
        c.leak = float(conductance_mol_s_pa)
        if where in (c.a, c.b):
            c.leak_at = where

    def set_spray(self, where, composition=None):
        """What surrounds a fitting (added v1.3): {sid: y} (a helium spray gun on it, UL1000 vacuum mode), None = room air again.
        A leaking fitting on a node below 1 atm draws that gas in."""
        c = self.connections.get(where) or self.connection_at(where)
        if c is None:
            raise ValueError('no connection at %r' % where)
        if composition:
            self.spray[c.id] = dict(composition)
        else:
            self.spray.pop(c.id, None)
        return c.id

    def leaks(self):
        return [{'connection': c.id, 'a': c.a, 'b': c.b, 'at': c.leak_at, 'conductance_mol_s_pa': c.leak,
                 'leaked_mol': dict(self.leaked.get(c.id, {})), 'rate_mol_s': dict(self.leak_rate.get(c.id, {}))}
                for c in self.connections.values() if c.leak > 0]

    # ------------------------------------------------------------------ venting
    def _vent(self, pid, parcel, why):
        if not parcel:
            return
        st = self._station_of_port(pid) if pid in self.ports else None
        p = self.ports.get(pid)
        hood = (p is not None and p.kind == 'vent' and 'hood' in pid) or st == 'fume_hood'
        where = pid
        acc = self.vented.setdefault((where, st), {})
        for k, v in parcel.items():
            _add(acc, k, v)
        bad = sorted(k for k in parcel if (k in FLAMMABLE or k in TOXIC) and parcel[k] > 1e-9)
        if bad and not hood and ('outside_hood', where) not in self._flags:
            self._flags.add(('outside_hood', where))
            self.world.event('safety', rule='gas_released_outside_hood', port=where, station=st, gases=bad, why=why)
        if ('vented', where) not in self._flags:
            self._flags.add(('vented', where))
            self.world.event('gas_vented', port=where, station=st, why=why, gases=sorted(parcel))

    # ------------------------------------------------------------------ the clock
    def active(self):
        """Does gas move: an element flow registered, a draw, a pinned source feeding an open node, or a leak."""
        if self.draws or any(c.leak > 0 for c in self.connections.values()):
            return True
        for key, node in self.nodes().items():
            src, vent = self._pin(node)
            if src is not None and vent is not None:
                return True
        return bool(self._moving)

    def tick(self, dt):
        """Step the network once per lab time (callers: every gas bridge's post_step)."""
        now = self.world.backend.now()
        if self._last_t is not None and abs(now - self._last_t) < 1e-9:
            return
        self._last_t = now
        self._last_dt = dt
        self._check_vessels()
        nodes = self.nodes()
        states = {k: self.state(k) for k in nodes}
        flow_in = {}
        moved_any = False
        # 1. element flows and draws (computed against the states at the start of the step)
        moves = []
        for key, fn in list(self.flows.items()):
            try:
                moves += fn(self, dt) or []
            except WorldError:
                raise
        for key, d in self.draws.items():
            rate = d['rate'](self, dt) if callable(d['rate']) else float(d['rate'] or 0.0)
            moves.append({'src': d['pid'], 'dst': d['exhaust'], 'mol': rate * dt, 'kind': 'draw', 'draw': key, 'p_floor': 0.0})
        nodes = self.nodes()                # a flow callback may have switched a join (a selector moved)
        for mv in moves:
            got = self._apply_move(mv, states)
            if got:
                moved_any = True
                if mv.get('dst') is not None and mv['dst'] in self.ports:
                    dk = self._node_of[mv['dst']]
                    for k, v in got.items():
                        _add(flow_in.setdefault(dk, {}), k, v)
                if mv.get('draw'):
                    d = self.draws[mv['draw']]
                    d['last'] = dict(got)
                    for k, v in got.items():
                        _add(d['total'], k, v)
        # 2. vessels <-> lines, pins, equalize again, leaks, vessels
        self._sparged_now = set()
        moved_any |= self._equalize(flow_in)
        for key, node in nodes.items():
            st = self.state(key)
            src, vent = self._pin(node)
            if src is not None:
                moved_any |= self._hold_source(key, node, st, src, vent, dt, flow_in)
            elif vent is not None:
                moved_any |= self._hold_vent(key, node, st, vent)
        moved_any |= self._equalize(flow_in, passes=2)
        for key, node in nodes.items():
            for cid in node['conns']:
                c = self.connections[cid]
                if c.leak > 0:
                    st2 = self.state(key)
                    q = c.leak * max(0.0, st2['p_pa'] - P_ATM) * dt
                    if q > 0:
                        got = self._take_from_node(key, mol=q, st=st2)
                        acc = self.leaked.setdefault(cid, {})
                        for k, v in got.items():
                            _add(acc, k, v)
                        self.leak_rate[cid] = {k: v / dt for k, v in got.items()}
                        self._vent(c.leak_at, got, 'leak')
                        moved_any = True
                    q_in = c.leak * max(0.0, P_ATM - st2['p_pa']) * dt
                    if q_in > 0 and st2['pinned'] is None:   # below 1 atm the leak draws in what surrounds the fitting (room air,
                        amb = self.spray.get(cid) or humid_air(self.world.ambient_K, self.world.ambient_rh)   # or a spray)
                        got = _scale(_frac(amb), q_in)
                        self._put_into_node(key, got, st2)
                        acc = self.leaked_in.setdefault(cid, {})
                        for k, v in got.items():
                            _add(acc, k, v)
                            if k not in self.spray.get(cid, {}):
                                _add(self.air_added, k, v)
                            else:
                                _add(self.spray_in, k, v)
                        self.leak_rate[cid] = {k: -v / dt for k, v in got.items()}
                        moved_any = True
            self._vessels_step(key, node, dt, flow_in.get(key) or {})
            self._lines_vapour(key, node)
        self._last_flow_in = flow_in
        self._moving = moved_any
        for key, fn in list(self.afters.items()):
            fn(self, dt)

    def _apply_move(self, mv, states):
        src, dst = mv.get('src'), mv.get('dst')
        if src is None:
            parcel = {k: v for k, v in (mv.get('species') or {}).items() if v > 0}
        else:
            sk = self._node_of.get(src)
            if sk is None:
                return {}
            st = self.state(sk)
            # a pump does not pull a node below its floor; a pressure-driven element does not push from a node below the far side
            floor = mv.get('p_floor')
            if floor is not None and st['vt'] > 0:
                room = max(0.0, (st['p_pa'] - floor) * st['vt'] / R)
                if st['pinned'] is not None:
                    room = float('inf')
                mol = min(mv.get('mol') or 0.0, room)
            else:
                mol = mv.get('mol')
            src_obj = self.sources.get(src)
            if st['pinned'] == 'source' and _tot(st['comp_mol']) < (mol or 0.0):
                # the pinned source supplies what the node does not hold
                srcpin, _ = self._pin(self.nodes()[sk])
                self._put_into_node(sk, srcpin[1].supply(self, (mol or 0.0) - _tot(st['comp_mol']) + 1e-12), st)
            parcel = self._take_from_node(sk, mol=mol, species=mv.get('species') if mol is None else None)
            _ = src_obj
        if not parcel:
            return {}
        if dst is None:
            self._vent(src or '?', parcel, mv.get('kind') or 'flow')
        else:
            dk = self._node_of.get(dst)
            if dk is None:
                return {}
            dst_st = self.state(dk)
            pmax = mv.get('p_max')
            grp = [self.state(k) for k in self._linked_group(dk)]          # the vessels / lines it equalizes with this step
            if pmax is not None and all(g['pinned'] is None for g in grp) and sum(g['vt'] for g in grp) > 0:
                vt_g = sum(g['vt'] for g in grp)
                p_g = sum(_tot(g['comp_mol']) for g in grp) * R / vt_g
                room = max(0.0, (pmax - p_g) * vt_g / R)
                tot = _tot(parcel)
                if tot > room:
                    keep = _scale(parcel, (tot - room) / tot)
                    parcel = _scale(parcel, room / tot)
                    if src is not None:              # what could not go stays upstream
                        self._put_into_node(self._node_of[src], keep)
            if not self._put_into_node(dk, parcel, dst_st):
                self._vent(dst, parcel, mv.get('kind') or 'flow')
            elif self.ports.get(dst) is not None and self.ports[dst].dip:
                self._sparged_now.add(dk)
        self.log.append((self.world.backend.now(), mv.get('kind') or 'flow', src, dst, dict(parcel)))
        return parcel

    def _bubble(self, pid, key, parcel):
        """Gas that enters a vessel through its dip tube (port dip=True) bubbles through the liquid and leaves it saturated with the
        liquid's volatile species (Raoult at the liquid's temperature, at the node pressure): that vapour leaves the liquid with it
        and joins the node's line gas.  (Assumption: full saturation of the bubbles; a frit makes fine bubbles, residence ~1 s.)"""
        p = self.ports.get(pid)
        if p is None or not p.dip or p.kind != 'vessel':
            return
        c = self.world.containers.get(p.container)
        if c is None or liquid_volume_m3(c) <= 0:
            return
        n_in = sum(m for sid, m in parcel.items() if gas_species(sid, c.temperature_K))
        if n_in <= 0:
            return
        vap = vapour_pressures(c)
        P = self.state(key)['p_pa']
        pv = sum(vap.values())
        if not vap or pv >= 0.95 * P:
            return
        node = self.nodes()[key]
        lines = [m for m in self._members(node) if m[0] != 'vessel']
        vt = self._vt(lines)
        if vt <= 0:
            return                                  # no line volume in the node: the vapour stays in the headspace (implicit)
        for sid, pi in vap.items():
            want = n_in * pi / (P - pv)
            m = min(want, c.mass(sid) / S.molar_mass(sid))
            if m <= 0:
                continue
            c.add(sid, -m * S.molar_mass(sid))
            for _, obj, V, T in lines:
                _add(obj.n, sid, m * (V / T) / vt)
            _add(self.bubbled, sid, m)

    def _hold_source(self, key, node, st, src, vent, dt, flow_in):
        _, s, p_set = src
        vt = st['vt']
        moved = False
        if vent is not None:
            # an open line straight from a pinned source to the room / exhaust: the source blows at its full flow THROUGH the node
            # (which stands at 1 atm and is flushed), the same amount leaves at the vent
            q = (s.max_flow(self) if hasattr(s, 'max_flow') else (s.max_flow_mol_s or 1e-3)) * dt
            got = s.supply(self, q)
            if got and vt > 0:
                self._put_into_node(key, got, st)
                for k, v in got.items():
                    _add(flow_in.setdefault(key, {}), k, v)
                st2 = self.state(key)
                excess = _tot(st2['comp_mol']) - P_ATM * vt / R
                if excess > 0:
                    self._vent(vent[1], self._take_from_node(key, mol=excess, st=st2), 'open_line')
            elif got:
                self._vent(vent[1], got, 'open_line')
            if ('open_line', key) not in self._flags:
                self._flags.add(('open_line', key))
                self.world.event('gas_open_line', node=key, source=s.pid, vent=vent[1])
            return bool(got)
        if vt <= 0:
            return False
        n_have = _tot(st['comp_mol'])
        n_want = p_set * vt / R
        if n_have < n_want - 1e-15:
            got = s.supply(self, n_want - n_have)
            if got:
                self._put_into_node(key, got, st)
                for k, v in got.items():
                    _add(flow_in.setdefault(key, {}), k, v)
                moved = True
        return moved

    def _hold_vent(self, key, node, st, vent):
        vt = st['vt']
        if vt <= 0:
            return False
        for cid in node['vessels']:                  # an open vessel's headspace is the room: the world vents it (Container.vent)
            c = self.world.containers.get(cid)       # and its exchange with the room air is world/atmosphere.py's
            if c is not None and not (c.closure and c.cap == 'on'):
                return False
        n_have = _tot(st['comp_mol'])
        n_want = P_ATM * vt / R
        if n_have > n_want * (1 + 1e-9):
            got = self._take_from_node(key, mol=n_have - n_want, st=st)
            self._vent(vent[1], got, 'relief')
            return True
        if n_have < n_want * (1 - 1e-9):
            amb = humid_air(self.world.ambient_K, self.world.ambient_rh) if not node['vessels'] else dict(DRY_AIR)   # no room water into a
            air = _scale(amb, n_want - n_have)                                                                  # vessel's liquid (B1)
            self._put_into_node(key, air, st)
            for k, v in air.items():
                _add(self.air_added, k, v)
            return True
        return False

    def _vessels_step(self, key, node, dt, entered):
        """Henry equilibrium of the vessels in a node with the node gas; overpressure relief."""
        if not node['vessels']:
            return
        st = self.state(key)
        p = st['p_pa']
        y = st['y']
        sparged = set(node['vessels']) if key in getattr(self, '_sparged_now', ()) else set()
        for cid in node['vessels']:
            c = self.world.containers.get(cid)
            if c is None:
                continue
            liq_v = liquid_volume_m3(c)
            diss = _dissolved(c)
            if liq_v > 0:
                tau = TAU_SPARGED_S if cid in sparged else TAU_STIRRED_S if c.stirred else TAU_STILL_S
                f = 1.0 - math.exp(-dt / tau)
                solvent = _main_solvent(c)
                for sid in set(y) | set(diss):
                    if not gas_species(sid, c.temperature_K):
                        continue
                    h, _ = henry(sid, solvent, c.temperature_K)
                    if h is None:
                        continue
                    eq = h * y.get(sid, 0.0) * p * liq_v
                    cur = diss.get(sid, 0.0)
                    new = cur + (eq - cur) * f
                    delta = new - cur
                    if delta > 0:               # dissolve: take it from the node's gas (other members too)
                        got = self._take_from_node(key, species={sid: delta})
                        c.add(sid, got.get(sid, 0.0) * S.molar_mass(sid))
                        diss[sid] = cur + got.get(sid, 0.0)
                    elif delta < 0:             # release into the headspace (it stays in this vessel's ledger, as gas)
                        diss[sid] = max(0.0, new)
            # overpressure of a closed vessel
            rating = c.info.get('pressure_rated')
            limit = (float(rating) if rating else P_ATM + OVERPRESSURE_UNRATED_PA)
            if c.closure and c.cap == 'on' and p > limit:
                if ('overpressure', cid) not in self._flags:
                    self._flags.add(('overpressure', cid))
                    self.world.event('safety', rule='closed_vessel_overpressure', container=cid, p_pa=p, limit_pa=limit)
                st2 = self.state(key)
                excess = (st2['p_pa'] - P_ATM) * st2['vt'] / R
                got = self._take_from_node(key, mol=max(0.0, excess), st=st2)
                self._vent('%s:gas_out' % cid if '%s:gas_out' % cid in self.ports else '%s:gas_in' % cid, got, 'overpressure')

    def _lines_vapour(self, key, node):
        """Water vapour above saturation at the line temperature condenses in the line (and evaporates back when drier gas comes).
        (Vapour gets into the lines by bubbling through a vessel's liquid: _bubble; the headspace of a closed vessel holds its own
        vapour implicitly, from its liquid.)"""
        members = [m for m in self._members(node) if m[0] != 'vessel']
        if not members:
            return
        vt_lines = self._vt(members)
        if vt_lines <= 0:
            return
        T = self.world.ambient_K
        ps = S.vapor_pressure('water', T) or 0.0
        have = sum(obj.n.get('water', 0.0) for _, obj, _, _ in members)
        cond = sum(obj.cond.get('water', 0.0) for _, obj, _, _ in members)
        sat = ps * vt_lines / R
        if have > sat * 1.0001:
            ex = have - sat
            for _, obj, V, Tm in members:
                share = obj.n.get('water', 0.0) / have
                _add(obj.n, 'water', -ex * share)
                _add(obj.cond, 'water', ex * share)
            _add(self.condensed, 'water', ex)
        elif cond > 0 and have < sat:
            back = min(cond, sat - have)
            for _, obj, V, Tm in members:
                share = obj.cond.get('water', 0.0) / cond
                _add(obj.cond, 'water', -back * share)
                _add(obj.n, 'water', back * share)
            _add(self.condensed, 'water', -back)

    def _check_vessels(self):
        """A vessel taken off (uncapped: the adapter came off; picked up: the tubing pulls off) leaves the network."""
        for pid, p in list(self.ports.items()):
            if p.kind != 'vessel' or pid not in self.ports:
                continue
            c = self.world.containers.get(p.container)
            if c is None:
                continue
            if c.closure and c.cap != 'on' and c.info.get('gas_adapter'):
                had = [x for x in ('%s:gas_in' % c.id, '%s:gas_out' % c.id) if x in self.ports and self.connected(x)]
                st = c.info.pop('gas_head_from', None)
                if st:                                      # the head goes back to its station's stock
                    self.heads_free[st] = self.heads_free.get(st, 0) + 1
                remove_adapter(self.world, c)
                self.world.event('gas_adapter_removed', container=c.id, lines_pulled=had)
                continue
            if c.location.get('robot') and self.connected(pid):
                conn = self.connection_at(pid)
                self.disconnect(pid)
                self.world.event('gas_line_pulled_off', port=pid, connection=conn.id)

    # ------------------------------------------------------------------ views
    def lines_text(self, key=None):
        """What the agent sees: ports (by station), connections, cylinder gauges.  No compositions, no leaks."""
        lines = []
        st_filter = key
        rows = []
        for pid, p in sorted(self.ports.items()):
            st = self._station_of_port(pid)
            if st_filter and st_filter not in (st, p.owner) and not (p.remote and st_filter in (p.owner, 'cylinders')):
                continue
            c = self.connection_at(pid)
            to = (c.b if c.a == pid else c.a) if c else None
            rows.append((st or '-', pid, to, p.about))
        lines.append('gas ports%s (station, port, tubing to, what it is); cylinder lines reach every station:' % (
            ' at %s' % key if key else ''))
        for st, pid, to, about in rows:
            lines.append('  %-10s %-34s %-30s %s' % (st, pid, ('-> ' + to) if to else '(free)', about[:90]))
        cyls = [c for c in self.cylinders.values() if not key or key in (c.id, 'storage', 'cylinders')]
        if cyls:
            lines.append('cylinders (gauges):')
            for c in sorted(cyls, key=lambda c: c.id):
                tot0 = sum(c.n0.values()) or 1.0
                label = getattr(c, 'label', None) or ', '.join(sorted(k for k, v in c.n0.items() if v >= 0.01 * tot0))   # the gas on the label (>= 1 mol %)
                lines.append('  %-12s %-28s cylinder %5.0f bar  valve %-6s regulator %s' % (
                    c.id, label, (c.p_pa(self) - P_ATM) / 1e5, 'open' if c.valve_open else 'closed',
                    ('%.2f bar' % (c.set_gauge_pa / 1e5)) if c.set_gauge_pa > 0 else 'backed off')
                    + (' (supply panel %s, %g-%g bar)' % (c.header_reg.get('site'), c.reg_range[0] / 1e5, c.reg_range[1] / 1e5)
                       if getattr(c, 'header_reg', None) else ''))
        drops = [d for d in (getattr(self, 'drops', None) or {}).values()
                 if not key or key in (d.id, self._station_of_port(d.pid), 'drops', 'storage', 'cylinders') or key in d.alias or key in d.serves]
        if drops:                           # L6 round 'pou': what anyone at a drop reads - its outlet gauge
            lines.append('point-of-use regulators on the header drops (outlet gauges):')
            for d in sorted(drops, key=lambda d: d.id):
                lines.append('  %-14s %-7s %-24s %-4s from %-12s to %-44s outlet %s' % (
                    d.id, d.rec.get('site') if d.rec.get('site') != d.id else '', d.product.strip()[:24], d.medium, ','.join(d.header),
                    ', '.join(d.units)[:44],
                    ('%.2f bar' % (d.outlet_gauge_pa(self) / 1e5)) if d.set_gauge_pa > 0 else 'backed off'))
        return '\n'.join(lines) + '\n'

    def snapshot(self):
        nodes = {}
        for key, node in self.nodes().items():
            st = self.state(key)
            nodes[key] = {'ports': node['ports'], 'vessels': node['vessels'], 'p_pa': st['p_pa'], 'T_K': st['T_K'],
                          'V_m3': st['V_m3'], 'n_mol': st['n_mol'], 'y': st['y'], 'pinned': st['pinned']}
        return {'nodes': nodes,
                'connections': {c.id: {'a': c.a, 'b': c.b, 'by': c.by, 't': c.t, 'leak': c.leak} for c in self.connections.values()},
                'cylinders': {c.id: {'n_mol': dict(c.n), 'n0_mol': dict(c.n0), 'valve_open': c.valve_open,
                                     'set_gauge_pa': c.set_gauge_pa, 'supplied_mol': dict(c.supplied)} for c in self.cylinders.values()},
                'vented': {'%s@%s' % k: dict(v) for k, v in self.vented.items()}, 'leaked': {k: dict(v) for k, v in self.leaked.items()},
                'leaked_in': {k: dict(v) for k, v in self.leaked_in.items()},
                'draws': {k: dict(d['total']) for k, d in self.draws.items()}, 'air_added_mol': dict(self.air_added),
                'condensed_mol': dict(self.condensed),
                **({'drops': {d.id: {'set_gauge_pa': d.set_gauge_pa, 'supplied_mol': dict(d.supplied)} for d in self.drops.values()}}
                   if getattr(self, 'drops', None) else {})}


# ---------------------------------------------------------------------------------------------------------------- L6: supply lines
# (L6 live ledger, opt-in: only when chemlab/lab_inventory.py is on - GasNetwork.live.  Off, nothing here is used.)
# An instrument's gas inlet takes its gas from the lab's supply line for that gas: the cylinders manifolded on it (the lab's
# gas_lines.json beside its inventory: "cyl_ar_1 / cyl_ar_2") and, for hydrogen, the H2 generator.  Every lab step the inlet draws
# what the instrument's runtime used (its own flow x the time, or its own consumption counter); the line takes it from its active
# source.  A cylinder delivers only while its pressure is above the instrument's minimum inlet pressure (its regulator cannot give
# more than the cylinder holds); then the line changes over to the next source of the manifold (changeover manifold: the reserve
# cylinder takes over when the service cylinder can no longer hold the line pressure).  With no source left the line is dry: the
# instrument gets no gas, and what follows is the runtime's own reaction to a missing supply.
MEDIUM_SPECIES = {'ar': ('argon',), 'he': ('helium',), 'n2': ('nitrogen',), 'o2': ('oxygen',), 'h2': ('hydrogen',),
                  'co2': ('carbon_dioxide',), 'c2h2': ('acetylene',), 'air': ('nitrogen', 'oxygen')}
SPECIES_MEDIUM = {'argon': 'ar', 'helium': 'he', 'nitrogen': 'n2', 'oxygen': 'o2', 'hydrogen': 'h2', 'carbon_dioxide': 'co2',
                  'acetylene': 'c2h2', None: 'air'}
# Agilent EPC flows (and the other instruments' mL/min) are volumes at NTP: 25 C, 1 atm (scripts/asset_runtime/agilent_7890b_ssl_fid
# T_NTP, P_NTP: "Agilent flow reference (datasheet: NTP = 25 C, 1 atm)"; basic40 _G8_T_NTP, _HS_T_NTP).  mol per m3 at NTP:
NTP_MOL_M3 = P_ATM / (R * 298.15)
# Below the regulator set point given by the manual, an inlet is taken to need 90 % of it where the manual states no tolerance
# (assumption).
INLET_MIN_FRACTION = 0.9
# The gas an instrument's own inlet line holds between the lab line and its controller: the fixed lab line (LAB_LINE_V_M3, 10 m of
# 1/4 in. tubing) at the inlet pressure.  Runtimes that keep a finite gas inventory of their own (DMA-80 oxygen, Atomx purge gas) get
# this as their inventory when the lab is live, topped up from the line by what it delivers (InletFeed give=).
def line_content_mol(gauge_pa, T_K=298.15):
    return (P_ATM + gauge_pa) * LAB_LINE_V_M3 / (R * T_K)


def _cyl_matches(cyl, medium):
    want = set(MEDIUM_SPECIES.get(medium) or ())
    have = {k for k, v in cyl.n0.items() if v > 0}
    if medium == 'air':
        return have >= {'nitrogen', 'oxygen'}
    return bool(have) and have == want


def cylinder_deliverable_mol(cyl, net, min_gauge_pa):
    """Moles cylinder cyl can still give before its pressure falls to P_ATM + min_gauge_pa (what a regulator set at the instrument's
    inlet pressure can still pass); the rest stays in the cylinder (a cylinder is returned with that residual pressure)."""
    n = _tot(cyl.n)
    if n <= 0:
        return 0.0
    p_min = P_ATM + max(0.0, min_gauge_pa)
    if cyl.p_pa(net) <= p_min:
        return 0.0
    T = cyl.T(net)
    if cyl.kind == 'compressed':
        n0 = _tot(cyl.n0) or 1.0
        a = (cyl.z_fill - 1.0) / n0                   # p V / (R T) = n + a n^2 (Cylinder.p_pa)
        b = p_min * cyl.V / (R * T)
        n_min = b if abs(a) < 1e-15 else (-1.0 + math.sqrt(max(0.0, 1.0 + 4.0 * a * b))) / (2.0 * a)
    else:                                             # liquefied / dissolved: vapour pressure until nearly empty (Cylinder.p_pa)
        n_min = p_min * cyl.V / (R * T)
    return max(0.0, n - n_min)


class HydrogenGenerator(Source):
    """The lab's PEAK Precision Hydrogen generator (Trace 500) as the source of a hydrogen line where no generator instrument is in the
    task world: hydrogen on demand at its delivery pressure, up to its maximum production (datasheet 500 sccm at 0 C / 1.01 bar:
    scripts/asset_runtime/peak_precisionhydrogen DOC max_flow_mol_s); nothing is used up but feed water - per mol of hydrogen
    delivered the cell splits (1 + f_PSA) mol of water (f_PSA: the regenerative dryer's purge fraction, the runtime's ENG
    psa_purge_fraction) - from its feed bottle (the runtime's plant example: 3 L of water in a 4 L bottle).  An empty bottle stops
    production (the runtime's NO WATER LOADED)."""
    def __init__(self, gid, set_gauge_pa):
        super().__init__('%s:outlet' % gid, 'outlet of the PEAK Precision Hydrogen generator %s' % gid)
        self.id = gid
        try:
            from ..hosts import import_runtime
            P = import_runtime('asset_runtime.peak_precisionhydrogen')
            self.max_mol_s = float(P.DOC['max_flow_mol_s'])
            self.purge_f = float(P.ENG['psa_purge_fraction'])
            self.water_kg = float(P.PLANT_EXAMPLE['bottle_water_m3']) * 997.0
        except Exception:                                                     # noqa: BLE001 - the runtime's numbers, else its datasheet
            self.max_mol_s, self.purge_f, self.water_kg = 500.0 * 101000.0 / (R * 273.15) * 1e-6 / 60.0, 0.38, 3.0 * 0.997
        self.set_gauge_pa = float(set_gauge_pa)
        self.water_used_kg = 0.0
        self.made_mol = 0.0

    def pressure(self, net):
        return P_ATM + self.set_gauge_pa if self.water_kg - self.water_used_kg > 0 else None

    def composition(self, net):
        return {'hydrogen': 1.0}

    def deliverable(self, dt):
        if self.pressure(None) is None:
            return 0.0
        water_mol = (self.water_kg - self.water_used_kg) / S.molar_mass('water')
        return min(self.max_mol_s * dt, water_mol / (1.0 + self.purge_f))

    def supply(self, net, mol):
        out = super().supply(net, mol)
        h = out.get('hydrogen', 0.0)
        self.made_mol += h
        self.water_used_kg += (1.0 + self.purge_f) * h * S.molar_mass('water')
        return out


class DropRegulator(Source):
    """L6 (round 'pou'; live lab inventory only): a point-of-use regulator on a drop of a gas header, from pou_regulators.json
    beside the lab inventory (pou_regulators.py: the lab's own records - lab 5 layout connections 'drop gb_0,
    regulator at 1.45 m' and the W 40 B item on it; lab 1 the GC panel, PureSolv and island-drop regulators).  Linde HiQ REDLINE
    W 40 B / W 50 B, outlet 0.5-6 bar (asset meta usd_lib/gas/<slug>/meta.json).  Its outlet stands at its set pressure, at most the
    header's (the header cylinder's regulator outlet: the gas cannot rise above what feeds it); backed off (0) it gives nothing.  The
    instruments on the drop see this pressure (SupplyLine.drop); its outlet port <id>:outlet at the station of the instrument it feeds
    takes tubing like a cylinder outlet.  Starts backed off, as the cylinder regulators do; the lab's set-up opens the drop of a
    running instrument at that instrument's inlet pressure (SupplyLine.open)."""

    def __init__(self, rid, rec, net):
        super().__init__('%s:outlet' % rid, '')
        self.id, self.rec = rid, dict(rec)
        lo, hi = (list(rec.get('range_bar_g') or []) + [0.5, 6.0])[:2]
        self.lo_pa, self.hi_pa = float(lo) * 1e5, float(hi) * 1e5
        self.header = [c for c in rec.get('header_cylinders') or [] if c in net.cylinders]
        self.medium = rec.get('medium')
        self.serves = [s.get('instrument') for s in rec.get('serves') or [] if s.get('instrument')]
        self.units = [s.get('unit') for s in rec.get('serves') or [] if s.get('unit')]
        self.alias = [a for a in rec.get('alias') or [] if a]
        self.set_gauge_pa = 0.0
        p = rec.get('product') or {}
        self.product = '%s %s' % (str(p.get('maker') or '').replace(' (HiQ REDLINE)', ' HiQ'), str(p.get('model') or rec.get('slug') or '').split(' point-of-use')[0].split(' on a ')[0])
        self.about = ('outlet of the point-of-use regulator %s (%s, %s, %g-%g bar) on the %s, to %s' % (
            rid, rec.get('site'), self.product.strip(), lo, hi, rec.get('header') or 'header', ', '.join(self.units) or 'nothing'))

    def _active(self, net):
        for cid in self.header:
            c = net.cylinders.get(cid)
            if c is not None and c.pressure(net) is not None:
                return c
        return None

    def header_pa(self, net):
        c = self._active(net)
        return c.pressure(net) if c is not None else None

    def pressure(self, net):
        hp = self.header_pa(net)
        if hp is None or self.set_gauge_pa <= 0:
            return None
        return min(hp, P_ATM + self.set_gauge_pa)

    def outlet_gauge_pa(self, net):
        p = self.pressure(net)
        return 0.0 if p is None else p - P_ATM

    def composition(self, net):
        c = self._active(net) or (net.cylinders.get(self.header[0]) if self.header else None)
        return c.composition(net) if c is not None else {}

    def max_flow(self, net):
        c = self._active(net)
        return c.max_flow(net) if c is not None else 0.0

    def supply(self, net, mol):
        c = self._active(net)
        if c is None:
            return {}
        out = c.supply(net, mol)
        for k, v in out.items():
            _add(self.supplied, k, v)
        return out


class SupplyLine:
    """One gas line of the lab to one instrument inlet: its sources in changeover order (cylinders of the manifold, an H2
    generator first and its backup cylinder after it)."""
    def __init__(self, net, iid, medium, sources, origin):
        self.net, self.iid, self.medium, self.sources, self.origin = net, iid, medium, list(sources), origin
        self.drop = None                # L6 round 'pou': the point-of-use regulator of the instrument's drop (DropRegulator), if any
        self.active = self.sources[0].id if self.sources else None
        self.changeovers = []           # [(lab time, from, to)]

    def ids(self):
        return [s.id for s in self.sources]

    def open(self, gauge_pa):
        """The lab's set-up: every cylinder of the line open with its regulator at least at the instrument's inlet pressure."""
        for s in self.sources:
            if isinstance(s, Cylinder):
                if not s.valve_open:
                    s.valve_open = True
                if s.set_gauge_pa < gauge_pa:
                    s.set_gauge_pa = min(REG_MAX_GAUGE_PA, float(gauge_pa))
        d = getattr(self, 'drop', None)
        if d is not None and d.set_gauge_pa < gauge_pa:         # and the drop's point-of-use regulator at the inlet pressure
            d.set_gauge_pa = min(d.hi_pa, float(gauge_pa))

    def _can(self, s, min_gauge_pa, dt):
        d = getattr(self, 'drop', None)
        if d is not None and d.set_gauge_pa < min_gauge_pa:     # the inlet sees its drop's setting (at most the header's, below)
            return 0.0
        if isinstance(s, HydrogenGenerator):
            return s.deliverable(dt) if s.set_gauge_pa >= min_gauge_pa else 0.0
        if not s.valve_open or s.set_gauge_pa < min_gauge_pa:
            return 0.0
        return cylinder_deliverable_mol(s, self.net, min_gauge_pa)

    def available(self, min_gauge_pa, dt=1.0):
        return sum(self._can(s, min_gauge_pa, dt) for s in self.sources)

    def capacity(self, min_gauge_pa, dt):
        """(LineStore) What the line can pass to an inlet within dt seconds: per source what it can still give above the
        inlet's minimum pressure, at most its regulator's choked flow x dt (Cylinder.max_flow: Linde C 200/2, Cv 0.06) - a generator's
        own rate is in its deliverable(dt)."""
        out = 0.0
        for s in self.sources:
            can = self._can(s, min_gauge_pa, dt)
            if can > 0 and isinstance(s, Cylinder):
                can = min(can, s.max_flow(self.net) * dt)
            out += can
        return out

    def draw(self, mol, min_gauge_pa, dt=1.0, t=None):
        """Take mol for the inlet from the line; returns {sid: mol} delivered (less when the line cannot give it all).  t: the lab
        time of the draw for a changeover note (default: the lab clock now)."""
        got = {}
        left = float(mol)
        for s in self.sources:
            if left <= 1e-15:
                break
            can = self._can(s, min_gauge_pa, dt)
            if can <= 0:
                continue
            take = min(left, can)
            for k, v in s.supply(self.net, take).items():
                _add(got, k, v)
            left -= take
            if s.id != self.active:
                self.changeovers.append((self.net.world.backend.now() if t is None else t, self.active, s.id))
                self.active = s.id
        return got


GAS_WORDS = (('hydrogen', 'h2'), ('helium', 'he'), ('air', 'air'), ('nitrogen', 'n2'), ('oxygen', 'o2'), ('argon', 'ar'),
             ('carbon dioxide', 'co2'), ('acetylene', 'c2h2'))


def _medium_of_text(text):
    t = str(text).lower()
    for word, medium in GAS_WORDS:
        if word in t:
            return medium
    return None


def _gas_lines_data(net):
    """The lab's gas connections as rows {'instrument', 'port', 'medium', 'source'}: gas_lines.json beside the inventory (lab 2's
    piping: 'medium' given) and the inventory's own 'gas_connections' block (lab 4: the gas named in words), plus the inventory's
    'gas_sources' generators {generator id: gas medium} (lab 4: PEAK Precision Hydrogen, an instrument, not a record)."""
    live = getattr(net, 'live', None) or {}
    if '_gas_lines' not in net.__dict__:
        import json
        from pathlib import Path
        rows, gens = [], {}
        p = live.get('inventory')
        if p:
            f = Path(p).with_name('gas_lines.json')
            try:
                for c in (json.loads(f.read_text(encoding='utf-8')).get('connections') or []) if f.exists() else []:
                    rows.append({'instrument': c.get('instrument'), 'port': c.get('port'), 'medium': c.get('medium'),
                                 'source': c.get('source')})
            except Exception:                                                 # noqa: BLE001 - a broken file: inventory feeds only
                pass
            try:
                inv = json.loads(Path(p).read_text(encoding='utf-8'))
            except Exception:                                                 # noqa: BLE001
                inv = {}
            for c in inv.get('gas_connections') or []:
                rows.append({'instrument': c.get('unit'), 'port': c.get('port'), 'medium': _medium_of_text(c.get('gas')),
                             'source': c.get('source')})
            for g in inv.get('gas_sources') or []:
                if 'generator' in str(g.get('kind', '')).lower() and g.get('source'):
                    gens[str(g['source'])] = _medium_of_text(g.get('gas'))
        net._gas_lines = {'rows': rows, 'generators': gens}
    return net._gas_lines


def supply_line(net, iid, medium, set_gauge_pa=None):
    """The lab's line of gas `medium` ('ar', 'he', 'n2', 'o2', 'h2', 'air', ...) to instrument iid, or None (no live inventory, or no
    source).  Sources: the lab's gas connections (_gas_lines_data: rows of iid's layout instances; their `source` text names the
    cylinders in changeover order, or a PEAK hydrogen generator - first where it is named), else the inventory cylinders whose
    feeds name iid and hold that gas (by id)."""
    if not getattr(net, 'live', None):
        return None
    key = (iid, medium)
    if key in net.lines:
        return net.lines[key]
    import re
    srcs, origin = [], None
    data = _gas_lines_data(net)
    inst = re.compile(r'^%s_\d{2}$' % re.escape(iid))
    for c in data['rows']:
        if not inst.match(str(c.get('instrument'))) or str(c.get('medium')) != medium:
            continue
        text = str(c.get('source') or '')
        if medium == 'h2':
            gids = re.findall(r'peak_precisionhydrogen_\d+', text)
            if not gids and 'generator' in text.lower():
                gids = sorted(g for g, m in data['generators'].items() if m == 'h2') or ['peak_precisionhydrogen_01']
            for gid in gids[:1]:
                g = net.generators.get(gid)
                if g is None:
                    g = net.generators[gid] = HydrogenGenerator(gid, set_gauge_pa or 551.6e3)
                srcs.append(g)
        for cid in re.findall(r'cyl_[a-z0-9]+_[a-z0-9]+', text):
            if cid in net.cylinders and net.cylinders[cid] not in srcs:
                srcs.append(net.cylinders[cid])
        origin = 'lab gas connection: %s %s <- %s' % (c.get('instrument'), c.get('port'), text)
        break
    if not srcs:
        srcs = [c for _, c in sorted(net.cylinders.items()) if iid in (getattr(c, 'connected', None) or []) and _cyl_matches(c, medium)]
        origin = 'inventory: cylinders connected to %s with %s' % (iid, medium) if srcs else None
    line = SupplyLine(net, iid, medium, srcs, origin) if srcs else None
    if line is not None and getattr(net, 'drops', None):
        line.drop = net.drop_for(iid, medium)
    net.lines[key] = line
    return line


class InletFeed:
    """One gas inlet of an instrument on the lab's supply line (live lab inventory only; module section above).

    rate():    the gas the runtime flows now, mol/s (its own flows x NTP)  - or -
    counter(): the runtime's cumulative gas used, mol.
    give(mol): hand what the line delivered to the runtime's own gas inventory (counter runtimes).
    on_dry() / on_back(): tell the runtime its supply has gone / come back (trusted host: what the instrument sees at its inlet).
    The draw is booked every SYNC_S of lab time (and at once on a change of supply)."""
    SYNC_S = 30.0

    def __init__(self, bridge, medium, port, inlet_gauge_pa, min_gauge_pa=None, *, rate=None, counter=None, give=None,
                 on_dry=None, on_back=None, source=''):
        self.b, self.medium, self.port = bridge, medium, port
        self.inlet_gauge_pa = float(inlet_gauge_pa)
        self.min_gauge_pa = float(min_gauge_pa if min_gauge_pa is not None else INLET_MIN_FRACTION * inlet_gauge_pa)
        self.rate, self.counter, self.give, self.on_dry, self.on_back = rate, counter, give, on_dry, on_back
        self.source = source
        self.net = network(bridge.world)
        self.line = supply_line(self.net, bridge.iid, medium, inlet_gauge_pa)
        self.last = None
        self.pending_s = 0.0
        self.drawn = {}
        self.short_mol = 0.0
        self.used_mol = 0.0             # everything the runtime used since set-up (delivered: self.drawn; not delivered: short_mol)
        self.span_s = 0.0
        self.dry = False
        self.history = []               # evaluator: (lab time, span s, mol/s or counter, mol used, mol delivered, active source)

    def open_for_setup(self):
        if self.line is not None:
            self.line.open(self.inlet_gauge_pa)
            self.b.note(setup_gas_line=self.line.ids(), medium=self.medium, port=self.port, gauge_pa=self.inlet_gauge_pa,
                        origin=self.line.origin)

    def step(self, dt=None):
        if self.line is None:
            return
        self.pending_s += float(dt or 0.0)
        if self.counter is None and self.pending_s < self.SYNC_S:
            return
        if self.counter is not None:
            now = self.counter()
            if now is None:
                return
            used = 0.0 if self.last is None else max(0.0, now - self.last)
            self.last = now
        else:
            now = max(0.0, self.rate() or 0.0)
            used = now * self.pending_s
        span0 = self.pending_s
        span = max(self.pending_s, 1.0)
        self.pending_s = 0.0
        got = self.line.draw(used, self.min_gauge_pa, span) if used > 0 else {}
        n = sum(got.values())
        self.used_mol += used
        self.span_s += span0
        if used > 0 or n > 0:
            self.history.append((self.b.world.backend.now(), span0, now, used, n, self.line.active))
            del self.history[:-2000]
        for k, v in got.items():
            _add(self.drawn, k, v)
        if used > n + 1e-12:
            self.short_mol += used - n
        if self.give is not None and n > 0:
            self.give(n)
        dry = self.line.available(self.min_gauge_pa, span) <= 0
        if dry and not self.dry:
            self.dry = True
            self.b.note(gas_line_dry=self.medium, port=self.port, sources=self.line.ids(), short_mol=self.short_mol)
            if self.on_dry is not None:
                self.on_dry()
        elif not dry and self.dry:
            self.dry = False
            self.b.note(gas_line_back=self.medium, port=self.port, active=self.line.active)
            if self.on_back is not None:
                self.on_back()


def set_runtime_buffer(host, attr, supply_key, gauge_pa, T_K=298.15):
    """A runtime's own finite gas inventory (host.<attr>, mol; its ledger's initial amount host.plant[supply_key]) becomes the gas in
    the instrument's line (line_content_mol) when the lab is live: the line, not a stand-in bottle, is the supply.  The ledger
    stays closed (initial moves with the remaining amount)."""
    lock = getattr(host, '_lock', None)
    n = line_content_mol(gauge_pa, T_K)

    def _do():
        old = float(getattr(host, attr))
        setattr(host, attr, n)
        if supply_key and isinstance(getattr(host, 'plant', None), dict) and supply_key in host.plant:
            host.plant[supply_key] = float(host.plant[supply_key]) + (n - old)
    if lock is not None:
        with lock:
            _do()
    else:
        _do()
    return n


def give_runtime(host, attr, supply_key, mol):
    """Top the runtime's own gas inventory up by mol delivered from the line (its ledger's initial amount moves with it)."""
    lock = getattr(host, '_lock', None)

    def _do():
        setattr(host, attr, float(getattr(host, attr)) + mol)
        if supply_key and isinstance(getattr(host, 'plant', None), dict) and supply_key in host.plant:
            host.plant[supply_key] = float(host.plant[supply_key]) + mol
    if lock is not None:
        with lock:
            _do()
    else:
        _do()


# ---------------------------------------------------------------------------------------------------------------- L6: line holdup
# (live lab inventory only.)  An instrument whose runtime keeps a finite gas store of its own (ICP-OES / ICP-MS argon,
# ICP-MS helium, contrAA 800 flame gases and furnace argon, Orbitrap Exploris source and HCD nitrogen) gets as that store the gas
# its own line really holds - the line from the header tee to its inlet - and is connected to the lab's supply line in every
# clock step of its runtime (LineStore, LineClock).
#
# Bore of the instrument lines named in the lab's gas data (the line product of each connection):
LINE_BORES = (
    ('pun-6', 4.0e-3, 'Festo PUN-6X1 plastic tubing data sheet (parts 159664 blue, 159665 black): outside diameter 6 mm, inside '
                      'diameter 4 mm'),
    ('copper tube 1/8 in od', 0.065 * 0.0254, 'pre-cleaned GC copper tubing 1/8 in OD x 0.065 in (1.65 mm) ID (Supelco 20488 product '
                                              'page; Thermo Scientific 60181-632 the same size)'),
    ('6.3 mm id', 6.3e-3, 'the line product itself: red fuel-gas hose 6.3 mm ID, EN ISO 3821 / EN 559'),
)


def _instrument_lines(net):
    """{(unit, port): {'length_m', 'gas', 'via'}} from the `lines` log of the lab's gas_lines.json beside the inventory (built by the
    lab's gas script: the instrument line from its header tee to the port) and the connection's line product ('via')."""
    if '_inst_lines' not in net.__dict__:
        import json
        from pathlib import Path
        out = {}
        p = (getattr(net, 'live', None) or {}).get('inventory')
        f = Path(p).with_name('gas_lines.json') if p else None
        try:
            d = json.loads(f.read_text(encoding='utf-8')) if f is not None and f.exists() else {}
        except Exception:                                                     # noqa: BLE001 - a broken file: no line data
            d = {}
        via = {(c.get('instrument'), c.get('port')): c.get('via') for c in d.get('connections') or []}
        for ln in d.get('lines') or []:
            out[(ln.get('unit'), ln.get('port'))] = {'length_m': ln.get('length_m'), 'gas': ln.get('gas'),
                                                     'via': via.get((ln.get('unit'), ln.get('port'))), 'file': str(f)}
        for k, v in via.items():
            out.setdefault(k, {'length_m': None, 'gas': None, 'via': v, 'file': str(f)})
        net._inst_lines = out
    return net._inst_lines


def line_holdup(net, iid, port, gauge_pa, T_K=298.15, typical=None):
    """(mol, how) the gas instrument iid's own line to its inlet `port` holds at the inlet pressure: length x bore from the lab's gas
    data (_instrument_lines; the bore from the line product, LINE_BORES), n = (P_ATM + gauge) V / (R T).  A length the data lack:
    `typical` = (length m, its source) from the instrument's documentation, else the module's fixed lab line (LAB_LINE_M, an
    assumption); a product not in LINE_BORES: the fixed lab line's bore."""
    import re
    inst = re.compile(r'^%s_\d{2}$' % re.escape(iid))
    rec = next((v for (u, p), v in sorted(_instrument_lines(net).items(), key=lambda kv: str(kv[0]))
                if inst.match(str(u)) and p == port), None) or {}
    text = str(rec.get('via') or '').lower()
    bore = next(((d, src) for key, d, src in LINE_BORES if key in text), None)
    if bore is None:
        bore = (LAB_LINE_ID_M, 'fixed lab line 1/4 in OD x 0.035 in wall (gas.py LAB_LINE_ID_M, assumption)')
    if rec.get('length_m'):
        length = (float(rec['length_m']), 'lab gas data %s: line %s %s' % (rec.get('file'), iid, port))
    elif typical:
        length = (float(typical[0]), str(typical[1]))
    else:
        length = (LAB_LINE_M, 'fixed lab line (gas.py LAB_LINE_M, assumption)')
    v = math.pi / 4.0 * bore[0] ** 2 * length[0]
    n = (P_ATM + gauge_pa) * v / (R * T_K)
    return n, {'length_m': length[0], 'length_source': length[1], 'bore_m': bore[0], 'bore_source': bore[1], 'volume_m3': v,
               'gauge_pa': gauge_pa, 'T_K': T_K, 'mol': n, 'product': rec.get('via')}


class LineStore:
    """L6 (live lab inventory only): a runtime's own finite gas store on the lab's supply line.

    * Between clock steps the store is the gas the instrument's own line holds (line_holdup).  It replaces the runtime's stand-in
      inventory at set-up (set_holdup); the runtime ledger's initial amount moves with it, so the ledger stays closed.
    * In every clock step of the runtime (LineClock: the fine steps and the lazily applied idle steps alike) the line is connected:
      the store also holds what the supply line can pass in that step (SupplyLine.capacity: what its cylinders can still give above
      the instrument's minimum inlet pressure, at most the regulator's choked flow x dt).  After the step the line is charged with
      what the runtime used from it (SupplyLine.draw, changeover manifold); what the line did not have to give goes back, so the store
      again holds the line's holdup.  When the cylinders can no longer hold the inlet the instrument runs on its line, then on
      nothing; what follows is the runtime's own reaction (ARGON_EXHAUSTED, GAS_EXHAUSTED, ...) - no rule is written here.  A line
      that has gas again refills the instrument's line first (up to the holdup).
    * Store access, the runtimes' own bookkeeping (their trusted-host supply_gas moves the same amounts):
      kind 'ledger':  attr names a dict {'initial', 'remaining', 'consumed'} ('gas', or 'name.key' in a dict of them, '_gases.fuel');
                      a supply moves initial and remaining.
      kind 'counter': attr = the store (float), used = its cumulative use (float), supplied = (attr, index) of the runtime's
                      supplied list, plant_key = the plant's initial amount (thermo_orbitrapexploris)."""

    def __init__(self, bridge, line, medium, port, inlet_gauge_pa, min_gauge_pa, *, attr, kind='ledger', used=None,
                 supplied=None, plant_key=None, species=None, typical=None):
        self.b, self.line, self.medium, self.port = bridge, line, medium, port
        self.inlet_gauge_pa, self.min_gauge_pa = float(inlet_gauge_pa), float(min_gauge_pa)
        self.attr, self.kind, self.used_attr, self.supplied, self.plant_key = attr, kind, used, supplied, plant_key
        self.species = species
        self.net = line.net
        self.holdup, self.holdup_how = line_holdup(self.net, bridge.iid, port, self.inlet_gauge_pa, bridge.world.ambient_K, typical)
        self.loan = 0.0
        self.used0 = None
        self.used_mol = 0.0             # what the runtime used while on the line
        self.drawn = {}                 # {sid: mol} the line delivered (refills and in-step supply)
        self.short_mol = 0.0            # used beyond what the line gave in the step (taken from the instrument's line)
        self.dry = False

    # ---------------------------------------------------------------- runtime store access (raw runtime: no clock flush)
    def _rt(self):
        return self.b.inst.host.host

    def _ledger(self, h):
        name, _, key = self.attr.partition('.')
        g = getattr(h, name, None)
        return g.get(key) if key and isinstance(g, dict) else g

    def level(self, h=None):
        h = self._rt() if h is None else h
        return float(self._ledger(h)['remaining']) if self.kind == 'ledger' else float(getattr(h, self.attr))

    def used(self, h):
        return float(self._ledger(h)['consumed']) if self.kind == 'ledger' else float(getattr(h, self.used_attr))

    def _locked(self, h, fn):
        lock = getattr(h, '_lock', None)
        if lock is not None:
            with lock:
                return fn()
        return fn()

    def put(self, h, mol):
        """Gas into (mol > 0) or back out of (mol < 0) the runtime's store, its supplied / initial amount moving with it."""
        def _do():
            if self.kind == 'ledger':
                g = self._ledger(h)
                g['initial'] = float(g['initial']) + mol
                g['remaining'] = float(g['remaining']) + mol
            else:
                setattr(h, self.attr, float(getattr(h, self.attr)) + mol)
                name, idx = self.supplied
                sup = list(getattr(h, name, None) or [0.0, 0.0])
                sup[idx] = float(sup[idx]) + mol
                setattr(h, name, sup)
        self._locked(h, _do)

    def set_holdup(self):
        """The lab's set-up: the runtime's store becomes the gas in the instrument's line (its initial amount moves with it)."""
        h = self._rt()
        old = self.level(h)

        def _do():
            if self.kind == 'ledger':
                g = self._ledger(h)
                g['initial'] = float(g['initial']) + (self.holdup - old)
                g['remaining'] = self.holdup
            else:
                setattr(h, self.attr, self.holdup)
                if self.plant_key and isinstance(getattr(h, 'plant', None), dict) and self.plant_key in h.plant:
                    h.plant[self.plant_key] = float(h.plant[self.plant_key]) + (self.holdup - old)
        self._locked(h, _do)
        self.b.note(setup_line_store=self.medium, port=self.port, runtime_store_before_mol=old, line_holdup_mol=self.holdup,
                    how=dict(self.holdup_how), sources=self.line.ids(), origin=self.line.origin)
        return self.holdup

    def _take(self, mol, dt, t):
        got = self.line.draw(mol, self.min_gauge_pa, max(dt, 1e-9), t=t) if mol > 0 else {}
        for k, v in got.items():
            _add(self.drawn, k, v)
        return sum(got.values()) if self.species is None else got.get(self.species, 0.0)

    # ---------------------------------------------------------------- one clock step of the runtime (LineClock)
    def before(self, dt, t):
        h = self._rt()
        s = self.level(h)
        if s < self.holdup - 1e-15:                         # the line has gas again (or got less last step): refill the instrument's line
            got = self._take(min(self.holdup - s, self.line.available(self.min_gauge_pa, dt)), dt, t)
            if got > 0:
                self.put(h, got)
        self.loan = self.line.capacity(self.min_gauge_pa, dt)
        if self.loan > 0:
            self.put(h, self.loan)
        self.used0 = self.used(h)

    def after(self, dt, t):
        h = self._rt()
        u = max(0.0, self.used(h) - self.used0) if self.used0 is not None else 0.0
        got = self._take(min(u, self.loan), dt, t) if u > 0 and self.loan > 0 else 0.0
        if self.loan > 0:
            self.put(h, -(self.loan - got))                 # the part of the step's supply the instrument did not draw stays in the line
        self.used_mol += u
        if u > got + 1e-15:
            self.short_mol += u - got
        self.loan, self.used0 = 0.0, None
        dry = self.line.available(self.min_gauge_pa, dt) <= 0
        if dry != self.dry:
            self.dry = dry
            n = dict(gas_line_dry=self.medium) if dry else dict(gas_line_back=self.medium)
            n.update(port=self.port, sources=self.line.ids(), active=self.line.active, store_mol=self.level(h), t=t)
            self.b.notes.append(n)

    def record(self):
        """Evaluator: what this inlet did on the line."""
        return {'medium': self.medium, 'port': self.port, 'holdup_mol': self.holdup, 'holdup_how': dict(self.holdup_how),
                'used_mol': self.used_mol, 'drawn_mol': dict(self.drawn), 'short_mol': self.short_mol, 'dry': self.dry,
                'store_mol': self.level(), 'sources': self.line.ids(), 'active': self.line.active,
                'changeovers': list(self.line.changeovers)}


class LineClock:
    """Wraps one runtime host's clock step (RuntimeHost.advance, as labbackend's host_update hook does) so that its LineStores are on
    the supply line in every step the runtime takes - fine steps and the idle steps the lab applies lazily alike."""

    def __init__(self, rhost, orig):
        self.rhost, self.orig = rhost, orig
        self.stores = []

    def __call__(self, dt):
        t = self.rhost.t0 + self.rhost.local_s
        for s in self.stores:
            s.before(dt, t)
        try:
            return self.orig(dt)
        finally:
            for s in self.stores:
                s.after(dt, t + dt)


def connect_store(store):
    """Put a LineStore on its runtime's clock (one LineClock per runtime host); the store becomes the line holdup."""
    rh = store.b.inst.host
    rh.flush()                                              # steps queued before the store: with the runtime's own inventory
    tap = rh.__dict__.get('advance')
    if not isinstance(tap, LineClock):
        tap = LineClock(rh, rh.advance)
        rh.advance = tap
    store.set_holdup()
    tap.stores.append(store)
    return store


# ---------------------------------------------------------------------------------------------------------------- vessel adapters
def fit_adapter(world, c, adapter='gas_adapter', about=None):
    """Container c gets gas ports <cid>:gas_in (below the liquid: sparges) and <cid>:gas_out (headspace) and is closed by the
    adapter.  The lab air in its headspace joins its ledger (dry air at 1 atm, its temperature; c.info['gas_air_added_kg'])."""
    net = network(world)
    if c.info.get('gas_adapter'):
        return net
    c.info['gas_adapter'] = adapter
    if c.closure:
        c.cap = 'on'
    V = headspace_volume_m3(c)
    n_air = P_ATM * V / (R * c.temperature_K)
    added = {}
    for sid, y in DRY_AIR.items():
        kg = n_air * y * S.molar_mass(sid)
        c.add(sid, kg)
        added[sid] = kg
        _add(net.air_added, sid, n_air * y)
    c.info['gas_air_added_kg'] = added
    name = about or c.info.get('name') or c.id
    net.add_port('%s:gas_in' % c.id, about='%s: gas inlet tube to the bottom (bubbles through the liquid)' % name, kind='vessel',
                 container=c.id, dip=True)
    net.add_port('%s:gas_out' % c.id, about='%s: gas outlet from the headspace' % name, kind='vessel', container=c.id)
    net.join('%s:gas_in' % c.id, '%s:gas_out' % c.id, 'vessel:%s' % c.id)
    return net


def remove_adapter(world, c):
    """The adapter comes off (uncapped): tubing off its ports, the ports leave the network; the ledger gas stays with the
    container (an open container vents it at the next world step)."""
    net = network(world)
    for name in ('gas_in', 'gas_out'):
        pid = '%s:%s' % (c.id, name)
        if pid in net.ports:
            if net.connected(pid):
                net.disconnect(pid)
            del net.ports[pid]
    net.joins.pop('vessel:%s' % c.id, None)
    net._nodes = None
    c.info.pop('gas_adapter', None)
    c.info.pop('gas_dissolved_mol', None)


# ---------------------------------------------------------------------------------------------------------------- robot verbs
# `chemlab robot connect A B | disconnect PORT | valve CYL open|close | regulator CYL 2bar | lines [KEY]` (generic.py dispatches
# here, see ROBOT_VERBS below).  Time: the robot's clock (robot._spend).  Reach: the robot must be at the port's station (the
# fixed lab lines of the cylinders and the H2 generator end at every station); the gripper must be empty (both hands on the nuts).
ROBOT_HELP = (
    '  chemlab robot connect PORT PORT              lay 1 m of 1/8 in. tubing between two gas ports at this station',
    '                                               (cylinder and H2-generator lines reach every station; `lines` lists ports)',
    '  chemlab robot disconnect PORT                take the tubing off that port (its gas escapes into the room)',
    '  chemlab robot valve CYLINDER open|close      the cylinder valve (at the cylinder: storage)',
    '  chemlab robot regulator CYLINDER 2bar        the two-stage regulator outlet (1-10 bar gauge; 0 = backed off)',
    '  chemlab robot lines [STATION|ID]             gas ports, tubing and cylinder gauges',
    '  chemlab robot fit-head BOTTLE | remove-head BOTTLE   a DURAN GL 45 gas washing head (frit) on an open GL 45 bottle',
    '                                               standing here: ports BOTTLE:gas_in (bubbles through) and BOTTLE:gas_out')


def _pressure_text(text):
    t = str(text).strip().lower().replace(' ', '')
    for unit, f in (('mbar', 100.0), ('kpa', 1000.0), ('mpa', 1e6), ('bar', 1e5), ('psi', 6894.757293168), ('pa', 1.0)):
        if t.endswith(unit):
            try:
                return float(t[:-len(unit)]) * f
            except ValueError:
                break
    try:
        return float(t) * 1e5                      # a bare number: bar
    except ValueError:
        raise WorldError('BAD_PRESSURE', 'cannot read the pressure %r.' % text, 'e.g. 2bar, 1.5bar, 30psi (gauge).')


def _robot_reach_port(world, robot, net, pid):
    p = net.ports.get(pid)
    if p is None:
        raise WorldError('UNKNOWN_PORT', 'no gas port %r in this lab.' % pid, 'see `chemlab robot lines`.')
    if p.remote:
        return
    st = net._station_of_port(pid)
    if st and st != robot.station:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (pid, st, robot.station),
                         '`chemlab robot goto %s` first.' % st)
    if p.kind == 'vessel':
        c = world.containers.get(p.container)
        if c is not None and c.location.get('robot'):
            raise WorldError('HELD', '%s is in the gripper: put it down first.' % c.id)


def robot_verb(world, robot, verb, pos, opts):
    """Run one gas verb for the robot; returns the reply text (raises WorldError)."""
    net = network(world)
    if verb == 'lines':
        return net.lines_text(pos[0] if pos else None)
    if robot.holding is not None and verb in ('connect', 'disconnect', 'valve', 'regulator'):
        raise WorldError('GRIPPER_FULL', 'the gripper holds %s: fittings and valves need it empty.' % robot.holding, 'place it first.')
    if verb == 'connect':
        if len(pos) != 2:
            raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot connect PORT PORT', 'e.g. chemlab robot connect cyl_n2_1:outlet '
                             'alicat_mc_1slpm_rev6:inlet (ports: chemlab robot lines)')
        for pid in pos:
            _robot_reach_port(world, robot, net, pid)
        cid = net.connect(pos[0], pos[1], by='agent', length_m=float(opts['length'].rstrip('m')) if opts.get('length') else None)
        robot._spend(ROBOT_CONNECT_S, 'connect', {'a': pos[0], 'b': pos[1], 'connection': cid})
        return 'connected %s to %s (%s, 1/8 in. tubing)' % (pos[0], pos[1], cid)
    if verb == 'disconnect':
        if len(pos) != 1:
            raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot disconnect PORT')
        _robot_reach_port(world, robot, net, pos[0])
        st = net.state(net.node_of(pos[0]))
        c = net.disconnect(pos[0])
        robot._spend(ROBOT_DISCONNECT_S, 'disconnect', {'port': pos[0], 'connection': c.id, 'p_pa': st['p_pa']})
        warn = ' (the line was at %.2f bar gauge: gas escaped)' % ((st['p_pa'] - P_ATM) / 1e5) if st['p_pa'] > P_ATM + 2e4 else ''
        return 'disconnected %s - %s%s' % (c.a, c.b, warn)
    if verb in ('valve', 'regulator'):
        if len(pos) != 2:
            raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot valve CYLINDER open|close | chemlab robot regulator CYLINDER 2bar')
        if verb == 'regulator' and getattr(net, 'drops', None) and net.drop(pos[0]) is not None:
            return _drop_regulator(world, robot, net, net.drop(pos[0]), pos[1])
        if verb == 'regulator' and pos[0] in (getattr(net, 'header_alias', None) or {}):
            pos = [net.header_alias[pos[0]], pos[1]]          # lab 5: the S 201 panel by its 3D id sets its cylinder's header
        cyl = net.cylinder(pos[0])
        st = world.station_of(cyl.location) if cyl.location else 'storage'
        if st != robot.station:
            raise WorldError('NOT_AT_STATION', 'cylinder %s stands at the %s; the robot is at the %s.' % (cyl.id, st, robot.station),
                             '`chemlab robot goto %s` first.' % st)
        if getattr(world, 'lab_stations', None) is not None and cyl.location:   # L6 doors: a cylinder in a shut gas cabinet
            from . import part_moves_world as _PMW
            _PMW.check_door(world, cyl.location, verb, what='the %s of %s' % ('valve' if verb == 'valve' else 'regulator', cyl.id))
        if verb == 'valve':
            if pos[1] not in ('open', 'close', 'closed'):
                raise WorldError('BAD_ARGUMENTS', 'valve takes open or close.')
            net.set_valve(cyl.id, pos[1] == 'open')
            robot._spend(ROBOT_VALVE_S, 'valve', {'cylinder': cyl.id, 'open': pos[1] == 'open'})
            return 'cylinder valve of %s %s (cylinder %.0f bar)' % (cyl.id, 'open' if cyl.valve_open else 'closed',
                                                                   (cyl.p_pa(net) - P_ATM) / 1e5)
        g = _pressure_text(pos[1])
        net.set_regulator(cyl.id, g)
        robot._spend(ROBOT_VALVE_S, 'regulator', {'cylinder': cyl.id, 'gauge_pa': g})
        return 'regulator of %s set to %.2f bar (gauge)%s' % (cyl.id, g / 1e5, '' if cyl.valve_open else '; the cylinder valve is closed')
    raise WorldError('UNKNOWN_VERB', 'no gas verb %r.' % verb)


def _drop_regulator(world, robot, net, d, text):
    """L6 round 'pou': `chemlab robot regulator DROP 1.5bar` - the knob of a point-of-use regulator (at the instrument it feeds)."""
    st = net._station_of_port(d.pid)
    if st and st != robot.station:
        raise WorldError('NOT_AT_STATION', 'the point-of-use regulator %s is at the %s; the robot is at the %s.' % (d.id, st, robot.station),
                         '`chemlab robot goto %s` first.' % st)
    g = _pressure_text(text)
    if g != 0.0 and not (d.lo_pa - 1e-6 <= g <= d.hi_pa + 1e-6):
        raise WorldError('OUT_OF_RANGE', 'the point-of-use regulator %s (%s) sets %g-%g bar (gauge); %.3g bar asked.' % (
            d.id, d.product.strip(), d.lo_pa / 1e5, d.hi_pa / 1e5, g / 1e5), 'set %g-%g bar, or 0 to back the knob off.' % (d.lo_pa / 1e5, d.hi_pa / 1e5))
    d.set_gauge_pa = g
    net.log.append((world.backend.now(), 'regulator', d.id, None, {'gauge_pa': g}))
    robot._spend(ROBOT_VALVE_S, 'regulator', {'regulator': d.id, 'gauge_pa': g})
    if g <= 0:
        return 'point-of-use regulator %s backed off (no outlet pressure)' % d.id
    return 'point-of-use regulator %s set to %.2f bar (gauge); its outlet gauge reads %.2f bar' % (d.id, g / 1e5, d.outlet_gauge_pa(net) / 1e5)


def robot_head(world, robot, verb, pos, opts):
    """fit-head BOTTLE: a DURAN GL 45 gas washing head (from this station's stock) replaces the cap of an open GL 45 bottle standing
    here; remove-head BOTTLE: takes it off again (the bottle stays open; tubing on it comes off)."""
    net = network(world)
    if len(pos) != 1:
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot %s BOTTLE' % verb)
    if robot.holding is not None:
        raise WorldError('GRIPPER_FULL', 'the gripper holds %s.' % robot.holding, 'place it first.')
    c = world.container(pos[0])
    robot._here(c, verb)
    if c.location.get('instrument'):
        raise WorldError('IN_INSTRUMENT', '%s stands in %s: take it out first.' % (c.id, c.where()))
    if verb == 'fit-head':
        if c.info.get('gas_adapter'):
            raise WorldError('HEAD_ON', '%s already carries a gas washing head.' % c.id)
        if 'gl45_bottle' not in set(c.fits) | {c.family}:
            raise WorldError('DOES_NOT_FIT', 'the GL 45 gas washing head fits DURAN GL 45 bottles, not %s.' % c.info.get('name'),
                             'pour the liquid into a GL 45 bottle (bottle_100ml_* in the glassware cabinet).')
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the head replaces the cap.' % c.id, '`chemlab robot uncap %s` first.' % c.id)
        st = robot.station
        if net.heads_free.get(st, 0) <= 0:
            raise WorldError('NO_HEAD', 'no free gas washing head at the %s (the lab keeps %s).' % (
                st, ', '.join('%d at the %s' % (n, k) for k, n in WASH_HEADS_STOCK.items())))
        net.heads_free[st] -= 1
        c.info['gas_head_from'] = st
        fit_adapter(world, c, adapter=WASH_HEAD, about='%s (gas washing head)' % c.id)
        robot._spend(FIT_HEAD_S, verb, {'container': c.id})
        return ('gas washing head on %s: %s:gas_in goes down to the frit (gas bubbles through the liquid), %s:gas_out leaves the '
                'headspace' % (c.id, c.id, c.id))
    if not c.info.get('gas_adapter'):
        raise WorldError('NO_HEAD', '%s carries no gas washing head.' % c.id)
    st = c.info.pop('gas_head_from', robot.station)
    remove_adapter(world, c)
    if c.closure:
        c.cap = 'off'
    net.heads_free[st] = net.heads_free.get(st, 0) + 1
    robot._spend(FIT_HEAD_S, verb, {'container': c.id})
    return 'gas washing head off %s (the bottle is open)' % c.id


ROBOT_VERBS = {v: robot_verb for v in ('connect', 'disconnect', 'valve', 'regulator', 'lines')}
ROBOT_VERBS.update({'fit-head': robot_head, 'remove-head': robot_head})

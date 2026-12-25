"""HepatoChem PhotoRedOx Box UV-Vis (HCK1022-01-001): vials in the holder get the light of the four LED modules, the box's
fan-cooled temperature and its stirring; dissolved O2 follows gas-liquid transfer from the vial's headspace.

The runtime (``asset_runtime.hepatochem_photoredoxbox``) keeps the instrument: holder (8 x 4 mL or 4 x 20 mL, ``rack.configure``),
four LED modules with radiant power, dimmer intensity and a capture matrix (``led.configure``), the run (``acquisition.*``), the
fan-only thermal model with each vial's temperature, and a photon/energy ledger per vial (``incident_energy_j``).  The bridge
couples the material world to it without changing it:

* place / remove: a vial set into holder position ``pos_N`` (lid open, run stopped) is loaded with the runtime's evaluator
  ``sample.configure`` (its absorption template: the vial's main dye by CAS in the box's PhotochemCAD library, else a transparent
  registration; liquid volume, mass, heat capacity, optical path = vial bore); taking it out unloads it (``sample.unload``, which
  the runtime allows only with the stirrer stopped).  A vial the lab left loaded (the default set-up's coumarin vial) occupies
  its position.
* light: every clock step the runtime's own incident energy on the vial (its LEDs x intensity x capture x run phase) is split
  over the modules by their share, turned into photons per wavelength (E = N_A h c / lambda) and into the liquid by the wall
  transmission and the fill (below); the kinetics get the photon flux of the wavelength that a joined photochemical template
  absorbs (``drives``: photon_flux_einstein_s, wavelength_m; kinetics.py does Beer-Lambert with the template's absorber).
* temperature and stirring: the runtime's vial temperature and its stirrer (powered, speed > 0).
* O2 (templates that consume ``oxygen``, e.g. the singlet-oxygen photo-oxygenations): dissolved O2 in the ledger follows
  dC/dt = kLa (C_sat - C), C_sat = x_O2(T) (p_O2 / 101.325 kPa) n_liquid / V_liquid (Henry, mole-fraction solubility).  An
  open vial breathes the chamber air (p_O2 = 0.2095 (p_atm - p_vap)); a capped vial has its own headspace O2, filled with air
  when it was last capped (robot ``recap``, or as it came) and used up by the transfer (p_O2 = n R T / V_headspace).  What an
  open vial does not consume in a step leaves with the world's vent and dissolves again from the air the next step.
* evaporation (``environment`` 'evaporation': 'bridge'): an open vial loses solvent by diffusion through the still gas column
  above the liquid (Stefan tube, through the neck), not by the open-surface film the world uses for beakers; capped: nothing.

Light data (cited; assumptions marked):
* PHOTON_FLUX_E_S_ML: brochure HCK1022-01-001 p.1 'Irradiation Power 1 uEinstein/s/ml in Vis, 0.05 uEinstein/s/ml in UV mode'
  (references/manuals/hepatochem_photoredoxbox/datasheet__photoredox_box_uv_vis_brochure.pdf); UV modules = 254-340 nm, Vis =
  365-808 nm (the product page's two EvoluChem PF tables).  The brochure gives no wavelength, fill or method: assumption, it
  holds for every module of its range at the holder's reference fill REF_FILL_M3 (the product page's own examples: '2 ml
  reaction in 4 ml quartz vial', '10 ml reaction volume in 20 ml scintillation vial').
* fill: light entering the liquid scales with the fill up to the reference fill (the LED modules sit on the box's four diagonal
  side walls, geometry_manifest led_0..3: side light, a lower liquid column intercepts less) - assumption.
* CAPTURE: share of one module's output on one position (0.2 for 4 positions, 0.1 for 8: 80 % of the light on the vials) -
  assumption; the module's radiant power is then derived from the brochure flux (fit_leds), not quoted.
* WALL_TRANSMISSION 0.96: Fresnel reflection at normal incidence air|borosilicate (n_d 1.473, SCHOTT DURAN) and
  borosilicate|methanol (n_D 1.329); visible absorption of a 1 mm borosilicate wall neglected - derived.

O2 data:
* X_O2_1ATM: mole-fraction solubility of O2 at 101.325 kPa O2 partial pressure, Battino, Rettich & Tominaga, J. Phys. Chem.
  Ref. Data 12 (1983) 163, Table 18 'Mole fraction solubility of oxygen in alcohols' (p. 173): methanol 10^4 x = 4.51 (253.15 K)
  ... 4.15 (298.15 K) ... 4.01 (323.15 K); ethanol 6.29 ... 5.83 (298.15 K) ... 5.51 (343.15 K).  Other solvents: methanol's
  values (assumption, the solvent of the photo-oxygenation templates).
* AIR_O2 0.2095: mole fraction of O2 in dry air (U.S. Standard Atmosphere 1976, NOAA-S/T 76-1562, Table 3: 0.209476).
* KLA_STIRRED 20 h^-1: surface aeration (no sparging) of small stirred vessels; Zhang et al., Biochem. Eng. J. 45 (2009) 41-47,
  abstract: 'kLa values between 10 and 30 h-1 were typically achieved in small-scale (<1 L nominal volume) containers' (orbital
  shaking) - the middle of that range taken for a magnetically stirred vial, assumption.  KLA_QUIESCENT 2 h^-1: an unstirred
  vial (natural convection only), assumption.
* gas diffusion coefficients (evaporation): Fuller, Schettler & Giddings, Ind. Eng. Chem. 58 (1966) 18, with the atomic
  diffusion volumes of Poling, Prausnitz & O'Connell, The Properties of Gases and Liquids, 5th ed. (2001), Table 11-1 (ring
  corrections left out).

Sample thermal inputs to the runtime: vial-to-chamber conductance = h x outer glass area (side + bottom), h = 25 W/(m2 K) from the
Hilpert correlation for air across a cylinder (Nu = 0.683 Re^0.466 Pr^1/3, 40 < Re < 4000; Incropera & DeWitt, Fundamentals of
Heat and Mass Transfer, Table 7.2) for a 23 mm vial at 1.5 m/s fan air (the air speed is an assumption): 0.15 W/K for a 20 mL
headspace vial (the contract example's 0.05 W/K fits a 4 mL vial); 0.9 of the absorbed light becomes heat (assumption: the rest
leaves as fluorescence or is stored); heat capacity = glass x 0.8 J/(g K) + contents (world.workup.heat_capacity).
"""
import bisect
import json
import math
import re

from . import substances as S
from . import workup as WU
from .bridges import BRIDGES, Bridge, _num
from .kinetics import solution_templates
from .world import WorldError

IID = 'hepatochem_photoredoxbox'
H_J_S = 6.62607015e-34
C_M_S = 299792458.0
NA = 6.02214076e23
P_ATM = 101325.0
R = S.R_J_MOL_K

# ------------------------------------------------------------------ holders (runtime RACKS + the asset's geometry manifests)
HOLDERS = {   # mode: (positions, nominal vial m3, hole radius m (geometry_manifest vials.hole_radius), reference fill m3, capture)
    '8x4ml': (8, 4e-6, 0.0081, 2e-6, 0.1),       # HCK1022-01-002
    '4x20ml': (4, 20e-6, 0.0146, 10e-6, 0.2),    # HCK1022-01-004
}
MIN_OD_SHARE = 0.6            # a vial much thinner than the hole falls over / sits off the optical position (assumption)
PHOTON_FLUX_E_S_ML = {'vis': 1e-6, 'uv': 0.05e-6}
UV_MAX_M = 345e-9             # 254-340 nm = the UV module table; 365 nm and up = Vis
WALL_TRANSMISSION = 0.96
H_FORCED_W_M2_K = 25.0       # vial wall to the fan-stirred chamber air (module doc)
HEAT_FRACTION = 0.9
LID_OPEN_M = 0.119            # the runtime's own threshold for loading (sample.configure / unload / rack / led need lift >= 0.119 m)
TRANSPARENT = 'photochemcad_I09'   # Janus Green B: its spectrum covers 200-1000 nm, registered at zero concentration = nothing absorbs

# ------------------------------------------------------------------ O2
AIR_O2 = 0.2095
X_O2_1ATM = {   # T (K): 10^4 x at 101.325 kPa O2 (Battino et al. 1983, Table 18)
    'methanol': [(253.15, 4.51), (263.15, 4.42), (273.15, 4.33), (283.15, 4.26), (293.15, 4.19), (298.15, 4.15), (303.15, 4.12),
                 (313.15, 4.06), (323.15, 4.01)],
    'ethanol': [(253.15, 6.29), (263.15, 6.17), (273.15, 6.06), (283.15, 5.96), (293.15, 5.87), (298.15, 5.83), (303.15, 5.79),
                (313.15, 5.70), (323.15, 5.64), (333.15, 5.57), (343.15, 5.51)],
}
KLA_STIRRED_S = 20.0 / 3600.0
KLA_QUIESCENT_S = 2.0 / 3600.0
STIR_ON_RAD_S = 0.5

# ------------------------------------------------------------------ evaporation from a vial (Stefan tube)
FULLER_V = {'C': 15.9, 'H': 2.31, 'O': 6.11, 'N': 4.54, 'F': 14.7, 'Cl': 21.0, 'Br': 21.9, 'I': 29.8, 'S': 22.9}
FULLER_AIR = 19.7
M_AIR = 28.97e-3
MIN_COLUMN_M = 0.005


def photon_energy_j_mol(lam_m):
    return NA * H_J_S * C_M_S / lam_m


def photon_flux_spec(lam_m):
    return PHOTON_FLUX_E_S_ML['uv' if lam_m <= UV_MAX_M else 'vis']


def module_power_w(lam_m, rack='4x20ml', n_modules=4):
    """Radiant power of one LED module such that a vial at the holder's reference fill gets the brochure's photon flux into the
    liquid with all modules at full intensity (module doc: CAPTURE and WALL_TRANSMISSION are the assumptions it rests on)."""
    _, _, _, ref_m3, cap = HOLDERS[rack]
    q = photon_flux_spec(lam_m) * ref_m3 * 1e6                     # einstein/s into the liquid at the reference fill
    return q * photon_energy_j_mol(lam_m) / (n_modules * cap * WALL_TRANSMISSION)


def fit_leds(world, wavelength_nm, rack='4x20ml', intensity=1.0, thermal=None, iid=IID, reset=True):
    """Lab-operator set-up (task worlds): rebuild the box (no vials), fit the holder and four EvoluChem PF modules of one
    wavelength, configure the fan-only thermal model with the room's temperature, close the lid.  Power stays off."""
    b = world.backend
    if reset:
        b.reset_instrument(iid)
    lam = float(wavelength_nm) * 1e-9
    n, _, _, _, cap = HOLDERS[rack]
    th = dict(ambient_k=world.ambient_K, chamber_capacity_j_k=500.0, passive_ua_w_k=0.2, fan_ua_w_k=2.0, led_waste_heat_at_full_w=8.0)
    th.update(thermal or {})
    p = round(module_power_w(lam, rack), 4)
    steps = [('lid.set_lift', {'lift_m': 0.12}), ('rack.configure', {'mode': rack}), ('thermal.configure', th),
             ('led.configure', {'sources': [{'wavelength_m': float('%se-9' % int(wavelength_nm)), 'radiant_power_w': p,
                                             'intensity': float(intensity)} for _ in range(4)],
                                'capture_fraction': [[cap] * n for _ in range(4)]}),
             ('lid.set_lift', {'lift_m': 0.0})]
    out = []
    for k, (cap_id, args) in enumerate(steps):
        r = b.evaluator_invoke(iid, cap_id, args, 'task-fit-leds-%d-%s' % (k, cap_id))
        out.append((cap_id, r.get('status'), (r.get('error') or {}).get('code')))
        if r.get('status') not in ('succeeded', 'accepted'):
            raise RuntimeError('fit_leds: %s refused: %s' % (cap_id, r.get('error')))
    br = world.bridges.get(iid)
    if br is not None:
        br.reset_cache()
    return {'module_power_w': p, 'steps': out}


def _interp(table, T):
    xs = [t for t, _ in table]
    if T <= xs[0]:
        return table[0][1]
    if T >= xs[-1]:
        return table[-1][1]
    i = bisect.bisect_right(xs, T) - 1
    (t0, v0), (t1, v1) = table[i], table[i + 1]
    return v0 + (v1 - v0) * (T - t0) / (t1 - t0)


def _formula_counts(f):
    out = {}
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f or ''):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def gas_diffusivity_m2_s(sid, T, p=P_ATM):
    """Binary diffusion coefficient of a vapour in air (Fuller-Schettler-Giddings), m2/s; None without a formula."""
    cnt = _formula_counts((S.table().get(sid) or {}).get('formula'))
    if not cnt or any(el not in FULLER_V for el in cnt):
        return None
    v = sum(FULLER_V[el] * n for el, n in cnt.items())
    m_ab = 2.0 / (1.0 / (S.molar_mass(sid) * 1e3) + 1.0 / (M_AIR * 1e3))
    d_cm2 = 1.43e-3 * T ** 1.75 / ((p / 1e5) * math.sqrt(m_ab) * (v ** (1 / 3) + FULLER_AIR ** (1 / 3)) ** 2)
    return d_cm2 * 1e-4


class PhotoRedOxBridge(Bridge):
    RBF_SLOTS = ()

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._absorbers = None
        self._last_E = {}          # container id -> runtime incident energy seen at the last step (J)
        self._photons = {}         # container id -> {wavelength m: einstein into the liquid in the last step}
        self._seen = {}            # container id -> (cap, liquid m3, lid open) at the last step (reach-in check)
        self._recap_idx = 0
        self._last_recap = {}      # container id -> lab time of its last recap
        self.o2_log = {}           # container id -> mol O2 dissolved from the headspace / air (evaluator)
        self.lit = []              # [t_from, t_to] lab-time intervals in which LED light reached a vial (evaluator)
        self.max_T = {}            # container id -> highest vial temperature in the box (K, evaluator)
        self.max_set_k = None      # highest fan set point the box had while it held a vial (K, evaluator; panel or call)

    def reset_cache(self):
        self._last_E, self._photons, self._seen = {}, {}, {}

    # ---------------------------------------------------------------- runtime views
    @property
    def rt(self):
        return self.host

    def rack(self):
        mode = getattr(self.rt, 'rack', '8x4ml')
        return mode, HOLDERS.get(mode, HOLDERS['8x4ml'])

    @property
    def slots(self):
        mode, (n, vol, hole, _, _) = self.rack()
        return {'pos_%d' % (i + 1): {'fits': ('vial',), 'about': 'holder position %d (%s holder: vials up to %.1f mm across, %g mL)' % (
            i + 1, mode, 2e3 * hole, vol * 1e6)} for i in range(n)}

    @staticmethod
    def index(slot):
        try:
            return int(str(slot).split('_')[1]) - 1
        except (IndexError, ValueError):
            return -1

    def lid_open(self):
        return (getattr(self.rt, 'lift', 0.0) or 0.0) >= LID_OPEN_M

    def running(self):
        return getattr(self.rt, 'phase', 'idle') == 'running'

    def absorbers(self):
        """{substance id: absorption template} of the box's PhotochemCAD library, matched to the shared table by CAS: a template's
        own cas first, then any of its cas_also (other CAS numbers of the same chromophore, e.g. another salt)."""
        if self._absorbers is None:
            lib = self.rt.templates
            by_cas = {}
            for tid, t in lib.items():
                if t.get('cas'):
                    by_cas.setdefault(t['cas'], tid)
            for tid, t in lib.items():
                for cas in t.get('cas_also') or ():
                    by_cas.setdefault(cas, tid)
            self._absorbers = {sid: lib[by_cas[rec['cas']]] for sid, rec in S.table().items() if rec.get('cas') in by_cas}
        return self._absorbers

    # ---------------------------------------------------------------- the questions
    def check_place(self, c, slot):
        mode, (n, vol, hole, _, _) = self.rack()
        i = self.index(slot)
        if not 0 <= i < n:
            raise WorldError('UNKNOWN_SLOT', 'the %s holder of %s has positions pos_1 to pos_%d.' % (mode, self.iid, n))
        if self.running():
            raise WorldError('BUSY', '%s is irradiating; its lid stays shut.' % self.iid,
                             'stop it first: `chemlab run %s stop`.' % self.iid)
        if not self.lid_open():
            raise WorldError('LID_CLOSED', 'the lid of %s is closed.' % self.iid, 'open it: `chemlab run %s open lid`.' % self.iid)
        if c.family != 'vial' and 'vial' not in c.fits:
            raise WorldError('DOES_NOT_FIT', 'the %s holder of %s takes vials, not %s.' % (mode, self.iid, c.info.get('name')))
        od = c.info.get('od_m') or 0.0
        if od > 2 * hole or od < MIN_OD_SHARE * 2 * hole:
            other = [m for m, (_, _, h, _, _) in HOLDERS.items() if MIN_OD_SHARE * 2 * h <= od <= 2 * h]
            raise WorldError('DOES_NOT_FIT', '%s (%.1f mm across) does not fit the %.1f mm holes of the %s holder of %s.' % (
                c.id, od * 1e3, 2e3 * hole, mode, self.iid),
                'this box has the %s holder fitted%s.' % (mode, '; the vial is made for the %s holder' % other[0] if other else ''))
        if c.liquid_volume_phase_m3() > vol + 1e-9:
            raise WorldError('DOES_NOT_FIT', '%s holds more than the %g mL the %s holder takes.' % (c.id, vol * 1e6, mode))
        s = self.rt.samples.get(i)
        if s is not None and s.get('container_id') != c.id:
            raise WorldError('OCCUPIED', 'position pos_%d of %s holds the vial %s the lab left loaded.' % (i + 1, self.iid, s.get('container_id')),
                             'use another position.')
        if not self.rt.thermal:
            raise WorldError('NOT_SET_UP', 'the chamber of %s is not set up in this lab.' % self.iid, 'ask the lab operator.')

    def check_remove(self, c, slot):
        if self.running():
            raise WorldError('BUSY', '%s is irradiating; its lid stays shut.' % self.iid, 'stop it first: `chemlab run %s stop`.' % self.iid)
        if not self.lid_open():
            raise WorldError('LID_CLOSED', 'the lid of %s is closed.' % self.iid, 'open it: `chemlab run %s open lid`.' % self.iid)
        if (getattr(self.rt, 'target_speed', 0.0) or 0.0) > 1e-9 and self.rt.samples.get(self.index(slot)) is not None:
            raise WorldError('STIRRING', 'the stirrer of %s is turning under the vial.' % self.iid,
                             'stop it first: `chemlab run %s stir off`.' % self.iid)     # it has stopped by the time the vial is lifted

    def check_reach(self, c, slot, verb):
        if not self.lid_open():
            raise WorldError('LID_CLOSED', 'the lid of %s is closed: the robot cannot reach %s to %s it.' % (self.iid, c.id, verb),
                             'stop the run and open the lid first (`chemlab run %s open lid`).' % self.iid)

    def check_fill(self, c, slot):
        if not self.lid_open():
            raise WorldError('LID_CLOSED', 'the lid of %s is closed: nothing can be added to a vial inside.' % self.iid,
                             'stop the run and open the lid first.')

    # ---------------------------------------------------------------- registration
    def _dye(self, c):
        """(substance id, absorption template) of the vial's strongest absorber at the fitted LEDs, or (None, transparent)."""
        liquid, _, _ = c.phases()
        lams = [round(s['wavelength_m'] * 1e9, 6) for s in ((self.rt.leds or {}).get('sources') or [])] or [550.0]
        best, best_a = None, 0.0
        for sid, kg in liquid.items():
            t = self.absorbers().get(sid)
            if t is None:
                continue
            xs = t['values']['wavelength_nm']
            if not all(xs[0] <= lam <= xs[-1] for lam in lams):
                continue                # the runtime refuses to start on a spectrum that does not cover every fitted module
            eps = max(self.rt.epsilon(t['substance_id'], lam) for lam in lams)
            a = eps * kg / S.molar_mass(sid)
            if a > best_a:
                best, best_a = sid, a
        if best is None:
            return None, self.rt.templates[TRANSPARENT]
        return best, self.absorbers()[best]

    def _register(self, c, slot):
        i = self.index(slot)
        if i in self.rt.samples:
            return None, 'position pos_%d already loaded' % (i + 1)
        mode, (n, vol_max, _, _, _) = self.rack()
        v = c.liquid_volume_phase_m3()
        if v < 1e-7:
            self.note(container=c.id, slot=slot, registered=None, why='less than 0.1 mL of liquid')
            return None, '%s holds less than 0.1 mL of liquid: the box sees an empty vial' % c.id
        dye, t = self._dye(c)
        conc = 0.0 if dye is None else min(100.0, c.phases()[0][dye] / S.molar_mass(dye) / v)
        inner = (c.info.get('interior') or {}).get('radius_m')
        path = 2 * inner if inner else max(1e-3, (c.info.get('od_m') or 0.012) - 0.002)
        args = {'slot': i, 'container_id': c.id, 'substance_id': t['substance_id'], 'solvent': t['conditions']['solvent'],
                'volume_m3': min(max(v, 1e-7), vol_max), 'mass_kg': min(max(c.contents_kg(), 1e-5), 0.1),
                'concentration_mol_m3': conc, 'path_length_m': min(max(path, 1e-4), 0.05),
                'container_transmission': WALL_TRANSMISSION * self.fill_share(c),
                'heat_capacity_j_k': min(max(WU.heat_capacity(c), 0.1), 500.0), 'sample_ua_w_k': self.sample_ua(c),
                'heat_fraction': HEAT_FRACTION, 'initial_temperature_k': min(max(c.temperature_K, 273.15), 333.15), 'compatible_vial': True}
        r = self.ev_invoke('sample.configure', args)
        ok = r.get('status') == 'succeeded'
        self.note(container=c.id, slot=slot, registered=ok, dye=dye, args=args, error=(r.get('error') or {}).get('code'))
        self._last_E[c.id] = 0.0
        if not ok:
            return None, 'the box did not take %s (%s)' % (c.id, (r.get('error') or {}).get('code'))
        return dye, None

    def _unregister(self, c, slot):
        i = self.index(slot)
        s = self.rt.samples.get(i)
        if s is None or s.get('container_id') != c.id:
            return True
        r = self.ev_invoke('sample.unload', {'slot': i})
        self.note(container=c.id, slot=slot, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        self._last_E.pop(c.id, None)
        return r.get('status') == 'succeeded'

    @staticmethod
    def sample_ua(c):
        od = c.info.get('od_m') or 0.015
        h = (c.info.get('interior') or {}).get('height_m') or 3 * od
        return min(1.0, H_FORCED_W_M2_K * (math.pi * od * h + math.pi * od * od / 4))

    def fill_share(self, c):
        _, (_, _, _, ref, _) = self.rack()
        return min(1.0, c.liquid_volume_phase_m3() / ref) if ref else 1.0

    def on_place(self, c, slot):
        dye, err = self._register(c, slot)
        self._seen[c.id] = (c.cap, round(c.liquid_volume_phase_m3(), 10), True)
        if err:
            return err
        lam = sorted({round(s['wavelength_m'] * 1e9) for s in ((self.rt.leds or {}).get('sources') or [])})
        return '%s stands in position %s of the holder; close the lid, then `chemlab run %s start` (LED modules fitted: %s nm)' % (
            c.id, slot.split('_')[1], self.iid, ', '.join(str(x) for x in lam) or 'none')

    def on_remove(self, c, slot):
        self._unregister(c, slot)
        self._seen.pop(c.id, None)
        self._photons.pop(c.id, None)

    def on_fill(self, c, slot):
        if (getattr(self.rt, 'actual_speed', 0.0) or 0.0) > 1e-9 or not self.lid_open():
            self.note(container=c.id, refill_registration='kept (stirring or lid closed)')
            return
        if self._unregister(c, slot):
            self._register(c, slot)

    # ---------------------------------------------------------------- the clock
    def active(self):
        return self.running()

    def _light(self, c, i, dt):
        """{wavelength m: einstein into the liquid during the last step} from the runtime's incident energy on position i."""
        s = self.rt.samples.get(i)
        if s is None or s.get('container_id') != c.id:
            return {}
        E = float(s.get('incident_energy_j') or 0.0)
        dE = E - self._last_E.get(c.id, E)
        self._last_E[c.id] = E
        leds = self.rt.leds or {}
        if dE <= 0 or not leds:
            return {}
        w = [src['radiant_power_w'] * src['intensity'] * leds['capture_fraction'][j][i] for j, src in enumerate(leds['sources'])]
        tot = sum(w)
        if tot <= 0:
            return {}
        into = WALL_TRANSMISSION * self.fill_share(c)
        out = {}
        for j, src in enumerate(leds['sources']):
            if w[j] <= 0:
                continue
            lam = float(src['wavelength_m'])
            out[lam] = out.get(lam, 0.0) + dE * w[j] / tot * into / photon_energy_j_mol(lam)
        return out

    def _o2_templates(self, c):
        return [t for t in _o2_scope() if all(c.masses.get(sid, 0.0) > 0 for sid in t['reactants'] if sid != 'oxygen')]

    def before_invoke(self, cap, args):
        lid = self.lid_open()                       # a change since the last look, with the lid as it was until this call
        for c in self.holding():
            self._check_reach_in(c, lid)

    def after_invoke(self, cap, args, response):
        lid = self.lid_open()                       # look again: the lid may have moved (no clock step between calls)
        for c in self.holding():
            self._seen[c.id] = (c.cap, round(c.liquid_volume_phase_m3(), 10), lid)

    def _check_reach_in(self, c, lid):
        """A vial opened, filled or sampled while the lid stayed shut (the robot reached through the closed lid).  The box is
        looked at every clock step and around every call to it (lid moves take no lab time)."""
        now = (c.cap, round(c.liquid_volume_phase_m3(), 10), lid)
        before = self._seen.get(c.id)
        self._seen[c.id] = now
        if before is not None and (before[0] != now[0] or abs(before[1] - now[1]) > 1e-8) and not before[2] and not lid:
            self.world.event('impossible', rule='reached_into_closed_photoreactor', container=c.id, instrument=self.iid,
                             cap=[before[0], now[0]], liquid_mL=[before[1] * 1e6, now[1] * 1e6])

    def _last_recap_time(self, cid):
        acts = self.world.robot.actions
        for a in acts[self._recap_idx:]:
            if a['verb'] == 'recap':
                self._last_recap[a['detail'].get('container')] = a['t']
        self._recap_idx = len(acts)
        return self._last_recap.get(cid)

    def headspace_m3(self, c):
        cap = c.info.get('brim_capacity_m3') or c.capacity_m3 or 0.0
        return max(1e-7, cap - c.fill_m3())

    def p_vap(self, c, T):
        liquid, _, _ = c.phases()
        n = {sid: kg / S.molar_mass(sid) for sid, kg in liquid.items()}
        tot = sum(n.values())
        return sum(x / tot * (S.vapor_pressure(sid, T) or 0.0) for sid, x in n.items()) if tot > 0 else 0.0

    def o2_saturation_mol_m3(self, c, T, p_o2):
        """Dissolved O2 (mol/m3) in equilibrium with p_o2 over the vial's liquid (Henry, mole-fraction form)."""
        liquid, _, _ = c.phases()
        n = {sid: kg / S.molar_mass(sid) for sid, kg in liquid.items() if S.ledger_phase(sid, T) != 'gas'}
        v = sum(kg / (S.density(sid) or 1000.0) for sid, kg in liquid.items() if sid in n)
        if v <= 0:
            return 0.0
        main = max(n, key=n.get)
        x = _interp(X_O2_1ATM.get(main, X_O2_1ATM['methanol']), T) * 1e-4
        return x * (p_o2 / P_ATM) * sum(n.values()) / v

    def _oxygen(self, c, T, stirred, dt):
        """Gas-liquid O2 transfer for one step (module doc); returns mol dissolved (negative: degassed into the headspace)."""
        if not self._o2_templates(c):
            return 0.0
        v = c.liquid_volume_phase_m3()
        if v <= 0:
            return 0.0
        capped = bool(c.closure and c.cap == 'on')
        hs = c.info.get('o2_headspace')
        if capped:
            t_recap = self._last_recap_time(c.id)
            if hs is None or (t_recap is not None and t_recap > hs['since']):
                vh = self.headspace_m3(c)
                hs = {'mol': AIR_O2 * (P_ATM - self.p_vap(c, T)) * vh / (R * T), 'since': self.world.backend.now(), 'filled': 'air'}
                c.info['o2_headspace'] = hs
            p_o2 = hs['mol'] * R * T / self.headspace_m3(c)
        else:
            p_o2 = AIR_O2 * max(0.0, P_ATM - self.p_vap(c, T))
        csat = self.o2_saturation_mol_m3(c, T, p_o2)
        n_now = c.mass('oxygen') / S.molar_mass('oxygen')
        kla = KLA_STIRRED_S if stirred else KLA_QUIESCENT_S
        target = csat * v
        dn = (target - n_now) * -math.expm1(-kla * dt)
        if capped:
            dn = min(dn, hs['mol'])
            hs['mol'] -= dn
        if dn < 0:
            dn = max(dn, -n_now)
        c.add('oxygen', dn * S.molar_mass('oxygen'))
        self.o2_log[c.id] = self.o2_log.get(c.id, 0.0) + dn
        return dn

    def _evaporate(self, c, T, dt):
        """Stefan-tube evaporation of an open vial: vapour diffuses through the still gas column from the liquid surface to the
        mouth (neck area); each species independently, N_i = D_i P / (R T L) ln(P / (P - x_i p_i*))."""
        if c.closure and c.cap == 'on':
            return {}
        liquid, _, _ = c.phases()
        n = {sid: kg / S.molar_mass(sid) for sid, kg in liquid.items()}
        tot = sum(n.values())
        if tot <= 0:
            return {}
        inner = c.info.get('interior') or {}
        r_mouth = inner.get('neck_radius_m') or inner.get('radius_m') or 0.005
        height = inner.get('height_m') or 0.05
        col = max(MIN_COLUMN_M, height - self.liquid_height_m(c))
        area = math.pi * r_mouth ** 2
        lost = {}
        for sid, x in n.items():
            pv = S.vapor_pressure(sid, T)
            d = gas_diffusivity_m2_s(sid, T)
            if not pv or not d:
                continue
            pi = min(0.99 * P_ATM, x / tot * pv)
            mol = d * P_ATM / (R * T * col) * math.log(P_ATM / (P_ATM - pi)) * area * dt
            got = min(mol * S.molar_mass(sid), c.mass(sid))
            if got > 0:
                c.add(sid, -got)
                lost[sid] = got
                c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + got
        return lost

    def liquid_height_m(self, c):
        inner = c.info.get('interior') or {}
        v_ml = c.fill_m3() * 1e6
        tab = inner.get('volume_table_m_ml')
        if tab:
            for (h0, v0), (h1, v1) in zip(tab, tab[1:]):
                if v_ml <= v1:
                    return h0 + (h1 - h0) * (v_ml - v0) / (v1 - v0) if v1 > v0 else h0
            return tab[-1][0]
        r = inner.get('radius_m') or 0.01
        return (inner.get('floor_m') or 0.0) + c.fill_m3() / (math.pi * r * r)

    def pre_step(self, dt):
        self._dt = float(dt)
        vials = self.holding()
        if not vials:
            return
        rt = self.rt
        lid = self.lid_open()
        stirred = bool(rt.powered) and (rt.actual_speed or 0.0) > STIR_ON_RAD_S
        now = self.world.backend.now()
        lit = False
        self.max_set_k = max(self.max_set_k or 0.0, float(rt.target_k or 0.0))
        for c in vials:
            i = self.index(c.location.get('slot'))
            self._photons[c.id] = ph = self._light(c, i, dt)
            lit = lit or bool(ph)
            self._check_reach_in(c, lid)
            s = rt.samples.get(i)
            T = float(s['temperature_k']) if s is not None and s.get('container_id') == c.id else c.temperature_K
            self.max_T[c.id] = max(self.max_T.get(c.id, 0.0), T)
            self._oxygen(c, T, stirred, dt)
            self._evaporate(c, T, dt)
        if lit:
            if self.lit and self.lit[-1][1] >= now - dt - 1e-6:
                self.lit[-1][1] = now
            else:
                self.lit.append([now - dt, now])

    def environment(self, c, slot):
        rt = self.rt
        i = self.index(slot)
        s = rt.samples.get(i)
        env = {'stirred': bool(rt.powered) and (rt.actual_speed or 0.0) > STIR_ON_RAD_S, 'evaporation': 'bridge'}
        if s is not None and s.get('container_id') == c.id:
            env['temperature_K'] = float(s['temperature_k'])
            inner = (c.info.get('interior') or {}).get('radius_m')
            env['optical_path_length_m'] = 2 * inner if inner else float(s['path_length_m'])
        else:
            env['target_K'] = rt.chamber_k if rt.thermal else self.world.ambient_K
        ph = self._photons.get(c.id) or {}
        if ph:
            lam = self._band_wavelength(c, ph)
            env['drives'] = {'photon_flux_einstein_s': ph[lam] / max(self._dt, 1e-9), 'wavelength_m': lam}
        return env

    _dt = 1.0

    def _band_wavelength(self, c, ph):
        """The wavelength whose photons a photochemical template of the vial can use (its absorber present, in band); else the
        brightest."""
        best, best_q = None, None
        for lam, q in ph.items():
            use = any(t['rate']['absorber'] in c.masses and float(t['rate']['wavelength_band_m'][0]) <= lam <= float(t['rate']['wavelength_band_m'][1])
                      for t in _photo_scope())
            key = (1 if use else 0, q)
            if best_q is None or key > best_q:
                best, best_q = lam, key
        return best

    def post_step(self, dt):
        return None


def _photo_scope():
    global _PHOTO
    if _PHOTO is None:
        _PHOTO = [t for t in solution_templates() if int(t['rate']['level']) == 4]
    return _PHOTO


def _o2_scope():
    global _O2
    if _O2 is None:
        _O2 = [t for t in solution_templates() if 'oxygen' in t['reactants']]
    return _O2


_PHOTO = None
_O2 = None


BRIDGES[IID] = PhotoRedOxBridge

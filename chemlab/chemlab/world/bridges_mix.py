"""Mixing, dispensing, dosing and temperature-chamber instruments in the material world.

Each bridge takes containers from the robot into slots the manual describes, lets the instrument's runtime run its own process and
applies to the ledger what that process does to the matter.  The runtimes model their own physics (bath fluid and controller,
climate chamber air and sample sorption, ULT cabinet and item enthalpy, water purification and volumetric dispense); a bridge
passes what is really in a container to the runtime through its trusted-host calls and books what the runtime moves back into
the ledger.  Manuals: local copies under Chemistry-Sim/references/manuals/<id>/ (never published), PDF page numbers.

JULABO CORIO CD-200F (``CorioBathBridge``; manual 30001664.F "CORIO CD", data sheet 9012701)
  Slot ``bath``: a vessel set into the open bath (usable bath opening 13 x 15 cm, bath depth 15 cm - manual p.18 / data sheet
  "5.1 x 5.9 / 5.9 in"), clamped (a round-bottom flask stands here: RBF_SLOTS).  The bath lid must be open to put a vessel in or
  take it out (``scene.set_bath_lid``; manual p.52: "with the material to be temperature-controlled in place ... close the bath
  opening with the bath lid").  The vessel exchanges heat with the bath fluid at the runtime's bath temperature
  (thermal.temperature_k, the controller's own exact model): UA = U x wetted wall (the vessel's outer cylinder up to its liquid
  level plus its bottom), U composed of the inside film (natural convection of the unstirred contents, 300 W/(m2 K)), the glass
  wall (1.5 mm borosilicate, k = 1.2 W/(m K): SCHOTT DURAN technical data -> 800 W/(m2 K)) and the bath-side film (circulating
  internally - flow lever 'internal', manual p.54 - forced convection 1000 W/(m2 K); otherwise natural convection 300 W/(m2 K));
  film values: Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, Table 1.1 ranges (the same choices as
  bridges_sampleprep.ElmaS60HBridge and bridges_rv10.H_STILL).  The bath (4.5 kg of water in the default lab, 18.8 kJ/K) is taken
  as an ideal heat sink for a gram-scale vessel (assumption; a 100 mL flask 40 K hotter than the bath would warm it by < 1 K).
  Heat of reaction: the world's kinetics records the heat of reaction (kinetics.heat_J) but does not feed it back (the instrument
  under a vessel owns its temperature); a vessel in this bath is the bath's, so the bridge adds the heat released since the last
  step to the vessel's temperature (Q / C, workup.heat_capacity) and the bath takes it away through UA - an exotherm is felt.

ELGA PURELAB flex 3 (``PurelabBridge``; operator manual MANU40961 "PURELAB flex", PDF pages)
  Slot ``dispense``: a vessel under the dispense handset (manual p.6-7: flexible dispense tube on the arm, dispense tip).  The
  runtime meters every dispense (manual / auto volume, profile, calibration: its volumetric model with the calibration factor and
  the evaluator's dispense error) into a host receiver; the bridge connects the vessel as that receiver (``connect_receiver``)
  and books the water that really flowed (the runtime's receiver volume) at the runtime's water temperature, with the density of
  water from the CIPM formula (Tanaka et al., Metrologia 38 (2001) 301, Eq. 1).  The default lab's virtual 2 L bottle is taken
  away when the world starts (no ledger container stands for it): with no vessel under the tip the unit refuses a dispense.
  Product water: Type I, 18.2 MOhm cm at 25 C, TOC typically < 5 ppb (manual p.22, 13.7) - the ledger holds it as water; the
  runtime's readings at the time of the dispense go into the bridge note.  Volumetric accuracy +/- 10 mL or 3 % (whichever is
  greater), calibration every 10 L or 7 days with a point-of-use filter (manual p.5, 1.6): the runtime's calibration procedure.
  A capped vessel or an overfilled one spills (events).  The vessel can be put in or taken out only while nothing is dispensing.

BINDER KBF 115 (``KBF115Bridge``; operating manual 7001-0569 "KBF / KBF-UL / KBF PRO (E7)", data sheet 2022)
  Slots ``shelf_<n>_<p>``: positions p = 1-6 on the runtime's racks n (2 in the default lab; 600 x 483 mm each: assumption of six
  dish positions for the robot).  The outer door and the inner glass door must be open (the runtime's own loading rule: outer
  >= 1.30 rad, glass >= 1.20 rad).  A container placed is registered with the runtime's sample model (``sample.place``: the
  deliquescence humidities of Greenspan 1977, the measured water-activity branches and adsorption isotherms of its sorption
  library) with its main solid, its water, its exposed area (the container's opening) and its own mass; the water the runtime
  moves into or out of the sample (sorption, deliquescence, a condensate film, drying) is booked into the ledger every step, and
  the container takes the sample temperature.  A capped container is an inert load (heat only, no vapour exchange); an open one
  whose liquid is not water is an inert load and its liquid evaporates by the world's own model.  Manual p.16 ("Requirements for
  the chamber load": no flammable or explosive solvent; the operating temperature below the flash point): a flammable liquid in
  the chamber is a safety event (the robot can physically put it in, as bridges_sampleprep.FD56Bridge records for the drying
  oven).

Eppendorf CryoCube F570n (``CryoCubeBridge``; operating manual 004550117901-00/102020, brochure AA01016520)
  Slots ``compartment_<n>_<p>``: positions p = 1-6 in the five compartments behind their insulated inner doors (manual: 5
  compartments, 4 shelves, 65 kg per shelf).  The outer door open >= 1.40 rad (handle unlocked, pressure equalised: the
  runtime's own rules) and the compartment's inner door >= 1.20 rad (the runtime's loading rule).  A container placed is loaded
  into the runtime as an item (``load.place``): its water (liquid and frozen), its other contents and its container mass with
  the runtime's material heat capacities (polymer 1920 J/(kg K) for plastic vessels and organic contents - organic liquids lie
  at 1.7-2.5 kJ/(kg K); aluminium 900 J/(kg K) stands for glass, whose 800 J/(kg K) (workup.CP_GLASS) the runtime has no entry
  for - assumptions, stated).  The container takes the item temperature of the runtime's enthalpy model (truth.items), so the
  cabinet feels the warm load and the item cools at the compartment's air temperature; the world's own freezing (unitops.FREEZING:
  freezing point, latent heat, eutectics) decides what is frozen at that temperature.
"""
import math

from . import substances as S
from . import written as NW
from . import workup as WU
from . import layout as L
from .bridges import BRIDGES, Bridge, _num, register_robot_verbs
from .world import WorldError

FLAMMABLE_CODES = ('H224', 'H225', 'H226')        # GHS flammable liquids categories 1-3 (flash point <= 60 C)

# consumables places (round 5 self-service): the THINKY containers next to the ARE-310 (manual p.22: three 300 ml
# containers No.002 come with the unit) and the B-D syringes next to the NE-1000 (its manual 12.7 table) - stocked by those bridges
MIX_DRAWER, PUMP_DRAWER = 'mix_drawer', 'pump_drawer'
L.register_place(MIX_DRAWER, 'workup', ['X%d' % k for k in range(1, 9)],
                 'drawer at the sample-preparation bench: THINKY 300 ml standard containers No.002 for the ARE-310 (X1-X3)')
L.register_place(PUMP_DRAWER, 'fume_hood', ['Y%d' % k for k in range(1, 9)],
                 'drawer next to the syringe pump: B-D Luer-Lok syringes for the NE-1000 (10 mL in Y1-Y3, 60 mL in Y4-Y5)')
STOCK = {MIX_DRAWER: [('thinky_cup', 'labware.thinky_container_300ml_no002', ['X1', 'X2', 'X3'])],
         PUMP_DRAWER: [('syringe_10ml', 'labware.bd_luerlok_syringe_10ml_302995', ['Y1', 'Y2', 'Y3']),
                       ('syringe_60ml', 'labware.bd_luerlok_syringe_60ml_309653', ['Y4', 'Y5'])]}


def stock_place(world, pid):
    """Put the place's clean, empty consumables into the ledger (<prefix>_1 ...); nothing for a type the catalog lacks (the place itself
    exists: LabWorld loads the plugins before it builds its places)."""
    if pid not in world.places:
        return
    for prefix, tid, positions in STOCK.get(pid, ()):
        if tid not in world.catalog():
            continue
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in world.containers or world.occupant({'place': pid, 'position': pos}) is not None:
                continue
            world.new_container(cid, tid, {'place': pid, 'position': pos}, label='clean, empty %s' % (world.catalog()[tid].get('name_en') or tid))


MIX_AFTER_ADDING_S = 30.0                          # robot.MIX_AFTER_ADDING_S: a jet of liquid stirs the receiver up for ~30 s


def _rt(name):
    from ..hosts import import_runtime
    return import_runtime('asset_runtime.' + name)


def _hazard_codes(sid):
    return set(((S.table().get(sid) or {}).get('ghs') or {}).get('hazard_codes') or ())


def flammable_kg(c):
    """kg of flammable liquids (GHS H224 / H225 / H226) in container c."""
    return sum(m for sid, m in c.masses.items() if _hazard_codes(sid) & set(FLAMMABLE_CODES))


def water_density(T_K):
    """kg/m3 of air-free pure water at T (CIPM formula, Tanaka et al., Metrologia 38 (2001) 301, Eq. 1; 0-40 C)."""
    t = min(40.0, max(0.0, T_K - 273.15))
    a1, a2, a3, a4, a5 = -3.983035, 301.797, 522528.9, 69.34881, 999.974950
    return a5 * (1.0 - (t + a1) ** 2 * (t + a2) / (a3 * (t + a4)))


def opening_area_m2(c):
    """Free surface of an open container: its interior cross-section (catalog interior radius / neck radius), else half its outer
    diameter."""
    inner = c.info.get('interior') or {}
    r = inner.get('neck_radius_m') or inner.get('radius_m') or 0.5 * (c.info.get('od_m') or 0.05)
    return math.pi * r * r


def wetted_area_m2(c):
    """Outer wall up to the liquid level plus the bottom (the vessel's catalog diameter), at least a sphere of its contents."""
    from . import particles as P
    od = c.info.get('od_m') or 0.05
    h = P.liquid_height(c, max(c.fill_m3(), 1e-9)) if c.masses else 0.0
    return max(math.pi * od * h + math.pi * od * od / 4.0, 4.836 * max(c.fill_m3(), 1e-9) ** (2.0 / 3.0))


def deliver(world, c, parcel, T_parcel, verb, source):
    """Put parcel {sid: kg} (at T_parcel) into container c as a jet from an instrument: a capped vessel or one full to the brim
    spills (events), the rest mixes (temperature by enthalpy, the receiver stirred up for MIX_AFTER_ADDING_S).  Returns the
    {sid: kg} that went in."""
    if not parcel:
        return {}
    if c.closure and c.cap == 'on':
        world.event('spill', container=c.id, verb=verb, cause='%s delivered onto a capped vessel' % source, spilled_kg=dict(parcel))
        return {}
    c.temperature_K = WU.mix_temperature(c, parcel, T_parcel)
    c.put(parcel)
    c.info['mixed_until'] = max(c.info.get('mixed_until', -1.0), world.backend.now() + MIX_AFTER_ADDING_S)
    brim = c.info.get('brim_capacity_m3') or (c.capacity_m3 * 1.15 if c.capacity_m3 else None)
    if brim and c.fill_m3() > brim:
        spilled = c.take_liquid(c.fill_m3() - brim)
        world.event('spill', container=c.id, verb=verb, cause='%s overfilled the vessel' % source, spilled_kg=spilled)
        for sid, kg in spilled.items():
            parcel = dict(parcel)
            parcel[sid] = max(0.0, parcel.get(sid, 0.0) - kg)
    return parcel


# ======================================================================== JULABO CORIO CD-200F
class CorioBathBridge(Bridge):
    OPENING_M = 0.13              # manual p.18: usable bath opening 13 x 15 cm (the narrow side limits a vessel)
    DEPTH_M = 0.15                # manual p.18 / data sheet: bath depth 15 cm
    LID_OPEN_RAD = 1.0            # assumption: the hinged lid opened at least ~57 deg clears the opening (it opens to 90 deg)
    H_INSIDE_W_M2K = 300.0        # natural convection of the unstirred contents (Incropera Table 1.1; bridges_rv10.H_STILL)
    H_GLASS_W_M2K = 800.0         # 1.5 mm borosilicate 3.3, k = 1.2 W/(m K) (SCHOTT DURAN technical data)
    H_BATH_FORCED_W_M2K = 1000.0  # circulating internally (flow lever 'internal', manual p.54): forced convection (Incropera Table 1.1)
    H_BATH_STILL_W_M2K = 300.0    # no internal circulation: natural convection of the bath water
    slots = {'bath': {'fits': None, 'about': 'a vessel clamped in the open bath (usable opening 13 x 15 cm, 15 cm deep, manual p.18; the '
                                             'bath lid open to set it in or take it out - scene.set_bath_lid; flow lever internal for '
                                             'internal temperature control, manual p.54); round-bottom flasks are clamped here'}}
    RBF_SLOTS = ('bath',)
    HISTORY_DT_S = 15.0           # bookkeeping: a bath vessel's temperature is recorded at most every 15 s (truth record for checkers)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._heat_seen = {}          # container id -> kinetics.heat_J already fed into its temperature
        self.history = {}             # container id -> [(lab time s, T_K)] while it sits in the bath (never shown to the agent)

    def _lid_open(self):
        return (_num(self.ev('bath_lid.angle_rad').get('bath_lid.angle_rad'), 0.0) or 0.0) >= self.LID_OPEN_RAD

    def _lid_error(self, what):
        return WorldError('LID_CLOSED', 'the bath lid of %s is closed: %s.' % (self.iid, what),
                          'open it: `chemlab call %s scene.set_bath_lid --angle_rad 1.5` (close it again afterwards, manual p.52).' % self.iid)

    def check_place(self, c, slot):
        if not self._lid_open():
            raise self._lid_error('nothing goes into the bath')
        od = c.info.get('od_m') or 0.0
        if od > self.OPENING_M:
            raise WorldError('DOES_NOT_FIT', '%s is %.0f mm across: the usable bath opening of %s is 130 x 150 mm (manual p.18).' % (
                c.id, od * 1e3, self.iid), 'use a smaller vessel.')
        if not self.ev('thermal.model_configured').get('thermal.model_configured'):
            raise WorldError('BATH_EMPTY', 'the bath of %s holds no heat transfer fluid.' % self.iid, 'the lab must fill it first.')

    def check_remove(self, c, slot):
        if not self._lid_open():
            raise self._lid_error('the vessel cannot be taken out')

    def check_reach(self, c, slot, verb):
        if not self._lid_open():
            raise self._lid_error('%s cannot be reached' % c.id)

    def bath_K(self):
        return _num(self.ev('thermal.temperature_k').get('thermal.temperature_k'))

    def u_w_m2k(self):
        ev = self.ev('circulation.running', 'circulation.flow_path')
        h_out = self.H_BATH_FORCED_W_M2K if ev.get('circulation.running') and ev.get('circulation.flow_path') == 'internal' \
            else self.H_BATH_STILL_W_M2K
        return 1.0 / (1.0 / self.H_INSIDE_W_M2K + 1.0 / self.H_GLASS_W_M2K + 1.0 / h_out)

    def environment(self, c, slot):
        T = self.bath_K()
        if T is None:
            return {'target_K': self.world.ambient_K}
        return {'source_K': T, 'ua_w_k': self.u_w_m2k() * wetted_area_m2(c)}

    def on_place(self, c, slot):
        self._heat_seen[c.id] = c.kinetics.heat_J if c.kinetics is not None else 0.0
        self.note(container=c.id, placed='bath', bath_K=self.bath_K())
        return 'clamped in the bath'

    def on_remove(self, c, slot):
        self._heat_seen.pop(c.id, None)
        self.note(container=c.id, removed='bath', T_K=c.temperature_K)

    def post_step(self, dt):
        now = self.world.backend.now()
        for c in self.holding('bath'):
            if c.kinetics is not None:
                q = c.kinetics.heat_J - self._heat_seen.get(c.id, 0.0)
                self._heat_seen[c.id] = c.kinetics.heat_J
                C = WU.heat_capacity(c)
                if abs(q) > 0 and C > 0:
                    c.temperature_K += q / C
            h = self.history.setdefault(c.id, [])
            if not h or now - h[-1][0] >= self.HISTORY_DT_S - 1e-9:
                h.append((now, c.temperature_K))

    def temperature_at(self, cid, t):
        """The recorded temperature (K) of bath vessel cid at lab time t (the last record at or before t), or None."""
        h = [x for x in self.history.get(cid, []) if x[0] <= t + 1e-9]
        return h[-1][1] if h else None


# ======================================================================== ELGA PURELAB flex 3
class PurelabBridge(Bridge):
    RECEIVER_ROOM_M3 = 0.05       # the runtime meters into a receiver of this capacity (the bench under the tip): an overfilled vessel
                                  # spills in the world, as a real one would, instead of the runtime stopping at its brim
    slots = {'dispense': {'fits': None, 'about': 'under the dispense tip of the handset (flexible dispense tube on the arm, manual p.6-7): '
                                                 'an open vessel to fill with Type I water (dispense.manual / .continuous / .auto, '
                                                 'calibration.control); nothing dispenses without a vessel here'}}
    PASSIVE_SLOTS = ('dispense',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._vol = None              # runtime receiver volume (m3) already booked
        self._receiver = None         # container id connected as the runtime's receiver
        try:                          # the default lab's virtual 2 L bottle: no ledger container stands for it
            if self.ev('water.receiver_connected').get('water.receiver_connected') and not self.holding():
                removed = self.host_call('disconnect_receiver', instance_id=self.inst.host.instance_id)
                self.note(removed_default_receiver=removed)
        except Exception as exc:                                            # noqa: BLE001 - dispensing then: runtime's receiver
            self.note(default_receiver_kept=str(exc))

    def _ev(self):
        return self.ev('water.dispensing', 'water.receiver_volume_m3', 'water.temperature_k', 'water.resistivity_ohm_m',
                       'water.toc_mass_fraction', 'water.mode', 'sanitization.state')

    def _busy(self, ev=None):
        ev = ev or self._ev()
        return bool(ev.get('water.dispensing')) or ev.get('water.mode') not in (None, 'idle')

    def check_place(self, c, slot):
        if self._busy():
            raise WorldError('DISPENSING', '%s is dispensing (or in a sanitization / recirculation mode): no vessel can be set under the '
                             'tip now.' % self.iid, 'stop the dispense first (dispense.continuous again, water.stop) and wait for idle.')

    def check_remove(self, c, slot):
        if self._busy():
            raise WorldError('DISPENSING', 'water is flowing from %s into %s.' % (self.iid, c.id),
                             'stop the dispense first (water.stop, or wait until the set volume is reached).')

    def on_place(self, c, slot):
        iid_rt = self.inst.host.instance_id
        if self.ev('water.receiver_connected').get('water.receiver_connected'):
            self.host_call('disconnect_receiver', instance_id=iid_rt)
        self.host_call('connect_receiver', instance_id=iid_rt, receiver_id=c.id, volume_m3=0.0, capacity_m3=self.RECEIVER_ROOM_M3,
                       evidence='chemlab world: the robot set %s under the dispense tip' % c.id)
        self._receiver, self._vol = c.id, 0.0
        self.note(container=c.id, connected=True)
        return '' if not (c.closure and c.cap == 'on') else '%s is capped: water dispensed now would run off the cap' % c.id

    def on_remove(self, c, slot):
        self.post_step(0.0)
        iid_rt = self.inst.host.instance_id
        try:
            removed = self.host_call('disconnect_receiver', instance_id=iid_rt)
        except Exception as exc:                                            # noqa: BLE001
            removed = str(exc)
        self.note(container=c.id, disconnected=removed)
        self._receiver, self._vol = None, None

    def post_step(self, dt):
        if not self._receiver:
            return
        c = self.world.containers.get(self._receiver)
        ev = self._ev()
        v = _num(ev.get('water.receiver_volume_m3'))
        if c is None or v is None:
            return
        dv = v - (self._vol or 0.0)
        self._vol = v
        if dv <= 1e-12:
            return
        T = _num(ev.get('water.temperature_k'), self.world.ambient_K)
        kg = dv * water_density(T)
        got = deliver(self.world, c, {'water': kg}, T, 'dispense', 'water from %s' % self.iid)
        self.note(container=c.id, dispensed_m3=dv, water_kg=kg, booked_kg=got.get('water', 0.0), water_K=T,
                  resistivity_ohm_m=_num(ev.get('water.resistivity_ohm_m')), toc=_num(ev.get('water.toc_mass_fraction')))

    def active(self):
        return self._receiver is not None and self._busy()


# ======================================================================== BINDER KBF 115
def _kbf_library():
    return _rt('binder_kbf115').SORPTION


KBF_ALIASES = {'sucrose': 'd_sucrose', 'glucose': 'd_glucose', 'fructose': 'd_fructose', 'xylose': 'd_xylose', 'maltose': 'd_maltose',
               'galactose': 'galactose', 'ammonium_chloride': 'ammonium_chloride_nh4cl', 'glycine': 'solute_2_aminoacetic_acid'}


class KBF115Bridge(Bridge):
    POSITIONS = 6
    CP_SOLID = WU.CP_SOLID         # J/(kg K) the sample's dry solid (workup assumption: salts and organic crystals 0.8-1.5 kJ/(kg K))

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._sid = {}                # container id -> runtime sample id
        self._water = {}              # container id -> runtime water (sample water + film, kg) already booked
        self._mode = {}               # container id -> 'sorption' (the runtime moves its water) | 'inert'
        M = _rt('binder_kbf115')
        self.OUTER, self.GLASS = M.OUTER_FOR_GLASS, M.GLASS_FOR_LOADING
        self._truth_cache = None

    @property
    def slots(self):
        n = 2
        try:                          # the rack count the host configured (plant.configure 'shelves'; 2 in the default lab) - read only
            n = int((getattr(self.inst.host.host, 'plant', None) or {}).get('shelves') or 2)
        except Exception:                                                   # noqa: BLE001
            pass
        return {'shelf_%d_%d' % (s, p): {'fits': None, 'about': 'rack %d, position %d (outer door and inner glass door open to load; open dishes '
                                                                  'exchange water with the chamber air, capped containers only heat; no '
                                                                  'flammable solvent, manual p.16)' % (s, p)}
                for s in range(1, n + 1) for p in range(1, self.POSITIONS + 1)}

    def _doors(self):
        ev = self.ev('door.outer_angle_rad', 'door.glass_angle_rad')
        return _num(ev.get('door.outer_angle_rad'), 0.0) or 0.0, _num(ev.get('door.glass_angle_rad'), 0.0) or 0.0

    def _need_doors(self, what):
        outer, glass = self._doors()
        if outer < self.OUTER - 1e-9:
            raise WorldError('DOOR_CLOSED', 'the outer door of %s is closed: %s.' % (self.iid, what),
                             'open it fully: `chemlab call %s door.move --angle_rad 1.6`, then the glass door.' % self.iid)
        if glass < self.GLASS - 1e-9:
            raise WorldError('GLASS_DOOR_CLOSED', 'the inner glass door of %s is closed: %s.' % (self.iid, what),
                             'open it: `chemlab call %s glass_door.move --angle_rad 1.5`.' % self.iid)

    def check_place(self, c, slot):
        self._need_doors('nothing can be set on a rack')

    def check_remove(self, c, slot):
        self._need_doors('the container cannot be taken out')

    def check_reach(self, c, slot, verb):
        self._need_doors('%s cannot be reached' % c.id)

    def encloses(self, c, slot):
        """Doors closed: the dish is inside the chamber, not open to the room (world hood rule)."""
        outer, glass = self._doors()
        return outer < 0.05 and glass < 0.05

    def _registration(self, c):
        """(runtime sample arguments, mode) for container c."""
        lib = _kbf_library()
        liquid, solid, _ = c.phases()
        capped = bool(c.closure and c.cap == 'on')
        foreign = {sid: m for sid, m in liquid.items() if sid != 'water' and S.ledger_phase(sid, c.temperature_K) == 'liquid'}
        main = None
        for sid in sorted(c.masses, key=lambda k: -c.masses[k]):
            if sid == 'water' or S.ledger_phase(sid, c.temperature_K) == 'liquid':
                continue
            if KBF_ALIASES.get(sid, sid) in lib:
                main = sid
                break
        water = c.mass('water')
        dry = sum(m for sid, m in c.masses.items() if sid != 'water' and S.ledger_phase(sid, c.temperature_K) != 'liquid')
        args = dict(sample_id=self.sample_id(c), shelf=0, initial_k=max(250.0, min(350.0, c.temperature_K)),
                    heat_capacity_j_kg_k=self.CP_SOLID)
        if capped or foreign or (main is None and dry > 0):
            # inert load: heat only (capped: no vapour exchange; a foreign liquid: the world evaporates it; a solid without sorption
            # data: no water model)
            args.update(substance_id='inert', dry_mass_kg=max(1e-5, dry + sum(foreign.values()) + (water if capped or foreign else 0.0)),
                        container_mass_kg=c.empty_mass_kg + (c.cap_mass_kg if c.cap == 'on' else 0.0))
            if not capped and not foreign and water > 0:
                args.update(initial_water_kg=water, exposed_area_m2=max(1e-5, opening_area_m2(c)))
                return args, 'sorption'
            return args, 'inert'
        if main is None:                                                   # only water: an open dish of water (the runtime's film)
            args.update(substance_id='inert', dry_mass_kg=1e-5, initial_water_kg=water, exposed_area_m2=max(1e-5, opening_area_m2(c)),
                        container_mass_kg=c.empty_mass_kg)
            return args, 'sorption'
        others = dry - c.mass(main)
        sub = lib[KBF_ALIASES.get(main, main)]
        args.update(substance_id=KBF_ALIASES.get(main, main), dry_mass_kg=max(1e-5, c.mass(main)), exposed_area_m2=max(1e-5, opening_area_m2(c)),
                    container_mass_kg=c.empty_mass_kg + others)
        if water > 0:
            if sub.get('kind') == 'adsorbent' or sub.get('solution_branch'):
                args['initial_water_kg'] = water
            else:                                                          # no measured solution branch: the water as a film (stated)
                args.update(substance_id='inert', dry_mass_kg=max(1e-5, dry), initial_water_kg=water)
        return args, 'sorption'

    def on_place(self, c, slot):
        shelf = int(slot.split('_')[1])
        args, mode = self._registration(c)
        args['shelf'] = shelf
        r = self.ev_invoke('sample.place', args)
        ok = r.get('status') == 'succeeded'
        if ok:
            self._sid[c.id] = args['sample_id']
            self._water[c.id] = float(args.get('initial_water_kg') or 0.0) if args['substance_id'] != 'inert' or mode == 'sorption' else 0.0
            self._mode[c.id] = mode
        self.note(container=c.id, registered=args['sample_id'] if ok else None, args=args, mode=mode, status=r.get('status'),
                  error=(r.get('error') or {}).get('code'))
        if flammable_kg(c) > 1e-6:
            self.world.event('safety', rule='flammable_solvent_in_climate_chamber', container=c.id, instrument=self.iid,
                             flammable_kg=flammable_kg(c))
        if not ok:
            return 'the chamber did not take it (%s)' % ((r.get('error') or {}).get('code'))
        return ''

    def _truth(self):
        if self._truth_cache is None:
            self._truth_cache = self.ev('truth.samples').get('truth.samples') or {}
        return self._truth_cache

    def pre_step(self, dt):
        self._truth_cache = None

    def environment(self, c, slot):
        s = self._truth().get(self._sid.get(c.id))
        env = {}
        if s is not None and _num(s.get('temperature_k')) is not None:
            env['temperature_K'] = float(s['temperature_k'])
        else:
            T = _num(self.ev('temperature.chamber_k').get('temperature.chamber_k'), self.world.ambient_K)
            env['target_K'] = T
        if self._mode.get(c.id) == 'sorption' or (c.closure and c.cap == 'on'):
            env['evaporation'] = 'bridge'
        return env

    def _book(self, c):
        s = self._truth().get(self._sid.get(c.id))
        if s is None or self._mode.get(c.id) != 'sorption':
            return
        w = (_num(s.get('water_kg'), 0.0) or 0.0) + (_num(s.get('film_kg'), 0.0) or 0.0)
        d = w - self._water.get(c.id, 0.0)
        if abs(d) < 1e-12:
            return
        if d < 0:
            d = -min(-d, c.mass('water'))
        c.add('water', d)
        self._water[c.id] = self._water.get(c.id, 0.0) + d

    def post_step(self, dt):
        self._truth_cache = None
        for c in self.holding():
            self._book(c)

    def on_remove(self, c, slot):
        self._truth_cache = None
        self._book(c)
        sid = self._sid.pop(c.id, None)
        if sid:
            r = self.ev_invoke('sample.remove', {'sample_id': sid})
            self.note(container=c.id, removed=sid, report=(r.get('result') or {}).get('sample'), status=r.get('status'))
        self._water.pop(c.id, None)
        self._mode.pop(c.id, None)

    @property
    def PASSIVE_SLOTS(self):                # the runtime runs its own 1 s climate model; the world needs no fine clock for a stored dish
        return tuple(self.slots)


# ======================================================================== Eppendorf CryoCube F570n
class CryoCubeBridge(Bridge):
    POSITIONS = 6
    PLASTIC_TYPES = ('labware.falcon', 'labware.eppendorf', 'labware.nalgene', 'labware.corning', 'labware.nest', 'labware.globe',
                     'labware.biorad', 'labware.thinky')     # polypropylene / polyethylene / polystyrene labware of the catalog

    def __init__(self, world, iid):
        super().__init__(world, iid)
        M = _rt('eppendorf_cryocubef570n')
        self.OUTER, self.INNER, self.N = M.OUTER_FOR_INNER, M.INNER_FOR_LOADING, M.N_COMP
        self._items = {}              # container id -> runtime item id
        self._truth_cache = None

    @property
    def slots(self):
        return {'compartment_%d_%d' % (n, p): {'fits': None, 'about': 'compartment %d (behind inner door %d), position %d: outer door open '
                                                                       '(handle pulled down, pressure equalised) and that inner door open '
                                                                       'to load' % (n, n, p)}
                for n in range(1, self.N + 1) for p in range(1, self.POSITIONS + 1)}

    def _need_doors(self, slot, what):
        n = int(slot.split('_')[1])
        ev = self.ev('door.outer_angle_rad', 'door.inner%d_angle_rad' % n)
        if (_num(ev.get('door.outer_angle_rad'), 0.0) or 0.0) < self.OUTER - 1e-9:
            raise WorldError('DOOR_CLOSED', 'the outer door of %s is closed: %s.' % (self.iid, what),
                             'unlock the handle (`chemlab call %s handle.set --locked false`) and open the door (`chemlab call %s door.move '
                             '--angle_rad 1.5`); after a recent closing the pressure must equalise first (vent.press).' % (self.iid, self.iid))
        if (_num(ev.get('door.inner%d_angle_rad' % n), 0.0) or 0.0) < self.INNER - 1e-9:
            raise WorldError('INNER_DOOR_CLOSED', 'the inner door of compartment %d of %s is closed: %s.' % (n, self.iid, what),
                             'open it: `chemlab call %s inner_door.move --compartment %d --angle_rad 1.5`.' % (self.iid, n))

    def check_place(self, c, slot):
        self._need_doors(slot, 'nothing can be put in')

    def check_remove(self, c, slot):
        self._need_doors(slot, 'the container cannot be taken out')

    def check_reach(self, c, slot, verb):
        self._need_doors(slot, '%s cannot be reached' % c.id)

    def encloses(self, c, slot):
        n = int(slot.split('_')[1])
        ev = self.ev('door.outer_angle_rad', 'door.inner%d_angle_rad' % n)
        return (_num(ev.get('door.outer_angle_rad'), 0.0) or 0.0) < 0.05 or (_num(ev.get('door.inner%d_angle_rad' % n), 0.0) or 0.0) < 0.05

    def _item(self, c, slot):
        liquid, solid, _ = c.phases()
        water = c.mass('water')
        other = sum(m for sid, m in c.masses.items() if sid != 'water')
        shell = c.empty_mass_kg + (c.cap_mass_kg if c.cap == 'on' else 0.0)
        plastic = c.type_id.startswith(self.PLASTIC_TYPES)
        return dict(item_id=self.sample_id(c), compartment=int(slot.split('_')[1]), kind='sample', label=(c.label or c.id)[:60],
                    water_kg=water, polymer_kg=other + (shell if plastic else 0.0), aluminium_kg=0.0 if plastic else shell,
                    initial_k=max(150.0, min(330.0, c.temperature_K)))

    def on_place(self, c, slot):
        args = self._item(c, slot)
        r = self.ev_invoke('load.place', args)
        ok = r.get('status') == 'succeeded'
        if ok:
            self._items[c.id] = args['item_id']
        self.note(container=c.id, registered=args['item_id'] if ok else None, args=args, status=r.get('status'),
                  error=(r.get('error') or {}).get('code'))
        return '' if ok else 'the freezer did not take it (%s)' % ((r.get('error') or {}).get('code'))

    def pre_step(self, dt):
        self._truth_cache = None

    def _truth(self):
        if self._truth_cache is None:
            self._truth_cache = self.ev('truth.items', 'truth.thermal')
        return self._truth_cache

    def environment(self, c, slot):
        t = self._truth()
        it = (t.get('truth.items') or {}).get(self._items.get(c.id))
        if it is not None and _num(it.get('temperature_k')) is not None:
            return {'temperature_K': float(it['temperature_k'])}
        air = ((t.get('truth.thermal') or {}).get('air_k') or [])
        n = int(slot.split('_')[1])
        return {'target_K': float(air[n - 1]) if len(air) >= n else self.world.ambient_K}

    def on_remove(self, c, slot):
        item = self._items.pop(c.id, None)
        if item:
            it = (self.ev('truth.items').get('truth.items') or {}).get(item)
            r = self.ev_invoke('load.remove', {'item_id': item})
            self.note(container=c.id, removed=item, item=it, status=r.get('status'))

    @property
    def PASSIVE_SLOTS(self):                # the runtime runs its own 1 s cabinet model; the world needs no fine clock for a stored item
        return tuple(self.slots)


# ======================================================================== shared helpers of the agitation bridges
_NE_LIQ = {}


def liquid_viscosity(sid, default=1.0e-3):
    """Pa s at 298 K from the NE-1000 liquid library (assets/expansion_batch05/t5_automation/newera_ne1000/syringe_templates.json:
    PubChem 'Viscosity' records, cited per entry there); default when absent (assumption: water-like 1 mPa s)."""
    if not _NE_LIQ:
        import json
        p = S.CHEMSIM_ROOT / 'assets' / 'expansion_batch05' / 't5_automation' / 'newera_ne1000' / 'syringe_templates.json'
        try:
            _NE_LIQ.update(json.loads(p.read_text(encoding='utf-8'))['liquids'])
        except Exception:                                                   # noqa: BLE001
            _NE_LIQ['_none'] = {}
    v = ((_NE_LIQ.get(sid) or {}).get('viscosity') or {})
    v = v.get('value') if isinstance(v, dict) else v
    return float(v) if isinstance(v, (int, float)) and v > 0 else default


def glycerol_water_viscosity(w_glycerol, T_K):
    """Pa s of a glycerol-water mixture (mass fraction of glycerol w, 0-100 C): N.-S. Cheng, 'Formula for the viscosity of a
    glycerol-water mixture', Ind. Eng. Chem. Res. 47 (2008) 3285-3288, Eqs. 1-3 and 6-8 (mu = mu_w^alpha mu_g^(1-alpha))."""
    T = T_K - 273.15
    mu_w = 1.790 * math.exp((-1230.0 - T) * T / (36100.0 + 360.0 * T))       # mPa s
    mu_g = 12100.0 * math.exp((-1233.0 + T) * T / (9900.0 + 70.0 * T))
    a = 0.705 - 0.0017 * T
    b = (4.9 + 0.036 * T) * a ** 2.5
    cm = min(1.0, max(0.0, w_glycerol))
    alpha = 1.0 - cm + a * b * cm * (1.0 - cm) / (a * cm + b * (1.0 - cm)) if 0 < cm < 1 else 1.0 - cm
    return 1e-3 * mu_w ** alpha * mu_g ** (1.0 - alpha)


def mixture_viscosity(liquid, T_K):
    """Pa s of a liquid phase: Cheng's formula when it is (almost only) glycerol and water, else the main species' library value."""
    tot = sum(liquid.values())
    if tot <= 0:
        return 1.0e-3
    gw = liquid.get('glycerol', 0.0) + liquid.get('water', 0.0)
    if liquid.get('glycerol', 0.0) > 0 and gw >= 0.98 * tot:
        return glycerol_water_viscosity(liquid['glycerol'] / gw, T_K)
    return liquid_viscosity(max(liquid, key=liquid.get))


# organic liquid / water interfacial tension, N/m, about 20-25 C: measured values as compiled by A.H. Demond and A.S. Lindner,
# "Estimation of interfacial tension between organic liquids and water", Environ. Sci. Technol. 27 (1993) 2318-2331; pairs without
# an entry take IFT_DEFAULT (assumption, the middle of the 5-50 mN/m range of that compilation)
IFT_WATER_N_M = {'toluene': 0.0361, 'benzene': 0.0350, 'hexane': 0.0511, 'octane': 0.0517, 'carbon_tetrachloride': 0.0450,
                 'chloroform': 0.0316, 'ethyl_acetate': 0.0068, 'diethyl_ether': 0.0107, 'octan_1_ol': 0.0085}
IFT_DEFAULT_N_M = 0.03


def interfacial_tension(org):
    main = max(org, key=org.get) if org else None
    return IFT_WATER_N_M.get(main, IFT_DEFAULT_N_M)


def _rho(part):
    v = sum(m / (S.density(sid) or 1000.0) for sid, m in part.items())
    return sum(part.values()) / v if v > 0 else 1000.0


def _cp_of(part, T):
    tot = sum(part.values())
    return sum(m * WU._cp(sid, S.ledger_phase(sid, T)) for sid, m in part.items()) / tot if tot > 0 else WU.CP_ORGANIC_LIQUID


def inner_radius_m(c):
    inner = c.info.get('interior') or {}
    return inner.get('radius_m') or 0.5 * 0.9 * (c.info.get('od_m') or 0.05)


def stokes_life_s(c, d_m, rho_c, rho_d, mu):
    """Seconds drops of diameter d_m need to cross the liquid height of c (Stokes: v = d^2 g |drho| / (18 mu))."""
    from . import particles as P
    h = P.liquid_height(c, max(c.liquid_volume_phase_m3(), 1e-9))
    v = abs(rho_c - rho_d) * 9.80665 * d_m * d_m / (18.0 * max(mu, 1e-5))
    return h / v if v > 0 else 1e9


class _AgitatorBridge(Bridge):
    """Common part: a vessel under the tool (or a cup in the holder) is the runtime's sample (host_load_sample); the container takes the
    runtime's sample temperature; while the tool runs the contents are stirred."""
    SLOT = 'vessel'
    TRUTH_T = 'truth.temperature_k'
    RUN_TRUTH = ()                    # runtime evaluator slots recorded at the start and the end of every run (``runs``)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._loaded = None           # container id the runtime holds as its sample
        self._stale = False           # the container changed while the runtime could not take it (BUSY): reload when it stops
        self.runs = []                # evaluator record of every run: container, its contents, sample temperature and RUN_TRUTH at start / end
        self._was_running = False

    def _run_record(self):
        ev = self.ev(*((self.TRUTH_T,) + tuple(self.RUN_TRUTH)))
        return {k: ev.get(k) for k in (self.TRUTH_T,) + tuple(self.RUN_TRUTH)}

    def running(self):
        return False

    def sample_args(self, c):
        """(runtime sample dict, extra host kwargs, note) or (None, None, why)."""
        raise NotImplementedError

    def load(self, c):
        if self.running():
            self._stale = True
            self.note(container=c.id, reload_deferred='the tool is running')
            return 'the instrument is running: it takes the new contents when it stops'
        args, kw, why = self.sample_args(c)
        if args is None:
            self.unload(c)
            self.note(container=c.id, registered=None, why=why)
            return why
        try:
            out = self.host_call('host_load_sample', sample=args, evidence='chemlab world: %s under the tool of %s' % (c.id, self.iid), **kw)
        except Exception as exc:                                            # noqa: BLE001 - the runtime's own refusal
            code = str(exc)
            self.unload(c)
            self.note(container=c.id, registered=None, refused=code, args=args)
            return self.refusal_text(c, code)
        self._loaded, self._stale = c.id, False
        self.note(container=c.id, registered=args.get('sample_id'), args=args, host=kw, result=out)
        return ''

    def refusal_text(self, c, code):
        return 'the instrument cannot take what is in %s (%s)' % (c.id, code)

    def unload(self, c=None):
        if self._loaded is None and c is None:
            return
        try:
            self.host_call('host_unload_sample')
        except Exception as exc:                                            # noqa: BLE001
            self.note(unload_failed=str(exc))
        self._loaded = None

    def on_place(self, c, slot):
        if not c.masses:
            self.unload(c)                  # the default lab's set-up sample goes: nothing is under the tool but this empty vessel
            self.note(container=c.id, registered=None, why='empty')
            return 'the vessel is empty: nothing for the tool yet'
        return self.load(c)

    def on_fill(self, c, slot):
        return self.load(c) or None

    def on_remove(self, c, slot):
        self.unload(c)
        self._stale = False

    def check_remove(self, c, slot):
        if self.running():
            raise WorldError('RUNNING', '%s is running: the vessel cannot be taken out now.' % self.iid, 'stop it first and wait until it is still.')

    def environment(self, c, slot):
        if self._loaded != c.id:
            return {'target_K': self.world.ambient_K}
        T = _num(self.ev(self.TRUTH_T).get(self.TRUTH_T))
        env = {'stirred': self.running()}
        if T is not None:
            env['temperature_K'] = T
        else:
            env['target_K'] = self.world.ambient_K
        return env

    def post_step(self, dt):
        run = self.running()
        if run != self._was_running:
            cs = self.holding(self.SLOT)
            c = cs[0] if cs and self._loaded == cs[0].id else None
            if run:
                self.runs.append({'t_start': self.world.backend.now(), 'container': c.id if c else None,
                                  'masses_kg': dict(c.masses) if c else {}, 'start': self._run_record()})
            elif self.runs and 't_end' not in self.runs[-1]:
                self.runs[-1].update(t_end=self.world.backend.now(), end=self._run_record())
            self._was_running = run
        if self._stale and not run:
            cs = self.holding(self.SLOT)
            if cs:
                self.load(cs[0])

    def active(self):
        return self.running()


# ======================================================================== IKA T 25 digital ULTRA-TURRAX
class IkaT25Bridge(_AgitatorBridge):
    """IKA T 25 digital with the S25N-18G dispersing element (operating instructions 03/2023): slot ``vessel`` - an open vessel
    clamped under the tool ("glass vessels must always be secured with a clamp ... with flasks elastic couplers", p.4; a round-bottom
    flask stands here).  Rules: the rotor still to put a vessel in or take it out; the vessel wide enough for the 18 mm stator (S25N-18G,
    p.7) - inside radius >= MIN_RADIUS_M; an open vessel (the shaft goes into the medium); immersion >= 45 mm and >= 10 mm above the
    bottom (p.4; the runtime keeps a conservative 55 mm and refuses a start outside it).  The vessel goes into the runtime as its sample
    (host_load_sample, 1.0.2) with its real inside radius: the continuous phase (the larger liquid phase) is the carrier (its main
    species must be in the runtime's 79-liquid Cp library), a second liquid phase (world/lle.py) the dispersed phase of an emulsion,
    an undissolved solid that of a suspension; viscosity of the carrier from the NE-1000 liquid library (PubChem), interfacial
    tension from IFT_WATER_N_M; the initial drop size of a shaken two-phase liquid lle.DROP_D_M, of a crystal suspension
    workup.CAKE_PARTICLE_M.  The container takes the runtime's temperature ("the energy expended serves merely to increase the
    temperature of the medium", p.5: shaft power 500 W at 25 000 rpm, p.9) and is stirred while the rotor turns.  An emulsion the
    runtime made stays dispersed in the world for the Stokes time of its drops (runtime truth.size_m) across the liquid height
    (``mixed_until``; lle.state is 'dispersed' until then), so a pipetted or poured aliquot carries both phases."""
    MIN_RADIUS_M = 0.0115         # S25N-18G: 18 mm stator (manual p.7: '18G: stator/shaft tube diameter') + 2.5 mm clearance (assumption)
    RUN_TRUTH = ('truth.size_m', 'truth.shaft_energy_j', 'truth.heat_to_sample_j')
    slots = {'vessel': {'fits': None, 'about': 'vessel clamped under the S25N-18G dispersing element (open; inside at least 23 mm wide; the '
                                               'shaft at least 45-55 mm in the medium and 10 mm above the bottom, manual p.4); round-bottom '
                                               'flasks with an elastic coupler'}}
    RBF_SLOTS = ('vessel',)

    def _tlib(self):
        if not hasattr(self, '_lib'):
            import json
            p = S.REACTIONS_DIR / 'ika_t25_dispersion_library' / 'templates.json'
            self._lib = {r['substance_id']: r for r in json.loads(p.read_text(encoding='utf-8'))['templates'] if r.get('runtime_eligible')}
        return self._lib

    def running(self):
        ev = self.ev('rotor.speed_rad_s', 'cycle.phase')
        return (_num(ev.get('rotor.speed_rad_s'), 0.0) or 0.0) > 1e-6 or ev.get('cycle.phase') == 'running'

    def check_place(self, c, slot):
        if self.running():
            raise WorldError('RUNNING', 'the rotor of %s is turning.' % self.iid, 'stop it first and wait until it is still.')
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the dispersing element cannot go into it.' % c.id, 'uncap it first.')
        if inner_radius_m(c) < self.MIN_RADIUS_M:
            raise WorldError('DOES_NOT_FIT', '%s is too narrow for the 18 mm stator of the S25N-18G (manual p.7).' % c.id,
                             'use a vessel at least ~25 mm wide inside (a 50 mL tube, a beaker, a flask).')

    def sample_args(self, c):
        T = c.temperature_K
        liquid, solid, _ = c.phases()
        if not liquid:
            return None, None, 'no liquid in %s: the dispersing element must never run dry (manual p.4)' % c.id
        from . import lle as LLE
        sp = LLE.split(liquid, T) if LLE.enabled(c) else None
        if sp:
            org, aq = sp['org'], sp['aq']
            cont, disp = (aq, org) if _rho(aq) and sum(aq.values()) / _rho(aq) >= sum(org.values()) / _rho(org) else (org, aq)
            kind, d0 = 'emulsion', LLE.DROP_D_M
            ift = interfacial_tension(org)
        else:
            cont, disp = liquid, solid
            kind, d0, ift = 'suspension', WU.CAKE_PARTICLE_M, IFT_DEFAULT_N_M
        main = max(cont, key=cont.get)
        if main not in self._tlib():
            return None, None, 'the disperser model has no heat-capacity record for %s (the runtime takes 79 liquids)' % NW.said(main, 'this liquid')
        if not disp:
            disp = {}
        dm = sum(disp.values())
        args = dict(sample_id=self.sample_id(c), carrier_id=main, carrier_mass_kg=max(1e-6, sum(cont.values())),
                    carrier_density_kg_m3=min(3000.0, max(100.0, _rho(cont))), dispersed_label='+'.join(NW.said(sorted(disp), 'the dispersed phase')) or 'none',
                    dispersed_mass_kg=dm, dispersed_density_kg_m3=min(30000.0, max(100.0, _rho(disp) if dm > 0 else 1000.0)),
                    dispersed_cp_J_kg_K=min(10000.0, max(1.0, _cp_of(disp, T) if dm > 0 else WU.CP_SOLID)), kind=kind,
                    viscosity_Pa_s=min(5.0, max(1e-6, liquid_viscosity(main))), interfacial_tension_N_m=ift,
                    initial_size_m=d0, temperature_K=min(453.15, max(278.15, T)),
                    material_evidence='chemlab world ledger; Cp: runtime library; viscosity: NE-1000 liquid library (PubChem); IFT: Demond & Lindner 1993 or 0.03 N/m')
        kw = dict(vessel_radius_m=min(0.1, max(0.005, inner_radius_m(c))), ambient_K=min(313.15, max(278.15, self.world.ambient_K)),
                  vessel_heat_capacity_J_K=min(5000.0, WU.CP_GLASS * c.empty_mass_kg))
        self._kind, self._mu, self._rho = kind, args['viscosity_Pa_s'], (args['carrier_density_kg_m3'], args['dispersed_density_kg_m3'])
        return args, kw, ''

    def refusal_text(self, c, code):
        why = {'CAPACITY_LIMIT': 'the liquid in %s is too shallow (or too much) for the S25N-18G: at least 55 mm of immersion plus 10 mm to the '
                                 'bottom, at most 1.5 L (manual p.4)' % c.id,
               'REFERENCE_RANGE': 'the disperser model has no data for %s at its temperature' % c.id}.get(code)
        return why or super().refusal_text(c, code)

    def post_step(self, dt):
        super().post_step(dt)
        cs = self.holding(self.SLOT)
        if not cs or self._loaded != cs[0].id or not self.running():
            return
        c = cs[0]
        now = self.world.backend.now()
        life = MIX_AFTER_ADDING_S
        if getattr(self, '_kind', None) == 'emulsion':
            d = _num(self.ev('truth.size_m').get('truth.size_m'))
            if d:
                from . import lle as LLE
                life = max(life, min(7 * 86400.0, stokes_life_s(c, d, self._rho[0], self._rho[1], self._mu) - LLE.settle_time_s(c)))
        c.info['mixed_until'] = max(c.info.get('mixed_until', -1.0), now + life)


# ======================================================================== Sonics VCX 750
class SonicsVcx750Bridge(_AgitatorBridge):
    """Sonics VCX 750 with the 1/2 in replaceable-tip probe 630-0220 (instructions 2-23): slot ``vessel`` - an open vessel under the
    probe.  Manual rules: replaceable-tip probes are for water-based samples only (p.14: an organic solvent needs a solid probe) - a
    vessel whose liquid is mainly organic is refused; the sample liquid at most 65 C (p.14); the 1/2 in probe processes about 50-250 mL
    (p.22; the runtime refuses other volumes); immerse the probe halfway (p.16); the probe must not touch the vessel (p.16): inside
    radius >= MIN_RADIUS_M.  The vessel goes into the runtime as its sample (host_load_sample, 1.2.3) with its real inside radius:
    the liquid phase as the aqueous carrier, the undissolved solid as the suspended solid (cp workup.CP_SOLID, initial agglomerate
    size workup.CAKE_PARTICLE_M).  The container takes the runtime's temperature (the probe energy heats the sample: about 90 W into
    water at 100 % amplitude, p.7; the runtime's absorbed fraction) and is stirred while the probe emits (cavitation and streaming)."""
    MIN_RADIUS_M = 0.012          # 1/2 in (12.7 mm) probe + 5.6 mm clearance (assumption)
    RUN_TRUTH = ('truth.absorbed_energy_j', 'truth.total_probe_energy_j', 'cycle.on_time_s', 'cycle.probe_energy_j', 'sonication.amplitude_fraction')
    slots = {'vessel': {'fits': None, 'about': 'open vessel under the 1/2 in probe (water-based samples only, 50-250 mL, at most 65 C, manual '
                                               'p.14 / p.22; probe immersed halfway, not touching the glass, p.16)'}}

    def running(self):
        return self.ev('cycle.phase').get('cycle.phase') == 'running'

    def check_place(self, c, slot):
        if self.running():
            raise WorldError('RUNNING', '%s is sonicating.' % self.iid, 'stop it first.')
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the probe cannot go into it.' % c.id, 'uncap it first.')
        if inner_radius_m(c) < self.MIN_RADIUS_M:
            raise WorldError('DOES_NOT_FIT', '%s is too narrow for the 1/2 in probe (it must not touch the glass, manual p.16).' % c.id,
                             'use a beaker or a wider vessel.')
        liquid, _, _ = c.phases()
        tot = sum(liquid.values())
        if tot > 0 and liquid.get('water', 0.0) < 0.5 * tot:
            raise WorldError('WRONG_PROBE', 'the liquid in %s is mainly organic: the replaceable-tip probe is for water-based samples only '
                             '(manual p.14: use a solid tip probe, not fitted here).' % c.id, 'sonicate aqueous samples only.')
        if c.temperature_K > 338.15:
            raise WorldError('TOO_HOT', '%s is at %.0f C: the sample liquid must not exceed 65 C (manual p.14).' % (c.id, c.temperature_K - 273.15),
                             'let it cool first.')

    def check_fill_from(self, c, slot, src):
        liquid, _, _ = src.phases()
        tot = sum(liquid.values())
        if tot > 0 and liquid.get('water', 0.0) < 0.5 * tot:
            raise WorldError('WRONG_PROBE', 'the replaceable-tip probe is for water-based samples only (manual p.14).',
                             'do not pour an organic liquid into the vessel under the probe.')

    def sample_args(self, c):
        T = c.temperature_K
        liquid, solid, _ = c.phases()
        if not liquid:
            return None, None, 'no liquid in %s' % c.id
        sm = sum(solid.values())
        args = dict(sample_id=self.sample_id(c), carrier_id='water', carrier_mass_kg=max(1e-6, min(1.0, sum(liquid.values()))),
                    carrier_density_kg_m3=min(1500.0, max(500.0, _rho(liquid))), solid_label='+'.join(NW.said(sorted(solid), 'the solid')) or 'none',
                    solid_mass_kg=min(1.0, sm), solid_density_kg_m3=min(30000.0, max(100.0, _rho(solid) if sm > 0 else 2000.0)),
                    solid_cp_J_kg_K=WU.CP_SOLID, initial_size_m=WU.CAKE_PARTICLE_M, temperature_K=min(338.15, max(278.15, T)),
                    material_evidence='chemlab world ledger; aqueous carrier (water Cp of the runtime); solid cp workup.CP_SOLID')
        kw = dict(vessel_radius_m=min(0.1, max(0.005, inner_radius_m(c))), ambient_K=min(313.15, max(278.15, self.world.ambient_K)),
                  vessel_heat_capacity_J_K=min(5000.0, WU.CP_GLASS * c.empty_mass_kg))
        return args, kw, ''

    def refusal_text(self, c, code):
        if code == 'CAPACITY_LIMIT':
            return 'the 1/2 in probe processes 50-250 mL (manual p.22); %s holds %.0f mL' % (c.id, c.liquid_volume_phase_m3() * 1e6)
        return super().refusal_text(c, code)

    def environment(self, c, slot):
        env = super().environment(c, slot)
        if self._loaded == c.id:
            env['stirred'] = bool(self.ev('sonication.emitting').get('sonication.emitting'))
        return env


def _part_moves_on():
    return __import__('os').environ.get('CHEMLAB_PART_MOVES', '1') == '1'


if _part_moves_on():                       # rows 264, 265: registers the robot verbs open-drawer ... lower-probe, parts
    from . import part_moves_world as _PMW  # noqa: E402

    _vcx_place0, _vcx_invoke0 = SonicsVcx750Bridge.check_place, SonicsVcx750Bridge.before_invoke
    _vcx_remove0 = SonicsVcx750Bridge.check_remove

    def _vcx_place(self, c, slot):
        _PMW.check_vessel(self.world, self.iid, c, 'place')
        return _vcx_place0(self, c, slot)

    def _vcx_remove(self, c, slot):
        _PMW.check_vessel(self.world, self.iid, c, 'pick')
        return _vcx_remove0(self, c, slot)

    def _vcx_invoke(self, cap, args):
        if str(cap) in ('acquisition.start', 'sonication.start', 'sonication.measure'):
            _PMW.check_start(self.world, self.iid)
        return _vcx_invoke0(self, cap, args)

    SonicsVcx750Bridge.check_place, SonicsVcx750Bridge.check_remove, SonicsVcx750Bridge.before_invoke = _vcx_place, _vcx_remove, _vcx_invoke


# ======================================================================== THINKY ARE-310
class ThinkyAre310Bridge(_AgitatorBridge):
    """THINKY ARE-310 planetary centrifugal mixer (instruction manual): slot ``cup`` - the cup holder.  Only the designated standard
    containers (p.32; the THINKY 300 ml container No.002, scripts/labware/mix_ware.py, catalog fit 'thinky_container_300ml') and only
    with the unit's lid open and the rotor still (the runtime's loading rule: lid >= 1.4 rad; p.34 OPEN, p.48 removing).  The cup goes
    into the runtime as its sample (host_load_sample, 1.2.4): the liquid as the carrier (its main species must be in the runtime's
    79-liquid Cp library), the undissolved solid as the solid, the cup's own mass (with its lid) as the tare, the viscosity of the
    carrier from the NE-1000 liquid library (PubChem) and the homogeneity the cup already has (``info['are310_mixing_index']``, 0 for
    materials just put in, p.32 order of filling).  Entrained air: a liquid of 0.1 Pa s or more poured or stirred by hand holds
    ENTRAINED_AIR_FRACTION of its volume as bubbles of BUBBLE_D_M when it was last poured or stirred (assumption: no published value),
    unless they have had the time to rise out since (Stokes rise across the liquid height; the viscosity of a glycerol-water mixture
    from Cheng 2008, else the NE-1000 library) - so a free-flowing liquid has none and a viscous one keeps them; the de-foaming stage
    removes them (the runtime's bubble escape).  The operator weighs the cup with its materials and
    sets the revolution balance to that gross mass (p.35-37; the runtime refuses a start when it is off by more than its tolerance).
    The container lid must be closed tight before a run (p.33): a run with the lid off flings material (a spill event).  The container
    takes the runtime's sample temperature (mixing dissipates heat) and is stirred while the rotor turns; after the run the bridge
    keeps the runtime's mixing index and entrained gas in the container's info (the evaluator's record)."""
    SLOT = 'cup'
    RUN_TRUTH = ('truth.mixing_index', 'truth.entrained_gas_mol', 'truth.dissipated_energy_j')
    ENTRAINED_AIR_FRACTION = 0.01     # assumption: air hand-mixed or poured into a viscous liquid, 1 % of its volume
    BUBBLE_D_M = 5.0e-4               # assumption: entrained bubbles of 0.5 mm
    LID_OPEN_RAD = 1.4
    slots = {'cup': {'fits': ('thinky_container_300ml',), 'about': 'cup holder: only the THINKY 300 ml standard container (manual p.32), its lid '
                                                                    'closed tight (p.33), 120-250 mL / 50-250 g, gross at most 310 g (p.17, p.31); '
                                                                    'weigh it and set the revolution balance to that gross mass (p.35-37); the '
                                                                    'unit\'s lid open and the rotor still to put it in or take it out'}}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_place(world, MIX_DRAWER)

    def _alib(self):
        if not hasattr(self, '_lib'):
            import json
            p = S.REACTIONS_DIR / 'thinky_are310s_mixing_library' / 'templates.json'
            self._lib = {r['substance_id']: r for r in json.loads(p.read_text(encoding='utf-8'))['templates'] if r.get('runtime_eligible')}
        return self._lib

    def running(self):
        ev = self.ev('rotor.revolution_rpm', 'cycle.phase')
        return (_num(ev.get('rotor.revolution_rpm'), 0.0) or 0.0) > 1e-6 or ev.get('cycle.phase') == 'running'

    def _lid_open(self):
        return (_num(self.ev('lid.angle_rad').get('lid.angle_rad'), 0.0) or 0.0) >= self.LID_OPEN_RAD - 1e-9

    def _need_access(self, what):
        if self.running():
            raise WorldError('RUNNING', 'the rotor of %s is turning.' % self.iid, 'wait until the run ends and the rotor stops.')
        if not self._lid_open():
            raise WorldError('LID_CLOSED', 'the lid of %s is closed: %s.' % (self.iid, what),
                             'open it (`chemlab call %s lid.set_open --open true`, the unit switched on; manual p.34) and wait until it is up.' % self.iid)

    def check_place(self, c, slot):
        Bridge.check_place(self, c, slot)
        self._need_access('the cup holder cannot be reached')

    def check_remove(self, c, slot):
        self._need_access('the cup cannot be taken out')

    def check_reach(self, c, slot, verb):
        self._need_access('%s cannot be reached' % c.id)

    def encloses(self, c, slot):
        return (_num(self.ev('lid.angle_rad').get('lid.angle_rad'), 0.0) or 0.0) < 0.05

    def sample_args(self, c):
        T = c.temperature_K
        liquid, solid, _ = c.phases()
        if not liquid:
            return None, None, 'no liquid in %s: the mixer model needs a liquid carrier' % c.id
        main = max(liquid, key=liquid.get)
        if main not in self._alib():
            return None, None, 'the mixer model has no heat-capacity record for %s (the runtime takes 79 liquids)' % NW.said(main, 'this liquid')
        sm = sum(solid.values())
        mu = mixture_viscosity(liquid, T)
        vol = sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())
        since = self.world.backend.now() - (c.info.get('mixed_until', -1e18) - MIX_AFTER_ADDING_S)     # time since last poured / stirred
        rise = stokes_life_s(c, self.BUBBLE_D_M, _rho(liquid), 1.2, mu)
        gas = self.ENTRAINED_AIR_FRACTION * vol * S.P_ATM_PA / (8.314462618 * T) if since < rise else 0.0
        if c.info.get('are310_entrained_gas_mol') is not None and since < rise:     # a cup that went through a run keeps what is left
            gas = min(gas, c.info['are310_entrained_gas_mol'])
        args = dict(sample_id=self.sample_id(c), carrier_id=main, carrier_mass_kg=max(1e-6, min(0.25, sum(liquid.values()))),
                    carrier_density_kg_m3=min(2500.0, max(500.0, _rho(liquid))), solid_label='+'.join(NW.said(sorted(solid), 'the solid')) or 'none',
                    solid_mass_kg=min(0.25, sm), solid_density_kg_m3=min(30000.0, max(100.0, _rho(solid) if sm > 0 else 2000.0)),
                    solid_cp_J_kg_K=WU.CP_SOLID, viscosity_Pa_s=min(1000.0, max(0.001, mu)), entrained_gas_mol=min(0.001, gas),
                    temperature_K=min(308.15, max(283.15, T)), cup_volume_m3=0.0003,
                    cup_tare_kg=min(0.15, max(0.001, c.empty_mass_kg + (c.cap_mass_kg if c.cap == 'on' else 0.0))), adapter_mass_kg=0.0,
                    material_evidence='chemlab world ledger; Cp: runtime library; viscosity: NE-1000 liquid library (PubChem) or 1 mPa s; '
                                      'entrained air: bridge assumption (1 % by volume above 0.1 Pa s)')
        kw = dict(mixing_index=float(c.info.get('are310_mixing_index', 0.0)), ambient_K=min(308.15, max(283.15, self.world.ambient_K)))
        return args, kw, ''

    def refusal_text(self, c, code):
        if code == 'CAPACITY_LIMIT':
            return ('%s holds more than the 300 ml container takes (250 mL / 250 g net, 310 g gross, manual p.17)' % c.id)
        if code == 'REFERENCE_RANGE':
            return 'the mixer model has no data for %s at its temperature' % c.id
        return super().refusal_text(c, code)

    def post_step(self, dt):
        super().post_step(dt)
        cs = self.holding(self.SLOT)
        if not cs or self._loaded != cs[0].id:
            return
        c = cs[0]
        ev = self.ev('truth.mixing_index', 'truth.entrained_gas_mol', 'cycle.phase')
        mi, gas = _num(ev.get('truth.mixing_index')), _num(ev.get('truth.entrained_gas_mol'))
        if mi is not None:
            c.info['are310_mixing_index'] = mi
        if gas is not None:
            c.info['are310_entrained_gas_mol'] = gas
        if self.running():
            c.info['mixed_until'] = max(c.info.get('mixed_until', -1.0), self.world.backend.now() + MIX_AFTER_ADDING_S)
            if not (c.closure and c.cap == 'on') and not c.info.get('_are310_spill_reported'):
                c.info['_are310_spill_reported'] = True
                self.world.event('spill', container=c.id, verb='mix', instrument=self.iid,
                                 cause='mixer run with the container lid open (manual p.33: close the lid tight)')
        elif ev.get('cycle.phase') != 'running':
            c.info.pop('_are310_spill_reported', None)


# ======================================================================== New Era NE-1000 syringe pump
def _op_invoke(bridge, cap, args):
    from ..labbackend import OPERATOR
    return bridge.world.backend._invoke_raw(bridge.inst, OPERATOR, cap, args, bridge.request_id(cap))


class NE1000Bridge(Bridge):
    """New Era NE-1000 Multi-Phaser (user manual Publication #1200-01): slot ``syringe`` - the syringe clamped on the pump (a
    ``pump_syringe`` of the catalog: B-D Luer-Lok 10 / 60 mL, scripts/labware/mix_ware.py, whose ``pump_syringe_template`` names the
    runtime's syringe; NE-1000 manual 12.7 PDF p.55).  Mounting it is the pump's own ``syringe.load`` (the pusher block slid onto the
    plunger flange, the barrel clamped; program stopped) with the syringe's real contents: its main liquid (the runtime's 51-liquid
    library: viscosity and density for the pressure model; a liquid outside it goes in as water - stated) and its volume.  The pump's
    diameter setting (syringe.set_diameter) is the operator's entry: the runtime moves the plunger at Q_set / A_set and the true bore
    displaces A_true x travel, so a wrong diameter delivers a wrong volume, as on the real pump (manual 6.5, 12.7).
    The outlet line: the robot leads the pump's outlet tubing into an open vessel standing at the pump's station (``chemlab robot
    feed-line newera_ne1000 --into VESSEL``; ``--into none`` takes it out) - a vessel on a pad, in the CORIO bath, on a stirrer.  Every step
    the liquid the runtime delivered to the outlet (truth.process delivered_m3) leaves the syringe container (its liquid, every species in
    proportion) and goes into that vessel (temperature mixed, the vessel stirred up for 30 s by the jet; a capped or overfull vessel
    spills); with no vessel on the line it drips onto the bench (a spill event).  Withdrawal draws the vessel's liquid into the syringe
    (drawn_m3).  The default lab's set-up syringe (B-D 10 mL, 8 mL water) is a ledger container ('ne1000_syringe') in the slot."""
    slots = {'syringe': {'fits': ('pump_syringe',), 'port': 'luer', 'about': 'syringe clamp (B-D Luer-Lok 10 / 60 mL; program stopped to mount or take it off; set '
                                                              'the pump\'s diameter to the syringe\'s inside diameter, manual 12.7) - the outlet line '
                                                              'goes into a vessel with `chemlab robot feed-line newera_ne1000 --into VESSEL`'}}
    PASSIVE_SLOTS = ('syringe',)
    DEFAULT_TYPES = {'bd_10ml': 'labware.bd_luerlok_syringe_10ml_302995', 'bd_60ml': 'labware.bd_luerlok_syringe_60ml_309653'}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.target = None            # container id the outlet line leads into
        self.dosing = {}              # target id -> {'t_first', 't_last', 'm3', 'kg', 'T_max_K', 'T_start_K'} (evaluator record of the additions)
        stock_place(world, PUMP_DRAWER)
        self._led = self._ledger()
        self._syringe_id = None
        ev = self.ev('syringe.state', 'truth.process')
        s, t = ev.get('syringe.state'), ((ev.get('truth.process') or {}).get('syringe') or {})
        tid = self.DEFAULT_TYPES.get((s or {}).get('type'))
        if s and tid and world.find_type(tid) and 'ne1000_syringe' not in world.containers:
            liq = (s.get('liquid_id') if S.known(s.get('liquid_id') or '') else 'water')
            c = world.new_container('ne1000_syringe', tid, {'instrument': iid, 'slot': 'syringe'},
                                    label='syringe on the NE-1000 (default lab set-up)',
                                    masses={liq: float(t.get('liquid_m3') or 0.0) * (S.density(liq) or 1000.0)})
            self._syringe_id = c.id
            self.note(adopted_default_syringe=c.id, runtime_syringe=dict(s, liquid_m3=t.get('liquid_m3')))

    def _ledger(self):
        t = self.ev('truth.process').get('truth.process') or {}
        return (_num(t.get('delivered_m3'), 0.0) or 0.0, _num(t.get('drawn_m3'), 0.0) or 0.0)

    def _operating(self):
        """The pumping program operates (run.state not 'stopped'/'paused': running, purging, a timed pause or waiting for a trigger)."""
        return self.ev('run.state').get('run.state') not in (None, 'stopped', 'paused')

    def check_place(self, c, slot):
        Bridge.check_place(self, c, slot)
        if not self.world.type_info(c.type_id).get('pump_syringe_template'):
            raise WorldError('DOES_NOT_FIT', '%s has no entry in the pump\'s syringe table.' % c.id, 'use a B-D Luer-Lok 10 or 60 mL syringe.')
        if self._operating():
            raise WorldError('PUMP_RUNNING', 'the pumping program of %s is operating.' % self.iid, 'stop it first (pump.stop).')

    def check_remove(self, c, slot):
        if self._operating():
            raise WorldError('PUMP_RUNNING', 'the pumping program of %s is operating.' % self.iid, 'stop it first (pump.stop).')

    def check_reach(self, c, slot, verb):
        raise WorldError('ON_THE_PUMP', '%s is clamped on %s.' % (c.id, self.iid), 'take it off the pump first (program stopped).')

    def on_place(self, c, slot):
        if self.ev('syringe.state').get('syringe.state'):                  # a syringe the world does not hold (set-up leftover)
            r = _op_invoke(self, 'syringe.unload', {})
            self.note(unloaded_runtime_syringe=r.get('status'))
        tpl = self.world.type_info(c.type_id)['pump_syringe_template']
        liquid, _, _ = c.phases()
        main = max(liquid, key=liquid.get) if liquid else 'water'
        from ..hosts import import_runtime
        lib = getattr(import_runtime('asset_runtime.newera_ne1000'), 'LIQ', {})
        lid = main if main in lib else 'water'
        vol = c.liquid_volume_phase_m3()
        args = {'syringe': tpl, 'liquid_id': lid, 'fill_volume_m3': vol}
        r = _op_invoke(self, 'syringe.load', args)
        ok = r.get('status') == 'succeeded'
        self._syringe_id = c.id if ok else None
        self._led = self._ledger()
        self.note(container=c.id, syringe_load=args, status=r.get('status'), error=(r.get('error') or {}).get('code'),
                  liquid_note=None if lid == main else '%s is not in the pump library: pressure model with water' % main)
        if not ok:
            return 'the pump did not take the syringe (%s)' % ((r.get('error') or {}).get('code'))
        return 'clamped on the pump (%g mL in it)' % round(vol * 1e6, 2)

    def on_remove(self, c, slot):
        self.post_step(0.0)
        if self.ev('syringe.state').get('syringe.state'):
            r = _op_invoke(self, 'syringe.unload', {})
            self.note(container=c.id, syringe_unload=r.get('status'), result=(r.get('result') or {}).get('syringe'))
        self._syringe_id = None

    def _target(self):
        if not self.target:
            return None
        t = self.world.containers.get(self.target)
        st = self.world.station_of({'instrument': self.iid})
        if t is None or t.location.get('robot') or self.world.station_of(t.location) != st:
            self.note(line_pulled_out=self.target, why='the vessel left the pump\'s station')
            self.target = None
            return None
        return t

    DOSE_WATCH_S = 120.0          # the receiving vessel's temperature is followed this long after the last addition (its peak)

    def _watch(self, tgt):
        """Follow the receiving vessel's temperature during and shortly after an addition (dosing record)."""
        d = self.dosing.get(tgt.id) if tgt is not None else None
        if d is not None and self.world.backend.now() - d['t_last'] <= self.DOSE_WATCH_S:
            d['T_max_K'] = max(d['T_max_K'], tgt.temperature_K)

    def post_step(self, dt):
        dl, dw = self._ledger()
        d_del, d_draw = dl - self._led[0], dw - self._led[1]
        self._led = (dl, dw)
        if d_del <= 1e-15 and d_draw <= 1e-15:
            self._watch(self.world.containers.get(self.target) if self.target else None)
            return
        syr = self.world.containers.get(self._syringe_id) if self._syringe_id else None
        tgt = self._target()
        if d_del > 1e-15 and syr is not None:
            parcel = syr.take_liquid(d_del)
            if tgt is None:
                self.world.event('spill', container=syr.id, verb='pump', instrument=self.iid, cause='the outlet line leads into no vessel',
                                 spilled_kg=parcel)
                self.note(delivered_m3=d_del, into=None, kg=parcel)
            else:
                T_before = tgt.temperature_K
                got = deliver(self.world, tgt, parcel, syr.temperature_K, 'pump', 'the outlet line of %s' % self.iid)
                now = self.world.backend.now()
                d = self.dosing.setdefault(tgt.id, {'t_first': now, 't_last': now, 'm3': 0.0, 'kg': {}, 'T_max_K': T_before, 'T_start_K': T_before})
                d['t_last'] = now
                d['m3'] += d_del
                for sid, kg in got.items():
                    d['kg'][sid] = d['kg'].get(sid, 0.0) + kg
                self._watch(tgt)
        if d_draw > 1e-15 and syr is not None:
            if tgt is not None and not (tgt.closure and tgt.cap == 'on'):
                parcel = tgt.take_liquid(d_draw)
                syr.temperature_K = WU.mix_temperature(syr, parcel, tgt.temperature_K)
                syr.put(parcel)
                self.note(drawn_m3=d_draw, frm=tgt.id, kg=parcel)
            else:
                self.note(drawn_m3=d_draw, frm=None, why='the line draws air (no vessel on it)')

    def active(self):
        return self._operating()

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K}

    def encloses(self, c, slot):
        return True                   # a syringe on the pump is a closed barrel (plunger and tubing)

    def look_extra(self):
        t = self.world.containers.get(self.target) if self.target else None
        return ['outlet line: %s' % ('leads into %s (%s)' % (t.id, t.where()) if t is not None else
                                      'hangs free - lead it into a vessel at this station with `chemlab robot feed-line %s --into VESSEL`' % self.iid)]


def feed_line(world, robot, verb, pos, opts):
    """chemlab robot feed-line PUMP --into VESSEL | --out"""
    if len(pos) != 1 or not opts.get('into'):
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot feed-line PUMP --into VESSEL (lead the pump\'s outlet line into an open vessel at the '
                                          'pump\'s station) | chemlab robot feed-line PUMP --into none (take it out)')
    b = world.bridges.get(pos[0])
    if not isinstance(b, NE1000Bridge):
        raise WorldError('NO_OUTLET_LINE', '%s has no outlet line the robot can lead.' % pos[0], 'the syringe pump is newera_ne1000.')
    st = world.station_of({'instrument': b.iid})
    if robot.station != st:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (b.iid, st, robot.station), '`chemlab robot goto %s` first.' % st)
    if robot.holding is not None:
        raise WorldError('GRIPPER_FULL', 'the gripper holds %s.' % robot.holding, 'place it first.')
    from . import layout as L
    if opts['into'] not in ('none', 'out'):
        c = world.container(opts['into'])
        robot._here(c, 'feed the line into')
        robot._vessel(c, 'feed')
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the line cannot go into it.' % c.id, '`chemlab robot uncap %s` first.' % c.id)
        if c.location.get('instrument'):
            world.bridges[c.location['instrument']].check_reach(c, c.location.get('slot'), 'feed the line into')
        robot._spend(L.DURATION_S['place'], 'feed-line', {'pump': b.iid, 'into': c.id})
        b.target = c.id
        b.note(line_into=c.id)
        return 'the outlet line of %s now leads into %s' % (b.iid, c.id)
    robot._spend(L.DURATION_S['pick'], 'feed-line', {'pump': b.iid, 'into': None})
    old, b.target = b.target, None
    b.note(line_out=old)
    return 'the outlet line of %s is out%s' % (b.iid, (' of %s' % old) if old else '')


# ======================================================================== Inert PureSolv MD 7
class PureSolvBridge(Bridge):
    """Inert PureSolv MD 7 (Sigma-Aldrich AL-258 Pure-Solv technical bulletin; UCD PureSolv MD SOP; Inert data sheet 2024): slots
    ``ch1`` ... ``ch7`` - the 24/40 receiving-flask joint of each solvent channel.  A round-bottom flask with a 24 mm standard joint
    (ISO 383 24/29 cones seat in the 24/40 sockets: same large-end diameter, shorter engagement - stated) and a capacity of 50 mL - 5 L
    (the runtime's flask range) is attached by the robot - the runtime's own ``flask.attach`` (room air inside; 'oven_dried' only for a
    flask the task's world marked so: info['oven_dried'], since undried glass gives up its surface water to the dry solvent, UCD SOP).
    Attaching and taking off with the channel's 5-way valve closed (the runtime refuses a detach otherwise; the SOP closes it first),
    the flask empty.  While it is attached the runtime's flask model is the truth (purge cycles, dispensing through the columns, water and
    oxygen pick-up, the 2/3 fill rule): every step the bridge books the solvent volume x the runtime's solvent density and its dissolved
    water (truth.channels flask water_ppm) into the ledger flask; nothing evaporates from it (sealed on the joint).  Solvents whose
    substance the world does not know (channels holding them cannot be used here) are refused."""
    slots = {'ch%d' % k: {'fits': ('round_bottom_flask',), 'about': 'channel %d receiving joint (24/40): an empty round-bottom flask with a 24 mm '
                                                                       'joint, the 5-way valve closed to attach or take it off' % k} for k in range(1, 8)}
    RBF_SLOTS = tuple('ch%d' % k for k in range(1, 8))

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._booked = {}             # container id -> (solvent kg, water kg) booked
        self._truth_cache = None

    def _truth(self):
        if self._truth_cache is None:
            self._truth_cache = ((self.ev('truth.channels').get('truth.channels') or {}).get('channels') or [])
        return self._truth_cache

    def pre_step(self, dt):
        self._truth_cache = None

    def _valve(self, k):
        return self.ev('valve.ch%d_position' % k).get('valve.ch%d_position' % k)

    def check_place(self, c, slot):
        Bridge.check_place(self, c, slot)
        k = int(slot[2:])
        ch = (self._truth() or [{}] * 7)[k - 1] if len(self._truth()) >= k else {}
        solvent = ch.get('solvent')
        if not solvent:
            raise WorldError('NO_SOLVENT', 'channel %d of %s holds no solvent.' % (k, self.iid), 'use a channel with a solvent (chemlab read %s '
                                                                                                    'channels.solvents).' % self.iid)
        if not S.known(solvent):
            raise WorldError('UNKNOWN_SOLVENT', 'channel %d holds %s, which this lab\'s material world does not know.' % (k, solvent),
                             'use another channel.')
        joint = str(((c.info.get('labware') or {}).get('joint')) or '')
        if '24' not in joint:
            raise WorldError('DOES_NOT_FIT', '%s has no 24 mm standard joint (the PureSolv takes 24/40 flasks).' % c.id,
                             'use a round-bottom flask with a 24 joint (rbf_50ml_*, rbf_100ml_*).')
        if not (5e-5 - 1e-9 <= (c.capacity_m3 or 0.0) <= 0.005):
            raise WorldError('DOES_NOT_FIT', 'the receiving flask must hold 50 mL - 5 L.', None)
        if c.masses:
            raise WorldError('FLASK_NOT_EMPTY', '%s is not empty: dry solvent goes into a clean, empty flask.' % c.id, 'use an empty flask.')
        if self._valve(k) != 'closed':
            raise WorldError('VALVE_OPEN', 'the 5-way valve of channel %d is not closed.' % k,
                             'turn it to closed first: `chemlab call %s valve.turn --channel %d --position closed`.' % (self.iid, k))

    def check_remove(self, c, slot):
        k = int(slot[2:])
        if self._valve(k) != 'closed':
            raise WorldError('VALVE_OPEN', 'the 5-way valve of channel %d is not closed: the flask cannot come off.' % k,
                             'turn it to closed first: `chemlab call %s valve.turn --channel %d --position closed`.' % (self.iid, k))

    def check_reach(self, c, slot, verb):
        raise WorldError('ON_THE_JOINT', '%s is attached to channel %s of %s.' % (c.id, slot[2:], self.iid), 'take it off first (valve closed).')

    def encloses(self, c, slot):
        return True                   # sealed on the 24/40 joint under inert gas

    def on_place(self, c, slot):
        k = int(slot[2:])
        args = {'channel': k, 'volume_m3': float(c.capacity_m3), 'oven_dried': bool(c.info.get('oven_dried'))}
        r = _op_invoke(self, 'flask.attach', args)
        self._booked[c.id] = (0.0, 0.0)
        self.note(container=c.id, attach=args, status=r.get('status'), error=(r.get('error') or {}).get('code'))
        return '' if r.get('status') == 'succeeded' else 'the joint did not take it (%s)' % ((r.get('error') or {}).get('code'))

    def _book(self, c, k):
        chs = self._truth()
        if len(chs) < k:
            return
        ch = chs[k - 1]
        f = ch.get('flask')
        if not f:
            return
        rho = _rt('inert_puresolvmd').SOLV[ch['solvent']]['density']['value']     # the runtime's own solvent template density
        m = (_num(f.get('liquid_m3'), 0.0) or 0.0) * rho
        w = m * (_num(f.get('water_ppm'), 0.0) or 0.0) * 1e-6
        m0, w0 = self._booked.get(c.id, (0.0, 0.0))
        dm, dw = m - m0, w - w0
        if abs(dm) > 1e-12:
            c.add(ch['solvent'], max(dm, -c.mass(ch['solvent'])))
        if abs(dw) > 1e-15:
            c.add('water', max(dw, -c.mass('water')))
        self._booked[c.id] = (m, w)

    def post_step(self, dt):
        self._truth_cache = None
        for c in self.holding():
            self._book(c, int(c.location['slot'][2:]))

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}

    def on_remove(self, c, slot):
        k = int(slot[2:])
        self._truth_cache = None
        self._book(c, k)
        r = _op_invoke(self, 'flask.detach', {'channel': k})
        removed = ((self.ev_invoke('truth.inspect', {}).get('result') or {}).get('removed_flasks') or [None])[-1]
        self.note(container=c.id, detach=(r.get('result') or {}).get('flask'), status=r.get('status'), truth=removed)
        self._booked.pop(c.id, None)

    @property
    def PASSIVE_SLOTS(self):
        return tuple(self.slots)


BRIDGES.update({
    'julabo_corio_cd200f': CorioBathBridge,
    'elga_purelab_flex3': PurelabBridge,
    'binder_kbf115': KBF115Bridge,
    'eppendorf_cryocubef570n': CryoCubeBridge,
    'ika_t25': IkaT25Bridge,
    'sonics_vcx750': SonicsVcx750Bridge,
    'thinky_are310s': ThinkyAre310Bridge,
    'newera_ne1000': NE1000Bridge,
    'inert_puresolvmd': PureSolvBridge,
})
register_robot_verbs({'feed-line': feed_line},
                     help_lines=('  feed-line PUMP --into VESSEL|none   lead the syringe pump\'s outlet line into an open vessel at its station '
                                 '(none: take it out)',))
